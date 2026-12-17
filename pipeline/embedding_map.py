"""Interactive map of the retrieval spaces -> results/embedding_map.html (16 December 2026). A local page to open in a
browser, not for publishing: it embeds the Commons thumbnails, some of them Flickr photos under NC/ND licences.

For each retrieval method (seed 1): the Commons test images, the test songs and the Are.na test images (as points
only: Are.na images are not stored, so they are never shown; flagged ones get no link either), and for the shared
spaces the 1,023 candidate aesthetics too, laid out in 2-D by t-SNE and by UMAP with the cosine distance (the
similarity retrieval uses). A 2-D layout distorts distances, so the page also shows the real neighbours: an item's
top cross-modal results from retrieval_top10__seed1.csv (marked when they share a recorded aesthetic) and its top
predicted aesthetics; an aesthetic's nearest items by cosine in the full space. Per method, "mixing" measures in the
full space how many of an item's MIX_K nearest items come from the other modality (or, for Are.na, from Commons),
against the share expected if the two were mixed. Only Commons images that passed the content check
(content_filter.sendable) get a thumbnail.

  graph_shared       M2 and S2 projected vectors, with the RDF2Vec vectors of the aesthetics
  text_shared        the image text projection and S1, with the CLIP text vectors of the aesthetics
  graph_profiles     M2 and S2 scores, z-normalised per item
  combined_profiles  M3 and S3 scores, raw
  linear_profiles    the linear classifiers' probabilities (aesthetics without a classifier: 0), z-normalised
  gemini_profiles    Gemini's returned top 10, weights 10 down to 1 (Are.na: the 998 answered images only)
  gemma_profiles     the same for Gemma
  joint_space        the learned joint space (no aesthetic vectors, no predictions)

Usage: ../.venv/bin/python embedding_map.py
"""
import base64
import csv
import io
import json
import os
import re

import numpy as np
from PIL import Image
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from umap import UMAP

from common import (DATA, FEATURES, RESULTS, SPLITS, aesthetic_matrix, candidates, items_of, load_scores, load_vectors,
                    unit, zscore)
from content_filter import sendable
from llm_baseline import labels

OUT = os.path.join(RESULTS, "embedding_map.html")
SEED, TOP, THUMB, MIX_K, SCALE = 1, 5, 128, 10, 10000
SETS = ("commons_test", "songs_test", "arena_test")
KIND = {"commons_test": "i", "songs_test": "s", "arena_test": "r"}
SIGMOID = lambda S: np.where(S <= -1e8, 0.0, 1 / (1 + np.exp(-np.clip(S, -50, 50))))  # as retrieval.PREP
METHODS = {  # name: (title, description, kind, image source, song source, aesthetic vectors, normalisation)
    "graph_shared": ("Graph shared space", "Images and songs projected into the RDF2Vec space (M2, S2), with the "
                     "aesthetics' graph vectors", "shared", "M2", "S2", "graph", None),
    "text_shared": ("Text shared space", "Images and songs projected into the CLIP text space of the aesthetic "
                    "descriptions (text projection, S1), with the aesthetics' text vectors", "shared",
                    "image_text_projection", "S1", "text", None),
    "graph_profiles": ("Graph profiles", "Each item as its M2 or S2 scores over the 1,023 aesthetics, z-normalised",
                       "profiles", "M2", "S2", None, "zscore"),
    "combined_profiles": ("Combined profiles", "Each item as its M3 or S3 scores over the aesthetics", "profiles",
                          "M3", "S3", None, "raw"),
    "linear_profiles": ("Linear-classifier profiles", "Each item as the linear classifiers' probabilities, "
                        "z-normalised", "profiles", "linear", "linear", None, "zscore"),
    "gemini_profiles": ("Gemini profiles", "Each item as Gemini's returned top 10 (weights 10 down to 1, other "
                        "aesthetics 0); songs from descriptors only; Are.na: the 998 answered images",
                        "profiles", "llm_gemini", "llm_gemini", None, "top10"),
    "gemma_profiles": ("Gemma profiles", "The same for Gemma", "profiles", "llm_gemma", "llm_gemma", None, "top10"),
    "joint_space": ("Learned joint space", "Images and songs in a space trained to bring items with a shared label "
                    "together (no graph, no text; no aesthetic vectors, no predictions)", "shared", "joint_space",
                    "joint_space", None, None)}
PREDICTED_BY = {"graph_shared": ("M2", "S2"), "text_shared": ("image_text_projection", "S1")}
SEEDED = {"M2", "S2", "M3", "S3", "joint_space"}


def aligned(ids, M, items):
    """Rows in item order; NaN rows for items the source has no row for."""
    pos = {str(i): k for k, i in enumerate(ids)}
    M = np.asarray(M, dtype=np.float64)
    out = np.full((len(items), M.shape[1]), np.nan)
    for k, it in enumerate(items):
        if it["id"] in pos:
            out[k] = M[pos[it["id"]]]
    return out


def projected(method, item_set, items):
    name = f"{method}__{item_set}" + (f"__seed{SEED}" if method in SEEDED else "") + ".npz"
    d = np.load(os.path.join(FEATURES, "projected", name))
    return aligned(d["items"], d["vectors"], items)


def scores(method, item_set, items):
    ids, S = load_scores(method, item_set, SEED if method in SEEDED else None)
    S = aligned(ids, S, items)
    return SIGMOID(S) if method == "linear" else S


def per_set(fn, method_img, method_song, groups):
    return np.vstack([fn(method_song if s == "songs_test" else method_img, s, items) for s, items in groups])


def layouts(X):
    """{"tsne": flat ints, "umap": flat ints}, each layout scaled to 0..SCALE on its longer side."""
    X = unit(X)
    out = {}
    for name, model in (("tsne", TSNE(n_components=2, metric="cosine", init="pca", perplexity=30, random_state=0)),
                        ("umap", UMAP(n_components=2, metric="cosine", n_neighbors=15, min_dist=0.1, random_state=0))):
        Y = model.fit_transform(X)
        Y = Y - Y.min(0)
        out[name] = np.round(Y / Y.max() * SCALE).astype(int)
    return out


def mixing(V, kinds, present):
    """Share of an item's MIX_K nearest items (cosine, full space) from the other group, and the share expected if
    the groups were mixed: songs vs Commons images, Commons images vs songs, Are.na vs Commons images."""
    out = {}
    for name, a, b in (("songs_to_images", "s", "i"), ("images_to_songs", "i", "s"), ("arena_to_commons", "r", "i")):
        rows = [k for k in range(len(kinds)) if present[k] and kinds[k] in (a, b)]
        na, nb = sum(kinds[k] == a for k in rows), sum(kinds[k] == b for k in rows)
        if not na or not nb:
            continue
        X = unit(V[rows])
        nn = NearestNeighbors(n_neighbors=MIX_K + 1, metric="cosine").fit(X)
        q = [j for j, k in enumerate(rows) if kinds[k] == a]
        _, idx = nn.kneighbors(X[q])
        other = np.array([[kinds[rows[j]] == b for j in r[1:]] for r in idx])
        out[name] = {"observed": round(float(other.mean()), 3), "if_mixed": round(nb / (na + nb - 1), 3),
                     "queries": len(q)}
    return out


def thumbnails(images):
    shown = sendable("commons_test")
    out = {}
    for it in images:
        if it["id"] not in shown:
            continue
        im = Image.open(it["path"]).convert("RGB")
        im.thumbnail((THUMB, THUMB))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=72)
        out[it["id"]] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return out


def metadata():
    with open(os.path.join(DATA, "pool", "manifest.csv"), encoding="utf-8") as f:
        img = {r["image_id"]: {"file": r["file_title"], "url": r["description_url"], "licence": r["license_short_name"],
                               "author": re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", r["artist"])).strip()[:120]}
               for r in csv.DictReader(f)}
    with open(os.path.join(SPLITS, "songs.csv"), encoding="utf-8") as f:
        song = {r["song_key"]: {"title": r["title"], "artist": r["artist"]} for r in csv.DictReader(f)}
    with open(os.path.join(FEATURES, "arena_content_scores.csv"), encoding="utf-8") as f:
        flagged = {r["id"] for r in csv.DictReader(f) if r["flagged"] == "yes"}
    return img, song, flagged


def neighbours(method, index):
    """[[indices of an item's top TOP cross-modal results]] from the retrieval top 10 of seed SEED."""
    out = {}
    with open(os.path.join(RESULTS, f"retrieval_top10__seed{SEED}.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["method"] == method and int(r["rank"]) <= TOP and r["query"] in index and r["candidate"] in index:
                out.setdefault(index[r["query"]], []).append((r["direction"], int(r["rank"]), index[r["candidate"]]))
    return [[j for *_, j in sorted(out.get(i, []), key=lambda x: ("arena" in x[0], x[1]))] for i in range(len(index))]


def main():
    cand, names = candidates(), labels()
    pos = {a: j for j, a in enumerate(cand)}
    groups = [(s, items_of(s)) for s in SETS]
    items = [it for _, its in groups for it in its]
    kinds = [KIND[s] for s, its in groups for _ in its]
    index = {it["id"]: i for i, it in enumerate(items)}
    img_meta, song_meta, flagged = metadata()
    thumbs = thumbnails(groups[0][1])
    rows = []
    for (s, its) in groups:
        for it in its:
            row = {"k": KIND[s], "labels": [pos[a] for a in it["labels"]]}
            if it.get("held_out"):
                row["held"] = 1
            if s == "commons_test":
                row.update({"thumb": thumbs.get(it["id"]), **img_meta.get(it["id"], {})})
            elif s == "songs_test":
                row.update(song_meta.get(it["id"], {"title": it["id"], "artist": ""}))
            else:
                row["id"] = it["id"]
                if it["id"] in flagged:
                    row["flag"] = 1
            rows.append(row)
    anchors = {"graph": aesthetic_matrix(load_vectors(SEED)),
               "text": unit(np.load(os.path.join(FEATURES, "aesthetic_text.npy")))}
    methods = {}
    for key, (title, desc, kind, m_img, m_song, aes, norm) in METHODS.items():
        if kind == "shared":
            V = per_set(projected, m_img, m_song, groups)
        else:
            V = per_set(scores, m_img, m_song, groups)
        present = ~np.isnan(V).any(1)  # before normalising: the LLMs have no rows for unanswered Are.na images
        if kind == "profiles":
            V = zscore(V) if norm == "zscore" else np.where(V >= 1, V, 0.0) if norm == "top10" else V
        A = anchors.get(aes)
        lay = layouts(np.vstack([A, V[present]]) if A is not None else V[present])
        entry = {"title": title, "desc": desc, "lay": {}, "nb": neighbours(key, index),
                 "mix": mixing(np.nan_to_num(V), kinds, present)}
        for name, Y in lay.items():
            full = np.full((len(items), 2), -1)
            full[present] = Y[len(A):] if A is not None else Y
            entry["lay"][name] = {"a": Y[:len(A)].ravel().tolist() if A is not None else None, "i": full.ravel().tolist()}
        src = PREDICTED_BY.get(key, (m_img, m_song))
        if src[0] != "joint_space":
            P = per_set(scores, src[0], src[1], groups)
            ok = ~np.isnan(P).any(1)
            order = np.argsort(-np.nan_to_num(P, nan=-np.inf), axis=1, kind="stable")
            rank = np.argsort(order, axis=1) + 1
            pred = np.where(ok[:, None], order[:, :TOP], -1)
            entry["pred"] = pred.ravel().tolist()
            entry["first"] = [int(min(rank[i, j] for j in r["labels"])) if ok[i] else 0 for i, r in enumerate(rows)]
            entry["predBy"] = src[0] if src[0] == src[1] else f"{src[0]} / {src[1]}"
        if A is not None:  # an aesthetic's nearest Commons images, songs and Are.na images, by cosine in the full space
            C = unit(A) @ unit(np.nan_to_num(V)).T
            entry["anb"] = [[int(i) for k in "isr" for i in [j for j in np.argsort(-c) if kinds[j] == k][:TOP]] for c in C]
        methods[key] = entry
        print(f"{key}: {int(present.sum())} items" + (f" + {len(A)} aesthetics" if A is not None else "") +
              f"; mixing {entry['mix']}", flush=True)
    data = json.dumps({"aesthetics": names, "items": rows, "methods": methods, "seed": SEED, "scale": SCALE,
                       "top": TOP, "mixK": MIX_K}, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(PAGE.replace("__DATA__", data))
    print(f"-> {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Aesthetics map</title>
<style>
:root {
  color-scheme: light;
  --surface-0: #f4f4f2; --surface-1: #fcfcfb; --border: #dcdbd6; --text-primary: #0b0b0b; --text-secondary: #52514e;
  --text-muted: #8a8984; --anchor: #a9a8a2; --line: #0b0b0b; --image: #2a78d6; --song: #eb6834; --arena: #1baf7a;
  --good: #1f8a45; --wrong: #c9c8c2;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --surface-0: #121211; --surface-1: #1a1a19; --border: #3a3936; --text-primary: #f0efec; --text-secondary: #c3c2b7;
    --text-muted: #8c8b85; --anchor: #5d5c57; --line: #f0efec; --image: #3987e5; --song: #d95926; --arena: #199e70;
    --good: #4fbf6a; --wrong: #4a4945;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --surface-0: #121211; --surface-1: #1a1a19; --border: #3a3936; --text-primary: #f0efec; --text-secondary: #c3c2b7;
  --text-muted: #8c8b85; --anchor: #5d5c57; --line: #f0efec; --image: #3987e5; --song: #d95926; --arena: #199e70;
  --good: #4fbf6a; --wrong: #4a4945;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--surface-0); color: var(--text-primary); font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
header { padding: 14px 16px 6px; }
h1 { font-size: 17px; margin: 0 0 2px; font-weight: 600; }
.sub { color: var(--text-secondary); font-size: 13px; margin: 0; }
.controls { display: flex; flex-wrap: wrap; gap: 8px 16px; align-items: center; padding: 6px 16px 10px; }
.group { display: inline-flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.group > .lbl { color: var(--text-muted); font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
select, input[type=search], button { font: inherit; color: var(--text-primary); background: var(--surface-1);
  border: 1px solid var(--border); border-radius: 6px; padding: 5px 8px; }
input[type=search] { width: min(280px, 100%); }
button { cursor: pointer; }
label.tog { display: inline-flex; align-items: center; gap: 5px; color: var(--text-secondary); cursor: pointer; }
main { display: flex; flex-wrap: wrap; gap: 12px; padding: 0 16px 16px; }
.stages { flex: 1 1 560px; min-width: 0; display: flex; gap: 12px; flex-wrap: wrap; }
.stage { position: relative; flex: 1 1 420px; min-width: 0; height: min(74vh, 760px); min-height: 380px;
  background: var(--surface-1); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
.stage[hidden] { display: none; }
canvas { display: block; width: 100%; height: 100%; cursor: grab; touch-action: none; }
canvas.dragging { cursor: grabbing; }
.head { position: absolute; left: 10px; top: 8px; right: 10px; pointer-events: none; }
.head .name { font-weight: 600; font-size: 13px; }
.legend { display: flex; gap: 12px; flex-wrap: wrap; font-size: 12px; color: var(--text-secondary); margin-top: 2px; }
.legend span { display: inline-flex; align-items: center; gap: 5px; background: color-mix(in srgb, var(--surface-1) 85%, transparent); border-radius: 4px; padding: 0 2px; }
.note { position: absolute; left: 10px; bottom: 8px; right: 10px; font-size: 12px; color: var(--text-muted); pointer-events: none; }
aside { flex: 0 1 340px; min-width: 260px; background: var(--surface-1); border: 1px solid var(--border); border-radius: 8px;
  padding: 12px 14px; height: min(74vh, 760px); min-height: 380px; overflow: auto; }
aside h2 { font-size: 15px; margin: 0 0 4px; font-weight: 600; }
aside h3 { font-size: 12px; text-transform: uppercase; letter-spacing: .04em; color: var(--text-muted); margin: 14px 0 6px; font-weight: 600; }
.muted { color: var(--text-muted); }
.chips { display: flex; flex-wrap: wrap; gap: 4px; }
.chip { border: 1px solid var(--border); border-radius: 999px; padding: 1px 8px; font-size: 12px; cursor: pointer; background: transparent; color: var(--text-primary); }
.chip:hover { border-color: var(--text-secondary); }
ol.list { margin: 0; padding-left: 20px; } ol.list li { margin: 2px 0; }
.ok { color: var(--good); font-weight: 600; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(84px, 1fr)); gap: 6px; }
.grid figure { margin: 0; font-size: 11px; color: var(--text-secondary); cursor: pointer; }
.grid img, .ph { width: 100%; aspect-ratio: 1; object-fit: cover; border-radius: 4px; background: var(--surface-0); display: block; }
.ph { display: flex; align-items: center; justify-content: center; font-size: 11px; color: var(--text-muted); text-align: center; padding: 4px; }
.big { width: 100%; max-height: 220px; object-fit: contain; border-radius: 6px; background: var(--surface-0); }
a { color: var(--image); }
.link { cursor: pointer; text-decoration: underline; text-decoration-color: var(--border); }
table.mix { border-collapse: collapse; font-size: 12px; width: 100%; }
table.mix td, table.mix th { padding: 3px 4px; border-bottom: 1px solid var(--border); text-align: left; }
table.mix td.n { text-align: right; font-variant-numeric: tabular-nums; }
.tip { position: absolute; pointer-events: none; z-index: 5; max-width: 260px; background: var(--surface-1); color: var(--text-primary);
  border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 12px; box-shadow: 0 4px 16px rgba(0,0,0,.15); display: none; }
.tip img { width: 112px; height: 112px; object-fit: cover; border-radius: 4px; display: block; margin-bottom: 6px; }
.tip .t { font-weight: 600; font-size: 13px; }
.tip .k { color: var(--text-muted); }
</style></head><body>
<header><h1>Aesthetics map</h1>
<p class="sub">Commons test images, test songs and Are.na test images, placed by each retrieval method (seed __SEED__).
Hover for details; click to pin a point and draw its real neighbours.</p></header>
<div class="controls">
  <span class="group"><span class="lbl">Method</span><select id="methodA" aria-label="Method"></select>
    <label class="tog"><input type="checkbox" id="compare"> Compare with</label><select id="methodB" aria-label="Second method" disabled></select></span>
  <span class="group"><span class="lbl">Layout</span><select id="layout" aria-label="Layout"><option value="umap">UMAP</option><option value="tsne">t-SNE</option></select></span>
  <span class="group"><span class="lbl">Colour</span><select id="colour" aria-label="Colour"><option value="type">By type</option><option value="right">First prediction right?</option></select></span>
  <span class="group"><span class="lbl">Show</span>
    <label class="tog"><input type="checkbox" id="showI" checked> Commons</label>
    <label class="tog"><input type="checkbox" id="showS" checked> Songs</label>
    <label class="tog"><input type="checkbox" id="showR"> Are.na</label>
    <label class="tog"><input type="checkbox" id="showA" checked> Aesthetics</label></span>
  <input type="search" id="find" list="names" placeholder="Find an aesthetic or a song" aria-label="Find an aesthetic or a song">
  <datalist id="names"></datalist>
  <button id="reset" type="button">Reset</button>
</div>
<main>
  <div class="stages">
    <div class="stage" id="stageA"><canvas></canvas><div class="head"><div class="name"></div><div class="legend"></div></div><div class="note"></div><div class="tip"></div></div>
    <div class="stage" id="stageB" hidden><canvas></canvas><div class="head"><div class="name"></div><div class="legend"></div></div><div class="note"></div><div class="tip"></div></div>
  </div>
  <aside id="panel" aria-live="polite"></aside>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const N = D.aesthetics, IT = D.items, M = D.methods, NI = IT.length, SC = D.scale, TOPK = D.top;
const panel = document.getElementById("panel");
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
let C = {};
function readColours() { const s = getComputedStyle(document.documentElement); const g = k => s.getPropertyValue(k).trim();
  C = { s1: g("--surface-1"), i: g("--image"), s: g("--song"), r: g("--arena"), anchor: g("--anchor"), line: g("--line"), text: g("--text-primary"), good: g("--good"), wrong: g("--wrong") }; }
readColours();
const carriers = N.map(() => []);
IT.forEach((it, i) => it.labels.forEach(j => carriers[j].push(i)));
const KINDNAME = { i: "Commons image", s: "Song", r: "Are.na image" };
const itemName = i => { const it = IT[i]; return it.k === "s" ? `${it.title} — ${it.artist}` : it.k === "r" ? `Are.na block ${it.id}` : (it.file || "Image").replace(/^File:/, "").replace(/\.[a-z]+$/i, ""); };
const S = { layout: "umap", colour: "type", show: { i: true, s: true, r: false, a: true }, hl: null, pinned: null, hover: null, compare: false };
const visible = i => S.show[IT[i].k];
const dimmed = i => S.hl != null && !IT[i].labels.includes(S.hl);
const pred = (m, i) => m.pred && m.pred[i * TOPK] >= 0 ? m.pred.slice(i * TOPK, i * TOPK + TOPK) : null;
const right = (m, i) => { const p = pred(m, i); return p ? IT[i].labels.includes(p[0]) : null; };

class View {
  constructor(root, method) {
    this.root = root; this.cv = root.querySelector("canvas"); this.ctx = this.cv.getContext("2d");
    this.tip = root.querySelector(".tip"); this.nameEl = root.querySelector(".name"); this.legendEl = root.querySelector(".legend"); this.noteEl = root.querySelector(".note");
    this.method = method; this.v = { k: 1, x: 0, y: 0 }; this.cur = null; this.pts = []; this.W = 0; this.H = 0;
    new ResizeObserver(() => this.resize()).observe(root); this.events();
  }
  target() { const L = M[this.method].lay[S.layout]; const ii = new Float32Array(2 * NI);
    for (let k = 0; k < 2 * NI; k++) ii[k] = L.i[k] < 0 ? NaN : L.i[k] / SC;
    return { i: ii, a: L.a ? Float32Array.from(L.a, x => x / SC) : null }; }
  set(method, animate) {
    this.method = method; const to = this.target(), from = this.cur;
    this.nameEl.textContent = M[method].title; this.noteEl.textContent = `${S.layout === "umap" ? "UMAP" : "t-SNE"} layout: it distorts distances, so nearby points are often, not always, neighbours. Lines from a pinned point show the method's real top ${TOPK} matches.`;
    this.legend();
    if (!animate || !from) { this.cur = { i: to.i, a: to.a, fade: 1 }; this.draw(); return; }
    const t0 = performance.now(), dur = 600;
    const step = () => { const t = Math.min(1, (performance.now() - t0) / dur), e = t < .5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
      const ii = new Float32Array(2 * NI);
      for (let k = 0; k < 2 * NI; k++) { const a = from.i[k], b = to.i[k]; ii[k] = isNaN(a) ? b : isNaN(b) ? NaN : a + (b - a) * e; }
      this.cur = { i: ii, a: to.a, fade: e }; this.draw(); if (t < 1) requestAnimationFrame(step); };
    requestAnimationFrame(step);
  }
  resize() { const r = this.root.getBoundingClientRect(); const dpr = window.devicePixelRatio || 1; this.W = r.width; this.H = r.height;
    this.cv.width = Math.round(this.W * dpr); this.cv.height = Math.round(this.H * dpr); this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0); this.draw(); }
  scr(x, y) { const pad = 36, s = Math.min(this.W, this.H - 40) - 2 * pad, ox = (this.W - s) / 2, oy = (this.H - s) / 2 + 12;
    return [(ox + x * s) * this.v.k + this.v.x, (oy + y * s) * this.v.k + this.v.y]; }
  itemXY(i) { return isNaN(this.cur.i[2 * i]) ? null : this.scr(this.cur.i[2 * i], this.cur.i[2 * i + 1]); }
  anchorXY(j) { return this.cur.a ? this.scr(this.cur.a[2 * j], this.cur.a[2 * j + 1]) : null; }
  colourOf(i) { if (S.colour === "right") { const r = right(M[this.method], i); if (r != null) return r ? C.good : C.wrong; } return C[IT[i].k]; }
  mark(x, y, kind, fill, ring) { const g = this.ctx; g.beginPath();
    if (kind === "s") { g.moveTo(x, y - 5.2); g.lineTo(x + 5.2, y); g.lineTo(x, y + 5.2); g.lineTo(x - 5.2, y); g.closePath(); }
    else if (kind === "r") g.rect(x - 2.6, y - 2.6, 5.2, 5.2);
    else if (kind === "a") g.arc(x, y, 2.2, 0, 2 * Math.PI);
    else g.arc(x, y, 4.5, 0, 2 * Math.PI);
    g.fillStyle = fill; g.fill(); if (ring) { g.lineWidth = kind === "r" ? 0.8 : 1.5; g.strokeStyle = ring; g.stroke(); } }
  ring(x, y, r, col) { const g = this.ctx; g.beginPath(); g.arc(x, y, r, 0, 2 * Math.PI); g.lineWidth = 2; g.strokeStyle = col; g.stroke(); }
  label(x, y, text) { const g = this.ctx; g.font = "600 12px system-ui, sans-serif"; const w = g.measureText(text).width;
    g.fillStyle = C.s1; g.globalAlpha = .85; g.fillRect(x + 10, y - 9, w + 8, 18); g.globalAlpha = 1; g.fillStyle = C.text; g.fillText(text, x + 14, y + 4); }
  draw() {
    if (!this.cur || !this.W) return; const g = this.ctx, m = M[this.method];
    g.clearRect(0, 0, this.W, this.H); this.pts = [];
    if (this.cur.a && S.show.a) { g.globalAlpha = this.cur.fade * (S.hl != null ? 0.35 : 0.7);
      for (let j = 0; j < N.length; j++) { const [x, y] = this.anchorXY(j); this.mark(x, y, "a", C.anchor); this.pts.push({ x, y, a: j }); } g.globalAlpha = 1; }
    const rank = i => (dimmed(i) ? 0 : 3) + (IT[i].k === "r" ? 0 : IT[i].k === "s" ? 1 : 2);
    const order = []; for (let i = 0; i < NI; i++) if (visible(i) && !isNaN(this.cur.i[2 * i])) order.push(i);
    order.sort((a, b) => rank(a) - rank(b));
    for (const i of order) { const [x, y] = this.itemXY(i); g.globalAlpha = dimmed(i) ? 0.1 : (IT[i].k === "r" ? 0.75 : 1);
      this.mark(x, y, IT[i].k, this.colourOf(i), C.s1); this.pts.push({ x, y, i }); }
    g.globalAlpha = 1;
    if (S.hl != null && this.cur.a && S.show.a) { const [x, y] = this.anchorXY(S.hl); this.ring(x, y, 7, C.text); this.label(x, y, N[S.hl]); }
    if (S.pinned) this.drawPinned(m);
    if (S.hover) { const p = S.hover.i != null ? this.itemXY(S.hover.i) : this.anchorXY(S.hover.a); if (p) this.ring(p[0], p[1], 8, C.text); }
  }
  drawPinned(m) { const g = this.ctx; const p = S.pinned;
    const from = p.i != null ? this.itemXY(p.i) : this.anchorXY(p.a); if (!from) return;
    const nb = p.i != null ? (m.nb[p.i] || []) : (m.anb ? m.anb[p.a] : []);
    g.lineWidth = 1.2; g.strokeStyle = C.line; g.globalAlpha = 0.55;
    const ends = nb.filter(j => visible(j)).map(j => this.itemXY(j)).filter(Boolean);
    for (const [x, y] of ends) { g.beginPath(); g.moveTo(from[0], from[1]); g.lineTo(x, y); g.stroke(); }
    g.globalAlpha = 1; for (const [x, y] of ends) this.ring(x, y, 7, C.text);
    this.ring(from[0], from[1], 10, C.text); this.ring(from[0], from[1], 6, C.s1); }
  legend() { this.legendEl.replaceChildren(); const m = M[this.method];
    const key = (shape, col, text) => { const s = el("span"); const c = document.createElement("canvas"); c.width = 28; c.height = 28; c.style.width = "14px"; c.style.height = "14px";
      const g = c.getContext("2d"); g.scale(2, 2); g.fillStyle = col; g.beginPath();
      if (shape === "s") { g.moveTo(7, 1.5); g.lineTo(12.5, 7); g.lineTo(7, 12.5); g.lineTo(1.5, 7); g.closePath(); } else if (shape === "r") g.rect(3.5, 3.5, 7, 7); else g.arc(7, 7, shape === "a" ? 3 : 5, 0, 2 * Math.PI);
      g.fill(); s.appendChild(c); s.appendChild(document.createTextNode(text)); this.legendEl.appendChild(s); };
    if (S.colour === "right" && m.pred) { let ok = 0, n = 0; for (let i = 0; i < NI; i++) { if (!visible(i)) continue; const r = right(m, i); if (r == null) continue; n++; ok += r; }
      key("i", C.good, `First prediction right (${ok} of ${n}, ${n ? Math.round(100 * ok / n) : 0}%)`); key("i", C.wrong, "Wrong");
      this.legendEl.appendChild(el("span", null, "shape: ● Commons ◆ song ■ Are.na")); }
    else { if (S.colour === "right") this.legendEl.appendChild(el("span", null, "No predictions for this method; colour by type")); key("i", C.i, "Commons images"); key("s", C.s, "Songs"); key("r", C.r, "Are.na images"); if (m.lay.umap.a) key("a", C.anchor, "Aesthetics"); } }
  nearest(mx, my) { let best = null, bd = 14 * 14; for (const p of this.pts) { const d = (p.x - mx) ** 2 + (p.y - my) ** 2; if (d < bd) { bd = d; best = p; } } return best; }
  showTip(p, mx, my) { const t = this.tip, m = M[this.method]; t.replaceChildren();
    if (p.i != null) { const it = IT[p.i];
      if (it.k === "i") { if (it.thumb) { const im = el("img"); im.src = it.thumb; im.alt = ""; t.appendChild(im); } else t.appendChild(el("div", "k", "Thumbnail hidden by the content check")); }
      t.appendChild(el("div", "t", it.k === "s" ? itemName(p.i) : KINDNAME[it.k]));
      if (it.k === "r") t.appendChild(el("div", "k", "Not shown: Are.na images are not stored"));
      t.appendChild(el("div", null, "Recorded: " + it.labels.map(j => N[j]).join(", ")));
      const pr = pred(m, p.i); if (pr) { t.appendChild(el("div", "k", "Predicted: " + pr.slice(0, 3).map(j => N[j]).join(", ")));
        t.appendChild(el("div", "k", `First recorded label at rank ${m.first[p.i]}`)); }
    } else { t.appendChild(el("div", "t", N[p.a])); const c = carriers[p.a];
      t.appendChild(el("div", "k", `${c.filter(i => IT[i].k === "i").length} Commons, ${c.filter(i => IT[i].k === "s").length} songs, ${c.filter(i => IT[i].k === "r").length} Are.na carry it`)); }
    t.style.display = "block"; const r = t.getBoundingClientRect(); let x = mx + 14, y = my + 14;
    if (x + r.width > this.W - 4) x = mx - r.width - 14; if (y + r.height > this.H - 4) y = my - r.height - 14;
    t.style.left = Math.max(4, x) + "px"; t.style.top = Math.max(4, y) + "px"; }
  events() { const cv = this.cv; let drag = null;
    cv.addEventListener("pointerdown", e => { drag = { x: e.clientX, y: e.clientY, vx: this.v.x, vy: this.v.y, moved: false }; cv.setPointerCapture(e.pointerId); });
    cv.addEventListener("pointermove", e => { const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
      if (drag) { const dx = e.clientX - drag.x, dy = e.clientY - drag.y; if (Math.abs(dx) + Math.abs(dy) > 3) { drag.moved = true; cv.classList.add("dragging"); }
        if (drag.moved) { this.v.x = drag.vx + dx; this.v.y = drag.vy + dy; this.tip.style.display = "none"; setHover(null); return; } }
      const p = this.nearest(mx, my); const h = p ? (p.i != null ? { i: p.i } : { a: p.a }) : null;
      if (h?.i !== S.hover?.i || h?.a !== S.hover?.a) setHover(h);
      if (p) this.showTip(p, mx, my); else this.tip.style.display = "none"; });
    cv.addEventListener("pointerup", e => { cv.classList.remove("dragging");
      if (drag && !drag.moved) { const r = cv.getBoundingClientRect(); const p = this.nearest(e.clientX - r.left, e.clientY - r.top); pin(p ? (p.i != null ? { i: p.i } : { a: p.a }) : null); }
      drag = null; });
    cv.addEventListener("pointerleave", () => { this.tip.style.display = "none"; setHover(null); });
    cv.addEventListener("wheel", e => { e.preventDefault(); const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
      const k = Math.min(40, Math.max(0.5, this.v.k * Math.exp(-e.deltaY * 0.0015))), g = k / this.v.k;
      this.v.x = mx - (mx - this.v.x) * g; this.v.y = my - (my - this.v.y) * g; this.v.k = k; this.draw(); }, { passive: false });
    cv.addEventListener("dblclick", () => { this.v = { k: 1, x: 0, y: 0 }; this.draw(); }); }
}

const A = new View(document.getElementById("stageA"), "graph_shared");
const B = new View(document.getElementById("stageB"), "text_shared");
const views = () => S.compare ? [A, B] : [A];
const redraw = () => views().forEach(v => v.draw());
function setHover(h) { S.hover = h; redraw(); }
function pin(p) { S.pinned = p; if (p && p.a != null) S.hl = p.a; redraw(); renderPanel(); }

const selA = document.getElementById("methodA"), selB = document.getElementById("methodB");
for (const [k, m] of Object.entries(M)) for (const s of [selA, selB]) { const o = el("option", null, m.title); o.value = k; s.appendChild(o); }
selA.value = A.method; selB.value = B.method;
selA.addEventListener("change", () => { A.set(selA.value, true); renderPanel(); });
selB.addEventListener("change", () => { B.set(selB.value, true); renderPanel(); });
document.getElementById("compare").addEventListener("change", e => { S.compare = e.target.checked; selB.disabled = !S.compare;
  document.getElementById("stageB").hidden = !S.compare; if (S.compare) B.set(selB.value, false); requestAnimationFrame(() => { A.resize(); B.resize(); }); renderPanel(); });
document.getElementById("layout").addEventListener("change", e => { S.layout = e.target.value; views().forEach(v => v.set(v.method, true)); });
document.getElementById("colour").addEventListener("change", e => { S.colour = e.target.value; views().forEach(v => { v.legend(); v.draw(); }); });
for (const [id, key] of [["showI", "i"], ["showS", "s"], ["showR", "r"], ["showA", "a"]])
  document.getElementById(id).addEventListener("change", e => { S.show[key] = e.target.checked; views().forEach(v => { v.legend(); v.draw(); }); });
document.getElementById("reset").addEventListener("click", () => { S.hl = null; S.pinned = null; document.getElementById("find").value = "";
  views().forEach(v => { v.v = { k: 1, x: 0, y: 0 }; v.draw(); }); renderPanel(); });
const dl = document.getElementById("names"), findIndex = new Map();
N.forEach((n, j) => { if (!findIndex.has(n)) { findIndex.set(n, { a: j }); const o = el("option"); o.value = n; o.label = "aesthetic"; dl.appendChild(o); } });
IT.forEach((it, i) => { if (it.k === "s") { const n = itemName(i); if (!findIndex.has(n)) { findIndex.set(n, { i }); const o = el("option"); o.value = n; o.label = "song"; dl.appendChild(o); } } });
document.getElementById("find").addEventListener("change", e => { const f = findIndex.get(e.target.value); if (f) pin(f.a != null ? { a: f.a } : { i: f.i }); });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { readColours(); views().forEach(v => { v.legend(); v.draw(); }); });

const shares = (i, j) => IT[i].labels.some(a => IT[j].labels.includes(a));
function chip(j) { const c = el("button", "chip", N[j]); c.type = "button"; c.addEventListener("click", () => pin({ a: j })); return c; }
function figure(i, mark) { const f = el("figure"), it = IT[i];
  if (it.k === "i" && it.thumb) { const im = el("img"); im.src = it.thumb; im.alt = ""; f.appendChild(im); }
  else f.appendChild(el("div", "ph", it.k === "r" ? "Are.na image (not stored)" : "hidden by the content check"));
  const cap = el("figcaption"); if (mark) cap.appendChild(el("span", "ok", "✓ ")); cap.appendChild(document.createTextNode(it.labels.slice(0, 2).map(j => N[j]).join(", ")));
  f.appendChild(cap); f.addEventListener("click", () => pin({ i })); return f; }
function songLi(i, mark) { const li = el("li"); if (mark) li.appendChild(el("span", "ok", "✓ "));
  const a = el("span", "link", itemName(i)); a.addEventListener("click", () => pin({ i })); li.appendChild(a);
  li.appendChild(el("div", "muted", IT[i].labels.map(j => N[j]).join(", "))); return li; }
function itemsBlock(list, title, mark) { if (!list.length) return; panel.appendChild(el("h3", null, title));
  const songs = list.filter(j => IT[j].k === "s"), pics = list.filter(j => IT[j].k !== "s");
  if (pics.length) { const g = el("div", "grid"); pics.forEach(j => g.appendChild(figure(j, mark(j)))); panel.appendChild(g); }
  if (songs.length) { const ol = el("ol", "list"); songs.forEach(j => ol.appendChild(songLi(j, mark(j)))); panel.appendChild(ol); } }
function predBlock(m, i) { const p = pred(m, i); if (!p) return;
  panel.appendChild(el("h3", null, `Predicted by ${m.title} (${m.predBy})`)); const ol = el("ol", "list");
  p.forEach(j => { const li = el("li"); if (IT[i].labels.includes(j)) li.appendChild(el("span", "ok", "✓ ")); const s = el("span", "link", N[j]); s.addEventListener("click", () => pin({ a: j })); li.appendChild(s); ol.appendChild(li); });
  panel.appendChild(ol); panel.appendChild(el("p", "muted", `First recorded aesthetic at rank ${m.first[i]} of ${N.length}.`)); }
function mixTable(m) { const t = el("table", "mix"); const tr = el("tr"); ["", "observed", "if mixed"].forEach(h => tr.appendChild(el("th", null, h))); t.appendChild(tr);
  const lab = { songs_to_images: "Songs: neighbours that are Commons images", images_to_songs: "Commons images: neighbours that are songs", arena_to_commons: "Are.na: neighbours that are Commons images" };
  for (const [k, v] of Object.entries(m.mix)) { const r = el("tr"); r.appendChild(el("td", null, lab[k])); r.appendChild(el("td", "n", Math.round(100 * v.observed) + "%")); r.appendChild(el("td", "n", Math.round(100 * v.if_mixed) + "%")); t.appendChild(r); }
  return t; }

function renderPanel() {
  panel.replaceChildren(); const ms = views().map(v => M[v.method]);
  if (!S.pinned) {
    for (const m of ms) { panel.appendChild(el("h2", null, m.title)); panel.appendChild(el("p", "muted", m.desc + "."));
      panel.appendChild(el("h3", null, `Mixing in the full space (${D.mixK} nearest items)`)); panel.appendChild(mixTable(m)); }
    panel.appendChild(el("p", "muted", "Mixing: of each item's nearest items in the method's own space (not the 2-D map), the share from the other modality or collection, against the share if the two were fully mixed. Far below: the space keeps them apart, so cross-modal matches come from its edges."));
    panel.appendChild(el("p", "muted", "Hover a point to see what it is; click it to pin it with its real neighbours. Type an aesthetic or a song in the search box. Scroll to zoom, drag to pan, double-click to reset a view."));
    return; }
  if (S.pinned.a != null) { const j = S.pinned.a, c = carriers[j];
    panel.appendChild(el("p", "muted", "Aesthetic")); panel.appendChild(el("h2", null, N[j]));
    panel.appendChild(el("p", null, `${c.filter(i => IT[i].k === "i").length} Commons test images, ${c.filter(i => IT[i].k === "s").length} test songs and ${c.filter(i => IT[i].k === "r").length} Are.na images carry it.`));
    for (const m of ms) { if (m.anb) itemsBlock(m.anb[j], `Nearest items in ${m.title} (full space)`, i => IT[i].labels.includes(j));
      else panel.appendChild(el("p", "muted", `${m.title} has no aesthetic vectors, so the aesthetic is not placed there.`)); }
    itemsBlock(c.filter(i => IT[i].k !== "r").slice(0, 12), "Test items with it", () => false);
    panel.appendChild(el("p", "muted", "✓ carries this aesthetic."));
    return; }
  const i = S.pinned.i, it = IT[i];
  panel.appendChild(el("p", "muted", KINDNAME[it.k] + (it.held ? " · held-out aesthetic" : "") + (it.flag ? " · flagged by the content filter" : "")));
  if (it.k === "i") { if (it.thumb) { const im = el("img", "big"); im.src = it.thumb; im.alt = ""; panel.appendChild(im); }
    const h = el("h2"); if (it.url) { const a = el("a", null, itemName(i)); a.href = it.url; a.target = "_blank"; a.rel = "noopener"; h.appendChild(a); } else h.textContent = itemName(i); panel.appendChild(h);
    if (it.author || it.licence) panel.appendChild(el("p", "muted", [it.author, it.licence].filter(Boolean).join(" · ")));
  } else if (it.k === "s") { panel.appendChild(el("h2", null, itemName(i)));
    const a = el("a", null, "Search on YouTube"); a.href = "https://www.youtube.com/results?search_query=" + encodeURIComponent(`${it.title} ${it.artist}`); a.target = "_blank"; a.rel = "noopener"; panel.appendChild(a);
  } else { panel.appendChild(el("h2", null, itemName(i))); panel.appendChild(el("p", "muted", "The image is not shown: Are.na images are not stored."));
    if (!it.flag) { const a = el("a", null, "Open on Are.na"); a.href = `https://www.are.na/block/${it.id}`; a.target = "_blank"; a.rel = "noopener"; panel.appendChild(a); } }
  panel.appendChild(el("h3", null, "Recorded aesthetics")); const ch = el("div", "chips"); it.labels.forEach(j => ch.appendChild(chip(j))); panel.appendChild(ch);
  for (const m of ms) { predBlock(m, i);
    const nb = m.nb[i] || []; itemsBlock(nb, `Top matches in ${m.title}`, j => shares(i, j));
    if (!nb.length) panel.appendChild(el("p", "muted", `No retrieval results for this item in ${m.title}.`)); }
  panel.appendChild(el("p", "muted", "✓ shares a recorded aesthetic with the pinned item."));
}
A.set(A.method, false); renderPanel();
</script></body></html>
""".replace("__SEED__", str(SEED))

if __name__ == "__main__":
    main()
