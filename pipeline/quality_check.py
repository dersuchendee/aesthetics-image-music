"""Quality check of the evidence (plan section 6.3) -> results/quality_check/.

  page SEED   a hand-check page, quality_check.html, for a fixed sample:
                N_IMAGES Commons test images (half with a recorded label among M1's top 3, half without): M1's top
                aesthetic with the colours and motifs it cites (results/evidence_M1__commons_test__seed{S}.csv),
                and each LLM's top aesthetic with its explanation (llm/{model}__commons_test.jsonl)
                N_SONGS test songs: the descriptors the LLMs got, and their top aesthetic and explanation
              For each cited colour or motif: is it visible in the image? For each explanation: is what it says
              about the image (or the descriptors) true? Yes, partly or no. The page does not show the recorded
              labels. "Download CSV" saves quality_check.csv; put it next to the page.
  auto SEED   the checks that need no person -> auto_checks.json, ablation.csv, retrieval_explanations.csv
                M1         is each cited colour or motif linked to the predicted aesthetic in the graph?
                S0         is each cited sound concept linked to the aesthetic (verified wiki link or training-song
                           link), and does its contribution follow from the song's own descriptor values?
                retrieval  for every query's first match (profile methods): the 5 shared aesthetics that contribute
                           most to the cosine, and how much of it they explain
                ablation   for every Commons test image and test song: the evidence cited for the top aesthetic is
                           removed (the first item, then all 3) and, as a control, one feature that was not cited;
                           the aesthetic's new rank and score. M1 and S0 themselves, and M3 and S3 with only their
                           M1 or S0 part changed (evidence of the component against that of the whole prediction).
  summary     the hand check counted by method and kind of evidence -> summary.csv

Usage: ../.venv/bin/python quality_check.py page|auto SEED
       ../.venv/bin/python quality_check.py summary
"""
import csv
import glob
import json
import os
import random
import sys
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

from common import (AB_FEATURES, FEATURES, KG, LLM, R, RESULTS, VIBE, aesthetic_matrix, arena_ready, candidates,
                    items_of, load_scores, load_vectors, unit, write_json, zscore)

# at most an hour of checking: an image is up to 3 cited features (~5 s each) and 2 explanations (~18 s each),
# about 50 s; a song is 2 explanations against its descriptors, about 40 s -> 40 images + 24 songs, about 50 minutes
N_IMAGES, N_SONGS, TOP_SHARED = 40, 24, 5
OUT = os.path.join(RESULTS, "quality_check")
PAGE, CLICKS, ITEMS = (os.path.join(OUT, n) for n in ("quality_check.html", "quality_check.csv", "items.json"))


def llm_answers(item_set):
    """{model: {id: its last usable answer}}"""
    out = {}
    for path in sorted(glob.glob(os.path.join(LLM, f"*__{item_set}.jsonl"))):
        with open(path, encoding="utf-8") as f:
            out[os.path.basename(path).split("__")[0]] = {e["id"]: e for e in map(json.loads, f) if e["status"] == "ok"}
    return out


def kg_names():
    """({slug: label}, {colour node: hex})"""
    from rdflib import Graph, URIRef
    from rdflib.namespace import RDFS
    from text_embeddings import english
    g = Graph()
    g.parse(KG, format="turtle")
    labels = {s: english(g, URIRef(R + "aesthetic/" + s), RDFS.label) or s for s in candidates()}
    return labels, {str(s): str(h) for s, h in g.subject_objects(URIRef(VIBE + "hexCode"))}


def m1_evidence(seed):
    """{image: {rank: (aesthetic, is_a_label, [(feature node, source, contribution, graph link)])}}"""
    out = defaultdict(dict)
    with open(os.path.join(RESULTS, f"evidence_M1__commons_test__seed{seed}.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            entry = out[r["image"]].setdefault(int(r["rank"]), (r["aesthetic"], r["is_a_label"] == "True", []))
            entry[2].append((R + r["feature"], r["source"], float(r["contribution"]), r["graph_link"] == "True"))
    return out


def page(seed):
    from features import motifs, palettes
    from llm_baseline import song_text
    labels, hexes = kg_names()
    evidence, answers = m1_evidence(seed), llm_answers("commons_test")
    pal, mot = palettes(), motifs()
    rng = random.Random(0)
    pool = [it for it in items_of("commons_test") if 1 in evidence[it["id"]]
            and all(it["id"] in a for a in answers.values())]
    hit = [it for it in pool if any(evidence[it["id"]][k][1] for k in evidence[it["id"]])]
    miss = [it for it in pool if it not in hit]
    n_hit = min(len(hit), max(N_IMAGES // 2, N_IMAGES - len(miss)))
    sample = rng.sample(hit, n_hit) + rng.sample(miss, min(len(miss), N_IMAGES - n_hit))
    rng.shuffle(sample)
    ids = {it["id"] for it in sample}
    with open(os.path.join(FEATURES, "commons_motifs.csv"), encoding="utf-8") as f:
        boxes = {(r["id"], r["motif"]): [float(v) for v in r["box"].split()] for r in csv.DictReader(f)
                 if r["id"] in ids and r["box"]}
    groups = []
    for it in sample:
        aesthetic, _, feats = evidence[it["id"]][1]
        share = dict(pal.get(it["id"], []))
        score = {n: (s, src) for n, s, src in mot.get(it["id"], [])}
        w, h = Image.open(it["path"]).size
        rows = []
        for node, source, _, _ in feats:
            name = node.rsplit("/", 1)[1].replace("-", " ")
            if source == "colour":
                rows.append({"what": node, "kind": "colour", "text": f"colour: {name}",
                             "detail": f"{share.get(node, 0):.0%} of the image", "hex": hexes.get(node, "")})
            else:
                s, src = score.get(node, (0, source))
                row = {"what": node, "kind": f"motif ({src})", "text": f"motif: {name}",
                       "detail": f"detector score {s:.2f}" if src == "owlv2" else "recognised by CLIP"}
                box = boxes.get((it["id"], node))
                if box:  # the detector's box, in the thumbnail's pixels (plan 6.3: shown with the image)
                    x0, y0, x1, y1 = max(box[0], 0), max(box[1], 0), min(box[2], w), min(box[3], h)
                    row.update(box=[round(x0), round(y0), round(x1), round(y1)], n=sum("box" in x for x in rows) + 1)
                rows.append(row)
        cards = [{"method": "M1", "aesthetic": labels[aesthetic], "rows": rows}]
        for model, ans in answers.items():
            e = ans[it["id"]]
            cards.append({"method": model, "aesthetic": labels[e["matched"][0]],
                          "rows": [{"what": "explanation", "kind": "explanation (image)", "text": e["explanation"]}]})
        palette = [{"hex": hexes.get(n, ""), "name": n.rsplit("/", 1)[1].replace("-", " "), "share": round(p, 3)}
                   for n, p in sorted(share.items(), key=lambda x: -x[1])]
        groups.append({"item": it["id"], "kind": "image", "src": os.path.relpath(it["path"], OUT), "w": w, "h": h,
                       "palette": palette, "cards": cards})
    song_answers = llm_answers("songs_test")
    with open(AB_FEATURES, encoding="utf-8") as f:
        ab = {r["song_key"]: r for r in csv.DictReader(f)}
    songs = [it for it in items_of("songs_test") if song_answers and all(it["id"] in a for a in song_answers.values())]
    for it in rng.sample(songs, min(N_SONGS, len(songs))):
        cards = [{"method": model, "aesthetic": labels[ans[it["id"]]["matched"][0]],
                  "rows": [{"what": "explanation", "kind": "explanation (song)", "text": ans[it["id"]]["explanation"]}]}
                 for model, ans in song_answers.items()]
        groups.append({"item": it["id"], "kind": "song", "descriptors": song_text(ab[it["id"]]), "cards": cards})
    os.makedirs(OUT, exist_ok=True)
    write_json(ITEMS, groups)
    with open(PAGE, "w", encoding="utf-8") as f:
        f.write(TEMPLATE.replace("__DATA__", json.dumps(groups, ensure_ascii=False).replace("</", "<\\/")))
    n_rows = sum(len(c["rows"]) for g in groups for c in g["cards"])
    print(f"{sum(g['kind'] == 'image' for g in groups)} images ({n_hit} with a label in M1's top 3), "
          f"{sum(g['kind'] == 'song' for g in groups)} songs, {n_rows} questions; LLMs: {', '.join(answers) or 'none yet'}"
          f" -> {PAGE}")


def summary():
    with open(ITEMS, encoding="utf-8") as f:
        kind = {(g["item"], c["method"], r["what"]): r["kind"] for g in json.load(f) for c in g["cards"] for r in c["rows"]}
    counts = defaultdict(Counter)
    with open(CLICKS, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k = kind.get((r["item"], r["method"], r["what"]))
            if k:
                counts[(r["method"], k)][r["decision"]] += 1
    rows = []
    for (method, k), c in sorted(counts.items()):
        n = sum(c.values())
        rows.append({"method": method, "evidence": k, "checked": n, "yes": c["yes"], "partly": c["partly"],
                     "no": c["no"], "share_yes": round(c["yes"] / n, 3), "share_yes_or_partly":
                     round((c["yes"] + c["partly"]) / n, 3)})
    with open(os.path.join(OUT, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['method']:12s} {r['evidence']:22s} {r['checked']:4d} checked: yes {r['share_yes']:.0%}, "
              f"yes or partly {r['share_yes_or_partly']:.0%}")
    print(f"{len(kind)} questions on the page, "
          f"{sum(sum(c.values()) for c in counts.values())} answered")


def rank_of(row, j):
    return int((row > row[j]).sum() + (row[:j] == row[j]).sum()) + 1  # 1 = best; ties by candidate order


def ablate(rows_out, method, item, j, name_j, cited, others, row_of, combined=None, rng=None):
    """Rows for removing the first cited feature, all cited ones, and one feature not cited (control): the rank
    and score of candidate j (named name_j) before and after."""
    full = row_of(set())
    conditions = [("first cited", {cited[0]}), ("all cited", set(cited))]
    if others:
        conditions.append(("one not cited", {rng.choice(sorted(others))}))
    for name, drop in conditions:
        row = row_of(drop)
        rows_out.append([method, item, name_j, name, len(drop), rank_of(full, j), rank_of(row, j),
                         round(float(full[j]), 4), round(float(row[j]), 4)])
        if combined is not None:
            whole, part = combined
            before, after = whole(full), whole(row)
            rows_out.append([part, item, name_j, name, len(drop), rank_of(before, j), rank_of(after, j),
                             round(float(before[j]), 4), round(float(after[j]), 4)])


def auto(seed):
    from features import Descriptors, motifs, palettes
    from image_graph import weighted_mean
    from music_graph import MAPPING, link_weights, s0_scores, value
    import retrieval
    os.makedirs(OUT, exist_ok=True)
    report, ab_rows, rng = {}, [], random.Random(seed)
    cand = candidates()

    # M1: graph links of the cited evidence (already in the evidence file) and ablation, M3 alongside
    evidence = m1_evidence(seed)
    links = [(src, link) for e in evidence.values() for _, _, feats in e.values() for _, src, _, link in feats]
    report["M1_cited_features_linked_to_the_aesthetic"] = {
        "all": round(np.mean([l for _, l in links]), 3) if links else None,
        **{src: round(np.mean([l for s, l in links if s == src]), 3) for src in sorted({s for s, _ in links})}}
    with open(os.path.join(RESULTS, f"selection_image_graph_seed{seed}.json"), encoding="utf-8") as f:
        sel = json.load(f)
    w, lam = sel["M1_motif_weight"], sel["M3_projection_weight"]
    vec = load_vectors(seed)
    A = aesthetic_matrix(vec)
    centre = np.load(os.path.join(RESULTS, f"m1_centre_seed{seed}.npy"))  # zeros when M1 is not centred
    pal, mot = palettes(), motifs()
    items = items_of("commons_test")
    ids2, S2 = load_scores("M2", "commons_test", seed)
    m2 = dict(zip(ids2, S2))
    for it in items:
        p, m = pal.get(it["id"], []), mot.get(it["id"], [])
        feats = {n: (1 - w) * x for n, x in p if n in vec} | {n: w * s for n, s, _ in m if n in vec}
        if not feats:
            continue
        row_of = lambda drop: unit((1 - w) * weighted_mean([x for x in p if x[0] not in drop], vec, A.shape[1]) +
                                   w * weighted_mean([x for x in m if x[0] not in drop], vec, A.shape[1])) @ A.T - centre
        m3 = lambda row: ((1 - lam) * zscore(row[None]) + lam * zscore(m2[it["id"]][None]))[0]
        for method, top in (("M1", lambda: int(np.argmax(row_of(set())))), ("M3", lambda: int(np.argmax(m3(row_of(set())))))):
            j = top()
            contrib = sorted(feats, key=lambda n: -feats[n] * float(unit(vec[n]) @ A[j]))[:3]
            if method == "M1":
                ablate(ab_rows, "M1", it["id"], j, cand[j], contrib, set(feats) - set(contrib), row_of, rng=rng)
            else:
                ablate(ab_rows, "M1 part of M3", it["id"], j, cand[j], contrib, set(feats) - set(contrib), row_of,
                       combined=(m3, "M3"), rng=rng)

    # S0: cited concepts linked and consistent with the song's values; ablation, S3 alongside
    with open(MAPPING, encoding="utf-8") as f:
        concepts = list(csv.DictReader(f))
    W = link_weights(concepts)
    train = items_of("songs_train")
    desc = Descriptors(train)
    values = lambda its: np.array([[value(desc.raw_row(i["id"]), c) for c in concepts] for i in its])
    centre = values(train).mean(0)
    songs = items_of("songs_test")
    V = dict(zip([s["id"] for s in songs], values(songs) - centre))
    k_of, pos = {c["label"]: k for k, c in enumerate(concepts)}, {a: j for j, a in enumerate(cand)}
    linked = consistent = n = 0
    with open(os.path.join(RESULTS, "evidence_S0__songs_test.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            j, k = pos[r["aesthetic"]], k_of[r["concept"]]
            n += 1
            linked += W[j, k] > 0
            consistent += abs(W[j, k] * V[r["song"]][k] / W[j].sum() - float(r["contribution"])) < 1e-3
    report["S0_cited_concepts"] = {"rows": n, "linked_to_the_aesthetic": round(linked / n, 3) if n else None,
                                   "contribution_matches_the_song_values": round(consistent / n, 3) if n else None}
    with open(os.path.join(RESULTS, f"selection_S3_seed{seed}.json"), encoding="utf-8") as f:
        mu = json.load(f)["S2_weight"]
    ids2, S2s = load_scores("S2", "songs_test", seed)
    s2 = dict(zip(ids2, S2s))
    for it in songs:
        v = V[it["id"]]
        row_of = lambda drop: s0_scores(np.where(np.isin(np.arange(len(v)), list(drop)), 0, v)[None], W)[0]
        s3 = lambda row: ((1 - mu) * zscore(row[None]) + mu * zscore(s2[it["id"]][None]))[0]
        for method, row_top in (("S0", row_of(set())), ("S3", s3(row_of(set())))):
            j = int(np.argmax(row_top))
            linked_k = [k for k in np.nonzero(W[j])[0]]
            if not linked_k:
                continue
            contrib = sorted(linked_k, key=lambda k: -W[j, k] * v[k])[:3]
            others = (set(linked_k) - set(contrib)) or (set(range(len(v))) - set(contrib))  # control: linked if any
            if method == "S0":
                ablate(ab_rows, "S0", it["id"], j, cand[j], contrib, others, row_of, rng=rng)
            else:
                ablate(ab_rows, "S0 part of S3", it["id"], j, cand[j], contrib, others, row_of, combined=(s3, "S3"),
                       rng=rng)
    with open(os.path.join(OUT, "ablation.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["method", "item", "aesthetic", "removed", "features_removed", "rank_before", "rank_after",
                     "score_before", "score_after"])
        wr.writerows(ab_rows)
    by = defaultdict(list)
    for r in ab_rows:
        by[(r[0], r[3])].append(r)
    report["ablation"] = {f"{m} | {c}": {"items": len(rs), "rank_worse": round(np.mean([r[6] > r[5] for r in rs]), 3),
                                         "median_rank_before": float(np.median([r[5] for r in rs])),
                                         "median_rank_after": float(np.median([r[6] for r in rs])),
                                         "mean_score_change": round(float(np.mean([r[8] - r[7] for r in rs])), 4)}
                          for (m, c), rs in sorted(by.items())}

    # retrieval: how much of each first match the shared aesthetics explain
    with open(os.path.join(RESULTS, f"retrieval__seed{seed}.json"), encoding="utf-8") as f:
        chosen = json.load(f)["normalisation"]
    image_sets = ["commons_test"] + (["arena_test"] if arena_ready() else [])
    expl, shares = [], defaultdict(list)
    for name, (img_m, song_m, seeded) in retrieval.PROFILES.items():
        f = retrieval.NORMS[chosen[name]]
        Ps = f(retrieval.profile(song_m, "songs_test", seeded, seed, songs))
        for s in image_sets:
            images = items_of(s)
            Pi = f(retrieval.profile(img_m, s, seeded, seed, images))
            for direction, (Q, C, qi, ci) in {f"{s}->songs": (Pi, Ps, images, songs),
                                              f"songs->{s}": (Ps, Pi, songs, images)}.items():
                first = np.argmax(Q @ C.T, axis=1)
                for q, c, row_q in zip(qi, first, Q):
                    parts = row_q * C[c]
                    cos = parts.sum()
                    top = np.argsort(-parts)[:TOP_SHARED]
                    share = float(parts[top].sum() / cos) if cos > 0 else None
                    if share is not None:
                        shares[f"{name} | {direction}"].append(share)
                    expl.append([name, direction, q["id"], ci[c]["id"], round(float(cos), 4),
                                 "; ".join(f"{cand[j]} {parts[j]:.3f}" for j in top), "" if share is None else round(share, 3)])
    with open(os.path.join(OUT, "retrieval_explanations.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["method", "direction", "query", "first_match", "cosine", f"top_{TOP_SHARED}_shared_aesthetics",
                     "share_of_cosine"])
        wr.writerows(expl)
    report[f"retrieval_share_of_cosine_explained_by_top_{TOP_SHARED}_shared_aesthetics"] = {
        k: round(float(np.median(v)), 3) for k, v in sorted(shares.items())}
    write_json(os.path.join(OUT, "auto_checks.json"), report)
    print(json.dumps(report, indent=1))


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Quality check</title>
<style>
:root { --bg:#fafaf8; --fg:#1d1d1b; --muted:#6b6b66; --line:#deded8; --card:#fff; --yes:#2e8b57; --partly:#e0a100; --no:#d23b2a; }
@media (prefers-color-scheme: dark) { :root { --bg:#161615; --fg:#ececea; --muted:#9a9a94; --line:#33332f; --card:#1f1f1d; } }
body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.45 system-ui, sans-serif; }
header { position:sticky; top:0; z-index:2; background:var(--bg); border-bottom:1px solid var(--line); padding:10px 16px;
         display:flex; flex-wrap:wrap; gap:10px; align-items:center; }
header b { margin-right:auto; }
button, select { font:inherit; padding:4px 10px; border:1px solid var(--line); border-radius:6px; background:var(--card); color:var(--fg); cursor:pointer; }
.help { padding:10px 16px; color:var(--muted); max-width:960px; margin:0; }
section { display:grid; grid-template-columns:minmax(220px, 360px) 1fr; gap:16px; padding:16px; border-bottom:1px solid var(--line); }
@media (max-width: 720px) { section { grid-template-columns:1fr; } }
section img { width:100%; max-height:360px; object-fit:contain; background:#00000010; border-radius:6px; }
.pic { position:relative; align-self:start; justify-self:start; max-width:100%; }
.pic img { display:block; width:auto; height:auto; max-width:100%; max-height:360px; }
.box { position:absolute; border:2px solid #ffcc00; box-shadow:0 0 0 1px #0009; pointer-events:none; }
.box i, .bn { background:#ffcc00; color:#000; font:600 11px/1.4 system-ui, sans-serif; font-style:normal; padding:0 4px; border-radius:2px; }
.box i { position:absolute; top:-2px; left:-2px; }
.pal { display:flex; flex-wrap:wrap; gap:4px 10px; margin-top:6px; font-size:12px; color:var(--muted); }
pre { margin:0; font:12px/1.4 ui-monospace, monospace; white-space:pre-wrap; color:var(--muted); }
.card { border:1px solid var(--line); background:var(--card); border-radius:8px; padding:8px 10px; margin-bottom:8px; }
.card h3 { margin:0 0 6px; font-size:14px; } .card h3 span { color:var(--muted); font-weight:normal; }
.row { display:flex; flex-wrap:wrap; gap:8px; align-items:center; padding:4px 0; border-top:1px dashed var(--line); }
.row .t { flex:1; min-width:200px; } .row .d { color:var(--muted); font-size:12px; }
.sw { display:inline-block; width:14px; height:14px; border-radius:3px; border:1px solid var(--line); vertical-align:-2px; margin-right:4px; }
.row button.on[data-v=yes] { background:var(--yes); color:#fff; } .row button.on[data-v=partly] { background:var(--partly); color:#fff; }
.row button.on[data-v=no] { background:var(--no); color:#fff; }
</style></head><body>
<header><b>Quality check</b><span id="progress"></span>
<select id="show"><option value="all">everything</option><option value="todo">not finished</option></select>
<button id="dl">Download CSV</button>
<label><button id="ldbtn" type="button">Load CSV</button><input type="file" id="ld" accept=".csv" hidden></label></header>
<p class="help">Each image (or song) shows what the methods predicted and the evidence they give. For a <b>colour or motif</b>: is it visible in the image? (Yellow numbered boxes show where the detector found an object motif; under the image is the palette extracted from it.) For an <b>explanation</b>: is what it says about the image (for songs: about the descriptors) true? Answer <b>yes</b>, <b>partly</b> or <b>no</b>; judge the evidence, not whether the aesthetic is right. Your answers stay in this browser; use <b>Download CSV</b> and put quality_check.csv next to this page.</p>
<main id="main"></main>
<script>
const DATA = __DATA__;
const KEY = "quality-check-v1";
let st; try { st = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) { st = {}; }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) {} };
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const keys = g => g.cards.flatMap(c => c.rows.map(r => g.item + "|" + c.method + "|" + r.what));
const total = DATA.reduce((a, g) => a + keys(g).length, 0);
function render() {
  const main = document.getElementById("main"), show = document.getElementById("show").value;
  main.innerHTML = "";
  for (const g of DATA) {
    if (show === "todo" && keys(g).every(k => st[k])) continue;
    const s = document.createElement("section");
    const pct = (v, d) => (100 * v / d).toFixed(2) + "%";
    const boxes = g.kind === "image" ? g.cards[0].rows.filter(r => r.box).map(r => `<span class="box" style="left:${pct(r.box[0], g.w)};top:${pct(r.box[1], g.h)};width:${pct(r.box[2] - r.box[0], g.w)};height:${pct(r.box[3] - r.box[1], g.h)}"><i>${r.n}</i></span>`).join("") : "";
    const left = g.kind === "image" ? `<div><div class="pic"><img loading="lazy" src="${esc(g.src)}" alt="">${boxes}</div><div class="pal">${g.palette.map(c => `<span><span class="sw" style="background:${esc(c.hex)}"></span>${esc(c.name)} ${Math.round(100 * c.share)}%</span>`).join("")}</div></div>` : `<div><b>Song descriptors</b><pre>${esc(g.descriptors)}</pre></div>`;
    s.innerHTML = left + `<div>${g.cards.map(c => `<div class="card"><h3>${esc(c.aesthetic)} <span>· ${esc(c.method)}</span></h3>${c.rows.map(r => {
      const k = g.item + "|" + c.method + "|" + r.what;
      return `<div class="row" data-k="${esc(k)}"><div class="t">${r.hex ? `<span class="sw" style="background:${esc(r.hex)}"></span>` : ""}${r.box ? `<span class="bn">${r.n}</span> ` : ""}${esc(r.text)} ${r.detail ? `<span class="d">(${esc(r.detail)})</span>` : ""}</div>${["yes", "partly", "no"].map(v => `<button data-v="${v}" class="${st[k] === v ? "on" : ""}">${v}</button>`).join("")}</div>`;
    }).join("")}</div>`).join("")}</div>`;
    s.querySelectorAll(".row").forEach(row => row.querySelectorAll("button").forEach(b => b.addEventListener("click", () => {
      const k = row.dataset.k;
      if (st[k] === b.dataset.v) delete st[k]; else st[k] = b.dataset.v;
      row.querySelectorAll("button").forEach(x => x.classList.toggle("on", st[k] === x.dataset.v));
      save(); progress();
    })));
    main.appendChild(s);
  }
  progress();
}
function progress() { document.getElementById("progress").textContent = `${Object.keys(st).length} of ${total} answered`; }
document.getElementById("dl").onclick = () => {
  const q = v => `"${String(v).replace(/"/g, '""')}"`;
  const rows = [["item", "method", "what", "decision"]];
  for (const [k, d] of Object.entries(st)) { const [i, m, ...w] = k.split("|"); rows.push([i, m, w.join("|"), d]); }
  const blob = new Blob([rows.map(r => r.map(q).join(",")).join("\\n") + "\\n"], {type: "text/csv"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "quality_check.csv"; a.click();
};
document.getElementById("ldbtn").onclick = () => document.getElementById("ld").click();
document.getElementById("ld").onchange = async e => {
  const text = await e.target.files[0].text();
  st = {};
  for (const line of text.split(/\\r?\\n/).slice(1)) {
    const m = line.match(/^"((?:[^"]|"")*)","((?:[^"]|"")*)","((?:[^"]|"")*)","((?:[^"]|"")*)"$/);
    if (m) st[[m[1], m[2], m[3]].map(x => x.replace(/""/g, '"')).join("|")] = m[4];
  }
  save(); render();
};
document.getElementById("show").addEventListener("input", render);
render();
</script></body></html>
"""

if __name__ == "__main__":
    {"page": lambda: page(int(sys.argv[2])), "auto": lambda: auto(int(sys.argv[2])), "summary": summary}[sys.argv[1]]()
