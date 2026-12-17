"""Are.na pairing check (11 December 2026): does an Are.na image fit the aesthetic its channel was matched to?

The Are.na label of an image is the aesthetic its channel was matched to (data/arena/channel_aesthetic.csv), not a
judgement of the image. This check measures how often the pairing holds.

  page     PER_AESTHETIC pairs (image, aesthetic) for each Are.na aesthetic, drawn in a fixed random order from the
           LLM sample (common.llm_items: only images the content filter did not flag) -> data/arena/handcheck/
           pairing_check.html. One pair at a time: the image (loaded from Are.na when the page is open, like
           browsing the site; nothing is saved), its block title and channel, the aesthetic and its definition from
           the graph. Keys 1 fits, 2 partly, 3 does not fit, x cannot tell; "Download CSV" saves pairing_check.csv:
           put it next to the page.
  summary  pairing_check.csv (only pairs whose image is still an Are.na test item: image blocks since 11 December)
           -> results/arena_pairing_check.json: the share of each answer, and the reciprocal rank
           of the pair's aesthetic for each method (seed 1), by answer: do the methods fail where the pairing fails?

Usage: ../.venv/bin/python arena_pairing_check.py page|summary
"""
import csv
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict

import numpy as np

from common import DATA, KG, R, RESULTS, candidates, items_of, llm_items, load_scores, write_json

HANDCHECK = os.path.join(DATA, "arena", "handcheck")
PAGE, DECISIONS = os.path.join(HANDCHECK, "pairing_check.html"), os.path.join(HANDCHECK, "pairing_check.csv")
PER_AESTHETIC = 2
METHODS = [("M4", "M4", 1), ("CLIP + graph smoothing", "clip_graph", 1), ("CLIP prompts", "clip_prompts", None),
           ("Linear classifier", "linear", None), ("M2", "M2", 1), ("Gemini", "llm_gemini", None),
           ("Gemma", "llm_gemma", None)]
ANSWERS = {"1": "fits", "2": "partly", "3": "does not fit", "x": "cannot tell"}


def pairs():
    """[(item, aesthetic)], PER_AESTHETIC per aesthetic, fixed random order."""
    items = llm_items("arena_test")
    out = []
    for a in sorted({a for it in items for a in it["labels"]}):
        have = [it for it in items if a in it["labels"]]
        random.Random(f"pairing:{a}").shuffle(have)
        out += [(it, a) for it in have[:PER_AESTHETIC]]
    random.Random("pairing").shuffle(out)
    return out


def page():
    from rdflib import Graph, URIRef
    from rdflib.namespace import RDFS, SKOS
    from text_embeddings import english
    g = Graph()
    g.parse(KG, format="turtle")
    with open(os.path.join(DATA, "arena", "channels.csv"), encoding="utf-8") as f:
        channels = {r["channel_id"]: r for r in csv.DictReader(f)}
    with open(os.path.join(DATA, "arena", "channel_aesthetic.csv"), encoding="utf-8") as f:
        matched = {(r["channel_id"], r["aesthetic"]) for r in csv.DictReader(f)}
    title, where = {}, defaultdict(list)
    with open(os.path.join(DATA, "arena", "placements.csv"), encoding="utf-8") as f:
        for p in csv.DictReader(f):
            title.setdefault(p["item_id"], p["title"])
            where[p["item_id"]].append(p["channel_id"])
    rows = []
    for n, (it, a) in enumerate(pairs(), 1):
        s = URIRef(R + "aesthetic/" + a)
        chans = [channels[c] for c in dict.fromkeys(where[it["id"]]) if (c, a) in matched and c in channels]
        rows.append({"n": n, "id": it["id"], "aesthetic": a, "src": it["url"],
                     "link": f"https://www.are.na/block/{it['id']}", "title": title.get(it["id"], ""),
                     "channels": [{"title": c["title"], "link": f"https://www.are.na/channel/{c['slug']}"} for c in chans],
                     "name": english(g, s, RDFS.label) or a, "definition": english(g, s, SKOS.definition)[:600]})
    design = hashlib.sha1(json.dumps([(r["id"], r["aesthetic"]) for r in rows]).encode()).hexdigest()[:8]
    os.makedirs(HANDCHECK, exist_ok=True)
    data = json.dumps({"design": design, "pairs": rows}, ensure_ascii=False).replace("</", "<\\/")
    with open(PAGE, "w", encoding="utf-8") as f:
        f.write(TEMPLATE.replace("__DATA__", data))
    print(f"{len(rows)} pairs ({PER_AESTHETIC} per aesthetic) -> {PAGE}")


def summary():
    with open(DECISIONS, encoding="utf-8") as f:
        dec = [r for r in csv.DictReader(f) if r["answer"]]
    test = {it["id"] for it in items_of("arena_test")}
    dec = [r for r in dec if r["id"] in test]
    count = Counter(r["answer"] for r in dec)
    pos = {a: j for j, a in enumerate(candidates())}
    out = {"pairs": len(dec), "answers": {k: count[k] for k in ANSWERS.values()},
           "share": {k: round(count[k] / len(dec), 3) for k in ANSWERS.values()}, "reciprocal_rank": {}}
    for name, method, seed in METHODS:
        try:
            ids, S = load_scores(method, "arena_test", seed)
        except FileNotFoundError:
            continue
        row = {i: k for k, i in enumerate(ids)}
        by = defaultdict(list)
        for r in dec:
            if r["id"] in row:
                s = S[row[r["id"]]]
                rank = 1 + int((s > s[pos[r["aesthetic"]]]).sum())
                by[r["answer"]].append(1 / rank)
        out["reciprocal_rank"][name] = {k: {"pairs": len(v), "mean": round(float(np.mean(v)), 3)} for k, v in by.items()}
    path = os.path.join(RESULTS, "arena_pairing_check.json")
    write_json(path, out)
    print(json.dumps(out["share"]), "->", path)


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Are.na pairing check</title>
<style>
:root { --bg:#fafaf8; --fg:#1d1d1b; --muted:#6b6b66; --line:#deded8; --card:#fff; --accent:#2e6b8b; }
@media (prefers-color-scheme: dark) { :root { --bg:#161615; --fg:#ececea; --muted:#9a9a94; --line:#33332f; --card:#1f1f1d; --accent:#7fb3d0; } }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.45 system-ui, sans-serif; }
header { position:sticky; top:0; background:var(--bg); border-bottom:1px solid var(--line); padding:10px 16px;
         display:flex; flex-wrap:wrap; gap:10px; align-items:center; z-index:2; }
header b { margin-right:auto; }
button { font:inherit; padding:6px 12px; border:1px solid var(--line); border-radius:6px; background:var(--card); color:var(--fg); cursor:pointer; }
button.on { border-color:var(--accent); outline:2px solid var(--accent); }
main { max-width:980px; margin:0 auto; padding:16px; display:grid; grid-template-columns:minmax(0,1.1fr) minmax(0,1fr); gap:20px; }
@media (max-width:760px) { main { grid-template-columns:1fr; } }
.pic img { width:100%; max-height:70vh; object-fit:contain; background:#00000010; border-radius:6px; }
.muted { color:var(--muted); font-size:13px; } h2 { margin:0 0 6px; } .def { font-size:14px; }
.answers { display:grid; gap:8px; margin:14px 0; } .answers button { text-align:left; }
a { color:var(--accent); }
</style></head><body>
<header><b>Are.na pairing check</b><span id="progress"></span>
<button id="prev">← Back</button><button id="next">Next →</button><button id="dl">Download CSV</button></header>
<p class="muted" style="max-width:980px;margin:10px auto 0;padding:0 16px">Does the image fit the aesthetic its channel
was matched to? Judge the image, not the channel. Keys: 1 fits, 2 partly, 3 does not fit, x cannot tell (for example,
the image does not load). Answers stay in this browser; at the end, click "Download CSV" and put pairing_check.csv next
to this page.</p>
<main id="main"></main>
<script>
const DATA = __DATA__;
const KEY = "arena-pairing-check-" + DATA.design;
const ANSWERS = [["1", "fits"], ["2", "partly"], ["3", "does not fit"], ["x", "cannot tell"]];
let st; try { st = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) { st = {}; }
let at = 0; try { at = Math.min(+localStorage.getItem(KEY + "-at") || 0, DATA.pairs.length - 1); } catch (e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); localStorage.setItem(KEY + "-at", at); } catch (e) {} };
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const k = p => p.id + "|" + p.aesthetic;
function render() {
  const p = DATA.pairs[at], done = DATA.pairs.filter(q => st[k(q)]).length;
  document.getElementById("progress").textContent = `${at + 1} / ${DATA.pairs.length} · ${done} answered`;
  const chans = p.channels.map(c => `<a href="${esc(c.link)}" target="_blank">${esc(c.title)}</a>`).join(", ");
  document.getElementById("main").innerHTML = `
    <div class="pic"><img src="${esc(p.src)}" alt="" referrerpolicy="no-referrer">
      <p class="muted">${esc(p.title || "(no title)")} · <a href="${esc(p.link)}" target="_blank">block on Are.na</a></p></div>
    <div><p class="muted">Channel: ${chans || "—"}</p><h2>${esc(p.name)}</h2><p class="def">${esc(p.definition || "(no definition in the graph)")}</p>
      <div class="answers">${ANSWERS.map(([key, a]) => `<button data-a="${a}" class="${st[k(p)] === a ? "on" : ""}">${key} · ${a}</button>`).join("")}</div>
      ${done === DATA.pairs.length ? "<p><b>All pairs answered, thank you!</b> Click “Download CSV”.</p>" : ""}</div>`;
  document.querySelectorAll(".answers button").forEach(b => b.onclick = () => answer(b.dataset.a));
}
function answer(a) { st[k(DATA.pairs[at])] = a; if (at < DATA.pairs.length - 1) at++; save(); render(); }
document.getElementById("prev").onclick = () => { at = Math.max(0, at - 1); save(); render(); };
document.getElementById("next").onclick = () => { at = Math.min(DATA.pairs.length - 1, at + 1); save(); render(); };
document.addEventListener("keydown", e => { const a = ANSWERS.find(([key]) => key === e.key.toLowerCase()); if (a) answer(a[1]);
  if (e.key === "ArrowLeft") document.getElementById("prev").click(); if (e.key === "ArrowRight") document.getElementById("next").click(); });
document.getElementById("dl").onclick = () => {
  const lines = ["id,aesthetic,answer"].concat(DATA.pairs.map(p => [p.id, p.aesthetic, st[k(p)] || ""].join(",")));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\\n") + "\\n"], {type: "text/csv"}));
  a.download = "pairing_check.csv"; a.click();
};
render();
</script></body></html>
"""

if __name__ == "__main__":
    {"page": page, "summary": summary}[sys.argv[1]]()
