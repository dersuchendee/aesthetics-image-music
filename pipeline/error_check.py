"""Error check (11 December 2026): when M4's first answer is not a recorded aesthetic, is it a method error or a
label problem?

  page     N_PER_SET images of the Commons test set and N_PER_SET Are.na test images (image blocks the content filter
           passed) where M4's first answer (seed 1) is not a recorded aesthetic, in a fixed random order, at most one per
           first recorded aesthetic until each has one -> results/error_check/error_check.html. One image at a time:
           the image (Commons: the thumbnail; Are.na: loaded from Are.na while the page is open, nothing saved), the
           recorded aesthetics and M4's first answer with their definitions from the graph, and as context the top 5
           of the other methods. Two questions: does the recorded aesthetic fit the image (keys 1 yes, 2 partly,
           3 no), and does M4's answer fit it (keys 4 yes, 5 partly, 6 no); x cannot tell. "Download CSV" saves
           error_check.csv: put it next to the page.
  summary  error_check.csv -> results/error_check/summary.json: per set, the answers to each question (blank:
           skipped) and, on the images with both answered, their cross-table (M4 wrong and label right; both fit; ...).

Usage: ../.venv/bin/python error_check.py page|summary
"""
import csv
import hashlib
import json
import os
import random
import sys
from collections import Counter

import numpy as np

from common import KG, R, RESULTS, candidates, items_of, load_scores, write_json

OUT = os.path.join(RESULTS, "error_check")
PAGE, DECISIONS = os.path.join(OUT, "error_check.html"), os.path.join(OUT, "error_check.csv")
N_PER_SET = 30
SETS = {"commons_test": "Commons", "arena_test": "Are.na"}
CONTEXT = [("Linear classifier", "linear", None), ("Gemini", "llm_gemini", None), ("Gemma", "llm_gemma", None),
           ("CLIP prompts", "clip_prompts", None), ("M2: graph projection", "M2", 1)]


def scores(method, item_set, seed):
    try:
        ids, S = load_scores(method, item_set, seed)
    except FileNotFoundError:
        return None
    return {i: S[k] for k, i in enumerate(ids)}


def sample(item_set):
    """[(item, M4 score row)] of M4 errors, N_PER_SET, spread over first recorded aesthetics."""
    from content_filter import sendable
    items = items_of(item_set)
    if item_set == "arena_test":
        ok = sendable(item_set)
        items = [it for it in items if it["id"] in ok]
    m4, pos = scores("M4", item_set, 1), {a: j for j, a in enumerate(candidates())}
    wrong = [it for it in items if int(np.argmax(m4[it["id"]])) not in {pos[a] for a in it["labels"]}]
    random.Random(f"errors:{item_set}").shuffle(wrong)
    pick, used = [], set()
    for it in wrong + wrong:  # first one per first label, then fill
        if len(pick) == N_PER_SET:
            break
        if it in pick or (it["labels"][0] in used and len(used) < len({w["labels"][0] for w in wrong})):
            continue
        pick.append(it)
        used.add(it["labels"][0])
    return [(it, m4[it["id"]]) for it in pick]


def page():
    from rdflib import Graph, URIRef
    from rdflib.namespace import RDFS, SKOS
    from text_embeddings import english
    g = Graph()
    g.parse(KG, format="turtle")
    C = candidates()
    name = {a: english(g, URIRef(R + "aesthetic/" + a), RDFS.label) or a for a in C}
    define = lambda a: english(g, URIRef(R + "aesthetic/" + a), SKOS.definition)[:400]
    rows = []
    for item_set, set_name in SETS.items():
        context = [(n, scores(m, item_set, s)) for n, m, s in CONTEXT]
        for it, row in sample(item_set):
            top = C[int(np.argmax(row))]
            others = [{"method": n, "top": [name[C[j]] for j in np.argsort(-sc[it["id"]], kind="stable")[:5]]}
                      for n, sc in context if sc and it["id"] in sc]
            rows.append({"set": set_name, "id": it["id"],
                         "src": os.path.relpath(it["path"], OUT) if it.get("path") else it["url"],
                         "link": f"https://www.are.na/block/{it['id']}" if item_set == "arena_test" else "",
                         "recorded": [{"name": name[a], "definition": define(a)} for a in it["labels"]],
                         "m4": {"slug": top, "name": name[top], "definition": define(top)},
                         "m4_top": [name[C[j]] for j in np.argsort(-row, kind="stable")[:5]], "others": others,
                         "labels": ";".join(it["labels"])})
    design = hashlib.sha1(json.dumps([(r["set"], r["id"]) for r in rows]).encode()).hexdigest()[:8]
    os.makedirs(OUT, exist_ok=True)
    data = json.dumps({"design": design, "items": rows}, ensure_ascii=False).replace("</", "<\\/")
    with open(PAGE, "w", encoding="utf-8") as f:
        f.write(TEMPLATE.replace("__DATA__", data))
    per_set = ", ".join(f"{n} {sum(r['set'] == n for r in rows)}" for n in SETS.values())
    print(f"{len(rows)} images ({per_set}) -> {PAGE}")


def summary():
    with open(DECISIONS, encoding="utf-8") as f:
        dec = list(csv.DictReader(f))  # a blank answer: skipped (could not judge)
    out = {}
    for set_name in SETS.values():
        rs = [r for r in dec if r["set"] == set_name]
        both = [r for r in rs if r["recorded_fits"] and r["m4_fits"]]
        out[set_name] = {"images": len(rs), "recorded_fits": dict(Counter(r["recorded_fits"] or "skipped" for r in rs)),
                         "m4_fits": dict(Counter(r["m4_fits"] or "skipped" for r in rs)),
                         "both_answered": len(both),
                         "cross": dict(Counter(f"recorded {r['recorded_fits']} / M4 {r['m4_fits']}" for r in both))}
    os.makedirs(OUT, exist_ok=True)
    write_json(os.path.join(OUT, "summary.json"), out)
    print(json.dumps(out, indent=1))


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Error check</title>
<style>
:root { --bg:#fafaf8; --fg:#1d1d1b; --muted:#6b6b66; --line:#deded8; --card:#fff; --accent:#2e6b8b; --chip:#efefea; }
@media (prefers-color-scheme: dark) { :root { --bg:#161615; --fg:#ececea; --muted:#9a9a94; --line:#33332f; --card:#1f1f1d; --accent:#7fb3d0; --chip:#2a2a27; } }
body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.45 system-ui, sans-serif; }
header { position:sticky; top:0; z-index:2; background:var(--bg); border-bottom:1px solid var(--line); padding:10px 16px;
         display:flex; flex-wrap:wrap; gap:10px; align-items:center; }
header b { margin-right:auto; }
button { font:inherit; padding:5px 11px; border:1px solid var(--line); border-radius:6px; background:var(--card); color:var(--fg); cursor:pointer; }
button.on { outline:2px solid var(--accent); border-color:var(--accent); }
main { max-width:1100px; margin:0 auto; padding:16px; display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1.1fr); gap:20px; }
@media (max-width:800px) { main { grid-template-columns:1fr; } }
.pic img { width:100%; max-height:72vh; object-fit:contain; background:#00000010; border-radius:6px; }
.muted { color:var(--muted); font-size:12.5px; } h3 { margin:12px 0 2px; font-size:15px; } .def { font-size:13px; margin:2px 0 6px; }
.q { display:flex; flex-wrap:wrap; gap:6px; align-items:center; margin:4px 0 10px; }
.chip { display:inline-block; padding:1px 7px; margin:2px; border-radius:10px; background:var(--chip); font-size:12.5px; }
table { border-collapse:collapse; font-size:12.5px; margin-top:6px; } td { padding:3px 6px; border-top:1px solid var(--line); vertical-align:top; }
a { color:var(--accent); }
</style></head><body>
<header><b>Error check</b><span id="progress"></span>
<button id="prev">← Back</button><button id="next">Next →</button><button id="dl">Download CSV</button></header>
<p class="muted" style="max-width:1100px;margin:10px auto 0;padding:0 16px">Each image is one where M4's first answer is not
the recorded aesthetic. Judge the image itself. Recorded aesthetic fits the image: 1 yes, 2 partly, 3 no. M4's answer fits
the image: 4 yes, 5 partly, 6 no. x: cannot tell (both). The page moves on when both are answered. At the end, click
"Download CSV" and put error_check.csv next to this page.</p>
<main id="main"></main>
<script>
const DATA = __DATA__;
const KEY = "error-check-" + DATA.design;
const R = [["1", "yes"], ["2", "partly"], ["3", "no"]], M = [["4", "yes"], ["5", "partly"], ["6", "no"]];
let st; try { st = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) { st = {}; }
let at = 0; try { at = Math.min(+localStorage.getItem(KEY + "-at") || 0, DATA.items.length - 1); } catch (e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); localStorage.setItem(KEY + "-at", at); } catch (e) {} };
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const k = it => it.set + "|" + it.id;
const chips = xs => xs.map(x => `<span class="chip">${esc(x)}</span>`).join("");
function render() {
  const it = DATA.items[at], a = st[k(it)] || {};
  const done = DATA.items.filter(x => (st[k(x)] || {}).r && (st[k(x)] || {}).m).length;
  document.getElementById("progress").textContent = `${at + 1} / ${DATA.items.length} (${it.set}) · ${done} done`;
  const btn = (q, opts) => opts.map(([key, v]) => `<button data-q="${q}" data-v="${v}" class="${a[q] === v ? "on" : ""}">${key} · ${v}</button>`).join("");
  document.getElementById("main").innerHTML = `
    <div class="pic"><img src="${esc(it.src)}" alt="" referrerpolicy="no-referrer">
      <p class="muted">${esc(it.set)}${it.link ? ` · <a href="${esc(it.link)}" target="_blank">block on Are.na</a>` : ""}</p></div>
    <div>
      <h3>Recorded: ${it.recorded.map(r => esc(r.name)).join(", ")}</h3>
      ${it.recorded.map(r => `<p class="def">${esc(r.definition || "(no definition)")}</p>`).join("")}
      <div class="q">Fits the image? ${btn("r", R)}</div>
      <h3>M4's first answer: ${esc(it.m4.name)}</h3><p class="def">${esc(it.m4.definition || "(no definition)")}</p>
      <div class="q">Fits the image? ${btn("m", M)}</div>
      <p class="muted">Context, top 5 of each method:</p>
      <table><tr><td><b>M4</b></td><td>${chips(it.m4_top)}</td></tr>
      ${it.others.map(o => `<tr><td><b>${esc(o.method)}</b></td><td>${chips(o.top)}</td></tr>`).join("")}</table>
      ${done === DATA.items.length ? "<p><b>All done, thank you!</b> Click “Download CSV”.</p>" : ""}
    </div>`;
  document.querySelectorAll("button[data-q]").forEach(b => b.onclick = () => answer(b.dataset.q, b.dataset.v));
}
function answer(q, v) {
  const it = DATA.items[at], a = st[k(it)] = st[k(it)] || {};
  a[q] = v;
  if (a.r && a.m && at < DATA.items.length - 1) at++;
  save(); render();
}
document.getElementById("prev").onclick = () => { at = Math.max(0, at - 1); save(); render(); };
document.getElementById("next").onclick = () => { at = Math.min(DATA.items.length - 1, at + 1); save(); render(); };
document.addEventListener("keydown", e => {
  const key = e.key.toLowerCase(), r = R.find(([x]) => x === key), m = M.find(([x]) => x === key);
  if (r) answer("r", r[1]); else if (m) answer("m", m[1]);
  else if (key === "x") { const it = DATA.items[at]; st[k(it)] = {r: "cannot tell", m: "cannot tell"}; if (at < DATA.items.length - 1) at++; save(); render(); }
  else if (e.key === "ArrowLeft") document.getElementById("prev").click(); else if (e.key === "ArrowRight") document.getElementById("next").click();
});
document.getElementById("dl").onclick = () => {
  const lines = ["set,id,labels,m4_answer,recorded_fits,m4_fits"].concat(DATA.items.map(it => {
    const a = st[k(it)] || {};
    return [it.set, it.id, it.labels, it.m4.slug, a.r || "", a.m || ""].join(",");
  }));
  const el = document.createElement("a");
  el.href = URL.createObjectURL(new Blob([lines.join("\\n") + "\\n"], {type: "text/csv"}));
  el.download = "error_check.csv"; el.click();
};
render();
</script></body></html>
"""

if __name__ == "__main__":
    {"page": page, "summary": summary}[sys.argv[1]]()
