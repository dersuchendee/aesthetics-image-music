"""Near-synonym motif nodes in the graph: candidate pairs for a hand check, then SKOS links.

The graph has many motif nodes that name the same thing ("anarchy symbol (Ⓐ)" / "anarchy symbols", "mohawks" /
"mohawk hairstyles"); each is linked to different aesthetics, so their RDF2Vec vectors do not meet.

Candidates (all vibe:Motif nodes):
  rules       the same key after normalisation: lower case, punctuation to spaces, British to American spelling,
              WordNet noun lemma per word (plurals meet), articles and "of" dropped, generic trailing words
              (GENERIC) dropped; an "x or y" label also offers x and y as keys
  similarity  CLIP text cosine of the labels >= SIM, or >= CO_SIM when the two motifs are also detected on the
              same images (at least CO_MIN images, Jaccard >= CO_JACCARD; Commons and Are.na motif features)
A pair whose labels differ only in spelling, plural, articles or spacing is near-certain and starts as "same" on
the page; the rest start as "different".

  page   -> data/kg/handcheck/motif_pairs.csv (all pairs) and motif_pairs.html (click: same, double click: related,
            nothing: different)
  links  data/kg/handcheck/motif_pairs_decisions.csv (downloaded from the page) -> data/kg/motif_matches.ttl:
         skos:closeMatch for "same", skos:relatedMatch for "related". Nothing reads this file yet: the RDF2Vec
         retrain that would use it waits for a go-ahead.

Usage: ../.venv/bin/python motif_matches.py page|links
"""
import collections
import csv
import itertools
import json
import os
import re
import sys

import numpy as np
from nltk.corpus import wordnet as wn
from rdflib import RDF, Graph, Literal, URIRef
from rdflib.namespace import RDFS, SKOS

from common import DATA, FEATURES, KG, R, VIBE, unit

SIM, CO_SIM, CO_JACCARD, CO_MIN = 0.92, 0.80, 0.3, 3
GENERIC = {"style", "aesthetic", "design", "motif", "imagery", "element", "look", "theme", "inspired", "hairstyle",
           "pattern"}
SPELLING = {"colour": "color", "colours": "colors", "grey": "gray", "jewellery": "jewelry"}
HANDCHECK = os.path.join(DATA, "kg", "handcheck")
PAIRS = os.path.join(HANDCHECK, "motif_pairs.csv")
PAGE = os.path.join(HANDCHECK, "motif_pairs.html")
DECISIONS = os.path.join(HANDCHECK, "motif_pairs_decisions.csv")
OUT = os.path.join(DATA, "kg", "motif_matches.ttl")


def lemma(w):
    return wn.morphy(w, wn.NOUN) or w


def words(text):
    return [SPELLING.get(w, w) for w in re.sub(r"[^a-z0-9]+", " ", text.lower()).split()]


def surface(text):
    """The label without spelling, plural, article and spacing differences."""
    return "".join(lemma(w) for w in words(text) if w not in ("the", "a", "an")).rstrip("s")


def keys(text):
    ws = words(text)
    parts = [ws]
    if "or" in ws:  # "x or y" offers x and y
        i = ws.index("or")
        parts += [ws[:i], ws[i + 1:]]
    out = set()
    for p in parts:
        k = [lemma(w) for w in p if w not in ("the", "a", "an", "of")]
        while k and k[-1] in GENERIC:
            k = k[:-1]
        if k:
            out.add(" ".join(k))
    return out


def candidates():
    g = Graph()
    g.parse(KG, format="turtle")
    nodes = sorted(str(s) for s in g.subjects(RDF.type, URIRef(VIBE + "Motif")))
    label = {n: str(g.value(URIRef(n), RDFS.label) or n.rsplit("/", 1)[1].replace("-", " ")) for n in nodes}
    aes = collections.defaultdict(set)
    for a in g.subjects(URIRef(VIBE + "forAesthetic"), None):
        if "/assoc/motif/" in str(a):
            for ae in g.objects(a, URIRef(VIBE + "forAesthetic")):
                for en in g.objects(a, URIRef(VIBE + "withEntity")):
                    aes[str(en)].add(str(ae).rsplit("/", 1)[1])
    pairs = {}
    by_key = collections.defaultdict(set)
    for n in nodes:
        for k in keys(label[n]):
            by_key[k].add(n)
    for k, ns in by_key.items():
        for a, b in itertools.combinations(sorted(ns), 2):
            pairs.setdefault((a, b), k)

    from clip_model import Clip
    E = unit(Clip().texts([label[n] for n in nodes]))
    S = E @ E.T
    seen = collections.defaultdict(set)
    for name in ("commons_motifs.csv", "arena_motifs.csv"):
        path = os.path.join(FEATURES, name)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    seen[r["motif"]].add(r["id"])
    for i, j in zip(*np.nonzero(np.triu(S >= CO_SIM, 1))):
        a, b = nodes[i], nodes[j]
        both = len(seen[a] & seen[b])
        if S[i, j] >= SIM or (both >= CO_MIN and both / len(seen[a] | seen[b]) >= CO_JACCARD):
            pairs.setdefault((a, b), "")
    idx = {n: i for i, n in enumerate(nodes)}
    rows = []
    for (a, b), rule in pairs.items():
        both, union = len(seen[a] & seen[b]), len(seen[a] | seen[b])
        rows.append({"a": a[len(R):], "b": b[len(R):], "label_a": label[a], "label_b": label[b], "rule": rule,
                     "cosine": round(float(S[idx[a], idx[b]]), 3), "both_detected": both,
                     "jaccard": round(both / union, 2) if union else 0.0,
                     "aesthetics_a": ";".join(sorted(aes[a])), "aesthetics_b": ";".join(sorted(aes[b])),
                     "near_certain": surface(label[a]) == surface(label[b])})
    return rows


def group(r):
    if r["near_certain"]:
        return "Near-certain: spelling, plural or article (start as same)"
    if r["rule"]:
        return "Same key after removing generic words, or one side of an \"x or y\" label"
    if r["cosine"] >= 0.95:
        return "Very similar names"
    if r["cosine"] >= SIM:
        return "Similar names"
    return "Related names, also detected on the same images"


def page():
    rows = candidates()
    os.makedirs(HANDCHECK, exist_ok=True)
    with open(PAIRS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    groups = collections.defaultdict(list)
    for r in sorted(rows, key=lambda r: (r["label_a"].lower(), r["label_b"].lower())):
        short = lambda s: ", ".join(s.split(";")[:4]) + (" …" if s.count(";") >= 4 else "")
        groups[group(r)].append({"k": r["a"] + "|" + r["b"], "a": r["label_a"], "b": r["label_b"],
                                 "aa": short(r["aesthetics_a"]), "ab": short(r["aesthetics_b"]),
                                 "d": "same" if r["near_certain"] else "different",
                                 "why": f"name similarity {r['cosine']:.2f}" + (
                                     f", both found on {r['both_detected']} images" if r["both_detected"] else "")})
    order = [group(r) for r in ({"near_certain": True}, {"near_certain": False, "rule": "x"},
                                {"near_certain": False, "rule": "", "cosine": 1.0},
                                {"near_certain": False, "rule": "", "cosine": SIM},
                                {"near_certain": False, "rule": "", "cosine": 0.0})]
    data = [{"name": n, "pairs": groups[n]} for n in order if groups[n]]
    with open(PAGE, "w", encoding="utf-8") as f:
        f.write(TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")))
    print(f"{len(rows)} pairs ({sum(r['near_certain'] for r in rows)} near-certain) -> {PAGE}")
    for d in data:
        print(f"  {d['name']}: {len(d['pairs'])}")


def links():
    g = Graph()
    g.bind("skos", SKOS)
    n = collections.Counter()
    with open(DECISIONS, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p = {"same": SKOS.closeMatch, "related": SKOS.relatedMatch}.get(r["decision"])
            if p:
                g.add((URIRef(R + r["a"]), p, URIRef(R + r["b"])))
                n[r["decision"]] += 1
    g.add((URIRef(R + "motif-matches"), RDFS.comment, Literal(
        "Near-synonym motif pairs checked by hand (pipeline/motif_matches.py)")))
    g.serialize(OUT, format="turtle")
    print(f"{dict(n)} -> {OUT}")


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Motif pairs</title>
<style>
:root { --bg:#fafaf8; --fg:#1d1d1b; --muted:#6b6b66; --line:#deded8; --card:#fff; --same:#2e8b57; --rel:#b8860b; }
@media (prefers-color-scheme: dark) { :root { --bg:#161615; --fg:#ececea; --muted:#9a9a94; --line:#33332f; --card:#1f1f1d; } }
body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.45 system-ui, sans-serif; }
header { position:sticky; top:0; z-index:2; background:var(--bg); border-bottom:1px solid var(--line); padding:10px 16px;
         display:flex; flex-wrap:wrap; gap:10px; align-items:center; }
header b { margin-right:auto; }
button { font:inherit; padding:4px 10px; border:1px solid var(--line); border-radius:6px; background:var(--card); color:var(--fg); }
.help { padding:10px 16px; color:var(--muted); max-width:960px; margin:0; }
section { padding:14px 16px 18px; border-bottom:1px solid var(--line); }
h2 { margin:0 0 8px; font-size:17px; }
.pair { display:grid; grid-template-columns:5.5em 1fr 1fr; gap:4px 12px; align-items:start; padding:6px 8px; margin:4px 0;
        background:var(--card); border:2px solid var(--line); border-radius:6px; cursor:pointer; max-width:1100px;
        user-select:none; -webkit-user-select:none; }
.pair .st { font-size:12px; font-weight:600; color:var(--muted); }
.pair.same { border-color:var(--same); } .pair.same .st { color:var(--same); }
.pair.related { border-color:var(--rel); } .pair.related .st { color:var(--rel); }
.lab { font-weight:600; overflow-wrap:anywhere; }
.aes, .why { font-size:11px; color:var(--muted); overflow-wrap:anywhere; }
.why { grid-column:2 / 4; }
@media (max-width:600px) { .pair { grid-template-columns:1fr 1fr; } .pair .st { grid-column:1 / 3; } .why { grid-column:1 / 3; } }
</style></head><body>
<header><b>Motif pairs</b><span id="progress"></span>
<button id="dl">Download CSV</button>
<label><button id="ldbtn" type="button">Load CSV</button><input type="file" id="ld" accept=".csv" hidden></label>
</header>
<p class="help">Each box is a pair of motif nodes from the graph, with the aesthetics each one is linked to.
<b>Click once</b> = <b style="color:var(--same)">same</b> (they name the same thing). <b>Double-click</b> =
<b style="color:var(--rel)">related</b> (one is a kind of the other, e.g. eyeliner / heavy eyeliner). <b>Leave it</b> =
different. Click a marked pair once to clear it. The first group (spelling, plural, article) starts as same: clear any
that are wrong. Clicks stay in this browser; use <b>Download CSV</b> when done (and <b>Load CSV</b> to bring clicks
back).</p>
<main id="main"></main>
<script>
const DATA = __DATA__;
const KEY = "motif-pairs-v1";
let st; try { st = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) { st = {}; }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) {} };
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const state = p => st[p.k] || p.d;
function render() {
  const main = document.getElementById("main");
  main.innerHTML = "";
  for (const g of DATA) {
    const s = document.createElement("section");
    s.innerHTML = `<h2>${esc(g.name)} (${g.pairs.length})</h2>`;
    for (const p of g.pairs) {
      const d = document.createElement("div");
      const paint = () => { const x = state(p); d.className = "pair " + x; d.querySelector(".st").textContent = x; };
      d.innerHTML = `<span class="st"></span><div><div class="lab">${esc(p.a)}</div><div class="aes">${esc(p.aa)}</div></div>
        <div><div class="lab">${esc(p.b)}</div><div class="aes">${esc(p.ab)}</div></div><div class="why">${esc(p.why)}</div>`;
      const set = x => { st[p.k] = x; save(); paint(); progress(); };
      let timer = null;
      d.addEventListener("click", e => {  // wait briefly so a double click is not also two single clicks
        if (e.detail > 1) return;
        clearTimeout(timer);
        timer = setTimeout(() => set(state(p) === "different" ? "same" : "different"), 250);
      });
      d.addEventListener("dblclick", () => { clearTimeout(timer); set(state(p) === "related" ? "different" : "related"); });
      paint();
      s.appendChild(d);
    }
    main.appendChild(s);
  }
  progress();
}
function progress() {
  const all = DATA.flatMap(g => g.pairs);
  const n = x => all.filter(p => state(p) === x).length;
  document.getElementById("progress").textContent = `${n("same")} same, ${n("related")} related, ${n("different")} different`;
}
document.getElementById("dl").onclick = () => {
  const rows = [["a", "b", "decision"]];
  for (const p of DATA.flatMap(g => g.pairs)) { const [a, b] = p.k.split("|"); rows.push([a, b, state(p)]); }
  const blob = new Blob([rows.map(r => r.join(",")).join("\\n") + "\\n"], {type: "text/csv"});
  const link = document.createElement("a"); link.href = URL.createObjectURL(blob); link.download = "motif_pairs_decisions.csv"; link.click();
};
document.getElementById("ldbtn").onclick = () => document.getElementById("ld").click();
document.getElementById("ld").onchange = async e => {
  const text = await e.target.files[0].text();
  st = {};
  for (const line of text.split(/\\r?\\n/).slice(1)) { const [a, b, d] = line.split(","); if (d) st[a + "|" + b] = d; }
  save(); render();
};
render();
</script></body></html>
"""

if __name__ == "__main__":
    {"page": page, "links": links}[sys.argv[1]]()
