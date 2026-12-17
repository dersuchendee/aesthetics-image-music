"""Page to check every Commons image by hand -> data/pool/commons_hand_check.html.

commons_check.xlsx judged each aesthetic from 3 images and 200 random images; those decisions
were not made by a person. This page shows the whole pool (3,046 images, 240 aesthetics), one
grid per aesthetic with the wiki's definition, so a person can check every image, train
included. It does not show the earlier decisions, so the check stays independent; the images
dropped by them are included, unmarked.

On the page: an image is taken to show its aesthetic unless clicked (once: no, twice: unsure,
three times: back). Each aesthetic can be marked "label wrong" (the whole Wikidata/Commons
mapping is wrong), "done", and given a note. Decisions are kept in the browser and saved with
"Download CSV" (commons_hand_check.csv: kind, aesthetic, image_id, decision, note); "Load CSV"
restores them.

Usage: python3 hand_check_page.py   (system Python: rdflib), then open the HTML file.
"""
import csv
import html
import json
import os
from collections import defaultdict

from commons_check import aesthetic_info

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data", "pool")
OUT = os.path.join(DATA, "commons_hand_check.html")
SPLIT = os.path.join(ROOT, "data", "splits", "images.csv")


def main():
    with open(os.path.join(DATA, "manifest.csv"), encoding="utf-8") as f:
        pool = [r for r in csv.DictReader(f) if r["labels"] and not r.get("download_failed")]
    with open(SPLIT, encoding="utf-8") as f:
        split_of = {r["image_id"]: r["split"] for r in csv.DictReader(f)}
    info = aesthetic_info()

    images, sources = defaultdict(list), defaultdict(set)
    for r in pool:
        for label in r["labels"].split("|"):
            slug = label.rsplit("/", 1)[1]
            images[slug].append({"id": r["image_id"], "file": r["file_title"].removeprefix("File:"),
                                 "url": r["description_url"], "split": split_of.get(r["image_id"], "")})
        for s in r["label_sources"].split("|"):
            if s.startswith("commons:"):
                for label in r["labels"].split("|"):
                    sources[label.rsplit("/", 1)[1]].add(s.removeprefix("commons:"))
    aesthetics = []
    for slug in sorted(images, key=lambda s: info.get(s, (s,))[0].lower()):
        label, url, definition = info.get(slug, (slug, "", ""))
        aesthetics.append({"slug": slug, "label": label, "url": url, "definition": definition,
                           "sources": sorted(sources[slug]), "images": sorted(images[slug], key=lambda i: i["file"])})

    page = TEMPLATE.replace("__DATA__", json.dumps(aesthetics, ensure_ascii=False).replace("</", "<\\/"))
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(page)
    n = sum(len(a["images"]) for a in aesthetics)
    print(f"{len(aesthetics)} aesthetics, {n} image labels ({len(pool)} images) -> {OUT}")


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Commons hand check</title>
<style>
:root { --bg:#fafaf8; --fg:#1d1d1b; --muted:#6b6b66; --line:#deded8; --card:#fff; --no:#d23b2a; --unsure:#e0a100; }
@media (prefers-color-scheme: dark) { :root { --bg:#161615; --fg:#ececea; --muted:#9a9a94; --line:#33332f; --card:#1f1f1d; } }
body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.45 system-ui, sans-serif; }
header { position:sticky; top:0; z-index:2; background:var(--bg); border-bottom:1px solid var(--line); padding:10px 16px;
         display:flex; flex-wrap:wrap; gap:10px; align-items:center; }
header b { margin-right:auto; }
button, select, input[type=search] { font:inherit; padding:4px 10px; border:1px solid var(--line); border-radius:6px; background:var(--card); color:var(--fg); }
.help { padding:10px 16px; color:var(--muted); max-width:960px; }
section { padding:14px 16px 18px; border-bottom:1px solid var(--line); }
section.done h2::after { content:" ✓ done"; color:#2e8b57; font-size:14px; }
section.wrong h2 { text-decoration:line-through; color:var(--no); }
h2 { margin:0 0 4px; font-size:18px; }
.def { max-width:960px; margin:0 0 4px; }
.meta { color:var(--muted); font-size:12px; margin-bottom:8px; }
.controls { display:flex; flex-wrap:wrap; gap:14px; align-items:center; margin-bottom:10px; }
.controls input[type=text] { flex:1; min-width:200px; padding:4px 8px; border:1px solid var(--line); border-radius:6px; background:var(--card); color:var(--fg); }
.grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(150px, 1fr)); gap:8px; }
.tile { position:relative; background:var(--card); border:3px solid transparent; border-radius:6px; cursor:pointer; }
.tile img { display:block; width:100%; height:150px; object-fit:contain; background:#00000010; border-radius:3px; }
.tile .cap { font-size:11px; color:var(--muted); padding:2px 4px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.tile.no { border-color:var(--no); } .tile.no img { opacity:.45; }
.tile.unsure { border-color:var(--unsure); }
.tile .mark { position:absolute; top:4px; left:4px; font-size:11px; font-weight:600; color:#fff; padding:1px 6px; border-radius:4px; display:none; }
.tile.no .mark { display:block; background:var(--no); } .tile.unsure .mark { display:block; background:var(--unsure); }
.tile a { position:absolute; top:4px; right:4px; font-size:11px; background:var(--card); color:var(--fg); padding:0 5px; border-radius:4px; text-decoration:none; opacity:.85; }
</style></head><body>
<header><b>Commons hand check</b>
<span id="progress"></span>
<select id="filter"><option value="all">all images</option><option value="train">train</option><option value="val">validation</option><option value="test">test</option></select>
<select id="show"><option value="todo">aesthetics not done</option><option value="every">all aesthetics</option></select>
<input type="search" id="q" placeholder="find aesthetic">
<button id="dl">Download CSV</button>
<label><button id="ldbtn" type="button">Load CSV</button><input type="file" id="ld" accept=".csv" hidden></label>
</header>
<p class="help">Does each image show its aesthetic, as the wiki defines it? Click an image that does <b>not</b> (red); click again for <b>unsure</b> (amber); a third click clears it. Unclicked images count as showing it. If the whole label is wrong (the images are of something else), tick <b>label wrong</b>. Tick <b>done</b> when an aesthetic is finished. Your clicks are kept in this browser; use <b>Download CSV</b> to save them as a file (and <b>Load CSV</b> to bring them back). “Commons” opens the file page online.</p>
<main id="main"></main>
<script>
const DATA = __DATA__;
const KEY = "commons-hand-check-v1";
let st; try { st = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) { st = {}; }
st.img = st.img || {}; st.aes = st.aes || {};
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) {} };
const esc = s => s.replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const main = document.getElementById("main");

function render() {
  const f = document.getElementById("filter").value, show = document.getElementById("show").value;
  const q = document.getElementById("q").value.trim().toLowerCase();
  main.innerHTML = "";
  for (const a of DATA) {
    const aes = st.aes[a.slug] || {};
    if (show === "todo" && aes.done) continue;
    if (q && !a.label.toLowerCase().includes(q)) continue;
    const imgs = a.images.filter(i => f === "all" || i.split === f);
    if (!imgs.length) continue;
    const s = document.createElement("section");
    s.className = (aes.done ? "done " : "") + (aes.wrong ? "wrong" : "");
    s.innerHTML = `<h2>${esc(a.label)}</h2>
      <p class="def">${esc(a.definition || "(no definition in the KG)")}</p>
      <div class="meta">${imgs.length} images · from ${esc(a.sources.join(", ") || "the Wikidata item's image")}${a.url ? ` · <a href="${esc(a.url)}" target="_blank" rel="noopener">wiki page</a>` : ""}</div>
      <div class="controls"><label><input type="checkbox" class="wrong" ${aes.wrong ? "checked" : ""}> label wrong</label>
      <label><input type="checkbox" class="done" ${aes.done ? "checked" : ""}> done</label>
      <input type="text" class="note" placeholder="note" value="${esc(aes.note || "")}"></div>
      <div class="grid"></div>`;
    const grid = s.querySelector(".grid");
    for (const i of imgs) {
      const k = a.slug + "|" + i.id, d = st.img[k] || "";
      const t = document.createElement("div");
      t.className = "tile " + d;
      t.title = i.file;
      t.innerHTML = `<span class="mark">${d}</span><a href="${esc(i.url)}" target="_blank" rel="noopener">Commons</a>
        <img loading="lazy" src="images/${i.id}.jpg" alt=""><div class="cap">${esc(i.file)}</div>`;
      t.addEventListener("click", e => {
        if (e.target.tagName === "A") return;
        const next = {"": "no", "no": "unsure", "unsure": ""}[st.img[k] || ""];
        if (next) st.img[k] = next; else delete st.img[k];
        t.className = "tile " + next; t.querySelector(".mark").textContent = next; save(); progress();
      });
      grid.appendChild(t);
    }
    const setAes = (field, v) => { st.aes[a.slug] = Object.assign(st.aes[a.slug] || {}, {[field]: v}); save(); };
    s.querySelector(".wrong").addEventListener("change", e => { setAes("wrong", e.target.checked); s.classList.toggle("wrong", e.target.checked); });
    s.querySelector(".done").addEventListener("change", e => { setAes("done", e.target.checked); s.classList.toggle("done", e.target.checked); progress(); });
    s.querySelector(".note").addEventListener("change", e => setAes("note", e.target.value));
    main.appendChild(s);
  }
  progress();
}
function progress() {
  const done = DATA.filter(a => (st.aes[a.slug] || {}).done).length;
  const marked = Object.keys(st.img).length;
  document.getElementById("progress").textContent = `${done} / ${DATA.length} aesthetics done · ${marked} images marked`;
}
document.getElementById("dl").onclick = () => {
  const q = v => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const rows = [["kind", "aesthetic", "image_id", "decision", "note"]];
  for (const [k, d] of Object.entries(st.img)) { const [a, id] = k.split("|"); rows.push(["image", a, id, d, ""]); }
  for (const [a, v] of Object.entries(st.aes)) rows.push(["aesthetic", a, "", [v.wrong ? "label wrong" : "", v.done ? "done" : ""].filter(Boolean).join("; "), v.note || ""]);
  const blob = new Blob([rows.map(r => r.map(q).join(",")).join("\\n") + "\\n"], {type: "text/csv"});
  const link = document.createElement("a"); link.href = URL.createObjectURL(blob); link.download = "commons_hand_check.csv"; link.click();
};
document.getElementById("ldbtn").onclick = () => document.getElementById("ld").click();
document.getElementById("ld").onchange = async e => {
  const text = await e.target.files[0].text();
  const parse = line => { const out = []; let cur = "", inq = false;
    for (let i = 0; i < line.length; i++) { const c = line[i];
      if (inq) { if (c === '"' && line[i + 1] === '"') { cur += '"'; i++; } else if (c === '"') inq = false; else cur += c; }
      else if (c === '"') inq = true; else if (c === ",") { out.push(cur); cur = ""; } else cur += c; }
    out.push(cur); return out; };
  st = {img: {}, aes: {}};
  for (const line of text.split(/\\r?\\n/).slice(1)) {
    if (!line.trim()) continue;
    const [kind, a, id, d, note] = parse(line);
    if (kind === "image") st.img[a + "|" + id] = d;
    else st.aes[a] = {wrong: d.includes("label wrong"), done: d.includes("done"), note};
  }
  save(); render();
};
for (const id of ["filter", "show", "q"]) document.getElementById(id).addEventListener("input", render);
render();
</script></body></html>
"""

if __name__ == "__main__":
    main()
