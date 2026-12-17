"""Click page for the hand check of the wiki sound links -> data/music/wiki_sound_check.html.

The same 100 links as wiki_sound_check.py (data/music/wiki_sound_check.xlsx), as a page: for each link, does the
quote say this about the aesthetic's music? yes / no / unsure, by click or by the keys y, n, u (the highlighted
link gets the answer, then the next one is highlighted). "Download CSV" saves wiki_sound_check.csv (aesthetic,
concept, right, note). The share of "no" is the error rate to report for the model's links (plan: S0).

Usage: ../.venv/bin/python wiki_sound_page.py
"""
import json
import os

from openpyxl import load_workbook

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "music")


def main():
    ws = load_workbook(os.path.join(DATA, "wiki_sound_check.xlsx"))["links"]
    head = [c.value for c in ws[1]]
    links = [dict(zip(head, r)) for r in ws.iter_rows(min_row=2, values_only=True) if r[0]]
    data = [{"k": f"{r['aesthetic']}|{r['concept']}", "aesthetic": r["aesthetic"].replace("-", " "),
             "concept": r["concept"], "quote": [q.strip() for q in (r["quote"] or "").split("|")],
             "page": r["wiki page"] or ""} for r in links]
    out = os.path.join(DATA, "wiki_sound_check.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")))
    print(f"{len(data)} links -> {out}")


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sound link check</title>
<style>
:root { --bg:#fafaf8; --fg:#1d1d1b; --muted:#6b6b66; --line:#deded8; --card:#fff; --yes:#2e8b57; --no:#c0392b;
        --unsure:#b8860b; --focus:#e0a100; }
@media (prefers-color-scheme: dark) { :root { --bg:#161615; --fg:#ececea; --muted:#9a9a94; --line:#33332f; --card:#1f1f1d;
        --focus:#f0c040; } }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.45 system-ui, sans-serif; }
header { position:sticky; top:0; z-index:2; background:var(--bg); border-bottom:1px solid var(--line); padding:10px 16px;
         display:flex; flex-wrap:wrap; gap:10px; align-items:center; }
header b { margin-right:auto; }
button { font:inherit; padding:4px 12px; border:1px solid var(--line); border-radius:6px; background:var(--card); color:var(--fg); cursor:pointer; }
.help { padding:10px 16px; color:var(--muted); max-width:900px; margin:0; }
main { padding:0 16px 40px; max-width:900px; }
.link { background:var(--card); border:2px solid var(--line); border-radius:8px; padding:8px 12px; margin:8px 0; }
.link.active { border-color:var(--focus); }
.top { display:flex; flex-wrap:wrap; gap:6px 12px; align-items:baseline; }
.top .a { font-weight:600; } .top .c { background:var(--line); border-radius:4px; padding:0 6px; }
.top a { color:var(--muted); font-size:12px; margin-left:auto; }
blockquote { margin:6px 0; padding-left:10px; border-left:3px solid var(--line); }
blockquote p { margin:2px 0; }
.btns { display:flex; gap:6px; }
.btns button.on[data-v=yes] { background:var(--yes); border-color:var(--yes); color:#fff; }
.btns button.on[data-v=no] { background:var(--no); border-color:var(--no); color:#fff; }
.btns button.on[data-v=unsure] { background:var(--unsure); border-color:var(--unsure); color:#fff; }
</style></head><body>
<header><b>Sound link check</b><span id="progress"></span><button id="dl">Download CSV</button></header>
<p class="help">A model read each aesthetic's wiki text and said which sound concepts (genres, moods, tempo, voice...)
the text gives its <b>music</b>, quoting the text. For each link: <b>yes</b> = the quote says this about the
aesthetic's music; <b>no</b> = it does not (wrong concept, or the quote is about something else, e.g. fashion);
<b>unsure</b>. Click, or press <b>y</b> / <b>n</b> / <b>u</b> for the highlighted link. Example: cottagecore &rarr;
rock, "flannel shirts from 90s rock bands" is <b>no</b> (about clothes). Answers stay in this browser; click
<b>Download CSV</b> when done.</p>
<main id="main"></main>
<script>
const DATA = __DATA__;
const KEY = "wiki-sound-check-v1";
let st; try { st = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) { st = {}; }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) {} };
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
let active = Math.max(0, DATA.findIndex(d => !st[d.k]));
const main = document.getElementById("main");
DATA.forEach((d, i) => {
  const el = document.createElement("div");
  el.className = "link";
  el.innerHTML = `<div class="top"><span class="a">${esc(d.aesthetic)}</span>&rarr;<span class="c">${esc(d.concept)}</span>
    ${d.page ? `<a href="${esc(d.page)}" target="_blank" rel="noopener">wiki page</a>` : ""}</div>
    <blockquote>${d.quote.map(q => `<p>&ldquo;${esc(q)}&rdquo;</p>`).join("")}</blockquote>
    <div class="btns">${["yes", "no", "unsure"].map(v => `<button type="button" data-v="${v}">${v}</button>`).join("")}</div>`;
  el.querySelectorAll("button").forEach(b => b.onclick = () => { active = i; set(i, b.dataset.v); });
  el.onmouseenter = () => { active = i; paint(); };
  main.appendChild(el);
});
const els = [...main.children];
function paint() {
  els.forEach((el, i) => {
    el.classList.toggle("active", i === active);
    el.querySelectorAll("button").forEach(b => b.classList.toggle("on", st[DATA[i].k] === b.dataset.v));
  });
  const n = DATA.filter(d => st[d.k]).length;
  document.getElementById("progress").textContent = `${n} of ${DATA.length} checked`;
}
function set(i, v) {
  st[DATA[i].k] = v; save();
  const next = DATA.findIndex((d, j) => j > i && !st[d.k]);
  if (next >= 0) { active = next; els[next].scrollIntoView({block: "center", behavior: "smooth"}); }
  paint();
}
document.addEventListener("keydown", e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const v = {y: "yes", n: "no", u: "unsure"}[e.key.toLowerCase()];
  if (v) { set(active, v); e.preventDefault(); }
});
document.getElementById("dl").onclick = () => {
  const q = v => /[",\\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v;
  const rows = [["aesthetic", "concept", "right"]].concat(DATA.map(d => [...d.k.split("|"), st[d.k] || ""]));
  const blob = new Blob([rows.map(r => r.map(x => q(String(x))).join(",")).join("\\n") + "\\n"], {type: "text/csv"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "wiki_sound_check.csv"; a.click();
};
paint();
</script></body></html>
"""

if __name__ == "__main__":
    main()
