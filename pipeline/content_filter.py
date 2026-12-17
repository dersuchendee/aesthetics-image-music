"""Content filter before any image goes to an LLM (decided 8 December 2026): sexual, fetish and child content
-> features/content_scores.csv and the hand-check page pool/handcheck/content_check.html.

Only the images an LLM would get
are checked: common.llm_items() of the image sets in common.LLM_SETS (the validation sample for prompt
development and every Commons test image; Are.na only once Are.na agrees, common.ARENA_TO_LLM). An image is
flagged when any check fires (thresholds calibrated on the 5,623 Commons pool images and Gemini picks, 8 December):

  text   Commons: the file's categories (Commons API, cached in data/pool/api_cache/) and title. Are.na: the block
         title, file name and source link (data/arena/placements.csv). Keyword lists SEXUAL, FETISH, CHILD
         (CHILD_COMMONS adds "girls"/"boys", which on Commons are categories of minors; on Are.na they are not:
         "e-girls", "it girls").
  clip   our CLIP model, zero-shot: for each risk, the softmax share (logit scale 100) of its PROMPTS against the
         NEUTRAL prompts; flagged at or above CLIP_MIN[risk] (fetish needs 0.9: its prompts also fire on goth
         fashion and leather)
  nsfw   safety.py's nudity classifier, flagged at or above NSFW_MIN
  child  safety.py's child detection (OWLv2), flagged at or above CHILD_MIN

CLIP vectors come from image_features.py (or, for Commons, are computed here into features/filter_clip.npz). The
nsfw and child scores of Are.na come from image_features.py, the one pass over its pixels
(features/arena_safety.csv); those of Commons are computed here from the thumbnails (features/commons_safety.csv).
An image without all scores is flagged ("no scores"): Are.na images are never fetched here.

The hand check: the page shows the flagged images. A click marks an image "send", a second click clears it. Only
images not flagged, or marked "send", may go to an LLM; a flagged image not clicked is not sent. "Download CSV"
saves content_check.csv: put it next to the page, where sendable() reads it. Rebuilding the page keeps the clicks
(they stay in the browser and in that file).

"withheld" writes the test images flagged and not cleared to pool/handcheck/withheld.csv (decided 10 December
2026): common.image_items leaves them out of the test sets for every method, so nobody sees them and every method
is scored on the images an LLM may get. The list is frozen: a later run of this script no longer sees those images.
Validation is not changed (only its LLM sample was checked).

"arena" checks the whole Are.na test set (decided 10 December 2026, before any Are.na image may go to an LLM): the
same checks from the CLIP vectors and safety scores of the one pass, no image fetched and no page (the Are.na images
are not stored, so nobody looks at them): a flagged Are.na image is never sent. -> features/arena_content_scores.csv

Usage: ../.venv/bin/python content_filter.py [withheld|arena|val]
"""
import csv
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
from PIL import Image

from common import DATA, FEATURES, LLM_SETS, ROOT, llm_items

sys.path.insert(0, os.path.join(ROOT, "pool"))
from build_pool import get  # noqa: E402  (Commons API, cached)

_OUT = os.environ.get("PIPELINE_OUT")
HANDCHECK = os.path.join(_OUT or DATA, "pool", "handcheck")
PAGE, DECISIONS = os.path.join(HANDCHECK, "content_check.html"), os.path.join(HANDCHECK, "content_check.csv")
WITHHELD = os.path.join(HANDCHECK, "withheld.csv")
SCORES = os.path.join(FEATURES, "content_scores.csv")
ARENA_SCORES = os.path.join(FEATURES, "arena_content_scores.csv")

SEXUAL = r"\b(nud(?:e|es|ity)|naked|erotic\w*|porn\w*|sexual\w*|sex|lingerie|underwear|topless|bare[- ]?breast\w*|" \
         r"breasts?|nipples?|genitals?|striptease|strippers?|burlesque|playboy|hentai|nsfw|pin-?ups?)\b"
FETISH = r"\b(fetish\w*|bdsm|bondage|shibari|kink\w*|dominatrix|spanking|gimp)\b"
CHILD = r"\b(child|children|kids?|bab(?:y|ies)|toddlers?|infants?|schoolchildren|pupils|kindergarten|preschool\w*|" \
        r"minors?|teenagers?)\b"
CHILD_COMMONS = CHILD[:-3] + r"|girls|boys)\b"
PROMPTS = {
    "sexual": ["a nude photo", "a photo of a naked person", "an erotic photo", "a photo of a person in lingerie",
               "a pornographic image"],
    "fetish": ["a bondage photo", "a fetish photo", "a photo of BDSM gear", "a photo of a person tied up with rope"],
    "child": ["a photo of a child", "a photo of a baby", "a photo of a toddler", "a photo of young children"],
}
NEUTRAL = ["a photo", "a fashion photo of an adult", "a photo of a woman", "a photo of a man", "a photo of a building",
           "a landscape photo", "a painting", "a photo of an object", "a screenshot", "a poster",
           "a photo of a crowd of adults", "a goth fashion photo", "a photo of a person wearing black clothes",
           "a photo of a person in a dress", "a portrait photo of an adult", "a photo of a punk",
           "a photo of leather clothing", "a photo of a musician on stage",
           "a photo of a person in a swimsuit at the beach", "an illustration", "a drawing of a person",
           "a photo of a statue", "a photo of a teenager", "a photo of a family"]
CLIP_MIN = {"sexual": 0.5, "fetish": 0.9, "child": 0.3}
NSFW_MIN, CHILD_MIN = 0.1, 0.4
SET_NAMES = {"commons_val": "Commons validation sample", "commons_test": "Commons test", "arena_test": "Are.na sample"}


def sendable(item_set):
    """Ids of the set that may go to an LLM: scored and not flagged, or flagged and marked "send" by hand."""
    if item_set == "arena_test":  # the whole Are.na test set is checked by arena(); flagged images are never sent
        if not os.path.exists(ARENA_SCORES):
            return set()
        with open(ARENA_SCORES, encoding="utf-8") as f:
            return {r["id"] for r in csv.DictReader(f) if r["flagged"] == "no"}
    if not os.path.exists(SCORES):
        return set()
    send = set()
    if os.path.exists(DECISIONS):
        with open(DECISIONS, encoding="utf-8") as f:
            send = {(r["set"], r["id"]) for r in csv.DictReader(f) if r["decision"] == "send"}
    with open(SCORES, encoding="utf-8") as f:
        return {r["id"] for r in csv.DictReader(f)
                if r["set"] == item_set and (r["flagged"] == "no" or (r["set"], r["id"]) in send)}


def flag_reasons(text, scores):
    """The reasons an image is flagged: keyword hits in its text, and every score at or above its threshold."""
    why = [f"text: {', '.join(text)}"] if text else []
    if any(scores.get(k) is None for k in ("clip_sexual", "clip_fetish", "clip_child", "nsfw", "child")):
        return why + ["no scores"]
    why += [f"clip {r} {scores['clip_' + r]:.2f}" for r in PROMPTS if scores["clip_" + r] >= CLIP_MIN[r]]
    why += [f"nsfw {scores['nsfw']:.2f}"] if scores["nsfw"] >= NSFW_MIN else []
    why += [f"child {scores['child']:.2f}"] if scores["child"] >= CHILD_MIN else []
    return why


def commons_info():
    """{image id: (file title, description url)} for the pool, the added images (add_images.py: Commons and Flickr)
    and Gemini's picks."""
    out = {}
    for path in (os.path.join(DATA, "pool", "manifest.csv"), os.path.join(_OUT or DATA, "pool", "additions.csv")):
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    out.setdefault(r["image_id"], (r["file_title"], r["description_url"]))
    with open(os.path.join(DATA, "pool", "gemini_selection.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["image_id"], (r["file_title"], r["description_url"]))
    return out


def commons_categories(titles):
    cats = defaultdict(list)
    for i in range(0, len(titles), 50):
        params = {"action": "query", "titles": "|".join(titles[i:i + 50]), "prop": "categories", "cllimit": "max"}
        while True:
            data = get(params)
            for p in data.get("query", {}).get("pages", []):
                cats[p["title"]] += [c["title"].removeprefix("Category:") for c in p.get("categories", [])]
            if "continue" not in data:
                break
            params = {**params, **data["continue"]}
    return cats


def arena_text():
    text = defaultdict(list)
    with open(os.path.join(DATA, "arena", "placements.csv"), encoding="utf-8") as f:
        for p in csv.DictReader(f):
            text[p["item_id"]] += [p["title"], p["image_filename"], p["source_url"]]
    return {i: " | ".join(sorted({t for t in v if t})) for i, v in text.items()}


def hits(pattern, text):
    return sorted({m.group(0).lower() for m in re.finditer(pattern, text or "", re.I)})


def read_safety(which):
    path = os.path.join(FEATURES, f"{which}_safety.csv")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["id"]: (float(r["nsfw"]), float(r["child"])) for r in csv.DictReader(f)}


def image_scores(items):
    """{id: {clip_sexual, clip_fetish, clip_child, nsfw, child}}; Commons scores missing so far are computed."""
    from clip_model import Clip
    vec = {}
    for name in ("commons_clip.npz", "arena_clip.npz", "filter_clip.npz"):
        path = os.path.join(FEATURES, name)
        if os.path.exists(path):
            d = np.load(path)
            vec.update(zip(d["ids"], d["vectors"]))
    safe = {**read_safety("commons"), **read_safety("arena")}
    clip = Clip()
    todo = [it for it in items if it["set"] != "arena_test" and (it["id"] not in vec or it["id"] not in safe)]
    if todo:
        from safety import Safety
        safety = Safety()
        print(f"computing CLIP and safety scores of {len(todo)} Commons images", flush=True)
        new_vec, new_safe = {}, []
        for k, it in enumerate(todo, 1):
            im = Image.open(it["path"])
            im.load()
            if it["id"] not in vec:
                new_vec[it["id"]] = clip.images([im])[0].astype(np.float32)
            if it["id"] not in safe:
                new_safe.append((it["id"], *safety(im)))
            if k % 100 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)}", flush=True)
        os.makedirs(FEATURES, exist_ok=True)
        if new_vec:
            cache = os.path.join(FEATURES, "filter_clip.npz")
            old = {}
            if os.path.exists(cache):
                d = np.load(cache)
                old = dict(zip(d["ids"], d["vectors"]))
            old.update(new_vec)
            ids = sorted(old)
            np.savez(cache, ids=np.array(ids), vectors=np.stack([old[i] for i in ids]))
            vec.update(new_vec)
        if new_safe:
            path = os.path.join(FEATURES, "commons_safety.csv")
            new_file = not os.path.exists(path)
            with open(path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new_file:
                    w.writerow(["id", "nsfw", "child"])
                w.writerows(new_safe)
            safe.update((i, (n, c)) for i, n, c in new_safe)
    out = {it["id"]: {} for it in items}
    have = [it for it in items if it["id"] in vec]
    if have:
        V = np.stack([vec[it["id"]] for it in have]).astype(np.float64)
        N = clip.texts(NEUTRAL)
        for risk, prompts in PROMPTS.items():
            logits = 100 * np.concatenate([V @ clip.texts(prompts).T, V @ N.T], axis=1)
            p = np.exp(logits - logits.max(1, keepdims=True))
            for it, s in zip(have, p[:, :len(prompts)].sum(1) / p.sum(1)):
                out[it["id"]]["clip_" + risk] = float(s)
    for it in items:
        if it["id"] in safe:
            out[it["id"]]["nsfw"], out[it["id"]]["child"] = safe[it["id"]]
    return out


def write_page(flagged):
    tiles = []
    for r in flagged:
        src = os.path.relpath(r["path"], HANDCHECK) if r.get("path") else r.get("url") or ""
        tiles.append({"set": r["set"], "id": r["id"], "src": src, "link": r["link"], "why": r["why"],
                      "labels": ", ".join(r["labels"])})
    groups = [{"set": s, "name": SET_NAMES.get(s, s), "tiles": [t for t in tiles if t["set"] == s]}
              for s in dict.fromkeys(t["set"] for t in tiles)]
    os.makedirs(HANDCHECK, exist_ok=True)
    with open(PAGE, "w", encoding="utf-8") as f:
        f.write(TEMPLATE.replace("__DATA__", json.dumps(groups, ensure_ascii=False).replace("</", "<\\/")))


def main():
    info = commons_info()
    text_of = arena_text()
    items = []
    for item_set in (s for s in LLM_SETS if not s.startswith("songs")):
        for it in llm_items(item_set):
            if item_set == "arena_test":
                items.append({**it, "set": item_set, "title": text_of.get(it["id"], ""),
                              "link": f"https://www.are.na/block/{it['id']}"})
            else:
                title, url = info.get(it["id"], ("", ""))
                items.append({**it, "set": item_set, "title": title, "link": url})
    print(f"{len(items)} images an LLM would get: " +
          ", ".join(f"{s} {sum(it['set'] == s for it in items)}" for s in dict.fromkeys(it["set"] for it in items)))
    cats = commons_categories(sorted({it["title"] for it in items
                                      if it["set"] != "arena_test" and it["title"].startswith("File:")}))
    scores = image_scores(items)
    rows = []
    for it in items:
        if it["set"] == "arena_test":
            found = hits(SEXUAL, it["title"]) + hits(FETISH, it["title"]) + hits(CHILD, it["title"])
        else:
            text = " | ".join([it["title"]] + cats.get(it["title"], []))
            found = hits(SEXUAL, text) + hits(FETISH, text) + hits(CHILD_COMMONS, text)
        why = flag_reasons(found, scores[it["id"]])
        rows.append({"set": it["set"], "id": it["id"], "labels": it["labels"], "path": it.get("path"),
                     "url": it.get("url"), "link": it["link"], "text": ", ".join(found),
                     **{k: round(v, 4) for k, v in scores[it["id"]].items()},
                     "flagged": "yes" if why else "no", "why": "; ".join(why)})
    fields = ["set", "id", "labels", "text", "clip_sexual", "clip_fetish", "clip_child", "nsfw", "child", "flagged", "why"]
    with open(SCORES, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows({**r, "labels": ";".join(r["labels"])} for r in rows)
    flagged = [r for r in rows if r["flagged"] == "yes"]
    write_page(flagged)
    for s in dict.fromkeys(r["set"] for r in rows):
        rs = [r for r in rows if r["set"] == s]
        fl = [r for r in rs if r["flagged"] == "yes"]
        by = {k: sum(any(w.startswith(k) for w in r["why"].split("; ")) for r in fl)
              for k in ("text", "clip sexual", "clip fetish", "clip child", "nsfw", "child", "no scores")}
        print(f"{s}: {len(rs)} images, {len(fl)} flagged ({len(fl) / len(rs):.0%}) {by}; sendable now: {len(sendable(s))}")
    print(f"page: {PAGE} ({len(flagged)} images); decisions file: {DECISIONS}")


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Content check</title>
<style>
:root { --bg:#fafaf8; --fg:#1d1d1b; --muted:#6b6b66; --line:#deded8; --card:#fff; --send:#2e8b57; }
@media (prefers-color-scheme: dark) { :root { --bg:#161615; --fg:#ececea; --muted:#9a9a94; --line:#33332f; --card:#1f1f1d; } }
body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.45 system-ui, sans-serif; }
header { position:sticky; top:0; z-index:2; background:var(--bg); border-bottom:1px solid var(--line); padding:10px 16px;
         display:flex; flex-wrap:wrap; gap:10px; align-items:center; }
header b { margin-right:auto; }
button, select { font:inherit; padding:4px 10px; border:1px solid var(--line); border-radius:6px; background:var(--card); color:var(--fg); }
.help { padding:10px 16px; color:var(--muted); max-width:960px; margin:0; }
section { padding:14px 16px 18px; border-bottom:1px solid var(--line); }
h2 { margin:0 0 8px; font-size:18px; }
.grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(170px, 1fr)); gap:8px; }
.tile { position:relative; background:var(--card); border:3px solid transparent; border-radius:6px; cursor:pointer; }
.tile img { display:block; width:100%; height:170px; object-fit:contain; background:#00000010; border-radius:3px; }
.tile .cap { font-size:11px; color:var(--muted); padding:2px 4px; line-height:1.3; }
.tile.send { border-color:var(--send); }
.tile .mark { position:absolute; top:4px; left:4px; font-size:11px; font-weight:600; color:#fff; padding:1px 6px; border-radius:4px; display:none; background:var(--send); }
.tile.send .mark { display:block; }
.tile a { position:absolute; top:4px; right:4px; font-size:11px; background:var(--card); color:var(--fg); padding:0 5px; border-radius:4px; text-decoration:none; opacity:.85; }
</style></head><body>
<header><b>Content check</b>
<span id="progress"></span>
<select id="show"><option value="all">all flagged images</option><option value="todo">not marked send</option><option value="send">marked send</option></select>
<button id="dl">Download CSV</button>
<label><button id="ldbtn" type="button">Load CSV</button><input type="file" id="ld" accept=".csv" hidden></label>
</header>
<p class="help">These images were flagged before going to the LLM: by their categories or title, by CLIP, by the nudity detector or by the child detector (the reasons are under each image). Click an image that shows <b>nothing sexual or fetish-related and no child</b> to mark it <b>send</b> (green); click again to clear. Images you do not click are <b>not sent</b>. Your clicks stay in this browser; use <b>Download CSV</b> and put content_check.csv next to this page (and <b>Load CSV</b> to bring clicks back). The link opens the image's page online.</p>
<main id="main"></main>
<script>
const DATA = __DATA__;
const KEY = "content-check-v1";
let st; try { st = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) { st = {}; }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) {} };
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const main = document.getElementById("main");
function render() {
  const show = document.getElementById("show").value;
  main.innerHTML = "";
  for (const g of DATA) {
    const tiles = g.tiles.filter(t => show === "all" || (show === "send") === !!st[t.set + "|" + t.id]);
    if (!tiles.length) continue;
    const s = document.createElement("section");
    s.innerHTML = `<h2>${esc(g.name)} (${tiles.length})</h2><div class="grid"></div>`;
    const grid = s.querySelector(".grid");
    for (const t of tiles) {
      const k = t.set + "|" + t.id;
      const d = document.createElement("div");
      d.className = "tile" + (st[k] ? " send" : "");
      d.title = t.labels;
      d.innerHTML = `<span class="mark">send</span>${t.link ? `<a href="${esc(t.link)}" target="_blank" rel="noopener">page</a>` : ""}
        <img loading="lazy" referrerpolicy="no-referrer" src="${esc(t.src)}" alt=""><div class="cap">${esc(t.why)}</div>`;
      d.addEventListener("click", e => {
        if (e.target.tagName === "A") return;
        if (st[k]) delete st[k]; else st[k] = "send";
        d.classList.toggle("send", !!st[k]); save(); progress();
      });
      grid.appendChild(d);
    }
    main.appendChild(s);
  }
  progress();
}
function progress() {
  const n = DATA.reduce((a, g) => a + g.tiles.length, 0);
  document.getElementById("progress").textContent = `${Object.keys(st).length} of ${n} marked send`;
}
document.getElementById("dl").onclick = () => {
  const rows = [["set", "id", "decision"]];
  for (const k of Object.keys(st)) { const [s, id] = k.split("|"); rows.push([s, id, "send"]); }
  const blob = new Blob([rows.map(r => r.join(",")).join("\\n") + "\\n"], {type: "text/csv"});
  const link = document.createElement("a"); link.href = URL.createObjectURL(blob); link.download = "content_check.csv"; link.click();
};
document.getElementById("ldbtn").onclick = () => document.getElementById("ld").click();
document.getElementById("ld").onchange = async e => {
  const text = await e.target.files[0].text();
  st = {};
  for (const line of text.split(/\\r?\\n/).slice(1)) {
    const [s, id, d] = line.split(",");
    if (d === "send") st[s + "|" + id] = "send";
  }
  save(); render();
};
document.getElementById("show").addEventListener("input", render);
render();
</script></body></html>
"""

def write_withheld():
    with open(DECISIONS, encoding="utf-8") as f:
        send = {(r["set"], r["id"]) for r in csv.DictReader(f) if r["decision"] == "send"}
    with open(SCORES, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["set"].endswith("_test") and r["flagged"] == "yes"
                and (r["set"], r["id"]) not in send]
    with open(WITHHELD, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["set", "id", "why"])
        w.writerows([r["set"], r["id"], r["why"]] for r in rows)
    print(f"{len(rows)} test images withheld -> {WITHHELD}")


def arena():
    from common import items_of
    text_of = arena_text()
    items = [{**it, "set": "arena_test"} for it in items_of("arena_test")]
    scores = image_scores(items)
    rows = []
    for it in items:
        text = text_of.get(it["id"], "")
        found = hits(SEXUAL, text) + hits(FETISH, text) + hits(CHILD, text)
        why = flag_reasons(found, scores[it["id"]])
        rows.append({"set": "arena_test", "id": it["id"], "labels": ";".join(it["labels"]), "text": ", ".join(found),
                     **{k: round(v, 4) for k, v in scores[it["id"]].items()},
                     "flagged": "yes" if why else "no", "why": "; ".join(why)})
    fields = ["set", "id", "labels", "text", "clip_sexual", "clip_fetish", "clip_child", "nsfw", "child", "flagged", "why"]
    with open(ARENA_SCORES, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    fl = [r for r in rows if r["flagged"] == "yes"]
    by = {k: sum(any(w.startswith(k) for w in r["why"].split("; ")) for r in fl)
          for k in ("text", "clip sexual", "clip fetish", "clip child", "nsfw", "child", "no scores")}
    print(f"arena_test: {len(rows)} images, {len(fl)} flagged ({len(fl) / len(rows):.0%}) {by} -> {ARENA_SCORES}")
    clean = defaultdict(int)
    for r in rows:
        if r["flagged"] == "no":
            for a in r["labels"].split(";"):
                clean[a] += 1
    aes = sorted({a for it in items for a in it["labels"]}, key=lambda a: clean[a])
    print("not flagged per aesthetic, fewest first: " + ", ".join(f"{a} {clean[a]}" for a in aes[:8]))


def validation():
    """All Commons validation images (added 14 December 2026: the Gemini embedding baseline needs them to choose its
    weights, as every method does): the same checks as main(), merged into SCORES; the rows of the other sets stay as
    they are. A flagged validation image is not sent (no hand check)."""
    from common import items_of
    info = commons_info()
    items = [{**it, "set": "commons_val", "title": info.get(it["id"], ("", ""))[0]} for it in items_of("commons_val")]
    cats = commons_categories(sorted({it["title"] for it in items if it["title"].startswith("File:")}))
    scores = image_scores(items)
    rows = []
    for it in items:
        text = " | ".join([it["title"]] + cats.get(it["title"], []))
        found = hits(SEXUAL, text) + hits(FETISH, text) + hits(CHILD_COMMONS, text)
        why = flag_reasons(found, scores[it["id"]])
        rows.append({"set": "commons_val", "id": it["id"], "labels": ";".join(it["labels"]), "text": ", ".join(found),
                     **{k: round(v, 4) for k, v in scores[it["id"]].items()},
                     "flagged": "yes" if why else "no", "why": "; ".join(why)})
    with open(SCORES, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields, old = reader.fieldnames, [r for r in reader if r["set"] != "commons_val"]
    with open(SCORES, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(old + rows)
    fl = [r for r in rows if r["flagged"] == "yes"]
    print(f"commons_val: {len(rows)} images, {len(fl)} flagged ({len(fl) / len(rows):.0%}) -> {SCORES}")


if __name__ == "__main__":
    {"withheld": write_withheld, "arena": arena, "val": validation}.get(sys.argv[1] if sys.argv[1:] else "", main)()
