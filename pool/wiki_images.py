"""Images of the Aesthetics Wiki and their licences -> data/wiki_images/.

Only the page whose title is exactly the aesthetic's name counts (decided 20 November 2026):
an aesthetic whose page redirects to another one (Hime Lolita -> Lolita) adds no images.
The files are those the page's wikitext (music/extract_wiki.py's cache, fetched 16 November)
shows: [[File:...]], <gallery> lines and the infobox image.

  fetch    each file's page on the wiki: the licence chosen at upload (its templates and
           categories), size, type and SHA-1; 50 files per request, one request per second,
           cached in data/wiki_images/api_cache/ (nothing is fetched twice). No image is downloaded.
  commons  for the files that claim a free licence, the text of their file page on the wiki, and
           the Commons file it gives as its source ("Source: https://commons.wikimedia.org/wiki/
           File:..."), whose licence is then read on Commons; cached in data/wiki_images/
           filepage_cache/ and commons_cache/. Only these can be verified: the wiki's copies are
           renamed and re-encoded, so neither the name nor the SHA-1 finds them on Commons, and a
           claim without a source is the uploader's word (a Tumblr post marked public domain)
  report   wiki_images.csv (one row per file: the aesthetics showing it, the licence its page
           records, the Commons source and its licence) and wiki_images_report.json

Licences, from the licence template chosen at upload: fair use, from Wikimedia, public domain,
own work and CC BY-SA (the uploader's claim), other free, with permission, undefined, or none
(most files: uploaded without one).

Use for research only: most of these files are not openly licensed.

Usage: ../.venv/bin/python wiki_images.py fetch|commons|report
"""
import csv
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict

from rdflib import RDFS, Graph, URIRef
from rdflib.namespace import SKOS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "music"))
from extract_wiki import API, KG, UA, pages, wikitexts  # noqa: E402

OUT = os.path.join(ROOT, "data", "wiki_images")
CACHE = os.path.join(OUT, "api_cache")
COMMONS_CACHE = os.path.join(OUT, "commons_cache")
FILEPAGE_CACHE = os.path.join(OUT, "filepage_cache")
COMMONS_LINK = re.compile(r"(?:commons\.wikimedia\.org/wiki/(File:[^\s|\]}<]+)"
                          r"|upload\.wikimedia\.org/wikipedia/commons/(?:thumb/)?\w/\w\w/([^\s/|\]}<]+))", re.I)
COMMONS = "https://commons.wikimedia.org/w/api.php"
LICENCES = {"Fairuse": "fair use", "FairUse": "fair use", "From Wikimedia": "from Wikimedia", "PD": "public domain",
            "Self": "own work", "CC-BY-SA": "CC BY-SA", "Other free": "other free", "Permission": "with permission",
            "Undefined": "undefined"}
FREE = {"from Wikimedia", "public domain", "own work", "CC BY-SA", "other free"}
BATCH = 50
INLINE = re.compile(r"\[\[\s*(?:File|Image)\s*:\s*([^|\]]+)", re.I)
GALLERY = re.compile(r"<gallery[^>]*>(.*?)</gallery>", re.S | re.I)
INFOBOX = re.compile(r"^\|\s*image\d*\s*=\s*([^\n|}]+)", re.M | re.I)
IMAGE_FILE = re.compile(r"\.(?:jpe?g|png|gif|webp|svg|bmp|tiff?)$", re.I)


def name(raw):
    """A file name as MediaWiki stores it: no prefix, spaces, first letter upper case."""
    n = re.sub(r"^(?:File|Image)\s*:\s*", "", raw.strip(), flags=re.I).replace("_", " ").strip()
    n = urllib.parse.unquote(re.sub(r"\s+", " ", n))
    return n[:1].upper() + n[1:]


def files_of(text):
    found = [m for m in INLINE.findall(text)]
    for block in GALLERY.findall(text):
        found += [line.split("|")[0] for line in block.splitlines() if line.strip()]
    found += INFOBOX.findall(text)
    return {name(f) for f in found if IMAGE_FILE.search(f.strip())}


def page_files():
    """{file name: [aesthetic slug, ...]} for the pages titled exactly as their aesthetic."""
    g = Graph()
    g.parse(KG)
    texts, out, pages_used = wikitexts(), defaultdict(list), 0
    for a, title in pages():
        label = str(g.value(URIRef(a), SKOS.prefLabel) or g.value(URIRef(a), RDFS.label) or "")
        final, _, text = texts.get(title, (None, None, ""))
        if not text or final != label:
            continue
        pages_used += 1
        for f in sorted(files_of(text)):
            out[f].append(a.rsplit("/", 1)[1])
    return out, pages_used


def request(titles):
    query = {"action": "query", "titles": "|".join("File:" + t for t in titles), "prop": "imageinfo|categories|templates",
             "iiprop": "url|size|mime|sha1|user|timestamp", "cllimit": "max", "tllimit": "max", "format": "json",
             "formatversion": 2}
    merged = {}
    while True:
        req = urllib.request.Request(API + "?" + urllib.parse.urlencode(query), headers={"User-Agent": UA})
        for wait in (5, 30, 120, None):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = json.load(r)
                break
            except OSError:
                if wait is None:
                    raise
                time.sleep(wait)
        for p in data.get("query", {}).get("pages", []):
            m = merged.setdefault(p["title"], dict(p, categories=[], templates=[]))
            m["categories"] += [c["title"] for c in p.get("categories", [])]
            m["templates"] += [t["title"] for t in p.get("templates", [])]
        for key in ("normalized",):
            merged.setdefault("_" + key, []).extend(data.get("query", {}).get(key, []))
        if "continue" not in data:
            return merged
        query.update(data["continue"])
        time.sleep(1)


def fetch():
    os.makedirs(CACHE, exist_ok=True)
    files, used = page_files()
    todo = sorted(files)
    batches = (len(todo) + BATCH - 1) // BATCH
    print(f"{used} pages titled as their aesthetic, {len(todo)} files: {batches} requests", flush=True)
    for i in range(0, len(todo), BATCH):
        path = os.path.join(CACHE, f"batch_{i // BATCH:04d}.json")
        if os.path.exists(path) and json.load(open(path))["titles"] == todo[i:i + BATCH]:
            continue
        data = request(todo[i:i + BATCH])
        json.dump({"titles": todo[i:i + BATCH], "fetched": time.strftime("%Y-%m-%dT%H:%M:%S"), "pages": data},
                  open(path, "w"), ensure_ascii=False)
        if (i // BATCH + 1) % 25 == 0:
            print(f"  {i // BATCH + 1}/{batches} requests", flush=True)
        time.sleep(1)
    print("done", flush=True)


def licence(templates):
    found = [LICENCES[t.removeprefix("Template:")] for t in templates if t.removeprefix("Template:") in LICENCES]
    return found[0] if found else "none"


def rows_from_cache():
    files, used = page_files()
    info = {}
    for n in sorted(os.listdir(CACHE)):
        batch = json.load(open(os.path.join(CACHE, n)))
        norm = {x["from"]: x["to"] for x in batch["pages"].get("_normalized", [])}
        for t in batch["titles"]:
            info[t] = batch["pages"].get(norm.get("File:" + t, "File:" + t), {})
    rows = []
    for f, aesthetics in sorted(files.items()):
        p = info.get(f, {})
        ii = (p.get("imageinfo") or [{}])[0]
        exists = not p.get("missing") and bool(ii)
        rows.append({"file": f, "aesthetics": ";".join(aesthetics), "exists": "yes" if exists else "no",
                     "licence": licence(p.get("templates", [])) if exists else "", "mime": ii.get("mime", ""),
                     "width": ii.get("width", ""), "height": ii.get("height", ""), "sha1": ii.get("sha1", ""),
                     "uploader": ii.get("user", ""), "uploaded": ii.get("timestamp", ""), "url": ii.get("url", ""),
                     "templates": ";".join(t.removeprefix("Template:") for t in p.get("templates", [])),
                     "categories": ";".join(c.removeprefix("Category:") for c in p.get("categories", []))})
    return rows, used


def get(api, params):
    params = dict(params, format="json", formatversion=2, maxlag=5)
    req = urllib.request.Request(api + "?" + urllib.parse.urlencode(params), headers={"User-Agent": UA})
    for wait in (5, 30, 120, None):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.load(r)
            if data.get("error", {}).get("code") != "maxlag":
                return data
        except OSError:
            if wait is None:
                raise
        time.sleep(wait or 5)
    return data


def batched(folder, api, titles, params):
    """{title: page} for titles, 50 per request, cached per batch in folder."""
    os.makedirs(folder, exist_ok=True)
    out = {}
    for i in range(0, len(titles), BATCH):
        part = titles[i:i + BATCH]
        path = os.path.join(folder, f"batch_{i // BATCH:04d}.json")
        cached = json.load(open(path)) if os.path.exists(path) else None
        if not cached or cached["titles"] != part:
            cached = {"titles": part, "fetched": time.strftime("%Y-%m-%dT%H:%M:%S"),
                      "response": get(api, dict(params, titles="|".join(part)))}
            json.dump(cached, open(path, "w"), ensure_ascii=False)
            time.sleep(1)
        q = cached["response"].get("query", {})
        norm = {n["from"]: n["to"] for n in q.get("normalized", [])}
        by_title = {p["title"]: p for p in q.get("pages", [])}
        out.update({t: by_title.get(norm.get(t, t), {}) for t in part})
    return out


def sources():
    """{wiki file: (Commons file, Commons licence)} for the files claiming a free licence whose page links Commons."""
    rows, _ = rows_from_cache()
    free = sorted("File:" + r["file"] for r in rows if r["licence"] in FREE)
    texts = batched(FILEPAGE_CACHE, API, free, {"action": "query", "prop": "revisions", "rvprop": "content",
                                                "rvslots": "main"})
    linked = {}
    for t, p in texts.items():
        text = ((p.get("revisions") or [{}])[0].get("slots", {}).get("main", {}).get("content", ""))
        m = COMMONS_LINK.search(text)
        if m:
            linked[t[5:]] = "File:" + urllib.parse.unquote(m.group(1)[5:] if m.group(1) else m.group(2)).replace("_", " ")
    files = batched(COMMONS_CACHE, COMMONS, sorted(set(linked.values())),
                    {"action": "query", "prop": "imageinfo", "iiprop": "extmetadata",
                     "iiextmetadatafilter": "LicenseShortName"}) if linked else {}
    out = {}
    for wiki_file, commons_file in linked.items():
        p = files.get(commons_file, {})
        meta = (p.get("imageinfo") or [{}])[0].get("extmetadata", {})
        out[wiki_file] = (commons_file if not p.get("missing") and p else commons_file + " (not on Commons)",
                          meta.get("LicenseShortName", {}).get("value", ""))
    return out, len(free)


def commons():
    found, looked = sources()
    print(f"{looked} file pages claiming a free licence read: {len(found)} give a Commons source", flush=True)
    report()


def report():
    rows, used = rows_from_cache()
    found = sources()[0] if os.path.exists(FILEPAGE_CACHE) else {}
    for r in rows:
        r["commons_file"], r["commons_licence"] = found.get(r["file"], ("", ""))
    with open(os.path.join(OUT, "wiki_images.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    on_wiki = [r for r in rows if r["exists"] == "yes"]
    matched = [r for r in on_wiki if r["commons_licence"]]
    per_aesthetic = defaultdict(lambda: Counter())
    for r in on_wiki:
        for a in r["aesthetics"].split(";"):
            per_aesthetic[a]["all"] += 1
            per_aesthetic[a]["on Commons"] += r in matched
    summary = {"pages": used, "files": len(rows), "on_the_wiki": len(on_wiki),
               "licence": dict(Counter(r["licence"] for r in on_wiki).most_common()),
               "free_claims": sum(1 for r in on_wiki if r["licence"] in FREE),
               "free_claims_with_a_commons_source": sum(1 for r in on_wiki if r["commons_file"]),
               "verified_on_commons": len(matched),
               "commons_licences": dict(Counter(r["commons_licence"] for r in matched).most_common()),
               "aesthetics_with_files": len(per_aesthetic),
               "aesthetics_with_a_commons_file": sum(1 for c in per_aesthetic.values() if c["on Commons"]),
               "on_several_pages": sum(1 for r in on_wiki if ";" in r["aesthetics"])}
    json.dump(summary, open(os.path.join(OUT, "wiki_images_report.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"fetch": fetch, "commons": commons, "report": report}[sys.argv[1]]()
