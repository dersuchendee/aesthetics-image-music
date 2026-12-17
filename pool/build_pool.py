"""Build a licensed image pool for aesthetics from Wikimedia Commons.

Aesthetic -> Wikidata (KG owl:sameAs) -> Commons category (P373) and image (P18).
Takes up to PER_CATEGORY files per category (direct members, Commons sort
order), keeps only files whose Commons `License` code is CC0, public domain,
CC BY or CC BY-SA, stores the raw imageinfo response as evidence, and
downloads a 330px thumbnail. Excluded files are logged with the reason.

Usage: ../.venv/bin/python build_pool.py [--per-category 20] [--no-download]
"""
import argparse
import csv
import sys
import hashlib
import html
import json
import os
import re
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data", "pool")
IMAGES = os.path.join(DATA, "images")
CACHE = os.path.join(DATA, "api_cache")
API = "https://commons.wikimedia.org/w/api.php"
UA = "aesthetics-perspectives-pilot/0.1 (https://github.com/<repository>; research pilot)"
THUMB_WIDTH = 330
ACCEPTED_LICENSE = re.compile(r"^(cc0|pd|cc-by-\d.*|cc-by-sa-\d.*)$")
ACCEPTED_MIME = {"image/jpeg", "image/png", "image/webp", "image/tiff"}
EXTMETA = "License|LicenseShortName|LicenseUrl|Artist|Credit|AttributionRequired|UsageTerms|Copyrighted|Restrictions|DateTimeOriginal"


def get(params, retries=5):
    params = dict(params, format="json", formatversion="2", maxlag="5")
    url = API + "?" + urllib.parse.urlencode(params)
    cached = os.path.join(CACHE, hashlib.sha1(url.encode()).hexdigest() + ".json")
    if os.path.exists(cached):
        return json.load(open(cached))
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.load(r)
            if data.get("error", {}).get("code") == "maxlag":
                time.sleep(5 * (attempt + 1))
                continue
            json.dump(data, open(cached, "w"))
            time.sleep(0.1)
            return data
        except Exception as e:
            print(f"  retry {attempt + 1}: {e!r}"[:200], file=sys.stderr, flush=True)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"API failed: {url}")


def plain(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s or ""))).strip()


def category_files(category, limit):
    data = get({"action": "query", "list": "categorymembers", "cmtitle": "Category:" + category,
                "cmtype": "file", "cmlimit": str(min(limit * 3, 500))})
    return [m["title"] for m in data.get("query", {}).get("categorymembers", [])]


def imageinfo(titles):
    out = {}
    for i in range(0, len(titles), 50):
        if i % 500 == 0:
            print(f"imageinfo {i}/{len(titles)}", flush=True)
        data = get({"action": "query", "titles": "|".join(titles[i:i + 50]), "prop": "imageinfo",
                    "iiprop": "url|sha1|mime|size|user|timestamp|extmetadata",
                    "iiextmetadatafilter": EXTMETA, "iiurlwidth": str(THUMB_WIDTH)})
        for p in data.get("query", {}).get("pages", []):
            out[p["title"]] = p
    return out


def download(url, path, retries=5):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                body = r.read()
            with open(path, "wb") as f:
                f.write(body)
            time.sleep(0.2)
            return hashlib.sha256(body).hexdigest()
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(10 * (attempt + 1))
                continue
            return None
        except Exception:
            time.sleep(3 * (attempt + 1))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-category", type=int, default=20)
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()
    os.makedirs(IMAGES, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    pairs = json.load(open(os.path.join(ROOT, "data", "aesthetic_wikidata.json")))
    rows = json.load(open(os.path.join(ROOT, "data", "wikidata", "aesthetic_items.json")))
    aesthetics_of = defaultdict(set)
    for a, q in pairs:
        aesthetics_of[q.rsplit("/", 1)[-1]].add(a)

    # (file title) -> set of (aesthetic, source)
    labels = defaultdict(set)
    for r in rows:
        qid = r["item"]["value"].rsplit("/", 1)[-1]
        for a in aesthetics_of[qid]:
            if "image" in r:
                title = "File:" + urllib.parse.unquote(r["image"]["value"].rsplit("/", 1)[-1]).replace("_", " ")
                labels[title].add((a, f"wikidata:{qid}:P18"))
    cats = {}
    for r in rows:
        if "commonscat" in r:
            cats.setdefault(r["commonscat"]["value"], set()).add(r["item"]["value"].rsplit("/", 1)[-1])
    cat_counts = {}
    for n, (cat, qids) in enumerate(sorted(cats.items())):
        if n % 25 == 0:
            print(f"category {n}/{len(cats)}", flush=True)
        files = category_files(cat, args.per_category)
        cat_counts[cat] = len(files)
        for title in files:
            for qid in qids:
                for a in aesthetics_of[qid]:
                    labels[title].add((a, f"commons:Category:{cat}"))
    print(f"{len(cats)} categories, {len(labels)} candidate files", flush=True)

    info = imageinfo(sorted(labels))
    with open(os.path.join(DATA, "imageinfo_evidence.jsonl"), "w") as f:
        for title in sorted(info):
            f.write(json.dumps({"retrieved_at": retrieved_at, "page": info[title]}) + "\n")

    kept, excluded = [], []
    per_cat_kept = defaultdict(int)
    for title in sorted(labels):
        page = info.get(title)
        ii = (page or {}).get("imageinfo", [{}])[0] if page and "imageinfo" in page else None
        if ii is None:
            excluded.append({"file_title": title, "reason": "missing on Commons"})
            continue
        meta = {k: v.get("value") for k, v in ii.get("extmetadata", {}).items()}
        lic = (meta.get("License") or "").lower()
        reason = None
        if ii.get("mime") not in ACCEPTED_MIME:
            reason = f"mime {ii.get('mime')}"
        elif not ACCEPTED_LICENSE.match(lic):
            reason = f"license '{lic or meta.get('LicenseShortName') or 'none'}' not CC0/PD/CC BY/CC BY-SA"
        srcs = sorted(labels[title])
        cat_srcs = [s for _, s in srcs if s.startswith("commons:")]
        if reason is None and cat_srcs and all(per_cat_kept[s] >= args.per_category for s in cat_srcs) \
                and not any(s.endswith(":P18") for _, s in srcs):
            reason = "category cap reached"
        if reason:
            excluded.append({"file_title": title, "reason": reason, "description_url": ii.get("descriptionurl")})
            continue
        for s in set(cat_srcs):
            per_cat_kept[s] += 1
        kept.append({
            "image_id": ii["sha1"], "file_title": title, "description_url": ii["descriptionurl"],
            "original_url": ii["url"], "thumb_url": ii.get("thumburl", ii["url"]),
            "local_path": os.path.join("data", "pool", "images", ii["sha1"] + ".jpg"),
            "mime": ii["mime"], "width": ii["width"], "height": ii["height"],
            "license_code": lic, "license_short_name": meta.get("LicenseShortName"),
            "license_url": meta.get("LicenseUrl"), "artist": plain(meta.get("Artist")),
            "credit": plain(meta.get("Credit")), "attribution_required": meta.get("AttributionRequired"),
            "usage_terms": meta.get("UsageTerms"), "restrictions": meta.get("Restrictions"),
            "uploader": ii.get("user"), "upload_timestamp": ii.get("timestamp"),
            "retrieved_at": retrieved_at,
            "labels": "|".join(sorted({a for a, _ in srcs})),
            "label_sources": "|".join(sorted({s for _, s in srcs})),
        })

    if not args.no_download:
        for i, row in enumerate(kept):
            path = os.path.join(ROOT, row["local_path"])
            row["thumb_sha256"] = download(row["thumb_url"], path) if not os.path.exists(path) else \
                hashlib.sha256(open(path, "rb").read()).hexdigest()
            if row["thumb_sha256"] is None:
                row["download_failed"] = True
            if i % 200 == 0:
                print(f"downloaded {i}/{len(kept)}", flush=True)

    fields = list(kept[0].keys()) + [k for k in ("thumb_sha256", "download_failed") if k not in kept[0]]
    with open(os.path.join(DATA, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(kept)
    with open(os.path.join(DATA, "excluded.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file_title", "reason", "description_url"])
        w.writeheader()
        w.writerows(excluded)
    json.dump(cat_counts, open(os.path.join(DATA, "category_sizes.json"), "w"), indent=1)
    print(f"kept {len(kept)}, excluded {len(excluded)}")


if __name__ == "__main__":
    main()
