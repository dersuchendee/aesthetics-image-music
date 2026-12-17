"""New images for the pool, after the hand checks -> data/pool/additions.csv (+ additions_report.json).

Two sources, both only for aesthetics that are candidates, not held out (they get no training images) and not
left out (data/pool/left_out.csv):
  gemini  Gemini's picks (data/pool/gemini_selection.csv) after the hand check of a sample of 5 per aesthetic
          (handcheck/check_gemini_sample.xlsx): "keep" stays, "drop" goes, KEEP_UNSURE decides "unsure". An
          unchecked pick stays only if its aesthetic's checked sample had at most UNCHECKED_MAX_DROPS drops; an
          aesthetic with no checked pick keeps none of its unchecked picks (the check found about a third of the
          picks wrong, 9 December 2026).
  hand    the links pasted in handcheck/add_images_by_tier.xlsx (any tier tab, cells "Image 1"...): Commons files,
          and Flickr photos (found through Openverse), whose licence comes from Flickr's public oEmbed endpoint
          (one request a second, cached in data/pool/api_cache/flickr_<id>.json). Other sites are not used.

Every Commons file is looked up on the Commons API (pool/build_pool.py, cached in data/pool/api_cache/), and every
file must pass the pool's own rules: licence CC0, public domain, CC BY or CC BY-SA, and a JPEG, PNG, WebP or TIFF file. Flickr
photos may have any Creative Commons licence or the Public Domain Mark, NonCommercial and NoDerivatives included
(decided 9 December 2026: the study is non-commercial research and shares no modified images; in a public release
such photos can only be listed as links); "All rights reserved" is rejected. A Flickr
photo's id is the SHA-1 of the image Flickr serves (640 px), and its thumbnail is that image at 330 px. The rows
have the columns of data/pool/manifest.csv (plus added_by, hand_check), with the aesthetic as label; the 330 px
thumbnail goes to data/pool/images/ (copied from Gemini's folders when it is there, downloaded otherwise).

The workbooks are only read. The re-split that uses these rows is a separate step (resplit.py; the image
splits are on hold).

PIPELINE_OUT / PIPELINE_LIMIT (smoke test): write to PIPELINE_OUT/pool/ and take at most that many Gemini picks.

Usage: python3 add_images.py      (system Python: openpyxl)
"""
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone

from openpyxl import load_workbook
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
POOL = os.path.join(ROOT, "data", "pool")
sys.path.insert(0, os.path.join(ROOT, "pool"))
from build_pool import ACCEPTED_LICENSE, ACCEPTED_MIME, THUMB_WIDTH, UA, download, imageinfo, plain  # noqa: E402

OUT = os.path.join(os.environ["PIPELINE_OUT"], "pool") if os.environ.get("PIPELINE_OUT") else POOL
LIMIT = int(os.environ.get("PIPELINE_LIMIT", "0"))
KEEP_UNSURE, UNCHECKED_MAX_DROPS = True, 1
R = "https://w3id.org/aesthetics-kg/resource/aesthetic/"
FILE = re.compile(r"(?:File:|/wikipedia/commons/(?:thumb/)?\w/\w\w/)([^/?#|]+)")
FLICKR = re.compile(r"(?:staticflickr\.com/(?:\d+/)+|flickr\.com/photos/[^/]+/)(\d+)")
FLICKR_OK = re.compile(r"creativecommons\.org/(?:licenses/by(?:-nc)?(?:-sa|-nd)?/|publicdomain/(?:zero|mark)/)")
B58 = "123456789abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ"  # flic.kr short links


def file_title(text):
    m = FILE.search(urllib.parse.unquote(str(text or "")))
    return "File:" + m.group(1).replace("_", " ").strip() if m else None


def rows_of(ws):
    rows = list(ws.iter_rows())
    head = [str(c.value).strip() if c.value is not None else "" for c in rows[0]]
    for row in rows[1:]:
        yield {h: c for h, c in zip(head, row) if h}


def hand_checks():
    path = os.path.join(POOL, "handcheck", "check_gemini_sample.xlsx")
    out = {}
    for r in rows_of(load_workbook(path, read_only=False)["Check"]):
        decision = str(r["Decision"].value or "").strip().lower()
        if r["image_id"].value and decision:
            out[(r["aesthetic_id"].value, r["image_id"].value)] = decision
    return out


def hand_additions():
    path = os.path.join(POOL, "handcheck", "add_images_by_tier.xlsx")
    out = []
    for ws in load_workbook(path, read_only=False).worksheets:
        if ws.title.startswith("How to"):
            continue
        for r in rows_of(ws):
            slug = r.get("aesthetic_id").value if r.get("aesthetic_id") else None
            for h, cell in r.items():
                if slug and h.startswith("Image "):
                    link = cell.hyperlink.target if cell.hyperlink else cell.value
                    title = file_title(link) or file_title(cell.value)
                    flickr = FLICKR.search(str(link or "")) or FLICKR.search(str(cell.value or ""))
                    if title:
                        out.append((slug, title, ws.title))
                    elif flickr:
                        out.append((slug, ("flickr", flickr.group(1)), ws.title))
                    elif cell.value:
                        out.append((slug, None, f"{ws.title}: not a Commons file link: {cell.value}"))
    return out


def manifest_row(title, page, slug, source, retrieved_at):
    """The pool's manifest row for a file, or (None, reason), with the rules of pool/build_pool.py."""
    ii = page["imageinfo"][0] if page and "imageinfo" in page else None
    if ii is None:
        return None, "missing on Commons"
    meta = {k: v.get("value") for k, v in ii.get("extmetadata", {}).items()}
    lic = (meta.get("License") or "").lower()
    if ii.get("mime") not in ACCEPTED_MIME:
        return None, f"mime {ii.get('mime')}"
    if not ACCEPTED_LICENSE.match(lic):
        return None, f"licence '{lic or meta.get('LicenseShortName') or 'none'}' not CC0/PD/CC BY/CC BY-SA"
    return {
        "image_id": ii["sha1"], "file_title": title, "description_url": ii["descriptionurl"],
        "original_url": ii["url"], "thumb_url": ii.get("thumburl", ii["url"]),
        "local_path": os.path.join("data", "pool", "images", ii["sha1"] + ".jpg"),
        "mime": ii["mime"], "width": ii["width"], "height": ii["height"],
        "license_code": lic, "license_short_name": meta.get("LicenseShortName"),
        "license_url": meta.get("LicenseUrl"), "artist": plain(meta.get("Artist")),
        "credit": plain(meta.get("Credit")), "attribution_required": meta.get("AttributionRequired"),
        "usage_terms": meta.get("UsageTerms"), "restrictions": meta.get("Restrictions"),
        "uploader": ii.get("user"), "upload_timestamp": ii.get("timestamp"), "retrieved_at": retrieved_at,
        "labels": R + slug, "label_sources": source,
    }, None


def flickr_info(photo_id):
    """Flickr's public oEmbed answer for a photo (licence, author, page, image), cached."""
    path = os.path.join(POOL, "api_cache", f"flickr_{photo_id}.json")
    if os.path.exists(path):
        return json.load(open(path))
    n, short = int(photo_id), ""
    while n:
        n, r = divmod(n, 58)
        short = B58[r] + short
    url = "https://www.flickr.com/services/oembed/?format=json&maxwidth=640&url=" + \
          urllib.parse.quote(f"https://flic.kr/p/{short}", safe="")
    time.sleep(1)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=30) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        data = {"error": e.code}
    with open(path, "w") as f:
        json.dump(data, f)
    return data


def flickr_row(photo_id, slug, source, retrieved_at):
    """The manifest row of a Flickr photo, its thumbnail saved; or (None, reason)."""
    d = flickr_info(photo_id)
    if d.get("type") != "photo" or not d.get("url"):
        return None, f"missing on Flickr ({d.get('error', d.get('type'))})"
    lic = d.get("license") or "none"
    if not FLICKR_OK.search(d.get("license_url") or ""):
        return None, f"licence '{lic}' not Creative Commons or public domain"
    req = urllib.request.Request(d["url"], headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        body = r.read()
    im = Image.open(io.BytesIO(body))
    image_id, (width, height), mime = hashlib.sha1(body).hexdigest(), im.size, Image.MIME.get(im.format)
    if mime not in ACCEPTED_MIME:
        return None, f"mime {mime}"
    path = os.path.join(OUT, "images", image_id + ".jpg")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    thumb = im.convert("RGB")
    thumb.thumbnail((THUMB_WIDTH, 10 * THUMB_WIDTH))
    thumb.save(path, "JPEG", quality=90)
    code = "pd" if "publicdomain/mark" in d["license_url"] else "cc0" if "publicdomain/zero" in d["license_url"] \
        else lic.lower().replace(" ", "-")
    return {
        "image_id": image_id, "file_title": f"Flickr {photo_id}: {d.get('title', '')}", "description_url": d["web_page"],
        "original_url": d["url"], "thumb_url": d["url"],
        "local_path": os.path.join("data", "pool", "images", image_id + ".jpg"), "mime": mime,
        "width": width, "height": height, "license_code": code, "license_short_name": lic,
        "license_url": d["license_url"], "artist": d.get("author_name"), "credit": d.get("author_url"),
        "attribution_required": "false" if code in ("pd", "cc0") else "true", "usage_terms": lic, "restrictions": "",
        "uploader": "flickr:" + (d.get("author_name") or photo_id), "upload_timestamp": "", "retrieved_at": retrieved_at,
        "labels": R + slug, "label_sources": source,
    }, None


def thumbnail(row):
    path = os.path.join(OUT, "images", row["image_id"] + ".jpg")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        for folder in ("images", "new_images", "new_candidates"):
            src = os.path.join(POOL, folder, row["image_id"] + ".jpg")
            if os.path.exists(src):
                shutil.copyfile(src, path)
                break
        else:
            return download(row["thumb_url"], path)
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(os.path.join(ROOT, "data", "splits", "candidates.csv"), encoding="utf-8") as f:
        cand = {r["aesthetic"] for r in csv.DictReader(f)}
    with open(os.path.join(ROOT, "data", "splits", "songs_report.json"), encoding="utf-8") as f:
        h = json.load(f)["held_out"]
    held = set(h["with_images"]) | set(h["without_images"])
    usable = lambda slug: slug in cand and slug not in held
    report = Counter()

    checks = hand_checks()
    sample = {}
    for (a, _), d in checks.items():
        if d in ("keep", "drop", "unsure"):
            sample.setdefault(a, Counter())[d] += 1
    passes = lambda a: a in sample and sample[a]["drop"] <= UNCHECKED_MAX_DROPS
    wanted = []  # (slug, file title or ("flickr", id), added_by, hand_check)
    with open(os.path.join(POOL, "gemini_selection.csv"), encoding="utf-8") as f:
        picks = sorted(csv.DictReader(f), key=lambda r: (r["aesthetic"], r["image_id"]))
    for r in picks[:LIMIT] if LIMIT else picks:
        decision = checks.get((r["aesthetic"], r["image_id"]), "unchecked")
        report[f"gemini: {decision}"] += 1
        if not usable(r["aesthetic"]):
            report["gemini: aesthetic not usable"] += 1
        elif decision == "drop" or (decision == "unsure" and not KEEP_UNSURE):
            continue
        elif decision == "unchecked" and not passes(r["aesthetic"]):
            report["gemini: unchecked, aesthetic's sample " + ("failed" if r["aesthetic"] in sample else "not checked")] += 1
        else:
            wanted.append((r["aesthetic"], r["file_title"], "gemini", decision))
    for slug, title, tab in hand_additions():
        report["hand: links"] += 1
        if title is None:
            report["hand: " + tab] += 1
        elif not usable(slug):
            report["hand: aesthetic not usable"] += 1
        else:
            wanted.append((slug, title, "hand", tab))

    info = imageinfo(sorted({t for _, t, _, _ in wanted if isinstance(t, str)}))
    rows, seen = [], set()
    for slug, title, added_by, check in wanted:
        source = f"{added_by}:{datetime.now():%Y-%m-%d}"
        if isinstance(title, tuple):
            row, why = flickr_row(title[1], slug, source, retrieved_at)
            added_by = "hand (flickr)"
        else:
            row, why = manifest_row(title, info.get(title), slug, source, retrieved_at)
        if row is None:
            report[f"{added_by}: {why.split(' ')[0]} rejected"] += 1
            continue
        if (slug, row["image_id"]) in seen:
            report[f"{added_by}: duplicate"] += 1
            continue
        seen.add((slug, row["image_id"]))
        row["thumb_sha256"] = thumbnail(row)
        row["download_failed"] = row["thumb_sha256"] is None
        row["added_by"], row["hand_check"] = added_by, check
        rows.append(row)
        report[f"{added_by}: added"] += 1
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(POOL, "manifest.csv"), encoding="utf-8") as f:
        fields = next(csv.reader(f)) + ["added_by", "hand_check"]
    with open(os.path.join(OUT, "additions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    report = dict(sorted(report.items()))
    report["aesthetics_with_additions"] = len({r["labels"] for r in rows})
    with open(os.path.join(OUT, "additions_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
