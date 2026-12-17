"""Second language-model pass over the Commons image pool, with gemini-4-neon on Vertex AI.

For each aesthetic (the 240 in the pool and the 170 song aesthetics without pool images), except
those with sexual themes (data/pool/left_out.csv):
  1. plan     the model reads the aesthetic's definition in the KG (first 3,000 words) and
              writes its visual characteristics, related subjects (especially well-known
              artworks, buildings, objects), Commons categories and search queries
  2. collect  candidates from Commons (3 aesthetics at a time), round-robin over sources: the rest of the aesthetic's
              own categories (pool builder capped them at 20 files), the suggested categories
              that exist, and Commons search. Any licence Commons accepts, recorded per file;
              no GIF, PDF, audio or video; SVG as its PNG rendering. Up to NEW_PER_AESTHETIC
              new files, 330px thumbnails in data/pool/new_candidates/
  3. judge    the model scores the pool's images and the new candidates 0-3 from the thumbnail
              alone, against the visual characteristics, and flags images that only refer to
              the aesthetic (documents, portraits of its artists)
  4. select   up to 25 per aesthetic with score 2 or 3, best first, no near-duplicates, at
              most 5 per uploader and 3 per suggested category or search; new files are copied
              to data/pool/new_images/. A file found through a category or search named after a
              song artist (data/music/artists.csv) is flagged. Aesthetics with none are gaps.

Each aesthetic's results are cached in data/pool/gemini/aesthetics/<slug>.json, so a rerun
continues where it stopped. Every call's tokens and cost go to data/pool/gemini/usage.csv; no
call starts once the spend reaches --cap dollars. Login: the gcloud account (no key file).

Usage: python3 pool/gemini_select.py [--only classicism,industrial] [--cap 85] [--select-only]
"""
import argparse
import csv
import datetime
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import google.auth.credentials
from google import genai
from google.genai import errors, types
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_pool import download, get, imageinfo, plain  # noqa: E402  (Commons API, cached)
from commons_check import aesthetic_info  # noqa: E402

ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data", "pool")
OUT = os.path.join(DATA, "gemini")
PER_AESTHETIC = os.path.join(OUT, "aesthetics")
CANDIDATES = os.path.join(DATA, "new_candidates")
NEW_IMAGES = os.path.join(DATA, "new_images")
R = "https://w3id.org/aesthetics-kg/resource/aesthetic/"

PROJECT, LOCATION, MODEL = os.environ.get("GOOGLE_CLOUD_PROJECT", ""), "global", "gemini-4-neon"
PRICE_IN, PRICE_OUT = 3.00, 15.00  # $ per million tokens, gemini-4-neon, global endpoint, Dec 2026
DEFINITION_WORDS, NEW_PER_AESTHETIC, BATCH, KEEP, PER_UPLOADER, PER_SOURCE = 3000, 50, 25, 25, 5, 3
MIME = {"image/jpeg", "image/png", "image/webp", "image/tiff", "image/svg+xml"}
WORKERS, COLLECTORS = 6, 3  # model calls at a time; aesthetics collected at a time (Commons requests at once)


class GcloudCredentials(google.auth.credentials.Credentials):
    """Access tokens from the logged-in gcloud account, renewed before they expire."""

    def refresh(self, request):
        self.token = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
        now = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
        self.expiry = now + datetime.timedelta(minutes=5)  # gcloud may hand back a token near its end

    def expire(self):
        self.expiry = datetime.datetime(2000, 1, 1)


CREDENTIALS = GcloudCredentials()


class OverBudget(Exception):
    pass


class Meter:
    """Running cost from usage.csv; refuses new calls once the cap is reached."""

    FIELDS = ["time", "stage", "aesthetic", "prompt_tokens", "image_tokens", "output_tokens",
              "thinking_tokens", "dollars"]

    def __init__(self, cap):
        self.cap, self.lock = cap, threading.Lock()
        self.path = os.path.join(OUT, "usage.csv")
        self.spent = 0.0
        if os.path.exists(self.path):
            self.spent = sum(float(r["dollars"]) for r in csv.DictReader(open(self.path)))
        else:
            with open(self.path, "w", newline="") as f:
                csv.writer(f).writerow(self.FIELDS)

    def check(self):
        if self.spent >= self.cap:
            raise OverBudget(f"spent ${self.spent:.2f} of the ${self.cap:.2f} cap")

    def add(self, stage, aesthetic, u):
        prompt, out, think = u.prompt_token_count or 0, u.candidates_token_count or 0, u.thoughts_token_count or 0
        image = sum(d.token_count for d in (u.prompt_tokens_details or []) if d.modality.name == "IMAGE")
        dollars = (prompt * PRICE_IN + (out + think) * PRICE_OUT) / 1e6
        with self.lock:
            self.spent += dollars
            with open(self.path, "a", newline="") as f:
                csv.writer(f).writerow([datetime.datetime.now().isoformat(timespec="seconds"), stage, aesthetic,
                                        prompt, image, out, think, f"{dollars:.5f}"])


PLAN_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "visual_summary": {"type": "STRING"},
        "related_subjects": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
            "subject": {"type": "STRING"}, "why": {"type": "STRING"},
            "commons_categories": {"type": "ARRAY", "items": {"type": "STRING"}}},
            "required": ["subject", "why", "commons_categories"]}},
        "commons_categories": {"type": "ARRAY", "items": {"type": "STRING"}},
        "search_queries": {"type": "ARRAY", "items": {"type": "STRING"}},
        "commons_note": {"type": "STRING"},
    },
    "required": ["visual_summary", "related_subjects", "commons_categories", "search_queries", "commons_note"],
}

JUDGE_SCHEMA = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
    "id": {"type": "STRING"}, "score": {"type": "INTEGER"}, "meta": {"type": "BOOLEAN"},
    "reason": {"type": "STRING"}}, "required": ["id", "score", "meta", "reason"]}}

PLAN_PROMPT = """We are selecting Wikimedia Commons images that best represent the aesthetic "{label}".
Below is its description from a knowledge graph built from the Aesthetics Wiki.

1. Understand the aesthetic: from the description, identify its defining visual characteristics.
2. Plan where Commons may have images that visually embody it. Do not plan for images that merely
   mention it or are associated with it: for example, manuscripts discussing Classicism or portraits
   of painters or sculptors associated with it. People count only when their visible appearance
   (clothing, styling) shows the aesthetic.
3. Explore related subjects: identify relevant artworks, objects, architecture, designs, places or
   other subjects that visually embody the aesthetic, especially the most important ones (historically
   or popularly widely known), e.g. the Venus de Milo for Classicism. For an aesthetic defined by a
   music scene, prefer the scene's fashion, places, objects and record or poster design over photos of
   named performers, and suggest at most 2 performers: their photos tie images to particular artists.
4. Report gaps explicitly: if Commons is unlikely to have suitable images (for example, the aesthetic
   lives mostly in recent copyrighted media), say so in commons_note rather than suggesting weak matches.

Return:
- visual_summary: what an image of this aesthetic shows (subjects, settings, clothing, objects,
  materials, colours, graphic style, era), at most 120 words, visual features only.
- related_subjects: up to 8, each with why it embodies the aesthetic and the Wikimedia Commons
  category names most likely to hold its images (exact Commons spelling, without "Category:").
- commons_categories: up to 6 further Commons category names likely to hold suitable images.
- search_queries: up to 6 short English queries for the Commons file search.
- commons_note: how well Commons is likely to cover this aesthetic, one sentence.

Description of {label}:
{definition}"""

JUDGE_PROMPT = """Aesthetic: {label}
Its defining visual characteristics: {summary}

Rate each of the {n} images ({first} to {last}) for how well it represents this aesthetic, judging only
what is visible in the image itself.
3 = a strong, clear example: someone who knows the aesthetic would recognise it at once.
2 = a good example: most defining characteristics are visible.
1 = weak: related, but the aesthetic is barely or only partly visible.
0 = does not show the aesthetic.
Set meta to true for images that only refer to the aesthetic without embodying it: documents,
manuscripts or text about it, portraits of artists or designers associated with it, exhibition signs.
Meta images score 0 or 1. Logos, graphic design and typography count when they are themselves in
the aesthetic's style.
Return one entry per image with its id, score, meta, and a reason of at most 15 words."""


def load(slug):
    path = os.path.join(PER_AESTHETIC, slug + ".json")
    return json.load(open(path)) if os.path.exists(path) else {"aesthetic": slug}


def save(slug, state):
    path = os.path.join(PER_AESTHETIC, slug + ".json")
    json.dump(state, open(path + ".tmp", "w"), indent=1, ensure_ascii=False)
    os.replace(path + ".tmp", path)


def call(client, meter, stage, slug, contents, schema, thinking):
    for attempt in range(6):
        meter.check()
        try:
            r = client.models.generate_content(model=MODEL, contents=contents, config=types.GenerateContentConfig(
                response_mime_type="application/json", response_schema=schema,
                media_resolution="MEDIA_RESOLUTION_LOW",
                thinking_config=types.ThinkingConfig(thinking_level=thinking)))
            meter.add(stage, slug, r.usage_metadata)
            return json.loads(r.text)
        except OverBudget:
            raise
        except errors.ClientError as e:
            if e.code == 401:  # token expired between renewals
                CREDENTIALS.expire()
                continue
            if e.code != 429:  # a bad request will not get better by waiting
                raise
            print(f"  {slug} {stage} rate limited, retry {attempt + 1}", flush=True)
            time.sleep(min(120, 10 * 2 ** attempt))
        except Exception as e:
            print(f"  {slug} {stage} retry {attempt + 1}: {e!r}"[:300], flush=True)
            time.sleep(min(120, 10 * 2 ** attempt))
    raise RuntimeError(f"{slug} {stage}: gave up")


# ---------- 1. plan ----------

def plan(client, meter, slug, info):
    state = load(slug)
    if "plan" in state:
        return
    label, _, definition = info[slug]
    definition = " ".join(definition.split()[:DEFINITION_WORDS])
    state["label"] = label
    state["plan"] = call(client, meter, "plan", slug, [PLAN_PROMPT.format(label=label, definition=definition)],
                         PLAN_SCHEMA, "medium")
    save(slug, state)
    print(f"planned {slug}", flush=True)


# ---------- 2. collect ----------

def own_categories():
    """{slug: Commons categories of its Wikidata item(s)}, as build_pool.py found them."""
    pairs = json.load(open(os.path.join(ROOT, "data", "aesthetic_wikidata.json")))
    rows = json.load(open(os.path.join(ROOT, "data", "wikidata", "aesthetic_items.json")))
    slugs_of = defaultdict(set)
    for a, q in pairs:
        slugs_of[q.rsplit("/", 1)[-1]].add(a[len(R):])
    cats = defaultdict(set)
    for r in rows:
        if "commonscat" in r:
            for s in slugs_of[r["item"]["value"].rsplit("/", 1)[-1]]:
                cats[s].add(r["commonscat"]["value"])
    return cats


def category_members(category, limit):
    data = get({"action": "query", "list": "categorymembers", "cmtitle": "Category:" + category,
                "cmtype": "file", "cmlimit": str(limit)})
    return [m["title"] for m in data.get("query", {}).get("categorymembers", [])]


def search_files(query, limit=20):
    data = get({"action": "query", "list": "search", "srsearch": query, "srnamespace": "6",
                "srlimit": str(limit)})
    return [m["title"] for m in data.get("query", {}).get("search", [])]


def candidate_row(slug, title, page, source):
    """A usable file's row, or None with the reason it is not usable."""
    ii = page["imageinfo"][0] if page and "imageinfo" in page else None
    if ii is None:
        return None, "missing"
    meta = {k: v.get("value") for k, v in ii.get("extmetadata", {}).items()}
    lic = (meta.get("License") or "").lower()
    if ii.get("mime") not in MIME:
        return None, f"mime {ii.get('mime')}"
    if not lic and not meta.get("LicenseShortName"):
        return None, "no licence"
    if ii.get("mime") != "image/svg+xml" and min(ii.get("width", 0), ii.get("height", 0)) < 200:
        return None, "smaller than 200 px"
    return {
        "aesthetic": slug, "image_id": ii["sha1"], "file_title": title, "description_url": ii["descriptionurl"],
        "thumb_url": ii.get("thumburl", ii["url"]),
        "local_path": os.path.join("data", "pool", "new_candidates", ii["sha1"] + ".jpg"),
        "source": source[0], "source_detail": source[1], "mime": ii["mime"],
        "width": ii.get("width"), "height": ii.get("height"),
        "license_code": lic, "license_short_name": meta.get("LicenseShortName"),
        "license_url": meta.get("LicenseUrl"), "artist": plain(meta.get("Artist")),
        "credit": plain(meta.get("Credit")), "uploader": ii.get("user"),
    }, None


def collect(slug, pool_rows, cats):
    state = load(slug)
    if "candidates" in state:
        return state
    p = state["plan"]
    pool_ids = {r["image_id"] for r in pool_rows}
    pool_titles = {r["file_title"] for r in pool_rows}
    # every source is one list of file titles; they are interleaved so each contributes
    lists = [(("own category", c), [t for t in category_members(c, 200) if t not in pool_titles])
             for c in sorted(cats.get(slug, ()))]
    suggested = list(p["commons_categories"]) + [c for s in p["related_subjects"] for c in s["commons_categories"]]
    seen_cats = set()
    for c in suggested:
        c = re.sub(r"^Category:", "", c).strip()
        if c and c not in seen_cats:
            seen_cats.add(c)
            lists.append((("suggested category", c), category_members(c, 30)))
    for q in [state["label"]] + list(p["search_queries"]) + [s["subject"] for s in p["related_subjects"]]:
        lists.append((("search", q), search_files(q)))
    order, taken = [], set()
    for i in range(max((len(l) for _, l in lists), default=0)):
        for src, l in lists:
            if i < len(l) and l[i] not in taken and l[i] not in pool_titles:
                taken.add(l[i])
                order.append((l[i], src))
    rows, ids, skipped = [], set(pool_ids), defaultdict(int)
    for start in range(0, len(order), 100):
        chunk = order[start:start + 100]
        info = imageinfo([t for t, _ in chunk])
        for title, src in chunk:
            row, why = candidate_row(slug, title, info.get(title), src)
            if row is None:
                skipped[why.split(" ")[0]] += 1
            elif row["image_id"] not in ids:
                ids.add(row["image_id"])
                rows.append(row)
            if len(rows) >= NEW_PER_AESTHETIC:
                break
        if len(rows) >= NEW_PER_AESTHETIC:
            break
    for row in rows:
        path = os.path.join(ROOT, row["local_path"])
        if not os.path.exists(path):
            row["download_failed"] = download(row["thumb_url"], path) is None
    state["candidates"] = [r for r in rows if not r.get("download_failed")]
    state["sources"] = {"lists": len(lists), "titles": len(order), "skipped": dict(skipped)}
    save(slug, state)
    print(f"collected {slug}: {len(state['candidates'])} new candidates from {len(lists)} sources", flush=True)
    return state


# ---------- 3. judge ----------

def mime_of(path):
    fmt = Image.open(path).format
    return {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}.get(fmt)


def judge(client, meter, slug, pool_rows):
    state = load(slug)
    items = [{"image_id": r["image_id"], "local_path": r["local_path"], "source": "pool"} for r in pool_rows] + \
            [{"image_id": r["image_id"], "local_path": r["local_path"], "source": r["source"]}
             for r in state["candidates"]]
    done = state.setdefault("judgements", {})
    todo = [it for it in items if it["image_id"] not in done]
    random.Random(slug).shuffle(todo)
    for start in range(0, len(todo), BATCH):
        batch = todo[start:start + BATCH]
        contents, ids = [], {}
        for k, it in enumerate(batch, 1):
            path = os.path.join(ROOT, it["local_path"])
            mime = mime_of(path)
            if mime is None:
                done[it["image_id"]] = {"score": None, "reason": "unreadable thumbnail"}
                continue
            key = f"img{k:02d}"
            ids[key] = it["image_id"]
            contents += [key, types.Part.from_bytes(data=open(path, "rb").read(), mime_type=mime)]
        if not ids:
            continue
        prompt = JUDGE_PROMPT.format(label=state["label"], summary=state["plan"]["visual_summary"], n=len(ids),
                                     first=min(ids), last=max(ids))
        answer = call(client, meter, "judge", slug, [prompt] + contents, JUDGE_SCHEMA, "low")
        for a in answer:
            if a.get("id") in ids:
                done[ids[a["id"]]] = {"score": a["score"], "meta": a["meta"], "reason": a["reason"]}
        save(slug, state)
    missing = [it["image_id"] for it in items if it["image_id"] not in done]
    print(f"judged {slug}: {len(items) - len(missing)}/{len(items)}", flush=True)


# ---------- 4. select ----------

def dhash(path):
    im = Image.open(path).convert("RGBA").convert("L").resize((9, 8))
    px = list(im.get_flattened_data())
    return sum(1 << i for i in range(64) if px[(i // 8) * 9 + i % 8] > px[(i // 8) * 9 + i % 8 + 1])


def select(slugs, info, pool_of):
    artists = {r["name"].casefold() for r in csv.DictReader(open(os.path.join(ROOT, "data", "music", "artists.csv")))}
    selection, gaps = [], []
    for slug in slugs:
        state = load(slug)
        if "judgements" not in state or "candidates" not in state:
            continue
        rows = {r["image_id"]: dict(r, source="pool", source_detail=r["label_sources"], folder="images")
                for r in pool_of[slug]}
        for r in state["candidates"]:
            rows[r["image_id"]] = dict(r, folder="new_images")
        judged = [(j["score"], i) for i, j in state["judgements"].items()
                  if j.get("score") is not None and j["score"] >= 2 and not j.get("meta") and i in rows]
        judged.sort(key=lambda x: (-x[0], x[1]))
        kept, hashes, per_uploader, per_source = [], [], defaultdict(int), defaultdict(int)
        for score, i in judged:
            r = rows[i]
            h = dhash(os.path.join(ROOT, r["local_path"]))
            capped = r["source"] in ("suggested category", "search") and per_source[r["source_detail"]] >= PER_SOURCE
            if capped or per_uploader[r.get("uploader")] >= PER_UPLOADER or \
                    any(bin(h ^ g).count("1") <= 6 for g in hashes):
                continue
            hashes.append(h)
            per_uploader[r.get("uploader")] += 1
            per_source[r["source_detail"]] += 1
            kept.append((score, r))
            if len(kept) == KEEP:
                break
        for score, r in kept:
            j = state["judgements"][r["image_id"]]
            selection.append({"aesthetic": slug, "label": info[slug][0], "image_id": r["image_id"],
                              "file_title": r["file_title"], "description_url": r["description_url"],
                              "folder": r["folder"], "source": r["source"], "source_detail": r["source_detail"],
                              "license": r.get("license_short_name"), "artist": r.get("artist"),
                              "uploader": r.get("uploader"), "score": score, "reason": j["reason"],
                              "named_artist": r["source_detail"] if r["source"] != "pool" and
                              r["source_detail"].casefold() in artists else ""})
            if r["folder"] == "new_images":
                dst = os.path.join(NEW_IMAGES, r["image_id"] + ".jpg")
                if not os.path.exists(dst):
                    shutil.copyfile(os.path.join(ROOT, r["local_path"]), dst)
        if not kept:
            scores = [j["score"] for j in state["judgements"].values() if j.get("score") is not None]
            gaps.append({"aesthetic": slug, "label": info[slug][0], "judged": len(scores),
                         "best_score": max(scores, default=""), "commons_note": state["plan"]["commons_note"]})
    fields = ["aesthetic", "label", "image_id", "file_title", "description_url", "folder", "source",
              "source_detail", "license", "artist", "uploader", "score", "reason", "named_artist"]
    with open(os.path.join(DATA, "gemini_selection.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(selection)
    with open(os.path.join(DATA, "gemini_gaps.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["aesthetic", "label", "judged", "best_score", "commons_note"])
        w.writeheader()
        w.writerows(gaps)
    n_new = sum(r["folder"] == "new_images" for r in selection)
    print(f"selected {len(selection)} images ({n_new} new) for {len({r['aesthetic'] for r in selection})} "
          f"aesthetics; {len(gaps)} gaps")


def logged(f, slug, *args):
    """Runs one aesthetic's step; a failure is printed and the other aesthetics go on."""
    try:
        return f(*args)
    except OverBudget:
        raise
    except Exception as e:
        print(f"FAILED {f.__name__} {slug}: {e!r}"[:400], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated aesthetic slugs")
    ap.add_argument("--cap", type=float, default=85.0, help="stop before spending more dollars than this")
    ap.add_argument("--select-only", action="store_true")
    args = ap.parse_args()
    for d in (OUT, PER_AESTHETIC, CANDIDATES, NEW_IMAGES):
        os.makedirs(d, exist_ok=True)

    info = aesthetic_info()
    pool_of = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(DATA, "manifest.csv"))):
        for l in r["labels"].split("|"):
            pool_of[l[len(R):]].append(r)
    songs = [r for r in csv.DictReader(open(os.path.join(ROOT, "data", "splits", "songs.csv")))
             if r["features"] == "yes" and r["split"] in ("train", "val", "test")]
    song_aes = {l for r in songs for l in r["aesthetics"].split(";") if l}
    left_out = {r["aesthetic"] for r in csv.DictReader(open(os.path.join(DATA, "left_out.csv")))}  # sexual themes
    slugs = sorted((set(pool_of) | song_aes) - left_out, key=lambda s: (s not in song_aes, s))  # song aesthetics first
    if args.only:
        slugs = [s for s in args.only.split(",") if s in slugs]
    print(f"{len(slugs)} aesthetics", flush=True)

    if not args.select_only:
        meter = Meter(args.cap)
        client = genai.Client(vertexai=True, project=PROJECT, location=LOCATION, credentials=CREDENTIALS,
                              http_options=types.HttpOptions(timeout=300_000))  # ms; a hung call is retried
        cats = own_categories()
        try:
            with ThreadPoolExecutor(WORKERS) as ex:
                for f in [ex.submit(logged, plan, s, client, meter, s, info) for s in slugs]:
                    f.result()
            print(f"plans done, ${meter.spent:.2f} spent", flush=True)
            with ThreadPoolExecutor(WORKERS) as ex, ThreadPoolExecutor(COLLECTORS) as cx:
                def collect_then_judge(s):
                    if meter.spent >= meter.cap or "plan" not in load(s) or \
                            logged(collect, s, s, pool_of[s], cats) is None:
                        return None
                    return ex.submit(logged, judge, s, client, meter, s, pool_of[s])
                collecting = [cx.submit(collect_then_judge, s) for s in slugs]
                judging = []
                for n, f in enumerate(collecting):
                    judging.append(f.result())
                    if n % 10 == 0:
                        print(f"--- {n}/{len(slugs)} aesthetics collected, ${meter.spent:.2f} spent", flush=True)
                for f in judging:
                    if f is not None:
                        f.result()
        except OverBudget as e:
            print(f"STOPPED: {e}", flush=True)
        print(f"total spent ${meter.spent:.2f}", flush=True)
    select(slugs, info, pool_of)


if __name__ == "__main__":
    main()
