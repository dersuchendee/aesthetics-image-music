"""Human evaluation of cross-modal retrieval (plan section 6.2) -> results/human_eval/.

  build SEED  rater pages rater_{n}.html and the private key.csv, from results/retrieval_top10__seed{S}.csv:
                queries: N_SONG_QUERIES test songs and N_IMAGE_QUERIES Commons test images, sampled across
                  aesthetics (fixed random order, at most one query per first label until every label has one)
                pairs: for each query, the top K_SONG (song queries) or K_IMAGE (image queries) results of every
                  retrieval method in METHODS, pooled, plus one random candidate as a control; only images that
                  passed the content check (content_filter.sendable: unflagged, or flagged and cleared by hand)
                  are shown, so a method's top k is taken among those
              Sized for at most an hour per rater (SONG_MINUTES per song, PAIR_MINUTES per rating). Every rater
              gets the same pairs in their own random order, grouped by song so that each song is listened to once
              (outside the pipeline: the button opens a YouTube search); the images are the Commons thumbnails (Are.na
              images are not shared), with their credits. A page is one file (thumbnails embedded): one song at a
              time, a click or the keys 1-5 to rate, ratings kept in the browser, "Download ratings" saves a CSV
              to send back. Methods, labels and ranks are not shown; key.csv (not for raters) says which method
              found each pair at which rank.
  analyse     the returned files in results/human_eval/returned/ (the CSVs from the pages; workbooks .xlsx from
              the first design are read too) -> summary.csv, agreement.json:
                per method and direction, the mean rating of its rank-1 results and of its top K, and the share
                rated 4 or 5, over the sampled queries (a pair found by several methods counts for each); the
                random control the same way; Krippendorff's alpha (ordinal) between raters

  supplement SEED  a supplementary round on the same queries: the top results of the LLM profiles and the linear
              profiles (SUPPLEMENT) not rated yet, plus N_ANCHORS main-round pairs again -> rater_{n}_supplement.html,
              key_supplement.csv (added 10 December 2026)

Usage: ../.venv/bin/python human_eval.py build SEED [RATERS]
       ../.venv/bin/python human_eval.py supplement SEED [RATERS]
       ../.venv/bin/python human_eval.py more SEED FIRST LAST     (pages for more raters on the fixed pairs)
       ../.venv/bin/python human_eval.py analyse
"""
import base64
import csv
import glob
import hashlib
import io
import json
import os
import random
import re
import sys
import urllib.parse
from collections import defaultdict

import numpy as np
from PIL import Image

from common import DATA, RESULTS, SPLITS, image_path, items_of
from content_filter import sendable

METHODS = ("graph_profiles", "text_profiles", "combined_profiles", "graph_shared", "text_shared")
# at most an hour per rater (asked 10 December 2026): 14 song queries x top 2 and 4 image queries x top 1 of every
# method, pooled, is about 33 songs and 140 pairs on seed 1 -> about 56 minutes
N_SONG_QUERIES, K_SONG, N_IMAGE_QUERIES, K_IMAGE, RATERS = 14, 2, 4, 1, 3
SONG_MINUTES, PAIR_MINUTES = 1.0, 1 / 6
# supplementary round: song queries only (image queries bring new songs to listen to), top K_SUPPLEMENT of each
# method, anchors from the same songs: about 20 minutes
SUPPLEMENT, K_SUPPLEMENT, N_ANCHORS = ("gemini_profiles", "gemma_profiles", "linear_profiles"), 2, 8  # finding and hearing ~30 s of a song; one click or key per rating
OUT = os.path.join(RESULTS, "human_eval")
SONG_Q, IMAGE_Q = "songs->commons_test", "commons_test->songs"
SCALE = ["not at all", "a little", "somewhat", "well", "very well"]


def sample_queries(items, n, rng):
    """n items across aesthetics: a fixed random order, first the items whose first label is still unused."""
    order = sorted(items, key=lambda it: it["id"])
    rng.shuffle(order)
    used, first, rest = set(), [], []
    for it in order:
        (rest if it["labels"][0] in used else first).append(it)
        used.add(it["labels"][0])
    return (first + rest)[:n]


def image_info():
    """{image id: (page, author, licence)} for the pool and the added images."""
    out = {}
    for path in (os.path.join(DATA, "pool", "manifest.csv"), os.path.join(os.environ.get("PIPELINE_OUT") or DATA,
                                                                          "pool", "additions.csv")):
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    out.setdefault(r["image_id"], (r["description_url"], r["artist"], r["license_short_name"]))
    return out


def thumbnail(path):
    """The image as a JPEG data URI (a rater page is one file)."""
    im = Image.open(path).convert("RGB")
    im.thumbnail((480, 360))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def build(seed, raters):
    rng = random.Random(seed)
    top = defaultdict(list)  # (method, direction, query) -> candidates in rank order
    with open(os.path.join(RESULTS, f"retrieval_top10__seed{seed}.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            top[(r["method"], r["direction"], r["query"])].append(r["candidate"])
    shown = sendable("commons_test")  # people see the same images an LLM may get: unflagged, or cleared by hand
    songs, images = items_of("songs_test"), [it for it in items_of("commons_test") if it["id"] in shown]
    pairs = defaultdict(list)  # (image, song) -> [(method, direction, query, rank)]
    for direction, queries, k, pool in ((SONG_Q, sample_queries(songs, N_SONG_QUERIES, rng), K_SONG, images),
                                        (IMAGE_Q, sample_queries(images, N_IMAGE_QUERIES, rng), K_IMAGE, songs)):
        for q in queries:
            found = set()
            for m in METHODS:  # a method's top k among the images that may be shown (its rank among them)
                ranked = [c for c in top[(m, direction, q["id"])] if direction == IMAGE_Q or c in shown]
                for rank, c in enumerate(ranked[:k], 1):
                    pairs[(c, q["id"]) if direction == SONG_Q else (q["id"], c)].append((m, direction, q["id"], rank))
                    found.add(c)
            c = rng.choice(sorted(it["id"] for it in pool if it["id"] not in found))
            pairs[(c, q["id"]) if direction == SONG_Q else (q["id"], c)].append(("random", direction, q["id"], 0))
    keys = sorted(pairs)
    rng.shuffle(keys)
    pid = {key: f"p{i:03d}" for i, key in enumerate(keys, 1)}
    os.makedirs(os.path.join(OUT, "returned"), exist_ok=True)
    with open(os.path.join(OUT, "key.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pair", "image", "song", "method", "direction", "query", "rank"])
        for key in sorted(pairs, key=pid.get):
            for m, d, q, rank in pairs[key]:
                w.writerow([pid[key], key[0], key[1], m, d, q, rank])
    by_song, minutes = write_pages(list(pairs), pid, seed, raters)
    found = sum(1 for v in pairs.values() if any(m != "random" for m, *_ in v))
    print(f"{N_SONG_QUERIES} song and {N_IMAGE_QUERIES} image queries: {len(pairs)} pairs ({found} found by a method, "
          f"{len(pairs) - found} random only), {len(by_song)} songs, about {minutes} minutes per rater; "
          f"{raters} pages in {OUT}")


def write_pages(pairs, pid, seed, raters, round_name="", first=1):
    """One page per rater (raters first..raters): the pairs (image, song) grouped by song, in the rater's own random
    order."""
    with open(os.path.join(SPLITS, "songs.csv"), encoding="utf-8") as f:
        meta = {r["song_key"]: (r["title"], r["artist"]) for r in csv.DictReader(f)}
    info = image_info()
    by_song = defaultdict(list)
    for image, song in pairs:
        by_song[song].append(image)
    minutes = round(len(by_song) * SONG_MINUTES + len(pairs) * PAIR_MINUTES)
    used = sorted({im for im, _ in pairs})
    pics = {f"i{k}": thumbnail(image_path(im)) for k, im in enumerate(used) if os.path.exists(image_path(im))}
    pic_of = {im: f"i{k}" for k, im in enumerate(used)}
    credit = {}
    for im in used:
        page, author, licence = info.get(im, ("", "", ""))
        credit[im] = {"page": page, "credit": ", ".join(x for x in (re.sub(r"<[^>]+>", "", author).strip(), licence) if x)}
    # saved ratings are kept per design, so a rebuilt page never shows ratings given to other pairs
    design = hashlib.sha1(json.dumps(sorted((pid[k], *k) for k in pairs)).encode()).hexdigest()[:8]
    for n in range(first, raters + 1):
        r_rng = random.Random(f"{seed}:rater{n}" + (f":{round_name}" if round_name else ""))
        order = sorted(by_song)
        r_rng.shuffle(order)
        page_songs = []
        for song in order:
            title, artist = meta.get(song, (song.split("|")[0], song.split("|")[-1]))
            imgs = sorted(by_song[song])
            r_rng.shuffle(imgs)
            page_songs.append({"title": title, "artist": artist,
                               "link": "https://www.youtube.com/results?search_query=" + urllib.parse.quote(f"{artist} {title}"),
                               "pairs": [{"id": pid[(im, song)], "pic": pic_of[im], **credit[im]} for im in imgs]})
        data = {"rater": n, "design": design, "minutes": minutes, "scale": SCALE, "songs": page_songs,
                "pics": {pic_of[im]: pics[pic_of[im]] for im in used if pic_of[im] in pics}}
        if round_name:
            data["round"] = round_name
        name = f"rater_{n}" + (f"_{round_name}" if round_name else "")
        with open(os.path.join(OUT, f"{name}.html"), "w", encoding="utf-8") as f:
            f.write(TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")))
    return by_song, minutes


def more_raters(seed, first, last):
    """Pages for raters first..last, both rounds, on the pairs already fixed in key.csv and key_supplement.csv
    (added 11 December 2026): the pages of the raters already rating are not rewritten."""
    for key_file, round_name in (("key.csv", ""), ("key_supplement.csv", "supplement")):
        with open(os.path.join(OUT, key_file), encoding="utf-8") as f:
            pid = {(r["image"], r["song"]): r["pair"] for r in csv.DictReader(f)
                   if not round_name or r["pair"].startswith("s")}  # main-round pairs keep their rating: not shown
        write_pages(list(pid), pid, seed, last, round_name, first=first)
        print(f"{key_file}: {len(pid)} pairs -> rater_{first}..{last}" + (f"_{round_name}" if round_name else "") + ".html")


def supplement(seed, raters):
    """The supplementary round: the song queries of key.csv, the top K_SUPPLEMENT images of each method in SUPPLEMENT;
    pairs already rated in the main round keep their rating (their p-id), the others are new (s-id), plus N_ANCHORS
    main-round pairs of the same songs shown again, to check that ratings are consistent across the rounds."""
    with open(os.path.join(OUT, "key.csv"), encoding="utf-8") as f:
        main = list(csv.DictReader(f))
    queries = sorted({(r["direction"], r["query"]) for r in main if r["direction"] == SONG_Q})
    main_pid = {(r["image"], r["song"]): r["pair"] for r in main}
    top = defaultdict(list)
    with open(os.path.join(RESULTS, f"retrieval_top10__seed{seed}.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            top[(r["method"], r["direction"], r["query"])].append(r["candidate"])
    missing = [m for m in SUPPLEMENT if not any(k[0] == m for k in top)]
    assert not missing, f"no retrieval results yet for {missing}"
    shown = sendable("commons_test")
    found = defaultdict(list)  # (image, song) -> [(method, direction, query, rank)]
    for d, q in queries:
        for m in SUPPLEMENT:
            ranked = [c for c in top[(m, d, q)] if c in shown]
            for rank, c in enumerate(ranked[:K_SUPPLEMENT], 1):
                found[(c, q)].append((m, d, q, rank))
    rng = random.Random(f"{seed}:supplement")
    new = sorted(k for k in found if k not in main_pid)
    anchors = rng.sample(sorted(k for k in main_pid if k[1] in {q for _, q in queries}), N_ANCHORS)
    keys = new + anchors
    rng.shuffle(keys)
    pid = {key: f"s{i:03d}" for i, key in enumerate(keys, 1)}
    with open(os.path.join(OUT, "key_supplement.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pair", "image", "song", "method", "direction", "query", "rank", "anchor_of"])
        for key, hits in sorted(found.items()):
            for m, d, q, rank in hits:
                w.writerow([pid.get(key) or main_pid[key], key[0], key[1], m, d, q, rank, ""])
        for key in anchors:
            w.writerow([pid[key], key[0], key[1], "anchor", "", "", 0, main_pid[key]])
    by_song, minutes = write_pages(keys, pid, seed, raters, "supplement")
    print(f"supplement: {len(found)} pairs found by {', '.join(SUPPLEMENT)} on the {len(queries)} queries, "
          f"{len(found) - len(new)} already rated in the main round; {len(new)} new + {N_ANCHORS} anchors = {len(keys)} "
          f"pairs, {len(by_song)} songs, about {minutes} minutes per rater -> rater_N_supplement.html, key_supplement.csv")


def krippendorff_ordinal(units):
    """Krippendorff's alpha, ordinal metric, for {unit: [ratings]} (units with fewer than 2 ratings are ignored)."""
    values = sorted({v for r in units.values() for v in r})
    pos = {v: i for i, v in enumerate(values)}
    o = np.zeros((len(values), len(values)))
    for r in units.values():
        if len(r) < 2:
            continue
        for i, a in enumerate(r):
            for j, b in enumerate(r):
                if i != j:
                    o[pos[a], pos[b]] += 1 / (len(r) - 1)
    n_c = o.sum(1)
    n = n_c.sum()
    if n < 2 or len(values) < 2:
        return None
    d2 = np.zeros_like(o)
    for c in range(len(values)):
        for k in range(len(values)):
            lo, hi = min(c, k), max(c, k)
            d2[c, k] = (n_c[lo:hi + 1].sum() - (n_c[c] + n_c[k]) / 2) ** 2
    expected = (np.outer(n_c, n_c) * d2).sum()
    return 1.0 if expected == 0 else float(1 - (n - 1) * (o * d2).sum() / expected)


def returned_ratings():
    """{pair: {rater: rating}} from the returned CSVs (and workbooks of the first design)."""
    ratings = defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(OUT, "returned", "*.csv"))):
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rater = f"rater_{r['rater']}" if r.get("rater") else os.path.splitext(os.path.basename(path))[0]
                if r.get("pair") and r.get("rating") in ("1", "2", "3", "4", "5"):
                    ratings[r["pair"]][rater] = int(r["rating"])
    for path in sorted(glob.glob(os.path.join(OUT, "returned", "*.xlsx"))):
        from openpyxl import load_workbook
        rater = os.path.splitext(os.path.basename(path))[0]
        ws = load_workbook(path, data_only=True)["Rate"]
        head = [c.value for c in ws[1]]
        for row in ws.iter_rows(min_row=2, values_only=True):
            r = dict(zip(head, row))
            if r.get("pair") and isinstance(r.get("Rating (1-5)"), (int, float)) and not r.get("Can't judge (x)"):
                ratings[r["pair"]][rater] = int(r["Rating (1-5)"])
    return ratings


def analyse():
    ratings = returned_ratings()
    raters = sorted({k for v in ratings.values() for k in v})
    mean = {p: float(np.mean(list(v.values()))) for p, v in ratings.items()}
    found = defaultdict(list)  # (method, direction) -> [(query, rank, pair)]
    anchors = []  # (supplement pair, main-round pair)
    for name in ("key.csv", "key_supplement.csv"):
        path = os.path.join(OUT, name)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["method"] == "anchor":
                    anchors.append((r["pair"], r["anchor_of"]))
                else:
                    found[(r["method"], r["direction"])].append((r["query"], int(r["rank"]), r["pair"]))
    rows = []
    for (m, d), hits in sorted(found.items()):
        rated = [(q, rank, mean[p]) for q, rank, p in hits if p in mean]
        if not rated:
            continue
        per_query = defaultdict(list)
        for q, _, v in rated:
            per_query[q].append(v)
        first = [v for _, rank, v in rated if rank <= 1]
        rows.append({"method": m, "direction": d, "queries": len(per_query),
                     "mean_rank_1" if m != "random" else "mean_random": round(float(np.mean(first)), 3),
                     "mean_top_k": round(float(np.mean([np.mean(v) for v in per_query.values()])), 3),
                     "share_4_or_5": round(float(np.mean([v >= 4 for _, _, v in rated])), 3)})
    with open(os.path.join(OUT, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        fields = ["method", "direction", "queries", "mean_rank_1", "mean_random", "mean_top_k", "share_4_or_5"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    agreement = {"raters": raters, "pairs_rated": len(ratings),
                 "mean_rating": {r: round(float(np.mean([v[r] for v in ratings.values() if r in v])), 2) for r in raters},
                 "pairs_rated_by_2_or_more": sum(len(v) >= 2 for v in ratings.values()),
                 "krippendorff_alpha_ordinal": krippendorff_ordinal({p: list(v.values()) for p, v in ratings.items()})}
    if anchors:  # the same pair rated in both rounds by the same rater
        diffs = [abs(ratings[a][r] - ratings[b][r]) for a, b in anchors for r in raters
                 if r in ratings.get(a, {}) and r in ratings.get(b, {})]
        agreement["anchors"] = {"pairs": len(anchors), "rated_twice": len(diffs),
                                "mean_abs_difference": round(float(np.mean(diffs)), 3) if diffs else None,
                                "same_rating": round(float(np.mean([d == 0 for d in diffs])), 3) if diffs else None}
    with open(os.path.join(OUT, "agreement.json"), "w", encoding="utf-8") as f:
        json.dump(agreement, f, indent=1)
    paired = paired_differences(found, mean)
    if paired:
        with open(os.path.join(OUT, "paired.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(paired[0]))
            w.writeheader()
            w.writerows(paired)
    print(json.dumps(agreement))
    for r in rows:
        print(r)


def paired_differences(found, mean, boot=2000):
    """On the same song queries: every method against the random control, each graph route against its text
    counterpart, and each supplementary method against each main-round method. For the rating of the top result
    (rank 1; the control's one pair has rank 0) and the mean rating of the top K: the mean per-query difference and
    its 95% bootstrap interval over queries."""
    per = {}  # (method, part) -> {query: rating}
    for (m, d), hits in found.items():
        if d == SONG_Q:
            for part in ("rank_1", "top_k"):
                v = defaultdict(list)
                for q, rank, p in hits:
                    if p in mean and (part == "top_k" or rank <= 1):
                        v[q].append(mean[p])
                per[(m, part)] = {q: float(np.mean(x)) for q, x in v.items()}
    comparisons = ([(a, "random") for a in METHODS + SUPPLEMENT]
                   + [("graph_profiles", "text_profiles"), ("graph_shared", "text_shared")]
                   + [(a, b) for a in SUPPLEMENT for b in METHODS])
    rng = np.random.default_rng(0)
    out = []
    for a, b in comparisons:
        row = {"method": a, "against": b}
        for part in ("rank_1", "top_k"):
            A, B = per.get((a, part), {}), per.get((b, part), {})
            qs = sorted(set(A) & set(B))
            if len(qs) < 3:
                break
            d = np.array([A[q] - B[q] for q in qs])
            bs = [rng.choice(d, len(d)).mean() for _ in range(boot)]
            row.update({"queries": len(qs), f"{part}_difference": round(float(d.mean()), 3),
                        f"{part}_ci_low": round(float(np.percentile(bs, 2.5)), 3),
                        f"{part}_ci_high": round(float(np.percentile(bs, 97.5)), 3)})
        else:
            out.append(row)
    return out


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Image and song ratings</title>
<style>
:root { --bg:#fafaf8; --fg:#1d1d1b; --muted:#6b6b66; --line:#deded8; --card:#fff; --accent:#2f5d8a; --on-accent:#fff;
        --done:#2e8b57; --skip:#9a9a94; --focus:#e0a100; }
@media (prefers-color-scheme: dark) { :root { --bg:#161615; --fg:#ececea; --muted:#9a9a94; --line:#33332f; --card:#1f1f1d;
        --accent:#7fb0e0; --on-accent:#0f1c29; --done:#5cbf8a; --focus:#f0c040; } }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; }
header { position:sticky; top:0; z-index:3; background:var(--bg); border-bottom:1px solid var(--line); padding:10px 16px;
         display:flex; flex-wrap:wrap; gap:8px 12px; align-items:center; }
header b { margin-right:auto; font-size:16px; }
.bar { flex-basis:100%; height:4px; background:var(--line); border-radius:2px; overflow:hidden; }
.bar i { display:block; height:100%; background:var(--done); width:0; transition:width .2s; }
button { font:inherit; padding:5px 12px; border:1px solid var(--line); border-radius:7px; background:var(--card); color:var(--fg);
         cursor:pointer; }
button.primary { background:var(--accent); border-color:var(--accent); color:var(--on-accent); }
button:disabled { opacity:.4; cursor:default; }
main { max-width:1100px; margin:0 auto; padding:16px; }
.intro { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 18px; margin-bottom:16px; }
.intro h2 { margin:0 0 6px; font-size:17px; }
.intro p { margin:6px 0; }
.scale { display:flex; flex-wrap:wrap; gap:6px 14px; color:var(--muted); font-size:13px; }
.song { display:flex; flex-wrap:wrap; align-items:center; gap:10px 16px; margin:4px 0 14px; }
.song .count { color:var(--muted); font-size:13px; flex-basis:100%; }
.song h2 { margin:0; font-size:20px; overflow-wrap:anywhere; }
.grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(230px, 1fr)); gap:12px; }
.card { background:var(--card); border:2px solid var(--line); border-radius:10px; padding:8px; }
.card.active { border-color:var(--focus); }
.card.rated { border-color:var(--done); }
.card.skipped { border-color:var(--skip); }
.card img { display:block; width:100%; height:220px; object-fit:contain; background:#00000010; border-radius:6px; cursor:zoom-in; }
.rate { display:flex; gap:4px; margin-top:8px; }
.rate button { flex:1; padding:6px 0; font-weight:600; }
.rate button.on { background:var(--done); border-color:var(--done); color:#fff; }
.more { display:flex; justify-content:space-between; align-items:center; gap:8px; margin-top:6px; font-size:12px; color:var(--muted); }
.more button { padding:2px 8px; font-size:12px; }
.more button.on { background:var(--skip); border-color:var(--skip); color:#fff; }
.more a { color:var(--muted); }
.credit { font-size:11px; color:var(--muted); margin-top:4px; overflow-wrap:anywhere; }
textarea { width:100%; margin-top:6px; font:inherit; font-size:13px; border:1px solid var(--line); border-radius:6px;
           background:var(--bg); color:var(--fg); padding:4px 6px; }
nav { display:flex; justify-content:space-between; gap:10px; margin:18px 0 8px; }
.dots { display:flex; flex-wrap:wrap; gap:5px; margin-top:10px; }
.dots span { width:14px; height:14px; border-radius:50%; border:2px solid var(--line); cursor:pointer; }
.dots span.part { border-color:var(--done); }
.dots span.full { background:var(--done); border-color:var(--done); }
.dots span.here { outline:2px solid var(--focus); outline-offset:1px; }
.keys { color:var(--muted); font-size:12px; margin-top:10px; }
.finished { background:var(--done); color:#fff; border-radius:10px; padding:12px 16px; margin-bottom:16px; display:none; }
.zoom { position:fixed; inset:0; background:#000c; display:none; align-items:center; justify-content:center; z-index:5; cursor:zoom-out; }
.zoom img { max-width:94vw; max-height:94vh; }
</style></head><body>
<header><b>Image and song ratings</b><span id="progress"></span>
<button id="help" type="button">Instructions</button>
<button id="dl" class="primary" type="button">Download ratings</button>
<label><button id="ldbtn" type="button">Load ratings</button><input type="file" id="ld" accept=".csv" hidden></label>
<div class="bar"><i id="bar"></i></div>
</header>
<main>
<div class="finished" id="finished">All pairs are rated, thank you! Click <b>Download ratings</b> and send the file back.</div>
<div class="intro" id="intro">
<h2>How to rate</h2>
<p>You will see one song at a time with a few images. <b>Listen to the song</b> (the button opens a YouTube search; any
version of the recording is fine, about 30 seconds is enough), then <b>rate each image</b>.</p>
<p>The question: <b>do the image and the song belong to the same aesthetic?</b> An aesthetic is a recognisable visual and
cultural style, such as Cottagecore, Vaporwave or Dark Academia. Would they fit on the same moodboard or in the same
scene? You do not need to know the aesthetic's name.</p>
<div class="scale" id="scale"></div>
<p>If you cannot judge a pair (the song does not play, the image is unclear), click <b>can't judge</b>. A comment is
optional. Your ratings are saved in this browser as you go; when you finish, click <b>Download ratings</b> and send the
file back. Please do not discuss your ratings with the other raters until everyone has finished.</p>
<p id="size"></p>
<p><button id="start" class="primary" type="button">Start</button></p>
</div>
<div id="view"></div>
</main>
<div class="zoom" id="zoom"><img alt=""></div>
<script>
const DATA = __DATA__;
const KEY = "image-song-ratings-rater" + DATA.rater + "-" + DATA.design;
let st; try { st = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) { st = {}; }
let at = 0, active = 0;
try { at = Math.min(+localStorage.getItem(KEY + "-at") || 0, DATA.songs.length - 1); } catch (e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); localStorage.setItem(KEY + "-at", at); } catch (e) {} };
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const all = DATA.songs.flatMap(s => s.pairs);
const done = p => st[p.id] && (st[p.id].r || st[p.id].x);
document.getElementById("scale").innerHTML = DATA.scale.map((s, i) => `<span><b>${i + 1}</b> = ${esc(s)}</span>`).join("");
document.getElementById("size").textContent = `${DATA.songs.length} songs and ${all.length} images to rate: about ${DATA.minutes} minutes. You can stop and come back later in the same browser.`;

function render() {
  const s = DATA.songs[at];
  const view = document.getElementById("view");
  view.innerHTML = `<div class="song"><span class="count">Song ${at + 1} of ${DATA.songs.length}</span>
    <h2>${esc(s.title)} &mdash; ${esc(s.artist)}</h2>
    <a href="${esc(s.link)}" target="_blank" rel="noopener"><button class="primary" type="button">&#9654; Listen (YouTube search)</button></a></div>
    <div class="grid"></div>
    <nav><button id="prev" type="button" ${at ? "" : "disabled"}>&larr; Previous song</button>
    <button id="next" class="primary" type="button" ${at < DATA.songs.length - 1 ? "" : "disabled"}>Next song &rarr;</button></nav>
    <div class="dots"></div>
    <div class="keys">Keys: 1&ndash;5 rate the highlighted image and move on &middot; x can't judge &middot; &larr; &rarr; previous / next song</div>`;
  const grid = view.querySelector(".grid");
  s.pairs.forEach((p, i) => {
    const c = document.createElement("div");
    c.className = "card";
    c.innerHTML = `<img src="${DATA.pics[p.pic] || ""}" alt="image ${i + 1}">
      <div class="rate">${[1, 2, 3, 4, 5].map(v => `<button type="button" data-v="${v}" title="${esc(DATA.scale[v - 1])}">${v}</button>`).join("")}</div>
      <div class="more"><button type="button" class="skip">can't judge</button><button type="button" class="cm">comment</button>
      ${p.page ? `<a href="${esc(p.page)}" target="_blank" rel="noopener">image page</a>` : ""}</div>
      <textarea rows="2" placeholder="optional comment" hidden></textarea>
      <div class="credit">${esc(p.credit)}</div>`;
    const ta = c.querySelector("textarea");
    const paint = () => {
      const x = st[p.id] || {};
      c.querySelectorAll(".rate button").forEach(b => b.classList.toggle("on", +b.dataset.v === x.r));
      c.querySelector(".skip").classList.toggle("on", !!x.x);
      c.className = "card" + (x.r ? " rated" : x.x ? " skipped" : "") + (i === active ? " active" : "");
      if (x.c) { ta.hidden = false; ta.value = x.c; }
    };
    c.paint = paint;
    c.querySelectorAll(".rate button").forEach(b => b.onclick = () => { active = i; set(p, {r: +b.dataset.v}); });
    c.querySelector(".skip").onclick = () => { active = i; set(p, {x: !(st[p.id] || {}).x}); };
    c.querySelector(".cm").onclick = () => { ta.hidden = !ta.hidden; if (!ta.hidden) ta.focus(); };
    ta.oninput = () => { st[p.id] = {...(st[p.id] || {}), c: ta.value}; save(); };
    c.querySelector("img").onclick = () => { const z = document.getElementById("zoom"); z.querySelector("img").src = DATA.pics[p.pic] || ""; z.style.display = "flex"; };
    c.onmouseenter = () => { active = i; paintAll(); };
    grid.appendChild(c);
    paint();
  });
  view.querySelector("#prev").onclick = () => go(at - 1);
  view.querySelector("#next").onclick = () => go(at + 1);
  const dots = view.querySelector(".dots");
  DATA.songs.forEach((t, j) => {
    const d = document.createElement("span");
    const n = t.pairs.filter(done).length;
    d.className = (n === t.pairs.length ? "full" : n ? "part" : "") + (j === at ? " here" : "");
    d.title = `Song ${j + 1}: ${n} of ${t.pairs.length} rated`;
    d.onclick = () => go(j);
    dots.appendChild(d);
  });
  progress();
}
function paintAll() { document.querySelectorAll(".card").forEach(c => c.paint()); }
function set(p, change) {
  const x = {...(st[p.id] || {}), ...change};
  if (change.r) delete x.x;
  if (change.x) delete x.r;
  st[p.id] = x; save();
  const pairs = DATA.songs[at].pairs;
  if (change.r || change.x) {
    const next = pairs.findIndex((q, k) => k > active && !done(q));
    if (next >= 0) active = next;
  }
  paintAll(); progress(); updateDots();
}
function updateDots() {
  document.querySelectorAll(".dots span").forEach((d, j) => {
    const t = DATA.songs[j], n = t.pairs.filter(done).length;
    d.className = (n === t.pairs.length ? "full" : n ? "part" : "") + (j === at ? " here" : "");
  });
}
function go(j) {
  if (j < 0 || j >= DATA.songs.length) return;
  at = j; active = Math.max(0, DATA.songs[at].pairs.findIndex(p => !done(p))); save(); render(); window.scrollTo(0, 0);
}
function progress() {
  const n = all.filter(done).length;
  document.getElementById("progress").textContent = `${n} of ${all.length} rated`;
  document.getElementById("bar").style.width = (100 * n / all.length) + "%";
  document.getElementById("finished").style.display = n === all.length ? "block" : "none";
}
document.addEventListener("keydown", e => {
  if (["TEXTAREA", "INPUT"].includes(e.target.tagName) || e.metaKey || e.ctrlKey || e.altKey) return;
  if (document.getElementById("zoom").style.display === "flex") { document.getElementById("zoom").style.display = "none"; return; }
  const pairs = DATA.songs[at].pairs;
  if (e.key >= "1" && e.key <= "5") set(pairs[active], {r: +e.key});
  else if (e.key === "x" || e.key === "X") set(pairs[active], {x: true});
  else if (e.key === "ArrowRight") go(at + 1);
  else if (e.key === "ArrowLeft") go(at - 1);
  else return;
  e.preventDefault();
});
document.getElementById("zoom").onclick = () => { document.getElementById("zoom").style.display = "none"; };
const intro = document.getElementById("intro");
document.getElementById("help").onclick = () => { intro.hidden = !intro.hidden; };
document.getElementById("start").onclick = () => { intro.hidden = true; };
if (all.some(done)) intro.hidden = true;
const q = v => /[",\\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v;
document.getElementById("dl").onclick = () => {
  const rows = [["rater", "pair", "rating", "cant_judge", "comment"]];
  for (const p of all) { const x = st[p.id] || {}; rows.push([DATA.rater, p.id, x.r || "", x.x ? "yes" : "", x.c || ""]); }
  const blob = new Blob([rows.map(r => r.map(v => q(String(v))).join(",")).join("\\n") + "\\n"], {type: "text/csv"});
  const link = document.createElement("a"); link.href = URL.createObjectURL(blob);
  link.download = `ratings_rater${DATA.rater}${DATA.round ? "_" + DATA.round : ""}.csv`; link.click();
};
function parseCSV(text) {
  const rows = []; let row = [], v = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) { if (c === '"' && text[i + 1] === '"') { v += '"'; i++; } else if (c === '"') quoted = false; else v += c; }
    else if (c === '"') quoted = true;
    else if (c === ",") { row.push(v); v = ""; }
    else if (c === "\\n" || c === "\\r") { if (c === "\\r" && text[i + 1] === "\\n") i++; row.push(v); rows.push(row); row = []; v = ""; }
    else v += c;
  }
  if (v || row.length) { row.push(v); rows.push(row); }
  return rows;
}
document.getElementById("ldbtn").onclick = () => document.getElementById("ld").click();
document.getElementById("ld").onchange = async e => {
  const rows = parseCSV(await e.target.files[0].text());
  const head = rows.shift() || [];
  const ix = k => head.indexOf(k);
  st = {};
  for (const r of rows) {
    const id = r[ix("pair")]; if (!id) continue;
    const x = {};
    if (/^[1-5]$/.test(r[ix("rating")] || "")) x.r = +r[ix("rating")];
    if (r[ix("cant_judge")] === "yes") x.x = true;
    if (r[ix("comment")]) x.c = r[ix("comment")];
    if (Object.keys(x).length) st[id] = x;
  }
  save(); go(at);
};
go(at);
</script></body></html>
"""

if __name__ == "__main__":
    if sys.argv[1] in ("build", "supplement", "more"):
        if sys.argv[1] == "more":
            more_raters(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
        else:
            {"build": build, "supplement": supplement}[sys.argv[1]](int(sys.argv[2]),
                                                                     int(sys.argv[3]) if len(sys.argv) > 3 else RATERS)
    else:
        analyse()
