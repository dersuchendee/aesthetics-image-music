"""Image split -> data/splits/images.csv, images_train.csv, images_val.csv, images_test.csv, arena_test.csv,
images_report.json.

Commons pool (data/pool/manifest.csv, 3,046 images) minus what the check of its labels dropped
(data/pool/commons_dropped.csv, from pool/commons_check.py; 22 November 2026): the label of an aesthetic
whose Wikidata item or images were wrong, on every image, and each sampled image that does not show its
aesthetic; the same for the aesthetics in data/pool/left_out.csv (sexual themes); an image with no label
left leaves the pool. Then 70/15/15 with the songs' iterative
stratification (split_songs.stratify), over groups that must stay in one split:
  - the uploader's images (one person's photo series); for a bot uploader, the author's, and an image
    by an unknown author on its own
  - near-duplicates: a 256-bit difference hash of the thumbnail within 40 bits and a correlation of
    the 32x32 greyscale images of at least 0.9 (re-saved, retouched or re-uploaded copies)
Held-out aesthetics: the 15 of the song split (songs_report.json), unseen in image training too. A group
with one of their images moves to test whole when it has at most 3 images or all its images carry
one; in a bigger group only those images leave ("left out").

Are.na (data/arena/): the independent benchmark, all test. An image whose source is a Wikimedia file
that is in the Commons pool's training or validation split is excluded. Its pixels are not stored, so
near-duplicates against Commons are checked when its features are computed. Are.na's approval
(arena/ACCESS_AND_LICENSING.md §5) allows at most 50 images per channel and 15,000 in total: each channel's
images get a fixed random order and are taken round robin, one per channel per round, while no channel goes
above ARENA_PER_CHANNEL, up to ARENA_CAP in total (below 15,000, leaving room for the images the tests
fetched); the rest are "over cap" and never fetched.

Usage: ../.venv/bin/python split_images.py
       ../.venv/bin/python split_images.py --arena-only     (only arena_test.csv, with the Commons split as it is)
"""
import csv
import json
import os
import random
import re
import statistics
import sys
import urllib.parse
from collections import Counter, defaultdict

from PIL import Image

from split_songs import ROOT, SPLITS, RATIO, SEED, Groups, stratify

POOL = os.path.join(ROOT, "data", "pool", "manifest.csv")
DROPPED = os.path.join(ROOT, "data", "pool", "commons_dropped.csv")
LEFT_OUT = os.path.join(ROOT, "data", "pool", "left_out.csv")  # sexual themes, 1 December 2026
ARENA = os.path.join(ROOT, "data", "arena")
OUT = os.path.join(ROOT, "data", "splits")
HASH_BITS, CORRELATION, GROUP_MOVES = 40, 0.9, 3
ARENA_CAP, ARENA_PER_CHANNEL = 14_500, 50
BOT = re.compile(r"bot\b|Bot\b")
UNKNOWN = re.compile(r"unknown|anonym|^\s*$", re.I)
WIKIMEDIA_FILE = re.compile(r"(?:wiki/File:|/wikipedia/commons/(?:thumb/)?\w/\w\w/)([^/?#]+)")


def grey(path):
    im = Image.open(path)
    return (im.convert("RGBA") if im.mode in ("P", "LA") else im).convert("L")


def fingerprint(path):
    """(256-bit difference hash, normalised 32x32 greyscale pixels)."""
    im = grey(path)
    px = list(im.resize((17, 16), Image.LANCZOS).getdata())
    bits = sum(1 << i for i in range(256) if px[(i // 16) * 17 + i % 16] > px[(i // 16) * 17 + i % 16 + 1])
    small = list(im.resize((32, 32), Image.LANCZOS).getdata())
    mean, sd = statistics.mean(small), statistics.pstdev(small) or 1
    return bits, [(p - mean) / sd for p in small]


def near_duplicates(images):
    prints = [fingerprint(r["local_path"]) for r in images]
    pairs = []
    for i in range(len(images)):
        for j in range(i + 1, len(images)):
            if (prints[i][0] ^ prints[j][0]).bit_count() <= HASH_BITS and \
                    sum(a * b for a, b in zip(prints[i][1], prints[j][1])) / 1024 >= CORRELATION:
                pairs.append((images[i]["image_id"], images[j]["image_id"]))
    return pairs


def file_name(text):
    return urllib.parse.unquote(text).replace("_", " ").strip()


def arena_cap(channels_of):
    """{item: its channels} -> (items kept, most kept in one channel). Round robin over the channels, each in a
    fixed random order: every round each channel adds its next image, as long as no channel the image is in
    would go above ARENA_PER_CHANNEL (an image in two channels counts for both), until ARENA_CAP images."""
    order = defaultdict(list)
    for item, chans in sorted(channels_of.items()):
        for c in chans:
            order[c].append(item)
    for c, its in order.items():
        random.Random(f"{SEED}:arena:{c}").shuffle(its)
    kept, count, pos = set(), Counter(), Counter()
    active = sorted(order)
    while active and len(kept) < ARENA_CAP:
        still = []
        for c in active:
            its = order[c]
            while pos[c] < len(its) and count[c] < ARENA_PER_CHANNEL:
                i = its[pos[c]]
                pos[c] += 1
                if i not in kept and all(count[d] < ARENA_PER_CHANNEL for d in channels_of[i]):
                    kept.add(i)
                    count.update(channels_of[i])
                    break
            if pos[c] < len(its) and count[c] < ARENA_PER_CHANNEL:
                still.append(c)
            if len(kept) >= ARENA_CAP:
                break
        active = still
    return kept, max(count.values(), default=0)


def arena_split(seen_split):
    """Are.na rows -> arena_test.csv. The cap comes first, over every image, so the selection does not depend on
    the Commons split; then an image whose source is a Commons file in training or validation is excluded."""
    channels = defaultdict(set)
    with open(os.path.join(ARENA, "channel_aesthetic.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            channels[r["channel_id"]].add(r["aesthetic"])
    items = {}
    with open(os.path.join(ARENA, "placements.csv"), encoding="utf-8") as f:
        for p in csv.DictReader(f):
            if not p["image_src"]:
                continue
            item = items.setdefault(p["item_id"], {"item_id": p["item_id"], "aesthetics": set(), "source": "",
                                                   "channels": set()})
            item["aesthetics"] |= channels.get(p["channel_id"], set())
            item["source"] = item["source"] or p["source_url"]
            item["channels"].add(p["channel_id"])
    kept, per_channel = arena_cap({i: item["channels"] for i, item in items.items()})
    arena_rows = []
    for item in items.values():
        m = WIKIMEDIA_FILE.search(item["source"])
        commons_split = seen_split.get(file_name(m.group(1)).casefold()) if m else None
        if item["item_id"] not in kept:
            status, why = "over cap", f"Are.na approval: at most {ARENA_PER_CHANNEL} per channel, {ARENA_CAP} in all"
        elif commons_split in ("train", "val"):
            status, why = "excluded", f"same file as a Commons {commons_split} image"
        else:
            status, why = "test", "same file as a Commons test image" if commons_split else ""
        arena_rows.append({"item_id": item["item_id"], "aesthetics": ";".join(sorted(item["aesthetics"])),
                           "status": status, "why": why})
    with open(os.path.join(OUT, "arena_test.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "aesthetics", "status", "why"])
        w.writeheader()
        w.writerows(arena_rows)
    return arena_rows, per_channel


def arena_only():
    """Only arena_test.csv, against the Commons split now in images.csv; images_report.json's Are.na part updated."""
    os.chdir(ROOT)
    titles = {}
    with open(POOL, encoding="utf-8") as f:
        titles = {r["image_id"]: r["file_title"] for r in csv.DictReader(f)}
    with open(os.path.join(OUT, "images.csv"), encoding="utf-8") as f:
        seen_split = {file_name(titles.get(r["image_id"], "File:" + r["file"]).removeprefix("File:")).casefold():
                      r["split"] for r in csv.DictReader(f)}
    arena_rows, per_channel = arena_split(seen_split)
    path = os.path.join(OUT, "images_report.json")
    report = json.load(open(path))
    test = [r for r in arena_rows if r["status"] == "test"]
    aesthetics = {a for r in test for a in r["aesthetics"].split(";") if a}
    report["arena"].update({"images": len(arena_rows), "test": len(test),
                            "excluded_as_commons_train_or_val_copies": sum(r["status"] == "excluded" for r in arena_rows),
                            "over_cap": sum(r["status"] == "over cap" for r in arena_rows), "per_channel": per_channel,
                            "aesthetics": len(aesthetics)})
    json.dump(report, open(path, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(report["arena"], indent=1))


def main():
    os.chdir(ROOT)
    with open(POOL, encoding="utf-8") as f:
        pool = [r for r in csv.DictReader(f) if r["download_failed"] != "True"]
    with open(DROPPED, encoding="utf-8") as f:
        dropped = list(csv.DictReader(f))
    dropped_labels = {r["aesthetic"] for r in dropped if r["aesthetic"]}
    with open(LEFT_OUT, encoding="utf-8") as f:
        dropped_labels |= {r["aesthetic"] for r in csv.DictReader(f)}
    dropped_images = {r["image_id"] for r in dropped if r["image_id"]}
    labels_of = lambda r: r["aesthetics"]
    for r in pool:
        labels = [l.rsplit("/", 1)[1] for l in r["labels"].split("|") if l]
        r["aesthetics"] = [a for a in labels if a not in dropped_labels]
    images = [r for r in pool if r["aesthetics"] and r["image_id"] not in dropped_images]
    held_report = json.load(open(os.path.join(OUT, "songs_report.json")))["held_out"]
    held = set(held_report["with_images"]) | set(held_report["without_images"])
    carries = lambda r: bool(set(r["aesthetics"]) & held)

    groups = Groups()
    for r in images:
        keys = [("image", r["image_id"])]
        if not BOT.search(r["uploader"]):
            keys.append(("uploader", r["uploader"]))
        elif not UNKNOWN.search(r["artist"]):
            keys.append(("author", r["artist"].strip().casefold()))
        groups.join(keys)
    pairs = near_duplicates(images)
    for a, b in pairs:
        groups.join([("image", a), ("image", b)])
    by_group = defaultdict(list)
    for r in images:
        by_group[groups.find(("image", r["image_id"]))].append(r)

    forced, left_out = {}, set()
    for g, rs in by_group.items():
        if any(carries(r) for r in rs):
            if len(rs) <= GROUP_MOVES or all(carries(r) for r in rs):
                forced[g] = "test"
            else:
                left_out |= {r["image_id"] for r in rs if carries(r)}
    to_split = {g: [r for r in rs if r["image_id"] not in left_out] for g, rs in by_group.items() if g not in forced}
    split_of = {**stratify({g: rs for g, rs in to_split.items() if rs}, labels_of), **forced}

    ids = {g: f"i{i:04d}" for i, g in enumerate(sorted(by_group, key=lambda g: (-len(by_group[g]), str(g))))}
    rows = []
    for r in images:
        g = groups.find(("image", r["image_id"]))
        rows.append({"image_id": r["image_id"], "file": r["file_title"].removeprefix("File:"),
                     "aesthetics": ";".join(r["aesthetics"]), "uploader": r["uploader"], "group": ids[g],
                     "split": "left out" if r["image_id"] in left_out else split_of[g],
                     "held_out": "yes" if carries(r) else ""})
    os.makedirs(OUT, exist_ok=True)
    fields = ["image_id", "file", "aesthetics", "uploader", "group", "split", "held_out"]
    for name, keep in [("images.csv", lambda r: True)] + [(f"images_{sp}.csv", lambda r, sp=sp: r["split"] == sp)
                                                          for sp in SPLITS]:
        with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(r for r in rows if keep(r))

    # Are.na: test only, minus copies of Commons training or validation files
    split_by_id = {r["image_id"]: r["split"] for r in rows}
    seen_split = {file_name(r["file_title"].removeprefix("File:")).casefold(): split_by_id[r["image_id"]] for r in images}
    arena_rows, per_channel = arena_split(seen_split)

    # checks and report
    seen_in = defaultdict(set)
    for r in rows:
        if r["split"] in SPLITS:
            seen_in[r["split"]].update(a for a in r["aesthetics"].split(";") if a)
    assert not held & seen_in["train"], "a held-out aesthetic in training"
    for a, b in pairs:
        assert split_by_id[a] == split_by_id[b] or "left out" in (split_by_id[a], split_by_id[b]), "duplicates apart"
    with open(os.path.join(OUT, "songs.csv"), encoding="utf-8") as f:
        song_test = {a for r in csv.DictReader(f) if r["split"] == "test" and r["features"] == "yes"
                     for a in r["aesthetics"].split(";") if a}
    arena_test = [r for r in arena_rows if r["status"] == "test"]
    arena_aesthetics = {a for r in arena_test for a in r["aesthetics"].split(";") if a}
    report = {"seed": SEED, "ratio": dict(zip(SPLITS, RATIO)),
              "check": {"pool": len(pool), "labels_dropped": len(dropped_labels),
                        "images_dropped_by_label": sum(1 for r in pool if not r["aesthetics"]),
                        "images_dropped_by_sample": len({r["image_id"] for r in pool if r["aesthetics"]} & dropped_images),
                        "images_losing_one_label": sum(1 for r in pool if r["aesthetics"] and len(r["aesthetics"])
                                                       < len([l for l in r["labels"].split("|") if l]))},
              "commons_images": len(images),
              "groups": len(by_group), "largest_group": max(len(v) for v in by_group.values()),
              "near_duplicate_pairs": len(pairs),
              "held_out": {"aesthetics_with_commons_images": sorted({a for r in images for a in r["aesthetics"]} & held),
                           "test_images": sum(1 for r in rows if r["held_out"] and r["split"] == "test"),
                           "groups_moved_to_test": len(forced), "left_out": len(left_out)}}
    for sp in SPLITS:
        rs = [r for r in rows if r["split"] == sp]
        report[sp] = {"images": len(rs), "groups": len({r["group"] for r in rs}), "aesthetics": len(seen_in[sp])}
        if sp != "train":
            report[sp]["aesthetics_unseen_in_training"] = len(seen_in[sp] - seen_in["train"])
            report[sp]["aesthetics_shared_with_song_test"] = len(seen_in[sp] & song_test)
    report["arena"] = {"images": len(arena_rows), "test": len(arena_test),
                       "excluded_as_commons_train_or_val_copies": sum(r["status"] == "excluded" for r in arena_rows),
                       "over_cap": sum(r["status"] == "over cap" for r in arena_rows), "per_channel": per_channel,
                       "aesthetics": len(arena_aesthetics),
                       "aesthetics_unseen_in_commons_training": len(arena_aesthetics - seen_in["train"]),
                       "aesthetics_shared_with_song_test": len(arena_aesthetics & song_test)}
    json.dump(report, open(os.path.join(OUT, "images_report.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    arena_only() if "--arena-only" in sys.argv else main()
