"""Song split by artist groups -> data/splits/songs.csv (every song of the graph, column split),
songs_train.csv, songs_val.csv, songs_test.csv (the songs to predict, one file per split), artists.csv
(each artist's split) and songs_report.json (counts and checks).

The songs to predict are the 1,956 with AcousticBrainz features (data/music/ab_features.csv).
Artists are kept apart across training, validation and test (plan, section 2): songs whose
credited artists overlap form one artist group, and a group goes to one split as a whole.
Artists are identified by their KG agent slug (music_slug of the name), joined with their
MusicBrainz ID when the song was identified, so a wiki spelling and a MusicBrainz credit of
the same artist meet.

Groups are assigned 70/15/15 by iterative stratification (Sechidis et al. 2011, for groups):
the aesthetic with the fewest songs still unassigned goes first; each of its groups goes to
the split that still wants most songs of that aesthetic, then most songs overall, then at
random (seed "aesthetics-kg"). An aesthetic whose songs all come from one group lands in one
split: in validation or test it is unseen in training.

The graph's other songs (no AcousticBrainz features, 3,436 - 1,956) are not predicted. Those
by an artist of a validation or test group take that split, so the experimental graph drops
them with their artists (decided 20 November 2026); the rest are "graph": kept.

Held-out aesthetics (research question 2: predicting an aesthetic no training song carries;
agreed 20 November 2026): 15 aesthetics with 5 to 10 songs, drawn with the seed
"aesthetics-kg:held-out" before the split: 5 among those with at least 5 images in the Commons
pool or the Are.na collection (unseen in both image and music training, once their images also
go to test), 10 among the others. A group with one of their songs moves to test whole when it
has at most 3 songs, or when all its songs carry one; in a bigger group only those songs leave
("left out": not predicted, and dropped from the experimental graph, as are the graph's other
songs of these aesthetics). Column held_out marks the songs that carry one.

Usage: ../.venv/bin/python split_songs.py
"""
import csv
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "graph"))
from clean_kg import music_slug  # noqa: E402

MUSIC = os.path.join(ROOT, "data", "music")
POOL = os.path.join(ROOT, "data", "pool", "manifest.csv")
ARENA = os.path.join(ROOT, "data", "arena")
OUT = os.path.join(ROOT, "data", "splits")
SPLITS, RATIO, SEED = ("train", "val", "test"), (0.70, 0.15, 0.15), "aesthetics-kg"
HELD_OUT_SONGS, MIN_IMAGES, DRAW_WITH_IMAGES, DRAW_OTHERS, GROUP_MOVES = (5, 10), 5, 5, 10, 3


def credited(s):
    """[(agent slug, MusicBrainz ID or "")] of a song, as clean_kg.py makes its artist nodes."""
    if s["status"] == "matched" and s["mb_artist_ids"]:
        return list(zip((music_slug(n) for n in s["mb_artist_names"].split(";")), s["mb_artist_ids"].split(";")))
    names = [n.strip() for n in re.split(r"\s+(?:ft\.?|feat\.?|featuring)\s+", s["artist"], flags=re.I) if n.strip()]
    return [(music_slug(n), "") for n in names]


class Groups:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, keys):
        for k in keys[1:]:
            self.parent[self.find(k)] = self.find(keys[0])
        return self.find(keys[0]) if keys else None


def stratify(groups, labels_of):
    """{group: split} for {group: [song]} with labels_of(song) -> aesthetics."""
    rng = random.Random(SEED)
    total = len([s for ss in groups.values() for s in ss])
    want_all = {sp: r * total for sp, r in zip(SPLITS, RATIO)}
    counts = {g: Counter(a for s in ss for a in labels_of(s)) for g, ss in groups.items()}
    per_label = Counter(a for c in counts.values() for a in c.elements())
    want = {sp: {a: r * n for a, n in per_label.items()} for sp, r in zip(SPLITS, RATIO)}
    left, out = dict(counts), {}
    while left:
        remaining = Counter(a for c in left.values() for a in c.elements())
        label = min(remaining, key=lambda a: (remaining[a], a))
        carriers = sorted((g for g, c in left.items() if c[label]), key=lambda g: (-len(groups[g]), g))
        for g in carriers:
            ties = rng.random()
            split = max(SPLITS, key=lambda sp: (want[sp][label], want_all[sp], ties if sp != "train" else 0))
            out[g] = split
            for a, n in left.pop(g).items():
                want[split][a] -= n
            want_all[split] -= len(groups[g])
    return out


def image_counts():
    """Images per aesthetic in the Commons pool and the Are.na collection."""
    n = Counter()
    with open(POOL, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["download_failed"] != "True":
                n.update(l.rsplit("/", 1)[1] for l in r["labels"].split("|") if l)
    channels, items = defaultdict(set), defaultdict(set)
    with open(os.path.join(ARENA, "channel_aesthetic.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            channels[r["channel_id"]].add(r["aesthetic"])
    with open(os.path.join(ARENA, "placements.csv"), encoding="utf-8") as f:
        for p in csv.DictReader(f):
            if p["image_src"]:
                for a in channels.get(p["channel_id"], ()):
                    items[a].add(p["item_id"])
    n.update({a: len(v) for a, v in items.items()})
    return n


def draw_held_out(song_counts, images):
    """(with images, without) : the held-out aesthetics."""
    lo, hi = HELD_OUT_SONGS
    candidates = sorted(a for a, n in song_counts.items() if lo <= n <= hi)
    with_images = [a for a in candidates if images[a] >= MIN_IMAGES]
    rng = random.Random(f"{SEED}:held-out")
    return (sorted(rng.sample(with_images, DRAW_WITH_IMAGES)),
            sorted(rng.sample([a for a in candidates if a not in with_images], DRAW_OTHERS)))


def main():
    with open(os.path.join(MUSIC, "songs.csv"), encoding="utf-8") as f:
        songs = list(csv.DictReader(f))
    with open(os.path.join(MUSIC, "ab_features.csv"), encoding="utf-8") as f:
        featured = {row[0] for row in csv.reader(f)} - {"song_key"}
    labels_of = lambda s: [a for a in s["aesthetics"].split(";") if a]

    groups = Groups()
    names = defaultdict(set)
    for s in songs:
        keys = []
        for slug, mbid in credited(s):
            keys += [("agent", slug)] + ([("mbid", mbid)] if mbid else [])
            names[("agent", slug)].add(s["mb_artist_names"] if s["mb_artist_ids"] else s["artist"])
        groups.join(keys)
        s["keys"] = keys
    for s in songs:   # after every join: a later song can link two groups
        s["group"] = groups.find(s["keys"][0]) if s["keys"] else None
    by_group = defaultdict(list)
    for s in songs:
        if s["song_key"] in featured:
            by_group[s["group"] or ("song", s["song_key"])].append(s)

    song_counts = Counter(a for ss in by_group.values() for s in ss for a in labels_of(s))
    held_images, held_others = draw_held_out(song_counts, image_counts())
    held = set(held_images) | set(held_others)
    carries = lambda s: bool(set(labels_of(s)) & held)
    forced, left_out = {}, set()
    for g, ss in by_group.items():
        if any(carries(s) for s in ss):
            if len(ss) <= GROUP_MOVES or all(carries(s) for s in ss):
                forced[g] = "test"
            else:
                left_out |= {s["song_key"] for s in ss if carries(s)}
    to_split = {g: [s for s in ss if s["song_key"] not in left_out] for g, ss in by_group.items() if g not in forced}
    split_of = {**stratify(to_split, labels_of), **forced}

    os.makedirs(OUT, exist_ok=True)
    ids = {g: f"g{i:04d}" for i, g in enumerate(sorted(by_group, key=lambda g: (-len(by_group[g]), str(g))))}
    rows = []
    for s in songs:
        g = s["group"] or ("song", s["song_key"])
        has = s["song_key"] in featured
        split = "left out" if s["song_key"] in left_out else split_of.get(g, "graph")
        if carries(s) and split in ("train", "graph"):   # a song of a held-out aesthetic left in the graph
            split = "left out"
        rows.append({"song_key": s["song_key"], "title": s["mb_title"] or s["title"],
                     "artist": s["mb_artist_credit"] or s["artist"], "aesthetics": s["aesthetics"],
                     "features": "yes" if has else "no", "group": ids.get(g, ""), "split": split,
                     "held_out": "yes" if carries(s) else ""})
    with open(os.path.join(OUT, "songs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for sp in SPLITS:
        with open(os.path.join(OUT, f"songs_{sp}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["song_key", "title", "artist", "aesthetics", "group", "held_out"],
                               extrasaction="ignore")
            w.writeheader()
            w.writerows(r for r in rows if r["split"] == sp and r["features"] == "yes")
    artist_rows = []
    for key in sorted(k for k in groups.parent if k[0] == "agent"):
        g = groups.find(key)
        if g in split_of:
            artist_rows.append({"agent": key[1], "names": " | ".join(sorted(names[key])), "group": ids[g],
                                "split": split_of[g]})
    with open(os.path.join(OUT, "artists.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["agent", "names", "group", "split"])
        w.writeheader()
        w.writerows(artist_rows)

    # checks and report
    split_by_key = {r["song_key"]: r["split"] for r in rows}
    predicted = [s for s in songs if split_by_key[s["song_key"]] in SPLITS and s["song_key"] in featured]
    seen_in = defaultdict(set)
    for s in predicted:
        seen_in[split_by_key[s["song_key"]]].update(labels_of(s))
    splits_of_artist = defaultdict(set)   # every artist's predicted songs in one split only
    for s in predicted:
        for key in s["keys"]:
            splits_of_artist[key].add(split_by_key[s["song_key"]])
    assert all(len(v) == 1 for v in splits_of_artist.values()), "an artist in two splits"
    assert not held & seen_in["train"], "a held-out aesthetic in training"
    assert not any(carries(s) and split_by_key[s["song_key"]] in ("train", "graph") for s in songs)
    with open(POOL, encoding="utf-8") as f:
        image_aesthetics = {l.rsplit("/", 1)[1] for r in csv.DictReader(f) if r["download_failed"] != "True"
                            for l in r["labels"].split("|") if l}
    report = {"seed": SEED, "ratio": dict(zip(SPLITS, RATIO)), "songs_with_features": len(featured),
              "artist_groups": len(by_group), "largest_group_songs": max(len(v) for v in by_group.values())}
    test_held = Counter(a for s in predicted if split_by_key[s["song_key"]] == "test" for a in labels_of(s) if a in held)
    report["held_out"] = {"with_images": held_images, "without_images": held_others,
                          "test_songs": sum(1 for s in predicted if carries(s)),
                          "test_songs_per_aesthetic": dict(sorted(test_held.items())),
                          "groups_moved_to_test": len(forced),
                          "other_songs_moved_with_them": sum(1 for s in predicted if split_by_key[s["song_key"]] == "test"
                                                             and s["group"] in forced and not carries(s)),
                          "left_out_songs_with_features": len(left_out)}
    for sp in SPLITS:
        ss = [s for s in predicted if split_by_key[s["song_key"]] == sp]
        report[sp] = {"songs": len(ss), "groups": len({s["group"] or s["song_key"] for s in ss}),
                      "artists": sum(1 for r in artist_rows if r["split"] == sp), "aesthetics": len(seen_in[sp])}
        if sp != "train":
            report[sp]["aesthetics_unseen_in_training"] = len(seen_in[sp] - seen_in["train"])
            report[sp]["songs_with_only_unseen_aesthetics"] = sum(1 for s in ss if not set(labels_of(s)) & seen_in["train"])
            report[sp]["aesthetics_shared_with_commons"] = len(seen_in[sp] & image_aesthetics)
    report["aesthetics_only_outside_training"] = sorted((seen_in["val"] | seen_in["test"]) - seen_in["train"])
    report["graph_songs_without_features"] = Counter(r["split"] for r in rows if r["features"] == "no")
    json.dump(report, open(os.path.join(OUT, "songs_report.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in report.items() if k != "aesthetics_only_outside_training"}, indent=1))


if __name__ == "__main__":
    main()
