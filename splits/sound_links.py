"""Links from aesthetics to sound concepts estimated from the training songs -> data/splits/train_sound_links.csv.

For S0 (rule agreed 20 November 2026): an aesthetic with at least 5 training songs is linked to a concept of
music/sound_mapping.csv when its songs' average on the concept exceeds the average of all training songs by
0.10 or more. A song's value on a concept is the classifier's probability (the median over submissions, as in
ab_features.csv), or 1/0 for a rule (tempo band, major or minor key). The gap is the link's weight; the
songs' average is kept next to it. Only training songs count, so validation and test songs, and the held-out
aesthetics (no training songs), give no link. experimental_graph.py adds these links to the experimental graph.

Usage: ../.venv/bin/python sound_links.py
"""
import csv
import os
import statistics
from collections import defaultdict

from split_songs import MUSIC, OUT, ROOT

MIN_SONGS, MIN_GAP = 5, 0.10
MAPPING = os.path.join(ROOT, "music", "sound_mapping.csv")


def value(row, concept):
    """A song's value on a concept: the probability, or 1/0 for a rule."""
    x = float(row[concept["feature"]])
    rule = concept["rule"]
    if rule == "probability":
        return x
    if rule.startswith("="):
        return float(x == float(rule[1:]))
    if rule.startswith("<"):
        return float(x < float(rule[1:]))
    if rule.startswith(">"):
        return float(x > float(rule[1:]))
    lo, hi = (float(v) for v in rule.split(" to "))
    return float(lo <= x <= hi)


def main():
    with open(MAPPING, encoding="utf-8") as f:
        concepts = list(csv.DictReader(f))
    with open(os.path.join(OUT, "songs_train.csv"), encoding="utf-8") as f:
        train = {r["song_key"]: [a for a in r["aesthetics"].split(";") if a] for r in csv.DictReader(f)}
    values = {}
    with open(os.path.join(MUSIC, "ab_features.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["song_key"] in train:
                values[r["song_key"]] = {c["node"]: value(r, c) for c in concepts}
    overall = {c["node"]: statistics.mean(v[c["node"]] for v in values.values()) for c in concepts}
    songs_of = defaultdict(list)
    for k, aesthetics in train.items():
        for a in aesthetics:
            songs_of[a].append(k)
    rows = []
    for a, keys in sorted(songs_of.items()):
        if len(keys) < MIN_SONGS:
            continue
        for c in concepts:
            mean = statistics.mean(values[k][c["node"]] for k in keys)
            if mean - overall[c["node"]] >= MIN_GAP:
                rows.append({"aesthetic": a, "concept": c["label"], "node": c["node"], "songs": len(keys),
                             "its_mean": round(mean, 3), "all_mean": round(overall[c["node"]], 3),
                             "weight": round(mean - overall[c["node"]], 3)})
    with open(os.path.join(OUT, "train_sound_links.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["aesthetic", "concept", "node", "songs", "its_mean", "all_mean", "weight"])
        w.writeheader()
        w.writerows(rows)
    linked = {r["aesthetic"] for r in rows}
    eligible = sum(1 for keys in songs_of.values() if len(keys) >= MIN_SONGS)
    print(f"{len(values)} training songs; {eligible} aesthetics with >= {MIN_SONGS} of them; {len(rows)} links for "
          f"{len(linked)} aesthetics -> train_sound_links.csv")


if __name__ == "__main__":
    main()
