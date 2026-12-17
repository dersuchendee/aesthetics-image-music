"""Graph methods for songs (plan section 4).

  S0  sound-concept matching, no trained model. A song's value on each of the 26 sound concepts
      (music/sound_mapping.csv; the probability, or 1/0 for a tempo or key rule, as in splits/sound_links.py) is
      centred on the training songs' mean, so that a concept counts by how much more (or less) the song has of it
      than a typical song. An aesthetic's score is the weighted mean of its linked concepts' centred values. Link
      weights: 1 for a verified wiki link (data/music/wiki_sound_links.csv), plus the gap of a training-song link
      (data/splits/train_sound_links.csv, training songs only). Aesthetics with no link rank last.
  S3  S0 + S2: (1 - l) z(S0) + l z(S2), scores z-normalised per song; l from L_GRID by validation MRR. Needs
      projection.py songs rdf2vec SEED first.

S0 does not use RDF2Vec, so it is saved once; S3 once per seed. Evidence -> results/evidence_S0__songs_test.csv:
for the top 3 aesthetics of each test song, the concepts that contribute most.

Usage: ../.venv/bin/python music_graph.py [SEED]
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np

from common import (DATA, RESULTS, ROOT, SPLITS, candidates, items_of, label_index, load_scores, mrr, save_scores,
                    write_json, zscore)
from features import Descriptors

sys.path.insert(0, os.path.join(ROOT, "splits"))
from sound_links import MAPPING, value  # noqa: E402

L_GRID = tuple(round(x, 1) for x in np.arange(0, 1.01, 0.1))


def link_weights(concepts):
    cand = {a: i for i, a in enumerate(candidates())}
    col = {c["node"]: k for k, c in enumerate(concepts)}
    W = np.zeros((len(cand), len(concepts)))
    with open(os.path.join(DATA, "music", "wiki_sound_links.csv"), encoding="utf-8") as f:
        wiki = {(r["aesthetic"], r["node"]) for r in csv.DictReader(f) if r["verified"] == "yes"}
    for a, n in wiki:
        if a in cand and n in col:
            W[cand[a], col[n]] += 1.0
    with open(os.path.join(SPLITS, "train_sound_links.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["aesthetic"] in cand and r["node"] in col:
                W[cand[r["aesthetic"]], col[r["node"]]] += float(r["weight"])
    return W


def s0_scores(V, W):
    total = W.sum(1)
    S = (V @ W.T) / np.where(total == 0, 1, total)
    S[:, total == 0] = S.min() - 1  # no link: last
    return S


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else None
    with open(MAPPING, encoding="utf-8") as f:
        concepts = list(csv.DictReader(f))
    W = link_weights(concepts)
    train = items_of("songs_train")
    desc = Descriptors(train)
    values = lambda items: np.array([[value(desc.raw_row(it["id"]), c) for c in concepts] for it in items])
    centre = values(train).mean(0)
    cand = candidates()

    if seed is None:
        for s in ("songs_val", "songs_test"):
            items = items_of(s)
            V = values(items) - centre
            S = s0_scores(V, W)
            save_scores("S0", s, items, S)
            if s == "songs_test":
                rows = []
                for it, v, row in zip(items, V, S):
                    for rank, j in enumerate(np.argsort(-row, kind="stable")[:3], 1):
                        contrib = sorted(((concepts[k]["label"], W[j, k] * v[k]) for k in np.nonzero(W[j])[0]),
                                         key=lambda x: -x[1])[:3]
                        for label, c in contrib:
                            rows.append([it["id"], rank, cand[j], cand[j] in it["labels"], label,
                                         round(float(c / W[j].sum()), 4)])
                os.makedirs(RESULTS, exist_ok=True)
                with open(os.path.join(RESULTS, "evidence_S0__songs_test.csv"), "w", newline="", encoding="utf-8") as f:
                    wr = csv.writer(f)
                    wr.writerow(["song", "rank", "aesthetic", "is_a_label", "concept", "contribution"])
                    wr.writerows(rows)
        print(f"S0: {int((W.sum(1) > 0).sum())} of {len(cand)} candidates have sound links")
        return

    val = items_of("songs_val")
    pos = label_index(val)

    def combined(s, items, lam):
        ids0, S0 = load_scores("S0", s)
        ids2, S2 = load_scores("S2", s, seed)
        p0, p2 = {i: k for k, i in enumerate(ids0)}, {i: k for k, i in enumerate(ids2)}
        S0 = S0[[p0[it["id"]] for it in items]]
        S2 = S2[[p2[it["id"]] for it in items]]
        return (1 - lam) * zscore(S0) + lam * zscore(S2)

    l_scores = {l: mrr(combined("songs_val", val, l), pos) for l in L_GRID}
    lam = max(L_GRID, key=lambda x: (l_scores[x], -x))
    for s in ("songs_val", "songs_test"):
        items = items_of(s)
        save_scores("S3", s, items, combined(s, items, lam), seed)
    write_json(os.path.join(RESULTS, f"selection_S3_seed{seed}.json"), {"S2_weight": lam, "validation_mrr": l_scores})
    print(f"S3 seed {seed}: S2 weight {lam} (validation MRR {l_scores[lam]:.3f})")


if __name__ == "__main__":
    main()
