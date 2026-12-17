"""Graph methods for images (plan section 4), with the RDF2Vec vectors of one seed.

  M0  colours: the image's matched graph colours, their unit vectors weighted by image proportion and averaged;
      aesthetics ranked by cosine. No training.
  M1  colours + motifs: the same average for the recognised motifs (weighted by their scores), combined with
      the colour average as (1 - w) colours + w motifs; w from W_GRID by validation MRR (colours alone are
      weak and motifs strong in the fair RDF2Vec test, so the weight is chosen, not set equal).
  M3  M1 + M2: (1 - l) z(M1) + l z(M2), scores z-normalised per image; l from L_GRID by validation MRR.
      Needs projection.py images rdf2vec SEED first.

Hubness: an averaged vector lands near a few "hub" aesthetics (uncentred, four aesthetics were the top prediction
for 59% of the validation images). Centring subtracts from each aesthetic's score its mean over the training images
(no labels used). Whether to centre is chosen together with w by validation MRR, and M0 follows that choice. The
best uncentred M1 is also saved, as M1_uncentred, for the report.

An image with no matched colour (or motif) gets a zero vector for that part; how many is reported.
Evidence (plan 6.3) -> results/evidence_M1__{set}__seed{S}.csv: for the top 3 aesthetics of each test image,
the colours and motifs that contribute most, and whether the graph links them to that aesthetic.

Usage: ../.venv/bin/python image_graph.py SEED
"""
import csv
import os
import sys

import numpy as np
from rdflib import Graph, URIRef

from common import (FEATURES, KG, R, RESULTS, VIBE, aesthetic_matrix, arena_ready, candidates, items_of, label_index,
                    load_scores, load_vectors, mrr, save_scores, unit, write_json, zscore)
from features import motifs, palettes

W_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
L_GRID = tuple(round(x, 1) for x in np.arange(0, 1.01, 0.1))


def weighted_mean(parts, vectors, dim):
    v = np.zeros(dim)
    for node, w, *_ in parts:
        if node in vectors:
            v += w * unit(vectors[node])
    return unit(v)


def linked_pairs():
    g = Graph()
    g.parse(KG, format="turtle")
    out = set()
    for a in g.subjects(URIRef(VIBE + "forAesthetic"), None):
        if "/assoc/color/" in str(a) or "/assoc/motif/" in str(a):
            for ae in g.objects(a, URIRef(VIBE + "forAesthetic")):
                for en in g.objects(a, URIRef(VIBE + "withEntity")):
                    out.add((str(ae)[len(R + "aesthetic/"):], str(en)))
    return out


def aligned(method, item_set, items, seed):
    ids, S = load_scores(method, item_set, seed)
    pos = {i: k for k, i in enumerate(ids)}
    return S[[pos[it["id"]] for it in items]]


def main():
    seed = int(sys.argv[1])
    vec = load_vectors(seed)
    A = aesthetic_matrix(vec)
    dim = A.shape[1]
    pal, mot = palettes(), motifs()
    sets = ["commons_train", "commons_val", "commons_test"] + (
        ["arena_test"] if arena_ready() else [])
    parts = {}
    for s in sets:
        items = items_of(s)
        C = np.stack([weighted_mean(pal.get(it["id"], []), vec, dim) for it in items])
        M = np.stack([weighted_mean(mot.get(it["id"], []), vec, dim) for it in items])
        parts[s] = (items, C, M)

    def raw(C, M, w):
        return unit((1 - w) * C + w * M) @ A.T

    _, Ct, Mt = parts.pop("commons_train")
    mean = {w: raw(Ct, Mt, w).mean(0) for w in W_GRID}  # per aesthetic, over the training images
    mean0 = (Ct @ A.T).mean(0)

    def m1(C, M, w, centre):
        return raw(C, M, w) - mean[w] if centre else raw(C, M, w)

    items, C, M = parts["commons_val"]
    pos = label_index(items)
    w_scores = {(w, c): mrr(m1(C, M, w, c), pos) for w in W_GRID for c in (False, True)}
    w, centre = max(w_scores, key=lambda x: (w_scores[x], -x[0], not x[1]))
    w_plain = max(W_GRID, key=lambda x: (w_scores[x, False], -x))
    l_scores = {l: mrr((1 - l) * zscore(m1(C, M, w, centre)) + l * zscore(aligned("M2", "commons_val", items, seed)),
                       pos) for l in L_GRID}
    lam = max(L_GRID, key=lambda x: (l_scores[x], -x))
    os.makedirs(RESULTS, exist_ok=True)
    np.save(os.path.join(RESULTS, f"m1_centre_seed{seed}.npy"), mean[w] if centre else np.zeros(len(A)))

    links = linked_pairs()
    cand = candidates()
    coverage = {}
    for s, (items, C, M) in parts.items():
        S0, S1 = C @ A.T - (mean0 if centre else 0), m1(C, M, w, centre)
        save_scores("M0", s, items, S0, seed)
        save_scores("M1", s, items, S1, seed)
        save_scores("M1_uncentred", s, items, m1(C, M, w_plain, False), seed)
        save_scores("M3", s, items, (1 - lam) * zscore(S1) + lam * zscore(aligned("M2", s, items, seed)), seed)
        coverage[s] = {"images": len(items), "no_colour": int((np.abs(C).sum(1) == 0).sum()),
                       "no_motif": int((np.abs(M).sum(1) == 0).sum())}
        if s == "commons_val":
            continue
        rows = []
        for it, row in zip(items, S1):
            for rank, j in enumerate(np.argsort(-row, kind="stable")[:3], 1):
                feats = [(n, (1 - w) * p, "colour") for n, p in pal.get(it["id"], [])] + \
                        [(n, w * sc, src) for n, sc, src in mot.get(it["id"], [])]
                contrib = sorted(((n, wt * float(unit(vec[n]) @ A[j]), src) for n, wt, src in feats if n in vec),
                                 key=lambda x: -x[1])[:3]
                for n, c, src in contrib:
                    rows.append([it["id"], rank, cand[j], cand[j] in it["labels"], n.split("/resource/")[1], src,
                                 round(c, 4), (cand[j], n) in links])
        with open(os.path.join(RESULTS, f"evidence_M1__{s}__seed{seed}.csv"), "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["image", "rank", "aesthetic", "is_a_label", "feature", "source", "contribution", "graph_link"])
            wr.writerows(rows)
    write_json(os.path.join(RESULTS, f"selection_image_graph_seed{seed}.json"),
               {"M1_motif_weight": w, "M1_centred": centre,
                "M1_validation_mrr": {f"{x} {'centred' if c else 'uncentred'}": v for (x, c), v in w_scores.items()},
                "M1_uncentred_motif_weight": w_plain, "M3_projection_weight": lam, "M3_validation_mrr": l_scores,
                "coverage": coverage})
    print(f"seed {seed}: M1 motif weight {w}, centred {centre} (MRR {w_scores[w, centre]:.3f}; uncentred "
          f"{w_scores[w_plain, False]:.3f}), M3 weight {lam} (MRR {l_scores[lam]:.3f}); coverage {coverage}")


if __name__ == "__main__":
    main()
