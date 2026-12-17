"""TRIED AND DISCARDED (11 December 2026): M5 was no better than its graph-free counterpart M5_text
(Commons 0.598 vs 0.596, Are.na 0.203 vs 0.207, Are.na unseen 0.076 vs 0.090), so the gain is the propagation, not the
graph. Scores moved to data/scores_discarded_M5/, choices to results/discarded_M5/.

M5: CLIP + graph-propagated classifier (added 11 December 2026, after the first test results; see
graph_propagation.py for the first exploratory run).

The direct linear classifier scores only the aesthetics with training images. Through the graph, an aesthetic without
a classifier gets the mean classifier score of its K trained relatives ("a new aesthetic looks like its relatives");
one with no trained relative stays just below the image's lowest classifier score. The mean and K are fixed (no
validation item has an aesthetic unseen in training, so they cannot be tuned). Relatives:

  linear_relations  graph relations: aesthetics one hop away through any aesthetic-to-aesthetic relation (all of them)
  linear_graph      the K nearest trained aesthetics by cosine of the RDF2Vec vectors (each seed)
  linear_text       graph-free counterpart: the K nearest trained aesthetics by cosine of the aesthetic text
                    embeddings (section 1)

  M5       (1 - l) z(CLIP prompts) + l z(propagated classifier), the graph variant (relations or RDF2Vec) and l
           chosen together by validation MRR (L_GRID)
  M5_text  the same with linear_text (graph-free counterpart)
  clip_linear  the same with no propagation (reference)

Saves the scores of commons_val, commons_test and arena_test (seeded for linear_graph, M5) and the choices ->
results/selection_M5_seed{S}.json.

Usage: ../.venv/bin/python propagation.py SEED
"""
import os
import sys

import numpy as np

from common import FEATURES, RESULTS, aesthetic_matrix, arena_ready, candidates, items_of, label_index, load_scores, \
    load_vectors, mrr, save_scores, unit, write_json, zscore
from evaluate import related_neighbours
from image_graph import L_GRID

K = 10


def get(method, s, items, seed=None):
    ids, S = load_scores(method, s, seed)
    ix = {i: k for k, i in enumerate(ids)}
    return S[[ix[it["id"]] for it in items]].astype(float)


def propagate(L, covered, relatives):
    out = L.copy()
    out[:, ~covered] = L[:, covered].min(1, keepdims=True) - 1
    for j, rel in relatives.items():
        if rel:
            out[:, j] = L[:, rel].mean(1)
    return out


def nearest(V, covered):
    """{uncovered aesthetic: its K nearest covered aesthetics by cosine of V}"""
    V, trained = unit(V), np.nonzero(covered)[0]
    sim = V @ V[trained].T
    return {j: list(trained[np.argsort(-sim[j], kind="stable")[:K]]) for j in np.nonzero(~covered)[0]}


def main():
    seed = int(sys.argv[1])
    sets = ["commons_val", "commons_test"] + (["arena_test"] if arena_ready() else [])
    items = {s: items_of(s) for s in sets}
    pos = label_index(items["commons_val"])
    clip = {s: get("clip_prompts", s, items[s]) for s in sets}
    L = {s: get("linear", s, items[s]) for s in sets}
    covered = L["commons_val"][0] > -1e8
    rel = related_neighbours()
    relatives = {"linear_relations": {j: [k for k in rel.get(j, ()) if covered[k]] for j in np.nonzero(~covered)[0]},
                 "linear_graph": nearest(aesthetic_matrix(load_vectors(seed)), covered),
                 "linear_text": nearest(np.load(os.path.join(FEATURES, "aesthetic_text.npy")), covered),
                 "clip_linear": {}}
    P = {name: {s: propagate(L[s], covered, r) for s in sets} for name, r in relatives.items()}

    def fuse(name):
        f = lambda s, l: (1 - l) * zscore(clip[s]) + l * zscore(P[name][s])
        tried = {l: mrr(f("commons_val", l), pos) for l in L_GRID}
        lam = max(L_GRID, key=lambda l: (tried[l], -l))
        return {s: f(s, lam) for s in sets}, lam, tried[lam]

    fused = {name: fuse(name) for name in P}
    graph = max(("linear_relations", "linear_graph"), key=lambda n: (fused[n][2], n == "linear_relations"))
    for s in sets:
        save_scores("linear_graph", s, items[s], P["linear_graph"][s], seed)
        save_scores("M5", s, items[s], fused[graph][0][s], seed)
        if seed == 1:  # the same for every seed
            save_scores("linear_relations", s, items[s], P["linear_relations"][s])
            save_scores("linear_text", s, items[s], P["linear_text"][s])
            save_scores("M5_text", s, items[s], fused["linear_text"][0][s])
            save_scores("clip_linear", s, items[s], fused["clip_linear"][0][s])
    write_json(os.path.join(RESULTS, f"selection_M5_seed{seed}.json"),
               {"graph_variant": graph, "k": K, "covered": int(covered.sum()),
                "validation_mrr": {n: round(v[2], 4) for n, v in fused.items()},
                "classifier_weight": {n: v[1] for n, v in fused.items()}})
    print(f"M5 seed {seed}: {graph} chosen; validation MRR " +
          ", ".join(f"{n} {v[2]:.3f} (weight {v[1]})" for n, v in fused.items()))


if __name__ == "__main__":
    main()
