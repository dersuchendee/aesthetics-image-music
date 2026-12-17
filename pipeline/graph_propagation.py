"""TRIED AND DISCARDED (11 December 2026), with M5 (propagation.py): results in
results/discarded_M5/graph_propagation.json.

Graph propagation of the linear classifier (exploratory, added 11 December 2026 after seeing the test results):
the direct linear classifier scores only the 329 aesthetics with training images; through the graph, an aesthetic
without a classifier gets the mean classifier score of its trained relatives ("a new aesthetic looks like its
relatives"). The rule is fixed in advance (mean, no weight): validation has no aesthetic unseen in training, so it
cannot be tuned. Two kinds of relative:

  relations  aesthetics one hop away through any aesthetic-to-aesthetic relation of the experimental graph
             (evaluate.related_neighbours: vibe:relatedTo, follows, precedes, overlapsWith, hasSubgenre)
  rdf2vec    the K nearest trained aesthetics by cosine of the RDF2Vec vectors (each seed)

An aesthetic with no trained relative stays just below the image's lowest classifier score. Each is fused with CLIP
prompts as M4 is fused, (1 - l) z(CLIP prompts) + l z(classifier), l from L_GRID by validation MRR, and compared with
the same fusion without propagation. Commons test (all, and the held-out aesthetics), Are.na test (all, and the
aesthetics unseen in Commons training); mean of 3 seeds where RDF2Vec is used; differences with 95% paired bootstrap
intervals over items -> results/graph_propagation.json.

Usage: ../.venv/bin/python graph_propagation.py
"""
import os

import numpy as np

from common import RESULTS, aesthetic_matrix, candidates, held_out_aesthetics, items_of, label_index, load_scores, \
    load_vectors, write_json, zscore
from evaluate import related_neighbours
from image_graph import L_GRID

K = 10
SETS = ("commons_val", "commons_test", "arena_test")
C = candidates()
POS = {a: j for j, a in enumerate(C)}


def rr(S, labels):
    order = np.argsort(-S, axis=1, kind="stable")
    return np.array([1 / (1 + np.nonzero(np.isin(o, l))[0][0]) for o, l in zip(order, labels)])


def get(method, s, items, seed=None):
    ids, S = load_scores(method, s, seed)
    ix = {i: k for k, i in enumerate(ids)}
    return S[[ix[it["id"]] for it in items]].astype(float)


def floor(L, covered):
    """Uncovered aesthetics just below the row's lowest classifier score."""
    out = L.copy()
    out[:, ~covered] = L[:, covered].min(1, keepdims=True) - 1
    return out


def propagate(L, covered, relatives):
    out = floor(L, covered)
    for j, rel in relatives.items():
        if rel:
            out[:, j] = L[:, rel].mean(1)
    return out


def fused(clip, cls):
    lam = max(L_GRID, key=lambda l: (rr((1 - l) * zscore(clip["commons_val"]) + l * zscore(cls["commons_val"]),
                                        LAB["commons_val"]).mean(), -l))
    return {s: (1 - lam) * zscore(clip[s]) + lam * zscore(cls[s]) for s in SETS}, lam


ITEMS = {s: items_of(s) for s in SETS}
LAB = {s: label_index(v) for s, v in ITEMS.items()}
TRAINED = {a for it in items_of("commons_train") for a in it["labels"]}
HELD = held_out_aesthetics()
SUBSETS = {"commons_test": {"all": None, "held_out": lambda a: a in HELD},
           "arena_test": {"all": None, "unseen in Commons training": lambda a: a not in TRAINED}}


def subset_rr(S, s, keep):
    if keep is None:
        return rr(S, LAB[s])
    rows = [(k, np.array([POS[a] for a in it["labels"] if keep(a)])) for k, it in enumerate(ITEMS[s])]
    rows = [(k, l) for k, l in rows if len(l)]
    return rr(S[[k for k, _ in rows]], [l for _, l in rows])


def main():
    clip = {s: get("clip_prompts", s, ITEMS[s]) for s in SETS}
    L = {s: get("linear", s, ITEMS[s]) for s in SETS}
    covered = L["commons_val"][0] > -1e8
    trained = np.nonzero(covered)[0]
    rel = related_neighbours()
    by_relations = {j: [k for k in rel.get(j, ()) if covered[k]] for j in range(len(C)) if not covered[j]}
    variants = {"CLIP prompts + linear (no propagation)": [{s: floor(L[s], covered) for s in SETS}],
                "CLIP prompts + linear, propagated through graph relations":
                    [{s: propagate(L[s], covered, by_relations) for s in SETS}]}
    runs = []
    for seed in (1, 2, 3):
        A = aesthetic_matrix(load_vectors(seed))
        sim = A @ A[trained].T
        near = {j: list(trained[np.argsort(-sim[j], kind="stable")[:K]]) for j in range(len(C)) if not covered[j]}
        runs.append({s: propagate(L[s], covered, near) for s in SETS})
    variants["CLIP prompts + linear, propagated through RDF2Vec neighbours"] = runs
    out, per_item = {}, {}
    for name, cls_runs in variants.items():
        res = []
        for cls in cls_runs:
            F, lam = fused(clip, cls)
            res.append(({(s, sub): subset_rr(F[s], s, keep) for s, subs in SUBSETS.items() for sub, keep in subs.items()},
                        lam))
        per_item[name] = {k: np.mean([r[k] for r, _ in res], 0) for k in res[0][0]}
        out[name] = {"weight_on_classifier": sorted({float(l) for _, l in res}),
                     **{f"{s} | {sub}": round(float(v.mean()), 4) for (s, sub), v in per_item[name].items()}}
    base = per_item["CLIP prompts + linear (no propagation)"]
    rng = np.random.default_rng(0)
    for name in list(out)[1:]:
        for k, v in per_item[name].items():
            d = v - base[k]
            boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            out[name][f"gain over no propagation | {k[0]} | {k[1]}"] = [round(float(d.mean()), 4),
                                                                       round(float(np.percentile(boot, 2.5)), 4),
                                                                       round(float(np.percentile(boot, 97.5)), 4)]
    out["trained relatives"] = {"aesthetics without a classifier": int((~covered).sum()),
                                "with a trained graph relative": sum(1 for v in by_relations.values() if v),
                                "mean trained relatives": round(float(np.mean([len(v) for v in by_relations.values() if v])), 1)}
    write_json(os.path.join(RESULTS, "graph_propagation.json"), out)
    for name, r in out.items():
        print(name)
        for k, v in r.items():
            print(f"   {k}: {v}")


if __name__ == "__main__":
    main()
