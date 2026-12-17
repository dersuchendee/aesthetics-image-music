"""Graph ablation of M4 (decided 11 December 2026): the graph enters M4 in three places; each is replaced by its
graph-free counterpart or removed, with every combination weight chosen again on validation (L_GRID, as M3 and M4):

  graph smoothing     CLIP + graph smoothing -> CLIP prompts
  graph target        M2 (projection into RDF2Vec) -> the image text-target projection, inside M3
  motif matching      M1 (colours and motifs through graph vectors) removed: no graph-free counterpart
  no graph at all     CLIP prompts + text projection

Mean of the 3 seeds; per-image reciprocal ranks, the difference to M4 with a 95% paired bootstrap interval over
images (2,000 resamples). Commons test, Are.na test, and the Are.na aesthetics unseen in Commons training ->
results/graph_ablation_M4.json.

Usage: ../.venv/bin/python graph_ablation.py
"""
import os

import numpy as np

from common import RESULTS, candidates, items_of, label_index, load_scores, write_json, zscore
from image_graph import L_GRID

pos = {a: j for j, a in enumerate(candidates())}
seen = {a for it in items_of("commons_train") for a in it["labels"]}
SEEDED = {"clip_graph", "M3", "M2", "M1"}
SETS = {s: items_of(s) for s in ("commons_val", "commons_test", "arena_test")}
LAB = {s: label_index(v) for s, v in SETS.items()}
UNSEEN = [(k, np.array([pos[a] for a in it["labels"] if a not in seen])) for k, it in enumerate(SETS["arena_test"])]
UNSEEN = [(k, l) for k, l in UNSEEN if len(l)]


def rr(S, labels):
    order = np.argsort(-S, axis=1, kind="stable")
    return np.array([1 / (1 + np.nonzero(np.isin(o, l))[0][0]) for o, l in zip(order, labels)])


def get(m, s, seed):
    ids, S = load_scores(m, s, seed if m in SEEDED else None)
    ix = {i: k for k, i in enumerate(ids)}
    return S[[ix[it["id"]] for it in SETS[s]]].astype(float)


def fuse(a, b, seed):
    """(1 - l) z(a) + l z(b), l by validation MRR; a and b: method names or (fused dict)."""
    A = {s: a[s] if isinstance(a, dict) else get(a, s, seed) for s in SETS}
    B = {s: b[s] if isinstance(b, dict) else get(b, s, seed) for s in SETS}
    f = lambda s, l: (1 - l) * zscore(A[s]) + l * zscore(B[s])
    lam = max(L_GRID, key=lambda l: (rr(f("commons_val", l), LAB["commons_val"]).mean(), -l))
    return {s: f(s, lam) for s in SETS}


def single(m, seed):
    return {s: get(m, s, seed) for s in SETS}


VARIANTS = {
    "M4 (full)": lambda s: fuse("clip_graph", fuse("M1", "M2", s), s),
    "- graph smoothing (CLIP prompts)": lambda s: fuse("clip_prompts", fuse("M1", "M2", s), s),
    "- graph target (text projection in M3)": lambda s: fuse("clip_graph", fuse("M1", "image_text_projection", s), s),
    "- colour/motif matching (no M1)": lambda s: fuse("clip_graph", single("M2", s), s),
    "graph only in motif matching": lambda s: fuse("clip_prompts", fuse("M1", "image_text_projection", s), s),
    "no graph at all (CLIP prompts + text projection)": lambda s: fuse("clip_prompts", single("image_text_projection", s), s),
}
res = {}
for name, make in VARIANTS.items():
    runs = [make(seed) for seed in (1, 2, 3)]
    res[name] = {"commons": np.mean([rr(r["commons_test"], LAB["commons_test"]) for r in runs], 0),
                 "arena": np.mean([rr(r["arena_test"], LAB["arena_test"]) for r in runs], 0),
                 "unseen": np.mean([rr(r["arena_test"][[k for k, _ in UNSEEN]], [l for _, l in UNSEEN]) for r in runs], 0)}
rng = np.random.default_rng(0)


def diff_ci(a, b):
    d = a - b
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return [round(float(d.mean()), 4), round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)]


full = res["M4 (full)"]
out = {name: {"commons_test": round(float(r["commons"].mean()), 4), "arena_test": round(float(r["arena"].mean()), 4),
              "arena_unseen": round(float(r["unseen"].mean()), 4),
              **({} if name == "M4 (full)" else {"m4_minus_this_commons": diff_ci(full["commons"], r["commons"]),
                                                 "m4_minus_this_arena": diff_ci(full["arena"], r["arena"])})}
       for name, r in res.items()}
write_json(os.path.join(RESULTS, "graph_ablation_M4.json"), out)
for name, r in out.items():
    print(f"{name:50s} {r['commons_test']:.3f} {r['arena_test']:.3f} {r['arena_unseen']:.3f}",
          r.get("m4_minus_this_commons", ""), r.get("m4_minus_this_arena", ""))
