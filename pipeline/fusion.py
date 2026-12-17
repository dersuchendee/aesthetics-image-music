"""CLIP + graph fusion for images (plan section 4; added 10 December 2026).

  M4  (1 - l) z(clip_graph) + l z(M3), scores z-normalised per image; l from L_GRID by validation MRR.
      clip_graph brings CLIP's zero-shot knowledge of what aesthetics look like, also for aesthetics without
      training images; M3 brings the graph projection and the detected motifs. Not calibrated: a calibration for
      aesthetics without training images was tested and not adopted (10 December 2026).

Needs image_graph.py SEED and baselines.py images SEED first.

Usage: ../.venv/bin/python fusion.py SEED
"""
import os
import sys

from common import RESULTS, arena_ready, items_of, label_index, mrr, save_scores, write_json, zscore
from image_graph import L_GRID, aligned


def fuse(clip, graph, lam):
    return (1 - lam) * zscore(clip) + lam * zscore(graph)


def main():
    seed = int(sys.argv[1])
    sets = ["commons_val", "commons_test"] + (["arena_test"] if arena_ready() else [])
    parts = {}
    for s in sets:
        items = items_of(s)
        parts[s] = (items, aligned("clip_graph", s, items, seed), aligned("M3", s, items, seed))
    items, C, G = parts["commons_val"]
    pos = label_index(items)
    l_scores = {lam: mrr(fuse(C, G, lam), pos) for lam in L_GRID}
    lam = max(L_GRID, key=lambda x: (l_scores[x], -x))
    for s, (items, C, G) in parts.items():
        save_scores("M4", s, items, fuse(C, G, lam), seed)
    write_json(os.path.join(RESULTS, f"selection_M4_seed{seed}.json"), {"M3_weight": lam, "validation_mrr": l_scores})
    print(f"seed {seed}: M4 weight on M3 {lam} (validation MRR {l_scores[lam]:.3f})")


if __name__ == "__main__":
    main()
