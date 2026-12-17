"""Pair classifiers (plan section 4; suggested in a reviewer's comment on the plan, 1 December 2026): a small neural
network scores the concatenation of an item's features and one aesthetic's vector; aesthetics are ranked by its
score.

  images rdf2vec  M2_pair          CLIP image vector + RDF2Vec vector of a seed
  images text     image_text_pair  CLIP image vector + aesthetic text embedding (graph-free)
  songs  rdf2vec  S2_pair          AcousticBrainz descriptors + RDF2Vec vector of a seed
  songs  text     S1_pair          AcousticBrainz descriptors + aesthetic text embedding (graph-free)

Training pairs: each training item with each of its labels (positive), and NEG negatives per positive, drawn at
random from the aesthetics seen in that modality's training data, excluding the item's own labels and their direct
parents and subgenres. One hidden layer: a linear model on a plain concatenation would rank the aesthetics the same
way for every item. Graph and text versions share the inputs, negatives, architecture and tuning budget: hidden size
and L2 strength from GRID by validation MRR. Inputs as for the projections: CLIP vectors and aesthetic vectors at
unit length, descriptors standardised on the training songs. Saves the scores of the validation and test sets (and
Are.na for images).

Usage: ../.venv/bin/python pair_classifier.py images|songs rdf2vec|text [SEED]
"""
import os
import random
import sys

import numpy as np
from sklearn.neural_network import MLPClassifier

from common import (FEATURES, RESULTS, aesthetic_matrix, arena_ready, items_of, label_index, load_vectors, mrr,
                    save_scores, unit, write_json)
from evaluate import subgenre_neighbours
from features import Descriptors, clip_vectors

NEG = 5
GRID = ((128, 1e-4), (128, 1e-2), (512, 1e-4), (512, 1e-2))  # (hidden units, L2 strength)
METHOD = {("images", "rdf2vec"): "M2_pair", ("images", "text"): "image_text_pair",
          ("songs", "rdf2vec"): "S2_pair", ("songs", "text"): "S1_pair"}


def training_pairs(positions, near, rng):
    """(item, aesthetic) index pairs and their 0/1 labels."""
    seen = sorted({p for pos in positions for p in pos})
    rows, ys = [], []
    for i, pos in enumerate(positions):
        excluded = set(pos).union(*(near.get(p, set()) for p in pos))
        allowed = [a for a in seen if a not in excluded]
        for p in pos:
            rows.append((i, p))
            ys.append(1)
            for a in rng.sample(allowed, min(NEG, len(allowed))):
                rows.append((i, a))
                ys.append(0)
    return np.array(rows), np.array(ys)


def scores(model, X, A):
    """items x candidates: the classifier's probability for every (item, aesthetic) pair. The first layer of a
    concatenation is the item's part plus the aesthetic's part, so each part is computed once (the same numbers as
    model.predict_proba on the concatenated rows, much faster for many items)."""
    (W1, W2), (b1, b2) = model.coefs_, model.intercepts_
    item, aes = X @ W1[:X.shape[1]] + b1, A @ W1[X.shape[1]:]
    out = np.empty((len(X), len(A)), dtype=np.float32)
    for i in range(len(X)):
        z = np.maximum(item[i] + aes, 0) @ W2[:, 0] + b2[0]
        out[i] = 1 / (1 + np.exp(-z))
    return out


def main():
    modality, target = sys.argv[1], sys.argv[2]
    seed = int(sys.argv[3]) if target == "rdf2vec" else None
    method = METHOD[(modality, target)]
    A = aesthetic_matrix(load_vectors(seed)) if target == "rdf2vec" else \
        unit(np.load(os.path.join(FEATURES, "aesthetic_text.npy")))
    prefix = "songs" if modality == "songs" else "commons"
    train = items_of(f"{prefix}_train")
    encode = Descriptors(train) if modality == "songs" else clip_vectors
    X = encode(train)
    idx, y = training_pairs(label_index(train), subgenre_neighbours(), random.Random(f"pairs:{seed or 1}"))
    F = np.hstack([X[idx[:, 0]], A[idx[:, 1]]])
    val = items_of(f"{prefix}_val")
    Xv, pos_v = encode(val), label_index(val)
    tried, models = {}, {}
    for hidden, l2 in GRID:
        model = MLPClassifier(hidden_layer_sizes=(hidden,), alpha=l2, early_stopping=True, max_iter=200,
                              random_state=seed or 1).fit(F, y)
        models[(hidden, l2)], tried[(hidden, l2)] = model, mrr(scores(model, Xv, A), pos_v)
    best = max(GRID, key=lambda g: (tried[g], -g[0], -g[1]))
    sets = [f"{prefix}_val", f"{prefix}_test"] + (["arena_test"] if modality == "images" and arena_ready() else [])
    for s in sets:
        items = items_of(s)
        save_scores(method, s, items, scores(models[best], encode(items), A), seed)
    write_json(os.path.join(RESULTS, f"selection_{method}" + (f"_seed{seed}" if seed else "") + ".json"),
               {"method": method, "training_pairs": len(y), "positives": int(y.sum()), "hidden": best[0], "l2": best[1],
                "validation_mrr": {f"{h} {a}": round(v, 4) for (h, a), v in tried.items()}})
    print(f"{method}{' seed ' + str(seed) if seed else ''}: {len(y)} training pairs; hidden {best[0]}, L2 {best[1]}, "
          f"validation MRR {tried[best]:.3f}")


if __name__ == "__main__":
    main()
