"""Reference baselines (plan section 4). The LLM baseline is separate (its model is not chosen yet).

  frequency     every item gets the same ranking: aesthetics by how many training items of the modality carry
                them (ties in candidate order). Images and songs.
  linear        a regularised multi-label linear classifier (one-vs-rest logistic regression) on the same CLIP
                or AcousticBrainz features, one per aesthetic with training items; C from C_GRID by validation
                MRR. It cannot rank aesthetics without training items: they come last. Images and songs.
  clip_prompts  cosine between the CLIP image vector and the CLIP text vector of each aesthetic
                (text_embeddings.py). Images.
  clip_graph    CLIP + graph smoothing, the earlier method (linking/run_linking.py) on the current splits:
                z' = z + alpha z W^T, z the z-normalised clip_prompts scores and W the 10-nearest-neighbour graph of
                the candidates' RDF2Vec vectors (seed SEED); alpha from ALPHAS by validation MRR. Images.

Usage: ../.venv/bin/python baselines.py images SEED | songs
"""
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from common import (FEATURES, RESULTS, aesthetic_matrix, candidates, items_of, label_index, load_vectors, mrr,
                    save_scores, unit, write_json, zscore)
from features import Descriptors, clip_vectors
from projection import eval_sets

C_GRID = (0.01, 0.1, 1.0, 10.0)
ALPHAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
KNN = 10


def knn_matrix(A, k):
    S = A @ A.T
    np.fill_diagonal(S, -np.inf)
    W = np.zeros_like(S)
    idx = np.argsort(-S, axis=1)[:, :k]
    rows = np.arange(len(S))[:, None]
    W[rows, idx] = np.clip(S[rows, idx], 0, None)
    return W / np.maximum(W.sum(1, keepdims=True), 1e-12)


def linear(train, X, sets, encode, val_pos, Xv):
    n = len(candidates())
    pos = label_index(train)
    seen = sorted({j for p in pos for j in p})
    Y = np.zeros((len(train), len(seen)), dtype=int)
    col = {j: k for k, j in enumerate(seen)}
    for i, p in enumerate(pos):
        Y[i, [col[j] for j in p]] = 1
    keep = (Y.sum(0) > 0) & (Y.sum(0) < len(train))   # a class needs positives and negatives
    seen = [j for j, k in zip(seen, keep) if k]
    Y = Y[:, keep]

    def scores(model, Xs):
        S = np.full((len(Xs), n), -1e9)
        S[:, seen] = model.decision_function(Xs)
        return S

    tried, models = {}, {}
    for c in C_GRID:
        models[c] = OneVsRestClassifier(LogisticRegression(C=c, max_iter=2000)).fit(X, Y)
        tried[c] = mrr(scores(models[c], Xv), val_pos)
    best = max(C_GRID, key=lambda c: (tried[c], -c))
    for s in sets:
        items = items_of(s)
        save_scores("linear", s, items, scores(models[best], encode(items)))
    return {"C": best, "validation_mrr": tried, "aesthetics_with_a_classifier": len(seen)}


def main():
    modality = sys.argv[1]
    seed = int(sys.argv[2]) if modality == "images" else None
    prefix = "songs" if modality == "songs" else "commons"
    train, val = items_of(f"{prefix}_train"), items_of(f"{prefix}_val")
    encode = Descriptors(train) if modality == "songs" else clip_vectors
    sets = eval_sets(modality)
    log = {}

    freq = np.zeros(len(candidates()))
    for p in label_index(train):
        freq[p] += 1
    for s in sets:
        items = items_of(s)
        save_scores("frequency", s, items, np.tile(freq, (len(items), 1)))

    X, Xv, val_pos = encode(train), encode(val), label_index(val)
    log["linear"] = linear(train, X, sets, encode, val_pos, Xv)

    if modality == "images":
        T = unit(np.load(os.path.join(FEATURES, "aesthetic_text.npy")))
        W = knn_matrix(aesthetic_matrix(load_vectors(seed)), KNN)
        zv = zscore(Xv @ T.T)
        tried = {a: mrr(zv + a * zv @ W.T, val_pos) for a in ALPHAS}
        alpha = max(ALPHAS, key=lambda a: (tried[a], -a))
        for s in sets:
            items = items_of(s)
            z = zscore(encode(items) @ T.T)
            save_scores("clip_prompts", s, items, z)   # does not use RDF2Vec: the same file for every seed
            save_scores("clip_graph", s, items, z + alpha * z @ W.T, seed)
        log["clip_graph"] = {"alpha": alpha, "validation_mrr": tried}
    write_json(os.path.join(RESULTS, f"selection_baselines_{modality}" + (f"_seed{seed}" if seed else "") + ".json"), log)
    print(f"baselines {modality}{' seed ' + str(seed) if seed else ''}: {log}")


if __name__ == "__main__":
    main()
