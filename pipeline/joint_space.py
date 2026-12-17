"""Learned joint image-song space (graph-free retrieval baseline; suggested 10 December 2026).

A linear projection for each modality into a common space of DIM dimensions: images from their frozen CLIP vector,
songs from their AcousticBrainz descriptors (standardised on the training songs, as for S1/S2). Trained only on
training items that carry at least one aesthetic with both training images and training songs: each step samples
BATCH such aesthetics, one image and one song of each; an image and a song are a positive pair when they share a
recorded aesthetic, every other pair in the batch is a negative (missing labels make some negatives false). Loss:
multi-positive InfoNCE in both directions on the cosine divided by the temperature. Dimension, temperature and weight
decay from GRID by validation retrieval (mean nDCG@10 of validation images against validation songs, both
directions). Saves the projected vectors of the validation and test sets (and Are.na) to
features/projected/joint_space__{set}__seed{S}.npz, which retrieval.py compares by cosine (joint_space).

Usage: ../.venv/bin/python joint_space.py SEED
"""
import os
import random
import sys

import numpy as np
import torch

from common import FEATURES, RESULTS, arena_ready, items_of, unit, write_json
from features import Descriptors, clip_vectors

GRID = [(d, t, wd) for d in (64, 128) for t in (0.05, 0.1) for wd in (1e-4, 1e-3)]
STEPS, BATCH, LR = 1500, 64, 1e-3


def batches(img_by, song_by, shared, rng):
    """BATCH aesthetics, one image and one song of each (indices into the training sets)."""
    aes = rng.sample(shared, min(BATCH, len(shared)))
    return [rng.choice(img_by[a]) for a in aes], [rng.choice(song_by[a]) for a in aes]


def train(Xi, Xs, labels_i, labels_s, img_by, song_by, shared, dim, temp, wd, seed):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    fi, fs = torch.nn.Linear(Xi.shape[1], dim), torch.nn.Linear(Xs.shape[1], dim)
    opt = torch.optim.Adam(list(fi.parameters()) + list(fs.parameters()), lr=LR, weight_decay=wd)
    Ti, Ts = torch.tensor(Xi, dtype=torch.float32), torch.tensor(Xs, dtype=torch.float32)
    for _ in range(STEPS):
        bi, bs = batches(img_by, song_by, shared, rng)
        pos = torch.tensor([[bool(labels_i[i] & labels_s[j]) for j in bs] for i in bi], dtype=torch.float32)
        zi = torch.nn.functional.normalize(fi(Ti[bi]), dim=1)
        zs = torch.nn.functional.normalize(fs(Ts[bs]), dim=1)
        logits = zi @ zs.T / temp
        loss = 0
        for L, P in ((logits, pos), (logits.T, pos.T)):
            log_p = L - torch.logsumexp(L, dim=1, keepdim=True)
            loss = loss - ((log_p * P).sum(1) / P.sum(1).clamp(min=1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return fi, fs


@torch.no_grad()
def project(f, X):
    return unit(f(torch.tensor(X, dtype=torch.float32)).numpy())


def val_ndcg(Pi, Ps, images, songs):
    from retrieval import benchmark
    a, _ = benchmark(Pi, Ps, images, songs)
    b, _ = benchmark(Ps, Pi, songs, images)
    return float(np.mean([x for x in (a["ndcg@10"], b["ndcg@10"]) if x is not None] or [0]))


def main():
    seed = int(sys.argv[1])
    img_train, song_train = items_of("commons_train"), items_of("songs_train")
    shared = sorted({a for it in img_train for a in it["labels"]} & {a for it in song_train for a in it["labels"]})
    keep_i = [i for i, it in enumerate(img_train) if set(it["labels"]) & set(shared)]
    keep_s = [i for i, it in enumerate(song_train) if set(it["labels"]) & set(shared)]
    encode_s = Descriptors(song_train)
    Xi, Xs = clip_vectors(img_train)[keep_i], encode_s(song_train)[keep_s]
    labels_i = [set(img_train[i]["labels"]) for i in keep_i]
    labels_s = [set(song_train[i]["labels"]) for i in keep_s]
    img_by = {a: [k for k, ls in enumerate(labels_i) if a in ls] for a in shared}
    song_by = {a: [k for k, ls in enumerate(labels_s) if a in ls] for a in shared}
    vi, vs = items_of("commons_val"), items_of("songs_val")
    Xvi, Xvs = clip_vectors(vi), encode_s(vs)
    tried, models = {}, {}
    for dim, temp, wd in GRID:
        fi, fs = train(Xi, Xs, labels_i, labels_s, img_by, song_by, shared, dim, temp, wd, seed)
        models[(dim, temp, wd)] = (fi, fs)
        tried[(dim, temp, wd)] = val_ndcg(project(fi, Xvi), project(fs, Xvs), vi, vs)
    best = max(GRID, key=lambda g: (tried[g], -g[0]))
    fi, fs = models[best]
    os.makedirs(os.path.join(FEATURES, "projected"), exist_ok=True)
    out_sets = [("commons_val", fi, clip_vectors), ("commons_test", fi, clip_vectors), ("songs_val", fs, encode_s),
                ("songs_test", fs, encode_s)] + ([("arena_test", fi, clip_vectors)] if arena_ready() else [])
    for s, f, encode in out_sets:
        items = items_of(s)
        np.savez(os.path.join(FEATURES, "projected", f"joint_space__{s}__seed{seed}.npz"),
                 items=np.array([it["id"] for it in items]), vectors=project(f, encode(items)).astype(np.float32))
    write_json(os.path.join(RESULTS, f"selection_joint_space_seed{seed}.json"),
               {"shared_aesthetics": len(shared), "training_images": len(keep_i), "training_songs": len(keep_s),
                "dim": best[0], "temperature": best[1], "weight_decay": best[2],
                "validation_ndcg": {f"{d} {t} {w}": round(v, 4) for (d, t, w), v in tried.items()}})
    print(f"joint space seed {seed}: {len(shared)} shared aesthetics, {len(keep_i)} images, {len(keep_s)} songs; "
          f"dim {best[0]}, temperature {best[1]}, weight decay {best[2]}, validation nDCG@10 {tried[best]:.3f}")


if __name__ == "__main__":
    main()
