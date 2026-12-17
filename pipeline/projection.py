"""Linear projections (plan section 4): an item's features -> a frozen target space; aesthetics ranked by cosine.

  images rdf2vec  M2                     CLIP image vector -> RDF2Vec space of a seed
  images text     image_text_projection  CLIP image vector -> aesthetic text-embedding space (reference baseline)
  songs  rdf2vec  S2                     AcousticBrainz descriptors -> RDF2Vec space of a seed
  songs  text     S1                     AcousticBrainz descriptors -> aesthetic text-embedding space
  images|songs rdf2vec_aesthetics_only   M2_aesthetics_only, S2_aesthetics_only: the RDF2Vec ablation, with the
                                         vectors of walks only from aesthetics (common.VECTORS_AESTHETICS_ONLY)

Ridge regression (decided 3 December 2026, as in the original notebook). The target of a training item is the mean
of its labels' unit vectors; the ridge strength is chosen from ALPHAS by MRR on the validation set. Inputs:
CLIP vectors as they are (unit length); descriptors standardised on the training songs. Graph and text
targets get exactly the same procedure (matched comparison). Saves the scores of the validation and test sets
(and Are.na for images) and the projected vectors (features/projected/), which the shared-space retrieval uses.

Usage: ../.venv/bin/python projection.py images|songs rdf2vec|rdf2vec_aesthetics_only|text [SEED]
"""
import os
import sys

import numpy as np
from sklearn.linear_model import Ridge

from common import (FEATURES, RESULTS, VECTORS, VECTORS_AESTHETICS_ONLY, aesthetic_matrix, arena_ready, items_of,
                    label_index, load_vectors, mrr, save_scores, unit, write_json)
from features import Descriptors, clip_vectors

ALPHAS = (1e-3, 1e-2, 0.1, 1, 10, 100, 1e3, 1e4, 1e5)
METHOD = {("images", "rdf2vec"): "M2", ("images", "text"): "image_text_projection",
          ("songs", "rdf2vec"): "S2", ("songs", "text"): "S1",
          ("images", "rdf2vec_aesthetics_only"): "M2_aesthetics_only", ("songs", "rdf2vec_aesthetics_only"): "S2_aesthetics_only",
          ("images", "minilm"): "image_minilm_projection", ("songs", "minilm"): "S1_minilm"}  # minilm: diagnostic,
# a non-CLIP text target (text_embeddings_minilm.py)


def eval_sets(modality):
    if modality == "songs":
        return ["songs_val", "songs_test"]
    sets = ["commons_val", "commons_test"]
    if arena_ready():
        sets.append("arena_test")
    return sets


def main():
    modality, target = sys.argv[1], sys.argv[2]
    seed = int(sys.argv[3]) if target.startswith("rdf2vec") else None
    method = METHOD[(modality, target)]
    folder = VECTORS_AESTHETICS_ONLY if target == "rdf2vec_aesthetics_only" else VECTORS
    T = aesthetic_matrix(load_vectors(seed, folder)) if target.startswith("rdf2vec") else \
        unit(np.load(os.path.join(FEATURES, "aesthetic_text_minilm.npy" if target == "minilm" else "aesthetic_text.npy")))

    prefix = "songs" if modality == "songs" else "commons"
    train = items_of(f"{prefix}_train")
    if modality == "songs":
        encode = Descriptors(train)
    else:
        encode = clip_vectors
    X = encode(train)
    Y = unit(np.stack([T[p].mean(0) for p in label_index(train)]))
    val = items_of(f"{prefix}_val")
    Xv, pos_v = encode(val), label_index(val)

    tried = {}
    for a in ALPHAS:
        model = Ridge(alpha=a).fit(X, Y)
        tried[a] = mrr(unit(model.predict(Xv)) @ T.T, pos_v)
    alpha = max(ALPHAS, key=lambda a: (tried[a], -a))
    model = Ridge(alpha=alpha).fit(X, Y)

    os.makedirs(os.path.join(FEATURES, "projected"), exist_ok=True)
    for s in eval_sets(modality):
        items = items_of(s)
        P = unit(model.predict(encode(items)))
        save_scores(method, s, items, P @ T.T, seed)
        np.savez(os.path.join(FEATURES, "projected", f"{method}__{s}" + (f"__seed{seed}" if seed else "") + ".npz"),
                 items=np.array([it["id"] for it in items]), vectors=P.astype(np.float32))
    write_json(os.path.join(RESULTS, f"selection_{method}" + (f"_seed{seed}" if seed else "") + ".json"),
               {"method": method, "training_items": len(train), "validation_items": len(val),
                "alpha": alpha, "validation_mrr_by_alpha": {str(a): round(v, 4) for a, v in tried.items()}})
    print(f"{method}{' seed ' + str(seed) if seed else ''}: alpha {alpha}, validation MRR {tried[alpha]:.3f}")


if __name__ == "__main__":
    main()
