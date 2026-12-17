"""Reading the cached features for the methods: CLIP vectors, palettes, motifs, AcousticBrainz descriptors."""
import csv
import os
from collections import defaultdict

import numpy as np

from common import AB_FEATURES, FEATURES


def clip_vectors(items):
    """CLIP vectors of image items (Commons or Are.na), in item order; items without one are reported."""
    vec = {}
    for which in ("commons", "arena"):
        path = os.path.join(FEATURES, f"{which}_clip.npz")
        if os.path.exists(path):
            d = np.load(path)
            vec.update(zip(d["ids"], d["vectors"]))
    missing = [it["id"] for it in items if it["id"] not in vec]
    assert not missing, f"{len(missing)} images without CLIP features, e.g. {missing[:3]}"
    return np.stack([vec[it["id"]] for it in items]).astype(np.float64)


def _rows(name):
    out = defaultdict(dict)  # id -> {node: row}; a repeated row (rerun after a crash) counts once
    for which in ("commons", "arena"):
        path = os.path.join(FEATURES, f"{which}_{name}.csv")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    out[r["id"]].setdefault(r["colour" if name == "palettes" else "motif"], r)
    return out


def palettes():
    """{image id: [(colour node, proportion)]}"""
    return {i: [(n, float(r["proportion"])) for n, r in rows.items()] for i, rows in _rows("palettes").items()}


def motifs():
    """{image id: [(motif node, score, source)]}"""
    return {i: [(n, float(r["score"]), r["source"]) for n, r in rows.items()] for i, rows in _rows("motifs").items()}


class Descriptors:
    """AcousticBrainz descriptors (all 2,008); missing values filled with the training median, then
    standardised with the training mean and deviation (plan section 3.2: fitted on training songs only)."""

    def __init__(self, train_items):
        with open(AB_FEATURES, encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            self.names = header[6:]
            self.rows = {r[0]: r[6:] for r in reader}
        X = self._raw(train_items)
        self.median = np.nanmedian(X, axis=0)
        X = np.where(np.isnan(X), self.median, X)
        self.mean, sd = X.mean(0), X.std(0)
        self.sd = np.where(sd == 0, 1, sd)

    def _raw(self, items):
        return np.array([[float(v) if v not in ("", "nan") else np.nan for v in self.rows[it["id"]]] for it in items])

    def __call__(self, items):
        X = self._raw(items)
        X = np.where(np.isnan(X), self.median, X)
        return (X - self.mean) / self.sd

    def raw_row(self, song_id):
        return dict(zip(self.names, self.rows[song_id]))
