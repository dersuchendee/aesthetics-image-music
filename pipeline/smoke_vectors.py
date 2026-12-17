"""STAND-IN RDF2Vec table for the smoke test only: random vectors for the entities the final notebook embeds
(aesthetics, colours, motifs of the experimental graph), in its file format, to PIPELINE_VECTORS/seed1.*.
Results computed with it mean nothing.

Usage: PIPELINE_VECTORS=... ../.venv/bin/python smoke_vectors.py
"""
import json
import os

import numpy as np
from rdflib import RDF, Graph, URIRef

from common import KG, VECTORS, VIBE


def main():
    assert os.environ.get("PIPELINE_VECTORS"), "only for the smoke test: set PIPELINE_VECTORS"
    g = Graph()
    g.parse(KG, format="turtle")
    entities = [str(s) for cls in ("Aesthetic", "Color", "Motif") for s in g.subjects(RDF.type, URIRef(VIBE + cls))]
    os.makedirs(VECTORS, exist_ok=True)
    np.save(os.path.join(VECTORS, "seed1.npy"), np.random.default_rng(1).normal(size=(len(entities), 100)).astype(np.float32))
    with open(os.path.join(VECTORS, "seed1_entities.json"), "w", encoding="utf-8") as f:
        json.dump(entities, f)
    print(f"stand-in vectors for {len(entities)} entities")


if __name__ == "__main__":
    main()
