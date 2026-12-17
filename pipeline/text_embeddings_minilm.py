"""A non-CLIP text target (diagnostic, 11 December 2026): the same aesthetic texts as text_embeddings.py (the text CLIP
encoded, features/aesthetic_text.csv, column text_used) encoded with all-MiniLM-L6-v2 (sentence-transformers,
Apache-2.0, local), mean pooling and unit length, as the model is meant to be used -> features/aesthetic_text_minilm.npy
in candidate order.

Why: the image text-target projection maps CLIP image vectors into CLIP's own text space, which CLIP was trained to
align with images; the graph target has no such head start. With a text encoder unrelated to CLIP, the graph and text
targets compete on equal terms for images, as they already do for songs.

Usage: ../.venv/bin/python text_embeddings_minilm.py
"""
import csv
import os

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from common import FEATURES, candidates

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    with open(os.path.join(FEATURES, "aesthetic_text.csv"), encoding="utf-8") as f:
        text = {r["aesthetic"]: r["text_used"] for r in csv.DictReader(f)}
    texts = [text[a] for a in candidates()]
    tok, model = AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL).eval()
    out = []
    with torch.no_grad():
        for k in range(0, len(texts), 64):
            batch = tok(texts[k:k + 64], padding=True, truncation=True, max_length=256, return_tensors="pt")
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            v = (hidden * mask).sum(1) / mask.sum(1)
            out.append(torch.nn.functional.normalize(v, dim=1).numpy())
    E = np.concatenate(out).astype(np.float32)
    np.save(os.path.join(FEATURES, "aesthetic_text_minilm.npy"), E)
    print(f"{E.shape[0]} aesthetics x {E.shape[1]} -> {os.path.join(FEATURES, 'aesthetic_text_minilm.npy')}")


if __name__ == "__main__":
    main()
