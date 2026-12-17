"""Relation-aware graph embedding, an alternative to RDF2Vec (tried 11 December 2026): ComplEx (Trouillon et al. 2016)
on the same experimental graph as the RDF2Vec run of the pipeline (literals removed, the hand-checked motif matches
added in both directions). ComplEx gives each relation its own complex-valued vector, so "subgenre of", "related to",
"follows" or "has motif" are different operations rather than one notion of closeness along walks.

Training: every triple also as its reciprocal (t, r⁻¹, h); for each, NEG random tails as negatives; logistic loss
with N3 regularisation (Lacroix et al. 2018); Adam. DIM complex dimensions, saved as real and imaginary parts side by
side (2 × DIM = 100 numbers, as RDF2Vec). One untuned setting, not a search. A held-out 1% of the triples gives a raw
link-prediction MRR (tails among all entities) as a check that the model learns.

Output, in the RDF2Vec layout so the pipeline can use it unchanged (PIPELINE_VECTORS): vectors_complex_motif_matches/
seed{S}.npy and seed{S}_entities.json for the aesthetics, colours and motifs, and seed{S}_config.json.

Usage: ../.venv/bin/python kge_complex.py SEED
"""
import json
import os
import random
import sys
import time

import numpy as np
import torch
from rdflib import RDF, Graph, Literal, Namespace, URIRef

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SOURCE = os.path.join(ROOT, "data", "kg", "experimental", "aesthetics-kg.experimental.ttl")
MATCHES = os.path.join(ROOT, "data", "kg", "motif_matches.ttl")
OUT = os.path.join(ROOT, "rdf2vec", "vectors_complex_motif_matches")
DIM, NEG, EPOCHS, BATCH, LR, N3 = 50, 64, int(os.environ.get("KGE_EPOCHS", 100)), 4096, 0.003, 1e-4
VIBE = Namespace("https://w3id.org/vibe-ontology/")


def triples():
    g = Graph()
    g.parse(SOURCE, format="turtle")
    m = Graph()
    m.parse(MATCHES, format="turtle")
    out = {(s, p, o) for s, p, o in g if not isinstance(o, Literal)}
    for s, p, o in m:
        if not isinstance(o, Literal) and s != o:
            out |= {(s, p, o), (o, p, s)}
    kinds = [VIBE.Aesthetic, VIBE.Color, VIBE.Motif]
    keep = [str(x) for k in kinds for x in g.subjects(RDF.type, k) if isinstance(x, URIRef)]
    return sorted(out, key=lambda t: tuple(map(str, t))), keep


def score(E_re, E_im, R_re, R_im, h, r, t_re, t_im):
    """Re(<e_h, w_r, conj(e_t)>) for tails given as embeddings (broadcast over negatives)."""
    hr_re = E_re[h] * R_re[r] - E_im[h] * R_im[r]
    hr_im = E_re[h] * R_im[r] + E_im[h] * R_re[r]
    return (hr_re.unsqueeze(1) * t_re).sum(-1) + (hr_im.unsqueeze(1) * t_im).sum(-1)


def main():
    seed = int(sys.argv[1])
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    t0 = time.time()
    trip, keep = triples()
    ent = {e: i for i, e in enumerate(sorted({str(x) for s, _, o in trip for x in (s, o)}))}
    rel = {r: i for i, r in enumerate(sorted({str(p) for _, p, _ in trip}))}
    n_rel = len(rel)
    T = np.array([(ent[str(s)], rel[str(p)], ent[str(o)]) for s, p, o in trip])
    rng = np.random.default_rng(seed)
    held = rng.random(len(T)) < 0.01
    train = np.concatenate([T[~held], np.stack([T[~held, 2], T[~held, 1] + n_rel, T[~held, 0]], 1)])
    print(f"{len(T):,} triples, {len(ent):,} entities, {n_rel} relations; {len(train):,} training (with reciprocals), "
          f"{held.sum():,} held out", flush=True)
    emb = lambda n: torch.nn.Parameter(torch.randn(n, DIM) * 1e-1)
    E_re, E_im, R_re, R_im = emb(len(ent)), emb(len(ent)), emb(2 * n_rel), emb(2 * n_rel)
    opt = torch.optim.Adam([E_re, E_im, R_re, R_im], lr=LR)
    X = torch.tensor(train)
    for epoch in range(1, EPOCHS + 1):
        perm, total = torch.randperm(len(X)), 0.0
        for k in range(0, len(X), BATCH):
            b = X[perm[k:k + BATCH]]
            h, r, t = b[:, 0], b[:, 1], b[:, 2]
            neg = torch.randint(0, len(ent), (len(b), NEG))
            tails = torch.cat([t.unsqueeze(1), neg], 1)
            s = score(E_re, E_im, R_re, R_im, h, r, E_re[tails], E_im[tails])
            loss = torch.nn.functional.softplus(-s[:, 0]).mean() + torch.nn.functional.softplus(s[:, 1:]).mean()
            reg = sum((x.abs() ** 3).sum() for x in (E_re[h], E_im[h], E_re[t], E_im[t], R_re[r], R_im[r])) / len(b)
            opt.zero_grad()
            (loss + N3 * reg).backward()
            opt.step()
            total += float(loss.detach()) * len(b)
        if epoch % 20 == 0 or epoch == 1:
            print(f"  epoch {epoch}: loss {total / len(X):.4f} ({time.time() - t0:.0f} s)", flush=True)
    with torch.no_grad():
        ranks = []
        for k in range(0, int(held.sum()), 256):
            Hd = torch.tensor(T[held][k:k + 256])
            h, r = Hd[:, 0], Hd[:, 1]
            hr_re = E_re[h] * R_re[r] - E_im[h] * R_im[r]
            hr_im = E_re[h] * R_im[r] + E_im[h] * R_re[r]
            s = hr_re @ E_re.T + hr_im @ E_im.T
            true = s[torch.arange(len(Hd)), Hd[:, 2]]
            ranks.append(1 + (s > true.unsqueeze(1)).sum(1))
        lp_mrr = float((1.0 / torch.cat(ranks).float()).mean())
    print(f"held-out link prediction (raw, tails among all entities): MRR {lp_mrr:.3f}", flush=True)
    V = torch.cat([E_re, E_im], 1).detach().numpy()
    keep = [e for e in keep if e in ent]
    os.makedirs(OUT, exist_ok=True)
    np.save(os.path.join(OUT, f"seed{seed}.npy"), V[[ent[e] for e in keep]].astype(np.float32))
    with open(os.path.join(OUT, f"seed{seed}_entities.json"), "w", encoding="utf-8") as f:
        json.dump(keep, f)
    with open(os.path.join(OUT, f"seed{seed}_config.json"), "w", encoding="utf-8") as f:
        json.dump({"model": "ComplEx", "complex_dim": DIM, "negatives": NEG, "epochs": EPOCHS, "batch": BATCH, "lr": LR,
                   "n3": N3, "seed": seed, "triples": len(T), "entities": len(ent), "relations": n_rel,
                   "heldout_link_prediction_mrr": round(lp_mrr, 4), "saved": len(keep)}, f, indent=1)
    print(f"seed {seed}: {len(keep)} vectors -> {OUT} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
