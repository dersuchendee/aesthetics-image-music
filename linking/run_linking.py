"""Image-to-aesthetic linking on the licensed Commons pool.

Methods (candidates = all 1,031 aesthetics; several valid labels per image):
  prior   label frequency in the training folds (sanity baseline)
  A       CLIP zero-shot, prompt "a photo of the {label} aesthetic"
  B       CLIP zero-shot, prompt "{label} aesthetic. {first sentence of the Wiki definition}"
  A+G/B+G CLIP scores smoothed over the Wiki-graph kNN (RDF2Vec seed ensemble):
          z' = z + alpha * z W^T, alpha chosen on training folds only

Leakage control: near-duplicate images (pHash) are merged into one item with
the union of labels; 5-fold cross-validation grouped by Commons uploader, so one
uploader's images are never in both the tuning and the test folds.

Usage: ../.venv/bin/python run_linking.py
"""
import csv
import json
import os
import re

import imagehash
import numpy as np
import open_clip
import torch
from PIL import Image
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDFS, SKOS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CACHE = os.path.join(HERE, "cache")
OUT = os.path.join(HERE, "results")
TTL = os.path.join(ROOT, "data", "kg", "aesthetics-kg.clean.ttl")
MANIFEST = os.path.join(ROOT, "data", "pool", "manifest.csv")
EMB = os.path.join(ROOT, "graph", "embeddings")
MODEL, PRETRAINED = "ViT-B-32", "laion2b_s34b_b79k"
PHASH_MAX_DIST = 6
KNN = 10
ALPHAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
FOLDS = 5
BOOT = 1000
RNG = np.random.default_rng(0)


def en(g, s, p):
    vals = [o for o in g.objects(s, p) if isinstance(o, Literal)]
    vals.sort(key=lambda o: (o.language not in ("en", None), str(o)))
    return str(vals[0]) if vals else None


def first_sentence(text):
    for sent in re.split(r"(?<=[.!?])\s+", (text or "").strip()):
        if sent and not sent.lower().startswith("not to be confused"):
            return sent
    return ""


def texts_for(entities):
    g = Graph()
    g.parse(TTL, format="turtle")
    labels, defs = [], []
    for e in entities:
        s = URIRef(e)
        labels.append(en(g, s, SKOS.prefLabel) or en(g, s, RDFS.label) or e.rsplit("/", 1)[-1])
        defs.append(first_sentence(en(g, s, SKOS.definition)))
    prompts_a = [f"a photo of the {l} aesthetic" for l in labels]
    prompts_b = [f"{l} aesthetic. {d}".strip() for l, d in zip(labels, defs)]
    return labels, prompts_a, prompts_b


def load_items(entity_pos):
    # AI-generated files (Commons restriction "ai") are licensed but not evidence of human use
    rows = [r for r in csv.DictReader(open(MANIFEST))
            if r.get("thumb_sha256") and os.path.exists(os.path.join(ROOT, r["local_path"]))
            and "ai" not in (r.get("restrictions") or "").split("|")]
    hashes = [imagehash.phash(Image.open(os.path.join(ROOT, r["local_path"])).convert("RGB")) for r in rows]
    bits = np.array([h.hash.flatten() for h in hashes], dtype=bool)
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(rows)):
        d = (bits[i + 1:] != bits[i]).sum(1)
        for j in np.nonzero(d <= PHASH_MAX_DIST)[0] + i + 1:
            parent[find(j)] = find(i)
    clusters = {}
    for i in range(len(rows)):
        clusters.setdefault(find(i), []).append(i)
    items = []
    for members in clusters.values():
        rep = rows[members[0]]
        labels = sorted({entity_pos[l] for m in members for l in rows[m]["labels"].split("|") if l in entity_pos})
        if labels:
            items.append({"image_id": rep["image_id"], "path": os.path.join(ROOT, rep["local_path"]),
                          "uploader": rep["uploader"], "labels": labels, "n_merged": len(members),
                          "uploaders_in_cluster": sorted({rows[m]["uploader"] for m in members})})
    return items, len(rows)


@torch.no_grad()
def encode(items, prompt_sets):
    os.makedirs(CACHE, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED, device=device)
    tokenizer = open_clip.get_tokenizer(MODEL)
    model.eval()
    img_cache = os.path.join(CACHE, "images.npz")
    cached = dict(np.load(img_cache)) if os.path.exists(img_cache) else {}
    todo = [it for it in items if it["image_id"] not in cached]
    for i in range(0, len(todo), 64):
        batch = todo[i:i + 64]
        x = torch.stack([preprocess(Image.open(it["path"]).convert("RGB")) for it in batch]).to(device)
        f = model.encode_image(x)
        f = (f / f.norm(dim=-1, keepdim=True)).cpu().numpy()
        cached.update({it["image_id"]: v for it, v in zip(batch, f)})
    np.savez(img_cache, **cached)
    I = np.stack([cached[it["image_id"]] for it in items])
    T = []
    for prompts in prompt_sets:
        feats = []
        for i in range(0, len(prompts), 256):
            f = model.encode_text(tokenizer(prompts[i:i + 256]).to(device))
            feats.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
        T.append(np.concatenate(feats))
    for name, t in zip("AB", T):
        np.save(os.path.join(CACHE, f"texts_{name}.npy"), t)
    return I, T


def knn_matrix(E, k):
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    S = En @ En.T
    np.fill_diagonal(S, -np.inf)
    W = np.zeros_like(S)
    idx = np.argsort(-S, axis=1)[:, :k]
    rows = np.arange(len(S))[:, None]
    W[rows, idx] = np.clip(S[rows, idx], 0, None)
    return W / np.maximum(W.sum(1, keepdims=True), 1e-12)


def zscore(S):
    return (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)


def metrics(scores, positives):
    """Per-item hits@k, reciprocal rank of the first valid label, average precision."""
    order = np.argsort(-scores, axis=1)
    out = {"hits@1": [], "hits@5": [], "hits@10": [], "mrr": [], "map": []}
    for row, pos in zip(order, positives):
        ranks = np.sort(np.nonzero(np.isin(row, pos))[0]) + 1
        out["hits@1"].append(float(ranks[0] <= 1))
        out["hits@5"].append(float(ranks[0] <= 5))
        out["hits@10"].append(float(ranks[0] <= 10))
        out["mrr"].append(1.0 / ranks[0])
        out["map"].append(float(np.mean(np.arange(1, len(ranks) + 1) / ranks)))
    return {k: np.array(v) for k, v in out.items()}


def grouped_folds(items, k):
    """Assign whole uploaders to folds (greedy by size) so no uploader spans folds."""
    sizes = {}
    for it in items:
        sizes[it["uploader"]] = sizes.get(it["uploader"], 0) + 1
    load, fold_of = [0] * k, {}
    for u, n in sorted(sizes.items(), key=lambda x: -x[1]):
        f = int(np.argmin(load))
        fold_of[u] = f
        load[f] += n
    return np.array([fold_of[it["uploader"]] for it in items])


def ci(x):
    b = [RNG.choice(x, len(x)).mean() for _ in range(BOOT)]
    return [round(float(x.mean()), 4), round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]


def main():
    os.makedirs(OUT, exist_ok=True)
    entities = json.load(open(os.path.join(EMB, "entities.json")))
    entity_pos = {e: i for i, e in enumerate(entities)}
    labels, prompts_a, prompts_b = texts_for(entities)
    items, n_files = load_items(entity_pos)
    positives = [np.array(it["labels"]) for it in items]
    I, (TA, TB) = encode(items, [prompts_a, prompts_b])
    W = knn_matrix(np.load(os.path.join(EMB, "rdf2vec_ensemble.npy")), KNN)
    folds = grouped_folds(items, FOLDS)

    zA, zB = zscore(I @ TA.T), zscore(I @ TB.T)
    per_item = {name: {m: np.zeros(len(items)) for m in ("hits@1", "hits@5", "hits@10", "mrr", "map")}
                for name in ("prior", "A", "B", "A+G", "B+G")}
    chosen = {"A+G": [], "B+G": []}
    for f in range(FOLDS):
        tr, te = folds != f, folds == f
        prior = np.zeros(len(entities))
        for p in (positives[i] for i in np.nonzero(tr)[0]):
            prior[p] += 1
        test_pos = [positives[i] for i in np.nonzero(te)[0]]
        results = {"prior": np.tile(prior + 1e-9 * RNG.random(len(entities)), (te.sum(), 1)),
                   "A": zA[te], "B": zB[te]}
        for name, z in (("A+G", zA), ("B+G", zB)):
            train_pos = [positives[i] for i in np.nonzero(tr)[0]]
            best = max(ALPHAS, key=lambda a: metrics(z[tr] + a * z[tr] @ W.T, train_pos)["mrr"].mean())
            chosen[name].append(best)
            results[name] = z[te] + best * z[te] @ W.T
        for name, s in results.items():
            for m, v in metrics(s, test_pos).items():
                per_item[name][m][te] = v

    summary = {
        "pool": {"files_with_thumbnail": n_files, "items_after_near_duplicate_merge": len(items),
                 "items_merged_from_several_files": sum(it["n_merged"] > 1 for it in items),
                 "uploaders": len({it["uploader"] for it in items}),
                 "aesthetics_with_images": len({l for it in items for l in it["labels"]}),
                 "mean_valid_labels_per_item": round(float(np.mean([len(p) for p in positives])), 2)},
        "clip": f"{MODEL}/{PRETRAINED}", "knn": KNN, "folds": FOLDS,
        "alpha_chosen_per_fold": chosen,
        "metrics_mean_ci95": {name: {m: ci(v) for m, v in ms.items()} for name, ms in per_item.items()},
        "paired_difference_ci95": {
            f"{g} - {b}": {m: ci(per_item[g][m] - per_item[b][m]) for m in ("hits@1", "hits@10", "mrr", "map")}
            for g, b in (("A+G", "A"), ("B+G", "B"), ("B", "A"))},
    }
    json.dump(summary, open(os.path.join(OUT, "linking_summary.json"), "w"), indent=2)
    with open(os.path.join(OUT, "per_item.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "uploader", "fold", "labels"] + [f"{n}_mrr" for n in per_item])
        for i, it in enumerate(items):
            w.writerow([it["image_id"], it["uploader"], folds[i],
                        "|".join(entities[l].rsplit("/", 1)[-1] for l in it["labels"])] +
                       [round(float(per_item[n]["mrr"][i]), 4) for n in per_item])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
