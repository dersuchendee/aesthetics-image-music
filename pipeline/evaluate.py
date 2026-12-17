"""Aesthetic prediction metrics (plan section 6.1) for every score file -> results/prediction_metrics.csv,
results/per_aesthetic.csv.

Per item, with the item's recorded labels (candidates only) as the relevant aesthetics:
  hits@1, hits@5, hits@10   at least one label in the top k
  recall@5, recall@10       share of the item's labels in the top k
  mrr                       reciprocal rank of the first label
Subgenre-aware, secondary (plan addition, 3 December 2026): a direct parent or subgenre of a label
(vibe:hasSubgenre) counts as partly correct:
  hits@1_sub, hits@5_sub, hits@10_sub, mrr_sub   it counts as a hit
  ndcg@10_sub               gain 1 for a label, 0.5 for a direct parent or subgenre
Related, a second relaxed level (decided 11 December 2026; defined by the graph itself, so the graph methods may gain
more): an aesthetic one hop from a label through any aesthetic-to-aesthetic relation of the experimental graph
(vibe:relatedTo, follows, precedes, overlapsWith, hasSubgenre) counts the same way:
  hits@1_rel, hits@10_rel, mrr_rel, ndcg@10_rel

Subsets, by the training labels of the modality (Commons training for images, Are.na included):
  all
  seen      only labels seen in training count; items with at least one
  unseen    only labels not seen in training count; items with at least one (Are.na: unrepresented in Commons)
  held_out  only the 15 held-out aesthetics count; items with at least one

Same items (plan 6.1: methods are compared on the same eligible items): where LLM scores exist (llm_*, which
cover only the items the content filter let through and the model answered), every method is also scored on the
items all LLMs answered, as the subsets "<subset> (llm items)".

Not chosen by Gemini: Gemini picked many of the Commons images (data/pool/gemini_selection.csv), which favours an
LLM baseline on them; for Commons sets every method is also scored on the images Gemini did not pick, as the
subsets "<subset> (not chosen by Gemini)".

Methods with a seed: the mean over seeds and the spread (standard deviation) across seeds. 95% intervals:
bootstrap over items (BOOT resamples) of the per-item values averaged over seeds.
Per aesthetic: the reciprocal rank of that aesthetic for each item carrying it, averaged; the mean over
aesthetics with at least MIN_ITEMS items is reported too (plan: most aesthetics have few test items).

Usage: ../.venv/bin/python evaluate.py
"""
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np
from rdflib import Graph, URIRef

from common import (DATA, FEATURES, KG, R, RESULTS, SCORES, VIBE, candidates, held_out_aesthetics, items_of,
                    write_json)

BOOT, MIN_ITEMS = 1000, 3
METRICS = ("hits@1", "hits@5", "hits@10", "recall@5", "recall@10", "mrr", "hits@1_sub", "hits@5_sub", "hits@10_sub",
           "mrr_sub", "ndcg@10_sub", "hits@1_rel", "hits@10_rel", "mrr_rel", "ndcg@10_rel")
TRAINING = {"commons": "commons_train", "arena": "commons_train", "songs": "songs_train"}


def subgenre_neighbours():
    """{candidate position: positions of its direct parents and subgenres}, cached in features/subgenres.csv."""
    path = os.path.join(FEATURES, "subgenres.csv")
    if not os.path.exists(path):
        g = Graph()
        g.parse(KG, format="turtle")
        pairs = sorted((str(p)[len(R + "aesthetic/"):], str(c)[len(R + "aesthetic/"):])
                       for p, c in g.subject_objects(URIRef(VIBE + "hasSubgenre")))
        os.makedirs(FEATURES, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["parent", "subgenre"])
            w.writerows(pairs)
    pos = {a: i for i, a in enumerate(candidates())}
    out = defaultdict(set)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["parent"] in pos and r["subgenre"] in pos:
                out[pos[r["parent"]]].add(pos[r["subgenre"]])
                out[pos[r["subgenre"]]].add(pos[r["parent"]])
    return out


def related_neighbours():
    """{candidate position: positions one hop away through any aesthetic-to-aesthetic relation}, cached in
    features/related_aesthetics.csv."""
    path = os.path.join(FEATURES, "related_aesthetics.csv")
    pre = R + "aesthetic/"
    if not os.path.exists(path):
        g = Graph()
        g.parse(KG, format="turtle")
        pairs = sorted({(str(a)[len(pre):], str(p).rsplit("/", 1)[-1].rsplit("#", 1)[-1], str(b)[len(pre):])
                        for a, p, b in g if str(a).startswith(pre) and str(b).startswith(pre) and a != b})
        os.makedirs(FEATURES, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["a", "relation", "b"])
            w.writerows(pairs)
    pos = {a: i for i, a in enumerate(candidates())}
    out = defaultdict(set)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["a"] in pos and r["b"] in pos:
                out[pos[r["a"]]].add(pos[r["b"]])
                out[pos[r["b"]]].add(pos[r["a"]])
    return out


def relaxed(order, rank, lab, near):
    """hits@1, hits@10, mrr and ndcg@10 when the aesthetics in `near` count too (nDCG gain 0.5)."""
    r = np.sort(rank[list(lab | near)])
    gain = np.zeros(len(order))
    gain[list(near)] = 0.5
    gain[list(lab)] = 1.0
    disc = 1 / np.log2(np.arange(2, 12))
    ndcg = float((gain[order[:10]] * disc).sum()) / float((np.sort(gain)[::-1][:10] * disc).sum())
    return float(r[0] <= 1), float(r[0] <= 10), 1.0 / r[0], ndcg


def ranks(scores):
    """Rank of every candidate (1 = best); ties broken by candidate order, as in common.first_ranks."""
    order = np.argsort(-scores, kind="stable")
    rank = np.empty(len(order), dtype=int)
    rank[order] = np.arange(1, len(order) + 1)
    return order, rank


def item_metrics(scores, labels, neighbours):
    """All per-item metrics for one score row and the item's label positions; neighbours = (subgenre, related)."""
    neighbours, related = neighbours
    order, rank = ranks(scores)
    lab = set(int(j) for j in labels)
    r = np.sort(rank[list(lab)])
    near = set().union(*(neighbours.get(j, set()) for j in lab)) - lab
    r_sub = np.sort(rank[list(lab | near)])
    gain = np.zeros(len(order))
    gain[list(near)] = 0.5
    gain[list(lab)] = 1.0
    disc = 1 / np.log2(np.arange(2, 12))
    dcg = float((gain[order[:10]] * disc).sum())
    ideal = float((np.sort(gain)[::-1][:10] * disc).sum())
    return {"hits@1": float(r[0] <= 1), "hits@5": float(r[0] <= 5), "hits@10": float(r[0] <= 10),
            "recall@5": float((r <= 5).mean()), "recall@10": float((r <= 10).mean()), "mrr": 1.0 / r[0],
            "hits@1_sub": float(r_sub[0] <= 1), "hits@5_sub": float(r_sub[0] <= 5), "hits@10_sub": float(r_sub[0] <= 10),
            "mrr_sub": 1.0 / r_sub[0], "ndcg@10_sub": dcg / ideal,
            **dict(zip(("hits@1_rel", "hits@10_rel", "mrr_rel", "ndcg@10_rel"),
                       relaxed(order, rank, lab, set().union(*(related.get(j, set()) for j in lab)) - lab)))}


def subsets(items, item_set):
    """{subset: (row positions, label positions per row)}"""
    pos = {a: i for i, a in enumerate(candidates())}
    seen = {a for it in items_of(TRAINING[item_set.split("_")[0]]) for a in it["labels"]}
    held = held_out_aesthetics()
    out = {}
    for name, keep in (("all", lambda a: True), ("seen", lambda a: a in seen), ("unseen", lambda a: a not in seen),
                       ("held_out", lambda a: a in held)):
        rows, labels = [], []
        for k, it in enumerate(items):
            lab = [pos[a] for a in it["labels"] if keep(a)]
            if lab:
                rows.append(k)
                labels.append(np.array(lab))
        out[name] = (rows, labels)
    return out


def score_files():
    """{(method, item set): {seed or None: path}}"""
    out = defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(SCORES, "*.npz"))):
        m = re.match(r"(.+?)__(.+?)(?:__seed(\d+))?\.npz$", os.path.basename(path))
        out[(m.group(1), m.group(2))][int(m.group(3)) if m.group(3) else None] = path
    return out


def llm_items_by_set(files):
    """{item set: ids answered by every LLM method}"""
    out = {}
    for (method, item_set), by_seed in files.items():
        if method.startswith("llm_"):
            ids = {str(i) for path in by_seed.values() for i in np.load(path)["items"]}
            out[item_set] = out[item_set] & ids if item_set in out else ids
    return out


def summary_rows(method, item_set, subset, keep, per_seed, neighbours, rng, not_covered):
    values = {}
    for seed, S in per_seed.items():
        per_item = [item_metrics(S[k], lab, neighbours) for k, lab in keep]
        values[seed] = {m: np.array([d[m] for d in per_item]) for m in METRICS}
    rows = []
    for m in METRICS:
        means = [values[s][m].mean() for s in values]
        avg = np.mean([values[s][m] for s in values], axis=0)
        boot = [avg[rng.integers(0, len(avg), len(avg))].mean() for _ in range(BOOT)]
        rows.append({"method": method, "set": item_set, "subset": subset, "metric": m,
                     "mean": round(float(np.mean(means)), 4),
                     "sd_over_seeds": round(float(np.std(means)), 4) if len(means) > 1 else "",
                     "ci_low": round(float(np.percentile(boot, 2.5)), 4),
                     "ci_high": round(float(np.percentile(boot, 97.5)), 4),
                     "items": len(keep), "seeds": len(values), "not_covered": not_covered})
    return rows


def main():
    neighbours = (subgenre_neighbours(), related_neighbours())
    cand = candidates()
    rng = np.random.default_rng(0)
    rows, per_aes = [], []
    files = score_files()
    llm_ids = llm_items_by_set(files)
    with open(os.path.join(DATA, "pool", "gemini_selection.csv"), encoding="utf-8") as f:
        gemini_ids = {r["image_id"] for r in csv.DictReader(f)}
    for (method, item_set), by_seed in sorted(files.items()):
        if item_set.endswith("_train"):
            continue
        items = items_of(item_set)
        index = {it["id"]: k for k, it in enumerate(items)}
        per_seed = {}
        for seed, path in by_seed.items():
            d = np.load(path)
            S = np.full((len(items), len(cand)), np.nan)
            for i, row in zip(d["items"], d["scores"]):
                if i in index:
                    S[index[i]] = row
            per_seed[seed] = S
        covered = ~np.isnan(next(iter(per_seed.values()))).any(1)
        not_covered = int((~covered).sum())
        for subset, (rws, labels) in subsets(items, item_set).items():
            keep = [(k, lab) for k, lab in zip(rws, labels) if covered[k]]
            if keep:
                rows += summary_rows(method, item_set, subset, keep, per_seed, neighbours, rng, not_covered)
            same = [(k, lab) for k, lab in keep if items[k]["id"] in llm_ids.get(item_set, ())]
            if same:
                rows += summary_rows(method, item_set, f"{subset} (llm items)", same, per_seed, neighbours, rng,
                                     not_covered)
            own = [(k, lab) for k, lab in keep if item_set.startswith("commons") and items[k]["id"] not in gemini_ids]
            if own:
                rows += summary_rows(method, item_set, f"{subset} (not chosen by Gemini)", own, per_seed, neighbours,
                                     rng, not_covered)
        # per aesthetic (all labels), averaged over seeds
        rr = defaultdict(list)
        for k, it in enumerate(items):
            if not covered[k]:
                continue
            seed_ranks = [ranks(S[k])[1] for S in per_seed.values()]
            for a in it["labels"]:
                j = cand.index(a)
                rr[a].append(np.mean([1.0 / r[j] for r in seed_ranks]))
        for a, v in sorted(rr.items()):
            per_aes.append({"method": method, "set": item_set, "aesthetic": a, "items": len(v),
                            "mrr": round(float(np.mean(v)), 4)})
        enough = [np.mean(v) for v in rr.values() if len(v) >= MIN_ITEMS]
        rows.append({"method": method, "set": item_set, "subset": f"aesthetics with {MIN_ITEMS}+ items",
                     "metric": "mean per-aesthetic mrr", "mean": round(float(np.mean(enough)), 4) if enough else "",
                     "sd_over_seeds": "", "ci_low": "", "ci_high": "", "items": len(enough), "seeds": len(per_seed),
                     "not_covered": int((~covered).sum())})
    os.makedirs(RESULTS, exist_ok=True)
    for name, data in (("prediction_metrics.csv", rows), ("per_aesthetic.csv", per_aes)):
        with open(os.path.join(RESULTS, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    summary = {f"{r['method']} | {r['set']} | {r['subset']}": r["mean"] for r in rows if r["metric"] == "mrr"}
    write_json(os.path.join(RESULTS, "prediction_mrr_summary.json"), summary)
    print(f"{len(rows)} metric rows; MRR: " + "; ".join(f"{k} {v}" for k, v in summary.items() if "| all" in k))


if __name__ == "__main__":
    main()
