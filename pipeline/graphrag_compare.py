"""Graph-RAG against text-RAG, the plain LLM and the shortlist method, on the same items (15 December 2026).

For one test set: every method scored on the items all of them answered (graph-RAG and text-RAG leave out the items
whose labels are all sensitive), with paired bootstrap intervals over items for the differences; how often the
shortlist (RAG_K candidates from M4 or S3, seed 1) holds a gold label; and how often the models rank aesthetics from
outside it (overrides), and whether those are right.

Usage: ../.venv/bin/python graphrag_compare.py commons_test [songs_test arena_test]
Writes results/graphrag_comparison.json (one entry per set, others kept).
"""
import json
import os
import sys

import numpy as np

from common import RESULTS, candidates, items_of, load_scores
from evaluate import BOOT, item_metrics, related_neighbours, subgenre_neighbours, subsets
from llm_baseline import SHORTLIST, labels, log_path, shortlists

METRICS = ("mrr", "hits@1", "hits@10")
MODELS = ("gemini", "gemma")
OUT = os.path.join(RESULTS, "graphrag_comparison.json")


def methods(item_set):
    out = {f"{v}_{m}": f"{v}_{m}" for m in MODELS for v in ("graphrag", "textrag", "llm")}
    if item_set.startswith("songs"):
        out.update({f"titled_{m}": f"titled_{m}" for m in MODELS})
    out[SHORTLIST[item_set.split("_")[0]] + " (seed 1)"] = SHORTLIST[item_set.split("_")[0]]
    return out


def score_rows(method, item_set):
    ids, S = load_scores(method, item_set, 1) if method in SHORTLIST.values() else load_scores(method, item_set)
    return {str(i): row for i, row in zip(ids, S)}


def answers(model, variant, item_set):
    with open(log_path(f"{model}_{variant}", item_set), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return {r["id"]: r["matched"] for r in rows if r.get("status") == "ok"}


def bootstrap(diff, rng):
    boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(BOOT)]
    return [round(float(diff.mean()), 4), round(float(np.percentile(boot, 2.5)), 4),
            round(float(np.percentile(boot, 97.5)), 4)]


def compare(item_set):
    rng = np.random.default_rng(0)
    neighbours = (subgenre_neighbours(), related_neighbours())
    cand = candidates()
    items = items_of(item_set)
    rows = {name: score_rows(m, item_set) for name, m in methods(item_set).items()}
    rows = {name: r for name, r in rows.items() if r}
    common = set.intersection(*(set(r) for r in rows.values()))
    short = shortlists(item_set, labels())
    out = {"methods": list(rows), "items_per_method": {n: len(r) for n, r in rows.items()}}
    for subset, (ks, labs) in subsets(items, item_set).items():
        if subset not in ("all", "held_out"):
            continue
        keep = [(items[k]["id"], lab) for k, lab in zip(ks, labs) if items[k]["id"] in common]
        if not keep:
            continue
        per = {n: {m: np.array([item_metrics(rows[n][i], lab, neighbours)[m] for i, lab in keep]) for m in METRICS}
               for n in rows}
        res = {"items": len(keep),
               "shortlist_has_label": round(float(np.mean([bool(set(lab) & set(short[i])) for i, lab in keep])), 4),
               "mean": {n: {m: round(float(v.mean()), 4) for m, v in d.items()} for n, d in per.items()},
               "differences": {}}
        base = SHORTLIST[item_set.split("_")[0]] + " (seed 1)"
        for mod in MODELS:
            pairs = [(f"graphrag_{mod}", f"textrag_{mod}"), (f"graphrag_{mod}", f"llm_{mod}"),
                     (f"textrag_{mod}", f"llm_{mod}"), (f"graphrag_{mod}", base)]
            if item_set.startswith("songs"):
                pairs.append((f"graphrag_{mod}", f"titled_{mod}"))
            for a, b in pairs:
                if a in per and b in per:
                    res["differences"][f"{a} - {b}"] = {m: bootstrap(per[a][m] - per[b][m], rng) for m in METRICS}
        out[subset] = res
    # overrides: aesthetics the models ranked from outside the shortlist they were given
    gold = {it["id"]: {cand.index(a) for a in it["labels"]} for it in items}
    over = {}
    for mod in MODELS:
        for variant in ("graphrag", "textrag"):
            got = answers(mod, variant, item_set)
            got = {i: [cand.index(s) for s in m] for i, m in got.items() if i in common}
            outside = [[j for j in r if j not in short[i]] for i, r in got.items()]
            first_right = [r[0] in gold[i] for i, r in got.items() if r and r[0] not in short[i]]
            over[f"{variant}_{mod}"] = {
                "items": len(got),
                "share_of_ranked_names_outside": round(sum(map(len, outside)) / max(1, sum(map(len, got.values()))), 4),
                "items_with_any_outside": round(float(np.mean([bool(o) for o in outside])), 4),
                "items_with_first_outside": round(float(np.mean([bool(r) and r[0] not in short[i]
                                                                 for i, r in got.items()])), 4),
                "first_outside_right": round(float(np.mean(first_right)), 4) if first_right else None,
                "items_right_only_outside": int(sum(bool(set(o) & gold[i]) and not (set(r) & gold[i] & set(short[i]))
                                                    for (i, r), o in zip(got.items(), outside))),
                "items_label_not_in_shortlist": int(sum(not (gold[i] & set(short[i])) for i in got))}
    out["overrides"] = over
    return out


def main():
    try:
        with open(OUT, encoding="utf-8") as f:
            saved = json.load(f)
    except FileNotFoundError:
        saved = {}
    for item_set in sys.argv[1:]:
        saved[item_set] = compare(item_set)
        print(json.dumps({item_set: saved[item_set]}, indent=1))
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(saved, f, indent=1)


if __name__ == "__main__":
    main()
