"""Cross-modal retrieval (plan sections 5 and 6.2), with the RDF2Vec vectors of one seed.

Image queries (Commons test, Are.na test) against the test songs, and test-song queries against each image set.

  profiles   an item's aesthetic profile is its score vector over the candidates; two items are compared by
             the cosine of their profiles, after a normalisation chosen on validation data (Commons validation
             images against validation songs, best mean nDCG@10 over both directions): the raw scores or the
             scores z-normalised per item.
               graph_profiles     M2 against S2
               text_profiles      image text-target projection against S1
               combined_profiles  M3 against S3
               graph_pair_profiles  M2_pair against S2_pair (pair_classifier.py)
               text_pair_profiles   image_text_pair against S1_pair
               linear_profiles    the linear classifiers' probabilities (aesthetics without a classifier: 0)
  top 10     rank-weighted top-10 profiles (11 - r for the aesthetic at rank r <= 10, 0 otherwise), compared by the
             cosine of the raw vectors (fixed, nothing chosen): the LLMs' own answers (gemini_profiles,
             gemma_profiles: only the aesthetics they returned, not the frequency fill-in, and only once every test
             item has an answer), and as controls the same rule applied to the dense methods (*_top10), separating
             the representation from the advantage of a score for every aesthetic. Ties are broken by candidate
             order (label-independent); how often similarities tie is reported.
  shared     the projected vectors themselves, compared by cosine (they live in the same space)
               graph_shared       M2 vectors against S2 vectors
               text_shared        image text-projection vectors against S1 vectors
               joint_space        the learned joint image-song space (joint_space.py)

Label-based benchmark: a candidate is relevant when it shares a recorded aesthetic with the query. Recall@10
(share of the relevant candidates in the top 10) and nDCG@10; queries with no relevant candidate are counted
separately. Subgenre-aware nDCG@10 (secondary, plan): gain 1 for a candidate sharing a recorded aesthetic with the
query, 0.5 for one with a direct parent or subgenre of a query aesthetic (vibe:hasSubgenre), over the queries with any
such candidate. The top 10 of every query -> results/retrieval_top10__seed{S}.csv, for pooling in the human
evaluation.

Usage: ../.venv/bin/python retrieval.py SEED
"""
import csv
import os
import sys

import numpy as np

from common import FEATURES, RESULTS, arena_ready, items_of, load_scores, unit, write_json, zscore

K = 10
PROFILES = {"graph_profiles": ("M2", "S2", True), "text_profiles": ("image_text_projection", "S1", False),
            "combined_profiles": ("M3", "S3", True), "graph_pair_profiles": ("M2_pair", "S2_pair", True),
            "text_pair_profiles": ("image_text_pair", "S1_pair", False), "linear_profiles": ("linear", "linear", False)}
SPARSE = {"graph_profiles_top10": ("M2", "S2", True), "text_profiles_top10": ("image_text_projection", "S1", False),
          "combined_profiles_top10": ("M3", "S3", True), "linear_profiles_top10": ("linear", "linear", False),
          "gemini_profiles": ("llm_gemini", "llm_gemini", False), "gemma_profiles": ("llm_gemma", "llm_gemma", False)}
TOP = 10
# the linear classifiers' decision values -> probabilities; aesthetics without a classifier (-1e9) -> 0
PREP = {"linear": lambda S: np.where(S <= -1e8, 0.0, 1 / (1 + np.exp(-np.clip(S, -50, 50))))}
SHARED = {"graph_shared": ("M2", "S2", True), "text_shared": ("image_text_projection", "S1", False),
          "joint_space": ("joint_space", "joint_space", True)}
NORMS = {"raw": unit, "zscore": lambda S: unit(zscore(S))}


def aligned(ids, M, items):
    pos = {i: k for k, i in enumerate(ids)}
    return M[[pos[it["id"]] for it in items]]


def profile(method, item_set, seeded, seed, items):
    ids, S = load_scores(method, item_set, seed if seeded else None)
    return aligned(ids, PREP.get(method, lambda x: x)(S), items)


def top_profile(method, item_set, seeded, seed, items):
    """Rank-weighted top 10, or None when an LLM has not answered every item yet."""
    try:
        ids, S = load_scores(method, item_set, seed if seeded else None)
    except FileNotFoundError:
        return None
    if not {it["id"] for it in items} <= set(ids):
        return None
    S = aligned(ids, S, items)
    if method.startswith("llm_"):  # its own top 10 scores 10..1; the frequency fill-in is below 1
        return np.where(S >= 1, S, 0.0)
    P = np.zeros(S.shape)
    P[np.arange(len(S))[:, None], np.argsort(-S, axis=1, kind="stable")[:, :TOP]] = np.arange(TOP, 0, -1)
    return P


def ties(Q, C):
    """Share of query-candidate similarities that are exactly 0, and of queries whose 10th and 11th candidates tie."""
    sim = Q @ C.T
    cut = np.sort(sim, axis=1)[:, ::-1]
    return {"zero_similarity": float(np.mean(sim == 0)), "tie_at_rank_10": float(np.mean(cut[:, K - 1] == cut[:, K]))}


def projected(method, item_set, seeded, seed, items):
    d = np.load(os.path.join(FEATURES, "projected", f"{method}__{item_set}" + (f"__seed{seed}" if seeded else "") + ".npz"))
    return aligned(list(d["items"]), d["vectors"], items)


_NEAR = None


def near_labels():
    """{aesthetic: its direct parents and subgenres} (vibe:hasSubgenre), for the subgenre-aware nDCG."""
    global _NEAR
    if _NEAR is None:
        from common import candidates
        from evaluate import subgenre_neighbours
        C = candidates()
        _NEAR = {C[p]: {C[q] for q in qs} for p, qs in subgenre_neighbours().items()}
    return _NEAR


def benchmark(Q, C, q_items, c_items):
    sim = Q @ C.T
    q_lab, c_lab = [set(q["labels"]) for q in q_items], [set(c["labels"]) for c in c_items]
    rel = np.array([[bool(ql & cl) for cl in c_lab] for ql in q_lab])
    near = near_labels()
    disc = 1 / np.log2(np.arange(2, K + 2))
    recall, ndcg, ndcg_sub, top = [], [], [], []
    for i in range(len(q_items)):
        order = np.argsort(-sim[i], kind="stable")[:K]
        top.append(order)
        qn = set().union(*(near.get(a, set()) for a in q_lab[i])) - q_lab[i]
        gain = rel[i].astype(float)
        if qn:
            gain = np.maximum(gain, 0.5 * np.array([bool(qn & cl) for cl in c_lab]))
        if gain.any():
            ndcg_sub.append((gain[order] * disc[:len(order)]).sum() / (np.sort(gain)[::-1][:K] * disc).sum())
        n_rel = rel[i].sum()
        if n_rel == 0:
            continue
        hits = rel[i][order]
        recall.append(hits.sum() / n_rel)
        ndcg.append((hits * disc[:len(hits)]).sum() / disc[:min(n_rel, K)].sum())
    return {"recall@10": float(np.mean(recall)) if recall else None, "ndcg@10": float(np.mean(ndcg)) if ndcg else None,
            "ndcg@10_sub": float(np.mean(ndcg_sub)) if ndcg_sub else None,
            "queries": len(q_items), "queries_without_relevant": len(q_items) - len(recall),
            "queries_without_relevant_sub": len(q_items) - len(ndcg_sub)}, top


def main():
    seed = int(sys.argv[1])
    image_sets = ["commons_test"] + (["arena_test"] if arena_ready() else [])
    songs, val_images, val_songs = items_of("songs_test"), items_of("commons_val"), items_of("songs_val")
    results, top_rows, chosen = {}, [], {}
    for name, (img_m, song_m, seeded) in PROFILES.items():
        Pi, Ps = profile(img_m, "commons_val", seeded, seed, val_images), profile(song_m, "songs_val", seeded, seed, val_songs)
        val = {}
        for norm, f in NORMS.items():
            a, _ = benchmark(f(Pi), f(Ps), val_images, val_songs)
            b, _ = benchmark(f(Ps), f(Pi), val_songs, val_images)
            val[norm] = np.mean([x for x in (a["ndcg@10"], b["ndcg@10"]) if x is not None] or [0])
        chosen[name] = max(NORMS, key=lambda n: (val[n], n == "raw"))
    for name, (img_m, song_m, seeded) in list(PROFILES.items()) + list(SHARED.items()):
        get = profile if name in PROFILES else projected
        f = NORMS[chosen[name]] if name in PROFILES else unit
        Ps = f(get(song_m, "songs_test", seeded, seed, songs))
        for s in image_sets:
            images = items_of(s)
            Pi = f(get(img_m, s, seeded, seed, images))
            for direction, (Q, C, qi, ci) in {f"{s}->songs": (Pi, Ps, images, songs),
                                              f"songs->{s}": (Ps, Pi, songs, images)}.items():
                res, top = benchmark(Q, C, qi, ci)
                results[f"{name} | {direction}"] = res
                for q, order in zip(qi, top):
                    top_rows += [[name, direction, q["id"], r, ci[j]["id"]] for r, j in enumerate(order, 1)]
    for name, (img_m, song_m, seeded) in SPARSE.items():
        Ps = top_profile(song_m, "songs_test", seeded, seed, songs)
        if Ps is None:
            continue
        for s in image_sets:
            images = items_of(s)
            Pi = top_profile(img_m, s, seeded, seed, images)
            if Pi is None:
                continue
            for direction, (Q, C, qi, ci) in {f"{s}->songs": (unit(Pi), unit(Ps), images, songs),
                                              f"songs->{s}": (unit(Ps), unit(Pi), songs, images)}.items():
                res, top = benchmark(Q, C, qi, ci)
                results[f"{name} | {direction}"] = {**res, "ties": ties(Q, C)}
                for q, order in zip(qi, top):
                    top_rows += [[name, direction, q["id"], r, ci[j]["id"]] for r, j in enumerate(order, 1)]
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, f"retrieval_top10__seed{seed}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "direction", "query", "rank", "candidate"])
        w.writerows(top_rows)
    write_json(os.path.join(RESULTS, f"retrieval__seed{seed}.json"), {"normalisation": chosen, "results": results})
    print(f"retrieval seed {seed}: normalisation {chosen}")
    for k, v in results.items():
        print(f"  {k}: recall@10 {v['recall@10']}, nDCG@10 {v['ndcg@10']} ({v['queries_without_relevant']} of "
              f"{v['queries']} queries without a relevant item)")


if __name__ == "__main__":
    main()
