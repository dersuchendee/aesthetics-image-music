"""Gemini embeddings and the graph (added 14 December 2026, after seeing the test results; exploratory): does the graph
improve Gemini's own embedding space, as it does (a little) for CLIP?

Embeddings: gemini-embedding-2 (multimodal, 3,072 dimensions) on the Gemini API, with an API key
(billing enabled, so Google does not use the inputs) from the environment (GEMINI_API_KEY;
Keychain item gemini-api-key). Embedded once and cached in features/gemini_embeddings.npz:
  aesthetic  "title: {name} | text: {description}" (the description the text projection uses), the model's document
             format; the aesthetics of llm_baseline.sensitive_aesthetics() are not embedded (never sent) and rank last
             before smoothing
  image      the Commons thumbnail, re-encoded as JPEG without its metadata: validation and test images that passed
             the content filter (content_filter.py val and main), never Are.na (not approved for this model)
  song       "task: search result | query: Song "{title}" by {artist}. Audio descriptors: ..." (title and artist, as in
             llm_baseline's titled variant), validation and test songs
Items whose labels are all sensitive aesthetics are not sent (they cannot be found).

Methods (score files; validation chooses every weight, as for CLIP):
  gemini_embedding        cosine between the item's and each aesthetic's embedding, z-normalised per item
  gemini_embedding_graph  + graph smoothing, as clip_graph: z + alpha z W^T, W the 10-nearest-neighbour RDF2Vec graph
                          (baselines.knn_matrix), alpha from baselines.ALPHAS; each seed
  gemini_embedding_m3     (1 - l) z(gemini_embedding_graph) + l z(M3), l from image_graph.L_GRID, as M4 fuses CLIP and
                          the graph with M3; songs with S3; each seed
-> results/gemini_embeddings.json (the weights chosen and their validation MRR); compare():
results/gemini_embeddings_comparison.json (test, the same items for every method, paired differences)

Volume: batchEmbedContents with BATCH texts or IMAGE_BATCH images per call, PAUSE seconds apart, one stream; a 429
waits and retries, any other refusal stops the run. --dry-run counts what would be sent and its cost, sends nothing.

Usage: GEMINI_API_KEY=<gemini-api-key> ../.venv/bin/python gemini_embeddings.py
       ../.venv/bin/python gemini_embeddings.py --dry-run | --scores-only
"""
import argparse
import base64
import csv
import json
import os
import time
import urllib.error
import urllib.request

import numpy as np

from baselines import ALPHAS, KNN, knn_matrix
from common import (AB_FEATURES, FEATURES, RESULTS, SPLITS, aesthetic_matrix, candidates, items_of, label_index,
                    load_scores, load_vectors, mrr, save_scores, unit, write_json, zscore)
from image_graph import L_GRID
from llm_baseline import descriptions, image_bytes, labels, sensitive_aesthetics, song_text

MODEL = "gemini-embedding-2"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:batchEmbedContents"
PRICE = 0.20  # $ per million input tokens, paid tier (Gemini API pricing page, 14 December 2026)
IMAGE_TOKENS = 258  # assumed per image for the estimate: the page gives no image price (258 per PDF page)
BATCH, IMAGE_BATCH, PAUSE = 100, 10, 2.0
CACHE = os.path.join(FEATURES, "gemini_embeddings.npz")
SETS = {"images": ("commons_val", "commons_test"), "songs": ("songs_val", "songs_test")}
FUSE_WITH = {"images": "M3", "songs": "S3"}
SEEDS = (1, 2, 3)


class Stop(Exception):
    pass


def to_send():
    """[(cache key, parts)] of everything to embed, in a fixed order."""
    from content_filter import sendable
    hidden, names, text = sensitive_aesthetics(), labels(), descriptions()
    out = [(f"aesthetic:{a}", [{"text": f"title: {n} | text: {text[a]}"}])
           for a, n in zip(candidates(), names) if a not in hidden]
    findable = lambda it: not all(x in hidden for x in it["labels"])
    for s in SETS["images"]:
        ok = sendable(s)
        out += [(f"image:{it['id']}", it) for it in items_of(s) if it["id"] in ok and findable(it)]
    with open(os.path.join(SPLITS, "songs.csv"), encoding="utf-8") as f:
        meta = {r["song_key"]: (r["title"], r["artist"]) for r in csv.DictReader(f)}
    with open(AB_FEATURES, encoding="utf-8") as f:
        rows = {r["song_key"]: r for r in csv.DictReader(f)}
    for s in SETS["songs"]:
        for it in items_of(s):
            if findable(it):
                title, artist = meta[it["id"]]
                out.append((f"song:{it['id']}", [{"text": f'task: search result | query: Song "{title}" by {artist}. '
                                                          f"Audio descriptors:\n{song_text(rows[it['id']])}"}]))
    return out


def parts_of(value):
    """Image items become their JPEG when sent (read only then)."""
    if isinstance(value, dict):
        return [{"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(image_bytes(value)).decode()}}]
    return value


def post(body):
    """The JSON answer; a 429 waits and retries (at most 5 times), any other refusal raises Stop, a server error is
    retried 3 times."""
    data = json.dumps(body).encode()
    waits = failures = 0
    while True:
        req = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json",
                                                              "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            text = e.read().decode(errors="replace")[:500]
            if e.code == 429 and waits < 5:
                waits += 1
                print(f"  rate limited, waiting {30 * 2 ** waits} s", flush=True)
                time.sleep(30 * 2 ** waits)
                continue
            if e.code < 500 or failures >= 2:
                raise Stop(f"HTTP {e.code}: {text}")
            failures += 1
            time.sleep(20 * failures)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            failures += 1
            if failures > 10:
                raise Stop(f"network: {e!r}")
            time.sleep(30)


def load_cache():
    if not os.path.exists(CACHE):
        return {}
    d = np.load(CACHE)
    return dict(zip(d["keys"], d["vectors"]))


def save_cache(cache):
    keys = sorted(cache)
    np.savez(CACHE, keys=np.array(keys), vectors=np.stack([cache[k] for k in keys]).astype(np.float32))


def embed(dry_run):
    cache = load_cache()
    todo = [(k, v) for k, v in to_send() if k not in cache]
    kinds = {k: sum(key.startswith(k) for key, _ in todo) for k in ("aesthetic", "image", "song")}
    tokens = sum(len(p["text"]) / 4 for _, v in todo if not isinstance(v, dict) for p in v) + kinds["image"] * IMAGE_TOKENS
    print(f"{len(cache)} cached; to send: {kinds}; about {tokens:,.0f} tokens -> about ${tokens * PRICE / 1e6:.2f}")
    if dry_run or not todo:
        return
    texts = [(k, v) for k, v in todo if not isinstance(v, dict)]
    images = [(k, v) for k, v in todo if isinstance(v, dict)]
    batches = [texts[i:i + BATCH] for i in range(0, len(texts), BATCH)] + \
              [images[i:i + IMAGE_BATCH] for i in range(0, len(images), IMAGE_BATCH)]
    try:
        for n, batch in enumerate(batches, 1):
            if n > 1:
                time.sleep(PAUSE)
            body = {"requests": [{"model": f"models/{MODEL}", "content": {"parts": parts_of(v)}} for _, v in batch]}
            got = post(body)["embeddings"]
            assert len(got) == len(batch), (len(got), len(batch))
            for (k, _), e in zip(batch, got):
                cache[k] = np.asarray(e["values"], dtype=np.float32)
            save_cache(cache)
            if n % 10 == 0 or n == len(batches):
                print(f"  {n}/{len(batches)} calls, {len(cache)} embeddings", flush=True)
    except Stop as e:
        print(f"STOPPED: {e}")


def scores():
    cache, cand, hidden = load_cache(), candidates(), sensitive_aesthetics()
    have = [j for j, a in enumerate(cand) if f"aesthetic:{a}" in cache]
    T = unit(np.stack([cache[f"aesthetic:{cand[j]}"] for j in have]))
    log = {}
    for modality, sets in SETS.items():
        kind = "image" if modality == "images" else "song"
        items = {s: [it for it in items_of(s) if f"{kind}:{it['id']}" in cache] for s in sets}
        z = {}
        for s in sets:
            X = unit(np.stack([cache[f"{kind}:{it['id']}"] for it in items[s]]))
            raw = np.full((len(X), len(cand)), np.nan)
            raw[:, have] = X @ T.T
            raw[np.isnan(raw)] = np.nanmin(raw) - 1  # aesthetics not embedded: below every embedded one
            z[s] = zscore(raw)
            save_scores("gemini_embedding", s, items[s], z[s])
        val, pos = sets[0], label_index(items[sets[0]])
        log[modality] = {"items": {s: len(v) for s, v in items.items()}, "seeds": {}}
        for seed in SEEDS:
            W = knn_matrix(aesthetic_matrix(load_vectors(seed)), KNN)
            tried = {a: mrr(z[val] + a * z[val] @ W.T, pos) for a in ALPHAS}
            alpha = max(ALPHAS, key=lambda a: (tried[a], -a))
            g = {s: zscore(z[s] + alpha * z[s] @ W.T) for s in sets}
            other = {}
            for s in sets:
                ids, S = load_scores(FUSE_WITH[modality], s, seed)
                row = {str(i): k for k, i in enumerate(ids)}
                other[s] = zscore(S[[row[it["id"]] for it in items[s]]].astype(float))
            fused = {l: mrr((1 - l) * g[val] + l * other[val], pos) for l in L_GRID}
            lam = max(L_GRID, key=lambda l: (fused[l], -l))
            for s in sets:
                save_scores("gemini_embedding_graph", s, items[s], g[s], seed)
                save_scores("gemini_embedding_m3", s, items[s], (1 - lam) * g[s] + lam * other[s], seed)
            log[modality]["seeds"][seed] = {"alpha": alpha, "alpha_validation_mrr": tried, "weight_on_" +
                                            FUSE_WITH[modality]: lam, "fusion_validation_mrr": fused}
    log["not embedded (sensitive)"] = sorted(hidden)
    write_json(os.path.join(RESULTS, "gemini_embeddings.json"), log)
    for modality in SETS:
        print(modality, {seed: (v["alpha"], v["weight_on_" + FUSE_WITH[modality]])
                         for seed, v in log[modality]["seeds"].items()})


COMPARE = {  # method: seeded; the rows of the comparison, on the items Gemini embedded
    "images": {"gemini_embedding": False, "gemini_embedding_graph": True, "gemini_embedding_m3": True,
               "clip_prompts": False, "clip_graph": True, "M4": True, "linear": False, "llm_gemini": False,
               "llm_gemma": False},
    "songs": {"gemini_embedding": False, "gemini_embedding_graph": True, "gemini_embedding_m3": True, "S1": False,
              "S3": True, "linear": False, "frequency": False, "llm_gemini": False, "llm_gemma": False}}
DIFFERENCES = {"images": [("gemini_embedding_graph", "gemini_embedding"), ("gemini_embedding", "clip_prompts"),
                          ("gemini_embedding_m3", "M4")],
               "songs": [("gemini_embedding_graph", "gemini_embedding"), ("gemini_embedding_m3", "S3"),
                         ("gemini_embedding", "S3")]}


def compare():
    """Test MRR of the Gemini embedding methods and their references on the same items (those Gemini embedded), all
    and held-out aesthetics, mean of the seeds per item; paired differences with 95% bootstrap intervals over items
    -> results/gemini_embeddings_comparison.json"""
    from common import held_out_aesthetics
    pos, held_set, rng = {a: j for j, a in enumerate(candidates())}, held_out_aesthetics(), np.random.default_rng(0)
    out = {}
    for modality, methods in COMPARE.items():
        s = SETS[modality][1]
        ids = [str(i) for i in load_scores("gemini_embedding", s)[0]]
        items = {it["id"]: it for it in items_of(s)}
        held = np.array([any(a in held_set for a in items[i]["labels"]) for i in ids])
        rr = {}
        for m, seeded in methods.items():
            runs = []
            for seed in (SEEDS if seeded else (None,)):
                sid, S = load_scores(m, s, seed)
                row = {str(i): k for k, i in enumerate(sid)}
                runs.append([1 / (1 + np.nonzero(np.isin(np.argsort(-S[row[i]], kind="stable"),
                                                         [pos[a] for a in items[i]["labels"]]))[0][0]) for i in ids])
            rr[m] = np.mean(runs, 0)
        boot = lambda d: [round(float(d.mean()), 4)] + [round(float(np.percentile(
            [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)], q)), 4) for q in (2.5, 97.5)]
        out[modality] = {"set": s, "items": len(ids), "held_out_items": int(held.sum()),
                         "mrr": {m: {"all": round(float(v.mean()), 4), "held_out": round(float(v[held].mean()), 4)}
                                 for m, v in rr.items()},
                         "differences": {f"{a} - {b}": {"all": boot(rr[a] - rr[b]), "held_out": boot((rr[a] - rr[b])[held])}
                                         for a, b in DIFFERENCES[modality]}}
    write_json(os.path.join(RESULTS, "gemini_embeddings_comparison.json"), out)
    for modality, r in out.items():
        print(modality, {m: v["all"] for m, v in r["mrr"].items()})
        for k, v in r["differences"].items():
            print(f"   {k}: {v}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--scores-only", action="store_true")
    args = ap.parse_args()
    if not args.scores_only:
        if not args.dry_run and not os.environ.get("GEMINI_API_KEY"):
            raise SystemExit("set GEMINI_API_KEY at run time (see Usage)")
        embed(args.dry_run)
    if not args.dry_run:
        scores()
        compare()


if __name__ == "__main__":
    main()
