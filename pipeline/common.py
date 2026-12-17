"""Shared paths and helpers for the prediction pipeline (plan sections 3-6).

Every method writes one score file per item set, data/scores/{method}__{set}.npz, or
{method}__{set}__seed{S}.npz when it uses the RDF2Vec vectors of seed S. A file holds `items` (item ids) and
`scores` (items x candidates), with the candidates in the order of data/splits/candidates.csv. evaluate.py
reads them all.

Item sets: commons_train, commons_val, commons_test, arena_test (images); songs_train, songs_val, songs_test
(songs with AcousticBrainz features). An item keeps only its labels that are candidates; an item left with
none is dropped.

Environment, for the tests (smoke_test.sh, real_test.sh):
  PIPELINE_OUT          where features/, scores/ and results/ go (default: data/ and pipeline/results/)
  PIPELINE_SPLITS       where the split files are (default: data/splits/)
  PIPELINE_VECTORS      where the RDF2Vec tables seed{S}.npy + seed{S}_entities.json are (default: rdf2vec/vectors_motif_matches/)
  PIPELINE_LIMIT        at most this many items per validation or test set, a fixed random sample (default 0: all)
  PIPELINE_LIMIT_TRAIN  the same for training sets (default: PIPELINE_LIMIT)
"""
import csv
import json
import os
import random

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
SPLITS = os.environ.get("PIPELINE_SPLITS", os.path.join(DATA, "splits"))
_OUT = os.environ.get("PIPELINE_OUT")
FEATURES = os.path.join(_OUT or DATA, "features")
SCORES = os.path.join(_OUT or DATA, "scores")
RESULTS = os.path.join(_OUT, "results") if _OUT else os.path.join(ROOT, "pipeline", "results")
LLM = os.path.join(_OUT or DATA, "llm")
# The graph with the hand-checked motif links (data/kg/motif_matches.ttl, rdf2vec/run_seeds.sh with MATCHES=1;
# chosen on validation, 10 December 2026); rdf2vec/vectors/ and vectors_aesthetics_only/ are the runs without them
VECTORS = os.environ.get("PIPELINE_VECTORS", os.path.join(ROOT, "rdf2vec", "vectors_motif_matches"))
VECTORS_AESTHETICS_ONLY = os.path.join(ROOT, "rdf2vec", "vectors_aesthetics_only_motif_matches")  # the RDF2Vec ablation
WITHHELD = os.path.join(_OUT or DATA, "pool", "handcheck", "withheld.csv")  # content_filter.py withheld
LIMIT = int(os.environ.get("PIPELINE_LIMIT", "0"))
LIMIT_TRAIN = int(os.environ.get("PIPELINE_LIMIT_TRAIN", "0")) or LIMIT
KG = os.path.join(DATA, "kg", "experimental", "aesthetics-kg.experimental.ttl")
CANDIDATES = os.path.join(SPLITS, "candidates.csv")
AB_FEATURES = os.path.join(DATA, "music", "ab_features.csv")
R = "https://w3id.org/aesthetics-kg/resource/"
VIBE = "https://w3id.org/vibe-ontology/"
CLIP_MODEL, CLIP_WEIGHTS = "ViT-L-14", "datacomp_xl_s13b_b90k"  # MIT licence (checked 3 December 2026)
SEEDS = (1, 2, 3)
IMAGE_SETS = ("commons_train", "commons_val", "commons_test", "arena_test")
SONG_SETS = ("songs_train", "songs_val", "songs_test")
# LLM baseline (llm_baseline.py): validation samples for prompt development, all test items; Are.na a fixed
# sample per aesthetic, and only once Are.na agrees: its approval covers fetching each image once for an embedding,
# not sending images to another service (arena/ACCESS_AND_LICENSING.md §5). Are.na agreed on 11 December 2026: each sampled image fetched once more and sent to Gemini and Gemma
ARENA_TO_LLM = True
LLM_SETS = ("commons_val", "commons_test", "songs_val", "songs_test") + (("arena_test",) if ARENA_TO_LLM else ())
LLM_VAL_SAMPLE, LLM_ARENA_PER_AESTHETIC = 60, 20


def candidates():
    """The candidate aesthetics (slugs), in the fixed order every score matrix uses."""
    with open(CANDIDATES, encoding="utf-8") as f:
        return [r["aesthetic"] for r in csv.DictReader(f)]


def _keep(items, item_set):
    cand = set(candidates())
    out = []
    for it in items:
        it["labels"] = [a for a in it["labels"] if a in cand]
        if it["labels"]:
            out.append(it)
    out.sort(key=lambda it: it["id"])
    n = LIMIT_TRAIN if item_set.endswith("_train") else LIMIT
    if n and len(out) > n:
        out = sorted(random.Random(0).sample(out, n), key=lambda it: it["id"])
    return out


def image_path(image_id):
    """The thumbnail: data/pool/images/, or the test folder's pool/images/ for an image added in a test."""
    path = os.path.join(DATA, "pool", "images", image_id + ".jpg")
    if not os.path.exists(path) and _OUT:
        test = os.path.join(_OUT, "pool", "images", image_id + ".jpg")
        if os.path.exists(test):
            return test
    return path


ARENA_BLOCKS = ("Image",)  # decided 11 December 2026: Link (web-page previews), Embed (videos), Attachment (PDFs) out


def image_items(item_set, all_blocks=False):
    """Images of a set: id, labels, held_out, and path (Commons) or url (Are.na). Are.na: only blocks of a type in
    ARENA_BLOCKS, unless all_blocks."""
    if item_set == "arena_test":
        urls, kind = {}, {}
        with open(os.path.join(DATA, "arena", "placements.csv"), encoding="utf-8") as f:
            for p in csv.DictReader(f):
                kind.setdefault(p["item_id"], p["item_type"])
                if p["image_small"] or p["image_src"]:
                    urls.setdefault(p["item_id"], p["image_small"] or p["image_src"])
        with open(os.path.join(SPLITS, "arena_test.csv"), encoding="utf-8") as f:
            items = [{"id": r["item_id"], "labels": [a for a in r["aesthetics"].split(";") if a], "held_out": False,
                      "url": urls.get(r["item_id"])} for r in csv.DictReader(f) if r["status"] == "test"]
        gone = arena_copies() | arena_failed() | withheld(item_set)
        return _keep([it for it in items if it["url"] and it["id"] not in gone
                      and (all_blocks or kind.get(it["id"]) in ARENA_BLOCKS)], item_set)
    split = item_set.split("_", 1)[1]
    with open(os.path.join(SPLITS, f"images_{split}.csv"), encoding="utf-8") as f:
        items = [{"id": r["image_id"], "labels": [a for a in r["aesthetics"].split(";") if a],
                  "held_out": r["held_out"] == "yes", "path": image_path(r["image_id"])} for r in csv.DictReader(f)]
    gone = withheld(item_set)
    return _keep([it for it in items if it["id"] not in gone], item_set)


def withheld(item_set):
    """Test images left out after the content check (flagged, not cleared by hand): nobody sees them, and every
    method is scored without them."""
    if not os.path.exists(WITHHELD):
        return set()
    with open(WITHHELD, encoding="utf-8") as f:
        return {r["id"] for r in csv.DictReader(f) if r["set"] == item_set}


def arena_copies():
    """Are.na images that image_features.py found to be near-duplicates of a Commons image now in training or
    validation (it compares them with every Commons thumbnail, whatever its split)."""
    path = os.path.join(FEATURES, "arena_near_duplicates.csv")
    if not os.path.exists(path):
        return set()
    with open(os.path.join(SPLITS, "images.csv"), encoding="utf-8") as f:
        seen = {r["image_id"] for r in csv.DictReader(f) if r["split"] in ("train", "val")}
    with open(path, encoding="utf-8") as f:
        return {r["arena_id"] for r in csv.DictReader(f) if r["commons_id"] in seen}


def arena_failed():
    """Are.na images whose fetch failed for good in image_features.py (HTTP error or unreadable)."""
    path = os.path.join(FEATURES, "arena_failed.csv")
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {r["id"] for r in csv.DictReader(f) if r["why"] != "network"}


def arena_ready():
    """True once image_features.py arena has finished: every Are.na test image has its CLIP vector. Until then the
    methods leave Are.na out (the file is saved while the pass runs)."""
    path = os.path.join(FEATURES, "arena_clip.npz")
    if not os.path.exists(path):
        return False
    done = set(np.load(path)["ids"])
    return all(it["id"] in done for it in image_items("arena_test"))


def llm_items(item_set):
    """The items the LLM baseline gets: a fixed sample of LLM_VAL_SAMPLE for validation, all test items, and for
    Are.na up to LLM_ARENA_PER_AESTHETIC images of each aesthetic (fixed random order per aesthetic), among the images
    the content filter did not flag (content_filter.py arena -> features/arena_content_scores.csv; none without it).
    The order per aesthetic is the one over all block types (as in the first run, before ARENA_BLOCKS), so images
    answered then stay in the sample."""
    items = items_of(item_set)
    if item_set.endswith("_val") and len(items) > LLM_VAL_SAMPLE:
        return sorted(random.Random(1).sample(items, LLM_VAL_SAMPLE), key=lambda it: it["id"])
    if item_set == "arena_test":
        clean = set()
        path = os.path.join(FEATURES, "arena_content_scores.csv")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                clean = {r["id"] for r in csv.DictReader(f) if r["flagged"] == "no"}
        chosen, keep = set(), {it["id"] for it in items}
        every = image_items(item_set, all_blocks=True)
        for a in sorted({a for it in items for a in it["labels"]}):
            have = [it["id"] for it in every if a in it["labels"] and it["id"] in clean]
            random.Random(f"llm:{a}").shuffle(have)
            chosen.update([i for i in have if i in keep][:LLM_ARENA_PER_AESTHETIC])
        return [it for it in items if it["id"] in chosen]
    return items


def song_items(item_set):
    """Songs of a set that have AcousticBrainz features: id (song_key), labels, held_out."""
    split = item_set.split("_", 1)[1]
    with open(os.path.join(SPLITS, "songs.csv"), encoding="utf-8") as f:
        items = [{"id": r["song_key"], "labels": [a for a in r["aesthetics"].split(";") if a],
                  "held_out": r["held_out"] == "yes"}
                 for r in csv.DictReader(f) if r["split"] == split and r["features"] == "yes"]
    return _keep(items, item_set)


def items_of(item_set):
    return song_items(item_set) if item_set.startswith("songs") else image_items(item_set)


def label_index(items):
    """Each item's labels as candidate positions."""
    pos = {a: i for i, a in enumerate(candidates())}
    return [np.array(sorted(pos[a] for a in it["labels"])) for it in items]


def held_out_aesthetics():
    with open(os.path.join(SPLITS, "songs_report.json"), encoding="utf-8") as f:
        h = json.load(f)["held_out"]
    return set(h["with_images"]) | set(h["without_images"])


def load_vectors(seed, folder=VECTORS):
    """RDF2Vec table of a seed: {entity IRI: vector}."""
    E = np.load(os.path.join(folder, f"seed{seed}.npy"))
    with open(os.path.join(folder, f"seed{seed}_entities.json"), encoding="utf-8") as f:
        entities = json.load(f)
    assert len(entities) == len(E), "entities and vectors do not match"
    return dict(zip(entities, E))


def unit(M):
    M = np.asarray(M, dtype=np.float64)
    n = np.linalg.norm(M, axis=-1, keepdims=True)
    return M / np.where(n == 0, 1, n)


def aesthetic_matrix(vectors):
    """Unit RDF2Vec vectors of the candidates, in candidate order."""
    return unit(np.stack([vectors[R + "aesthetic/" + a] for a in candidates()]))


def score_path(method, item_set, seed=None):
    return os.path.join(SCORES, f"{method}__{item_set}" + (f"__seed{seed}" if seed else "") + ".npz")


def save_scores(method, item_set, items, scores, seed=None):
    os.makedirs(SCORES, exist_ok=True)
    scores = np.asarray(scores, dtype=np.float32)
    assert scores.shape == (len(items), len(candidates())), (method, item_set, scores.shape)
    np.savez(score_path(method, item_set, seed), items=np.array([it["id"] for it in items]), scores=scores)


def load_scores(method, item_set, seed=None):
    d = np.load(score_path(method, item_set, seed))
    return list(d["items"]), d["scores"]


def first_ranks(scores, positives):
    """Rank (1 = best) of the first relevant candidate per item. Ties broken by candidate order."""
    order = np.argsort(-scores, axis=1, kind="stable")
    out = []
    for row, pos in zip(order, positives):
        out.append(int(np.nonzero(np.isin(row, pos))[0][0]) + 1)
    return np.array(out)


def mrr(scores, positives):
    return float(np.mean(1.0 / first_ranks(scores, positives)))


def zscore(S):
    S = np.asarray(S, dtype=np.float64)
    sd = S.std(1, keepdims=True)
    return (S - S.mean(1, keepdims=True)) / np.where(sd == 0, 1, sd)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=float)
