"""LLM baseline (plan section 4, "LLM baseline setup"): a fixed vision-language model ranks the candidate aesthetics
for an image or a song -> llm/{model}__{set}.jsonl (every answer, with its explanation) and the scores
llm_{model}__{set}.npz. Same prompt, items and scoring for every model:

  gemini       gemini-4-neon on Vertex AI (closed), project PROJECT, through the REST API with the gcloud login (no key)
  gemma        Gemma 4 31B (open weights, Apache-2.0), hosted by Google on the Gemini API (gemma-4-31b-it), with the
               API key from the environment (GEMINI_API_KEY).
               Free of charge, and so possibly an "unpaid service": Google may use the inputs to improve its
               products (Gemini API terms, checked 9 December 2026). It takes no system instruction or answer
               schema here, so the instructions come first in the message and the JSON is asked for in words.
  gemma-local  the same model, quantised (Ollama gemma4:31b, Q4_K_M), on this Mac: nothing leaves the machine

Settings, fixed for the evaluation: MODELS below.

Input per item, after the same instructions and candidate list for every call (the system instruction):
  image  the Commons thumbnail, re-encoded as JPEG without its file metadata. Are.na only with common.ARENA_TO_LLM.
  song   the 35 high-level AcousticBrainz probabilities and the LOW_LEVEL values, as text; no title or artist.
Never in the input: the item's labels, file name, source page, channel name or graph associations.

Answer requested: JSON {"ranking": TOP_K candidate names, best first; "explanation": one or two sentences on the
evidence}. Names are matched to the candidates after folding case, accents, punctuation and a final "aesthetic";
unknown and repeated names are dropped and counted. Scores: the k-th matched name gets TOP_K + 1 - k; the other
candidates follow the training frequency of the modality (all below 1; ties by candidate order), so beyond the
ranked names the order is the frequency baseline's. An item without a usable answer (blocked, failed, no name
matched) gets no score row: evaluate.py counts it as not covered and compares all methods on the LLM's items too.

Items: common.llm_items(), i.e. the fixed validation sample (prompt development only) and all test items. An image
also needs content_filter.sendable(): not flagged, or flagged and marked "send" by hand (for both models, so they
are compared on the same items).

Volume: one item at a time, the models' pause apart, at most --max items
and --cap dollars per run. --shard I/N (Are.na, 11 December 2026, to finish in hours, not a day): the I-th of N parallel
runs takes the items k of the fixed item list with k % N == I; Gemma calls start at least GEMMA_SPACING seconds apart
across all runs (its API allows only a few calls a minute: 429s with 6 runs unpaced); Are.na downloads stay one at a time and at most one every 3 s across all runs (a lock
file, held for the download), and an image whose download fails is skipped (no answer kept, so a rerun retries it). With several models (--model gemini,gemma) each item is read once and sent to each, so an
Are.na image is fetched only once more for all of them. A refusal (HTTP 403 and the like) stops the run at once; a 429 waits and retries, and
stops the run after the fifth. Every answer (blocked ones too) is kept with the prompt version, so a rerun never
sends an item twice.

Variants (--variant, added 14 December 2026, after seeing the test results; exploratory, not the baseline): does the
graph help an LLM? Each keeps its own log {model}_{variant}__SET.jsonl and score file {variant}_{model}, so the
baseline's items and scores do not change.
  titled    songs: the --identity prompt (title and artist added) on every item, with scores. Its labels come from
            Aesthetics Wiki song lists the model has probably read: this measures knowledge, not the sound.
  graphrag  the candidates cut to the RAG_K aesthetics ranked highest by our best graph method (SHORTLIST, seed 1),
            in alphabetical order (not the method's order), each with its graph facts: colours, motifs, activities,
            values, period, place of origin, sounds, music genres and related aesthetics from the experimental graph
            the methods use (no test or validation songs; no artists or works, which a song's artist name could
            match), at most FIELD_ITEMS per field (the rarest first) and FACT_CHARS characters. The model may
            still rank an aesthetic outside the list (an override, which counts). Aesthetics with a sexual or fetish
            theme (sensitive_aesthetics) are never listed, and items with only such labels are not sent. Songs
            with title and artist, as in titled.
  textrag   the same candidates with their text description (the text the text projection uses, at most FACT_CHARS
            characters) instead: the graph-free control.

Usage: ../.venv/bin/python llm_baseline.py SET [--model gemini|gemma|gemma-local|gemini,gemma] [--max 100] [--cap 10]
       ../.venv/bin/python llm_baseline.py SET --variant graphrag,textrag [--model ...]   (each item read once)
       (gemma: GEMINI_API_KEY=<gemini-api-key> ../.venv/bin/python ...)
       SET: commons_val, commons_test, songs_val, songs_test (arena_test with ARENA_TO_LLM)
       ../.venv/bin/python llm_baseline.py SET --dry-run       the first request and the expected cost; sends nothing
       ../.venv/bin/python llm_baseline.py SET --scores-only
"""
import argparse
import base64
import csv
import hashlib
import io
import json
import os
import random
import re
import subprocess
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime

import numpy as np
from PIL import Image

from common import (AB_FEATURES, FEATURES, KG, LLM, LLM_SETS, R, RESULTS, SPLITS, candidates, items_of, llm_items,
                    load_scores, mrr, save_scores, write_json)

PROJECT, LOCATION = os.environ.get("GOOGLE_CLOUD_PROJECT", ""), "global"
SCHEMA = {"type": "object", "properties": {"ranking": {"type": "array", "items": {"type": "string"}},
                                           "explanation": {"type": "string"}},
          "required": ["ranking", "explanation"]}
VERTEX_SCHEMA = json.loads(json.dumps(SCHEMA).replace('"object"', '"OBJECT"').replace('"array"', '"ARRAY"')
                           .replace('"string"', '"STRING"'))  # Vertex's OpenAPI types
MODELS = {
    "gemini": {"model": "gemini-4-neon", "pause": 4.0,
               "price": (3.00, 15.00),  # $ per million tokens in / out (thinking = out), global endpoint, Dec 2026
               "url": f"https://aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/{LOCATION}/publishers/"
                      "google/models/gemini-4-neon:generateContent",
               "settings": {"responseMimeType": "application/json", "responseSchema": VERTEX_SCHEMA, "seed": 0,
                            "maxOutputTokens": 4096, "thinkingConfig": {"thinkingLevel": "LOW"},
                            "mediaResolution": "MEDIA_RESOLUTION_MEDIUM"}},
    "gemma": {"model": "gemma-4-31b-it", "pause": 4.0, "price": (0.0, 0.0),
              "url": "https://generativelanguage.googleapis.com/v1beta/models/gemma-4-31b-it:generateContent",
              "settings": {"maxOutputTokens": 8192}},  # it thinks for 1,500-2,000 tokens unasked
    "gemma-local": {"model": "gemma4:31b", "pause": 0.0, "price": (0.0, 0.0), "url": "http://localhost:11434/api/chat",
                    "settings": {"format": SCHEMA, "think": False, "keep_alive": "30m",
                                 "options": {"seed": 0, "num_ctx": 12288, "num_predict": 1024}}},
}
TOP_K = 10
TRAINING = {"commons": "commons_train", "arena": "commons_train", "songs": "songs_train"}

COMMON_TASK = """An aesthetic is a named visual and cultural style or subculture, as described on the Aesthetics \
Wiki: for example Cottagecore, Vaporwave or Dark Academia. Below is the complete list of {n} candidate aesthetics, \
one per line. {what} Rank the {k} candidates it most likely belongs to, best first. Use only names from the list, \
written exactly as listed, each at most once. Then, in one or two sentences, explain which {evidence} support your \
first choices.

Candidates:
{labels}"""
IMAGE_TASK = COMMON_TASK.format(n="{n}", k="{k}", labels="{labels}", what="You will see one image.",
                                evidence="visible features (colours, objects, materials, setting, style)")
SONG_TASK = COMMON_TASK.format(
    n="{n}", k="{k}", labels="{labels}",
    what="You will not hear the song: you get audio descriptors computed from its recording by AcousticBrainz "
         "(Essentia), namely the probabilities of its high-level classifiers and a few low-level values.",
    evidence="descriptor values")
# Probe, not the baseline (--identity; 10 December 2026): the song's title and artist are added, so the model can use what
# it knows about the song. Its labels come from the Aesthetics Wiki, which the model has probably read, so this measures
# knowledge (and possible recall of the label source), not what can be read from the sound.
SONG_TASK_IDENTITY = COMMON_TASK.format(
    n="{n}", k="{k}", labels="{labels}",
    what="You will not hear the song: you get its title and artist, and audio descriptors computed from its recording "
         "by AcousticBrainz (Essentia), namely the probabilities of its high-level classifiers and a few low-level values.",
    evidence="facts about the song and artist, and descriptor values,")
IMAGE_ASK = "Rank the candidate aesthetics for this image."
SONG_ASK = "Audio descriptors of the song:\n{descriptors}\n\nRank the candidate aesthetics for this song."
SONG_ASK_IDENTITY = "Song: \"{title}\" by {artist}\n\n" + SONG_ASK
JSON_ASK = ' Answer with JSON only: {"ranking": [names, best first], "explanation": "..."}'  # models without a schema

VARIANTS, RAG = ("titled", "graphrag", "textrag"), ("graphrag", "textrag")
RAG_K, FIELD_ITEMS, FACT_CHARS = 30, 4, 400
SHORTLIST = {"commons": "M4", "arena": "M4", "songs": "S3"}
RAG_TASK = """An aesthetic is a named visual and cultural style or subculture, as described on the Aesthetics \
Wiki: for example Cottagecore, Vaporwave or Dark Academia. {what} With it comes a list of {n} candidate aesthetics, \
each with {context}. Rank the {k} aesthetics it most likely belongs to, best first, each at most once, preferring \
names from that list, written exactly as listed. If you are confident that an aesthetic not in the list fits better, \
you may rank it too, written as it is named on the Aesthetics Wiki. Then, in one or two sentences, explain which \
{evidence} support your first choices."""
RAG_WHAT = {"image": ("You will see one image.", "visible features (colours, objects, materials, setting, style)"),
            "song": ("You will not hear the song: you get its title and artist, and audio descriptors computed from "
                     "its recording by AcousticBrainz (Essentia), namely the probabilities of its high-level classifiers "
                     "and a few low-level values.", "facts about the song and artist, and descriptor values,")}
RAG_CONTEXT = {"graphrag": "facts about it from a knowledge graph of aesthetics (such as colours, motifs, sounds, "
                           "values, period, place of origin and related aesthetics)",
               "textrag": "a short description"}
NOT_SENSITIVE = {"blokette"}  # matched only through the name of a fashion podcast ("Nymphet Alumni")
FACT_FIELDS = {"image": [("colours", "color"), ("motifs", "motif"), ("activities", "activity"), ("values", "value"),
                         ("period", "period"), ("origin", "location"), ("related aesthetics", None)],
               "song": [("sounds", "sound"), ("music genres", "music-genre"), ("values", "value"),
                        ("period", "period"), ("origin", "location"), ("activities", "activity"),
                        ("related aesthetics", None)]}

ROSAMERICA = {"cla": "classical", "dan": "dance", "hip": "hip hop", "jaz": "jazz", "pop": "pop",
              "rhy": "rhythm and blues", "roc": "rock", "spe": "speech"}
MIREX = {"Cluster1": "passionate, rousing, confident, boisterous, rowdy",
         "Cluster2": "rollicking, cheerful, fun, sweet, amiable",
         "Cluster3": "literate, poignant, wistful, bittersweet, autumnal, brooding",
         "Cluster4": "humorous, silly, campy, quirky, whimsical, witty, wry",
         "Cluster5": "aggressive, fiery, tense, anxious, intense, volatile, visceral"}
LOW_LEVEL = {"rhythm.bpm": "tempo (BPM)", "tonal.key_scale": "key scale", "lowlevel.average_loudness":
             "average loudness (0 to 1)", "lowlevel.dynamic_complexity": "dynamic complexity",
             "rhythm.danceability": "danceability (Essentia, about 0 to 3)"}


class Stop(Exception):
    pass


def labels():
    """Candidate names (rdfs:label, as text_embeddings.py takes them), in candidate order; a name shared by two
    candidates gets the slug in brackets."""
    from rdflib import Graph, URIRef
    from rdflib.namespace import RDFS, SKOS
    from text_embeddings import english
    g = Graph()
    g.parse(KG, format="turtle")
    out = [english(g, URIRef(R + "aesthetic/" + s), RDFS.label) or english(g, URIRef(R + "aesthetic/" + s), SKOS.prefLabel)
           or s for s in candidates()]
    twice = {l for l, n in Counter(fold(l) for l in out).items() if n > 1}
    return [f"{l} ({s})" if fold(l) in twice else l for l, s in zip(out, candidates())]


def fold(name):
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    name = re.sub(r"\s+aesthetic$", "", name.strip())
    return re.sub(r"[^a-z0-9]+", "", name)


def match(ranking, names, allowed=None):
    """(candidate positions in ranked order, at most TOP_K; names not matched or repeated); with allowed (candidate
    positions), only those count."""
    pos = {fold(names[j]): j for j in (range(len(names)) if allowed is None else allowed)}
    got, bad = [], []
    for n in ranking:
        j = pos.get(fold(n))
        if j is None or j in got:
            bad.append(n)
        else:
            got.append(j)
    return got[:TOP_K], bad


def scores_from(ranked, prior):
    """Score row: the k-th ranked candidate TOP_K + 1 - k, the others prior / (max prior + 1) (below 1)."""
    s = np.asarray(prior, dtype=np.float64) / (max(prior) + 1)
    for k, j in enumerate(ranked, 1):
        s[j] = TOP_K + 1 - k
    return s


def cut(text, limit=FACT_CHARS):
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0].rstrip(",;.") + " ..."


def descriptions():
    with open(os.path.join(FEATURES, "aesthetic_text.csv"), encoding="utf-8") as f:
        return {r["aesthetic"]: re.sub(r"^.*? aesthetic\. ", "", r["text_used"], count=1) for r in csv.DictReader(f)}


def aesthetic_context(variant, modality, names):
    """One line per candidate (candidate order): its graph facts or its text description."""
    if variant == "textrag":
        text = descriptions()
        return [cut(text[a]) for a in candidates()]
    facts = graph_facts(names)
    return [facts[a][modality] for a in candidates()]


def sensitive_aesthetics():
    """Aesthetics with a sexual or fetish theme in their name or the first sentence of their description
    (content_filter's word lists, and nymphet, promiscuous, seductive): never in a shortlist, so neither their name
    nor their context is sent."""
    from content_filter import FETISH, SEXUAL
    pattern = re.compile(f"{SEXUAL}|{FETISH}|\\b(nymphet\\w*|promiscu\\w*|seduct\\w*)\\b", re.I)
    first = {a: re.split(r"(?<=[.!?])\s", t, maxsplit=1)[0] for a, t in descriptions().items()}
    return {a for a in candidates() if (pattern.search(a.replace("-", " ")) or pattern.search(first[a]))
            and a not in NOT_SENSITIVE}


def graph_facts(names):
    """{aesthetic: {modality: its graph facts}}, cached in features/aesthetic_graph_facts.csv."""
    path = os.path.join(FEATURES, "aesthetic_graph_facts.csv")
    if not os.path.exists(path):
        from rdflib import Graph, Literal, URIRef
        from rdflib.namespace import RDFS, SKOS
        from text_embeddings import english
        g = Graph()
        g.parse(KG, format="turtle")
        cand = candidates()
        node = {URIRef(R + "aesthetic/" + s): j for j, s in enumerate(cand)}
        kinds = {k for fields in FACT_FIELDS.values() for _, k in fields if k}
        clean = lambda lab: len(lab) <= 50 and lab[:1].isalnum() and ". " not in lab  # extraction leftovers (sentence bits)
        objects = []  # per candidate: {kind: [label]}
        for s in cand:
            got = {}
            for o in set(g.objects(URIRef(R + "aesthetic/" + s))):
                kind = str(o)[len(R):].split("/")[0] if str(o).startswith(R) else None
                if kind in kinds and not isinstance(o, Literal):
                    lab = english(g, o, RDFS.label) or english(g, o, SKOS.prefLabel) or str(o).rsplit("/", 1)[-1]
                    if clean(lab):
                        got.setdefault(kind, set()).add(lab)
            objects.append(got)
        count = Counter((k, lab) for got in objects for k, labs in got.items() for lab in labs)
        # related aesthetics, the closest relations first: parent, subgenres, overlaps, follows or precedes, related
        V = "https://w3id.org/vibe-ontology/"
        related = [[] for _ in cand]
        for rank, (p, both) in enumerate((("hasSubgenre", "parent"), ("hasSubgenre", "sub"), ("overlapsWith", 1),
                                          ("follows", 1), ("precedes", 1), ("relatedTo", 1))):
            for s, o in g.subject_objects(URIRef(V + p)):
                if s in node and o in node and s != o:
                    pairs = {"parent": [(o, s)], "sub": [(s, o)]}.get(both, [(s, o), (o, s)])
                    for a, b in pairs:
                        related[node[a]].append((rank, hashlib.sha1(cand[node[b]].encode()).hexdigest(), node[b]))
        rows = []
        for j, (s, got) in enumerate(zip(cand, objects)):
            row = {"aesthetic": s}
            near = list(dict.fromkeys(k for *_, k in sorted(related[j])))
            for modality_, fields in FACT_FIELDS.items():
                parts = []
                for title, kind in fields:
                    vals = ([names[k] for k in near] if kind is None
                            else sorted(got.get(kind, ()), key=lambda lab: (count[(kind, lab)], lab)))
                    if vals:
                        parts.append(f"{title}: {', '.join(vals[:FIELD_ITEMS])}")
                row[modality_] = cut("; ".join(parts)) or "no facts in the graph"
            rows.append(row)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["aesthetic", *FACT_FIELDS])
            w.writeheader()
            w.writerows(rows)
    with open(path, encoding="utf-8") as f:
        return {r["aesthetic"]: {m: r[m] for m in FACT_FIELDS} for r in csv.DictReader(f)}


def shortlists(item_set, names):
    """{item id: the RAG_K candidates ranked highest by SHORTLIST, seed 1, sensitive aesthetics left out, in
    alphabetical order}"""
    ids, S = load_scores(SHORTLIST[item_set.split("_")[0]], item_set, 1)
    hidden = {j for j, a in enumerate(candidates()) if a in sensitive_aesthetics()}
    return {str(i): sorted([int(j) for j in np.argsort(-row, kind="stable") if j not in hidden][:RAG_K],
                           key=lambda j: fold(names[j])) for i, row in zip(ids, S)}


def training_prior(item_set):
    count = Counter(a for it in items_of(TRAINING[item_set.split("_")[0]]) for a in it["labels"])
    return [count[a] for a in candidates()]


def song_text(row):
    lines = []
    for c in sorted(k for k in row if k.startswith("hl.")):
        _, model, cls = c.split(".", 2)
        if model == "genre_rosamerica":
            cls = ROSAMERICA.get(cls, cls)
        elif model == "moods_mirex":
            cls = f"{cls} ({MIREX[cls]})"
        lines.append(f"- {model}: {cls.replace('_', ' ')} {float(row[c]):.2f}")
    for c, name in LOW_LEVEL.items():
        v = float(row[c])
        lines.append(f"- {name}: " + ({1: "major", 0: "minor"}[int(v)] if c == "tonal.key_scale" else f"{v:.2f}"))
    return "\n".join(lines)


GEMMA_SPACING = 20.0


class FetchFailed(Exception):
    pass


def pace(name, seconds):
    """Wait until `seconds` have passed since the last start of `name` in any parallel run (a lock file holds it)."""
    import fcntl
    os.makedirs(LLM, exist_ok=True)
    with open(os.path.join(LLM, f".{name}_pace.lock"), "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            last = float(f.read() or 0)
            if last + seconds > time.time():
                time.sleep(last + seconds - time.time())
            f.seek(0)
            f.truncate()
            f.write(str(time.time()))
            f.flush()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def arena_fetch(url):
    """One Are.na download, one at a time across all parallel runs and at most one every ARENA_INTERVAL seconds (the
    lock is held for the download itself)."""
    import fcntl
    from image_features import ARENA_INTERVAL, fetch
    os.makedirs(LLM, exist_ok=True)
    with open(os.path.join(LLM, ".arena_fetch.lock"), "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            last = float(f.read() or 0)
            if last + ARENA_INTERVAL > time.time():
                time.sleep(last + ARENA_INTERVAL - time.time())
            data = fetch(url, interval=ARENA_INTERVAL)
            f.seek(0)
            f.truncate()
            f.write(str(time.time()))
            f.flush()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    return data


def image_bytes(item):
    """The image re-encoded as JPEG (no EXIF or other metadata from the file)."""
    if item.get("path"):
        im = Image.open(item["path"])
    else:
        data = arena_fetch(item["url"])
        if data is None:
            raise FetchFailed(item["id"])
        im = Image.open(io.BytesIO(data))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def content(item_set, item, songs, meta=None):
    """(the question, the image as base64 JPEG or None) of an item, built once for every model; meta (title, artist)
    for the --identity probe."""
    if item_set.startswith("songs"):
        if meta:
            return SONG_ASK_IDENTITY.format(title=meta[0], artist=meta[1], descriptors=song_text(songs[item["id"]])), None
        return SONG_ASK.format(descriptors=song_text(songs[item["id"]])), None
    return IMAGE_ASK, base64.b64encode(image_bytes(item)).decode()


def request(backend, system, text, image):
    m = MODELS[backend]
    if backend == "gemma-local":
        user = {"role": "user", "content": text, **({"images": [image]} if image else {})}
        return {"model": m["model"], "messages": [{"role": "system", "content": system}, user], "stream": False,
                **m["settings"]}
    parts = ([{"inlineData": {"mimeType": "image/jpeg", "data": image}}] if image else []) + [{"text": text}]
    if backend == "gemma":
        return {"contents": [{"role": "user", "parts": [{"text": system}] + parts[:-1] + [{"text": text + JSON_ASK}]}],
                "generationConfig": m["settings"]}
    return {"systemInstruction": {"parts": [{"text": system}]}, "contents": [{"role": "user", "parts": parts}],
            "generationConfig": m["settings"]}


class Token:
    """Access token of the logged-in gcloud account, renewed every 30 minutes or when refused."""

    def __init__(self):
        self.value, self.time = None, 0.0

    def __call__(self, renew=False):
        if renew or self.value is None or time.time() - self.time > 1800:
            self.value = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
            self.time = time.time()
        return self.value


def call(backend, body, token):
    """The JSON answer; Stop on a refusal, on a fifth 429, after 3 server errors, or when the network stays down for
    10 minutes (e.g. after the Mac slept: it is waited out, 30 s at a time)."""
    data = json.dumps(body).encode()
    rate_limited = failures = dead = 0
    renewed = False
    while True:
        headers = {"Content-Type": "application/json"}
        if backend == "gemini":
            headers["Authorization"] = f"Bearer {token(renew=renewed)}"
        elif backend == "gemma":
            headers["x-goog-api-key"] = os.environ["GEMINI_API_KEY"]
        req = urllib.request.Request(MODELS[backend]["url"], data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            text = e.read().decode(errors="replace")[:500]
            if e.code == 401 and backend == "gemini" and not renewed:
                renewed = True
                continue
            if e.code == 429 and rate_limited < 4:
                rate_limited += 1
                print(f"  rate limited, waiting {30 * 2 ** rate_limited} s", flush=True)
                time.sleep(30 * 2 ** rate_limited)
                continue
            if e.code < 500:
                raise Stop(f"HTTP {e.code}: {text}")
            failures += 1
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            dead += 1
            if dead >= 20:
                raise Stop(f"network down for 10 minutes: {e!r}")
            time.sleep(30)
            continue
        if failures >= 3:
            raise Stop(f"failed 3 times: {text}")
        time.sleep(20 * failures)


def answer(backend, resp, names, allowed=None):
    """Cache entry fields from a response (Vertex generateContent or Ollama chat)."""
    price_in, price_out = MODELS[backend]["price"]
    if backend == "gemma-local":
        tokens_in, tokens_out = resp.get("prompt_eval_count", 0), resp.get("eval_count", 0)
        entry = {"usage": {"prompt": tokens_in, "output": tokens_out,
                           "seconds": round(resp.get("total_duration", 0) / 1e9, 1)},
                 "model_version": resp.get("model", ""), "finish": resp.get("done_reason", "")}
        text = resp.get("message", {}).get("content", "")
    else:
        u = resp.get("usageMetadata", {})
        tokens_in = u.get("promptTokenCount", 0)
        tokens_out = u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)
        entry = {"usage": u, "model_version": resp.get("modelVersion", "")}
        if resp.get("promptFeedback", {}).get("blockReason"):
            return {**entry, "dollars": round(tokens_in * price_in / 1e6, 6), "status": "blocked",
                    "finish": resp["promptFeedback"]["blockReason"]}
        cand = (resp.get("candidates") or [{}])[0]
        text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []) if not p.get("thought"))
        entry["finish"] = cand.get("finishReason", "")
    entry["dollars"] = round((tokens_in * price_in + tokens_out * price_out) / 1e6, 6)
    try:
        parsed = json.loads(re.search(r"\{.*\}", text, re.S).group(0))  # also inside a ```json block
        ranking, explanation = [str(n) for n in parsed["ranking"]], str(parsed.get("explanation", ""))
    except (ValueError, KeyError, TypeError, AttributeError):
        return {**entry, "status": "blocked" if entry["finish"] in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST")
                else "unparsed", "text": text[:2000]}
    got, bad = match(ranking, names, allowed)
    return {**entry, "status": "ok" if got else "no match", "ranking": ranking, "explanation": explanation,
            "matched": [candidates()[j] for j in got], "unmatched": bad}


def log_path(backend, item_set):
    return os.path.join(LLM, f"{backend}__{item_set}.jsonl")


def cached(backend, item_set, version):
    path = log_path(backend, item_set)
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {e["id"]: e for e in map(json.loads, f) if e["prompt_version"] == version}


def write_scores(log, item_set, version, method):
    done = cached(log, item_set, version)
    items = [it for it in items_of(item_set) if done.get(it["id"], {}).get("status") == "ok"]
    if not items:
        print(f"{method} {item_set}: no usable answers yet")
        return
    prior, pos = training_prior(item_set), {a: j for j, a in enumerate(candidates())}
    S = np.stack([scores_from([pos[a] for a in done[it["id"]]["matched"]], prior) for it in items])
    save_scores(method, item_set, items, S)
    status = Counter(e["status"] for e in done.values())
    bad = sum(len(e.get("unmatched", [])) for e in done.values())
    print(f"{method} {item_set}: scores for {len(items)} items; answers {dict(status)}; {bad} names not matched; "
          f"${sum(e['dollars'] for e in done.values()):.2f} spent on this prompt version")


def version_of(backend, system, *extra):
    return hashlib.sha1(json.dumps([MODELS[backend]["model"], MODELS[backend]["settings"], system, IMAGE_ASK, SONG_ASK,
                                    JSON_ASK if backend == "gemma" else "", TOP_K, *extra], sort_keys=True).encode()
                        ).hexdigest()[:10]


def make_jobs(backends, variants, item_set, names, identity):
    """One job per (variant, model): its system instruction, prompt version, log and score file."""
    songs = item_set.startswith("songs")
    modality = "song" if songs else "image"
    titled = lambda b: hashlib.sha1((version_of(b, SONG_TASK_IDENTITY.format(n=len(names), k=TOP_K, labels="\n".join(
        names))) + SONG_ASK_IDENTITY).encode()).hexdigest()[:10]
    jobs = []
    for v in variants or [""]:
        for b in backends:
            j = {"backend": b, "variant": v, "lines": None, "method": f"{v}_{b}", "log": f"{b}_{v}"}
            if not v:
                j["system"] = ((SONG_TASK_IDENTITY if identity else SONG_TASK) if songs else IMAGE_TASK).format(
                    n=len(names), k=TOP_K, labels="\n".join(names))
                j.update(version=titled(b) if identity else version_of(b, j["system"]), method=f"llm_{b}",
                         log=f"{b}_identity" if identity else b)
            elif v == "titled":  # the probe's prompt and log, so its answers are reused
                j.update(system=SONG_TASK_IDENTITY.format(n=len(names), k=TOP_K, labels="\n".join(names)),
                         version=titled(b), log=f"{b}_identity")
            else:
                what, evidence = RAG_WHAT[modality]
                j["system"] = RAG_TASK.format(what=what, n=RAG_K, context=RAG_CONTEXT[v], k=TOP_K, evidence=evidence)
                j["lines"] = aesthetic_context(v, modality, names)
                j["version"] = version_of(b, j["system"], RAG_K, SHORTLIST[item_set.split("_")[0]],
                                          hashlib.sha1("\n".join(j["lines"]).encode()).hexdigest(),
                                          SONG_ASK_IDENTITY if songs else "", sorted(sensitive_aesthetics()))
            jobs.append(j)
    return jobs


def job_text(job, ask, short, names):
    """(the user message, the candidates that count: None, every candidate) of a job for an item."""
    if job["lines"] is None:
        return ask, None
    listed = "\n".join(f"- {names[j]}: {job['lines'][j]}" for j in short)
    return f"Candidates:\n{listed}\n\n{ask}", None  # a name outside the list counts too (an override)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("item_set", choices=LLM_SETS)
    ap.add_argument("--model", default="gemini", help="one or more of gemini, gemma, gemma-local, comma-separated: "
                    "each item is read (Are.na: fetched) once and sent to every model")
    ap.add_argument("--max", type=int, default=100, help="items in this run")
    ap.add_argument("--cap", type=float, default=10.0, help="dollars in this run")
    ap.add_argument("--shard", default="0/1", help="I/N: the I-th of N parallel runs (items k with k %% N == I)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--scores-only", action="store_true")
    ap.add_argument("--identity", type=int, default=0, help="probe, not the baseline: a fixed random sample of N songs "
                    "with their title and artist added; log {model}_identity__SET.jsonl, no score file; the sample is "
                    "compared with the baseline's answers on the same songs -> results/llm_identity_probe.json")
    ap.add_argument("--variant", default="", help="titled (songs), graphrag, textrag, comma-separated: each item is "
                    "read once and sent for every variant and model (see the module docstring)")
    args = ap.parse_args()
    backends, item_set = args.model.split(","), args.item_set
    assert all(b in MODELS for b in backends), f"models: {', '.join(MODELS)}"
    songs = item_set.startswith("songs")
    names = labels()
    identity = bool(args.identity and songs)
    variants = [v for v in args.variant.split(",") if v]
    assert all(v in VARIANTS for v in variants) and (songs or "titled" not in variants) and not (identity and variants)
    jobs = make_jobs(backends, variants, item_set, names, identity)
    finish = lambda j: (identity_probe(j["backend"], item_set, j["version"]) if identity
                        else write_scores(j["log"], item_set, j["version"], j["method"]))
    if args.scores_only:
        for j in jobs:
            finish(j)
        return

    items = llm_items(item_set)
    meta = {}
    if identity:
        items = sorted(random.Random("identity").sample(items, min(args.identity, len(items))), key=lambda it: it["id"])
    if identity or (songs and variants):
        with open(os.path.join(SPLITS, "songs.csv"), encoding="utf-8") as f:
            meta = {r["song_key"]: (r["title"], r["artist"]) for r in csv.DictReader(f)}
    if not songs:
        from content_filter import sendable
        ok = sendable(item_set)
        print(f"{len(items)} items; {len(items) - sum(it['id'] in ok for it in items)} held back by the content filter")
        items = [it for it in items if it["id"] in ok]
    rows = {}
    if songs:
        with open(AB_FEATURES, encoding="utf-8") as f:
            rows = {r["song_key"]: r for r in csv.DictReader(f)}
    short = shortlists(item_set, names) if any(j["variant"] in RAG for j in jobs) else {}
    hidden = sensitive_aesthetics()
    skip = {it["id"] for it in items if all(x in hidden for x in it["labels"])}  # cannot be listed: not sent with context
    if short:
        print(f"{len(skip)} items with only sensitive aesthetics left out of the context variants")
    wanted = lambda j, it: not (j["lines"] is not None and it["id"] in skip) and it["id"] not in done[key(j)]
    key = lambda j: (j["backend"], j["variant"])
    done = {key(j): cached(j["log"], item_set, j["version"]) for j in jobs}
    shard, n_shards = map(int, args.shard.split("/"))
    todo = [it for k, it in enumerate(items) if k % n_shards == shard and any(wanted(j, it) for j in jobs)]
    pause = max(MODELS[b]["pause"] for b in backends)
    gemma_calls = sum(j["backend"] == "gemma" for j in jobs)
    for j in jobs:
        print(f"{MODELS[j['backend']]['model']} {j['variant'] or 'baseline'} {item_set}: {len(items)} items to send, "
              f"{sum(it['id'] in done[key(j)] for it in items)} answered with prompt version {j['version']}")
    print(f"{len(todo)} items to do; at most {args.max} items and ${args.cap:.2f} in this run, {pause} s apart")
    if args.dry_run:
        if todo and (songs or todo[0].get("path")):
            ask, image = content(item_set, todo[0], rows, meta.get(todo[0]["id"]))
            for j in jobs:
                text, _ = job_text(j, ask, short.get(todo[0]["id"]), names)
                shown = request(j["backend"], j["system"], text, image)
                for part in shown.get("contents", [{}])[0].get("parts", []) + shown.get("messages", [{}, {}])[1:]:
                    if "inlineData" in part:
                        part["inlineData"]["data"] = f"<{len(part['inlineData']['data']) * 3 // 4} bytes of JPEG>"
                    if "images" in part:
                        part["images"] = [f"<{len(i) * 3 // 4} bytes of JPEG>" for i in part["images"]]
                cut_system = j["system"] if j["lines"] else j["system"][:600] + f" ... <{len(j['system'])} characters>"
                if "systemInstruction" in shown:
                    shown["systemInstruction"]["parts"][0]["text"] = cut_system
                elif "messages" in shown:
                    shown["messages"][0]["content"] = cut_system
                else:
                    shown["contents"][0]["parts"][0]["text"] = cut_system
                print(f"--- {j['backend']} {j['variant'] or 'baseline'}\n" + json.dumps(shown, indent=1, ensure_ascii=False))
        n = min(len(todo), args.max)
        for j in jobs:
            ask = SONG_ASK_IDENTITY if songs and (identity or variants) else SONG_ASK if songs else IMAGE_ASK
            sample = [job_text(j, ask, short.get(it["id"]), names)[0] for it in todo[:50]] or [ask]
            tokens_in = (len(j["system"]) + np.mean([len(s) for s in sample]) + (900 if songs else 0)) / 3.5 + (
                0 if songs else 600)
            price_in, price_out = MODELS[j["backend"]]["price"]
            cost = lambda k: k * (tokens_in * price_in + 1000 * price_out) / 1e6
            print(f"{j['backend']} {j['variant'] or 'baseline'}: about {tokens_in:,.0f} input and up to 1,000 output "
                  f"tokens per call -> about ${cost(n):.2f} for the next {n} items (${cost(len(todo)):.2f} for all "
                  f"{len(todo)})")
        return

    os.makedirs(LLM, exist_ok=True)
    if "gemma" in backends and not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("set GEMINI_API_KEY at run time (see Usage)")
    token, spent, n_items = Token(), 0.0, 0
    logs = {key(j): open(log_path(j["log"], item_set), "a", encoding="utf-8") for j in jobs}
    try:
        for it in todo:
            if n_items >= args.max or spent >= args.cap:
                print(f"stopping: {n_items} items, ${spent:.2f} (limits {args.max}, ${args.cap:.2f})")
                break
            if n_items:
                time.sleep(pause)
            try:
                ask, image = content(item_set, it, rows, meta.get(it["id"]))
            except FetchFailed:
                print(f"  {it['id']}: download failed, skipped", flush=True)
                continue
            n_items += 1
            for j in jobs:
                b = j["backend"]
                if not wanted(j, it):
                    continue
                if b == "gemma" and (n_shards > 1 or gemma_calls > 1):
                    pace("gemma", GEMMA_SPACING)
                text, allowed = job_text(j, ask, short.get(it["id"]), names)
                entry = answer(b, call(b, request(b, j["system"], text, image), token), names, allowed)
                spent += entry["dollars"]
                logs[key(j)].write(json.dumps({"id": it["id"], "set": item_set, "prompt_version": j["version"],
                                               "model": MODELS[b]["model"], **({"variant": j["variant"]} if j["variant"] else {}),
                                               "time": datetime.now().isoformat(timespec="seconds"), **entry},
                                              ensure_ascii=False) + "\n")
                logs[key(j)].flush()
                if n_items % 10 == 0 or entry["status"] != "ok":
                    print(f"  {n_items}/{min(len(todo), args.max)} {b} {j['variant'] or 'baseline'} {it['id']}: "
                          f"{entry['status']} ({len(entry.get('unmatched', []))} unmatched), ${spent:.2f}", flush=True)
    except Stop as e:
        print(f"STOPPED after {n_items} items (${spent:.2f}): {e}")
    finally:
        for f in logs.values():
            f.close()
    for j in jobs:
        finish(j)


def identity_probe(backend, item_set, version):
    """MRR on the probe's songs: with title and artist against the baseline's descriptors-only answers (same songs)."""
    probe = cached(f"{backend}_identity", item_set, version)
    base = {e["id"]: e for e in map(json.loads, open(log_path(backend, item_set), encoding="utf-8")) if e["status"] == "ok"}
    items = [it for it in items_of(item_set) if probe.get(it["id"], {}).get("status") == "ok" and it["id"] in base]
    if not items:
        print(f"{backend} identity probe: no usable answers yet")
        return
    prior, pos = training_prior(item_set), {a: j for j, a in enumerate(candidates())}
    labels = [np.array([pos[a] for a in it["labels"]]) for it in items]
    out = {"songs": len(items), "held_out": sum(it["held_out"] for it in items)}
    for name, answers in (("with title and artist", probe), ("descriptors only", base)):
        S = np.stack([scores_from([pos[a] for a in answers[it["id"]]["matched"]], prior) for it in items])
        out[name] = {"mrr": mrr(S, labels), "hits@10": float(np.mean([(np.argsort(-r, kind="stable")[:10][:, None]
                                                                       == l).any() for r, l in zip(S, labels)]))}
    write_json(os.path.join(RESULTS, "llm_identity_probe.json"), out)
    print(f"{backend} identity probe on {len(items)} songs: {json.dumps(out)}")


if __name__ == "__main__":
    main()
