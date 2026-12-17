"""CLIP text embeddings of the candidate aesthetics -> features/aesthetic_text.npy and aesthetic_text.csv.

Plan section 1 (decided 3 December 2026): the text of an aesthetic is "{rdfs:label} aesthetic. {skos:definition}"
from the experimental graph, cut by the CLIP tokenizer at its 77-token limit (so mostly the first sentence or
two). In that part only, mentions of held-out artists (validation and test artists, data/splits/artists.csv)
and of validation, test and left-out song titles are removed (names of at least MIN_NAME characters, none equal
to an aesthetic's label):
  - artist names as whole words, case-sensitive, when the name has several words or is not an English word
    (WordNet, plurals included: "Rome", "Heart", "Friends" stay; "Ethel Cain", "Sewerslvt" go);
  - song titles only inside quotation marks, since most titles are ordinary words ("Black", "Video Games").
Every removal is listed in the CSV for review; on 3 December 2026 it was 9 names in 6 aesthetics. (A first rule,
every whole-word match anywhere in the text, changed 921 of the 1,023 texts, nearly all false matches, and also
took the titles of the "graph" songs, which are not held out; the smoke test caught both.)

The embeddings serve the CLIP prompt baseline, the text-target projections (S1 and the image one) and the
graph-free profiles.

Usage: ../.venv/bin/python text_embeddings.py
"""
import csv
import os
import re

import numpy as np
from nltk.corpus import wordnet as wn
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDFS, SKOS

from clip_model import Clip
from common import FEATURES, KG, R, SPLITS, candidates

MIN_NAME = 4


def english(g, s, p):
    vals = [o for o in g.objects(s, p) if isinstance(o, Literal)]
    vals.sort(key=lambda o: (o.language not in ("en", None), str(o)))
    return str(vals[0]) if vals else ""


def is_english_word(name):
    return wn.morphy(name.lower()) is not None


def held_out_names(labels):
    """(artist names, song titles) to remove, longest first."""
    artists, titles = set(), set()
    with open(os.path.join(SPLITS, "artists.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] in ("val", "test"):
                artists |= {n.strip() for n in r["names"].split(";")}
    with open(os.path.join(SPLITS, "songs.csv"), encoding="utf-8") as f:
        titles = {r["title"].strip() for r in csv.DictReader(f) if r["split"] in ("val", "test", "left out")}
    keep = lambda n: len(n) >= MIN_NAME and n not in labels
    artists = {n for n in artists if keep(n) and (" " in n or not is_english_word(n))}
    titles = {n for n in titles if keep(n)}
    longest = lambda names: sorted(names, key=len, reverse=True)
    return longest(artists), longest(titles)


def remove_mentions(text, artists, titles):
    removed = []
    for names, pattern in ((artists, r"(?<!\w){}(?!\w)"), (titles, r"[\"“”]{}[\"“”]")):
        for n in names:
            if n in text:
                p = pattern.format(re.escape(n))
                if re.search(p, text):
                    removed.append(n)
                    text = re.sub(p, "", text)
    return re.sub(r"\s{2,}", " ", re.sub(r"\s+([,.;:])", r"\1", text)).strip(), removed


def main():
    g = Graph()
    g.parse(KG, format="turtle")
    label_of = {slug: english(g, URIRef(R + "aesthetic/" + slug), RDFS.label) or
                english(g, URIRef(R + "aesthetic/" + slug), SKOS.prefLabel) or slug for slug in candidates()}
    artists, titles = held_out_names(set(label_of.values()))
    clip = Clip()
    rows, texts = [], []
    for slug in candidates():
        s = URIRef(R + "aesthetic/" + slug)
        label = label_of[slug]
        region, n_tokens = clip.used_text(f"{label} aesthetic. {english(g, s, SKOS.definition)}".strip())
        used, removed = remove_mentions(region, artists, titles)
        texts.append(used)
        rows.append({"aesthetic": slug, "text_used": used, "tokens_full": n_tokens, "removed": "; ".join(removed)})
    E = clip.texts(texts)
    os.makedirs(FEATURES, exist_ok=True)
    np.save(os.path.join(FEATURES, "aesthetic_text.npy"), E.astype(np.float32))
    with open(os.path.join(FEATURES, "aesthetic_text.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} aesthetics, {E.shape[1]} dimensions; {sum(r['tokens_full'] > 77 for r in rows)} texts cut; "
          f"{sum(bool(r['removed']) for r in rows)} with held-out mentions removed")


if __name__ == "__main__":
    main()
