"""What the wiki says an aesthetic's music sounds like -> data/music/wiki_sound_links.csv.

For S0 (agreed 20 November 2026): the aesthetics need links to the 26 sound concepts of sound_mapping.csv
(7 genres, 19 sound qualities) that do not come from the songs, so that aesthetics without training songs
can be ranked too. A language model reads, for each aesthetic whose wiki page has exactly its name (as
for the images: 914 pages), the page's definition (the KG's) and its music sections (extract_wiki.py's
cache, 16 November), and lists the concepts the text itself gives the aesthetic's music, each with a
verbatim quote. A link counts only when its quote is found in the text sent (verified = yes). Knowledge of
the songs or artists named is not to be used: the links are the wiki's description, not the model's.

Model: gpt-6-luna, reasoning effort low (as llm_check.py), 5 aesthetics per request, cached in
data/music/llm_cache/.

Usage (the key only for this command):
  OPENAI_API_KEY=<openai-api-key> ../.venv/bin/python llm_sound.py [--limit N]
"""
import csv
import json
import os
import re
import sys
import time
from collections import Counter

from rdflib import RDFS, Graph, URIRef
from rdflib.namespace import SKOS

from extract_wiki import KG, MUSIC_WORD, pages, plain, sections, wikitexts
from llm_check import EFFORT, MODEL, ask
from match_musicbrainz import DATA

HERE = os.path.dirname(os.path.abspath(__file__))
BATCH, DEFINITION_CHARS, MUSIC_CHARS = 5, 1200, 3500
with open(os.path.join(HERE, "sound_mapping.csv"), encoding="utf-8") as f:
    CONCEPTS = {r["label"]: r for r in csv.DictReader(f)}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answers"], "properties": {"answers": {
    "type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["id", "links"],
                               "properties": {
        "id": {"type": "string"},
        "links": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                             "required": ["concept", "quote"], "properties": {
            "concept": {"type": "string", "enum": sorted(CONCEPTS)},
            "quote": {"type": "string"}}}}}}}}}
TASK = f"""You read descriptions of aesthetics from the Aesthetics Wiki (aesthetics.fandom.com): each item gives the \
aesthetic's name, its definition and the text of its music sections. For a research dataset that links aesthetics \
to how their music sounds, list for each aesthetic the concepts from this fixed list that the text itself \
attributes to the aesthetic's music:

genres: pop, rock, dance, hip hop, rhythm and blues, classical, jazz
sound qualities: happy, sad, aggressive, relaxed, party, acoustic, electronic, danceable, vocal, instrumental, \
female voice, male voice, bright timbre, dark timbre, major key, minor key, slow tempo, moderate tempo, fast tempo

Rules:
- Only what the text says about the music (its genres, moods, instruments, production, tempo, voices). Do not use \
your own knowledge of the songs, artists or albums it names, and never infer a genre from a name alone.
- Map subgenres to the broad genre: metal, punk, grunge, emo, indie rock, shoegaze -> rock; synth-pop, k-pop, \
j-pop, bubblegum, city pop -> pop; house, techno, trance, EDM, disco, eurodance -> dance; rap, trap, drill, grime -> \
hip hop; soul, funk, R&B, Motown -> rhythm and blues; orchestral, opera, baroque or romantic music -> classical; \
swing, bebop, big band -> jazz. A genre can also bring a quality the text supports (synths, EDM -> electronic; \
folk, unplugged -> acoustic).
- Moods: melancholic, gloomy -> sad; upbeat, cheerful -> happy; angry, harsh, heavy -> aggressive; calm, chill, \
mellow, dreamy, soothing -> relaxed; party, club -> party; made for dancing -> danceable. Tempo only when the text \
says slow, mid-tempo or fast.
- Each link needs a quote copied exactly from the item's text (at most 25 words) that supports it.
- A page that says nothing about its music gets no links. Do not list a concept only because it is the opposite of \
something ("not aggressive")."""


def clean(text):
    lines = [plain(l) for l in text.splitlines()]
    return re.sub(r"\s+", " ", " ".join(l for l in lines if l and not l.startswith(("[[File", "[[Image"))))


def items():
    """[(aesthetic slug, name, text)] for the pages titled as their aesthetic."""
    g = Graph()
    g.parse(KG)
    texts, out = wikitexts(), []
    for a, title in pages():
        node = URIRef(a)
        label = str(g.value(node, SKOS.prefLabel) or g.value(node, RDFS.label) or "")
        final, _, text = texts.get(title, (None, None, ""))
        if not text or final != label:
            continue
        definition = " ".join(str(g.value(node, SKOS.definition) or "").split())[:DEFINITION_CHARS]
        music = " ".join(clean(body) for h, body, parents in sections(text)
                         if any(MUSIC_WORD.search(x) for x in [h] + parents))[:MUSIC_CHARS]
        out.append((a.rsplit("/", 1)[1], label, f"Definition: {definition}\nMusic sections: {music or '(none)'}"))
    return out


def found(quote, text):
    norm = lambda s: re.sub(r"[^\w]+", " ", s.casefold()).strip()
    return bool(quote.strip()) and norm(quote) in norm(text)


def main():
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        sys.exit('OPENAI_API_KEY is not set. Run as: OPENAI_API_KEY="$(security find-generic-password -s '
                 'openai-api-key -w)" ../.venv/bin/python llm_sound.py')
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    todo = items()[:limit]
    batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    print(f"{len(todo)} aesthetics, {len(batches)} requests", flush=True)
    rows, usage, sent = [], Counter(), 0
    for n, batch in enumerate(batches, 1):
        text = "Items (JSON):\n" + json.dumps([{"id": str(i), "aesthetic": name, "text": t}
                                              for i, (_, name, t) in enumerate(batch, 1)], ensure_ascii=False, indent=1)
        answers, used, cached = ask(TASK, text, key, SCHEMA, "sound_links")
        sent += not cached
        usage.update({k: v for k, v in used.items() if isinstance(v, int)})
        got = {a["id"]: a["links"] for a in answers}
        for i, (slug, name, t) in enumerate(batch, 1):
            for link in {(l["concept"], l["quote"].strip()): l for l in got.get(str(i), [])}.values():
                rows.append({"aesthetic": slug, "concept": link["concept"], "node": CONCEPTS[link["concept"]]["node"],
                             "quote": link["quote"].strip(), "verified": "yes" if found(link["quote"], t) else "no",
                             "model": MODEL})
        if n % 20 == 0:
            print(f"  {n}/{len(batches)} requests", flush=True)
    with open(os.path.join(DATA, "wiki_sound_links.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["aesthetic", "concept", "node", "quote", "verified", "model"])
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if r["verified"] == "yes"]
    run = {"model": MODEL, "reasoning_effort": EFFORT, "aesthetics": len(todo), "requests": len(batches),
           "sent_now": sent, "tokens_now": dict(usage), "links": len(rows), "verified": len(ok),
           "aesthetics_with_a_verified_link": len({r["aesthetic"] for r in ok}),
           "by_concept": dict(Counter(r["concept"] for r in ok).most_common()), "date": time.strftime("%Y-%m-%d")}
    json.dump(run, open(os.path.join(DATA, "llm_sound_run.json"), "w"), indent=2)
    print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
