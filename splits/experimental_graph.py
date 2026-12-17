"""Experimental graph for the fixed splits -> data/kg/experimental/aesthetics-kg.experimental.ttl and
experimental_report.json.

The clean KG (graph/clean_kg.py) without what the evaluation holds out (plan, "Data split & RDF2Vec
embeddings"; agreed 20 November 2026):
  - the songs of validation and test, and the songs left out for a held-out aesthetic
    (data/splits/songs.csv: split val, test or left out), with every triple they are in;
  - the artists of validation and test (data/splits/artists.csv), with every triple they are in and
    the associations pointing to them (the wiki's artist lists): the graph says nothing about them.
    An artist is found by its agent slug, and by its MusicBrainz ID when it has a namesake node.
The aesthetics, the held-out ones too, keep everything else (description, motifs, colours, values, the
artists of their artist lists who are training artists). The graph has no image nodes, so the image
split removes nothing.

Added: the S0 links estimated from the training songs (data/splits/train_sound_links.csv, sound_links.py),
as associations under resource/assoc/sound-training/ with vibe:associationWeight (the gap) and
prov:wasDerivedFrom the training split. The sound concepts and their wiki links come with the clean KG
(its step 9). RDF2Vec is trained on this graph.

Usage: ../.venv/bin/python experimental_graph.py
"""
import csv
import json
import os
import sys
from collections import Counter

from rdflib import Graph, URIRef
from rdflib.namespace import SKOS

from split_songs import MUSIC, OUT as SPLITS, ROOT, credited

sys.path.insert(0, os.path.join(ROOT, "graph"))
from clean_kg import MB_ARTIST, R, VIBE, read_sound, song_credit, sound_link  # noqa: E402

KG = os.path.join(ROOT, "data", "kg", "aesthetics-kg.clean.ttl")
OUT = os.path.join(ROOT, "data", "kg", "experimental")
HELD = {"val", "test", "left out"}
TRAINING_SOURCE = R + "dataset/song-split-2026-11-20/train"


def local(term):
    return str(term).rsplit("/", 1)[-1]


def main():
    with open(os.path.join(MUSIC, "songs.csv"), encoding="utf-8") as f:
        music = {s["song_key"]: s for s in csv.DictReader(f)}
    with open(os.path.join(SPLITS, "songs.csv"), encoding="utf-8") as f:
        split = {r["song_key"]: r["split"] for r in csv.DictReader(f)}
    with open(os.path.join(SPLITS, "artists.csv"), encoding="utf-8") as f:
        held_artists = {r["agent"] for r in csv.DictReader(f) if r["split"] in ("val", "test")}
    with open(os.path.join(SPLITS, "songs_report.json"), encoding="utf-8") as f:
        held_report = json.load(f)["held_out"]
    held_aesthetics = {URIRef(R + "aesthetic/" + a) for a in held_report["with_images"] + held_report["without_images"]}

    node = {k: song_credit(music[k])[3] for k in split}
    songs_out = {node[k] for k, sp in split.items() if sp in HELD}
    shared = songs_out & {node[k] for k, sp in split.items() if sp not in HELD}   # one node, two rows: it goes
    mbids = {mbid for k, sp in split.items() if sp in ("val", "test")
             for slug, mbid in credited(music[k]) if mbid and slug in held_artists}

    g = Graph()
    g.parse(KG)
    agents = {URIRef(R + "agent/" + a) for a in held_artists}
    agents |= {s for s, o in g.subject_objects(SKOS.exactMatch)
               if str(o).startswith(MB_ARTIST) and str(o)[len(MB_ARTIST):] in mbids}
    agents = {a for a in agents if (a, None, None) in g or (None, None, a) in g}
    songs_in_graph = {s for s in songs_out if (s, None, None) in g}
    assocs = {a for a in g.subjects(VIBE.withEntity, None) if g.value(a, VIBE.withEntity) in agents}
    drop = songs_in_graph | agents | assocs

    out = Graph()
    for prefix, ns in g.namespaces():
        out.bind(prefix, ns)
    removed = Counter()
    for t in g:
        if t[0] in drop or t[2] in drop:
            removed[local(t[1]).split("#")[-1]] += 1
        else:
            out.add(t)
    concepts = {c["label"]: c for c in read_sound()[0]}
    with open(os.path.join(SPLITS, "train_sound_links.csv"), encoding="utf-8") as f:
        training_links = list(csv.DictReader(f))
    added = sum(sound_link(out, r["aesthetic"], concepts[r["concept"]], "sound-training", TRAINING_SOURCE,
                           f"From its {r['songs']} training songs: average {r['its_mean']}, all training songs "
                           f"{r['all_mean']}.", r["weight"]) for r in training_links)
    os.makedirs(OUT, exist_ok=True)
    out.serialize(os.path.join(OUT, "aesthetics-kg.experimental.ttl"), format="turtle")

    # checks and report
    left = [s for s in songs_out if (s, None, None) in out or (None, None, s) in out]
    assert not left and not [a for a in agents if (a, None, None) in out or (None, None, a) in out]
    held_song_links = sum(1 for a in held_aesthetics for p in (VIBE.hasMember, VIBE.hasRelatedWork)
                          for o in out.objects(a, p) if (o, None, VIBE.Song) in out or "/song/" in str(o))
    assert held_song_links == 0, "a held-out aesthetic still links a song"
    report = {"source": os.path.relpath(KG, ROOT), "triples_before": len(g), "triples_after": len(out),
              "songs_removed": {sp: sum(1 for k, s in split.items() if s == sp and node[k] in songs_in_graph)
                                for sp in sorted(HELD)},
              "song_nodes_shared_with_a_kept_row": len(shared),
              "artists_removed": len(agents), "artist_list_associations_removed": len(assocs),
              "triples_removed_by_property": dict(removed.most_common()),
              "songs_left": len({s for s in out.subjects() if "/song/" in str(s)}),
              "training_sound_links_added": added,
              "wiki_sound_links": sum(1 for _ in out.subjects(VIBE.associationDimension, VIBE.genreDimension))
              + sum(1 for _ in out.subjects(VIBE.associationDimension, VIBE.soundDimension)) - added,
              "held_out_aesthetics": len(held_aesthetics),
              "held_out_aesthetics_artist_list_links_kept": sum(
                  1 for a in out.subjects(VIBE.forAesthetic, None)
                  if out.value(a, VIBE.forAesthetic) in held_aesthetics
                  and out.value(a, VIBE.associationDimension) == VIBE.musicDimension)}
    json.dump(report, open(os.path.join(OUT, "experimental_report.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
