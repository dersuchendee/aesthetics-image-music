"""Tests for the KG cleaning (graph/clean_kg.py) on toy graphs."""
import os
import sys

import pytest

from rdflib import RDF, RDFS, Graph, Literal, URIRef
from rdflib.namespace import SKOS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "graph"))

from clean_kg import (EMPTY, NEW_NS, OLD_NS, OLD_ONTOLOGY, PROV, R, VIBE, apply_colours, apply_motifs,  # noqa: E402
                      apply_music, apply_sound, clean, clean_motif_label, lowercase, music_slug, name_words, slug,
                      sound_link)



def test_old_namespace_moves_to_vibe():
    g = Graph()
    goth, skull = URIRef(R + "aesthetic/gothic"), URIRef(R + "motif/skull")
    g.add((goth, RDF.type, URIRef(OLD_ONTOLOGY + "Aesthetic")))
    g.add((goth, URIRef(OLD_ONTOLOGY + "hasMember"), skull))
    g.add((skull, RDF.type, VIBE.Motif))
    assoc = URIRef(R + "assoc/motif/gothic-skull")
    g.add((assoc, URIRef(OLD_ONTOLOGY + "associationDimension"), Literal(OLD_ONTOLOGY + "motifDimension")))
    out, report, _ = clean(g)
    assert (goth, RDF.type, VIBE.Aesthetic) in out and (goth, VIBE.hasMember, skull) in out
    assert (assoc, VIBE.associationDimension, VIBE.motifDimension) in out
    assert not [t for t in out if any(str(x).startswith(OLD_ONTOLOGY) for x in t)]
    assert report["triples_moved_to_vibe_namespace"] == 3


def test_merge_drop_and_labels():
    g = Graph()
    goth, kawaii = URIRef(R + "aesthetic/gothic"), URIRef(R + "aesthetic/kawaii")
    old, new, only_old = URIRef(OLD_NS + "chan"), URIRef(NEW_NS + "chan"), URIRef(OLD_NS + "solo")
    g.add((old, RDF.type, VIBE.YoutubeChannel))
    g.add((old, RDFS.label, Literal("chan")))
    g.add((new, RDF.type, VIBE.YouTubeChannel))
    g.add((new, RDFS.label, Literal("chan", lang="en")))
    g.add((goth, VIBE.hasMember, old))
    g.add((goth, VIBE.hasPlatform, old))
    g.add((goth, VIBE.hasMember, new))
    g.add((goth, VIBE.hasRelatedWork, new))
    g.add((only_old, RDF.type, VIBE.YoutubeChannel))
    g.add((only_old, RDFS.label, Literal("solo")))
    g.add((kawaii, VIBE.hasMember, EMPTY))
    g.add((EMPTY, RDFS.label, Literal("サンリオ")))

    out, report, _ = clean(g)
    assert set(out.subjects(RDF.type, VIBE.YouTubeChannel)) == {new, URIRef(NEW_NS + "solo")}
    assert not set(out.subjects(RDF.type, VIBE.YoutubeChannel))
    assert set(out.predicates(goth, new)) == {VIBE.hasMember, VIBE.hasPlatform, VIBE.hasRelatedWork}
    assert set(out.objects(new, RDFS.label)) == {Literal("chan", lang="en")}
    assert set(out.objects(URIRef(NEW_NS + "solo"), RDFS.label)) == {Literal("solo")}
    assert (kawaii, VIBE.hasMember, EMPTY) not in out and not list(out.predicate_objects(EMPTY))
    assert report["youtubechannel_nodes_rewritten"] == 2 and report["of_which_already_in_youtube_channel"] == 1


def node(g, path, cls, *labels):
    n = URIRef(R + path)
    g.add((n, RDF.type, VIBE[cls]))
    for label in labels:
        g.add((n, RDFS.label, Literal(label, lang="en")))
        g.add((n, SKOS.prefLabel, Literal(label, lang="en")))
    return n


def test_duplicates_agents_brackets_and_case():
    g = Graph()
    goth = URIRef(R + "aesthetic/gothic")
    platform = node(g, "platform/tiktok", "Platform", "TikTok")
    g.add((goth, VIBE.hasPrimaryPlatform, platform))
    node(g, "location/digital/tiktok", "Platform", "tiktok")
    lana = URIRef(R + "agent/lana-del-rey")
    g.add((lana, RDFS.label, Literal("Lana Del Rey (", lang="en")))
    g.add((goth, VIBE.hasMember, lana))
    cars = node(g, "motif/luxury-cars", "Motif", "Luxury cars", "luxury cars")
    listen = node(g, "activity/listening-to-lana", "Activity", "Listening to Lana Del Rey")
    tea = node(g, "activity/drinking-tea", "Activity", "Drinking Tea")
    scooter = node(g, "motif/scooters", "Motif", "Motor scooters (Vespa")

    out, report, changes = clean(g)
    assert not list(out.predicate_objects(URIRef(R + "location/digital/tiktok")))
    assert (lana, RDF.type, VIBE.Agent) in out
    assert set(out.objects(lana, RDFS.label)) == {Literal("Lana Del Rey", lang="en")}
    assert set(out.objects(cars, SKOS.prefLabel)) == {Literal("luxury cars", lang="en")}
    assert set(out.objects(listen, RDFS.label)) == {Literal("listening to Lana Del Rey", lang="en")}
    assert set(out.objects(tea, RDFS.label)) == {Literal("drinking tea", lang="en")}
    assert set(out.objects(scooter, RDFS.label)) == {Literal("motor scooters (Vespa)", lang="en")}
    assert {c["node"] for c in changes} >= {"motif/luxury-cars", "agent/lana-del-rey", "activity/drinking-tea"}


def test_lowercase_rules():
    g = Graph()
    node(g, "agent/hk", "Agent", "Hello Kitty")
    node(g, "platform/tumblr", "Platform", "Tumblr")
    node(g, "brand/apple", "Brand", "Apple")
    node(g, "brand/moncler", "Brand", "Moncler")
    for i, label in enumerate(["Classic Mediterranean food", "cooking Mediterranean dishes", "red apple slices"]):
        node(g, f"motif/m{i}", "Motif", label)
    names = name_words(g)
    cases = {
        "Snowball Fights": "snowball fights",
        "Browsing Tumblr": "browsing Tumblr",
        "Hello Kitty stickers": "Hello Kitty stickers",
        "Apple picking": "apple picking",
        "Moncler": "Moncler",
        "Eating Mediterranean food": "eating Mediterranean food",
        "Mary Jane shoes": "Mary Jane shoes",
        "Tailored European suits": "tailored European suits",
        "Y2K fashion": "Y2K fashion",
    }
    assert {t: lowercase(t, names) for t in cases} == cases


def test_apply_colours():
    g = Graph()
    goth, emo = URIRef(R + "aesthetic/gothic"), URIRef(R + "aesthetic/emo")
    g.add((goth, RDFS.label, Literal("Gothic", lang="en")))
    g.add((emo, RDFS.label, Literal("Emo", lang="en")))
    camouflage = URIRef(R + "motif/camouflage")
    g.add((camouflage, RDF.type, VIBE.Motif))
    g.add((camouflage, RDFS.label, Literal("camouflage", lang="en")))

    def colour(aesthetic, label):
        c = URIRef(R + "color/" + slug(label))
        g.add((c, RDF.type, VIBE.Color))
        g.add((c, RDFS.label, Literal(label, lang="en")))
        g.add((aesthetic, VIBE.hasMember, c))
        a = URIRef(R + "assoc/color/" + str(aesthetic).rsplit("/", 1)[1] + "-" + slug(label))
        g.add((a, RDF.type, VIBE.RepresentativeAssociation))
        g.add((a, VIBE.forAesthetic, aesthetic))
        g.add((a, VIBE.withEntity, c))
        g.add((a, VIBE.associationDimension, VIBE.colorDimension))
        g.add((a, RDFS.label, Literal(f"linking {aesthetic} to {label} (color)", lang="en")))
        return c

    for aesthetic, label in [(goth, "black"), (goth, "blacks"), (emo, "blacks"), (goth, "all of them"),
                             (emo, "pastel pink"), (emo, "pastels"), (goth, "metallic"), (emo, "camo"),
                             (goth, "nude")]:
        colour(aesthetic, label)
    row = dict(merge_into="", members="", palette_properties="", new=False, credit="", hex="")
    decisions = [
        dict(row, label="black", final_label="black", target="Color", hex="#000000"),
        dict(row, label="blacks", final_label="blacks", target="Color", merge_into="black"),
        dict(row, label="all of them", final_label="all of them", target="drop"),
        dict(row, label="pastel pink", final_label="pastel pink", target="Color", hex="#ffbacd"),
        dict(row, label="pastels", final_label="pastels", target="ColorPalette", members="pastel pink",
             palette_properties="lightness=high"),
        dict(row, label="metallic", final_label="metallic", target="ColorEffect"),
        dict(row, label="camo", final_label="camouflage", target="Motif"),
        dict(row, label="nude", final_label="nude", target="ColorPalette", members="monk skin tone 01"),
        dict(row, label="monk skin tone 01", final_label="monk skin tone 01", target="Color", hex="#f6ede4",
             new=True, credit="Monk Skin Tone Scale"),
    ]
    out, report = apply_colours(g, decisions)

    black, blacks = URIRef(R + "color/black"), URIRef(R + "color/blacks")
    assert (black, VIBE.hexCode, Literal("#000000")) in out and not list(out.triples((blacks, None, None)))
    assert {s for s in out.subjects(VIBE.hasMember, black)} == {goth, emo}
    goth_black = list(out.subjects(VIBE.withEntity, black))
    assert len([a for a in goth_black if (a, VIBE.forAesthetic, goth) in out]) == 1   # black + blacks: one left
    assert report["associations_merged_as_duplicates"] == 1 and report["nodes_merged"] == 1

    junk = URIRef(R + "color/all-of-them")
    assert not [t for t in out if junk in t] and report["nodes_dropped"] == 1 and report["associations_dropped"] == 1

    pastels = URIRef(R + "color-palette/pastels")
    assert {(pastels, RDF.type, VIBE.ColorPalette), (pastels, RDF.type, VIBE.Collection),
            (pastels, VIBE.hasMember, URIRef(R + "color/pastel-pink")), (emo, VIBE.hasColorPalette, pastels),
            (emo, VIBE.hasMember, pastels)} <= set(out)
    assert str(out.value(pastels, VIBE.lightness)) == "high"
    assoc = URIRef(R + "assoc/color/emo-pastels")
    assert out.value(assoc, VIBE.withEntity) == pastels
    assert str(out.value(assoc, RDFS.label)) == "linking Emo to pastels (color palette)"

    assert (URIRef(R + "color-effect/metallic"), RDF.type, VIBE.ColorEffect) in out
    camo_assoc = URIRef(R + "assoc/motif/emo-camouflage")
    assert out.value(camo_assoc, VIBE.associationDimension) == VIBE.motifDimension
    assert out.value(camo_assoc, VIBE.withEntity) == camouflage and (emo, VIBE.hasMember, camouflage) in out
    assert len(list(out.objects(camouflage, RDFS.label))) == 1

    tone = URIRef(R + "color/monk-skin-tone-01")
    assert (URIRef(R + "color-palette/nude"), VIBE.hasMember, tone) in out
    assert out.value(tone, VIBE.hexCode) == Literal("#f6ede4") and report["new_colours"] == 1
    assert not [t for t in out if URIRef(R + "color/nude") in t]


@pytest.mark.parametrize("label,expected", [
    ("and cathedrals", "cathedrals"), ('beer and "', "beer"), ('" "Go to Hell"', "Go to Hell"),
    ('"Wolf" haircut', "Wolf haircut"), ("general 'urban decay'", "general urban decay"),
    ("letter 'N'", "letter N"), ("bloomin' onions", "bloomin' onions"), ('"lads\' mags', "lads' mags"),
    ("'32 deuce coupe", "'32 deuce coupe"), ("rock and roll", "rock and roll"), ("and", "and"),
    ("dilapidated structures.", "dilapidated structures"), ("and anthemion (palmette) patterns.", "anthemion (palmette) patterns"),
    ("etc.", "etc."), ("U.S.", "U.S."),
])
def test_clean_motif_label(label, expected):
    assert clean_motif_label(label) == expected


def test_apply_motifs():
    g = Graph()
    goth, emo = URIRef(R + "aesthetic/gothic"), URIRef(R + "aesthetic/emo")
    g.add((goth, RDFS.label, Literal("Gothic", lang="en")))
    g.add((emo, RDFS.label, Literal("Emo", lang="en")))

    def motif(aesthetic, label, *more):
        m = URIRef(R + "motif/" + slug(label))
        g.add((m, RDF.type, VIBE.Motif))
        for l in (label, *more):
            g.add((m, RDFS.label, Literal(l, lang="en")))
            g.add((m, SKOS.prefLabel, Literal(l, lang="en")))
        g.add((aesthetic, VIBE.hasMember, m))
        a = URIRef(R + "assoc/motif/" + str(aesthetic).rsplit("/", 1)[1] + "-" + slug(label))
        g.add((a, RDF.type, VIBE.RepresentativeAssociation))
        g.add((a, VIBE.forAesthetic, aesthetic))
        g.add((a, VIBE.withEntity, m))
        g.add((a, VIBE.associationDimension, VIBE.motifDimension))
        g.add((a, RDFS.label, Literal(f"linking {aesthetic} to {label} (motif)", lang="en")))
        return m

    wings, and_wings = motif(goth, "wings"), motif(goth, "and wings")
    motif(emo, "and wings")   # the same node, also linked from emo
    cathedrals, sun, skull = motif(goth, "and cathedrals"), motif(emo, '"sun"', "sun"), motif(goth, "skull")
    moss, etc = motif(goth, "moss", "moss."), motif(emo, "etc.")
    decisions = {m: {"visible": v} for m, v in [(wings, "yes"), (and_wings, "no"), (cathedrals, "yes"),
                                                 (sun, "yes"), (skull, "?"), (moss, "yes"), (etc, "no")]}
    out, report = apply_motifs(g, decisions)

    assert not [t for t in out if and_wings in t or cathedrals in t]
    new_cathedrals = URIRef(R + "motif/cathedrals")
    assert {str(l) for l in out.objects(new_cathedrals, RDFS.label)} == {"cathedrals"}
    assert (goth, VIBE.hasMember, new_cathedrals) in out
    assert str(out.value(URIRef(R + "assoc/motif/gothic-cathedrals"), RDFS.label)) == "linking Gothic to cathedrals (motif)"
    assert {str(l) for l in out.objects(wings, RDFS.label)} == {"wings"} and {goth, emo} <= set(out.subjects(VIBE.hasMember, wings))
    emo_assoc = URIRef(R + "assoc/motif/emo-wings")
    assert out.value(emo_assoc, VIBE.withEntity) == wings and out.value(emo_assoc, VIBE.forAesthetic) == emo
    assert not list(out.triples((URIRef(R + "assoc/motif/gothic-and-wings"), None, None)))
    assert report["associations_merged_as_duplicates"] == 1 and report["nodes_merged"] == 1   # gothic had both
    assert [str(l) for l in out.objects(sun, RDFS.label)] == ["sun"] and len(list(out.objects(sun, SKOS.prefLabel))) == 1
    assert out.value(wings, VIBE.isVisible) == Literal(True) and out.value(new_cathedrals, VIBE.isVisible) == Literal(True)
    assert out.value(skull, VIBE.isVisible) == Literal(False) and report["undecided_counted_as_false"] == 1
    assert report["merges_with_other_decision"] == 1   # "and wings" no, wings yes: wings keeps its own
    assert [str(l) for l in out.objects(moss, RDFS.label)] == ["moss"]
    assert not [t for t in out if etc in t or URIRef(R + "assoc/motif/emo-etc") in t]
    assert report["motifs_dropped"] == 1 and report["associations_dropped"] == 1
    assert len({m for m in out.subjects(RDF.type, VIBE.Motif)}) == 5


def test_music_slug_folds_accents_and_keeps_other_scripts_apart():
    assert music_slug("Beyoncé") == "beyonce" and music_slug("Björk") == "bjork" and music_slug("MØ") == "mo"
    assert music_slug("Lana Del Rey") == slug("Lana Del Rey")
    cyrillic, japanese = music_slug("Мемориал"), music_slug("10年桜")
    assert len(cyrillic) == 8 and japanese.startswith("10-") and cyrillic != music_slug("ПМК")
    assert music_slug("Мемориал") == music_slug("мемориал")


def test_apply_music():
    g = Graph()
    doomer, emo = URIRef(R + "aesthetic/doomer"), URIRef(R + "aesthetic/emo")
    g.add((doomer, RDFS.label, Literal("Doomer", lang="en")))
    lana = URIRef(R + "agent/lana-del-rey")
    g.add((lana, RDF.type, VIBE.Agent))
    old, gone = URIRef(R + "song/1990"), URIRef(R + "song/only-in-old-kg")
    for song, aesthetic in ((old, doomer), (gone, emo)):
        g.add((song, RDF.type, VIBE.Song))
        g.add((aesthetic, VIBE.hasMember, song))
        g.add((aesthetic, VIBE.hasRelatedWork, song))
    base = dict(order="title-artist", mbid="", mb_title="", mb_artist_ids="", mb_artist_names="")
    songs = [
        dict(base, title="1990", artist="Soviet Soviet", aesthetics="doomer", status="matched", mbid="m1",
             mb_title="1990", mb_artist_ids="a1", mb_artist_names="Soviet Soviet"),
        dict(base, title="Ride", artist="Lana Del Rey ft. Someone", aesthetics="doomer;emo", status="unmatched"),
        dict(base, title="ZZ Top", artist="La Grange", aesthetics="emo", status="unmatched", order="unknown"),
        dict(base, title="X", artist="Y", aesthetics="emo", status="both orders"),
        dict(base, title="Eat You Up", artist="BoA", aesthetics="emo", status="matched", mbid="m2",
             mb_title="Eat You Up", mb_artist_ids="boa-singer", mb_artist_names="BoA"),
        dict(base, title="Duvet", artist="bôa", aesthetics="emo", status="matched", mbid="m3",
             mb_title="Duvet", mb_artist_ids="boa-band", mb_artist_names="bôa"),
    ]
    artists = [dict(aesthetic="emo", name="Lana Del Rey", mb_name="Lana Del Rey", mb_artist_id="a2", status="matched"),
               dict(aesthetic="emo", name="Metal", mb_name="", mb_artist_id="", status="genre"),
               dict(aesthetic="emo", name="Bonobo", mb_name="Bonobo", mb_artist_id="a3", status="most recordings"),
               dict(aesthetic="emo", name="Gustav Klimt", mb_name="", mb_artist_id="", status="not music")]
    out, report = apply_music(g, songs, artists)

    s1990 = URIRef(R + "song/1990-by-soviet-soviet")
    soviet = URIRef(R + "agent/soviet-soviet")
    assert {(s1990, RDF.type, VIBE.Song), (s1990, VIBE.hasArtist, soviet), (doomer, VIBE.hasRelatedWork, s1990),
            (s1990, SKOS.exactMatch, URIRef("https://musicbrainz.org/recording/m1")),
            (soviet, VIBE.hasRole, VIBE.artist), (soviet, SKOS.exactMatch, URIRef("https://musicbrainz.org/artist/a1"))
            } <= set(out)
    assert not list(out.triples((old, None, None))) and not list(out.triples((None, None, old)))   # replaced
    assert not list(out.triples((gone, None, None))) and not list(out.triples((None, None, gone)))  # not listed
    assert report["old_songs_replaced"] == 1 and report["old_songs_no_longer_listed"] == 1

    ride = URIRef(R + "song/ride-by-lana-del-rey")
    assert {(ride, VIBE.hasArtist, lana), (ride, VIBE.hasArtist, URIRef(R + "agent/someone"))} <= set(out)
    assert not list(out.triples((ride, SKOS.exactMatch, None))) and report["songs_held_back"] == 2

    assoc = URIRef(R + "assoc/music/emo-lana-del-rey")
    assert out.value(assoc, VIBE.associationDimension) == VIBE.musicDimension and (emo, VIBE.hasMember, lana) in out
    assert report["listed_artists_held_back"] == 2 and (lana, RDF.type, VIBE.Agent) in out
    bonobo = URIRef(R + "agent/bonobo")
    assert (bonobo, SKOS.exactMatch, URIRef("https://musicbrainz.org/artist/a3")) in out
    assert len(list(out.objects(lana, RDFS.label))) == 0   # an existing agent keeps its own labels

    singer, band = URIRef(R + "agent/boa"), URIRef(R + "agent/boa-boa-band")   # namesakes stay apart
    assert (URIRef(R + "song/eat-you-up-by-boa"), VIBE.hasArtist, singer) in out
    assert (URIRef(R + "song/duvet-by-boa"), VIBE.hasArtist, band) in out and report["namesake_agents"] == 1


def test_apply_sound():
    g = Graph()
    metal = URIRef(R + "aesthetic/nu-metal")
    g.add((metal, RDF.type, VIBE.Aesthetic))
    g.add((metal, RDFS.label, Literal("Nu-Metal", lang="en")))
    g.add((metal, VIBE.URL, Literal("https://aesthetics.fandom.com/wiki/Nu-Metal")))
    concepts = [{"node": "music-genre/rock", "label": "rock", "class": "MusicGenre", "feature": "hl.genre_rosamerica.roc",
                 "rule": "probability"},
                {"node": "sound/slow-tempo", "label": "slow tempo", "class": "SoundQuality", "feature": "rhythm.bpm",
                 "rule": "< 100"}]
    wiki = [{"aesthetic": "nu-metal", "concept": "rock", "quote": "heavy metal and alternative rock", "model": "m"},
            {"aesthetic": "gone", "concept": "rock", "quote": "x", "model": "m"}]
    out, report = apply_sound(g, concepts, wiki)
    rock, slow = URIRef(R + "music-genre/rock"), URIRef(R + "sound/slow-tempo")
    assert (rock, RDF.type, VIBE.MusicGenre) in out and str(out.value(slow, SKOS.notation)) == "rhythm.bpm < 100"
    assoc = URIRef(R + "assoc/sound/nu-metal-rock")
    assert (metal, VIBE.hasMember, rock) in out and out.value(assoc, VIBE.associationDimension) == VIBE.genreDimension
    assert str(out.value(assoc, PROV.wasDerivedFrom)) == "https://aesthetics.fandom.com/wiki/Nu-Metal"
    assert "heavy metal and alternative rock" in str(out.value(assoc, RDFS.comment))
    assert report["wiki_links"] == 1 and report["wiki_links_without_aesthetic"] == 1
    assert sound_link(out, "nu-metal", concepts[1], "sound-training", R + "dataset/train", "From 27 songs.", "0.185")
    trained = URIRef(R + "assoc/sound-training/nu-metal-slow-tempo")
    assert float(out.value(trained, VIBE.associationWeight)) == 0.185
    assert out.value(trained, VIBE.associationDimension) == VIBE.soundDimension
