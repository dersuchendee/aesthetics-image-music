"""Clean the Zenodo KG before embedding.

0. Ontology namespace. The Zenodo file (v2, July 2026) has its classes and
   properties under https://w3id.org/aesthetics-kg/ontology/; the Vibe Ontology
   and the live endpoint use https://w3id.org/vibe-ontology/. Every IRI in the
   old namespace is rewritten into the vibe one. The association dimensions
   (12,010 values of vibe:associationDimension, an object property) are strings
   holding the old IRI, here and on the live endpoint; they become vibe IRIs
   (vibe:colorDimension ...).
1. Duplicated YouTube channels. The published KG has most channels twice:
     resource/youtube-channel/{slug}  a vibe:YouTubeChannel  (RML mapping; hasMember, hasRelatedWork)
     resource/youtubechannel/{slug}   a vibe:YoutubeChannel  (a later step; hasMember, hasPlatform)
   The second form is rewritten into the first (the mapping's IRI pattern and
   class). resource/youtubechannel/ (empty slug) is removed: five Japanese-named
   channels collapsed into one node by slugification, which wrongly links
   kawaii and french-girly.
2. Other duplicates: nodes of the same class whose labels are equal ignoring
   case (platform/tiktok and location/digital/tiktok, channels slugified two
   ways, ...) are merged into the node with the most triples.
3. Agents without a type: resource/agent/ nodes get vibe:Agent (455 association
   targets, e.g. Lana Del Rey, had none).
4. Labels: a dangling "(" is dropped and an unclosed one closed ("Lana Del Rey ("
   becomes "Lana Del Rey").
5. Capitalisation of common-noun labels (Motif, Value, Activity, FoodItem,
   Color), in rdfs:label and skos:prefLabel: lowercase, as in most of the KG and
   in Wikidata, except words used as names elsewhere in the KG (Lana Del Rey,
   Arizona), acronyms and mixed case (Y2K, TikTok). Case-only variants on one
   node collapse into one label. Every change is listed in label_changes.csv.
6. Colours, from the checked list data/kg/colour_decisions.csv (written by
   colour_list.py; the model is described in COLOURS.md). Each vibe:Color node
   is kept, merged into another colour, turned into a vibe:ColorPalette (also a
   vibe:Collection, with its colours as vibe:hasMember and lightness,
   saturation, maxColours, harmony), a vibe:ColorEffect or a vibe:Motif, or
   dropped with its associations. Associations move to the surviving node (one
   per aesthetic and node); aesthetics also get vibe:hasColorPalette for their
   palettes. Colours get vibe:hexCode; new colours (the Monk skin tones of
   "nude") are added. Skipped when the decisions file is missing.
7. Music, from the wiki's music sections (data/music/, written by music/; see
   music/MUSIC.md). Songs become resource/song/{title}-by-{artist} (vibe:Song,
   vibe:hasArtist their credited artists, skos:exactMatch the MusicBrainz recording
   when identified), linked to their aesthetics with vibe:hasMember and
   vibe:hasRelatedWork. The published KG's title-only song nodes are removed: the
   wiki's current lists replace them, and songs the wiki no longer lists (removed by
   its editors, or on deleted pages) go (decided 17 November 2026). Artists are vibe:Agent nodes under
   resource/agent/ (existing ones reused), with vibe:hasRole vibe:artist and
   skos:exactMatch the MusicBrainz artist; the wiki's artist lists add an association
   with vibe:musicDimension. Songs whose title/artist order is unresolved, and listed
   artists not found in MusicBrainz, are held back for the manual check. Skipped when
   data/music/songs.csv is missing.
8. Motifs (see MOTIFS.md). Labels lose their quotation marks (", “ ”, and '...' around
   words; apostrophes stay), a leading or trailing "and" / "or" ("and cathedrals",
   'beer and "') left by the wiki's list splitting, and a final full stop ("dilapidated
   structures."); the motif "etc." is dropped with its links (decided 20 November 2026). A label
   whose slug changes moves the node to resource/motif/{new slug}, merged into the
   motif already there ("and wings" into wings); its associations move with it and
   their labels are rewritten. Then every motif gets vibe:isVisible true or false from
   the checked list data/kg/motif_decisions.csv (written by motif_list.py); without the
   file, only the labels are cleaned.

9. Sound concepts for S0 (decided 20 November 2026; terms in vibe_sound_terms.draft.ttl). The 26 concepts
   of music/sound_mapping.csv become resource/music-genre/{slug} (vibe:MusicGenre) and resource/sound/{slug}
   (vibe:SoundQuality), with skos:notation the AcousticBrainz feature they map to. Aesthetics link to them as
   to colours (vibe:hasMember plus a RepresentativeAssociation, dimension vibe:genreDimension or
   vibe:soundDimension) where their wiki text says so: data/music/wiki_sound_links.csv (llm_sound.py), only
   links whose quote was found in the text; the association keeps the quote and prov:wasDerivedFrom the wiki
   page. Links estimated from training songs go only into the experimental graph (splits/). Skipped when the
   mapping is missing.

Writes data/kg/aesthetics-kg.clean.ttl, clean_report.json and label_changes.csv.

Usage: ../.venv/bin/python clean_kg.py
"""
import csv
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict

from rdflib import RDF, RDFS, Graph, Literal, Namespace, URIRef
from rdflib.namespace import SKOS, XSD

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "data", "zenodo", "aesthetics-kg.ttl")
OUT = os.path.join(HERE, "..", "data", "kg")
VIBE = Namespace("https://w3id.org/vibe-ontology/")
OLD_ONTOLOGY = "https://w3id.org/aesthetics-kg/ontology/"
R = "https://w3id.org/aesthetics-kg/resource/"
OLD_NS, NEW_NS = R + "youtubechannel/", R + "youtube-channel/"
COLOUR_DECISIONS = os.path.join(OUT, "colour_decisions.csv")
MOTIF_DECISIONS = os.path.join(OUT, "motif_decisions.csv")
MUSIC = os.path.join(HERE, "..", "data", "music")
SOUND_MAPPING = os.path.join(HERE, "..", "music", "sound_mapping.csv")
WIKI_SOUND = os.path.join(MUSIC, "wiki_sound_links.csv")
PROV = Namespace("http://www.w3.org/ns/prov#")
# class -> (vibe class, association dimension, kind, kinds)
SOUND_CLASS = {"MusicGenre": (VIBE.MusicGenre, VIBE.genreDimension, "genre", "genres"),
               "SoundQuality": (VIBE.SoundQuality, VIBE.soundDimension, "sound quality", "sound qualities")}
MB_RECORDING, MB_ARTIST = "https://musicbrainz.org/recording/", "https://musicbrainz.org/artist/"
SONGS_HELD_BACK = {"both orders", "merged"}           # also any song whose order is still unknown
ARTISTS_KEPT = {"matched", "most recordings", "ambiguous", "song artist"}   # artist-list names found in MusicBrainz
# target -> (resource path, classes, association path, dimension, kind, kinds) of the surviving node
COLOUR_TARGETS = {
    "Color": ("color", [VIBE.Color], "color", VIBE.colorDimension, "color", "colors"),
    "ColorPalette": ("color-palette", [VIBE.ColorPalette, VIBE.Collection], "color", VIBE.colorDimension,
                     "color palette", "color palettes"),
    "ColorEffect": ("color-effect", [VIBE.ColorEffect], "color", VIBE.colorDimension, "color effect",
                    "color effects"),
    "Motif": ("motif", [VIBE.Motif], "motif", VIBE.motifDimension, "motif", "motifs"),
}
PALETTE_PROPERTIES = {"lightness": XSD.string, "saturation": XSD.string, "maxColours": XSD.positiveInteger,
                      "harmony": XSD.string}
EMPTY = URIRef(OLD_NS)
COMMON = {"Motif", "Value", "Activity", "FoodItem", "Color"}
NAMED = {"Agent", "Person", "Brand", "Platform", "DigitalPlace", "Location", "Film", "TVShow", "VideoGame",
         "Anime", "LiteraryWork", "Song", "Album", "Blog", "YouTubeChannel", "Podcast", "Artwork", "Aesthetic"}
SINGLE_WORD_NAMES = {"Platform", "DigitalPlace", "Location", "Person"}
ADJECTIVE = re.compile(r"(an|ese|ish|ic|i)$")
WORD = re.compile(r"\b[^\W\d_][\w'’\-]*")


def fix(term):
    if term == VIBE.YoutubeChannel:
        return VIBE.YouTubeChannel
    if isinstance(term, URIRef) and str(term).startswith(OLD_NS) and term != EMPTY:
        return URIRef(NEW_NS + str(term)[len(OLD_NS):])
    return term


def local(term):
    return str(term).rsplit("/", 1)[-1]


def to_vibe(g):
    """Rewrite the old ontology namespace into the vibe one; returns the new graph and the triples changed.
    Strings holding an old ontology IRI (the association dimensions) become vibe IRIs."""
    def term(t):
        return URIRef(VIBE + str(t)[len(OLD_ONTOLOGY):]) if str(t).startswith(OLD_ONTOLOGY) else t
    out = Graph()
    for prefix, ns in g.namespaces():
        if str(ns) != OLD_ONTOLOGY:
            out.bind(prefix, ns)
    out.bind("vibe", VIBE, override=True)
    changed = 0
    for s, p, o in g:
        new = (term(s), term(p), term(o))
        changed += new != (s, p, o)
        out.add(new)
    return out, changed


def merge_youtube(g):
    out = Graph()
    for prefix, ns in g.namespaces():
        out.bind(prefix, ns)
    dropped = [(s, p, o) for s, p, o in g if EMPTY in (s, o)]
    merged = {s for s, p, o in g for s in (s, o) if fix(s) != s and isinstance(s, URIRef) and s != VIBE.YoutubeChannel}
    for s, p, o in g:
        if EMPTY not in (s, o):
            out.add((fix(s), p, fix(o)))
    plain_labels = 0
    for node in {fix(m) for m in merged}:
        for o in list(out.objects(node, RDFS.label)):
            if isinstance(o, Literal) and o.language is None and (node, RDFS.label, Literal(str(o), lang="en")) in out:
                out.remove((node, RDFS.label, o))
                plain_labels += 1
    report = {
        "youtubechannel_nodes_rewritten": len(merged),
        "of_which_already_in_youtube_channel": sum(1 for n in {fix(m) for m in merged} if (n, None, None) in g),
        "plain_labels_dropped": plain_labels,
        "empty_slug_node_removed": {"triples": len(dropped),
                                    "labels": sorted(str(o) for s, p, o in dropped if p == RDFS.label),
                                    "linked_from": sorted({local(s) for s, p, o in dropped if o == EMPTY})},
    }
    return out, report


def merge_same_label(g):
    """Merge nodes of one class whose labels are equal ignoring case; keep the node with most triples."""
    groups = defaultdict(set)
    for s, o in g.subject_objects(RDFS.label):
        for c in g.objects(s, RDF.type):
            if local(c) != "RepresentativeAssociation":
                groups[(c, str(o).strip().lower())].add(s)
    size = lambda n: len(list(g.predicate_objects(n))) + len(list(g.subject_predicates(n)))
    rename, merges = {}, []
    for (c, label), nodes in sorted(groups.items()):
        if len(nodes) > 1:
            keep = min(nodes, key=lambda n: (-size(n), len(str(n)), str(n)))
            for n in nodes - {keep}:
                rename[n] = keep
                merges.append({"class": local(c), "label": label, "merged": str(n).split("resource/")[1],
                               "into": str(keep).split("resource/")[1]})
    for s, p, o in list(g):
        if s in rename or o in rename:
            g.remove((s, p, o))
            g.add((rename.get(s, s), p, rename.get(o, o)))
    return merges


def type_agents(g):
    nodes = {x for t in g for x in (t[0], t[2]) if isinstance(x, URIRef) and str(x).startswith(R + "agent/")}
    untyped = [n for n in nodes if not list(g.objects(n, RDF.type))]
    for n in untyped:
        g.add((n, RDF.type, VIBE.Agent))
    return len(untyped)


SMALL ={"and", "the", "for", "with", "from", "into", "of", "to", "in", "on", "a", "an", "at", "by", "or", "as", "e.g"}


def is_title(words):
    content = [w for w in words if len(w) >= 3 and w.lower() not in SMALL]
    return len(words) >= 2 and len(content) >= 2 and all(w[0].isupper() for w in content)


def name_words(g):
    """What counts as a name inside a common-noun label.

    words: capitalised mid-sentence in common-noun labels not written in Title
    Case, at least twice and more often than lowercase (Mediterranean, Shakespeare).
    spans: labels of named entities with several words (Lana Del Rey), one-word
    labels of platforms, places and persons (Tumblr, Paris), and other one-word
    names (Moncler) unless the word is also used in lowercase (apple).
    """
    upper, lower, spans, single = Counter(), Counter(), set(), set()
    for s, o in g.subject_objects(RDFS.label):
        text, classes = str(o).strip(), {local(c) for c in g.objects(s, RDF.type)}
        matches = list(WORD.finditer(text))
        if classes & NAMED and any(c.isupper() for c in text):
            if len(matches) > 1 or classes & SINGLE_WORD_NAMES:
                spans.add(text)
            elif len(matches) == 1:
                single.add(text)
        elif classes and classes <= COMMON and not is_title([m.group(0) for m in matches]):
            for m in matches:
                if text[:m.start()].strip():
                    (upper if m.group(0)[0].isupper() else lower)[m.group(0).lower()] += 1
    words = {w for w in upper if upper[w] >= 2 and upper[w] > lower[w]}
    spans |= {t for t in single if not lower[t.lower()]}
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(spans, key=len, reverse=True))) + r")(?!\w)")
    return words, pattern


def fix_parentheses(g):
    """Drop a dangling "(" at the end of a label and close an unclosed one (extraction residue)."""
    for s, p, o in list(g):
        if (p in (RDFS.label, SKOS.prefLabel) and isinstance(o, Literal)
                and (s, RDF.type, VIBE.RepresentativeAssociation) not in g):
            text = re.sub(r"\s*\($", "", str(o).rstrip())
            if text.count("(") > text.count(")"):
                text += ")"
            if text != str(o):
                g.remove((s, p, o))
                g.add((s, p, Literal(text, lang=o.language, datatype=o.datatype)))


def lowercase(text, names):
    words, spans = names
    protected = [m.span() for m in spans.finditer(text)]
    matches = list(WORD.finditer(text))
    title = is_title([m.group(0) for m in matches])
    out, pos = [], 0
    for i, m in enumerate(matches):
        w = m.group(0)
        first = not text[:m.start()].strip()
        nxt = matches[i + 1].group(0) if i + 1 < len(matches) else ""
        # "Mary Jane shoes", "New Age imagery": a capitalised second word continues a
        # name, unless it is a nationality-style adjective ("Tailored European suits")
        starts_name = first and not title and nxt[:1].isupper() and not ADJECTIVE.search(nxt)
        keep = (any(c.isupper() for c in w[1:]) or w.lower() in words or starts_name
                or any(a <= m.start() < b for a, b in protected))
        if not keep and w[0].isupper() and (first or title):
            w = w[0].lower() + w[1:]
        out += [text[pos:m.start()], w]
        pos = m.end()
    return "".join(out + [text[pos:]])


def normalise_labels(g):
    names = name_words(g)
    for node in sorted({s for c in COMMON for s in g.subjects(RDF.type, VIBE[c])}):
        for prop in (RDFS.label, SKOS.prefLabel):
            before = list(g.objects(node, prop))
            for lit in before:
                g.remove((node, prop, lit))
            for lit in before:
                g.add((node, prop, Literal(lowercase(str(lit), names), lang=lit.language, datatype=lit.datatype)))


def labels(g):
    out = defaultdict(set)
    for p in (RDFS.label, SKOS.prefLabel):
        for s, o in g.subject_objects(p):
            if (s, RDF.type, VIBE.RepresentativeAssociation) not in g:
                out[(s, p)].add(str(o))
    return out


def label_diff(g, before):
    after = labels(g)
    rows = []
    for (s, p) in sorted(set(before) | set(after)):
        if before.get((s, p), set()) != after.get((s, p), set()):
            rows.append({"node": str(s).split("resource/")[-1],
                         "class": "|".join(sorted(local(c) for c in g.objects(s, RDF.type))),
                         "property": local(p).split("#")[-1],
                         "before": " ¦ ".join(sorted(before.get((s, p), ()))),
                         "after": " ¦ ".join(sorted(after.get((s, p), ())))})
    return rows


def clean(g):
    g, renamed = to_vibe(g)
    out, report = merge_youtube(g)
    report["triples_moved_to_vibe_namespace"] = renamed
    merges = merge_same_label(out)
    typed = type_agents(out)
    before = labels(out)
    fix_parentheses(out)
    normalise_labels(out)
    changes = label_diff(out, before)
    two_pref = sum(1 for s in set(out.subjects(SKOS.prefLabel))
                   if max(Counter(o.language for o in out.objects(s, SKOS.prefLabel)).values()) > 1)
    report.update({
        "source": os.path.relpath(SRC, os.path.join(HERE, "..")),
        "triples_before": len(g), "triples_after": len(out),
        "same_label_merges": merges,
        "agents_typed": typed,
        "labels_with_parentheses_fixed": sum(1 for c in changes if c["before"].count("(") != c["after"].count("(")
                                             or c["before"].count(")") != c["after"].count(")")),
        "label_changes_by_class": dict(Counter(c["class"] for c in changes if c["property"] == "label")),
        "label_values_changed_on_nodes": len({c["node"] for c in changes}),
        "nodes_still_with_several_preflabels_per_language": two_pref,
        "youtube_channels_after": len(set(out.subjects(RDF.type, VIBE.YouTubeChannel))),
        "YoutubeChannel_left": len(set(out.subjects(RDF.type, VIBE.YoutubeChannel))),
    })
    return out, report, changes


def slug(label):
    """The KG's slugs: lowercase, bracketed parts dropped, other characters as hyphens."""
    return re.sub(r"[^a-z0-9]+", "-", re.sub(r"\(.*?\)", "", label.lower())).strip("-")


LATIN = str.maketrans({"ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "ß": "ss", "đ": "d", "Đ": "D",
                       "ł": "l", "Ł": "L", "ð": "d", "þ": "th", "ı": "i"})


def fold(label):
    """Accents dropped as in the rest of the KG ("Björk" -> "Bjork", "Beyoncé" -> "Beyonce")."""
    return "".join(c for c in unicodedata.normalize("NFKD", label.translate(LATIN)) if not unicodedata.combining(c))


def title_key(title):
    """A title for comparison: accents, case, punctuation and spaces ignored ("Can't hold us" = "Can’t Hold Us")."""
    return "".join(c for c in fold(title).casefold() if c.isalnum())


def music_slug(label):
    """slug() of the folded label. Letters slug() would drop (Cyrillic, Japanese: "Мемориал", "10年桜") add a short
    hash of the name, so that such songs and artists keep distinct, non-empty IRIs."""
    s = slug(fold(label))
    if not s or any(c.isalnum() and ord(c) > 127 for c in re.sub(r"\(.*?\)", "", fold(label))):
        s = (s + "-" if s else "") + hashlib.sha1(label.strip().casefold().encode()).hexdigest()[:8]
    return s


def read_colour_decisions(path=COLOUR_DECISIONS):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [dict(r, new=r["new"] == "yes") for r in csv.DictReader(f)]


def apply_colours(g, decisions):
    """Step 6: apply the checked colour list. Returns the new graph and a report."""
    rows = {d["label"]: d for d in decisions}
    surviving = {d["final_label"]: d for d in decisions if d["target"] != "drop" and not d["merge_into"]}

    def end(d):
        """Follow merges to the row whose node survives."""
        seen = []
        while d["merge_into"]:
            if d["label"] in seen:
                raise ValueError(f"merge loop: {seen}")
            seen.append(d["label"])
            d = surviving[d["merge_into"]]
        return d

    def node(d):
        d = end(d)
        return URIRef(f"{R}{COLOUR_TARGETS[d['target']][0]}/{slug(d['final_label'])}")

    def row(label):
        return rows.get(label) or surviving[label]

    def name(aesthetic):
        labels = [l for l in g.objects(aesthetic, RDFS.label) if getattr(l, "language", None) in ("en", None)]
        return str(labels[0]) if labels else local(aesthetic)

    old = {str(g.value(c, RDFS.label)): c for c in g.subjects(RDF.type, VIBE.Color)}
    unlisted = sorted(set(old) - set(rows))
    if unlisted:
        raise ValueError(f"colours missing from {COLOUR_DECISIONS}: {unlisted[:10]}")
    assocs = {a for c in old.values() for a in g.subjects(VIBE.withEntity, c)}
    touched = set(old.values()) | assocs
    out = Graph()
    for prefix, ns in g.namespaces():
        out.bind(prefix, ns)
    for t in g:
        if t[0] not in touched and t[2] not in touched:
            out.add(t)

    report = Counter()
    for label, c in old.items():
        d = rows[label]
        report["other_node_triples_dropped"] += sum(
            1 for p in g.predicates(c, None) if p not in (RDF.type, RDFS.label, SKOS.prefLabel))
        if d["target"] == "drop":
            report["nodes_dropped"] += 1
            report["associations_dropped"] += sum(1 for _ in g.subjects(VIBE.withEntity, c))
            continue
        report["nodes_merged"] += bool(d["merge_into"])
        e, n = end(d), node(d)
        _, _, assoc_path, dimension, kind, kinds = COLOUR_TARGETS[e["target"]]
        for s, p in g.subject_predicates(c):
            if p != VIBE.withEntity:
                out.add((s, p, n))
                if e["target"] == "ColorPalette" and p == VIBE.hasMember:
                    out.add((s, VIBE.hasColorPalette, n))
        for a in g.subjects(VIBE.withEntity, c):
            aesthetic = g.value(a, VIBE.forAesthetic)
            new = URIRef(f"{R}assoc/{assoc_path}/{local(aesthetic)}-{slug(e['final_label'])}")
            if (new, None, None) in out:
                report["associations_merged_as_duplicates"] += 1
                continue
            for p, o in g.predicate_objects(a):
                if p not in (RDFS.label, RDFS.comment, VIBE.withEntity, VIBE.associationDimension):
                    out.add((new, p, o))
            out.add((new, VIBE.withEntity, n))
            out.add((new, VIBE.associationDimension, dimension))
            out.add((new, RDFS.label, Literal(f"linking {name(aesthetic)} to {e['final_label']} ({kind})", lang="en")))
            out.add((new, RDFS.comment, Literal(f"Representative association linking {name(aesthetic)} to one of its "
                                                f"key {kinds}: {e['final_label']}.", lang="en")))

    for d in decisions:
        if d["target"] == "drop" or d["merge_into"]:
            continue
        n = node(d)
        for cls in COLOUR_TARGETS[d["target"]][1]:
            out.add((n, RDF.type, cls))
        if not list(out.objects(n, RDFS.label)):   # an existing node (motif camouflage) keeps its labels
            out.add((n, RDFS.label, Literal(d["final_label"], lang="en")))
            out.add((n, SKOS.prefLabel, Literal(d["final_label"], lang="en")))
        if d["target"] == "Color" and d["hex"]:
            out.add((n, VIBE.hexCode, Literal(d["hex"])))
            report["hex_codes"] += 1
        if d["new"]:
            out.add((n, RDFS.comment, Literal(f"From the {d['credit']}.", lang="en")))
            report["new_colours"] += 1
        for member in filter(None, (m.strip() for m in d["members"].split(","))):
            out.add((n, VIBE.hasMember, node(row(member))))
            report["palette_members"] += 1
        for prop in filter(None, (p.strip() for p in d["palette_properties"].split(";"))):
            key, value = (x.strip() for x in prop.split("="))
            out.add((n, VIBE[key], Literal(value, datatype=PALETTE_PROPERTIES[key])))
            report["palette_properties"] += 1
        report[d["target"]] += 1
    report["has_color_palette_links"] = sum(1 for _ in out.triples((None, VIBE.hasColorPalette, None)))
    report["triples_before"], report["triples_after"] = len(g), len(out)
    return out, dict(report)


def read_music(folder=MUSIC):
    """(songs, listed artists) from the music folder, or ([], []) when the songs are not there yet."""
    rows = []
    for name in ("songs.csv", "artists.csv"):
        path = os.path.join(folder, name)
        with open(path, newline="", encoding="utf-8") if os.path.exists(path) else open(os.devnull) as f:
            rows.append(list(csv.DictReader(f)))
    return rows


def song_credit(s):
    """(title, artist names, MusicBrainz artist IDs, node) of a row of songs.csv, as step 7 writes it."""
    matched = s["status"] == "matched"
    title = s["mb_title"] if matched and s["mb_title"] else s["title"]
    names = s["mb_artist_names"].split(";") if matched and s["mb_artist_ids"] else \
        [n.strip() for n in re.split(r"\s+(?:ft\.?|feat\.?|featuring)\s+", s["artist"], flags=re.I) if n.strip()]
    ids = s["mb_artist_ids"].split(";") if matched and s["mb_artist_ids"] else [""] * len(names)
    return title, names, ids, URIRef(R + "song/" + music_slug(title) + (f"-by-{music_slug(names[0])}" if names else ""))


def apply_music(g, songs, artists):
    """Step 7: songs, artists and their links from the wiki's music sections. Returns the graph and a report."""
    out = Graph()
    for prefix, ns in g.namespaces():
        out.bind(prefix, ns)
    for t in g:
        out.add(t)
    report = Counter()

    def agent(name, mbid=""):
        if not name.strip():
            return None
        node = URIRef(R + "agent/" + music_slug(name))
        known = {str(o) for o in out.objects(node, SKOS.exactMatch) if str(o).startswith(MB_ARTIST)}
        if mbid and known and MB_ARTIST + mbid not in known:   # a namesake ("BoA", "bôa"): its own node
            node = URIRef(f"{node}-{mbid[:8]}")
            report["namesake_agents"] += 1 if (node, RDF.type, None) not in out else 0
        if (node, RDF.type, None) not in out:
            out.add((node, RDF.type, VIBE.Agent))
            out.add((node, RDFS.label, Literal(name, lang="en")))
            out.add((node, SKOS.prefLabel, Literal(name, lang="en")))
            report["agents_added"] += 1
        out.add((node, VIBE.hasRole, VIBE.artist))
        if mbid:
            out.add((node, SKOS.exactMatch, URIRef(MB_ARTIST + mbid)))
        return node

    covered = set()   # (title key, aesthetic slug) that the wiki's music sections list
    listed = set()    # song nodes of the wiki's music sections
    for s in songs:
        if s["status"] in SONGS_HELD_BACK or s["order"] == "unknown":
            report["songs_held_back"] += 1
            continue
        matched = s["status"] == "matched"
        title, names, ids, song = song_credit(s)
        listed.add(song)
        if (song, RDF.type, VIBE.Song) not in out:
            out.add((song, RDF.type, VIBE.Song))
            out.add((song, RDFS.label, Literal(title, lang="en")))
            out.add((song, SKOS.prefLabel, Literal(title, lang="en")))
            report["songs_added"] += 1
        if matched:
            out.add((song, SKOS.exactMatch, URIRef(MB_RECORDING + s["mbid"])))
            report["songs_with_musicbrainz"] += 1
        for name, mbid in zip(names, ids):
            a = agent(name, mbid)
            if a is not None:
                out.add((song, VIBE.hasArtist, a))
        for aes in filter(None, s["aesthetics"].split(";")):
            aesthetic = URIRef(R + "aesthetic/" + aes)
            out.add((aesthetic, VIBE.hasMember, song))
            out.add((aesthetic, VIBE.hasRelatedWork, song))
            covered |= {(title_key(t), aes) for t in (title, s["title"])}

    gone = []   # old songs the wiki's music sections no longer list, with the aesthetics that lose them
    for old in sorted(set(g.subjects(RDF.type, VIBE.Song)) - listed):
        key = title_key(str(g.value(old, RDFS.label) or local(old)))
        lost = [a for a in (local(a) for a in g.subjects(VIBE.hasRelatedWork, old)) if (key, a) not in covered]
        if lost:
            report["old_songs_no_longer_listed"] += 1
            gone.append({"song": str(old), "label": str(g.value(old, RDFS.label) or ""), "aesthetics": lost})
        else:
            report["old_songs_replaced"] += 1
        for t in list(out.triples((old, None, None))) + list(out.triples((None, None, old))):
            out.remove(t)

    for r in artists:
        if r["status"] not in ARTISTS_KEPT:
            report["listed_artists_held_back"] += 1
            continue
        a = agent(r["mb_name"] or r["name"], r["mb_artist_id"])
        if a is None:
            report["listed_artists_without_name"] += 1
            continue
        aesthetic = URIRef(R + "aesthetic/" + r["aesthetic"])
        assoc = URIRef(f"{R}assoc/music/{r['aesthetic']}-{local(a)}")
        if (assoc, None, None) in out:
            continue
        name = next((str(l) for l in out.objects(aesthetic, RDFS.label)), r["aesthetic"])
        label = next((str(l) for l in out.objects(a, RDFS.label)), r["name"])
        out.add((aesthetic, VIBE.hasMember, a))
        out.add((assoc, RDF.type, VIBE.RepresentativeAssociation))
        out.add((assoc, VIBE.forAesthetic, aesthetic))
        out.add((assoc, VIBE.withEntity, a))
        out.add((assoc, VIBE.associationDimension, VIBE.musicDimension))
        out.add((assoc, RDFS.label, Literal(f"linking {name} to {label} (artist)", lang="en")))
        out.add((assoc, RDFS.comment, Literal(f"Representative association linking {name} to one of its key "
                                              f"artists: {label}.", lang="en")))
        report["artist_associations"] += 1
    report["agents_with_artist_role"] = len(set(out.subjects(VIBE.hasRole, VIBE.artist)))
    report["triples_before"], report["triples_after"] = len(g), len(out)
    return out, dict(report, old_songs_no_longer_listed_list=gone)


QUOTES = re.compile(r'["“”„«»]')
SINGLE_QUOTED = re.compile(r"(?<!\w)['‘’]([^'‘’]+)['‘’](?!\w)")   # 'urban decay'; not bloomin', farmers'
DANGLING = re.compile(r"^(?:(?:and|or|&)\s+)+|(?:\s+(?:and|or|&))+$", re.I)
FULL_STOP = re.compile(r"(?<=\w{4})\.$")   # "structures." but not "etc.", "Jr.", "U.S."
NOT_MOTIFS = {"etc."}


def clean_motif_label(label):
    """A motif label without quotation marks, a leading or trailing "and" / "or" and a final full stop."""
    text = SINGLE_QUOTED.sub(r"\1", QUOTES.sub("", label))
    text = re.sub(r"\s+", " ", text).strip(" ,;:")
    return FULL_STOP.sub("", DANGLING.sub("", text).strip(" ,;:")) or label


def read_motif_decisions(path=MOTIF_DECISIONS):
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {URIRef(R + r["node"]): r for r in csv.DictReader(f) if r["class"] == "Motif"}


def apply_motifs(g, decisions):
    """Step 8: clean the motif labels, merge the motifs whose slug changes, add vibe:isVisible."""
    report = Counter()
    drop = {m for m in g.subjects(RDF.type, VIBE.Motif)
            if any(str(l).strip().casefold() in NOT_MOTIFS for l in g.objects(m, RDFS.label))}
    report["motifs_dropped"] = len(drop)
    drop |= {a for m in set(drop) for a in g.subjects(VIBE.withEntity, m)}
    report["associations_dropped"] = len(drop) - report["motifs_dropped"]
    motifs = sorted(set(g.subjects(RDF.type, VIBE.Motif)) - drop)
    moved, labels = {}, {}   # old node -> new node; node -> {label property: cleaned labels}
    for m in motifs:
        changed = False
        for p in (RDFS.label, SKOS.prefLabel):
            kept = {}   # case-only variants collapse, an unchanged label first
            for l in sorted(g.objects(m, p), key=lambda l: clean_motif_label(str(l)) != str(l)):
                text = clean_motif_label(str(l))
                changed |= text != str(l)
                kept.setdefault(text.casefold(), Literal(text, lang=l.language, datatype=l.datatype))
            labels.setdefault(m, {})[p] = list(kept.values())
        if not changed:
            del labels[m]
            continue
        report["labels_cleaned"] += 1
        for l in map(str, g.objects(m, RDFS.label)):   # the label the node's slug was made from, brackets or not
            for make in (slug, lambda t: re.sub(r"[^a-z0-9]+", "-", t.lower()).strip("-")):
                new = make(clean_motif_label(l))
                if make(l) == local(m) and new and new != local(m):
                    moved[m] = URIRef(f"{R}motif/{new}")
    there = {n for n in moved.values() if (n, RDF.type, VIBE.Motif) in g}   # merged into a motif already there
    report["nodes_moved"], report["nodes_merged"] = len(moved), sum(1 for n in moved.values() if n in there)

    def name(aesthetic):
        ls = [l for l in g.objects(aesthetic, RDFS.label) if getattr(l, "language", None) in ("en", None)]
        return str(ls[0]) if ls else local(aesthetic)

    def label_of(n):
        return str(next(iter(labels[n][RDFS.label]), local(n))) if n in labels else \
            str(next(iter(g.objects(n, RDFS.label)), local(n)))

    assocs, renamed = {}, {}   # association -> its motif; old association -> new one (None: a duplicate, dropped)
    for m in sorted(set(moved) | set(labels)):
        for a in sorted(g.subjects(VIBE.withEntity, m)):
            assocs[a] = m
            if m in moved:
                new = URIRef(f"{R}assoc/motif/{local(g.value(a, VIBE.forAesthetic))}-{local(moved[m])}")
                renamed[a] = None if (new, None, None) in g or new in renamed.values() else new
    report["associations_moved"] = sum(1 for n in renamed.values() if n)
    report["associations_merged_as_duplicates"] = sum(1 for n in renamed.values() if n is None)

    out = Graph()
    for prefix, ns in g.namespaces():
        out.bind(prefix, ns)
    for s, p, o in g:
        if s in drop or o in drop or renamed.get(s, 0) is None or renamed.get(o, 0) is None:
            continue
        if s in labels and p in (RDFS.label, SKOS.prefLabel):
            continue
        if s in assocs and p in (RDFS.label, RDFS.comment):
            continue
        if s in moved and moved[s] in there and p in (RDF.type, RDFS.label, SKOS.prefLabel):
            continue   # the motif already there keeps its own labels
        out.add((renamed.get(s) or moved.get(s, s), p, renamed.get(o) or moved.get(o, o)))
    for m, cleaned in labels.items():
        if moved.get(m) not in there:
            for p, ls in cleaned.items():
                for l in ls:
                    out.add((moved.get(m, m), p, l))
    for a, m in assocs.items():
        if renamed.get(a, 0) is None:
            continue
        n, aesthetic = moved.get(m, m), g.value(a, VIBE.forAesthetic)
        label = label_of(n if n in there else m)
        out.add((renamed.get(a) or a, RDFS.label, Literal(f"linking {name(aesthetic)} to {label} (motif)", lang="en")))
        out.add((renamed.get(a) or a, RDFS.comment, Literal(f"Representative association linking {name(aesthetic)} "
                                                            f"to one of its key motifs: {label}.", lang="en")))

    if decisions:
        visible = {}   # surviving node -> its decision; a merged node takes the decision of the motif already there
        for m in filter(decisions.__contains__, motifs):
            n, v = moved.get(m, m), decisions[m]["visible"] == "yes"
            report["merges_with_other_decision"] += n in visible and visible[n] != v
            if n == m or n not in visible:
                visible[n] = v
        missing = sorted(set(out.subjects(RDF.type, VIBE.Motif)) - set(visible))
        if missing:
            raise ValueError(f"motifs missing from {MOTIF_DECISIONS}: {[local(m) for m in missing[:10]]}")
        for n, v in visible.items():
            out.add((n, VIBE.isVisible, Literal(v)))
        report["visible_true"] = sum(visible.values())
        report["visible_false"] = len(visible) - report["visible_true"]
        report["undecided_counted_as_false"] = sum(1 for d in decisions.values() if d["visible"] not in ("yes", "no"))
    report["motifs_after"] = len(set(out.subjects(RDF.type, VIBE.Motif)))
    report["triples_before"], report["triples_after"] = len(g), len(out)
    return out, dict(report, moved={str(m)[len(R):]: str(n)[len(R):] for m, n in sorted(moved.items())})


def read_sound(mapping=SOUND_MAPPING, links=WIKI_SOUND):
    """(the concepts of sound_mapping.csv, the wiki links whose quote was found), or ([], [])."""
    rows = []
    for path in (mapping, links):
        with open(path, newline="", encoding="utf-8") if os.path.exists(path) else open(os.devnull) as f:
            rows.append(list(csv.DictReader(f)))
    return rows[0], [r for r in rows[1] if r["verified"] == "yes"]


def sound_concepts(g, concepts):
    """Adds the concept nodes; returns {label: concept row}."""
    for c in concepts:
        n = URIRef(R + c["node"])
        g.add((n, RDF.type, SOUND_CLASS[c["class"]][0]))
        g.add((n, RDFS.label, Literal(c["label"], lang="en")))
        g.add((n, SKOS.prefLabel, Literal(c["label"], lang="en")))
        g.add((n, SKOS.notation, Literal(c["feature"] if c["rule"] == "probability" else f"{c['feature']} {c['rule']}")))
    return {c["label"]: c for c in concepts}


def sound_link(g, aesthetic, concept, path, source, note, weight=None):
    """Links an aesthetic (slug) to a sound concept (row) through a RepresentativeAssociation under
    resource/assoc/{path}/; False when the aesthetic is not in the graph."""
    a, n = URIRef(R + "aesthetic/" + aesthetic), URIRef(R + concept["node"])
    if (a, RDF.type, VIBE.Aesthetic) not in g:
        return False
    _, dimension, kind, kinds = SOUND_CLASS[concept["class"]]
    name = next((str(l) for l in g.objects(a, RDFS.label) if getattr(l, "language", None) in ("en", None)), aesthetic)
    assoc = URIRef(f"{R}assoc/{path}/{aesthetic}-{local(n)}")
    g.add((a, VIBE.hasMember, n))
    g.add((assoc, RDF.type, VIBE.RepresentativeAssociation))
    g.add((assoc, VIBE.forAesthetic, a))
    g.add((assoc, VIBE.withEntity, n))
    g.add((assoc, VIBE.associationDimension, dimension))
    g.add((assoc, RDFS.label, Literal(f"linking {name} to {concept['label']} ({kind})", lang="en")))
    g.add((assoc, RDFS.comment, Literal(f"Representative association linking {name} to one of its {kinds}: "
                                        f"{concept['label']}. {note}", lang="en")))
    g.add((assoc, PROV.wasDerivedFrom, URIRef(source)))
    if weight is not None:
        g.add((assoc, VIBE.associationWeight, Literal(str(weight), datatype=XSD.decimal)))
    return True


def apply_sound(g, concepts, wiki):
    """Step 9: the sound concepts and the aesthetics' links to them from their wiki text."""
    by_label = sound_concepts(g, concepts)
    report = Counter(concepts=len(concepts))
    for r in wiki:
        a = URIRef(R + "aesthetic/" + r["aesthetic"])
        page = g.value(a, VIBE.URL) or f"https://aesthetics.fandom.com/wiki/{r['aesthetic']}"
        ok = sound_link(g, r["aesthetic"], by_label[r["concept"]], "sound", page,
                        f'From the wiki: "{r["quote"]}" (extracted by {r["model"]}).')
        report["wiki_links" if ok else "wiki_links_without_aesthetic"] += 1
    report["aesthetics_with_wiki_links"] = len({r["aesthetic"] for r in wiki})
    report["triples_after"] = len(g)
    return g, dict(report)


def main():
    os.makedirs(OUT, exist_ok=True)
    g = Graph()
    g.parse(SRC, format="turtle")
    out, report, changes = clean(g)
    decisions = read_colour_decisions()
    if decisions:
        out, report["colours"] = apply_colours(out, decisions)
    else:
        report["colours"] = f"skipped: no {os.path.relpath(COLOUR_DECISIONS, os.path.join(HERE, '..'))}"
    songs, artists = read_music()
    if songs:
        out, report["music"] = apply_music(out, songs, artists)
    else:
        report["music"] = "skipped: no data/music/songs.csv"
    out, report["motifs"] = apply_motifs(out, read_motif_decisions())
    concepts, wiki = read_sound()
    if concepts:
        out, report["sound"] = apply_sound(out, concepts, wiki)
    else:
        report["sound"] = "skipped: no music/sound_mapping.csv"
    out.serialize(os.path.join(OUT, "aesthetics-kg.clean.ttl"), format="turtle")
    json.dump(report, open(os.path.join(OUT, "clean_report.json"), "w"), indent=2, ensure_ascii=False)
    with open(os.path.join(OUT, "label_changes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["node", "class", "property", "before", "after"])
        w.writeheader()
        w.writerows(changes)
    print(json.dumps({k: v for k, v in report.items() if k != "same_label_merges"}, indent=2, ensure_ascii=False))
    for m in report["same_label_merges"]:
        print("  merged", m["merged"], "->", m["into"])


if __name__ == "__main__":
    main()
