"""Music sections of the Aesthetics Wiki -> data/music/.

  fetch   the wikitext of every aesthetic page in the KG (its vibe:URL), 50 pages per
          request to the MediaWiki API, one request per second, cached in
          data/music/wikitext/ (nothing is fetched twice); pages renamed without a redirect
          (deleted_wiki_pages.csv, column moved_to) under their new title
  parse   the music sections of each page: songs ("Title" by Artist, Artist - "Title",
          several titles on one line: "A", "B" and "C" by Artist, ...), artist lists, and
          YouTube / Spotify / SoundCloud / Bandcamp links
          -> songs_raw.csv, artists_raw.csv, links_raw.csv. Pages no longer on the wiki
          are skipped: their music is dropped (decided 17 November 2026)

Usage: ../.venv/bin/python extract_wiki.py fetch|parse
"""
import csv
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

from rdflib import RDF, Graph, Namespace

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
KG = os.path.join(ROOT, "data", "kg", "aesthetics-kg.clean.ttl")
DATA = os.path.join(ROOT, "data", "music")
CACHE = os.path.join(DATA, "wikitext")
API = "https://aesthetics.fandom.com/api.php"
UA = "aesthetics-kg-research/0.1 (https://github.com/<repository>)"
VIBE = Namespace("https://w3id.org/vibe-ontology/")
BATCH = 50


def pages():
    """(aesthetic IRI, wiki title) for every aesthetic in the KG."""
    g = Graph()
    g.parse(KG)
    out = []
    for a in g.subjects(RDF.type, VIBE.Aesthetic):
        url = str(g.value(a, VIBE.URL))
        out.append((str(a), urllib.parse.unquote(url.split("/wiki/", 1)[1]).replace("_", " ")))
    return sorted(out, key=lambda x: x[1])


def renamed():
    """{KG title: new title} for pages the wiki renamed without leaving a redirect (deleted_wiki_pages.csv)."""
    path = os.path.join(DATA, "deleted_wiki_pages.csv")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["page"]: r["moved_to"] for r in csv.DictReader(f) if r["moved_to"]}


def request(titles):
    query = {"action": "query", "prop": "revisions", "rvprop": "content|ids|timestamp", "rvslots": "main",
             "redirects": 1, "format": "json", "formatversion": 2, "titles": "|".join(titles)}
    req = urllib.request.Request(API + "?" + urllib.parse.urlencode(query), headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def fetch():
    os.makedirs(CACHE, exist_ok=True)
    todo = pages()
    for i in range(0, len(todo), BATCH):
        path = os.path.join(CACHE, f"batch_{i // BATCH:03d}.json")
        if os.path.exists(path):
            continue
        titles = [t for _, t in todo[i:i + BATCH]]
        data = request(titles)
        json.dump({"titles": titles, "fetched": time.strftime("%Y-%m-%dT%H:%M:%S"), "response": data},
                  open(path, "w"), ensure_ascii=False)
        print(f"  batch {i // BATCH + 1}/{(len(todo) + BATCH - 1) // BATCH}: {len(data['query']['pages'])} pages")
        time.sleep(1)
    moved = renamed()
    path = os.path.join(CACHE, "renamed.json")   # sorts after the batches: replaces their empty answers
    if moved and not os.path.exists(path):
        data = request(list(moved.values()))
        json.dump({"titles": list(moved.values()), "requested": moved, "fetched": time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "response": data}, open(path, "w"), ensure_ascii=False)
        print(f"  renamed pages: {len(data['query']['pages'])}")


def wikitexts():
    """{requested title: (final title, revid, wikitext)} from the cache, following redirects and renames."""
    out = {}
    for name in sorted(os.listdir(CACHE)):
        batch = json.load(open(os.path.join(CACHE, name)))
        q = batch["response"]["query"]
        moved = {r["from"]: r["to"] for r in q.get("redirects", [])}
        moved.update({n["from"]: n["to"] for n in q.get("normalized", [])})
        kg_title = {new: old for old, new in batch.get("requested", {}).items()}
        by_title = {p["title"]: p for p in q["pages"]}
        for t in batch["titles"]:
            final = moved.get(moved.get(t, t), moved.get(t, t))
            p = by_title.get(final, {})
            rev = (p.get("revisions") or [{}])[0]
            out[kg_title.get(t, t)] = (final, rev.get("revid"), rev.get("slots", {}).get("main", {}).get("content", ""))
    return out


HEADING = re.compile(r"^(=+)\s*(.*?)\s*\1\s*$", re.M)
MUSIC_HEADING = re.compile(r"\b(music\w*|songs?|singles?|tracks?|playlists?|albums?|eps?|artists?|musicians?|bands?|"
                           r"singers?|rappers?|djs?|producers?|groups?|soundtracks?|listen\w*)\b", re.I)
NOT_MUSIC = re.compile(r"visual artist|album art|album cover|cover art|logo|musicals?\b|tattoo|make-?up", re.I)
SECTION_KIND = [("album", re.compile(r"\balbums?\b|\beps?\b|\brecords\b", re.I)),
                ("song", re.compile(r"\bsongs?\b|\bsingles?\b|\btracks?\b|music videos?|playlists?", re.I)),
                ("artist", re.compile(r"artists?|musicians?|bands?|singers?|rappers?|djs?|producers?|groups?", re.I))]
LINK = re.compile(r"\[(https?://\S+)(?:\s+([^\]]*))?\]")
LINK_HOSTS = {"youtube.com": "youtube", "youtu.be": "youtube", "spotify.com": "spotify", "soundcloud.com": "soundcloud",
              "bandcamp.com": "bandcamp", "metal-archives.com": "metal-archives", "music.apple.com": "apple-music"}
QUOTED = r"[\"“”]\s*(?:'')?(.+?)(?:'')?\s*[\"“”]"
ITALIC = r"''(?!')(.+?)''"
DASH = r"\s+[-–—]\s+"
FEAT = re.compile(r"\s+(?:ft\.?|feat\.?|featuring)\s+", re.I)
NOT_ARTIST = re.compile(r"^\d{4}s?$|\b(covers?|remix\w*|mix|live|version|edit|ost|soundtrack|instrumental|acoustic|"
                        r"demo|feat\.?|ft\.?|from|lyrics?|official|video|audio|slowed|reverb|sped|nightcore|era)\b", re.I)
MUSIC_WORD = re.compile(r"\b(music\w*|songs?|singles?|tracks?|playlists?|albums?|eps?|musicians?|bands?|singers?|"
                        r"rappers?|djs?|producers?|soundtracks?|listen\w*|composers?)\b", re.I)
GENRE_WORDS = re.compile(r"\b(rock|pop|punk|metal|wave|core|house|techno|jazz|hop|folk|soul|funk|disco|blues|trance|"
                         r"step|electro\w*|ambient|indie|grunge|emo|ska|reggae|country|music|genre|scene|r&b|edm)\b",
                         re.I)


def sections(text):
    """(heading, body, parent headings) of every section, the body running to the next heading of the same or
    higher level."""
    heads = list(HEADING.finditer(text))
    for i, m in enumerate(heads):
        end = next((n.start() for n in heads[i + 1:] if len(n.group(1)) <= len(m.group(1))), len(text))
        parents, level = [], len(m.group(1))
        for n in reversed(heads[:i]):
            if len(n.group(1)) < level:
                parents.insert(0, n.group(2).strip(" '"))
                level = len(n.group(1))
        yield m.group(2).strip(" '"), text[m.end():end], parents


def section_kind(heading):
    return next((kind for kind, rx in SECTION_KIND if rx.search(heading)), "music")


def about_music(heading, parents):
    """False for a bare "Artists" list outside any music heading: on art pages ("Cubism: Famous Artists") these
    are painters, sculptors or writers."""
    return section_kind(heading) != "artist" or any(MUSIC_WORD.search(h) or GENRE_WORDS.search(h)
                                                    for h in [heading] + parents)


def links_of(line):
    out = []
    for url, _ in LINK.findall(line):
        host = next((name for h, name in LINK_HOSTS.items() if h in url), None)
        if host:
            kind = "playlist" if ("list=" in url or "/playlist" in url) else "album" if "/album" in url else \
                "artist" if re.search(r"/(artist|channel|c|user|bands)/|/@", url) else "track"
            out.append((host, kind, url))
    for m in re.finditer(r"\{\{\s*(YouTube|OfficialPlaylist|Spotify)\s*\|([^}|]+)", line, re.I):
        out.append((m.group(1).lower(), "embed", m.group(2).strip()))
    return out


def plain(line):
    """The wikitext of a list item as plain text: links, templates, refs and markup removed (quotes kept)."""
    s = re.sub(r"<ref[^>]*/>|<ref.*?</ref>|<[^>]+>|\{\{.*?\}\}", "", line)
    s = LINK.sub(lambda m: m.group(2) or "", s)
    s = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", s)
    s = re.sub(r"'''", "", s).lstrip("*#: ").strip()
    return re.sub(r"\s+", " ", s)


def strip_note(text):
    """'Bow Wow (1982)' -> ('Bow Wow', '1982'); trailing brackets and sentence tails are notes. A bracket inside a
    word is part of the name: 'f(x)'."""
    note = []
    while True:
        m = re.search(r"(?:^|\s+|(?<=\W))\(([^()]*)\)\s*\.?$", text)
        if not m:
            break
        note.insert(0, m.group(1))
        text = text[:m.start()]
    return text.strip(" .,;"), "; ".join(note)


ONE_QUOTED = r"[\"“”][^\"“”]+[\"“”]"
TITLE_LIST = rf"{ONE_QUOTED}(?:\s*,?\s*(?:(?:and|&)\s+)?{ONE_QUOTED})+(?:\s*,?\s*etc\.?)?"


def title_list(line, kind):
    """A line naming several songs by one artist -> one dict per song (see parse_line), or [] for any other line:
    '"Criminal", "Paper Bag", and "I Want You To Love Me" by Fiona Apple', 'Weezer - "Island in the Sun",
    "Surf Wax America"', 'Hatsune Miku ("Ievan Polkka," "PoPiPo")', 'All songs by Lil Mariko ("Shiny," "Nasty", etc.)'."""
    text = plain(line).replace("''", "")
    for pattern, at in ((rf"^({TITLE_LIST})\s*,?\s*(?:by|{DASH})\s*(.+)$", 1),
                        (rf"^(.+?)(?:{DASH}|:\s+)({TITLE_LIST})\s*\.?$", 0),
                        (rf"^(?:[^\"“”()]*?\bsongs?\s+by\s+)?([^\"“”()]+?)\s*\(({TITLE_LIST})\)\s*\.?$", 0)):
        m = re.match(pattern, text)
        if m:
            artist, note = strip_note(m.group(at + 1))
            titles = [t.strip(" ,") for t in re.findall(r"[\"“”]([^\"“”]+)[\"“”]", m.group(2 - at))]
            return [dict(type="album" if kind == "album" else "song", title=t, artist=artist, order="title-artist",
                         note=note) for t in titles if t]
    return []


def parse_items(line, kind):
    """The songs, albums or artist named on one list item: several for a list of titles, else parse_line's one."""
    return title_list(line, kind) or [e for e in [parse_line(line, kind)] if e]


def parse_line(line, kind):
    """One list item -> dict(type, title, artist, order, note) or None. type: song, album (in an album section),
    song or album (a title in italics outside album and song sections: MusicBrainz decides), artist."""
    text = plain(line)
    if not text or len(text) > 220 or re.match(r"^[^\"“]{0,60}:\s", text):   # "Acid House: This subgenre ..."
        return None
    italic = re.search(ITALIC, text) and not re.search(QUOTED, text)
    work_type = "album" if kind == "album" else "song or album" if italic and kind != "song" else "song"
    m = re.match(rf"^{ITALIC}\s*,\s+(.+)$", text)   # ''Down Under'', Men at Work
    if m:
        artist, note = strip_note(m.group(2).replace("''", ""))
        return dict(type=work_type, title=m.group(1).strip(), artist=artist, order="title-artist", note=note)
    text = text.replace("''", "")
    m = re.match(rf"^{QUOTED}((?:\s*\([^()]*\))+)\s*(?:(?i:by)|de|{DASH})\s*(.+)$", text)   # "Title" (Remix) by Artist
    if m and len(strip_note(m.group(3))[0].split()) <= 6:
        artist, note = strip_note(m.group(3))
        return dict(type=work_type, title=m.group(1).strip(), artist=artist, order="title-artist",
                    note="; ".join(x for x in (m.group(2).strip(" ()").replace(") (", "; "), note) if x))
    for pattern, order in ((rf"^{QUOTED}(?:\s*(?i:by)|\s+de(?=\s)|{DASH}|\s*,)\s*(.+)$", "title-artist"),
                           (rf"^(.+?)(?:{DASH}|:\s+){QUOTED}(.*)$", "artist-title")):
        m = re.match(pattern, text)
        if m:
            title, artist = (m.group(1), m.group(2)) if order == "title-artist" else (m.group(2), m.group(1))
            artist, note = strip_note(artist if order == "title-artist" else artist + "")
            extra = m.group(3).strip() if order == "artist-title" else ""
            return dict(type=work_type, title=title.strip(), artist=artist, order=order,
                        note="; ".join(x for x in (note, strip_note(extra)[1] or extra.strip(" ()")) if x))
    m = re.match(rf"^{QUOTED}\s*(.*)$", text)
    if m:
        return dict(type=work_type, title=m.group(1).strip(), artist="", order="title-only",
                    note=m.group(2).strip(" ()-–"))
    body, note = strip_note(text)
    if re.search(DASH, body) and kind != "artist":
        a, b = re.split(DASH, body, maxsplit=1)
        if GENRE_WORDS.search(b) and "," in b:   # "Mephisto Walz - deathrock, gothic rock"
            return dict(type="artist", title="", artist=a.strip(), order="artist", note=b)
        return dict(type=work_type, title=a.strip(), artist=b.strip(), order="unknown", note=note)
    m = re.match(r"^(.+)\s+by\s+(.+)$", body)
    if m and kind != "artist":
        return dict(type=work_type, title=m.group(1).strip(), artist=m.group(2).strip(), order="title-artist",
                    note=note)
    if kind == "song" and note and ";" not in note and not NOT_ARTIST.search(note):   # Hidden in the Sand (Tally Hall)
        return dict(type=work_type, title=body, artist=note, order="title-artist", note="")
    if len(body.split()) <= 6 and not re.search(r"[.!?:;]\s|\betc\b", body):
        return dict(type="artist", title="", artist=body, order="artist", note=note)
    return None


def parse():
    w = wikitexts()
    aesthetic_of = dict((t, a) for a, t in pages())
    songs, artists, links = [], [], []
    for title, (final, revid, text) in sorted(w.items()):
        if not text:   # the page is gone (deleted_wiki_pages.csv): its music goes too
            continue
        source = f"wiki rev {revid}"
        for heading, body, parents in sections(text):
            if not MUSIC_HEADING.search(heading) or NOT_MUSIC.search(heading):
                continue
            kind = section_kind(heading)
            for line in body.splitlines():
                if not line.strip().startswith(("*", "#")):
                    continue
                base = {"aesthetic": aesthetic_of[title], "page": final or title, "section": heading,
                        "under": " > ".join(parents),
                        "about_music": "yes" if about_music(heading, parents) else "unclear",
                        "source": source, "line": line.strip()[:300]}
                found = links_of(line)
                for host, link_kind, url in found:
                    links.append(dict(base, host=host, kind=link_kind, url=url))
                if found and all(k == "playlist" for _, k, _ in found):   # a playlist, not a song or artist
                    continue
                for entry in parse_items(line, kind):
                    if entry["type"] != "artist" and not re.search(r"\w", entry["title"]):
                        continue
                    credit = FEAT.split(entry["artist"])
                    row = dict(base, type=entry["type"], title=entry["title"], artist=entry["artist"],
                               primary_artist=credit[0].strip(), order=entry["order"], note=entry["note"],
                               maybe_genre="yes" if entry["type"] == "artist" and GENRE_WORDS.search(entry["artist"])
                               else "")
                    (artists if entry["type"] == "artist" else songs).append(row)
    os.makedirs(DATA, exist_ok=True)
    for name, rows in (("songs_raw.csv", songs), ("artists_raw.csv", artists), ("links_raw.csv", links)):
        with open(os.path.join(DATA, name), "w", newline="", encoding="utf-8") as f:
            w_ = csv.DictWriter(f, fieldnames=list(rows[0]))
            w_.writeheader()
            w_.writerows(rows)
    print(f"songs/albums {len(songs)}, artists {len(artists)}, links {len(links)} -> {DATA}")


if __name__ == "__main__":
    {"fetch": fetch, "parse": parse}[sys.argv[1]]()
