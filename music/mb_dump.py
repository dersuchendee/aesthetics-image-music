"""Local MusicBrainz lookups from the canonical data dump, instead of the search web service.

MusicBrainz's search service sheds load (HTTP 503, "x-ratelimit-who: search-shed") for hours at
a time; on 16 November 2026 it answered about three requests a minute, which would have taken
days for the wiki's songs and artist names. The canonical data dump (CC0,
https://data.metabrainz.org/pub/musicbrainz/canonical_data/) holds the same recordings:

  canonical_musicbrainz_data.csv    one row per recording group (one artist credit, one recording
                                    name): its canonical recording, the canonical release, and the
                                    release's rank ("score", lower = more canonical)
  canonical_recording_redirect.csv  the other recordings of each group (singles, compilations,
                                    reissues filed under the same title and credit)

One pass over the 32 million rows keeps
  - the recordings whose title is one the wiki names, bracketed versions and spaces ignored
    (squash(core())), by any artist, and those whose title starts with it and whose credit
    contains a wanted artist (near matches such as "Ghost Town (Live)");
  - the names under which each artist is credited alone, with the number of recordings, for the
    artist lists and for the names of co-credited artists;
  - for titles the wiki writes in italics, the number of tracks of each release of that name by
    the wanted artist (a release with several tracks is an album, not a single).
The result is cached in data/music/mb_dump_index.pkl until the wanted titles or names change.

Recordings come as dicts shaped like the web service's (id, title, artist-credit), plus credit
(the full credit text), release, score and canonical.
"""
import csv
import hashlib
import os
import pickle
import re
import sys
import time
from collections import Counter, defaultdict

from match_musicbrainz import DATA, JOINS, core, main_artist, norm, squash

DUMP_NAME = "musicbrainz-canonical-dump-20261103-080003"
DUMP = os.path.join(DATA, "mb_canonical", DUMP_NAME, "canonical")
INDEX = os.path.join(DATA, "mb_dump_index.pkl")
csv.field_size_limit(sys.maxsize)


def rough(s):
    """A cheap first look at a release name, to compare with squash(core()) keys (and "the" + key): ASCII names with
    case, punctuation and spaces dropped and brackets cut off; other names in full."""
    if not s.isascii():
        return squash(core(s))
    return re.sub(r"[\W_]+", "", s.split(" (")[0].split(" [")[0].casefold().replace("&", "and"))


class Dump:
    def __init__(self, titles, names, albums=None):
        """titles: {title core: set of wanted artist norms}; names: norms of listed artist names; albums: like titles,
        for the italic titles (all squashed)."""
        self.recs = defaultdict(list)        # title core -> recordings with that core title
        self.near = defaultdict(list)        # title core -> recordings starting with it, by a wanted artist
        self.alternates = defaultdict(list)  # canonical recording id -> the other recordings of its group
        self.names = defaultdict(Counter)    # artist id -> {name credited alone: recordings}
        self.by_name = defaultdict(dict)     # listed name norm -> {artist id: recordings}
        self.tracks = {}                     # (release core, artist norm) -> most tracks on a release of that name
        self.build(titles, names, albums or {})

    def build(self, titles, names, albums):
        single = Counter()                   # (artist id, name) -> recordings credited to it alone
        tracks = Counter()                   # (release core, artist norm, release id) -> tracks
        first_look = set(albums) | {"the" + t for t in albums}
        with open(os.path.join(DUMP, "canonical_musicbrainz_data.csv"), newline="", encoding="utf-8") as f:
            rows = csv.reader(f)
            next(rows)
            for i, row in enumerate(rows, 1):
                if i % 5_000_000 == 0:
                    print(f"  {i:,} recordings read", flush=True)
                ids, credit, title = row[2], row[3], row[7]
                if "," not in ids:
                    single[ids, credit] += 1
                if first_look and rough(row[5]) in first_look:
                    r = squash(core(row[5]))
                    for a in albums.get(r, ()):
                        if a and a in squash(norm(credit)):
                            tracks[r, a, row[4]] += 1
                n = norm(title)
                c = squash(core(title) if re.search(r"[\(\[]|\s[-–]\s", title) else n)
                if c in titles:
                    self.recs[c].append(row)
                    continue
                words = n.split()
                for k in range(1, len(words)):
                    t = "".join(words[:k])
                    if len(t) > 3 and t in titles and any(a and a in squash(norm(credit)) for a in titles[t]):
                        self.near[t].append(row)
                        break
        for (r, a, _), k in tracks.items():
            self.tracks[r, a] = max(self.tracks.get((r, a), 0), k)
        for (aid, name), k in single.items():
            key = squash(norm(name))
            if key in names:
                self.by_name[key][aid] = self.by_name[key].get(aid, 0) + k
        # names only for the artists the lookups need: on the kept recordings and in the lists
        kept = [row for rs in list(self.recs.values()) + list(self.near.values()) for row in rs]
        wanted = {a for row in kept for a in row[2].split(",")} | {a for ids in self.by_name.values() for a in ids}
        for (aid, name), k in single.items():
            if aid in wanted:
                self.names[aid][name] += k
        del single
        kept = {row[6] for row in kept}
        with open(os.path.join(DUMP, "canonical_recording_redirect.csv"), newline="", encoding="utf-8") as f:
            rows = csv.reader(f)
            next(rows)
            for rid, canonical, _ in rows:
                if canonical in kept and rid != canonical:
                    self.alternates[canonical].append(rid)
        self.names = dict(self.names)
        self.recs = {t: [self.recording(r) for r in rs] for t, rs in self.recs.items()}
        self.near = {t: [self.recording(r) for r in rs] for t, rs in self.near.items()}
        self.alternates = dict(self.alternates)
        self.by_name = dict(self.by_name)

    def name(self, aid):
        """The name an artist is most often credited under alone."""
        names = self.names.get(aid)
        return names.most_common(1)[0][0] if names else ""

    def recording(self, row):
        ids = row[2].split(",")
        parts = [p for p in JOINS.split(row[3]) if p] if len(ids) > 1 else [row[3]]
        credited = parts if len(parts) == len(ids) else [self.name(a) for a in ids]
        return {"id": row[6], "title": row[7], "credit": row[3], "release": row[5], "score": int(row[9] or 0),
                "canonical": True,
                "artist-credit": [{"name": n, "joinphrase": "", "artist": {"id": a, "name": self.name(a) or n}}
                                  for n, a in zip(credited, ids)]}

    def search(self, title, artist):
        """Recordings with the title's core, by any artist; with near titles when an artist is given."""
        t = squash(core(title))
        return list(self.recs.get(t, [])) + (list(self.near.get(t, [])) if artist else [])

    def with_alternates(self, recs):
        """The recordings plus the other recordings of their groups (same credit and title)."""
        out = list(recs)
        for r in recs:
            out += [dict(r, id=a, canonical=False) for a in self.alternates.get(r["id"], [])]
        return out

    def album_tracks(self, title, artist):
        """The most tracks on one release with this title by this artist (0: no such release)."""
        return self.tracks.get((squash(core(title)), squash(norm(main_artist(artist)))), 0)

    def artist_candidates(self, name):
        """[(artist id, name, recordings)] credited alone under this name, most recordings first."""
        found = self.by_name.get(squash(norm(name)), {})
        return sorted(((a, self.name(a), k) for a, k in found.items()), key=lambda x: (-x[2], x[0]))


def load(titles, names, albums=None):
    """The index for these titles, names and italic titles: from the cache, or one pass over the dump."""
    albums = albums or {}
    key = hashlib.sha1(repr((DUMP_NAME, sorted((t, sorted(a)) for t, a in titles.items()), sorted(names),
                             sorted((t, sorted(a)) for t, a in albums.items()))).encode()).hexdigest()
    if os.path.exists(INDEX):
        with open(INDEX, "rb") as f:
            cached_key, dump = pickle.load(f)
        if cached_key == key:
            return dump
    start = time.time()
    print(f"reading the MusicBrainz canonical dump ({DUMP_NAME}) for {len(titles)} titles and {len(names)} names",
          flush=True)
    dump = Dump(titles, names, albums)
    print(f"  done in {time.time() - start:.0f} s", flush=True)
    with open(INDEX, "wb") as f:
        pickle.dump((key, dump), f)
    return dump
