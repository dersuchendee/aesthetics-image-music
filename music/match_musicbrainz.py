"""Identify the wiki's songs in MusicBrainz and check AcousticBrainz coverage -> data/music/.

1. Songs: the song rows of songs_raw.csv grouped by normalised title and main artist
   (accents, case, punctuation, "&"/"and" and a leading "the" ignored). Rows whose
   order is unknown ("ZZ Top - La Grange") are kept apart and tried both ways round.
2. MusicBrainz: the recordings with the song's title, from the canonical data dump
   (mb_dump.py; one pass, no web requests) or, with --api, from the search web service
   (one search per song, two for an unknown order, cached in data/music/mb_cache/).
   A recording matches when its title (bracketed versions such as "(Remastered 2011)"
   ignored, but not remixes, live, acoustic and other versions the wiki did not name)
   and one of its credited artists equal the wiki's; non-Latin scripts are compared as
   they are. Status:
     matched        at least one recording matches
     loose          only a near match (artist name contained in the credit, or the
                    title differs by a bracketed part): check by hand
     both orders    an unknown-order row matches both ways round: check by hand
     ambiguous      no artist was given and the title exists: check by hand
     unmatched      nothing by this artist (the note names who else recorded the title)
3. AcousticBrainz: the number of submissions for every matching recording, and for the
   other recordings of the same group in the dump (bulk count, 25 recordings per
   request). The song's recording is the one with the most AcousticBrainz submissions,
   then MusicBrainz's canonical recording and release order (with --api: the earliest
   release), then the lowest MBID: a rule that does not look at the song's aesthetics.
4. Titles in italics outside album and song sections ("song or album" in songs_raw.csv):
   some pages italicise songs (''Boss Bitch'' by Doja Cat), most italicise albums. Such a
   title is a song when it matches a recording by the artist and the artist has no release
   of that name with 4 or more tracks (title tracks: ''Pornography'' by The Cure stays an
   album); otherwise an album, and albums are not kept. Listed in italic_titles.csv.
5. Checks: the near matches, songs without artist and "both orders" songs are listed in
   songs_to_check.csv (review_lists.py turns it into songs_to_check.xlsx). Their decisions
   are applied here: by hand (song_decisions.csv, from the spreadsheet) or, where the hand
   check is empty, by a language model (llm_decisions.csv, llm_check.py; only answers given
   with high confidence). right: the recording is the song (status matched); wrong: it is
   not (unmatched, no recording); not a song: dropped; an artist: the title is looked up
   again with that artist (a model's artist counts only when MusicBrainz has the title by it).
6. Duplicates: songs whose chosen recordings coincide are merged; the merges are
   listed for review.

Writes songs.csv (one row per song), songs_to_check.csv, song_review.csv (rows to check by
hand), italic_titles.csv and match_summary.json.

Usage: ../.venv/bin/python match_musicbrainz.py [--limit N] [--api]   (songs), then
       ../.venv/bin/python match_musicbrainz.py artists [--api]       (artist lists; uses songs.csv)
"""
import csv
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "music")
MB_CACHE = os.path.join(DATA, "mb_cache")
AB_CACHE = os.path.join(DATA, "ab_cache")
UA = "aesthetics-kg-research/0.1 (https://github.com/<repository>)"
MB = "https://musicbrainz.org/ws/2/recording/"
AB = "https://acousticbrainz.org/api/v1/count"
FEAT = re.compile(r"\s+(?:ft\.?|feat\.?|featuring|with)\s+.*$", re.I)
JOINS = re.compile(r"\s+(?:&|and|x|×|feat\.?|ft\.?|featuring|with|vs\.?|presents|pres\.)\s+|\s*,\s+|\s+/\s+", re.I)
LUCENE = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')
_last = {"mb": 0.0, "ab": 0.0}


def norm(s):
    """Accents, case, apostrophes and punctuation ignored, any script kept ("Мало" stays "мало")."""
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch)).casefold()
    s = re.sub(r"[’'`]", "", s).replace("&", " and ")
    s = re.sub(r"[\W_]+", " ", s).strip()
    return re.sub(r"^the\s+", "", s)


def squash(s):
    """A normalised string with spaces ignored too: '9pm' = '9 PM', 'foodhouse' = 'food house'."""
    return s.replace(" ", "")


def query_text(s):
    """Typographic hyphens and quotes as plain ASCII, so the search finds them."""
    return re.sub(r"[‐‑‒–—]", "-", s).replace("’", "'").replace("“", '"').replace("”", '"')


SAME_VERSION = re.compile(r"^(?:(?:\d{4}|remaster\w*|digital(?:ly)?|radio|single|album|lp|original|version|edit|"
                          r"mono|stereo|explicit|clean|deluxe|bonus|track|mix|from|feat|ft|featuring|with)\b\W*)+$")
GUEST = re.compile(r"^(?:feat|ft|featuring|with|from)\b", re.I)


def other_version(rec_title, wanted):
    """A remix, live, acoustic, new vocal... version the wiki did not ask for. Only remasters, edits,
    album/single versions, years and guest or source credits ("feat. X", "from Y") count as the same song."""
    wanted_words = set(norm(wanted).split())
    for a, b in re.findall(r"[\(\[](.*?)[\)\]]|\s[-–]\s(.*)$", rec_title):
        extra = (a or b).strip()
        if not extra or GUEST.match(extra) or set(norm(extra).split()) <= wanted_words:
            continue
        if extra.lower().endswith("mix") and not re.search(r"original|album|single|radio", extra, re.I):
            return True
        if not SAME_VERSION.match(norm(extra)):
            return True
    return False


def core(title):
    """Title without bracketed versions and dash suffixes: 'Song (Remastered 2011) - Live' -> 'song'."""
    t = re.sub(r"\s*[\(\[].*?[\)\]]", "", title)
    t = re.sub(r"\s+[-–]\s+.*(remaster|version|mix|edit|live|mono|stereo).*$", "", t, flags=re.I)
    return norm(t)


def main_artist(credit):
    return FEAT.sub("", credit).strip()


def get(url, kind):
    """GET with cache and rate limit (MusicBrainz 1/s, AcousticBrainz 10/s)."""
    cache = MB_CACHE if kind == "mb" else AB_CACHE
    path = os.path.join(cache, hashlib.sha1(url.encode()).hexdigest() + ".json")
    if os.path.exists(path):
        return json.load(open(path))["data"]
    wait = (1.3 if kind == "mb" else 0.12) - (time.time() - _last[kind])
    if wait > 0:
        time.sleep(wait)
    backoff = (10, 20, 40, 60, 60, 60)   # MusicBrainz answers 503 when it throttles
    for attempt in range(len(backoff) + 1):
        _last[kind] = time.time()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < len(backoff):
                time.sleep(backoff[attempt])
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == len(backoff):
                raise
            time.sleep(backoff[attempt])
    os.makedirs(cache, exist_ok=True)
    json.dump({"url": url, "fetched": time.strftime("%Y-%m-%dT%H:%M:%S"), "data": data}, open(path, "w"))
    return data


def escape(s):
    return LUCENE.sub(r"\\\1", s)


def search(title, artist):
    """Recordings for a title and artist; retried without brackets when nothing is found."""
    recs = []
    for t in dict.fromkeys([query_text(title), query_text(re.sub(r"\s*[\(\[].*?[\)\]]", "", title)).strip()]):
        if not t:
            continue
        q = 'recording:"' + escape(t) + '"'
        if artist:
            q += ' AND artist:"' + escape(query_text(artist)) + '"'
        url = MB + "?" + urllib.parse.urlencode({"query": q, "fmt": "json", "limit": 50})
        recs = get(url, "mb").get("recordings", [])
        if recs:
            break
    return recs


def credit_names(rec):
    return [c.get("name") or c.get("artist", {}).get("name", "") for c in rec.get("artist-credit", [])] + \
        [c.get("artist", {}).get("name", "") for c in rec.get("artist-credit", [])]


def credit_text(rec):
    """The whole artist credit as written: 'DJ Snake feat. Bipolar Sunshine'."""
    return rec.get("credit") or "".join(c.get("name", "") + c.get("joinphrase", "") for c in rec.get("artist-credit", []))


def rank(rec):
    """Order among equally covered recordings: earliest release (web service), then MusicBrainz's canonical
    recording and release (dump)."""
    return rec.get("first-release-date") or "9999", 0 if rec.get("canonical", True) else 1, rec.get("score", 0)


def judge(recs, title, artist):
    """(exact, loose, other-artist) recordings for a wanted title and artist."""
    t, a = squash(core(title)), squash(norm(main_artist(artist))) if artist else ""
    # "Grimes & HANA": every artist the wiki names is credited
    parts = {squash(norm(p)) for p in JOINS.split(main_artist(artist)) if norm(p)} if artist else set()
    exact, loose, other = [], [], []
    for r in recs:
        same_title = squash(core(r.get("title", ""))) == t and not other_version(r.get("title", ""), title)
        near_title = not same_title and squash(norm(r.get("title", ""))).startswith(t) and len(t) > 3
        names = [squash(norm(n)) for n in credit_names(r) if n]
        full = squash(norm(credit_text(r)))
        same_artist = bool(a) and (a in names or full == a or len(parts) > 1 and parts <= set(names))
        near_artist = bool(a) and not same_artist and (a in full or any(len(n) > 3 and n in a for n in names))
        if same_title and same_artist:
            exact.append(r)
        elif (same_title and near_artist) or (near_title and same_artist):
            loose.append(r)
        elif same_title:
            other.append(r)
    return exact, loose, other


def describe(r):
    return f"{r.get('title')} | {credit_text(r)} | {r.get('first-release-date') or r.get('release', '')} | {r['id']}"


def others(recs):
    """Who else recorded the title: the four credits with most recordings of it."""
    credits = Counter(credit_text(r) for r in recs)
    return " / ".join(f"{c} ({k})" for c, k in credits.most_common(4)) + \
        (f" and {len(credits) - 4} more" if len(credits) > 4 else "")


def ab_counts(mbids):
    out = {}
    for i in range(0, len(mbids), 25):
        chunk = mbids[i:i + 25]
        data = get(AB + "?" + urllib.parse.urlencode({"recording_ids": ";".join(chunk)}), "ab")
        for m in chunk:
            out[m] = (data.get(m) or {}).get("count", 0)
    return out


def load_rows():
    with open(os.path.join(DATA, "songs_raw.csv"), encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["type"] in ("song", "song or album")]


def group(rows):
    """Songs: {key: dict(title, artist, order, type, rows)}; unknown-order rows keyed by the unordered pair. type is
    "song or album" when every row has the title in italics."""
    songs = {}
    for r in rows:
        if r["order"] == "unknown":
            key = ("?",) + tuple(sorted((core(r["title"]), norm(main_artist(r["artist"])))))
        else:
            key = (core(r["title"]), norm(main_artist(r["artist"])))
        s = songs.setdefault(key, {"title": r["title"], "artist": r["artist"], "order": r["order"], "type": r["type"],
                                   "rows": []})
        s["rows"].append(r)
        if r["type"] == "song":
            s["type"] = "song"
    return songs


def wanted(songs, kind=None):
    """{title core: set of artist norms}, spaces squashed, for every way round a song is tried (only the songs of
    this type, if given)."""
    titles = defaultdict(set)
    for s in songs.values():
        if kind and s["type"] != kind:
            continue
        tries = [(s["title"], s["artist"])] + ([(s["artist"], s["title"])] if s["order"] == "unknown" else [])
        for t, a in tries:
            if core(t):
                titles[squash(core(t))].add(squash(norm(main_artist(a))) if a else "")
    return dict(titles)


def listed_names():
    with open(os.path.join(DATA, "artists_raw.csv"), encoding="utf-8") as f:
        return {squash(norm(r["artist"])) for r in csv.DictReader(f) if norm(r["artist"])}


def load_dump():
    from mb_dump import load
    songs = group(load_rows())
    return load(wanted(songs), listed_names(), wanted(songs, "song or album"))


ALBUM_TRACKS = 4


def song_or_album(status, tracks):
    """An italic title: (is it a song, why). tracks: the artist's most tracks on a release of that name, or None
    when unknown (the web service)."""
    if status != "matched":
        return False, "album: no recording of this title by this artist"
    if tracks is None:
        return False, "album: releases not checked (web service)"
    if tracks >= ALBUM_TRACKS:
        return False, f"album: a release of this name with {tracks} tracks by this artist"
    return True, "song: a recording by this artist" + (f", releases of this name have {tracks} track(s)" if tracks
                                                      else ", no release of this name")


TO_CHECK = ("loose", "ambiguous", "both orders")
LLM_ACCEPT = {"high"}   # the model's answers applied without a hand check


def load_decisions():
    """{song key: dict(decision, artist, by, note)}: the model's accepted answers, then the hand decisions over them."""
    out = {}
    for name in ("llm_decisions.csv", "song_decisions.csv"):
        path = os.path.join(DATA, name)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                by = r.get("model") or "hand"
                if by != "hand" and r["confidence"] not in LLM_ACCEPT:
                    continue
                # a hand row always replaces the model's answer, even with a note alone (= keep the song as it is)
                if by == "hand" or r["decision"] in ("right", "wrong", "not a song") or r["artist"].strip():
                    out[r["song_key"]] = {"decision": r["decision"], "artist": r["artist"].strip(), "by": by,
                                          "note": r.get("note") or r.get("reason") or ""}
    return out


def apply_decision(song, d, found, search=search):
    """A song to check after its decision (identify()'s answer, found, changed), or None when the decision changes
    nothing. d: one of load_decisions()."""
    status, title, artist, recs, why = found
    tag = f"checked ({d['by']}): "
    if d["decision"] == "not a song":
        return "not a song", title, artist, [], tag + "not a song"
    if d["artist"] and norm(d["artist"]) != norm(artist):
        again = identify(dict(song, title=title, artist=d["artist"], order="title-artist"), search)
        if again[0] == "matched" or d["by"] == "hand":
            return again[:4] + (tag + f"artist {d['artist']}" + (f"; {again[4]}" if again[4] else ""),)
        return None
    if d["decision"] == "right" and recs:
        return "matched", title, artist, recs, tag + "right; " + why
    if d["decision"] == "wrong":
        return "unmatched", title, artist, [], tag + "wrong; " + why
    return None


def identify(song, search=search):
    title, artist = song["title"], song["artist"]
    tries = [(title, artist)] if song["order"] != "unknown" else [(title, artist), (artist, title)]
    results = []
    for t, a in tries:
        recs = search(t, main_artist(a)) if a else search(t, "")
        results.append((t, a, *judge(recs, t, a), recs))
    found = [r for r in results if r[2]]
    if song["order"] == "unknown" and len(found) == 2:
        t, a, exact, loose, other, _ = found[0]
        return "both orders", t, a, exact, f"both ways round: {describe(found[0][2][0])} / {describe(found[1][2][0])}"
    if found:
        t, a, exact, loose, other, _ = found[0]
        return "matched", t, a, exact, ""
    with_loose = [r for r in results if r[3]]
    if with_loose:
        t, a, exact, loose, other, _ = with_loose[0]
        return "loose", t, a, loose, "near match: " + " / ".join(describe(r) for r in loose[:3])
    with_other = [r for r in results if r[4]]
    if with_other:
        t, a, exact, loose, other, _ = with_other[0]
        if not a:
            return "ambiguous", t, a, [], "no artist given; the title is by " + others(other)
        return "unmatched", title, artist, [], "not by this artist; the title is by " + others(other)
    return "unmatched", title, artist, [], ""


def main():
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    songs = group(load_rows())
    keys = sorted(songs)[:limit] if limit else sorted(songs)
    if "--api" in sys.argv:
        lookup, expand, source = search, list, "MusicBrainz search web service"
        tracks = lambda title, artist: None
    else:
        dump = load_dump()
        lookup, expand, source = dump.search, dump.with_alternates, "MusicBrainz canonical data dump " + \
            dump_date()
        tracks = dump.album_tracks
    print(f"{len(load_rows())} song rows -> {len(songs)} songs; looking up {len(keys)} ({source})", flush=True)
    decisions = load_decisions()

    def pick(recs):
        recs = sorted(expand(recs), key=lambda r: (rank(r), r["id"]))
        counts = ab_counts([r["id"] for r in recs]) if recs else {}
        return recs, counts, min(recs, key=lambda r: (-counts.get(r["id"], 0), rank(r), r["id"])) if recs else None

    out, italic, checks = [], [], []
    for i, key in enumerate(keys, 1):
        s = songs[key]
        checked_by = ""
        try:
            status, title, artist, recs, why = identify(s, lookup)
            if s["type"] == "song or album":
                song, reason = song_or_album(status, tracks(title, artist) if status == "matched" else None)
                italic.append({"title": title, "artist": artist, "decision": "song" if song else "album",
                               "why": reason, "pages": ";".join(sorted({r["page"] for r in s["rows"]})),
                               "lines": " || ".join(sorted({r["line"][:120] for r in s["rows"]}))[:400]})
                if not song:
                    continue
            recs, counts, best = pick(recs)
            if status in TO_CHECK:
                d = decisions.get("|".join(key))
                checks.append({"song_key": "|".join(key), "status": status, "title": title, "artist": artist,
                               "aesthetics": ";".join(sorted({r["aesthetic"].rsplit("/", 1)[1] for r in s["rows"]})),
                               "lines": " || ".join(sorted({r["line"][:120] for r in s["rows"]}))[:600],
                               "mbid": best["id"] if best else "",
                               "suggests": f"{best['title']} — {credit_text(best)}" + (f" ({best['release']})" if
                                                                                      best.get("release") else "")
                               if best else "", "ab_submissions": counts.get(best["id"], 0) if best else 0,
                               "why": why, "decided_by": "", "now": status})
                changed = apply_decision(s, d, (status, title, artist, recs, why), lookup) if d else None
                if changed:
                    status, title, artist, recs, why = changed
                    recs, counts, best = pick(recs)
                    checked_by = checks[-1]["decided_by"] = d["by"]
                    checks[-1]["now"] = status
                elif d and d["by"] == "hand":   # looked at, left as the wiki gives it
                    checked_by = checks[-1]["decided_by"] = "hand"
        except (urllib.error.URLError, TimeoutError) as e:   # left for a rerun, which uses the cache
            status, title, artist, recs, why, counts, best = "error", s["title"], s["artist"], [], str(e)[:120], {}, None
        credit = best.get("artist-credit", []) if best else []
        out.append({
            "song_key": "|".join(key), "title": title, "artist": artist,
            "aesthetics": ";".join(sorted({r["aesthetic"].rsplit("/", 1)[1] for r in s["rows"]})),
            "wiki_rows": len(s["rows"]), "order": s["order"] if status != "matched" or s["order"] != "unknown"
            else ("title-artist" if title == s["title"] else "artist-title"),
            "status": status, "why": why, "checked_by": checked_by,
            "mbid": best["id"] if best else "", "mb_title": best.get("title", "") if best else "",
            "mb_artist_credit": credit_text(best) if best else "",
            "mb_artist_ids": ";".join(c["artist"]["id"] for c in credit if c.get("artist")),
            "mb_artist_names": ";".join(c["artist"].get("name", "") for c in credit if c.get("artist")),
            "mb_release": (best.get("first-release-date") or best.get("release", "")) if best else "",
            "recordings_matching": len(recs), "recordings_with_ab": sum(1 for c in counts.values() if c),
            "ab_submissions": counts.get(best["id"], 0) if best else 0,
            "all_matching_mbids": ";".join(r["id"] for r in recs[:25]),
            "pages": ";".join(sorted({r["page"] for r in s["rows"]})),
            "lines": " || ".join(sorted({r["line"][:120] for r in s["rows"]}))[:600],
        })
        if i % 100 == 0 or i == len(keys):
            done = [o for o in out if o["status"] == "matched"]
            print(f"  {i}/{len(keys)} songs: matched {len(done)}, with AcousticBrainz "
                  f"{sum(1 for o in out if o['ab_submissions'])}", flush=True)

    merged = merge_duplicates(out)
    write(out, merged, source, italic, checks)


def dump_date():
    from mb_dump import DUMP_NAME
    return re.search(r"(\d{4})(\d\d)(\d\d)", DUMP_NAME).expand(r"\1-\2-\3")


def merge_duplicates(out):
    """Songs with the same chosen recording (MBID), or matched to the same MusicBrainz title by the same main
    artist (spelling variants such as "Ke$ha" / "Kesha", or a guest credited once, that picked different
    recordings): the one with most AcousticBrainz submissions is kept, the others folded into it."""
    keep_for, merged = {}, []
    for o in sorted((o for o in out if o["mbid"]), key=lambda o: -int(o["ab_submissions"] or 0)):
        keys = [o["mbid"]] + ([(squash(core(o["mb_title"])), o["mb_artist_ids"].split(";")[0])]
                              if o["status"] == "matched" else [])
        keep = next((keep_for[k] for k in keys if k in keep_for), None)
        if keep is None:
            keep_for.update(dict.fromkeys(keys, o))
            continue
        keep["aesthetics"] = ";".join(sorted(set(keep["aesthetics"].split(";")) | set(o["aesthetics"].split(";"))))
        keep["wiki_rows"] = int(keep["wiki_rows"]) + int(o["wiki_rows"])
        keep["merged_from"] = (keep.get("merged_from", "") + f"{o['title']} / {o['artist']}; ").strip()
        o["why"] = ("same recording as " if o["mbid"] == keep["mbid"] else "same song as ") + \
            f"{keep['title']} / {keep['artist']}"
        o["status"] = "merged"
        merged.append((o, keep))
    return merged


def write(out, merged, source, italic=(), checks=()):
    fields = list(out[0]) + ["merged_from"]
    kept = [o for o in out if o["status"] not in ("merged", "not a song")]
    with open(os.path.join(DATA, "songs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(kept)
    if checks:
        with open(os.path.join(DATA, "songs_to_check.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(checks[0]))
            w.writeheader()
            w.writerows(checks)
    review = [o for o in out if o["status"] not in ("matched",)]
    with open(os.path.join(DATA, "song_review.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["status", "why", "title", "artist", "aesthetics", "pages", "lines",
                                          "mbid", "mb_title", "mb_artist_credit", "decision", "corrected_title",
                                          "corrected_artist", "corrected_mbid", "note"], extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(review, key=lambda o: (o["status"], o["title"].lower())))
    with open(os.path.join(DATA, "italic_titles.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["decision", "why", "title", "artist", "pages", "lines"])
        w.writeheader()
        w.writerows(sorted(italic, key=lambda o: (o["decision"], o["title"].lower())))
    summary = {
        "songs": len(kept),
        "by_status": {s: sum(1 for o in out if o["status"] == s) for s in
                      ("matched", "loose", "both orders", "ambiguous", "unmatched", "merged", "not a song", "error")},
        "checks": {"songs": len(checks), "by hand": sum(1 for c in checks if c["decided_by"] == "hand"),
                   "by model": sum(1 for c in checks if c["decided_by"] not in ("", "hand")),
                   "to do": sum(1 for c in checks if not c["decided_by"]),
                   "now": dict(Counter(c["now"] for c in checks))},
        "with_acousticbrainz": sum(1 for o in kept if o["ab_submissions"]),
        "matched_with_acousticbrainz": sum(1 for o in kept if o["status"] == "matched" and o["ab_submissions"]),
        "aesthetics_with_ab_songs": len({a for o in kept if o["ab_submissions"] for a in o["aesthetics"].split(";")}),
        "italic_titles": {d: sum(1 for o in italic if o["decision"] == d) for d in ("song", "album")},
        "musicbrainz_source": source,
        "checked_on": time.strftime("%Y-%m-%d"),
    }
    json.dump(summary, open(os.path.join(DATA, "match_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


MB_ARTIST = "https://musicbrainz.org/ws/2/artist/"


def artist_candidates(name):
    url = MB_ARTIST + "?" + urllib.parse.urlencode({"query": 'artist:"' + escape(query_text(name)) + '"',
                                                    "fmt": "json", "limit": 10})
    out = []
    for a in get(url, "mb").get("artists", []):
        names = {norm(a.get("name", "")), norm(a.get("sort-name", ""))} | \
            {norm(x.get("name", "")) for x in a.get("aliases", []) or []}
        if norm(name) in names:
            out.append(a)
    return out


DOMINANT = 10        # an ambiguous name goes to the artist with this many times the others' recordings together
MUSIC_SHARE = 0.75   # a bare "Artists" list is about music when this share of its names is in MusicBrainz
IN_MUSICBRAINZ = ("song artist", "matched", "most recordings", "ambiguous")


def artists():
    """The wiki's artist lists: each name checked in MusicBrainz -> artists.csv, artist_review.csv.
    Status: song artist (already credited on an identified song), matched (one MusicBrainz artist credited
    alone under that name in the dump; with --api, with that name, sort name or alias), most recordings (several,
    but one has at least DOMINANT times the recordings of the others together: that one), ambiguous (several),
    unmatched (none), genre (looks like a genre: not looked up), not music (a bare "Artists" list outside any
    music heading with fewer than MUSIC_SHARE of its names in MusicBrainz: painters, sculptors or writers on art
    pages; the lists above that share, such as Western's or Nerdcore's, are kept)."""
    sys.path.insert(0, HERE)
    from extract_wiki import GENRE_WORDS
    if "--api" in sys.argv:
        def candidates(name):   # (id, name, type, description, recordings: 0 when unknown)
            return [(a["id"], a["name"], a.get("type", ""), f"{a.get('type', '')}, {a.get('country', '')}, "
                     f"{a.get('disambiguation', '')}", 0) for a in artist_candidates(name)]
    else:
        dump = load_dump()

        def candidates(name):
            return [(a, n, "", f"{k} recordings", k) for a, n, k in dump.artist_candidates(name)]
    with open(os.path.join(DATA, "artists_raw.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    known = {}
    with open(os.path.join(DATA, "songs.csv"), encoding="utf-8") as f:
        for s in csv.DictReader(f):
            if s["status"] == "matched":
                for i, n in zip(s["mb_artist_ids"].split(";"), s["mb_artist_names"].split(";")):
                    if i:
                        known[norm(n)] = (i, n)
    aesthetic_names = set()
    with open(os.path.join(DATA, "songs_raw.csv"), encoding="utf-8") as f:
        aesthetic_names |= {norm(r["page"]) for r in csv.DictReader(f)}
    with open(os.path.join(DATA, "artists_raw.csv"), encoding="utf-8") as f:
        aesthetic_names |= {norm(r["page"]) for r in csv.DictReader(f)}

    names = sorted({norm(r["artist"]): r["artist"] for r in rows if norm(r["artist"])}.items())
    print(f"{len(rows)} artist rows -> {len(names)} names", flush=True)
    found = {}
    for i, (key, name) in enumerate(names, 1):
        if key in known:
            found[key] = ("song artist", known[key][0], known[key][1], "", "")
        elif GENRE_WORDS.search(name) and len(name.split()) <= 3 or key in aesthetic_names:
            found[key] = ("genre", "", "", "", "a genre or aesthetic name, not looked up")
        else:
            c = candidates(name)
            listing = f"{len(c)} artists: " + " / ".join(f"{n} ({d}) {a}" for a, n, _, d, _ in c[:4])
            if len(c) == 1:
                found[key] = ("matched", c[0][0], c[0][1], c[0][2], c[0][3])
            elif c and c[0][4] and c[0][4] >= DOMINANT * sum(x[4] for x in c[1:]):
                found[key] = ("most recordings", c[0][0], c[0][1], c[0][2], listing)
            elif c:
                found[key] = ("ambiguous", "", "", "", listing)
            else:
                found[key] = ("unmatched", "", "", "", "")
        if i % 250 == 0 or i == len(names):
            print(f"  {i}/{len(names)} names", flush=True)
    share = defaultdict(list)   # bare "Artists" lists outside music headings: are their names in MusicBrainz?
    for r in rows:
        if r.get("about_music") == "unclear" and norm(r["artist"]):
            share[r["page"], r.get("under", ""), r["section"]].append(found[norm(r["artist"])][0] in IN_MUSICBRAINZ)
    out = []
    for r in rows:
        key = norm(r["artist"])
        if not key:
            continue
        status, mbid, mb_name, mb_type, why = found[key]
        if r.get("about_music") == "unclear":
            hits = share[r["page"], r.get("under", ""), r["section"]]
            note = f"bare Artists list, {sum(hits)} of {len(hits)} names in MusicBrainz"
            if sum(hits) >= MUSIC_SHARE * len(hits):
                why = f"{note}: musicians" + (f"; {why}" if why else "")
            else:
                status, mbid, mb_name, mb_type, why = "not music", "", "", "", f"{note}: not musicians"
        out.append({"aesthetic": r["aesthetic"].rsplit("/", 1)[1], "page": r["page"], "section": r["section"],
                    "under": r.get("under", ""), "name": r["artist"], "note": r["note"], "status": status,
                    "mb_artist_id": mbid, "mb_name": mb_name, "mb_type": mb_type, "why": why, "line": r["line"][:200]})
    with open(os.path.join(DATA, "artists.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    review = sorted({(o["status"], o["name"]): o for o in out if o["status"] in ("ambiguous", "unmatched", "genre")
                     }.values(), key=lambda o: (o["status"], o["name"].lower()))
    with open(os.path.join(DATA, "artist_review.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["status", "why", "name", "page", "section", "line", "decision",
                                          "corrected_mbid", "note"], extrasaction="ignore")
        w.writeheader()
        w.writerows(review)
    summary = json.load(open(os.path.join(DATA, "match_summary.json")))
    summary["artist_lists"] = {"rows": len(out), "names": len(names),
                               "by_status": {s: sum(1 for v in found.values() if v[0] == s) for s in
                                             ("song artist", "matched", "most recordings", "ambiguous", "unmatched",
                                              "genre")},
                               "bare_artist_lists": {
                                   "musicians": sum(1 for h in share.values() if sum(h) >= MUSIC_SHARE * len(h)),
                                   "not_musicians": sum(1 for h in share.values() if sum(h) < MUSIC_SHARE * len(h)),
                                   "rows_dropped": sum(1 for o in out if o["status"] == "not music")}}
    json.dump(summary, open(os.path.join(DATA, "match_summary.json"), "w"), indent=2)
    print(json.dumps(summary["artist_lists"], indent=2))


if __name__ == "__main__":
    artists() if sys.argv[1:2] == ["artists"] else main()
