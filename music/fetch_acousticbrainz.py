"""AcousticBrainz descriptors of the matched songs -> data/music/acousticbrainz/, raw, as the API gives them.

For each matched song with AcousticBrainz data (songs.csv: status matched, ab_submissions > 0), on the recording
match_musicbrainz.py linked (the one with most submissions):
  1. high-level of 10 of its submissions (all when it has 10 or fewer), drawn at random with a fixed seed per
     recording (sample()), so a rerun draws the same ones; each with its metadata: audio properties (lossless,
     codec, bit rate, length), the file's tags (e.g. media: CD) and the Essentia version that analysed it
  2. one submission chosen (choose()):
       - with 3 or more submissions, files more than 10% longer or shorter than their median are left out
         (another track or edit tagged with this recording)
       - then the Essentia version most submissions have (2.1-beta2) before the others (2.1-beta1, a few
         2.1-dev and 2.1-beta4 builds): their low-level numbers are not exactly comparable
       - then lossless files (FLAC, WAV: mostly ripped from a CD); the "media: CD" tag is not used, since it names
         the release the file was tagged with, not its quality (most such files are MP3s)
       - then the highest bit rate, then the first submitted
  3. low-level of the chosen submission
A few recordings have low-level data only (AcousticBrainz computed no high-level for them): their submission is
chosen the same way from the low-level files.

Writes acousticbrainz/high-level/{mbid}.json ({offset: document}), acousticbrainz/low-level/{mbid}-{offset}.json
(the chosen submission; the others are removed) and ab_submissions.csv (one row per song: the chosen offset and
why). Submissions already there are not fetched again. AcousticBrainz stopped collecting in 2022, so its data no longer change.

Usage: ../.venv/bin/python fetch_acousticbrainz.py
"""
import csv
import json
import os
import random
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request

from collections import Counter

from match_musicbrainz import DATA, UA

API = "https://acousticbrainz.org/api/v1/"
OUT = os.path.join(DATA, "acousticbrainz")
SAMPLE, SEED = 10, "aesthetics-kg"   # submissions read per recording, drawn with this seed
BULK = 25    # recording:offset items per request (the API's maximum)


def get(path, items):
    """One bulk request: {mbid: {offset: document}}."""
    url = API + path + "?" + urllib.parse.urlencode({"recording_ids": ";".join(items)})
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    for wait in (5, 15, 60, 120, None):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.load(r)
                if r.headers.get("X-RateLimit-Remaining") == "0":
                    time.sleep(int(r.headers.get("X-RateLimit-Reset-In") or 10) + 1)
            back = {v: k for k, v in data.pop("mbid_mapping", {}).items()}   # a merged recording: its new MBID
            return {back.get(k, k): v for k, v in data.items()}
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            if wait is None or getattr(e, "code", 503) not in (429, 500, 502, 503, 504):
                raise
            time.sleep(wait)


def same_track(docs):
    """The offsets of {offset: high-level document} whose length is within 10% of the median (all of them with
    fewer than 3 submissions, or when none is)."""
    props = {int(n): d["metadata"]["audio_properties"] for n, d in docs.items()}
    if len(props) < 3:
        return list(props)
    middle = statistics.median(p.get("length") or 0 for p in props.values())
    return [n for n in props if abs((props[n].get("length") or 0) - middle) <= 0.1 * middle] or list(props)


def sample(mbid, count):
    """The offsets of the submissions read for a recording with count submissions."""
    return sorted(random.Random(f"{SEED}:{mbid}").sample(range(count), min(count, SAMPLE)))


def essentia(doc):
    """The Essentia version of a high-level or low-level document's low-level analysis."""
    version = doc["metadata"].get("version", {})
    return version.get("lowlevel", version).get("essentia", "")


def choose(docs, common="2.1-beta2"):
    """(offset, why) of the submission to use, from {offset: document}; common: the usual Essentia version."""
    props = {int(n): d["metadata"]["audio_properties"] for n, d in docs.items()}
    pool, why = same_track(docs), []
    if len(pool) < len(props):
        why.append(f"{len(props) - len(pool)} of {len(props)} left out for their length")
    best = min(pool, key=lambda n: (essentia(docs[str(n)]) != common, not props[n].get("lossless"),
                                    -(props[n].get("bit_rate") or 0), n))
    p = props[best]
    why.append(f"Essentia {essentia(docs[str(best)])}")
    why.append("lossless" if p.get("lossless") else f"{p.get('codec', '?')} {(p.get('bit_rate') or 0) // 1000} kbps"
               + (", none lossless" if len(pool) > 1 else ", the only one"))
    return best, "; ".join(why)


def main():
    with open(os.path.join(DATA, "songs.csv"), encoding="utf-8") as f:
        songs = [s for s in csv.DictReader(f) if s["status"] == "matched" and int(s["ab_submissions"] or 0) > 0]
    for kind in ("high-level", "low-level"):
        os.makedirs(os.path.join(OUT, kind), exist_ok=True)
    path = lambda kind, name: os.path.join(OUT, kind, name + ".json")

    def saved(mbid):
        try:
            return json.load(open(path("high-level", mbid)))
        except (OSError, ValueError):
            return {}

    have, requests, items = {}, [], []   # a recording's missing submissions all in one request
    for s in songs:
        offsets = [str(n) for n in sample(s["mbid"], int(s["ab_submissions"]))]
        have[s["mbid"]] = (offsets, {n: d for n, d in saved(s["mbid"]).items() if n in offsets})
        mine = [f"{s['mbid']}:{n}" for n in offsets if n not in have[s["mbid"]][1]]
        if len(items) + len(mine) > BULK:
            requests.append(items)
            items = []
        items += mine
    requests += [items] if items else []
    print(f"high-level: {sum(len(h[1]) for h in have.values())} submissions already here, "
          f"{sum(map(len, requests))} to fetch ({len(requests)} requests)", flush=True)
    for mbid, (offsets, docs) in have.items():   # drop submissions outside the sample
        if os.path.exists(path("high-level", mbid)) and len(docs) != len(saved(mbid)):
            json.dump(docs, open(path("high-level", mbid), "w"), ensure_ascii=False)
    for i, items in enumerate(requests, 1):
        for mbid, docs in get("high-level", items).items():
            offsets, kept = have[mbid]
            kept.update(docs)
            json.dump({n: kept[n] for n in offsets if n in kept}, open(path("high-level", mbid), "w"),
                      ensure_ascii=False)
        if i % 50 == 0:
            print(f"  {i}/{len(requests)} requests", flush=True)

    high = {s["mbid"]: saved(s["mbid"]) for s in songs}
    common = Counter(essentia(d) for docs in high.values() for d in docs.values()).most_common(1)[0][0]
    low_only = {s["mbid"]: [str(n) for n in sample(s["mbid"], int(s["ab_submissions"]))]
                for s in songs if not high[s["mbid"]]}
    items = [f"{m}:{n}" for m, offsets in low_only.items() for n in offsets
             if not os.path.exists(path("low-level", f"{m}-{n}"))]
    print(f"{len(low_only)} recordings without high-level: {len(items)} low-level files to fetch", flush=True)
    for i in range(0, len(items), BULK):
        for mbid, docs in get("low-level", items[i:i + BULK]).items():
            for n, doc in docs.items():
                json.dump(doc, open(path("low-level", f"{mbid}-{n}"), "w"), ensure_ascii=False)

    rows, wanted = [], []
    for s in songs:
        docs, note = high[s["mbid"]], ""
        if not docs:
            docs = {n: json.load(open(path("low-level", f"{s['mbid']}-{n}"))) for n in low_only[s["mbid"]]
                    if os.path.exists(path("low-level", f"{s['mbid']}-{n}"))}
            note = "no high-level; "
        if not docs:
            rows.append({"song_key": s["song_key"], "mbid": s["mbid"], "submissions": s["ab_submissions"],
                         "read": 0, "offset": "", "why": "no AcousticBrainz document"})
            continue
        n, why = choose(docs, common)
        why = note + why
        p, tags = docs[str(n)]["metadata"]["audio_properties"], docs[str(n)]["metadata"].get("tags", {})
        rows.append({"song_key": s["song_key"], "title": s["mb_title"], "artist": s["mb_artist_credit"],
                     "mbid": s["mbid"], "submissions": s["ab_submissions"], "read": len(docs), "offset": n,
                     "lossless": int(bool(p.get("lossless"))), "codec": p.get("codec", ""),
                     "bit_rate": p.get("bit_rate", ""), "length": round(p.get("length") or 0, 1),
                     "essentia": essentia(docs[str(n)]), "media_tag": ";".join(tags.get("media", [])),
                     "album_tag": ";".join(tags.get("album", []))[:80], "why": why})
        if not os.path.exists(path("low-level", f"{s['mbid']}-{n}")):
            wanted.append(f"{s['mbid']}:{n}")
    print(f"low-level: {len(wanted)} to fetch ({-(-len(wanted) // BULK)} requests)", flush=True)
    for i in range(0, len(wanted), BULK):
        for mbid, docs in get("low-level", wanted[i:i + BULK]).items():
            for n, doc in docs.items():
                json.dump(doc, open(path("low-level", f"{mbid}-{n}"), "w"), ensure_ascii=False)
        if (i // BULK + 1) % 20 == 0:
            print(f"  {i + BULK}/{len(wanted)} recordings", flush=True)

    with open(os.path.join(DATA, "ab_submissions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["song_key", "title", "artist", "mbid", "submissions", "read", "offset",
                                          "lossless", "codec", "bit_rate", "length", "essentia", "media_tag",
                                          "album_tag", "why"])
        w.writeheader()
        w.writerows(rows)
    chosen = {f"{r['mbid']}-{r['offset']}.json" for r in rows if r["offset"] != ""}
    stale = [f for f in os.listdir(os.path.join(OUT, "low-level")) if f not in chosen]
    for f in stale:
        os.remove(os.path.join(OUT, "low-level", f))
    have = sum(os.path.exists(os.path.join(OUT, "low-level", f)) for f in chosen)
    print(f"{len(songs)} songs: {have} with low-level ({sum(1 for s in songs if high[s['mbid']])} also high-level), "
          f"{sum(r.get('lossless') == 1 for r in rows)} from a lossless file, "
          f"{sum(r.get('essentia') == common for r in rows)} analysed by Essentia {common}; "
          f"{len(stale)} low-level files no longer chosen removed -> ab_submissions.csv")


if __name__ == "__main__":
    main()
