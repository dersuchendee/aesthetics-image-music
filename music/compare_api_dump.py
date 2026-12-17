"""Cross-check: the songs the search web service had answered before the switch to the dump, matched both ways.

The web run (16 November 2026, stopped after about 300 songs because MusicBrainz's search shed load)
left its answers in data/music/mb_cache/. Every song whose searches are all cached is identified again
from those answers and from the canonical dump, with the same rules; the AcousticBrainz counts come from
data/music/ab_cache/ only. -> data/music/api_vs_dump.csv and a summary on screen.

Usage: ../.venv/bin/python compare_api_dump.py   (after match_musicbrainz.py, which builds the dump index)
"""
import csv
import hashlib
import json
import os
import urllib.parse
from collections import Counter

import match_musicbrainz as m


class NotCached(Exception):
    pass


def cached(url, kind):
    path = os.path.join(m.MB_CACHE if kind == "mb" else m.AB_CACHE, hashlib.sha1(url.encode()).hexdigest() + ".json")
    if not os.path.exists(path):
        raise NotCached(url)
    return json.load(open(path))["data"]


def counts(ids):
    out = {}
    for i in range(0, len(ids), 25):
        chunk = ids[i:i + 25]
        data = cached(m.AB + "?" + urllib.parse.urlencode({"recording_ids": ";".join(chunk)}), "ab")
        out.update({x: (data.get(x) or {}).get("count", 0) for x in chunk})
    return out


def cached_counts(recs):
    """AcousticBrainz counts from the cache, or None when a request was never made in this order."""
    try:
        return counts([r["id"] for r in recs])
    except NotCached:
        return None


def best(recs, ab):
    return min(recs, key=lambda r: (-ab.get(r["id"], 0), m.rank(r), r["id"]))["id"] if recs else ""


def main():
    m.get = cached
    songs = m.group(m.load_rows())
    dump = m.load_dump()
    rows = []
    for key in sorted(songs):
        s = songs[key]
        try:
            api = m.identify(s)
        except NotCached:
            continue
        local = m.identify(s, dump.search)
        # sorted as match_musicbrainz.main() sorts them, so the bulk counts hit the same cached requests
        api_recs, local_recs = [sorted(rs, key=lambda r: (m.rank(r), r["id"]))
                                for rs in (api[3], dump.with_alternates(local[3]))]
        api_ab, local_ab = cached_counts(api_recs), cached_counts(local_recs)
        api_best = best(api_recs, api_ab or {})
        local_best = best(local_recs, local_ab or {})
        local_ids = {r["id"] for r in local_recs}
        rows.append({
            "title": s["title"], "artist": s["artist"], "status_api": api[0], "status_dump": local[0],
            "api_recording": api_best, "dump_recording": local_best, "same_recording": api_best == local_best,
            "api_recording_among_dump_ones": bool(api_best) and api_best in local_ids,
            "ab_api": (api_ab or {}).get(api_best, "") if api_ab is not None else "not cached",
            "ab_dump": (local_ab or {}).get(local_best, "") if local_ab is not None else "not cached",
            "recordings_api": len(api_recs), "recordings_dump": len(local_recs),
        })
    with open(os.path.join(m.DATA, "api_vs_dump.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    both = [r for r in rows if r["status_api"] == r["status_dump"] == "matched"]
    print(f"{len(rows)} songs answered by the web service before the switch")
    print("status (web service -> dump):")
    for (a, b), k in sorted(Counter((r["status_api"], r["status_dump"]) for r in rows).items(), key=lambda x: -x[1]):
        print(f"  {a:<12} -> {b:<12} {k}")
    print(f"matched both ways: {len(both)}; same recording chosen {sum(r['same_recording'] for r in both)}, "
          f"web service's recording among the dump's {sum(r['api_recording_among_dump_ones'] for r in both)}")
    print(f"with AcousticBrainz data: web service {sum(1 for r in rows if r['ab_api'] not in ('', 0, 'not cached'))}, "
          f"dump {sum(1 for r in rows if r['ab_dump'] not in ('', 0, 'not cached'))}")


if __name__ == "__main__":
    main()
