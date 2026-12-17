"""One feature table from the AcousticBrainz files fetch_acousticbrainz.py saved -> data/music/ab_features.csv,
and how stable each high-level classifier is -> data/music/ab_highlevel_stability.csv.

One row per song, with:
  hl.{classifier}.{class}   high-level: every class probability of 13 of the 18 classifiers (danceability, the
                            7 moods, moods_mirex, genre_rosamerica, voice/instrumental, gender, timbre), the median over the recording's submissions of the same track (up to 10,
                            same_track() in fetch_acousticbrainz.py; hl_submissions says how many). One file's
                            classifiers are noisy; the medians of a multi-class set need not add up to 1.
  lowlevel.* rhythm.* tonal.*   low-level of the chosen submission (ab_submissions.csv): every number,
                            statistics as .mean, .var, .median, .min, .max, .dmean, .dvar ... and fixed-length
                            vectors by position (lowlevel.mfcc.mean.0 ... .12); the scale of the key and of the
                            chords as a number (tonal.key_scale, tonal.chords_scale: major 1, minor 0)
Songs left out: the 8 that AcousticBrainz computed no high-level for. Their files come from newer Essentia
builds (2.1-beta5, 2.1-beta6-dev) that lay the low-level numbers out differently, so they would not compare with
the rest (2.1-beta2, a few 2.1-beta1, same layout).
Features left out: the beat positions (a list as long as the track) and the MFCC/GFCC covariance matrices (cov, icov),
which stay in the raw files; the root note of the key and of the chords (key_key, chords_key: A, C# ...), since a
song moved to another key keeps its aesthetic and 24 one-hot columns would be mostly empty (decided 20 November 2026;
the key and chord strengths stay).

High-level classifiers left out (DROP; decided 17 November 2026, from the stability report): genre_tzanetakis
("jazz" for 95% of the songs) and genre_dortmund ("electronic" for 91%) give nearly every song the same answer;
tonal_atonal calls most of these (mostly pop) songs atonal; ismir04_rhythm sorts them into ballroom dances;
genre_electronic puts every song into one of five electronic genres. The raw files keep them.

Stability, per classifier, over the recordings with 3 or more submissions of the same track: agreement = the
share of submissions whose top class is the recording's most frequent one (1 = every file gives the same
answer), spread = the mean standard deviation of the class probabilities across a recording's submissions.
Stable is not the same as right: a classifier can give the same wrong answer for every file, or nearly every
song the same answer; most_frequent and share give the commonest answer over all songs (from the medians).

Usage: ../.venv/bin/python build_ab_features.py
"""
import csv
import json
import os
import statistics
from collections import Counter, defaultdict

from fetch_acousticbrainz import same_track
from match_musicbrainz import DATA

AB = os.path.join(DATA, "acousticbrainz")
SKIP = {"beats_position", "cov", "icov", "key_key", "chords_key"}
SCALE = {"major": 1, "minor": 0}   # tonal.key_scale, tonal.chords_scale
DROP = {"genre_tzanetakis", "genre_dortmund", "tonal_atonal", "ismir04_rhythm", "genre_electronic"}


def flat(value, name, out):
    if isinstance(value, dict):
        for k, v in value.items():
            if k not in SKIP:
                flat(v, f"{name}.{k}", out)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            flat(v, f"{name}.{i}", out)
    elif isinstance(value, (int, float, str)) and not isinstance(value, bool):
        out[name] = value
    return out


def main():
    with open(os.path.join(DATA, "ab_submissions.csv"), encoding="utf-8") as f:
        chosen = [r for r in csv.DictReader(f) if r["offset"] != ""]
    rows, columns, left_out = [], {}, []
    stable = defaultdict(lambda: {"agreement": [], "spread": [], "answers": Counter()})
    for c in chosen:
        low = os.path.join(AB, "low-level", f"{c['mbid']}-{c['offset']}.json")
        if not os.path.exists(low):
            continue
        doc = json.load(open(low))
        try:
            docs = json.load(open(os.path.join(AB, "high-level", c["mbid"] + ".json")))
        except OSError:
            docs = {}
        highs = [docs[str(n)]["highlevel"] for n in same_track(docs)] if docs else []
        if not highs:
            left_out.append(c["title"] or c["song_key"])
            continue
        row = {"song_key": c["song_key"], "title": c["title"], "artist": c["artist"], "mbid": c["mbid"],
               "offset": c["offset"], "hl_submissions": len(highs)}
        for classifier in sorted(highs[0]):
            results = [h[classifier] for h in highs if classifier in h]
            medians = {label: statistics.median(r["all"].get(label, 0) for r in results)
                       for label in sorted(results[0]["all"])}
            if classifier not in DROP:
                row.update({f"hl.{classifier}.{label}": p for label, p in medians.items()})
            stable[classifier]["answers"][max(medians, key=medians.get)] += 1
            if len(results) >= 3:
                tops = Counter(r["value"] for r in results)
                stable[classifier]["agreement"].append(tops.most_common(1)[0][1] / len(results))
                stable[classifier]["spread"].append(statistics.mean(
                    statistics.pstdev(r["all"].get(label, 0) for r in results) for label in results[0]["all"]))
        for part in ("lowlevel", "rhythm", "tonal"):
            flat(doc.get(part, {}), part, row)
        for c in ("tonal.key_scale", "tonal.chords_scale"):
            row[c] = SCALE[row[c]]
        rows.append(row)
        columns.update(dict.fromkeys(row))
    with open(os.path.join(DATA, "ab_features.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(columns))
        w.writeheader()
        w.writerows(rows)
    n_hl = sum(c.startswith("hl.") for c in columns)
    print(f"{len(rows)} songs x {len(columns) - 6} features ({n_hl} high-level, {len(columns) - 6 - n_hl} low-level) "
          f"-> ab_features.csv; left out (no high-level, newer Essentia): {', '.join(left_out)}")
    out = []
    for k, v in stable.items():
        top, n = v["answers"].most_common(1)[0]
        out.append({"classifier": k, "used": "no" if k in DROP else "yes", "recordings": len(v["agreement"]),
                    "agreement": round(statistics.mean(v["agreement"]), 3),
                    "spread": round(statistics.mean(v["spread"]), 3), "most_frequent": top,
                    "share": round(n / sum(v["answers"].values()), 3),
                    "answers": "; ".join(f"{a} {m}" for a, m in v["answers"].most_common())})
    out.sort(key=lambda r: r["share"])
    with open(os.path.join(DATA, "ab_highlevel_stability.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"  {r['classifier']:20} agreement {r['agreement']:.2f}  spread {r['spread']:.3f}  "
              f"most frequent {r['most_frequent']} {r['share']:.0%}")
    missing = {c: sum(1 for r in rows if c not in r) for c in columns}
    gaps = {c: n for c, n in missing.items() if n}
    if gaps:
        print(f"{len(gaps)} columns missing in some songs, e.g. {sorted(gaps.items(), key=lambda x: -x[1])[:5]}")


if __name__ == "__main__":
    main()
