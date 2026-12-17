"""A language model's pass over the songs to check that the hand check left empty -> data/music/llm_decisions.csv.

Each song of songs_to_check.csv without a hand decision is sent with its wiki line, the other lines of its
section, its aesthetics and what MusicBrainz has (canonical data dump): for a near match the near recordings,
for a song without artist the credits that recorded the title (most recordings first, up to 15), for "both
orders" the two readings. The hand decisions made so far go with them, as examples of the criteria. The model
answers per song:

  decision    right / wrong (the near match is or is not the song), not a song, artist (the artist is
              given, for a title without artist or a misread one), unsure
  confidence  high, medium, low
  reason      one short sentence

match_musicbrainz.py applies the high-confidence answers only, and a model's artist only when MusicBrainz has
the title by that artist; the other songs stay "to do" in songs_to_check.xlsx, with the model's answer next to
them. A hand decision always wins.

Model: gpt-6-luna, reasoning effort low (OpenAI Responses API, structured output), 10 songs per request.
A rerun keeps the answers already in llm_decisions.csv and sends only the songs without one (--redo: all);
requests are cached in data/music/llm_cache/.

Usage (the key only for this command):
  OPENAI_API_KEY=<openai-api-key> ../.venv/bin/python llm_check.py \
      [--limit N] [--redo]
"""
import csv
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict

from match_musicbrainz import DATA, credit_text, group, judge, load_dump, load_rows

MODEL, EFFORT = "gpt-6-luna", "low"
API = "https://api.openai.com/v1/responses"
CACHE = os.path.join(DATA, "llm_cache")
BATCH = 10
KIND = {"loose": "near match", "ambiguous": "no artist", "both orders": "both orders"}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answers"], "properties": {"answers": {
    "type": "array", "items": {"type": "object", "additionalProperties": False,
                               "required": ["id", "decision", "artist", "confidence", "reason"], "properties": {
            "id": {"type": "string"},
            "decision": {"type": "string", "enum": ["right", "wrong", "not a song", "artist", "unsure"]},
            "artist": {"type": "string"},
            "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
            "reason": {"type": "string"}}}}}}
TASK = """You check songs listed on Aesthetics Wiki pages (aesthetics.fandom.com) against MusicBrainz, for a research \
dataset that links each song to its MusicBrainz recording and then to AcousticBrainz audio descriptors. Each item is \
one song the automatic matching could not decide. Use the wiki line, the other lines of the same section, the \
aesthetic and the MusicBrainz data given, and your knowledge of music. Never invent a recording or an artist.

Kinds of item:
- near match: MusicBrainz has a similar recording (other spelling, a version, the wiki's artist inside a longer \
credit). decision = right when it is the song the wiki means by the same artist (remasters, edits, versions on the \
artist's own releases and guest credits are fine); wrong when it is another song, another artist, or a version the \
wiki does not mean. When the wiki's artist is misspelt or misread and the right artist is among "MusicBrainz same \
title, other credits", decision = artist with that credit, so that the original recording is found instead of a \
version.
- no artist: the wiki gives the title alone; MusicBrainz lists the credits that recorded it. decision = artist, with \
the credit copied from the list, when the page (aesthetic, section, neighbouring lines, notes) makes one artist \
clearly the one meant, usually the original or best-known version that fits the aesthetic. Otherwise unsure. \
Only artist, not a song or unsure are possible here.
- both orders: "A - B" reads as title - artist and as artist - title; the details give both readings. right = the \
first reading is the song; wrong = it is not.
Any kind: decision = not a song when the line names an album, EP, artist, playlist, genre or a description.

confidence: high only when you are sure (you know the song and its artist, and the MusicBrainz data agrees). High \
answers are applied without a human check; give medium or low whenever in doubt.
artist: only for decision = artist, else "". reason: one short sentence.

The researcher's own decisions on other items, which show the criteria:
"""


def key_of(song_key):
    return tuple(song_key.split("|"))


def read(name):
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def examples():
    """The hand decisions, one line each."""
    checks = {c["song_key"]: c for c in read("songs_to_check.csv")}
    out = []
    for d in read("song_decisions.csv"):
        if not (d["decision"] or d["artist"]):
            continue
        c = checks.get(d["song_key"], {})
        out.append(f"- {d['what']}: \"{d['title']}\" / wiki artist \"{d['wiki_artist']}\""
                   + (f" / MusicBrainz suggests \"{c['suggests']}\"" if c.get("suggests") else "")
                   + f" -> {d['decision'] or 'artist'}" + (f": {d['artist']}" if d["artist"] else "")
                   + (f" ({d['note']})" if d["note"] else ""))
    return "\n".join(out)


def items(checks, dump):
    """{song key: item for the model}."""
    songs = group(load_rows())
    raw = read("songs_raw.csv") + read("artists_raw.csv")
    section_lines = defaultdict(list)
    for r in raw:
        lines = section_lines[r["page"], r["under"], r["section"]]
        if r["line"] not in lines:
            lines.append(r["line"])
    notes = {d["song_key"]: d["note"] for d in read("song_decisions.csv") if d["note"]}
    out = {}
    for c in checks:
        rows = songs[key_of(c["song_key"])]["rows"]
        own = sorted({r["line"] for r in rows})
        where = sorted({(r["page"], r["under"], r["section"]) for r in rows})
        other = [line[:150] for w in where for line in section_lines[w] if line not in own][:12]
        item = {"kind": KIND[c["status"]], "title": c["title"], "wiki artist": c["artist"],
                "aesthetic pages": sorted({r["page"] for r in rows}),
                "sections": [" > ".join(x for x in (u, s) if x) for _, u, s in where],
                "wiki lines": [line[:300] for line in own], "other lines in the section": other}
        if c["status"] == "loose":
            _, loose, same = judge(dump.search(c["title"], c["artist"]), c["title"], c["artist"])
            item["MusicBrainz near recordings"] = [f"{r['title']} — {credit_text(r)} ({r['release']})" for r in loose[:6]]
            credits = Counter(credit_text(r) for r in same)
            item["MusicBrainz same title, other credits"] = [f"{n} ({k} recordings)" for n, k in credits.most_common(8)]
        elif c["status"] == "ambiguous":
            _, _, same = judge(dump.search(c["title"], ""), c["title"], "")
            credits = Counter(credit_text(r) for r in same)
            releases = defaultdict(list)
            for r in same:
                if len(releases[credit_text(r)]) < 2:
                    releases[credit_text(r)].append(r["release"])
            item["MusicBrainz credits with this title"] = [f"{n} ({k} recordings; e.g. {', '.join(releases[n])})"
                                                          for n, k in credits.most_common(15)]
            if len(credits) > 15:
                item["MusicBrainz credits with this title"].append(f"... and {len(credits) - 15} more credits")
        else:
            item["details"] = c["why"]
        if notes.get(c["song_key"]):
            item["researcher's note"] = notes[c["song_key"]]
        out[c["song_key"]] = item
    return out


def ask(instructions, text, key, schema=SCHEMA, name="song_checks"):
    """The model's answers to one request, from the cache or the API: (answers, usage, cached)."""
    path = os.path.join(CACHE, hashlib.sha1(json.dumps([MODEL, EFFORT, instructions, text]).encode()).hexdigest()
                        + ".json")
    if os.path.exists(path):
        saved = json.load(open(path))
        return saved["answers"], saved["usage"], True
    body = {"model": MODEL, "instructions": instructions, "input": text, "reasoning": {"effort": EFFORT},
            "text": {"format": {"type": "json_schema", "name": name, "schema": schema, "strict": True}},
            "store": False}
    req = urllib.request.Request(API, data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt, wait in enumerate((5, 15, 30, 60, None)):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                data = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or wait is None:
                raise
            time.sleep(wait)
    out = "".join(c.get("text", "") for o in data.get("output", []) if o.get("type") == "message"
                  for c in o.get("content", []) if c.get("type") == "output_text")
    answers = json.loads(out)["answers"]
    os.makedirs(CACHE, exist_ok=True)
    json.dump({"model": MODEL, "effort": EFFORT, "input": text, "answers": answers, "usage": data.get("usage", {}),
               "fetched": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(path, "w"), ensure_ascii=False, indent=1)
    return answers, data.get("usage", {}), False


def main():
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        sys.exit('OPENAI_API_KEY is not set. Run as: OPENAI_API_KEY="$(security find-generic-password -s '
                 'openai-api-key -w)" ../.venv/bin/python llm_check.py')
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    checks = [c for c in read("songs_to_check.csv") if c["decided_by"] != "hand"][:limit]
    answered = {} if "--redo" in sys.argv else {a["song_key"]: a for a in read("llm_decisions.csv")}
    out = [answered[c["song_key"]] for c in checks if c["song_key"] in answered]
    checks = [c for c in checks if c["song_key"] not in answered]
    print(f"{len(out)} songs already answered, {len(checks)} to send", flush=True)
    instructions = TASK + examples()
    todo = items(checks, load_dump()) if checks else {}
    by_kind = defaultdict(list)
    for c in checks:
        by_kind[c["status"]].append(c)
    usage, sent = Counter(), 0
    batches = [rows[i:i + BATCH] for rows in by_kind.values() for i in range(0, len(rows), BATCH)]
    for n, batch in enumerate(batches, 1):
        text = "Items (JSON):\n" + json.dumps([dict(id=str(i), **todo[c["song_key"]]) for i, c in enumerate(batch, 1)],
                                              ensure_ascii=False, indent=1)
        answers, used, cached = ask(instructions, text, key)
        sent += not cached
        usage.update({k: v for k, v in used.items() if isinstance(v, int)})
        got = {a["id"]: a for a in answers}
        for i, c in enumerate(batch, 1):
            a = got.get(str(i), {"decision": "unsure", "artist": "", "confidence": "low", "reason": "no answer"})
            decision = a["decision"] if a["decision"] != "artist" or a["artist"].strip() else "unsure"
            if c["status"] == "ambiguous" and decision in ("right", "wrong"):   # no recording to be right or wrong
                decision = "unsure"
            out.append({"song_key": c["song_key"], "what": KIND[c["status"]], "title": c["title"],
                        "wiki_artist": c["artist"], "decision": decision,
                        "artist": a["artist"].strip() if decision == "artist" else "", "confidence": a["confidence"],
                        "reason": a["reason"], "model": MODEL})
        print(f"  {n}/{len(batches)} requests ({'cached' if cached else 'sent'})", flush=True)
    with open(os.path.join(DATA, "llm_decisions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    run = {"model": MODEL, "reasoning_effort": EFFORT, "songs": len(out), "requests_now": len(batches), "sent_now": sent,
           "tokens_now": dict(usage), "by_decision": dict(Counter(o["decision"] for o in out)),
           "by_confidence": dict(Counter(o["confidence"] for o in out)),
           "high_confidence_by_decision": dict(Counter(o["decision"] for o in out if o["confidence"] == "high")),
           "date": time.strftime("%Y-%m-%d")}
    json.dump(run, open(os.path.join(DATA, "llm_run.json"), "w"), indent=2)
    print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
