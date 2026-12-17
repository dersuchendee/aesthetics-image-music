"""Why the published KG's songs that the wiki no longer lists are gone -> data/music/old_kg_songs_removed.csv.

graph/clean_kg.py removes the old title-only song nodes that the wiki's music sections do not list
again (clean_report.json, music.old_songs_no_longer_listed_list). For each one and its aesthetic,
this looks at the page's current wikitext and at the earlier scrape the published KG was built
from (data/kg/aesthetics_dataset_enriched.csv, from the published KG's build; not included):

  page deleted                    the page is no longer on the wiki
  removed from the page           in the earlier scrape's music section, not on the page now
  only in prose                   on the page, but in running text (History, Media ...), not a music list
  in a music list, not as a song  on the page in a music section, read as an album, an artist or a
                                  description, or as a different song (the line is given)
  not found                       neither on the page nor in the earlier scrape's music sections

Usage: ../.venv/bin/python old_kg_songs.py   (after graph/clean_kg.py)
"""
import csv
import json
import os
from collections import Counter

import pandas as pd

from extract_wiki import DATA, MUSIC_HEADING, NOT_MUSIC, pages, sections, wikitexts
from match_musicbrainz import norm, squash

REPORT = os.path.join(DATA, "..", "kg", "clean_report.json")
SCRAPE = os.path.join(DATA, "..", "kg", "aesthetics_dataset_enriched.csv")


def key(s):
    return squash(norm(s))


def main():
    gone = json.load(open(REPORT))["music"]["old_songs_no_longer_listed_list"]
    title_of = {a.rsplit("/", 1)[1]: t for a, t in pages()}
    text_of = wikitexts()
    scrape = pd.read_csv(SCRAPE, dtype=str, encoding="utf-8-sig").fillna("")
    music_cols = [c for c in scrape.columns if c.startswith("stext__") and MUSIC_HEADING.search(c.replace("_", " "))]
    scraped = {r["name"]: " ".join(r[c] for c in music_cols) for _, r in scrape.iterrows()}
    out = []
    for song in gone:
        k = key(song["label"])
        for aesthetic in song["aesthetics"] or [""]:
            page = title_of.get(aesthetic, aesthetic)
            text = text_of.get(page, ("", None, ""))[2]
            hits = [(h, b) for h, b, _ in sections(text) if k and k in key(b)] if text else []
            music = [(h, b) for h, b in hits if MUSIC_HEADING.search(h) and not NOT_MUSIC.search(h)]
            if not text:
                why, where = "page deleted", ""
            elif music:
                why = "in a music list, not as a song"
                where = f"{music[0][0]}: " + next(l.strip() for l in music[0][1].splitlines() if k in key(l))
            elif hits:
                why, where = "only in prose", hits[0][0]
            elif k in key(scraped.get(page, "")):
                why, where = "removed from the page", ""
            else:
                why, where = "not found", ""
            out.append({"label": song["label"], "aesthetic": aesthetic, "page": page, "why": why,
                        "where": where[:200], "song": song["song"]})
    with open(os.path.join(DATA, "old_kg_songs_removed.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(sorted(out, key=lambda o: (o["why"], o["page"], o["label"].lower())))
    for why, n in Counter(o["why"] for o in out).most_common():
        print(f"  {n:4} {why}")
    print(f"-> {os.path.join(DATA, 'old_kg_songs_removed.csv')}")


if __name__ == "__main__":
    main()
