"""The music layer's lists for a manual check -> data/music/.

songs_to_check.xlsx   the one to fill in: songs MusicBrainz could not decide on its own
                      (songs_to_check.csv, written by match_musicbrainz.py)
                        near match    a similar recording (other spelling, a live or remix
                                      version, the artist inside a longer credit)
                        no artist     the wiki gives the title alone, and several artists
                                      recorded it
                        both orders   "A - B" reads as title - artist both ways round
                      Rows left empty by hand go to a language model (llm_check.py); its
                      answer is shown next to the yellow columns and applied when given with
                      high confidence. "to do" marks the rows nobody decided: until one is
                      filled in, the song stays in the graph without a MusicBrainz link.
song_decisions.csv    the hand decisions of songs_to_check.xlsx, for match_musicbrainz.py
music_review.xlsx     optional, for completeness of the graph only (none of these songs has
                      AcousticBrainz data):
                        songs not found    not in MusicBrainz under the wiki's title and artist
                        merged duplicates  songs folded into another as the same recording
                        artists to check   listed names with several MusicBrainz artists and no
                                           clear favourite, none, or that look like genres

Decided without a manual check (17 November 2026): bare "Artists" lists outside music headings
(kept when most names are musicians), titles in italics (song or album, by MusicBrainz),
names shared by several artists where one has most recordings, old KG songs the wiki no
longer lists (removed), pages no longer on the wiki (their music dropped).

The yellow columns are for decisions; running the script again keeps them.

Usage: python3 review_lists.py [decisions]   (system Python: it has openpyxl). With "decisions" it only
writes song_decisions.csv: run it after filling in the spreadsheet, then match_musicbrainz.py, then this
script again for the updated spreadsheet.
"""
import csv
import os
import sys

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "music")
TO_CHECK = os.path.join(DATA, "songs_to_check.xlsx")
OPTIONAL = os.path.join(DATA, "music_review.xlsx")

WHAT = {"loose": "near match", "ambiguous": "no artist", "both orders": "both orders"}
CHECK_COLS = ["what", "title", "artist", "aesthetics", "wiki line", "MusicBrainz suggests", "recording",
              "AcousticBrainz submissions", "details", "LLM suggests", "LLM reason", "now"]
CHECK_EDIT = ["decision", "artist (yours)", "note"]
LEGEND = [
    "Fill only the yellow columns. A row left empty keeps the song in the graph as the wiki gives it, without a "
    "MusicBrainz link.",
    "near match: MusicBrainz has a similar recording. decision = right (the same song) or wrong (a different song "
    "or version). Rows with AcousticBrainz data come first: they decide what enters the audio dataset.",
    "no artist: the wiki gives only the title; 'details' lists who recorded it. Write the artist in 'artist (yours)' "
    "if you know it, or leave the row empty.",
    "both orders: 'A - B' works both ways round; 'details' shows the two readings. decision = right (the first "
    "reading), wrong, or not a song.",
    "Any row: decision = not a song for playlists, albums, descriptions.",
    "LLM suggests: a language model's answer for the rows you left empty (decision, artist, confidence). High-"
    "confidence answers are applied; 'now' shows the result. Order: to do (nobody decided yet), then the "
    "model's decisions, then yours. Your decision always replaces the model's.",
    "Where the model gave an artist, right = that artist is right. A note alone keeps the song as the wiki gives it, "
    "without the model's answer.",
]
OPTIONAL_TABS = {
    "songs not found": (["title", "artist", "aesthetics", "why", "pages", "lines"],
                        ["decision", "corrected_title", "corrected_artist", "corrected_mbid", "note"], "keep,drop,fix",
                        "keep = a real song MusicBrainz lacks; drop = not a song (playlist, typo, description)"),
    "merged duplicates": (["title", "artist", "why", "aesthetics", "pages"], ["decision", "note"], "ok,split",
                          "split = they are different songs after all"),
    "artists to check": (["status", "why", "name", "page", "section", "line"],
                         ["decision", "corrected_mbid", "note"], "keep,drop,fix",
                         "keep = a real artist (add to the graph); drop = a genre or not an artist"),
}
FONT, BOLD = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
GREY, YELLOW = PatternFill("solid", fgColor="E7E6E6"), PatternFill("solid", fgColor="FFF2CC")
WIDE = {"names": 60, "why": 40, "lines": 40, "line": 40, "pages": 40, "wiki line": 45, "details": 50,
        "MusicBrainz suggests": 40, "recording": 22, "LLM suggests": 28, "LLM reason": 45, "now": 22}
MID = {"title", "artist", "name", "label", "song", "mb_title", "mb_artist_credit", "note", "artist (yours)"}
WRAP = {"why", "lines", "line", "names", "wiki line", "details", "MusicBrainz suggests", "LLM suggests", "LLM reason"}
NOW = {"matched": "identified", "unmatched": "no recording", "not a song": "dropped: not a song",
       "loose": "near match", "ambiguous": "no artist", "both orders": "both orders"}


def read(name):
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def songs_to_check():
    llm = {r["song_key"]: r for r in read("llm_decisions.csv")}
    rows = []
    for s in read("songs_to_check.csv"):
        m = llm.get(s["song_key"]) if s["decided_by"] != "hand" else None
        answer = (m["decision"] + (f": {m['artist']}" if m["artist"] else "") + f" ({m['confidence']})") if m else ""
        done = s["decided_by"] or ""
        rows.append({"what": WHAT[s["status"]], "title": s["title"], "artist": s["artist"],
                     "aesthetics": s["aesthetics"].replace(";", "; "), "wiki line": s["lines"],
                     "MusicBrainz suggests": s["suggests"] if s["status"] == "loose" else "",
                     "recording": f"https://musicbrainz.org/recording/{s['mbid']}" if s["mbid"] else "",
                     "AcousticBrainz submissions": int(s["ab_submissions"] or 0),
                     "details": s["why"].removeprefix("near match: ").removeprefix("no artist given; "),
                     "LLM suggests": answer, "LLM reason": m["reason"] if m else "",
                     "now": "to do" if not done else f"{NOW.get(s['now'], s['now'])} ({'you' if done == 'hand' else 'LLM'})"})
    order = list(WHAT.values())
    first = lambda r: 0 if r["now"] == "to do" else 1 if r["now"].endswith("(LLM)") else 2   # to do, model, hand
    return sorted(rows, key=lambda r: (first(r), order.index(r["what"]), -r["AcousticBrainz submissions"],
                                       r["title"].lower()))


def export_decisions(edits):
    """The hand decisions -> song_decisions.csv, each row found by its what, title and artist in songs_to_check.csv
    (songs.csv before the first checks)."""
    status_of = {v: k for k, v in WHAT.items()}
    listed = read("songs_to_check.csv") or [s for s in read("songs.csv") if s["status"] in WHAT]
    key_of = {(s["status"], s["title"], s["artist"]): s["song_key"] for s in listed}
    model = {r["song_key"]: r for r in read("llm_decisions.csv")}
    out, lost = [], 0
    for (what, title, artist), v in edits.get("songs to check", {}).items():
        key = key_of.get((status_of.get(what, ""), title, artist))
        if not key:
            lost += 1
            continue
        decision, given = str(v.get("decision") or "").strip(), str(v.get("artist (yours)") or "").strip()
        m = model.get(key, {})
        if decision == "right" and not given and m.get("decision") == "artist":   # the model's artist is right
            decision, given = "", m["artist"]
        if what == "no artist" and decision in ("right", "wrong"):   # no recording to be right or wrong
            decision = ""
        out.append({"song_key": key, "what": what, "title": title, "wiki_artist": artist,
                    "decision": decision, "artist": given, "note": str(v.get("note") or "").strip()})
    with open(os.path.join(DATA, "song_decisions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["song_key", "what", "title", "wiki_artist", "decision", "artist", "note"])
        w.writeheader()
        w.writerows(out)
    print(f"  hand decisions: {len(out)} rows -> song_decisions.csv" + (f" ({lost} no longer listed)" if lost else ""))


def optional_tabs():
    review = read("song_review.csv")
    return {
        "songs not found": [r for r in review if r["status"] == "unmatched"],
        "merged duplicates": [r for r in review if r["status"] == "merged"],
        "artists to check": read("artist_review.csv"),
    }


def kept(path, tabs):
    """Yellow cells of an earlier run: {tab: {row key: {column: value}}}, the key being the first three columns."""
    if not os.path.exists(path):
        return {}
    wb, out = load_workbook(path), {}
    for tab, (cols, edit) in tabs.items():
        if tab not in wb.sheetnames:
            continue
        ws = wb[tab]
        head_row = next(n for n, row in enumerate(ws.iter_rows(values_only=True), 1) if row and row[0] == cols[0])
        head = [c.value for c in ws[head_row]]
        for row in ws.iter_rows(min_row=head_row + 1, values_only=True):
            values = {h: row[head.index(h)] for h in edit if h in head and row[head.index(h)] not in (None, "")}
            if values and row[0] != "EXAMPLE":
                out.setdefault(tab, {})[tuple(str(row[head.index(c)] or "") for c in cols[:3])] = values
    return out


def sheet(wb, tab, rows, cols, edit, options, intro, edits, example=None):
    ws = wb.create_sheet(tab)
    for line in intro:
        ws.append([line])
        ws.cell(ws.max_row, 1).font = BOLD if ws.max_row == 1 else FONT
    top = ws.max_row + 1
    ws.append(cols + edit)
    data = ([example] if example else []) + rows
    for r in data:
        key = tuple(str(r.get(c, "")) for c in cols[:3])
        values = edits.get(tab, {}).get(key, {}) if r is not example else r
        ws.append([r.get(c, "") for c in cols] + [values.get(c, "") for c in edit])
    for i, h in enumerate(cols + edit, 1):
        ws.cell(top, i).font, ws.cell(top, i).fill = BOLD, YELLOW if h in edit else GREY
        ws.column_dimensions[get_column_letter(i)].width = WIDE.get(h, 30 if h in MID else 16)
        for n in range(top + 1, top + len(data) + 1):
            cell = ws.cell(n, i)
            cell.font = Font(name="Arial", size=10, italic=True, color="808080") if example and n == top + 1 else FONT
            cell.alignment = Alignment(vertical="top", wrap_text=h in WRAP)
            if h in edit:
                cell.fill = YELLOW
            if h == "recording" and cell.value:
                cell.hyperlink = cell.value
    ws.freeze_panes = ws.cell(top + 1, 1)
    if rows:
        ws.auto_filter.ref = f"A{top}:{get_column_letter(len(cols + edit))}{top + len(data)}"
    if options:
        col = get_column_letter(len(cols) + 1)
        dv = DataValidation(type="list", formula1=f'"{options}"', allow_blank=True)
        dv.add(f"{col}{top + 1}:{col}{top + max(len(data), 1)}")
        ws.add_data_validation(dv)
    print(f"  {tab:<18} {len(rows)}")


def main():
    tab = "songs to check"
    edits = kept(TO_CHECK, {tab: (CHECK_COLS, CHECK_EDIT)})
    export_decisions(edits)
    if sys.argv[1:2] == ["decisions"]:
        return
    rows = songs_to_check()
    example = {"what": "EXAMPLE", "title": "Ghost Town", "artist": "The Specials", "aesthetics": "2-tone",
               "wiki line": '* "Ghost Town" by The Specials', "MusicBrainz suggests": "Ghost Town (Live) — The Specials",
               "recording": "", "AcousticBrainz submissions": 3, "details": "(an example row, ignored)",
               "decision": "wrong", "artist (yours)": "", "note": "a live version, not the single"}
    wb = Workbook()
    wb.remove(wb.active)
    counts = {w: sum(1 for r in rows if r["what"] == w) for w in WHAT.values()}
    todo = sum(1 for r in rows if r["now"] == "to do")
    sheet(wb, tab, rows, CHECK_COLS, CHECK_EDIT, "right,wrong,not a song",
          [f"Songs to check: {len(rows)} (" + ", ".join(f"{k} {w}" for w, k in counts.items()) + f"); to do: {todo}"]
          + LEGEND, edits, example)
    wb.save(TO_CHECK)
    print(f"-> {TO_CHECK}")

    edits = kept(OPTIONAL, {t: (c, e) for t, (c, e, _, _) in OPTIONAL_TABS.items()})
    wb = Workbook()
    wb.remove(wb.active)
    for tab, rows in optional_tabs().items():
        cols, edit, options, hint = OPTIONAL_TABS[tab]
        sheet(wb, tab, rows, cols, edit, options,
              [f"{len(rows)} rows. Optional: for the graph's completeness only. {hint}. Fill only the yellow columns; "
               "an empty row keeps what the pipeline did."], edits)
    wb.save(OPTIONAL)
    print(f"-> {OPTIONAL}")


if __name__ == "__main__":
    main()
