"""Sheet to check a sample of the wiki sound links by hand -> data/music/wiki_sound_check.xlsx.

100 of the links llm_sound.py found (aesthetic -> sound concept, with the quote it rests on), drawn at random
with the seed "aesthetics-kg". The share of "no" is the error rate to report for the model's links. The
yellow columns are for the decisions; running the script again keeps them.

Usage: python3 wiki_sound_check.py   (system Python: openpyxl)
"""
import csv
import os
import random

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from rdflib import Graph, Namespace

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "music")
OUT = os.path.join(DATA, "wiki_sound_check.xlsx")
KG = os.path.join(HERE, "..", "data", "kg", "aesthetics-kg.clean.ttl")
VIBE = Namespace("https://w3id.org/vibe-ontology/")
SAMPLE, SEED = 100, "aesthetics-kg"
HEADERS = ["aesthetic", "concept", "quote", "wiki page", "right?", "note"]
EDITABLE = ["right?", "note"]


def main():
    with open(os.path.join(DATA, "wiki_sound_links.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["verified"] == "yes"]
    links = {}
    for r in rows:
        links.setdefault((r["aesthetic"], r["concept"]), []).append(r["quote"])
    sample = sorted(random.Random(SEED).sample(sorted(links), min(SAMPLE, len(links))))
    g = Graph()
    g.parse(KG)
    pages = {str(s).rsplit("/", 1)[1]: str(o) for s, o in g.subject_objects(VIBE.URL)}
    kept = {}
    if os.path.exists(OUT):
        ws = load_workbook(OUT)["links"]
        head = [c.value for c in ws[1]]
        for row in ws.iter_rows(min_row=2, values_only=True):
            kept[(row[0], row[1])] = {h: row[head.index(h)] for h in EDITABLE if row[head.index(h)] not in (None, "")}

    font, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    grey, yellow = PatternFill("solid", fgColor="E7E6E6"), PatternFill("solid", fgColor="FFF2CC")
    wb = Workbook()
    ws = wb.active
    ws.title = "links"
    ws.append(HEADERS)
    for a, concept in sample:
        url = pages.get(a, "")
        ws.append([a, concept, " | ".join(links[(a, concept)]), url, kept.get((a, concept), {}).get("right?"),
                   kept.get((a, concept), {}).get("note")])
    for i, h in enumerate(HEADERS, 1):
        ws.cell(1, i).font, ws.cell(1, i).fill = bold, yellow if h in EDITABLE else grey
        ws.column_dimensions[get_column_letter(i)].width = {"aesthetic": 24, "concept": 16, "quote": 70,
                                                            "wiki page": 30, "right?": 9, "note": 30}[h]
        for row in ws.iter_rows(min_row=2, min_col=i, max_col=i):
            row[0].font, row[0].alignment = font, Alignment(vertical="top", wrap_text=h == "quote")
            if h in EDITABLE:
                row[0].fill = yellow
    dv = DataValidation(type="list", formula1='"yes,no,unsure"', allow_blank=True)
    dv.add(f"E2:E{len(sample) + 1}")
    ws.add_data_validation(dv)
    ws.freeze_panes = "C2"

    help_ = wb.create_sheet("how to check")
    for text, f in [("How to check the wiki sound links", bold),
                    ("A model read each aesthetic's wiki definition and music sections and said which genres and sound "
                     "qualities the text gives its music, quoting the text. Fill only the yellow columns.", font),
                    ("right?  yes = the quote says this about the aesthetic's music; no = it does not (wrong concept, "
                     "or the quote is about something else, e.g. fashion); unsure.", font),
                    ("The wiki page link helps when the quote needs context.", font),
                    ("", font), ("Example rows", bold)]:
        help_.append([text])
        help_.cell(help_.max_row, 1).font = f
    for row in (["aesthetic", "concept", "quote", "right?", "note"],
                ["nu-metal", "rock", "fusion of heavy metal and alternative rock", "yes", ""],
                ["cottagecore", "rock", "flannel shirts from 90s rock bands", "no", "about clothes, not the music"]):
        help_.append(row)
        for c in help_[help_.max_row]:
            c.font = bold if row[0] == "aesthetic" else font
    help_.column_dimensions["A"].width = 24
    wb.save(OUT)
    print(f"{len(sample)} of {len(links)} links -> {OUT}")


if __name__ == "__main__":
    main()
