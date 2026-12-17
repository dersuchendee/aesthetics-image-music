"""Two workbooks for a person to check and extend the image data by hand.

1. check_gemini_sample.xlsx: a random sample of Gemini's new picks (data/pool/gemini_selection.csv),
   SAMPLE per aesthetic, each with its thumbnail, to mark keep / drop / unsure. Gemini's scores and
   reasons are not shown, so the check is independent; the sample gives the share of picks a person keeps.
2. add_images_by_tier.xlsx: the aesthetics with fewer than TARGET images (training images in
   data/splits/images.csv plus Gemini's new picks), one tab per tier (none, 1-4, 5-9), one row per
   aesthetic with empty cells for Wikimedia Commons file links. Held-out aesthetics (no training data)
   are not listed. Song aesthetics come first in each tab: cross-modal retrieval needs their images.

Left out of both: data/pool/left_out.csv (sexual themes) and SENSITIVE (names with sexual connotations,
until decided). Output in data/pool/handcheck/. Usage: python3 pool/handcheck_sheets.py
"""
import csv
import glob
import io
import json
import os
import random
import sys
import urllib.parse
from collections import Counter, defaultdict

from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from commons_check import aesthetic_info  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "pool")
OUT = os.path.join(DATA, "handcheck")
SAMPLE, TARGET, SEED = 5, 10, "handcheck-2026-12"
SENSITIVE = {"lolicore", "kinderwhore"}
THUMB_BOX = (160, 112)  # px, fits the image column and row height below

FONT = Font(name="Arial", size=10)
BOLD = Font(name="Arial", size=10, bold=True)
TITLE = Font(name="Arial", size=14, bold=True)
GREY = Font(name="Arial", size=9, color="808080")
LINK = Font(name="Arial", size=10, color="0563C1", underline="single")
HEAD_FILL = PatternFill("solid", fgColor="D9D9D9")
INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")
TOP = Alignment(vertical="top", wrap_text=True)
LINE = Border(bottom=Side(style="thin", color="BFBFBF"))

DECISIONS = ["keep", "drop", "unsure"]
REASONS = ["does not show the aesthetic", "refers to it only (document / portrait / sign)",
           "duplicate of another image", "sexual or inappropriate", "other"]


def link(cell, url, text):
    cell.value, cell.hyperlink, cell.font = text, url, LINK


def header(ws, names, widths):
    for c, (name, width) in enumerate(zip(names, widths), 1):
        cell = ws.cell(row=1, column=c, value=name)
        cell.font, cell.fill, cell.alignment = BOLD, HEAD_FILL, TOP
        ws.column_dimensions[cell.column_letter].width = width
    ws.freeze_panes = "A2"


def thumbnail(path):
    im = Image.open(path)
    im = (im.convert("RGBA") if im.mode in ("P", "LA") else im).convert("RGB")
    im.thumbnail(THUMB_BOX)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    buf.seek(0)
    return XLImage(buf)


def instructions(ws, title, lines, example_head, example_row, counters):
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 34, 90
    ws["A1"].value, ws["A1"].font = title, TITLE
    r = 3
    for text in lines:
        cell = ws.cell(row=r, column=1, value=text)
        cell.font = BOLD if text.endswith(":") else FONT
        cell.alignment = Alignment(wrap_text=False)
        r += 1
    r += 1
    ws.cell(row=r, column=1, value="Example row").font = BOLD
    r += 1
    for c, (h, v) in enumerate(zip(example_head, example_row), 1):
        ws.cell(row=r, column=c, value=h).font = BOLD
        ws.cell(row=r + 1, column=c, value=v).font = FONT
        ws.cell(row=r + 1, column=c).fill = INPUT_FILL if h in counters.get("_inputs", ()) else PatternFill()
    r += 3
    ws.cell(row=r, column=1, value="Progress (updates by itself)").font = BOLD
    for label, formula, fmt in counters["rows"]:
        r += 1
        ws.cell(row=r, column=1, value=label).font = FONT
        cell = ws.cell(row=r, column=2, value=formula)
        cell.font, cell.number_format, cell.alignment = FONT, fmt, Alignment(horizontal="left")


def check_workbook(info, selection):
    rng = random.Random(SEED)
    by_aesthetic = defaultdict(list)
    for r in selection:
        by_aesthetic[r["aesthetic"]].append(r)
    rows = []
    for slug in sorted(by_aesthetic, key=lambda s: info[s][0].casefold()):
        picks = sorted(by_aesthetic[slug], key=lambda r: r["image_id"])
        rows += rng.sample(picks, min(SAMPLE, len(picks)))

    wb = Workbook()
    ws = wb.active
    ws.title = "How to check"
    ws2 = wb.create_sheet("Check")
    names = ["#", "Aesthetic", "Image", "File on Wikimedia Commons", "Aesthetics Wiki page",
             "Decision", "If drop: why", "Notes", "image_id", "aesthetic_id"]
    header(ws2, names, [5, 22, 24, 40, 18, 11, 30, 30, 12, 14])
    decision = DataValidation(type="list", formula1='"' + ",".join(DECISIONS) + '"', allow_blank=True)
    reason = DataValidation(type="list", formula1='"' + ",".join(REASONS) + '"', allow_blank=True)
    ws2.add_data_validation(decision)
    ws2.add_data_validation(reason)
    for i, r in enumerate(rows, 2):
        label, wiki, _ = info[r["aesthetic"]]
        ws2.row_dimensions[i].height = 90
        values = [i - 1, label, None, None, None, None, None, None, r["image_id"], r["aesthetic"]]
        for c, v in enumerate(values, 1):
            cell = ws2.cell(row=i, column=c, value=v)
            cell.font, cell.alignment, cell.border = FONT, TOP, LINE
        for c in (9, 10):
            ws2.cell(row=i, column=c).font = GREY
        ws2.add_image(thumbnail(os.path.join(DATA, r["folder"], r["image_id"] + ".jpg")), f"C{i}")
        link(ws2.cell(row=i, column=4), r["description_url"], r["file_title"].removeprefix("File:"))
        link(ws2.cell(row=i, column=5), wiki, "definition")
        for c in (6, 7, 8):
            ws2.cell(row=i, column=c).fill = INPUT_FILL
    last = len(rows) + 1
    decision.add(f"F2:F{last}")
    reason.add(f"G2:G{last}")

    instructions(ws, "Check a sample of Gemini's image picks", [
        "What this is:",
        f"Gemini chose Wikimedia Commons images for each aesthetic. This is a random sample of {SAMPLE} of its picks per",
        f"aesthetic ({len(rows)} images, {len(by_aesthetic)} aesthetics). Your decisions tell us how many of its picks a person would keep.",
        "",
        "How to do it:",
        "1. Open the Check tab. Each row is one image, with a small copy in the Image column.",
        "2. If you do not know the aesthetic, open its Aesthetics Wiki page (definition link).",
        "3. Fill in only the yellow cells: Decision (keep / drop / unsure), and if drop, why. Notes are optional.",
        "4. Keep = the image itself shows the aesthetic (clothing, objects, places, design, graphic style).",
        "   Drop = it does not, or it only refers to it: a document, a portrait of an associated artist, a sign.",
        "   Logos, typography and graphic design count when they are themselves in the aesthetic's style.",
        "5. Click the file name to see the full image on Commons when the small copy is not enough.",
        "Do not change the grey columns (image_id, aesthetic_id): they link your answers back to the data.",
    ], ["Aesthetic", "File on Wikimedia Commons", "Decision", "If drop: why", "Notes"],
        [info[rows[0]["aesthetic"]][0], rows[0]["file_title"].removeprefix("File:"), "drop", REASONS[1],
         "(example only: shows the format)"],
        {"_inputs": ("Decision", "If drop: why", "Notes"), "rows": [
            ("Images to check", f"=COUNTA(Check!J2:J{last})", "0"),
            ("Checked", f"=COUNTA(Check!F2:F{last})", "0"),
            ("Keep", f'=COUNTIF(Check!F2:F{last},"keep")', "0"),
            ("Drop", f'=COUNTIF(Check!F2:F{last},"drop")', "0"),
            ("Unsure", f'=COUNTIF(Check!F2:F{last},"unsure")', "0"),
            ("Share kept (of checked)", None, "0.0%"),
        ]})
    r = ws.max_row  # the share: Keep over Checked, the rows 3 and 4 above it
    ws.cell(row=r, column=2).value = f'=IF(B{r - 4}=0,"",B{r - 3}/B{r - 4})'
    path = os.path.join(OUT, "check_gemini_sample.xlsx")
    wb.calculation.fullCalcOnLoad = True  # openpyxl stores no results; the counters compute on opening
    wb.save(path)
    print(f"{path}: {len(rows)} images, {len(by_aesthetic)} aesthetics")


def add_workbook(info, selection, plans, song, held, left):
    rows = list(csv.DictReader(open(os.path.join(ROOT, "data", "splits", "images.csv"))))
    train = Counter(a for r in rows if r["split"] == "train" for a in r["aesthetics"].split(";"))
    picks = Counter(r["aesthetic"] for r in selection)
    have = {s: train[s] + picks[s] for s in plans if s not in held | left | SENSITIVE}
    tiers = [("No images", lambda n: n == 0), ("1-4 images", lambda n: 1 <= n <= 4),
             ("5-9 images", lambda n: 5 <= n < TARGET)]
    example = next(r for r in selection if 1 <= have.get(r["aesthetic"], 0) < TARGET)

    wb = Workbook()
    ws = wb.active
    ws.title = "How to add"
    names = ["Aesthetic", "Has songs", "Images now", "Add up to", "What it looks like (summary written by Gemini)",
             "Aesthetics Wiki", "Commons search", "Category 1", "Category 2", "Category 3"] + \
            [f"Image {k}" for k in range(1, TARGET + 1)] + ["Notes", "aesthetic_id"]
    first_image = names.index("Image 1") + 1
    counters, total = [], 0
    for title, test in tiers:
        slugs = sorted((s for s, n in have.items() if test(n)),
                       key=lambda s: (s not in song, info[s][0].casefold()))
        tab = wb.create_sheet(f"{title} ({len(slugs)})")
        header(tab, names, [20, 8, 8, 8, 60, 12, 12, 18, 18, 18] + [16] * TARGET + [30, 14])
        tab.freeze_panes = "B2"
        for i, s in enumerate(slugs, 2):
            label, wiki, _ = info[s]
            p = plans[s]
            need = TARGET - have[s]
            total += need
            summary = p.get("visual_summary", "")
            tab.row_dimensions[i].height = max(30, 13 * (len(summary) // 75 + 1))
            values = [label, "yes" if s in song else "", have[s], need, summary]
            for c in range(1, len(names) + 1):
                cell = tab.cell(row=i, column=c, value=values[c - 1] if c <= len(values) else None)
                cell.font, cell.alignment, cell.border = FONT, TOP, LINE
            link(tab.cell(row=i, column=6), wiki, "definition")
            search = "https://commons.wikimedia.org/w/index.php?" + urllib.parse.urlencode(
                {"search": label, "title": "Special:MediaSearch", "type": "image"})
            link(tab.cell(row=i, column=7), search, "search")
            cats = list(dict.fromkeys(c.removeprefix("Category:").strip() for c in
                                      p.get("commons_categories", []) +
                                      [c for x in p.get("related_subjects", []) for c in x["commons_categories"]]))
            for k, cat in enumerate(cats[:3]):
                link(tab.cell(row=i, column=8 + k),
                     "https://commons.wikimedia.org/wiki/Category:" + urllib.parse.quote(cat.replace(" ", "_")), cat)
            for k in range(TARGET):
                tab.cell(row=i, column=first_image + k).fill = INPUT_FILL if k < need else PatternFill()
            tab.cell(row=i, column=first_image + TARGET).fill = INPUT_FILL
            tab.cell(row=i, column=len(names)).value, tab.cell(row=i, column=len(names)).font = s, GREY
        last = max(len(slugs) + 1, 2)
        ref = f"'{tab.title}'!"
        img_range = f"{ref}{tab.cell(row=2, column=first_image).column_letter}2:" \
                    f"{tab.cell(row=last, column=first_image + TARGET - 1).column_letter}{last}"
        counters += [(f"{title}: aesthetics", f"=COUNTA({ref}A2:A{last})", "0"),
                     (f"{title}: images to add", f"=SUM({ref}D2:D{last})", "0"),
                     (f"{title}: links added", f"=COUNTA({img_range})", "0")]
        print(f"  {tab.title}: {len(slugs)} aesthetics, {sum(TARGET - have[s] for s in slugs)} images to add")

    instructions(ws, "Add images by hand", [
        "What this is:",
        f"These aesthetics have fewer than {TARGET} images in the dataset (training images plus Gemini's picks).",
        "One tab per tier: no images, 1-4, 5-9. Each row is one aesthetic. Aesthetics with songs come first:",
        "they matter most, because the music part of the study needs their images.",
        "",
        "How to do it:",
        "1. Read the summary, or the Aesthetics Wiki definition, to see what the aesthetic looks like.",
        "2. Find images on Wikimedia Commons only (the search link and category links help). Commons files have",
        "   open licences, which we record automatically. Do not use images from the Aesthetics Wiki or other sites.",
        "3. Paste the link of each file's Commons page into the yellow Image cells, one link per cell:",
        "   https://commons.wikimedia.org/wiki/File:... (the page of the file, not a search result).",
        "4. 'Add up to' is how many images would bring the aesthetic to " + str(TARGET) + ". Fewer is fine; leave cells empty",
        "   when Commons has nothing good, and say so in Notes.",
        "What makes a good image:",
        "- the image itself shows the aesthetic: clothing, styling, objects, places, design, graphic style;",
        "- not a document or text about it, a portrait of an associated artist, or an exhibition sign;",
        "- logos, typography and graphic design count when they are themselves in the aesthetic's style;",
        "- no nudity or sexual content; at most 3 images by the same photographer; no near-copies of one image.",
        "Do not change the grey aesthetic_id column: it links your links back to the data.",
    ], ["Aesthetic", "Image 1", "Notes"],
        [info[example["aesthetic"]][0], example["description_url"], "Commons has few photos of this; added 2"],
        {"_inputs": ("Image 1", "Notes"), "rows": counters})
    path = os.path.join(OUT, "add_images_by_tier.xlsx")
    wb.calculation.fullCalcOnLoad = True
    wb.save(path)
    print(f"{path}: {total} images to add in all")


def main():
    os.makedirs(OUT, exist_ok=True)
    info = aesthetic_info()
    left = {r["aesthetic"] for r in csv.DictReader(open(os.path.join(DATA, "left_out.csv")))}
    selection = [r for r in csv.DictReader(open(os.path.join(DATA, "gemini_selection.csv")))
                 if r["folder"] == "new_images" and r["aesthetic"] not in left | SENSITIVE]
    plans = {}
    for f in glob.glob(os.path.join(DATA, "gemini", "aesthetics", "*.json")):
        d = json.load(open(f))
        if "plan" in d:
            plans[os.path.basename(f)[:-5]] = d["plan"]
    songs = csv.DictReader(open(os.path.join(ROOT, "data", "splits", "songs.csv")))
    song = {l for r in songs if r["features"] == "yes" and r["split"] in ("train", "val", "test")
            for l in r["aesthetics"].split(";") if l}
    held_report = json.load(open(os.path.join(ROOT, "data", "splits", "songs_report.json")))["held_out"]
    held = set(held_report["with_images"]) | set(held_report["without_images"])
    check_workbook(info, selection)
    add_workbook(info, selection, plans, song, held, left)


if __name__ == "__main__":
    main()
