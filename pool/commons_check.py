"""Sheet to check the Commons image pool by hand -> data/pool/commons_check.xlsx.

The pool's labels come from a chain: aesthetic -> Wikidata item (the KG's owl:sameAs) ->
Commons category (P373) and image (P18) -> up to 20 files of the category (build_pool.py).
Two places can go wrong, so two tabs:

  aesthetics  every aesthetic with images (240), most images first: the wiki's definition
              next to the Wikidata item and the Commons category, with 3 of its images.
              Is the Wikidata item this aesthetic ("industrial" -> industrial design is
              not)? Do the images fit?
  images      200 images drawn at random (seed "aesthetics-kg"): does the image show its
              aesthetic? The share of "no" is the label error to report.

The yellow columns are for the decisions; running the script again keeps them (by
aesthetic, by image). Thumbnails are the pool's local 330px files, shrunk.

The decisions also go to data/pool/commons_dropped.csv, which splits/split_images.py reads
(agreed 22 November 2026): an aesthetic with "no" for its Wikidata item or its images loses
that label on every image (a row with an aesthetic), and a sampled image with "no" leaves the
pool (a row with an image_id). An image with no label left leaves the pool too.

Usage: python3 commons_check.py   (system Python: openpyxl, Pillow, rdflib)
"""
import csv
import io
import os
import random

from openpyxl import Workbook, load_workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from PIL import Image
from rdflib import Graph, URIRef

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data", "pool")
KG = os.path.join(ROOT, "data", "kg", "aesthetics-kg.clean.ttl")
OUT = os.path.join(DATA, "commons_check.xlsx")
DROPPED = os.path.join(DATA, "commons_dropped.csv")
R = "https://w3id.org/aesthetics-kg/resource/aesthetic/"
SAMPLE, SEED, PER_AESTHETIC = 200, "aesthetics-kg", 3

AESTHETIC_HEADERS = ["aesthetic", "wiki page", "wiki definition", "wikidata", "wikidata label",
                     "wikidata description", "wikidata types", "commons category", "images", "image 1", "image 2",
                     "image 3", "wikidata right?", "images fit?", "note"]
IMAGE_HEADERS = ["image", "aesthetic", "label from", "file", "uploader", "shows the aesthetic?", "note", "image_id"]
EDITABLE = {"wikidata right?": "yes,no,unsure", "images fit?": "yes,mostly,no", "shows the aesthetic?": "yes,no,unsure",
            "note": None}


def aesthetic_info():
    """{slug: (label, wiki url, definition)} from the clean KG."""
    g = Graph()
    g.parse(KG)
    info = {}
    for s, p, o in g:
        if isinstance(s, URIRef) and str(s).startswith(R):
            d = info.setdefault(str(s)[len(R):], {})
            name = str(p).rsplit("/", 1)[-1].split("#")[-1]
            if name in ("prefLabel", "URL", "definition") and name not in d:
                d[name] = str(o)
    return {k: (v.get("prefLabel", k), v.get("URL", ""), v.get("definition", "")) for k, v in info.items()}


def thumb(path, size):
    im = Image.open(path)
    im.thumbnail((size, size))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=80)
    buf.seek(0)
    x = XLImage(buf)
    x.width, x.height = im.size
    return x


def kept(sheet, key):
    """The filled yellow cells of a sheet in the existing file, by its key column."""
    if not os.path.exists(OUT):
        return {}
    ws = load_workbook(OUT)[sheet]
    head = [c.value for c in ws[1]]
    out = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        filled = {h: row[head.index(h)] for h in EDITABLE if h in head and row[head.index(h)] not in (None, "")}
        if filled and row[head.index(key)]:
            out[row[head.index(key)]] = filled
    return out


def write_dropped(info):
    """commons_dropped.csv from the decisions in the saved file."""
    slug_of = {}
    for slug, (label, _, _) in info.items():
        slug_of.setdefault(label, []).append(slug)
    rows = []
    for label, d in kept("aesthetics", "aesthetic").items():
        if "no" in (d.get("wikidata right?"), d.get("images fit?")):
            assert len(slug_of[label]) == 1, label
            what = "wrong Wikidata item" if d.get("wikidata right?") == "no" else "images do not fit"
            rows.append({"image_id": "", "aesthetic": slug_of[label][0], "why": f"{what}: {d.get('note') or ''}".rstrip(": ")})
    for image_id, d in kept("images", "image_id").items():
        if d.get("shows the aesthetic?") == "no":
            rows.append({"image_id": image_id, "aesthetic": "",
                         "why": f"does not show its aesthetic: {d.get('note') or ''}".rstrip(": ")})
    with open(DROPPED, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "aesthetic", "why"])
        w.writeheader()
        w.writerows(rows)
    return rows


def link(cell, url, text):
    cell.value, cell.hyperlink = text, url
    cell.font = Font(name="Arial", size=10, color="0563C1", underline="single")


def sheet(wb, title, headers, widths, rows, height):
    font, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    grey, yellow = PatternFill("solid", fgColor="E7E6E6"), PatternFill("solid", fgColor="FFF2CC")
    ws = wb.create_sheet(title)
    ws.append(headers)
    for i, h in enumerate(headers, 1):
        ws.cell(1, i).font, ws.cell(1, i).fill = bold, yellow if h in EDITABLE else grey
        ws.column_dimensions[get_column_letter(i)].width = widths[h]
    for n, r in enumerate(rows, 2):
        ws.row_dimensions[n].height = height
        for i, h in enumerate(headers, 1):
            cell = ws.cell(n, i)
            value = r.get(h)
            if isinstance(value, tuple):
                link(cell, *value)
            elif isinstance(value, XLImage):
                ws.add_image(value, cell.coordinate)
            else:
                cell.value, cell.font = value, font
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            if h in EDITABLE:
                cell.fill = yellow
    for h, options in EDITABLE.items():
        if h in headers and options:
            col = get_column_letter(headers.index(h) + 1)
            dv = DataValidation(type="list", formula1=f'"{options}"', allow_blank=True)
            dv.add(f"{col}2:{col}{len(rows) + 1}")
            ws.add_data_validation(dv)
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions
    return ws


def main():
    with open(os.path.join(DATA, "aesthetic_category_mapping.csv"), encoding="utf-8") as f:
        mapping = {r["aesthetic"]: r for r in csv.DictReader(f)}
    with open(os.path.join(DATA, "manifest.csv"), encoding="utf-8") as f:
        images = [r for r in csv.DictReader(f) if r["download_failed"] != "True"]
    for r in images:
        r["aesthetics"] = [l.rsplit("/", 1)[1] for l in r["labels"].split("|") if l]
        r["path"] = os.path.join(ROOT, r["local_path"])
    info = aesthetic_info()
    by_aesthetic = {}
    for r in images:
        for a in r["aesthetics"]:
            by_aesthetic.setdefault(a, []).append(r)

    edits = kept("aesthetics", "aesthetic")
    rows = []
    for a, imgs in sorted(by_aesthetic.items(), key=lambda x: (-len(x[1]), x[0])):
        m, (label, url, definition) = mapping.get(a, {}), info.get(a, (a, "", ""))
        picks = random.Random(f"{SEED}:{a}").sample(imgs, min(PER_AESTHETIC, len(imgs)))
        cat = m.get("commons_categories", "")
        row = {"aesthetic": label, "wiki page": (url, url.rsplit("/", 1)[-1]) if url else "",
               "wiki definition": " ".join(definition.split())[:400],
               "wikidata": (f"https://www.wikidata.org/wiki/{m['wikidata']}", m["wikidata"]) if m.get("wikidata") else "",
               "wikidata label": m.get("wikidata_label", ""), "wikidata description": m.get("wikidata_description", ""),
               "wikidata types": m.get("wikidata_types", "").replace("|", ", "),
               "commons category": (f"https://commons.wikimedia.org/wiki/Category:{cat.replace(' ', '_')}", cat)
               if cat else "(none: the Wikidata image only)", "images": len(imgs)}
        for i, p in enumerate(picks, 1):
            row[f"image {i}"] = thumb(p["path"], 120)
        row.update(edits.get(label, {}))
        rows.append(row)

    wb = Workbook()
    wb.remove(wb.active)
    sheet(wb, "aesthetics", AESTHETIC_HEADERS,
          {"aesthetic": 18, "wiki page": 16, "wiki definition": 45, "wikidata": 11, "wikidata label": 18,
           "wikidata description": 30, "wikidata types": 16, "commons category": 20, "images": 7, "image 1": 18,
           "image 2": 18, "image 3": 18, "wikidata right?": 10, "images fit?": 10, "note": 28}, rows, 95)

    edits = kept("images", "image_id")
    sample = sorted(random.Random(SEED).sample(images, SAMPLE),
                    key=lambda r: (info.get(r["aesthetics"][0], (r["aesthetics"][0],))[0].lower(), r["image_id"]))
    rows = []
    for r in sample:
        row = {"image": thumb(r["path"], 200),
               "aesthetic": ", ".join(info.get(a, (a,))[0] for a in r["aesthetics"]),
               "label from": r["label_sources"].replace("commons:", "").replace("|", ", "),
               "file": (r["description_url"], r["file_title"].removeprefix("File:")), "uploader": r["uploader"],
               "image_id": r["image_id"]}
        row.update(edits.get(r["image_id"], {}))
        rows.append(row)
    sheet(wb, "images", IMAGE_HEADERS, {"image": 30, "aesthetic": 20, "label from": 24, "file": 32, "uploader": 18,
                                        "shows the aesthetic?": 12, "note": 30, "image_id": 12}, rows, 155)

    font, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    help_ = wb.create_sheet("how to check")
    lines = [
        ("How to check the Commons image pool", bold),
        ("Each image's aesthetic comes from a chain: the aesthetic's Wikidata item (the KG's owl:sameAs) -> its "
         "Commons category -> up to 20 files of that category. Fill only the yellow columns.", font),
        ("", font),
        ("Tab 'aesthetics' (240 rows, most images first; the top rows matter most):", bold),
        ("wikidata right?  yes = the Wikidata item is this aesthetic; no = another thing (industrial -> industrial "
         "design; clockpunk -> a typeface); unsure. Compare the wiki definition with the Wikidata description.", font),
        ("images fit?  yes / mostly / no, from the 3 images and, if needed, the Commons category link.", font),
        ("", font),
        ("Tab 'images' (200 images drawn at random): shows the aesthetic?  yes / no / unsure. Judge the image, "
         "not the file name. The share of 'no' is the label error we report.", font),
        ("note: anything else, e.g. 'a map, not an example', 'same photo as another one'.", font),
        ("", font),
        ("Example rows", bold),
    ]
    for text, f in lines:
        help_.append([text])
        help_.cell(help_.max_row, 1).font = f
    help_.append(["aesthetic", "wikidata label", "wikidata right?", "images fit?", "note"])
    help_.append(["Industrial", "industrial design", "no", "no", "the wiki page is about the music subculture"])
    help_.append(["Art Deco", "Art Deco", "yes", "yes", ""])
    for row in help_.iter_rows(min_row=help_.max_row - 2):
        for cell in row:
            cell.font = bold if cell.row == help_.max_row - 2 else font
    help_.column_dimensions["A"].width = 22
    wb.save(OUT)
    dropped = write_dropped(info)
    print(f"{len(by_aesthetic)} aesthetics, {SAMPLE} sampled images -> {OUT}")
    print(f"{sum(1 for r in dropped if r['aesthetic'])} labels and {sum(1 for r in dropped if r['image_id'])} "
          f"images dropped -> {DROPPED}")


if __name__ == "__main__":
    main()
