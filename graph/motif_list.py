"""Visible-objects list for a manual check -> data/kg/motif_review.xlsx.

One row per vibe:Motif and vibe:FoodItem node of the clean KG, with a first guess
of whether an image can show it, so that the open-vocabulary detector is only
prompted with things it can find. Abstract motifs ("nostalgia", "magic") stay in
the KG; they are only left out of the detector vocabulary.

The guess comes from WordNet (NLTK, local). The head noun of the label (the last
word before "at", "of", "with"..., in each part of "a / b" or "a and b") is looked
up, singular first, and the categories of its first three noun senses decide:
  object    artifact, natural object, animal, plant, food, body, person
  material  substance (leather, fur, neon)
  scene     location (cityscapes, urban scenes)
  look      visual words WordNet files as abstract (patterns, designs, glitter,
            prints, stripes) and phenomena (lights, fire, smoke)
  graphic?  communication only (logos, brands, word art): visible as text or signs,
            or not at all
  abstract  none of the above (feelings, ideas, acts, states)
  unsure    the head noun is not in WordNet (tracksuits, gifs); a known word at its
            end is tried as a hint (track-suit -> suit)
A label is visible when any of its parts is; when that part's main WordNet sense is
abstract ("horror", whose third sense is an artifact), it is marked "?" instead.
Food items are visible.

The yellow columns are for the decision (yes / no) and corrections; running the
script again keeps them (by node; by label for a file without the node column).
The motifs are read from the KG as clean_kg.py leaves it before its motif step
(steps 0-6), so the list never sees labels that step has already cleaned.

Checked on 20 November 2026 by a second annotator: every '?' decided, the yes/no
guesses looked over (one changed), kinds corrected where wrong.

Also writes data/kg/motif_decisions.csv: one row per node with the final visible
(the decision, or the guess where there is none) and kind. clean_kg.py applies it
in step 8 as vibe:isVisible; see MOTIFS.md.

Usage: python3 motif_list.py   (system Python: it has NLTK's WordNet and openpyxl), then ../.venv/bin/python clean_kg.py
"""
import csv
import os
import re
import sys
from collections import Counter

from nltk.corpus import wordnet as wn
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from rdflib import RDF, RDFS, Graph

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import clean_kg  # noqa: E402
from clean_kg import R, VIBE  # noqa: E402

OUT = os.path.join(HERE, "..", "data", "kg", "motif_review.xlsx")
DECISIONS = clean_kg.MOTIF_DECISIONS

LEXNAME_KIND = {
    "artifact": "object", "object": "object", "animal": "object", "plant": "object", "food": "object",
    "body": "object", "person": "object",
    "substance": "material", "location": "scene", "phenomenon": "look", "shape": "look",
}
VISUAL_WORDS = {"pattern", "design", "print", "texture", "shape", "silhouette", "glitter", "sparkle", "glow",
                "shine", "stripe", "plaid", "check", "gradient", "color", "colour", "tone", "hue", "layering",
                "aesthetic", "motif", "ornament", "decoration", "detail", "imagery", "visual", "graphic", "style"}
KIND_ORDER = ["object", "material", "scene", "look", "food", "graphic?", "unsure", "abstract"]
VISIBLE = {"object": "yes", "material": "yes", "scene": "yes", "look": "yes", "food": "yes",
           "graphic?": "?", "unsure": "?", "abstract": "no"}
CUT = re.compile(r"\b(?:of|at|in|on|with|without|from|for|under|over|like|as|to|by|featuring|during|inspired)\b")
SPLIT = re.compile(r"\s*(?:/|,|;|\band\b|\bor\b|&)\s*")

HEADERS = ["label", "class", "aesthetics", "examples", "kind", "visible", "head", "wordnet", "decision",
           "corrected_kind", "detector_label", "note", "node"]
EDITABLE = ["decision", "corrected_kind", "detector_label", "note"]


def lemma_synsets(word):
    """Noun synsets of the word's most used base form (hearts -> heart, not the card game;
    crosses -> cross, not crosse)."""
    forms = [f for f in dict.fromkeys(wn._morphy(word, wn.NOUN) + [word]) if wn.synsets(f, pos=wn.NOUN)]
    if not forms:
        return word, []
    form = max(forms, key=lambda f: (sum(l.count() for s in wn.synsets(f, pos=wn.NOUN) for l in s.lemmas()
                                         if l.name().lower() == f), -forms.index(f)))
    return form, wn.synsets(form, pos=wn.NOUN)


def head_of(part):
    words = re.findall(r"[a-z][a-z'\-]*", CUT.split(part.lower())[0])
    return [w.strip("-'") for w in words if w.strip("-'")]


def classify_word(words):
    """(kind, head, wordnet note) for the words of one part of a label."""
    if not words:
        return None
    if len(words) >= 2:   # compounds WordNet knows: palm_tree, word_art
        form, synsets = lemma_synsets("_".join(words[-2:]))
        if synsets:
            return kind_of(form, synsets)
    form, synsets = lemma_synsets(words[-1])
    if form in VISUAL_WORDS or form.rstrip("s") in VISUAL_WORDS:
        return "look", form, "visual word"
    if synsets:
        return kind_of(form, synsets)
    for i in range(1, len(form) - 2):   # tracksuit -> suit
        tail_form, tail = lemma_synsets(form[i:])
        if tail and len(form[i:]) >= 4:
            kind, _, note = kind_of(tail_form, tail)
            return "unsure", form, f"not in WordNet; ends like '{tail_form}' ({kind})"
    return "unsure", form, "not in WordNet"


def kind_of(form, synsets):
    lexnames = [s.lexname().split(".")[1] for s in synsets[:3]]
    note = f"{', '.join(lexnames)}: {synsets[0].definition()[:60]}"
    kinds = [LEXNAME_KIND[l] for l in lexnames if l in LEXNAME_KIND]
    if kinds:
        mixed = lexnames[0] not in LEXNAME_KIND   # the main sense is abstract: "horror", "hearts"
        return min(kinds, key=KIND_ORDER.index), form, ("main sense abstract; " if mixed else "") + note
    if "communication" in lexnames:
        return "graphic?", form, note
    return "abstract", form, note


def classify(label):
    text = re.sub(r"\(.*?\)", "", label)
    results = [r for r in (classify_word(head_of(p)) for p in SPLIT.split(text) if p.strip()) if r]
    if not results:
        return "unsure", "", "no noun found"
    best = min(results, key=lambda r: KIND_ORDER.index(r[0]))
    return best


def kept_edits():
    """The filled yellow cells, by node and by (label, class)."""
    if not os.path.exists(OUT):
        return {}, {}
    ws = load_workbook(OUT)["motifs"]
    head = [c.value for c in ws[1]]
    by_node, by_label = {}, {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        filled = {h: row[head.index(h)] for h in EDITABLE if h in head and row[head.index(h)] not in (None, "")}
        if row[0] and filled:
            by_label[(row[0], row[1])] = filled
            if "node" in head and row[head.index("node")]:
                by_node[row[head.index("node")]] = filled
    return by_node, by_label


def main():
    g = Graph()
    g.parse(clean_kg.SRC, format="turtle")
    g, _, _ = clean_kg.clean(g)
    g, _ = clean_kg.apply_colours(g, clean_kg.read_colour_decisions())   # the KG before its motif step
    aesthetics = set(g.subjects(RDF.type, VIBE.Aesthetic))
    rows = []
    for cls in ("Motif", "FoodItem"):
        for n in set(g.subjects(RDF.type, VIBE[cls])):
            labels = sorted(str(l) for l in g.objects(n, RDFS.label))
            users = sorted(str(g.value(a, RDFS.label)) for a in g.subjects(VIBE.hasMember, n) if a in aesthetics)
            kind, head, note = ("food", "", "") if cls == "FoodItem" else classify(labels[0])
            visible = "?" if note.startswith("main sense abstract") else VISIBLE[kind]
            rows.append({"label": labels[0], "labels": labels, "class": cls, "aesthetics": len(users),
                         "examples": ", ".join(users[:4]), "kind": kind, "visible": visible, "head": head,
                         "wordnet": note, "node": str(n)[len(R):]})
    dupes = [k for k, v in Counter((r["label"], r["class"]) for r in rows).items() if v > 1]
    if dupes:
        print(f"  labels used by more than one node: {dupes[:5]}")
    rows.sort(key=lambda r: (-r["aesthetics"], r["label"].lower()))
    by_node, by_label = kept_edits()
    for r in rows:   # a node with several labels: the sheet may show any of them
        r.update(by_node.get(r["node"]) or next((by_label[(l, r["class"])] for l in r["labels"]
                                                 if (l, r["class"]) in by_label), {}))
    write(rows)
    with open(DECISIONS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["node", "label", "class", "visible", "kind", "detector_label"])
        w.writeheader()
        for r in rows:
            w.writerow({"node": r["node"], "label": r["label"], "class": r["class"],
                        "visible": r.get("decision") or r["visible"], "kind": r.get("corrected_kind") or r["kind"],
                        "detector_label": r.get("detector_label", "")})

    print(f"{len(rows)} motifs and food items -> {OUT}, decisions -> {DECISIONS}")
    final = Counter(r.get("decision") or r["visible"] for r in rows)
    print("  final visible: " + ", ".join(f"{v} {c}" for v, c in sorted(final.items())))
    for kind in KIND_ORDER:
        n = [r for r in rows if r["kind"] == kind]
        print(f"  {kind:<9} {len(n):>5}  used by >=2 aesthetics: {sum(r['aesthetics'] >= 2 for r in n):>3}  "
              f"visible: " + ", ".join(f"{v} {c}" for v, c in Counter(r["visible"] for r in n).items()))
    print("  visible overall: " + ", ".join(f"{v} {c}" for v, c in Counter(r["visible"] for r in rows).items()))
    print(f"  rows with edits {sum(1 for r in rows if any(r.get(h) for h in EDITABLE))} "
          f"(in the sheet before: {len(by_label)})")


def write(rows):
    font, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    grey, yellow = PatternFill("solid", fgColor="E7E6E6"), PatternFill("solid", fgColor="FFF2CC")
    fills = {"yes": PatternFill("solid", fgColor="D9EAD3"), "no": PatternFill("solid", fgColor="F4CCCC"),
             "?": PatternFill("solid", fgColor="FCE5CD")}
    wb = Workbook()
    ws = wb.active
    ws.title = "motifs"
    ws.append(HEADERS)
    for r in rows:
        ws.append([r.get(h, "") for h in HEADERS])
    for i, h in enumerate(HEADERS, 1):
        cell = ws.cell(1, i)
        cell.font, cell.fill = bold, yellow if h in EDITABLE else grey
    visible_col = HEADERS.index("visible") + 1
    for n, r in enumerate(rows, 2):
        for i, h in enumerate(HEADERS, 1):
            cell = ws.cell(n, i)
            cell.font = font
            cell.alignment = Alignment(vertical="top", wrap_text=h in ("examples", "wordnet", "note"))
            if h in EDITABLE:
                cell.fill = yellow
        ws.cell(n, visible_col).fill = fills[r["visible"]]
    widths = {"label": 34, "class": 9, "aesthetics": 10, "examples": 34, "kind": 10, "visible": 8, "head": 14,
              "wordnet": 44, "decision": 10, "corrected_kind": 15, "detector_label": 20, "note": 30, "node": 30}
    for i, h in enumerate(HEADERS, 1):
        ws.column_dimensions[get_column_letter(i)].width = widths[h]
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions
    last = len(rows) + 1
    for h, options in (("decision", "yes,no"), ("corrected_kind", ",".join(KIND_ORDER))):
        col = get_column_letter(HEADERS.index(h) + 1)
        dv = DataValidation(type="list", formula1=f'"{options}"', allow_blank=True)
        dv.add(f"{col}2:{col}{last}")
        ws.add_data_validation(dv)

    help_ = wb.create_sheet("how to check")
    lines = [
        ("How to check the visible-objects list", bold),
        ("One row per motif and food item in the KG, most used first. 'visible' is a first guess from WordNet: "
         "yes = the detector looks for it, no = abstract (kept in the KG, not detected), ? = you decide.", font),
        ("", font),
        ("kind: object, material (leather, fur), scene (cityscapes), look (patterns, glitter, prints), food, "
         "graphic? (logos, word art), unsure (not in WordNet), abstract (nostalgia, magic).", font),
        ("head and wordnet: the word that was looked up and its WordNet categories, to see why a row was guessed.",
         font),
        ("decision: yes or no, only where the guess is wrong or '?'. An empty decision keeps the guess.", font),
        ("detector_label: optional, a shorter name for the detector, e.g. 'cityscape' for 'cityscapes at night'.",
         font),
        ("Rows used by one aesthetic only are many (about 4,000); checking the top rows and the '?' ones first "
         "gives most of the value.", font),
        ("", font),
        ("Example rows", bold),
    ]
    for text, f in lines:
        help_.append([text])
        help_.cell(help_.max_row, 1).font = f
    help_.append(["label", "kind", "visible", "decision", "corrected_kind", "detector_label", "note"])
    for row in (["glitter", "look", "yes", "", "", "", ""],
                ["subversive basics", "abstract", "no", "yes", "object", "basic clothing", "plain clothes"],
                ["cityscapes at night", "object", "yes", "", "scene", "cityscape at night", ""]):
        help_.append(row)
    for row in help_.iter_rows(min_row=help_.max_row - 3):
        for cell in row:
            cell.font = bold if cell.row == help_.max_row - 3 else font
    help_.column_dimensions["A"].width = 24
    wb.save(OUT)


if __name__ == "__main__":
    main()
