"""Colour list for a manual check -> data/kg/colour_review.xlsx.

One row per vibe:Color node in the clean KG, with what it should become:
  target  Color         one colour, gets a hex ("sage green")
          ColorPalette  a set of colours (vibe:hasMember) when the members are
                        known ("pastels"), or a quality of the whole set
                        (lightness, saturation, number of colours, harmony)
          ColorEffect   a surface look, not a colour (metallic, holographic)
          Motif         a pattern or material (camo, rusted steel)
          drop          not a colour ("all of them", sentence fragments)
  hex     from the XKCD colour survey names (949) or the CSS names; "light",
          "pastel", "neon"... on a known colour adjust its lightness/saturation;
          a few common names missing from both come from EXTRA
  merge   spelling and plural variants of one colour (blues -> blue,
          gray -> grey), into the variant used by most aesthetics
  new     colours the KG does not have yet: the ten Monk Skin Tone Scale tones
          that make up "nude" (NEW_COLOURS)

Decisions agreed with the user on 2026-11-13 are in PLAN and show up in the grey
columns. The yellow columns are for changes; running the script again keeps them.
The colours are read from the KG as clean_kg.py leaves it before its colour step
(steps 0-5), so the list never sees colours it has already changed.

Also writes data/kg/colour_decisions.csv: one row per colour with the final
decision (grey suggestion, or the yellow correction where there is one). clean_kg.py
applies it in step 6; see COLOURS.md. The ontology terms are drafted in
vibe_colour_terms.draft.ttl.

Usage: python3 colour_list.py   (the .venv has no openpyxl), then ../.venv/bin/python clean_kg.py
"""
import colorsys
import csv
import os
import re
import sys
from collections import defaultdict

from matplotlib import colors as mcolors
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from rdflib import RDF, RDFS, Graph

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import clean_kg  # noqa: E402
from clean_kg import VIBE  # noqa: E402

OUT = os.path.join(HERE, "..", "data", "kg", "colour_review.xlsx")
DECISIONS = clean_kg.COLOUR_DECISIONS

XKCD = {k[5:]: v for k, v in mcolors.XKCD_COLORS.items()}
CSS = dict(mcolors.CSS4_COLORS)   # no spaces: skyblue, olivedrab
# Common names in neither table (values from the Wikipedia colour articles)
EXTRA = {"rose gold": "#b76e79", "champagne": "#f7e7ce", "cadmium yellow": "#fff600"}
SYNONYMS = {"golden": "gold", "navy blue": "navy", "sage green": "sage", "ivory white": "ivory",
            "mallow": "mauve"}   # mallow: a mauve pink (user, 2026-11-13)

# modifier -> (lightness, saturation) change in HLS
MODIFIERS = {
    "light": "lighter", "pale": "lighter", "pastel": "pastel", "soft": "pastel", "baby": "pastel",
    "dark": "darker", "deep": "darker",
    "neon": "vivid", "fluorescent": "vivid", "acid": "vivid", "bright": "vivid", "hot": "vivid",
    "dull": "muted", "muted": "muted", "dusty": "muted",
    "warm": None, "cool": None,
}
PALETTE_RULES = {
    "pastel": "light (lightness > 75%), low-medium saturation",
    "neon": "very saturated and bright (saturation > 85%)",
    "fluorescent": "very saturated and bright (saturation > 85%)",
    "earthy": "browns, ochres, olive greens; low-medium saturation",
    "earth": "browns, ochres, olive greens; low-medium saturation",
    "autumnal": "oranges, reds, browns",
    "natural": "greens, browns, earth tones",
    "nature": "greens, browns, earth tones",
    "muted": "low saturation (< 35%)",
    "soft": "light, low saturation",
    "neutral": "beige, grey, white, black (saturation < 15%)",
    "warm": "reds, oranges, yellows (hue 0-60)",
    "cool": "blues, greens, purples (hue 180-300)",
    "bright": "high saturation and lightness",
    "dark": "low lightness (< 30%)",
    "somber": "dark, low saturation",
    "rainbow": "many distinct hues at once",
    "primary": "saturated red, yellow, blue",
    "monochrome": "one hue only, or no saturation",
    "saturated": "high saturation",
    "intense": "high saturation",
    "strong": "high saturation",
    "limited": "few distinct colours",
}
PALETTE_NOUNS = {"color", "colour", "tone", "palette", "pastel", "neutral", "shade"}
EFFECTS = {"metallic", "chrome", "holographic", "iridescent", "glitter", "rusted", "camo"}
# Colours added to the KG: "nude" becomes the range of skin tones of the Monk Skin Tone Scale
# (Ellis Monk with Google, CC BY 4.0), from light to deep, instead of one beige
MONK = ["#f6ede4", "#f3e7db", "#f7ead0", "#eadaba", "#d7bd96", "#a07e56", "#825c43", "#604134", "#3a312a", "#292420"]
NEW_COLOURS = {f"monk skin tone {i:02d}": hex_ for i, hex_ in enumerate(MONK, 1)}
MONK_CREDIT = "Monk Skin Tone Scale (Ellis Monk with Google), CC BY 4.0"
KIND_TARGET = {"hue": "Color", "palette": "ColorPalette", "effect": "ColorEffect", "junk": "drop"}
TARGETS = ["Color", "ColorPalette", "ColorEffect", "Motif", "drop"]

# Agreed with the user, 2026-11-13. Merge targets name the final label (new_label if set).
PLAN = {
    # vague names -> the known colour they mean
    "diamond blue": {"merge_into": "light blue"},
    "fire orange": {"merge_into": "orange"},
    "sunset orange": {"merge_into": "orange"},
    # patterns and materials, not colour effects
    "camo": {"target": "Motif", "new_label": "camouflage", "plan_note": "a pattern; joins the motif camouflage"},
    "rusted steel": {"target": "Motif", "plan_note": "a material"},
    # palettes whose members are known
    "neon": {"members": ["neon green", "neon pink", "neon blue", "neon purple"]},
    "fluorescent": {"merge_into": "neon"},
    "pastels": {"members": ["pastel pink", "pastel blue", "baby pink", "lavender", "lilac", "mint green", "powder blue",
                            "light yellow"]},
    "pastel": {"merge_into": "pastels"},
    "pastel tones": {"merge_into": "pastels"},
    "refined pastels": {"merge_into": "pastels"},
    "rainbow": {"members": ["red", "orange", "yellow", "green", "blue", "indigo", "violet"]},
    "rainbows": {"merge_into": "rainbow"},
    "earthy tones": {"members": ["brown", "ochre", "terracotta", "rust", "khaki", "olive green", "sand", "tan", "camel"]},
    "often dark and earthy palettes": {"new_label": "dark earthy tones", "props": "lightness=low",
                                       "members": ["dark brown", "olive drab", "rust", "ochre", "forest green"]},
    "autumnal colors": {"members": ["orange", "rust", "brown", "mustard", "ochre", "maroon"]},
    "natural colours": {"members": ["green", "brown", "moss green", "sage green", "forest green", "sand", "sky blue"]},
    "colors that originate from nature": {"merge_into": "natural colours"},
    "soft neutrals": {"members": ["beige", "cream", "ivory", "off-white", "sand", "light gray"],
                      "props": "lightness=high; saturation=low"},
    "warm": {"members": ["red", "orange", "yellow", "gold"]},
    "bright primary and secondary colors": {"new_label": "primary and secondary colours", "props": "saturation=high",
                                            "members": ["red", "yellow", "blue", "orange", "green", "purple"]},
    "primary and pastel colors": {"members": ["red", "yellow", "blue", "pastels"]},
    "nude": {"target": "ColorPalette", "members": list(NEW_COLOURS),
             "plan_note": "all skin tones, light to deep (Monk Skin Tone Scale), not one beige"},
    # palettes that are a quality of the whole set
    "bright": {"props": "lightness=high; saturation=high"},
    "dark": {"props": "lightness=low"},
    "soft tones": {"props": "lightness=high; saturation=low"},
    "intense": {"props": "saturation=high"},
    "strong": {"merge_into": "intense"},
    "but highly saturated": {"merge_into": "intense"},
    "somber palettes": {"new_label": "somber colours", "props": "lightness=low; saturation=low"},
    "monochrome (stereotypical)": {"new_label": "monochrome", "props": "harmony=monochrome"},
    "limited palette (16-256)": {"new_label": "PC-98 palette", "props": "maxColours=16",
                                 "plan_note": "PC-98: 16 of 4,096 colours on screen, 256 on later models"},
    # the one junk value that says something about colour
    "and often dissonant colors": {"target": "ColorPalette", "new_label": "dissonant colours",
                                   "props": "harmony=dissonant"},
    "jarring contrasts": {"target": "ColorPalette", "merge_into": "dissonant colours"},
}

HEADERS = ["label", "swatch", "aesthetics", "examples", "target", "new_label", "hex", "hex_from", "merge_into",
           "members", "palette_properties", "palette_rule", "plan_note", "decision", "corrected_target", "corrected_hex",
           "corrected_merge_into", "corrected_members", "note"]
EDITABLE = ["decision", "corrected_target", "corrected_hex", "corrected_merge_into", "corrected_members", "note"]
RENAMED = {"corrected_kind": "corrected_target"}   # yellow columns of earlier versions of the list


def normalise(label):
    name = re.sub(r"\(.*?\)|[.]", "", label.lower()).replace("-", " ").strip()
    return re.sub(r"\bgray(s?)\b", r"grey\1", re.sub(r"\s+", " ", name))


def singular(name):
    return name[:-1] if name.endswith("s") and not name.endswith("ss") else name


def lookup(name):
    """Exact colour name -> (hex, source) or None."""
    asked, name = name, SYNONYMS.get(name, name)
    for n in (name, singular(name)):
        named = "" if n in (asked, singular(asked)) else f" '{n}'"
        if n in EXTRA:
            return EXTRA[n], "common value" + named
        if n in XKCD:
            return XKCD[n], "xkcd name" + named
        if n.replace(" ", "") in CSS:
            return CSS[n.replace(" ", "")], "css name" + named
    return None


def adjust(hex_, how):
    h, l, s = colorsys.rgb_to_hls(*mcolors.to_rgb(hex_))
    if how == "lighter":
        l = l + (1 - l) * 0.5
    elif how == "pastel":
        l, s = l + (1 - l) * 0.55, s * 0.7
    elif how == "darker":
        l = l * 0.6
    elif how == "vivid":
        l, s = min(max(l, 0.45), 0.6), 1.0
    elif how == "muted":
        s = s * 0.5
    return mcolors.to_hex(colorsys.hls_to_rgb(h, l, s))


def resolve(label):
    """label -> (kind, hex, hex_from, palette_rule)."""
    name = normalise(label)
    words = name.split()
    plain = [singular(w) for w in words]
    if any(w in EFFECTS for w in plain):
        return "effect", "", "", ""
    palette_only = all(w in PALETTE_RULES or w in MODIFIERS for w in plain)
    if " and " not in f" {name} " and len(words) <= 4 and not palette_only:
        found = lookup(name)
        if found:
            return "hue", found[0], found[1], ""
        # longest known colour at the end of the name, e.g. "deep forest green", "fire orange"
        for i in range(1, len(words)):
            found = lookup(" ".join(words[i:]))
            if not found:
                continue
            lead = words[:i]
            if all(w in MODIFIERS for w in lead):
                hex_ = found[0]
                for w in reversed(lead):
                    hex_ = adjust(hex_, MODIFIERS[w]) if MODIFIERS[w] else hex_
                return "hue", hex_, f"'{' '.join(words[i:])}' made {', '.join(lead)}", ""
            first = lookup(" ".join(lead))   # "azure blue": the more specific colour comes first
            if first:
                return "hue", first[0], f"'{' '.join(lead)}' ({' '.join(words[i:])} ignored)", ""
            return "hue", found[0], f"'{' '.join(words[i:])}' ({' '.join(lead)} ignored)", ""
    rules = [PALETTE_RULES[w] for w in dict.fromkeys(plain) if w in PALETTE_RULES]
    if rules and (len(words) <= 4 or PALETTE_NOUNS & set(plain)):
        return "palette", "", "", "; ".join(dict.fromkeys(rules))
    return "junk", "", "", ""


def canonical(label):
    name = normalise(label)
    return SYNONYMS.get(singular(name), SYNONYMS.get(name, singular(name)))


def kept_edits():
    """The yellow columns of an earlier run, by label."""
    if not os.path.exists(OUT):
        return {}
    ws = load_workbook(OUT)["colours"]
    head = [RENAMED.get(c.value, c.value) for c in ws[1]]
    edits = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        filled = {h: row[head.index(h)] for h in EDITABLE if h in head and row[head.index(h)] not in (None, "")}
        if row[0] and filled:
            edits[row[0]] = filled
    return edits


def final_decisions(rows):
    """The grey suggestion of each row, with the yellow corrections on top."""
    out = []
    for r in rows:
        decision = str(r.get("decision") or "").strip().lower()
        merge = str(r.get("corrected_merge_into") or r.get("merge_into") or "").strip()
        hex_ = str(r.get("corrected_hex") or r.get("hex") or "").strip().lower()
        out.append({
            "label": r["label"],
            "final_label": r.get("new_label") or r["label"],
            "target": "drop" if decision == "drop" else (r.get("corrected_target") or r["target"]),
            "hex": ("#" + hex_.lstrip("#")) if hex_ else "",
            "merge_into": "" if merge.lower() == "none" else merge,
            "members": r.get("corrected_members") or r.get("members") or "",
            "palette_properties": r.get("palette_properties") or "",
            "new": "yes" if r["label"] in NEW_COLOURS else "",
            "credit": MONK_CREDIT if r["label"] in NEW_COLOURS else "",
        })
    return out


def main():
    g = Graph()
    g.parse(clean_kg.SRC)
    g, _, _ = clean_kg.clean(g)   # the KG before its colour step
    aesthetics = set(g.subjects(RDF.type, VIBE.Aesthetic))
    rows = []
    for c in set(g.subjects(RDF.type, VIBE.Color)):
        label = str(g.value(c, RDFS.label))
        users = sorted(str(g.value(a, RDFS.label)) for a in g.subjects(VIBE.hasMember, c) if a in aesthetics)
        kind, hex_, hex_from, rule = resolve(label)
        rows.append({"label": label, "aesthetics": len(users), "examples": ", ".join(users[:4]),
                     "target": KIND_TARGET[kind], "hex": hex_, "hex_from": hex_from, "palette_rule": rule})
    for label, hex_ in NEW_COLOURS.items():
        rows.append({"label": label, "aesthetics": 0, "examples": "", "target": "Color", "hex": hex_,
                     "hex_from": "Monk Skin Tone Scale", "palette_rule": "",
                     "plan_note": f"new node, member of nude; {MONK_CREDIT}"})

    groups = defaultdict(list)
    for r in rows:
        if r["target"] != "drop":
            groups[canonical(r["label"])].append(r)
    for group in groups.values():
        target = max(group, key=lambda r: (r["aesthetics"], -len(r["label"])))
        for r in group:
            if r is not target:
                r["merge_into"] = target["label"]

    for r in rows:
        plan = PLAN.get(r["label"], {})
        r.update({k: v for k, v in plan.items() if k not in ("members", "props")})
        r["members"] = ", ".join(plan.get("members", []))
        r["palette_properties"] = plan.get("props", "")
    labels = {r.get("new_label") or r["label"] for r in rows if not r.get("merge_into")}
    for r in rows:
        missing = [m for m in r["members"].split(", ") if m and m not in labels]
        if missing or (r.get("merge_into") and r["merge_into"] not in labels):
            print(f"  check {r['label']!r}: unknown member or merge target {missing or r['merge_into']}")

    rows.sort(key=lambda r: (TARGETS.index(r["target"]), bool(r.get("merge_into")), -r["aesthetics"], r["label"]))
    edits = kept_edits()
    for r in rows:
        r.update(edits.get(r["label"], {}))
    write(rows)
    decisions = final_decisions(rows)
    with open(DECISIONS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(decisions[0]))
        w.writeheader()
        w.writerows(decisions)

    print(f"{len(rows)} colours -> {OUT}, decisions -> {DECISIONS}")
    for t in TARGETS:
        merged = sum(r["target"] == t and bool(r.get("merge_into")) for r in rows)
        print(f"  {t:<13} {sum(r['target'] == t for r in rows):>3}  ({merged} merged into another)")
    print(f"  kept edits {len(edits)}")


def write(rows):
    font, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    grey, yellow = PatternFill("solid", fgColor="E7E6E6"), PatternFill("solid", fgColor="FFF2CC")
    wb = Workbook()
    ws = wb.active
    ws.title = "colours"
    ws.append(HEADERS)
    for r in rows:
        ws.append([r.get(h, "") if h != "swatch" else "" for h in HEADERS])
    for i, h in enumerate(HEADERS, 1):
        cell = ws.cell(1, i)
        cell.font, cell.fill = bold, yellow if h in EDITABLE else grey
    for n, r in enumerate(rows, 2):
        for i, h in enumerate(HEADERS, 1):
            cell = ws.cell(n, i)
            cell.font = font
            cell.alignment = Alignment(vertical="top", wrap_text=h in ("examples", "members", "palette_rule", "plan_note", "note"))
            if h in EDITABLE:
                cell.fill = yellow
        hex_ = r.get("corrected_hex") or r["hex"]
        if re.fullmatch(r"#?[0-9a-fA-F]{6}", str(hex_ or "")):
            ws.cell(n, 2).fill = PatternFill("solid", fgColor=str(hex_).lstrip("#").upper())
    widths = {"label": 28, "swatch": 8, "aesthetics": 10, "examples": 36, "target": 13, "new_label": 22, "hex": 9,
              "hex_from": 26, "merge_into": 16, "members": 36, "palette_properties": 24, "palette_rule": 34, "plan_note": 30,
              "decision": 10, "corrected_target": 16, "corrected_hex": 13, "corrected_merge_into": 20,
              "corrected_members": 24, "note": 30}
    for i, h in enumerate(HEADERS, 1):
        ws.column_dimensions[get_column_letter(i)].width = widths[h]
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions
    last = len(rows) + 1
    for h, options in (("decision", "keep,fix,merge,drop"), ("corrected_target", ",".join(TARGETS))):
        col = get_column_letter(HEADERS.index(h) + 1)
        dv = DataValidation(type="list", formula1=f'"{options}"', allow_blank=True)
        dv.add(f"{col}2:{col}{last}")
        ws.add_data_validation(dv)

    help_ = wb.create_sheet("how to check")
    lines = [
        ("How to check the colour list", bold),
        ("One row per colour node in the KG. Grey columns hold the suggestions and the decisions agreed on "
         "13 November; fill in only the yellow columns, and only where you want something different.", font),
        ("", font),
        ("target: Color (one colour), ColorPalette (a set of colours, or a quality of the whole set), ColorEffect "
         "(metallic, holographic), Motif (a pattern or material), drop (not a colour).", font),
        ("new_label: the name the node gets in the rebuilt KG, when it changes.", font),
        ("members: the colours in a palette (labels from this list). palette_properties: lightness, saturation "
         "(low / medium / high), maxColours, harmony.", font),
        ("decision: keep (suggestion is right), fix (use the corrected_ columns), merge (same as merge_into or "
         "corrected_merge_into), drop.", font),
        ("corrected_hex: a hex like #b76e79 when the swatch looks wrong. The swatch follows it when the script runs "
         "again.", font),
        ("An empty yellow row means the grey suggestion stands.", font),
        ("", font),
        ("Example rows", bold),
    ]
    for text, f in lines:
        help_.append([text])
        help_.cell(help_.max_row, 1).font = f
    help_.append(["label", "target", "hex", "decision", "corrected_target", "corrected_hex", "corrected_merge_into",
                  "corrected_members", "note"])
    for row in (["rose gold", "Color", "#b76e79", "fix", "ColorEffect", "", "", "", "metallic, not a flat colour"],
                ["sunset orange", "Color", "#f97306", "fix", "", "#fd5e53", "", "", "keep it apart from orange"],
                ["warm", "ColorPalette", "", "fix", "", "", "", "red, orange, yellow, gold, terracotta", ""]):
        help_.append(row)
    for row in help_.iter_rows(min_row=help_.max_row - 3):
        for cell in row:
            cell.font = bold if cell.row == help_.max_row - 3 else font
    help_.column_dimensions["A"].width = 24
    wb.save(OUT)


if __name__ == "__main__":
    main()
