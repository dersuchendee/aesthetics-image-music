# Colours in the Aesthetics-KG

How the KG's colour values were checked and remodelled (13 November 2026), so that
images can be linked to aesthetics through their colours: the dominant colours of
an image are matched to KG colours, and the RDF2Vec vectors of those colours point
to the nearest aesthetics.

Everything here is local: the published KG (Zenodo and its SPARQL endpoint) and the published
Vibe Ontology are unchanged.

## The problem

The KG had 166 `vibe:Color` nodes, mixing four kinds of value:

- single colours ("sage green", "black"), but with no colour value to compare an
  image against, and with spelling and plural variants ("blues", "gray"/"grey");
- palettes ("pastels", "earthy tones", "neon"), which name a set or range of
  colours rather than one colour;
- surface effects ("metallic", "holographic"), which are not colours at all;
- text that is not a colour ("all of them", "varies by artist", "team colors from
  football jerseys"), left over from splitting wiki sentences.

## The model

| Kind | Class | IRI | What it carries |
|---|---|---|---|
| one colour | `vibe:Color` | `resource/color/{slug}` | `vibe:hexCode` "#rrggbb" |
| a palette | `vibe:ColorPalette`, also `vibe:Collection` | `resource/color-palette/{slug}` | `vibe:hasMember` its colours when they are known; `vibe:lightness`, `vibe:saturation` (low / medium / high), `vibe:maxColours`, `vibe:harmony` when the palette is a quality of the whole set |
| a surface effect | `vibe:ColorEffect` | `resource/color-effect/{slug}` | — |
| a pattern or material | `vibe:Motif` | `resource/motif/{slug}` | — |

Aesthetics link to all of these as they linked to colours before:
`vibe:hasMember` plus a `vibe:RepresentativeAssociation`
(`resource/assoc/color/{aesthetic}-{slug}`, dimension `vibe:colorDimension`; for
motifs `resource/assoc/motif/…` and `vibe:motifDimension`). Palettes also get
`vibe:hasColorPalette` from the aesthetic.

`vibe:ColorPalette` and `vibe:hasColorPalette` already exist in the Vibe Ontology
(v1.1) but were unused. There `vibe:ColorPalette` is a `dul:Quality`; since DUL
makes `dul:Object` disjoint with `dul:Quality`, and `vibe:Collection` is a
`dul:Object`, a palette with members would make the ontology inconsistent. The
draft changes it to a subclass of `vibe:Collection`.
`vibe:ColorEffect`, `vibe:hexCode`, the four palette properties and the missing
`vibe:foodDimension` are new. All of this is in `vibe_colour_terms.draft.ttl`, for
review before it goes into the ontology.

## Decisions

Agreed on 13 November 2026; they are the `PLAN` in `colour_list.py`.

- **Colour values.** Mostly the names of the XKCD colour survey (Randall Munroe,
  2010: about 222,000 people named 5 million colours; 954 names, public domain),
  then the CSS colour names; "light", "pastel", "neon" and similar words adjust a
  known colour. Three common names missing from both (rose gold, champagne,
  cadmium yellow) take the values of their Wikipedia articles. Mallow is mauve.
- **Merges.** Plurals and spellings into the variant most aesthetics use
  (blues → blue, gray → grey, navy blue → navy, sage → sage green); vague names
  into the known colour they mean (diamond blue → light blue, fire orange and
  sunset orange → orange).
- **Palettes with known colours** list them: neon, pastels, rainbow, earthy tones,
  dark earthy tones, autumnal, natural colours, soft neutrals, warm, primary and
  secondary colours, primary and pastel colours.
- **Palettes that are a quality of the whole set:** bright, dark, intense, soft
  tones, somber colours (lightness and saturation); monochrome and dissonant
  colours (harmony); the PC-98 palette (at most 16 colours: the NEC PC-9801 showed
  16 of 4,096 colours, 256 on later models).
- **Nude is a range, not one beige.** It is a palette of the ten tones of the
  Monk Skin Tone Scale (Ellis Monk with Google, CC BY 4.0), from #f6ede4 to
  #292420, added as new colours "monk skin tone 01"–"10".
- **Effects:** metallic, chrome, holographic, iridescent.
- **Motifs:** camo joins the existing motif "camouflage"; rusted steel becomes a
  motif.
- **Dropped:** the 16 values that are not colours. The exception is "and often
  dissonant colors" (Expressionism), which became the palette "dissonant colours";
  "jarring contrasts", also from Expressionism, merges into it.

Considered and not used: the Fashion-Trend-Prediction Colour Ontology (ISWC 2022
poster, v0.0.1: 661 colour names with hex values, 12 hue groups and harmony
relations, but no palettes or effects, and it lacks blue, green, brown, grey and
orange); Wikidata colour items (about 1,000 with hex values, but links to them add
nothing to the embedding); Getty AAT (no colour values); PATO (biology, no
palettes).

## Files and order

1. `python3 colour_list.py` (system Python, which has openpyxl). It runs steps 0–5
   of `clean_kg.py` on the Zenodo file, so it sees the colours before they are
   changed, and writes
   - `data/kg/colour_review.xlsx`: the list to check, one row per colour, with
     swatches. The grey columns hold the decisions; the yellow ones are for
     corrections and survive reruns.
   - `data/kg/colour_decisions.csv`: the final decision per colour (grey value, or
     the yellow correction where there is one).
2. `../.venv/bin/python clean_kg.py`. Step 6 applies `colour_decisions.csv` to the
   KG; without the file, the step is skipped. Its counts are under `colours` in
   `clean_report.json`.

After a correction in the spreadsheet, run both again in this order.

## Result (13 November 2026)

`data/kg/aesthetics-kg.clean.2026-11-13.ttl`, 150,177 triples:

| | |
|---|---|
| colours | 101, all with a hex code (91 from the KG, 10 new Monk tones) |
| palettes | 20, with 76 member links, 15 property values, 40 `hasColorPalette` links |
| effects | 4 |
| merged colour nodes | 33 (3 associations became duplicates and were removed) |
| dropped nodes | 16, with their 17 associations |
| associations | `colorDimension` 709 → 687; `motifDimension` 6,155 → 6,157 (camo, rusted steel) |

Checked on the output: every colour association points to a colour, palette or
effect, every motif association to a motif; no merged or dropped node is left; every
palette member is a typed node. Tests: `tests/test_clean_kg.py::test_apply_colours`.

## Still open

- The ontology draft is not in the published Vibe Ontology yet.
- The RML mapping of the published KG (`mapping.rml.ttl`) still writes most terms in
  the old `aesthetics-kg/ontology/` namespace and the dimensions as strings; the
  live endpoint has the same string dimensions. Both are for the KG rebuild.
- The RDF2Vec embeddings in `graph/embeddings/` were trained on the KG before these
  changes and have not been retrained.
