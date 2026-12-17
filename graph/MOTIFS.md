# Visible motifs in the Aesthetics-KG

Which motifs an image can show (20 November 2026), so that the object detector is
only prompted with things it can find, and the image methods (M1) link detected
objects to aesthetics through the graph.

Everything here is local: the published KG (Zenodo and its SPARQL endpoint) and the published
Vibe Ontology are unchanged.

## The check

`motif_list.py` lists the 4,708 `vibe:Motif` and 95 `vibe:FoodItem` nodes, most used
first, with a first guess from WordNet (the categories of the head noun's first three
senses): 2,849 visible, 664 not visible (abstract), 1,290 uncertain. A second annotator
decided the uncertain ones (618 visible, 672 not), looked over the yes/no guesses (one
changed: bonfires, visible) and corrected the kind (object, material, scene, look,
graphic, food) where it was wrong (384 rows).

Result: 3,468 visible (3,373 motifs, 95 food items) and 1,335 not visible. Of the 150
most used, 124 are visible.

The line drawn: a motif is visible when an image can show it directly (objects,
materials, settings, visual patterns, visible text or symbols). Abstract motifs
(nostalgia, political ideas, humour) are not, even though combinations of visible
elements can evoke them. They stay in the KG; they are only left out of the detector.

## In the graph

Step 8 of `clean_kg.py`:

- **Labels.** Quotation marks are removed (", “ ”, and '...' around words; apostrophes
  stay: farmers' markets), and so are a leading or trailing "and" / "or", left over from
  splitting the wiki's lists ("and cathedrals", 'beer and "'), and a final full stop
  ("dilapidated structures."; a second label "moss." on moss collapses into "moss").
  119 motifs had such labels. Case is left as it is.
- **Dropped.** "etc." is not a motif: the node goes, with its links from 2 aesthetics.
- **Merges.** A label whose slug changes moves the node to the new IRI: 16 nodes, 4 of
  them merged into the motif already there (misanthropy, nature, wings, beer). Their
  associations move with them and their labels are rewritten. 4,703 motifs remain.
- **`vibe:isVisible`** true (3,371) or false (1,332) on every motif, a boolean
  datatype property drafted in `vibe_motif_terms.draft.ttl`. A merged node keeps the
  decision of the motif already there (no merge had conflicting decisions). Food items
  are all visible and do not get it: the property's domain is `vibe:Motif`.

The kind and the optional detector label stay in `data/kg/motif_decisions.csv`, for
the detection step; they are not in the graph.

## Files and order

1. `python3 motif_list.py` (system Python: NLTK's WordNet and openpyxl). It runs steps
   0–6 of `clean_kg.py` on the Zenodo file, so it sees the motifs before step 8 changes
   them, and writes
   - `data/kg/motif_review.xlsx`: the list, with the yellow columns for decisions and
     corrections (kept on rerun, by node);
   - `data/kg/motif_decisions.csv`: per node, the final visible (the decision, or the
     guess where there is none), kind and detector label.
2. `../.venv/bin/python clean_kg.py`. Without the decisions file, step 8 only cleans
   the labels. Its counts are under `motifs` in `clean_report.json`, with the moved
   nodes.

Result: `data/kg/aesthetics-kg.clean.2026-11-20.ttl`, 239,442 triples. Tests:
`tests/test_clean_kg.py::test_clean_motif_label`, `test_apply_motifs`.

## Still open

- `vibe:isVisible` is not in the published Vibe Ontology yet.
- The RDF2Vec embeddings have not been retrained on this graph.
