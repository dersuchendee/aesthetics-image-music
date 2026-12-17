"""Candidate aesthetics -> data/splits/candidates.csv.

The aesthetics every method ranks, in one fixed order (decided 3 December 2026): every vibe:Aesthetic of the
experimental graph except those in data/pool/left_out.csv (sexual themes). Held-out aesthetics stay: they are
the unseen candidates of research question 2.

Usage: ../.venv/bin/python candidates.py
"""
import csv
import os

from rdflib import RDF, Graph, URIRef
from rdflib.namespace import RDFS

from common import CANDIDATES, DATA, KG, R, VIBE


def main():
    g = Graph()
    g.parse(KG, format="turtle")
    with open(os.path.join(DATA, "pool", "left_out.csv"), encoding="utf-8") as f:
        left = {r["aesthetic"] for r in csv.DictReader(f)}
    rows = []
    for s in g.subjects(RDF.type, URIRef(VIBE + "Aesthetic")):
        slug = str(s)[len(R + "aesthetic/"):]
        if str(s).startswith(R + "aesthetic/") and slug not in left:
            rows.append((slug, str(g.value(s, RDFS.label) or slug)))
    rows.sort()
    with open(CANDIDATES, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["aesthetic", "label"])
        w.writerows(rows)
    print(len(rows), "candidates;", len(left), "left out")


if __name__ == "__main__":
    main()
