"""Motif recognition (plan section 3.1, M1), in two stages.

1. CLIP shortlists, among all visible motifs (vibe:isVisible true), the SHORTLIST most similar to the image
   ("a photo of {label}").
2. Object motifs (kind "object" in data/kg/motif_decisions.csv) on the shortlist go to the open-vocabulary
   detector OWLv2 (google/owlv2-base-patch16-ensemble, Apache-2.0): a motif is found when its best box scores
   at least OWL_MIN, and its score is that box score. The other kinds (look, scene, material, graphic, unsure)
   are scored by CLIP alone: the CLIP_KEEP best on the shortlist, each with its softmax share of the
   shortlist (CLIP's logit scale, 100).

Food items are not vibe:Motif nodes and have no RDF2Vec vector, so they are not in the list.
"""
import csv
import os

import numpy as np
import torch
from rdflib import RDF, Literal, URIRef
from rdflib.namespace import RDFS
from transformers import Owlv2ForObjectDetection, Owlv2Processor

from clip_model import DEVICE
from common import DATA, VIBE

SHORTLIST, CLIP_KEEP, OWL_MIN = 30, 5, 0.15
OWL = "google/owlv2-base-patch16-ensemble"


def visible_motifs(g):
    """[(node, label, kind)] of the visible motifs."""
    kinds = {}
    with open(os.path.join(DATA, "kg", "motif_decisions.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            kinds[r["node"]] = (r["kind"], r["detector_label"])
    out = []
    for s in g.subjects(RDF.type, URIRef(VIBE + "Motif")):
        if g.value(s, URIRef(VIBE + "isVisible")) != Literal(True):
            continue
        node = str(s).split("/resource/", 1)[1]
        label = str(g.value(s, RDFS.label) or node.rsplit("/", 1)[1].replace("-", " "))
        kind, detector_label = kinds.get(node, ("unsure", ""))
        out.append((str(s), detector_label or label, kind.rstrip("?")))
    return sorted(out)


class Motifs:
    def __init__(self, motifs, clip):
        self.nodes = [m[0] for m in motifs]
        self.labels = [m[1] for m in motifs]
        self.is_object = np.array([m[2] == "object" for m in motifs])
        self.kinds = [m[2] for m in motifs]
        self.text = clip.texts([f"a photo of {l}" for l in self.labels])
        self.processor = Owlv2Processor.from_pretrained(OWL)
        self.owl = Owlv2ForObjectDetection.from_pretrained(OWL).to(DEVICE).eval()

    @torch.no_grad()
    def __call__(self, image, clip_vector):
        """[(motif node, kind, source, score, box)] for one PIL image and its CLIP vector."""
        sims = self.text @ clip_vector
        short = np.argsort(-sims)[:SHORTLIST]
        share = np.exp(100 * (sims[short] - sims[short].max()))
        share /= share.sum()
        out = []
        objects = [j for j in short if self.is_object[j]]
        if objects:
            im = image.convert("RGB")
            inputs = self.processor(text=[[self.labels[j] for j in objects]], images=im, return_tensors="pt",
                                    padding="max_length", truncation=True).to(DEVICE)  # OWLv2 reads 16 tokens
            res = self.processor.post_process_grounded_object_detection(
                self.owl(**inputs), threshold=OWL_MIN, target_sizes=torch.tensor([[max(im.size)] * 2]))[0]
            best = {}
            for score, label, box in zip(res["scores"].tolist(), res["labels"].tolist(), res["boxes"].tolist()):
                if score > best.get(label, (0,))[0]:
                    best[label] = (score, [round(v) for v in box])
            for q, (score, box) in best.items():
                j = objects[q]
                out.append((self.nodes[j], "object", "owlv2", round(score, 4), box))
        others = [(j, s) for j, s in zip(short, share) if not self.is_object[j]][:CLIP_KEEP]
        out += [(self.nodes[j], self.kinds[j], "clip", round(float(s), 4), None) for j, s in others]
        return out
