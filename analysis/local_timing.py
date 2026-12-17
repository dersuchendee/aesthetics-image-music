"""Times the local image pipeline per image on a fixed sample of Commons test images (16 Dec 2026), stage by stage:
image read, CLIP embedding, palette, motifs (CLIP shortlist + OWLv2), and the scoring of the linear classifier and
of M4 (with the top-30 shortlist for the RAG prompts) as matrix operations of the real shapes. Writes nothing."""
import json, os, random, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pipeline"))
import numpy as np
import torch
from PIL import Image
from rdflib import Graph
from clip_model import Clip, DEVICE
from colours import Palette, graph_colours
from common import KG, candidates, image_items
from motifs import Motifs, visible_motifs

N, WARM = int(sys.argv[1]), 5
t0 = time.perf_counter()
g = Graph(); g.parse(KG, format="turtle")
t_graph = time.perf_counter() - t0
t0 = time.perf_counter()
clip = Clip(); palette = Palette(graph_colours(g)); motifs = Motifs(visible_motifs(g), clip)
t_models = time.perf_counter() - t0
items = image_items("commons_test")
sample = random.Random(0).sample(items, N + WARM)
stages = {k: [] for k in ("read", "clip", "palette", "motifs", "owl_used")}
for k, it in enumerate(sample):
    a = time.perf_counter(); im = Image.open(it["path"]); im.load()
    b = time.perf_counter(); v = clip.images([im])[0]
    c = time.perf_counter(); palette(im)
    d = time.perf_counter(); found = motifs(im, v)
    e = time.perf_counter()
    if k >= WARM:
        stages["read"].append(b - a); stages["clip"].append(c - b); stages["palette"].append(d - c)
        stages["motifs"].append(e - d); stages["owl_used"].append(any(f[2] == "owlv2" for f in found))

# scoring, real shapes: 1,023 candidates, CLIP 768-d, RDF2Vec 100-d, 329 linear classifiers, 10-NN smoothing
rng = np.random.default_rng(0)
n_c = len(candidates())
x = rng.normal(size=768); A = rng.normal(size=(n_c, 100)); T = rng.normal(size=(n_c, 768))
Wl = rng.normal(size=(768, 329)); R = rng.normal(size=(768, 100)); centre = rng.normal(size=n_c)
knn = np.zeros((n_c, n_c)); knn[np.arange(n_c)[:, None], rng.integers(0, n_c, (n_c, 10))] = 0.1
parts = rng.normal(size=(15, 100)); w = rng.random(15)
z = lambda s: (s - s.mean()) / s.std()
def linear():
    s = np.full(n_c, -1e9); s[:329] = x @ Wl; return np.argsort(-s)
def m4():
    m1 = (lambda u: u / np.linalg.norm(u))(w @ parts) @ A.T - centre
    m2 = (lambda u: u / np.linalg.norm(u))(x @ R) @ A.T
    m3 = 0.2 * z(m1) + 0.8 * z(m2)
    cp = z(T @ x); cg = cp + 0.5 * cp @ knn.T
    s = 0.6 * z(cg) + 0.4 * z(m3)
    return np.argsort(-s)[:30]
def timeit(f, n=2000):
    f(); a = time.perf_counter()
    for _ in range(n): f()
    return (time.perf_counter() - a) / n

med = {k: float(np.median(v)) for k, v in stages.items() if k != "owl_used"}
out = {"device": DEVICE, "torch": torch.__version__, "images": N, "warm_up_images": WARM,
       "one_off_load_s": {"graph": round(t_graph, 1), "models (CLIP ViT-L-14, OWLv2, motif texts)": round(t_models, 1)},
       "median_s_per_image": {k: round(v, 4) for k, v in med.items()},
       "mean_s_per_image": {k: round(float(np.mean(v)), 4) for k, v in stages.items() if k != "owl_used"},
       "p90_s_per_image": {k: round(float(np.percentile(v, 90)), 4) for k, v in stages.items() if k != "owl_used"},
       "share_of_images_with_owlv2_call": round(float(np.mean(stages["owl_used"])), 3),
       "median_total_features_s": round(float(np.median(np.sum([stages[k] for k in ("read", "clip", "palette", "motifs")], 0))), 4),
       "median_read_plus_clip_s": round(float(np.median(np.add(stages["read"], stages["clip"]))), 4),
       "scoring_ms_per_image": {"linear (329 classifiers, rank 1,023)": round(1000 * timeit(linear), 3),
                                "M4 incl. top-30 shortlist": round(1000 * timeit(m4), 3)}}
print(json.dumps(out, indent=1))
