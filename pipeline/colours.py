"""Palette extraction and matching to the graph's colours (plan section 3.1, M0).

An image is reduced to at most 128 px, its pixels are clustered in CIELAB (k-means, K clusters), and each
cluster centre is matched to the nearest graph colour (vibe:Color with vibe:hexCode, CIE76 distance). Only
colours that at least one aesthetic is associated with are candidates for the match: the others (for example
the Monk skin tones, which only belong to a palette) have no link to an aesthetic in the walks. The
proportions of clusters matched to the same colour are added up.
"""
import numpy as np
from PIL import Image
from rdflib import URIRef
from sklearn.cluster import KMeans

from common import VIBE

K = 5


def srgb_to_lab(rgb):
    """sRGB in 0-255 (n x 3) -> CIELAB (D65)."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = c @ np.array([[0.4124564, 0.2126729, 0.0193339],
                        [0.3575761, 0.7151522, 0.1191920],
                        [0.1804375, 0.0721750, 0.9503041]])
    xyz /= np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1)


def graph_colours(g):
    """[(node, hex)] of the colours with at least one aesthetic association."""
    used = {o for a in g.subjects(URIRef(VIBE + "forAesthetic"), None)
            if "/assoc/color/" in str(a) for o in g.objects(a, URIRef(VIBE + "withEntity"))}
    out = []
    for s, h in g.subject_objects(URIRef(VIBE + "hexCode")):
        if s in used:
            out.append((str(s), str(h)))
    return sorted(out)


class Palette:
    def __init__(self, colours):
        self.nodes = [n for n, _ in colours]
        rgb = [[int(h.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)] for _, h in colours]
        self.lab = srgb_to_lab(rgb)

    def __call__(self, image):
        """[(colour node, proportion, distance)] for one PIL image."""
        im = image.convert("RGBA")
        im.thumbnail((128, 128))
        white = Image.new("RGBA", im.size, (255, 255, 255, 255))
        px = np.asarray(Image.alpha_composite(white, im).convert("RGB")).reshape(-1, 3)
        lab = srgb_to_lab(px)
        k = min(K, len(np.unique(px, axis=0)))
        km = KMeans(n_clusters=k, n_init=4, random_state=0).fit(lab)
        share = np.bincount(km.labels_, minlength=k) / len(lab)
        out = {}
        for centre, p in zip(km.cluster_centers_, share):
            d = np.linalg.norm(self.lab - centre, axis=1)
            j = int(np.argmin(d))
            p0, d0 = out.get(self.nodes[j], (0.0, 0.0))
            out[self.nodes[j]] = (p0 + p, max(d0, float(d[j])))
        return sorted(((n, round(float(p), 4), round(d, 2)) for n, (p, d) in out.items()), key=lambda x: -x[1])
