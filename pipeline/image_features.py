"""Image features (plan section 3.1) -> features/{set}_clip.npz, {set}_palettes.csv, {set}_motifs.csv.

For every image: the CLIP embedding (common.CLIP_MODEL), the palette matched to graph colours (colours.py)
and the recognised visible motifs (motifs.py), in one pass.

  commons  the Commons images of all three splits, from the local thumbnails
  arena    the Are.na test images, fetched from Are.na one by one and never stored, within Are.na's approval
           (arena/ACCESS_AND_LICENSING.md §5): each image once, one download every ARENA_INTERVAL seconds,
           single-threaded, at most split_images.ARENA_CAP images (the split applies the caps). Since the pixels
           are not kept, everything that needs them happens in this pass:
             - the content filter's nudity and child scores (safety.py) -> features/arena_safety.csv
             - the near-duplicate check against every Commons thumbnail there is (data/pool/images/ and
               new_images/, whatever their split; common.arena_copies() drops the copies of training and
               validation images), with the fingerprint of splits/split_images.py: difference hash within 40
               bits and greyscale correlation of at least 0.9 -> features/arena_near_duplicates.csv
           Failed fetches -> features/arena_failed.csv: an HTTP error (the image is gone) is not retried by a rerun;
           a network failure (no answer at all, e.g. while the Mac was asleep) is retried patiently in the run and,
           if it lasts, by the next rerun, since nothing was fetched.

Each image is processed right after it is read, so for Are.na the work fits in the wait between downloads.
Work is saved every CHUNK images (ARENA_CHUNK for Are.na), and a rerun continues where it stopped: closing the Mac
pauses the run, and after a shutdown the same command resumes it.

Usage: ../.venv/bin/python image_features.py commons|arena
"""
import csv
import io
import os
import sys
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image
from rdflib import Graph

from clip_model import Clip
from colours import Palette, graph_colours
from common import DATA, FEATURES, KG, ROOT, image_items
from motifs import Motifs, visible_motifs
from safety import Safety

sys.path.insert(0, os.path.join(ROOT, "splits"))
from split_images import ARENA_CAP, CORRELATION, HASH_BITS, fingerprint  # noqa: E402

CHUNK, ARENA_CHUNK = 128, 32
ARENA_INTERVAL = 3.0  # seconds between Are.na downloads (approval, §5)
NETWORK_WAIT, NETWORK_TRIES = 30, 20  # a dead network (sleep, Wi-Fi) is waited out for up to 10 minutes
USER_AGENT = "aesthetics-perspectives research"
_last_download = [0.0]


def fetch(url, retries=3, interval=0.0, why=None):
    """The file at url, or None; every attempt waits until `interval` seconds have passed since the last one.
    An HTTP error counts as an attempt; no answer at all (network down) is waited out and does not. With a list
    `why`, the reason of a failure is appended: "HTTP <code>" or "network"."""
    attempt = dead = 0
    while attempt < retries:
        wait = _last_download[0] + interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_download[0] = time.monotonic()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            attempt += 1
            reason = f"HTTP {e.code}"
            time.sleep(2 ** attempt)
        except Exception:
            dead += 1
            reason = "network"
            if dead >= NETWORK_TRIES:
                break
            time.sleep(NETWORK_WAIT)
    if why is not None:
        why.append(reason)
    return None


def commons_fingerprints():
    """[(Commons image id, fingerprint)] of every thumbnail in data/pool/images/ and new_images/ (and the test
    folder's pool/images/)."""
    folders = [os.path.join(DATA, "pool", "images"), os.path.join(DATA, "pool", "new_images")]
    if os.environ.get("PIPELINE_OUT"):
        folders.append(os.path.join(os.environ["PIPELINE_OUT"], "pool", "images"))
    out = {}
    for folder in folders:
        for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
            if name.endswith(".jpg") and name[:-4] not in out:
                out[name[:-4]] = fingerprint(os.path.join(folder, name))
    return sorted(out.items())


def near_duplicates(data, commons_prints):
    bits, px = fingerprint(io.BytesIO(data))
    out = []
    for cid, (cbits, cpx) in commons_prints:
        if (bits ^ cbits).bit_count() <= HASH_BITS:
            corr = sum(a * b for a, b in zip(px, cpx)) / 1024
            if corr >= CORRELATION:
                out.append((cid, (bits ^ cbits).bit_count(), round(corr, 3)))
    return out


def append_rows(path, header, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerows(rows)


def main():
    which = sys.argv[1]
    assert which in ("commons", "arena")
    os.makedirs(FEATURES, exist_ok=True)
    items = image_items("arena_test") if which == "arena" else [
        it for s in ("commons_train", "commons_val", "commons_test") for it in image_items(s)]
    clip_file = os.path.join(FEATURES, f"{which}_clip.npz")
    done = {}
    if os.path.exists(clip_file):
        d = np.load(clip_file)
        done = dict(zip(d["ids"], d["vectors"]))
    failed_file = os.path.join(FEATURES, "arena_failed.csv")
    if which == "arena":
        assert len(items) <= ARENA_CAP, f"{len(items)} Are.na images > {ARENA_CAP}: arena_test.csv predates the cap, re-split"
        if os.path.exists(failed_file):
            with open(failed_file, encoding="utf-8") as f:
                done.update((r["id"], None) for r in csv.DictReader(f) if r["why"] != "network")
    todo = [it for it in items if it["id"] not in done]
    print(f"{which}: {len(items)} images, {len(items) - len(todo)} done, {len(todo)} to do")
    if not todo:
        return

    g = Graph()
    g.parse(KG, format="turtle")
    clip = Clip()
    palette = Palette(graph_colours(g))
    motifs = Motifs(visible_motifs(g), clip)
    print(f"{len(palette.nodes)} graph colours, {len(motifs.nodes)} visible motifs")
    safety = commons_prints = None
    if which == "arena":
        safety = Safety((motifs.processor, motifs.owl))
        commons_prints = commons_fingerprints()
        print(f"{len(commons_prints)} Commons thumbnails for the near-duplicate check; one download every {ARENA_INTERVAL} s")

    chunk = ARENA_CHUNK if which == "arena" else CHUNK
    for start in range(0, len(todo), chunk):
        pal_rows, mot_rows, safe_rows, failed, dups = [], [], [], [], []
        for it in todo[start:start + chunk]:
            if which == "arena":
                why = []
                data = fetch(it["url"], interval=ARENA_INTERVAL, why=why)
                if data is None:
                    failed.append((it["id"], why[0]))
                    continue
                try:
                    im = Image.open(io.BytesIO(data))
                    im.load()
                except Exception:
                    failed.append((it["id"], "unreadable"))
                    continue
                dups += [(it["id"], *d) for d in near_duplicates(data, commons_prints)]
                safe_rows.append((it["id"], *safety(im)))
                del data
            else:
                im = Image.open(it["path"])
                im.load()
            v = clip.images([im])[0]
            pal_rows += [(it["id"], n, p, d) for n, p, d in palette(im)]
            mot_rows += [(it["id"], n, k, src, s, "" if b is None else " ".join(map(str, b)))
                         for n, k, src, s, b in motifs(im, v)]
            done[it["id"]] = v.astype(np.float32)
        append_rows(os.path.join(FEATURES, f"{which}_palettes.csv"), ["id", "colour", "proportion", "distance"], pal_rows)
        append_rows(os.path.join(FEATURES, f"{which}_motifs.csv"), ["id", "motif", "kind", "source", "score", "box"], mot_rows)
        ids = sorted(i for i, v in done.items() if v is not None)
        if ids:
            np.savez(clip_file, ids=np.array(ids), vectors=np.stack([done[i] for i in ids]))
        if which == "arena":
            append_rows(failed_file, ["id", "why"], failed)
            append_rows(os.path.join(FEATURES, "arena_safety.csv"), ["id", "nsfw", "child"], safe_rows)
            append_rows(os.path.join(FEATURES, "arena_near_duplicates.csv"),
                        ["arena_id", "commons_id", "hash_bits", "correlation"], dups)
        print(f"  {time.strftime('%H:%M')} {min(start + chunk, len(todo))}/{len(todo)} ({len(failed)} failed in this "
              f"chunk)", flush=True)


if __name__ == "__main__":
    main()
