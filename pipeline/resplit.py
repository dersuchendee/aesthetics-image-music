"""The image re-split with the hand checks (plan section 2) -> data/splits/ (with --real) or PIPELINE_SPLITS (test).

Runs splits/split_images.py's main() with its inputs prepared here:
  - pool: data/pool/manifest.csv plus pool/additions.csv (add_images.py: Gemini's picks kept in the hand check and
    the hand-found links). An added image already in the pool gets the new label; a new one points to its
    thumbnail.
  - the pool's own labels: the hand check on data/pool/commons_hand_check.html, when its "Download CSV" is saved
    as data/pool/commons_hand_check.csv: an image marked "no" loses that aesthetic, "unsure" too (UNSURE_DROPS),
    and an aesthetic marked "label wrong" leaves every pool image. Without that file, the earlier automatic check
    data/pool/commons_dropped.csv applies. Either way only to the pool's own labels: split_images.py would drop a
    dropped aesthetic from EVERY image, also from the added images of the aesthetics whose Commons mapping was
    wrong (67 Gemini picks for 5 aesthetics), so it gets no drops of its own here.
  - left_out.csv (sexual themes) applies to every image, in split_images.py.
With --real, the current data/splits/ files are first copied to data/splits/before-resplit-<time>/.

Usage: PIPELINE_OUT=... PIPELINE_SPLITS=... ../.venv/bin/python resplit.py      (test: data/ is not touched)
       ../.venv/bin/python resplit.py --real
"""
import csv
import os
import shutil
import sys
from datetime import datetime

from common import DATA, ROOT, SPLITS

sys.path.insert(0, os.path.join(ROOT, "splits"))
import split_images  # noqa: E402

R = "https://w3id.org/aesthetics-kg/resource/aesthetic/"
UNSURE_DROPS = True
HAND_CHECK = os.path.join(DATA, "pool", "commons_hand_check.csv")


def pool_drops():
    """(labels dropped from every pool image, (image, label) pairs dropped, images dropped, source file)."""
    labels, pairs, images = set(), set(), set()
    if os.path.exists(HAND_CHECK):
        with open(HAND_CHECK, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["kind"] == "image" and (r["decision"] == "no" or (r["decision"] == "unsure" and UNSURE_DROPS)):
                    pairs.add((r["image_id"], R + r["aesthetic"]))
                elif r["kind"] == "aesthetic" and "label wrong" in r["decision"]:
                    labels.add(R + r["aesthetic"])
        return labels, pairs, images, HAND_CHECK
    path = os.path.join(DATA, "pool", "commons_dropped.csv")
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["image_id"]:
                images.add(r["image_id"])
            elif r["aesthetic"]:
                labels.add(R + r["aesthetic"])
    return labels, pairs, images, path


def main():
    real = "--real" in sys.argv
    out = os.environ.get("PIPELINE_OUT")
    pool_dir = os.path.join(DATA, "pool") if real else os.path.join(out, "pool")
    if real:
        assert not out and os.path.abspath(SPLITS) == os.path.abspath(os.path.join(DATA, "splits")), \
            "--real writes data/splits/: unset PIPELINE_OUT and PIPELINE_SPLITS"
        backup = os.path.join(SPLITS, "before-resplit-" + datetime.now().strftime("%Y%m%d-%H%M"))
        os.makedirs(backup)
        for name in os.listdir(SPLITS):
            if os.path.isfile(os.path.join(SPLITS, name)):
                shutil.copyfile(os.path.join(SPLITS, name), os.path.join(backup, name))
        print(f"old splits copied to {backup}")
    else:
        assert out and os.path.abspath(SPLITS) != os.path.abspath(os.path.join(DATA, "splits")), \
            "a test needs PIPELINE_OUT and PIPELINE_SPLITS (a test folder); the real run needs --real"
        os.makedirs(SPLITS, exist_ok=True)
        for name in os.listdir(os.path.join(DATA, "splits")):
            if os.path.isfile(os.path.join(DATA, "splits", name)):
                shutil.copyfile(os.path.join(DATA, "splits", name), os.path.join(SPLITS, name))

    drop_labels, drop_pairs, drop_images, source = pool_drops()
    with open(os.path.join(DATA, "pool", "manifest.csv"), encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = [r for r in reader if r["image_id"] not in drop_images]
    for r in rows:
        r["labels"] = "|".join(l for l in r["labels"].split("|")
                               if l and l not in drop_labels and (r["image_id"], l) not in drop_pairs)
    by_id = {r["image_id"]: r for r in rows}
    added = new = 0
    with open(os.path.join(pool_dir, "additions.csv"), encoding="utf-8") as f:
        for a in csv.DictReader(f):
            added += 1
            if a["image_id"] in by_id:
                r = by_id[a["image_id"]]
                r["labels"] = "|".join(sorted(set(filter(None, r["labels"].split("|"))) | {a["labels"]}))
                r["label_sources"] = "|".join(filter(None, [r["label_sources"], a["label_sources"]]))
            else:
                row = {k: a.get(k, "") for k in fields}
                if not real:
                    row["local_path"] = os.path.join(pool_dir, "images", a["image_id"] + ".jpg")
                rows.append(row)
                by_id[a["image_id"]] = row
                new += 1
    merged = os.path.join(pool_dir, "manifest_resplit.csv")
    with open(merged, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    no_drops = os.path.join(pool_dir, "resplit_no_drops.csv")
    with open(no_drops, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["image_id", "aesthetic", "why"])
    print(f"pool checks from {os.path.relpath(source, ROOT)}: {len(drop_labels)} labels, {len(drop_pairs)} image "
          f"labels, {len(drop_images)} images dropped; {added} additions: {new} new images, {added - new} new labels "
          f"on pool images")
    split_images.POOL, split_images.DROPPED, split_images.OUT = merged, no_drops, SPLITS
    split_images.main()


if __name__ == "__main__":
    main()
