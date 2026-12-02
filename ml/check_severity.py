"""Sanity check of the severity method on PlantVillage test images.

    python -m ml.check_severity              # 40 images per class
    python -m ml.check_severity --per-class 80

Prints the median and spread of the measured affected area for each class. Healthy classes
should stay near 0 %, diseased classes clearly above. Also saves a contact sheet of overlays
(outputs/phase4/severity_examples.jpg) for a visual check.
"""
import argparse
import csv
import os
import random
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw

from ml.data import ROOT, SPLITS_DIR, load_classes
from ml.severity import estimate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-class", type=int, default=40)
    ap.add_argument("--manifest", default=os.path.join(SPLITS_DIR, "test.csv"))
    args = ap.parse_args()
    classes = load_classes()
    by_class = defaultdict(list)
    with open(args.manifest, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            by_class[int(r["label"])].append(r["path"])
    rng = random.Random(0)
    examples, stats = [], {}
    print(f"{'class':<52}{'p10':>6}{'median':>8}{'p90':>6}{'no leaf':>9}")
    for label in sorted(by_class):
        paths = rng.sample(by_class[label], min(args.per_class, len(by_class[label])))
        res = [estimate(Image.open(os.path.join(ROOT, p))) for p in paths]
        pct = np.array([r["percent"] for r in res])
        stats[classes[label]] = pct
        no_leaf = sum(not r["leaf_found"] for r in res)
        print(f"{classes[label]:<52}{np.percentile(pct, 10):>6.1f}{np.median(pct):>8.1f}"
              f"{np.percentile(pct, 90):>6.1f}{no_leaf:>9}")
        examples.append((classes[label], Image.open(os.path.join(ROOT, paths[0])).convert("RGB"), res[0]))
    healthy = np.concatenate([v for k, v in stats.items() if k.endswith("healthy")])
    diseased = np.concatenate([v for k, v in stats.items() if not k.endswith("healthy")])
    print(f"\nHealthy leaves:  median {np.median(healthy):.1f}%  p95 {np.percentile(healthy, 95):.1f}%")
    print(f"Diseased leaves: median {np.median(diseased):.1f}%  p10 {np.percentile(diseased, 10):.1f}%")

    tile = 180
    sheet = Image.new("RGB", (6 * tile, ((len(examples) + 2) // 3) * (tile + 22)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (name, img, r) in enumerate(examples):
        x, y = (i % 3) * 2 * tile, (i // 3) * (tile + 22)
        sheet.paste(img.resize((tile, tile)), (x, y))
        sheet.paste(r["overlay"].resize((tile, tile)), (x + tile, y))
        d.text((x + 3, y + tile + 3), f"{name.split('___')[0][:6]} {name.split('___')[1][:18]}: "
               f"{r['percent']:.1f}% {r['label']}", fill="black")
    out = os.path.join(ROOT, "outputs", "phase4")
    os.makedirs(out, exist_ok=True)
    sheet.save(os.path.join(out, "severity_examples.jpg"), quality=90)
    print(f"Saved {os.path.join('outputs', 'phase4', 'severity_examples.jpg')}")


if __name__ == "__main__":
    main()
