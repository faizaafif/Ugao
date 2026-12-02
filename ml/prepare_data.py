"""Build the fixed 70/15/15 train/val/test split of the 21-class PlantVillage subset.

The split is written as CSV manifests (path,label) instead of copying images, so the
same split is reused by every training and evaluation run.

    python -m ml.prepare_data
"""
import argparse
import csv
import json
import os
import random
from collections import Counter

from ml.classes import crop_of, is_supported

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SRC = os.path.join(ROOT, "original_dataset", "plantvillage dataset", "color")
DEFAULT_OUT = os.path.join(ROOT, "data", "splits")
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=DEFAULT_SRC, help="PlantVillage 'color' folder")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    classes = sorted(d for d in os.listdir(args.src)
                     if os.path.isdir(os.path.join(args.src, d)) and is_supported(d))
    if len(classes) != 21:
        print(f"Warning: expected 21 classes, found {len(classes)}")

    rng = random.Random(args.seed)
    splits = {"train": [], "val": [], "test": []}
    for label, name in enumerate(classes):
        folder = os.path.join(args.src, name)
        files = sorted(f for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in IMAGE_EXTS)
        rng.shuffle(files)
        n = len(files)
        n_train, n_val = round(n * 0.70), round(n * 0.15)
        parts = {"train": files[:n_train], "val": files[n_train:n_train + n_val], "test": files[n_train + n_val:]}
        for split, names in parts.items():
            for f in names:
                rel = os.path.relpath(os.path.join(folder, f), ROOT).replace(os.sep, "/")
                splits[split].append((rel, label))

    os.makedirs(args.out, exist_ok=True)
    for split, rows in splits.items():
        with open(os.path.join(args.out, f"{split}.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["path", "label"])
            w.writerows(rows)
    with open(os.path.join(args.out, "classes.json"), "w", encoding="utf-8") as fh:
        json.dump(classes, fh, indent=2)

    print(f"{'class':<52}{'train':>7}{'val':>6}{'test':>6}")
    counts = {s: Counter(l for _, l in rows) for s, rows in splits.items()}
    for i, name in enumerate(classes):
        print(f"{name:<52}{counts['train'][i]:>7}{counts['val'][i]:>6}{counts['test'][i]:>6}")
    print(f"{'TOTAL':<52}{len(splits['train']):>7}{len(splits['val']):>6}{len(splits['test']):>6}")
    print(f"Crops: {sorted({crop_of(c) for c in classes})}")
    print(f"Wrote manifests to {args.out}")


if __name__ == "__main__":
    main()
