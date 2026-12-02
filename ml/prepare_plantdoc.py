"""Prepare PlantDoc (real field photos) for the research question:
how much does accuracy drop on field images, and how much does fine-tuning recover?

    python -m ml.prepare_plantdoc

Steps
1. Unzip data/external/plantdoc.zip (from github.com/pratikkayal/PlantDoc-Dataset) once.
   Skipped when data/external/plantdoc/.extracted exists, so the zip can be deleted afterwards.
2. Map PlantDoc folder names to our 21 PlantVillage classes (16 classes exist in both).
3. Pool PlantDoc's own train+test folders, drop unreadable files and exact duplicates
   (PlantDoc's official test split has only 140 images for these classes, too few to compare reliably).
4. Stratified split per class: 30% test, 15% validation, 55% fine-tuning (seed 42).
5. Add a small replay sample of PlantVillage training images to the fine-tuning set so the
   model does not forget the lab images while it learns field images.

Writes data/plantdoc/{train,val,test}.csv, classes.json (the same 21 classes) and summary.json.
Use it with:  python -m ml.evaluate --manifest data/plantdoc/test.csv --name plantdoc_before
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import zipfile
from collections import Counter, defaultdict

from PIL import Image

from ml.data import ROOT, SPLITS_DIR, load_classes

DEFAULT_ZIP = os.path.join(ROOT, "data", "external", "plantdoc.zip")
DEFAULT_EXTRACT = os.path.join(ROOT, "data", "external", "plantdoc")
DEFAULT_OUT = os.path.join(ROOT, "data", "plantdoc")

# PlantDoc folder name -> PlantVillage class name
PLANTDOC_TO_PV = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
}
MIN_FOR_TEST = 10  # classes with fewer images (spider mites: 2) go to fine-tuning only
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def safe_name(filename):
    """Short, Windows-safe file name. Many PlantDoc names are long web URLs that exceed the
    260-character path limit; a hash of the original name keeps shortened names unique."""
    stem, ext = os.path.splitext(filename)
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")[:60]
    return f"{clean}_{hashlib.md5(filename.encode('utf-8')).hexdigest()[:8]}{ext.lower()}"


def extract(zip_path, dest):
    """Extract only the train/test image folders, with shortened file names. Runs once."""
    marker = os.path.join(dest, ".extracted")
    if os.path.exists(marker):
        return
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            parts = info.filename.split("/")
            if info.filename.startswith("/") or ".." in parts:
                raise ValueError(f"Unsafe path in zip: {info.filename}")
            # <repo>-master/<train|test>/<class folder>/<file>
            if info.is_dir() or len(parts) != 4 or parts[1] not in ("train", "test"):
                continue
            folder = os.path.join(dest, parts[1], parts[2])
            os.makedirs(folder, exist_ok=True)
            with z.open(info) as src, open(os.path.join(folder, safe_name(parts[3])), "wb") as out:
                out.write(src.read())
    with open(marker, "w") as fh:
        fh.write("ok\n")


def find_split_dirs(dest):
    """Return the PlantDoc 'train' and 'test' folders inside the extracted archive."""
    for root, dirs, _ in os.walk(dest):
        if "train" in dirs and "test" in dirs:
            return os.path.join(root, "train"), os.path.join(root, "test")
    raise FileNotFoundError(f"No train/test folders found under {dest}")


def readable(path):
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.convert("RGB").load()
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", default=DEFAULT_ZIP)
    ap.add_argument("--extract-dir", default=DEFAULT_EXTRACT)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-frac", type=float, default=0.30)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--pv-per-class", type=int, default=40,
                    help="PlantVillage training images per class added to fine-tuning (0 = none)")
    args = ap.parse_args()

    extract(args.zip, args.extract_dir)
    classes = load_classes()
    index = {c: i for i, c in enumerate(classes)}

    seen, images = set(), defaultdict(list)
    dropped = Counter()
    for split_dir in find_split_dirs(args.extract_dir):
        for folder in sorted(os.listdir(split_dir)):
            if folder not in PLANTDOC_TO_PV:
                continue
            target = PLANTDOC_TO_PV[folder]
            for f in sorted(os.listdir(os.path.join(split_dir, folder))):
                path = os.path.join(split_dir, folder, f)
                if os.path.splitext(f)[1].lower() not in IMAGE_EXTS:
                    continue
                with open(path, "rb") as fh:
                    digest = hashlib.md5(fh.read()).hexdigest()
                if digest in seen:
                    dropped["duplicate"] += 1
                    continue
                if not readable(path):
                    dropped["unreadable"] += 1
                    continue
                seen.add(digest)
                images[target].append(os.path.relpath(path, ROOT).replace(os.sep, "/"))

    rng = random.Random(args.seed)
    splits = {"train": [], "val": [], "test": []}
    counts = {}
    for target in sorted(images):
        files = sorted(images[target])
        rng.shuffle(files)
        n = len(files)
        if n < MIN_FOR_TEST:
            parts = {"train": files, "val": [], "test": []}
        else:
            n_test, n_val = round(n * args.test_frac), round(n * args.val_frac)
            parts = {"test": files[:n_test], "val": files[n_test:n_test + n_val], "train": files[n_test + n_val:]}
        for split, rows in parts.items():
            splits[split] += [(p, index[target]) for p in rows]
        counts[target] = {k: len(v) for k, v in parts.items()}

    # PlantVillage replay sample (all 21 classes), fine-tuning set only
    replay = 0
    if args.pv_per_class:
        with open(os.path.join(SPLITS_DIR, "train.csv"), newline="", encoding="utf-8") as fh:
            pv = defaultdict(list)
            for r in csv.DictReader(fh):
                pv[int(r["label"])].append(r["path"])
        for label in sorted(pv):
            sample = rng.sample(pv[label], min(args.pv_per_class, len(pv[label])))
            splits["train"] += [(p, label) for p in sample]
            replay += len(sample)
    rng.shuffle(splits["train"])

    os.makedirs(args.out, exist_ok=True)
    for split, rows in splits.items():
        with open(os.path.join(args.out, f"{split}.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["path", "label"])
            w.writerows(rows)
    with open(os.path.join(args.out, "classes.json"), "w", encoding="utf-8") as fh:
        json.dump(classes, fh, indent=2)
    shared = [c for c in counts if counts[c]["test"]]
    summary = {
        "source": "PlantDoc (github.com/pratikkayal/PlantDoc-Dataset), official train+test pooled and re-split",
        "seed": args.seed,
        "dropped": dict(dropped),
        "plantvillage_replay_images": replay,
        "classes_in_test": len(shared),
        "classes_not_in_plantdoc": [c for c in classes if c not in counts],
        "per_class": counts,
        "totals": {k: len(v) for k, v in splits.items()},
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"{'class':<52}{'train':>7}{'val':>6}{'test':>6}")
    for c, k in counts.items():
        print(f"{c:<52}{k['train']:>7}{k['val']:>6}{k['test']:>6}")
    print(f"PlantDoc images: {sum(sum(k.values()) for k in counts.values())} | dropped: {dict(dropped)}")
    print(f"PlantVillage replay added to train: {replay}")
    print(f"Totals: {summary['totals']} | classes in test: {len(shared)}")
    print(f"Not in PlantDoc: {summary['classes_not_in_plantdoc']}")
    print(f"Wrote manifests to {args.out}")


if __name__ == "__main__":
    main()
