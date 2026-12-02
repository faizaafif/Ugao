"""Build a larger field-photo fine-tuning set from extra public datasets, plus a second,
never-trained field test set (PlantSeg).

    python -m ml.prepare_field                 # reads the zips in new_dataset/, writes data/field/
    python -m ml.prepare_field --cap 300       # photos per class per source (default 300)

Sources (zips in new_dataset/, read directly, nothing is extracted):
  Irish potato     earlyblt.zip, lateblt.zip, healthy.zip   Laizer & Mduma, Data in Brief 2025 (Tanzania farms)
  Plant Pathology  plant-pathology-2021-fgvc8.zip           FGVC8 2021 (apple orchards); single-label photos only
  CD&S             s6ru5-osfstorage-Dataset_Original-archive.zip  Ahmad et al. 2021 (corn field photos)
  Tomato-Village   Tomato-Village-main.zip (Variant-a)      Gehlot et al. 2023 (tomato fields, Rajasthan, India)
  PlantSeg         plantseg.zip                             Wei et al. 2024 -> held-out TEST only, never trained on

Steps
1. Map each source's labels to our 21 classes. Labels without a match are skipped (for example
   Northern Leaf Spot, powdery mildew, "complex", pests and nutrient deficiencies).
2. Near-duplicate check with a perceptual hash (pHash, also of the mirrored photo):
   - photos too close to any PlantDoc validation/test photo are dropped, so the PlantDoc test
     result stays honest;
   - photos too close to one already chosen are dropped (augmented copies, repeats);
   - PlantSeg photos too close to ANY training photo are dropped, so it stays an unseen test.
3. Take at most --cap photos per class from each training source (random, seed 42), so the
   58,000 potato photos do not swamp the other classes.
4. Shrink photos to at most 640 px and save them under data/field/images/.
5. Write data/field/:
     train.csv          PlantDoc fine-tuning set (with its PlantVillage replay) + the new photos
     val.csv, test.csv  PlantDoc validation and test, unchanged (results stay comparable)
     plantseg_test_all.csv  every PlantSeg photo that survived the duplicate check
     plantseg_test.csv  second field test, never used in training: plantseg_test_all minus the
                        photos listed in ml/plantseg_exclude.txt (fruit, stems, collages, text
                        slides ... screened by eye, so only leaf photos are scored)
     classes.json, summary.json

Re-apply the PlantSeg exclusion list only (no images are touched, safe during training):
    python -m ml.prepare_field --plantseg-filter-only

Then fine-tune (GPU) with:
    python -m ml.train --init outputs/effb4/best.pt --splits data/field --out outputs/effb4_field
        --img-size 320 --batch-size 8 --accum 3 --epochs 10 --lr 1e-4
"""
import argparse
import csv
import io
import json
import os
import random
import shutil
import zipfile
from collections import Counter, defaultdict

import cv2
import numpy as np
from PIL import Image, ImageOps

from ml.data import ROOT, load_classes
from ml.prepare_plantdoc import safe_name

DEFAULT_SRC = os.path.join(ROOT, "new_dataset")
DEFAULT_OUT = os.path.join(ROOT, "data", "field")
PLANTDOC_DIR = os.path.join(ROOT, "data", "plantdoc")
PLANTSEG_EXCLUDE = os.path.join(ROOT, "ml", "plantseg_exclude.txt")
MAX_SIDE = 640
EVAL_DIST = 10      # pHash bits: closer than this to an evaluation photo -> dropped (strict)
TRAIN_DIST = 6      # closer than this to an already chosen training photo -> dropped
IMAGE_EXTS = (".jpg", ".jpeg", ".png")

C = {  # short names for our classes
    "apple_scab": "Apple___Apple_scab", "apple_black_rot": "Apple___Black_rot",
    "apple_rust": "Apple___Cedar_apple_rust", "apple_healthy": "Apple___healthy",
    "corn_gls": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "corn_rust": "Corn_(maize)___Common_rust_",
    "corn_nlb": "Corn_(maize)___Northern_Leaf_Blight",
    "potato_eb": "Potato___Early_blight", "potato_lb": "Potato___Late_blight", "potato_healthy": "Potato___healthy",
    "tomato_bs": "Tomato___Bacterial_spot", "tomato_eb": "Tomato___Early_blight", "tomato_lb": "Tomato___Late_blight",
    "tomato_mold": "Tomato___Leaf_Mold", "tomato_septoria": "Tomato___Septoria_leaf_spot",
    "tomato_ylcv": "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "tomato_mosaic": "Tomato___Tomato_mosaic_virus",
    "tomato_healthy": "Tomato___healthy",
}
PP2021 = {"scab": C["apple_scab"], "rust": C["apple_rust"], "frog_eye_leaf_spot": C["apple_black_rot"],
          "healthy": C["apple_healthy"]}   # frog-eye leaf spot is the leaf symptom of apple black rot
CDS = {"gls": C["corn_gls"], "nlb": C["corn_nlb"]}                      # nls (Northern Leaf Spot) is not one of ours
TOMATO_VILLAGE = {"Early_blight": C["tomato_eb"], "Late_blight": C["tomato_lb"], "Healthy": C["tomato_healthy"]}
POTATO = {"earlyblt": C["potato_eb"], "lateblt": C["potato_lb"], "healthy": C["potato_healthy"]}
PLANTSEG = {
    "apple black rot": C["apple_black_rot"], "apple rust": C["apple_rust"], "apple scab": C["apple_scab"],
    "corn gray leaf spot": C["corn_gls"], "corn northern leaf blight": C["corn_nlb"], "corn rust": C["corn_rust"],
    "potato early blight": C["potato_eb"], "potato late blight": C["potato_lb"],
    "tomato bacterial leaf spot": C["tomato_bs"], "tomato early blight": C["tomato_eb"],
    "tomato late blight": C["tomato_lb"], "tomato leaf mold": C["tomato_mold"],
    "tomato septoria leaf spot": C["tomato_septoria"], "tomato yellow leaf curl virus": C["tomato_ylcv"],
    "tomato mosaic virus": C["tomato_mosaic"],
}
SOURCES = {
    "potato_tz": "Irish potato imagery dataset (Laizer & Mduma, Data in Brief 2025), CC BY 4.0",
    "pp2021": "Plant Pathology 2021 - FGVC8 (Thapa et al.), Kaggle competition data",
    "cds": "CD&S corn dataset (Ahmad et al. 2021, osf.io/s6ru5), research use with citation",
    "tomato_village": "Tomato-Village Variant-a (Gehlot et al. 2023), github.com/mamta-joshi-gehlot/Tomato-Village",
    "plantseg": "PlantSeg (Wei et al. 2024), CC BY-NC / CC0 per image - test only",
}


# ------------------------------------------------------------------ perceptual hash
def phash(img):
    """64-bit DCT perceptual hash of a PIL image (robust to resizing and re-compression)."""
    g = np.asarray(img.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    low = cv2.dct(g)[:8, :8].flatten()[1:]          # drop the DC term
    bits = low > np.median(low)
    return int("".join("1" if b else "0" for b in bits).ljust(64, "0"), 2)


class HashSet:
    def __init__(self):
        self.h = np.zeros(0, dtype=np.uint64)
        self._pending = []

    def add(self, *hashes):
        self._pending.extend(hashes)

    def _flush(self):
        if self._pending:
            self.h = np.concatenate([self.h, np.array(self._pending, dtype=np.uint64)])
            self._pending = []

    def near(self, hashes, dist):
        self._flush()
        if not len(self.h):
            return False
        return any(int(np.bitwise_count(self.h ^ np.uint64(x)).min()) < dist for x in hashes)

    def __len__(self):
        self._flush()
        return len(self.h)


def hashes_of(img):
    return phash(img), phash(ImageOps.mirror(img))


def open_image(data):
    img = Image.open(io.BytesIO(data))
    img.draft("RGB", (MAX_SIDE * 2, MAX_SIDE * 2))   # fast JPEG decode at reduced size
    img = ImageOps.exif_transpose(img).convert("RGB")
    if min(img.size) < 64:
        raise ValueError("too small")
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return img


# ------------------------------------------------------------------ source listings
def zip_members(path):
    z = zipfile.ZipFile(path)
    for info in z.infolist():
        name = info.filename
        if info.is_dir() or name.startswith("/") or ".." in name.split("/"):
            continue
        if "__MACOSX" in name or os.path.basename(name).startswith("._"):
            continue
        if name.lower().endswith(IMAGE_EXTS):
            yield z, name


def list_potato(src):
    out = defaultdict(list)
    for zname, folder in (("earlyblt.zip", "earlyblt"), ("lateblt.zip", "lateblt"), ("healthy.zip", "healthy")):
        p = os.path.join(src, zname)
        if not os.path.exists(p):
            print(f"  missing {zname}, skipped")
            continue
        for z, name in zip_members(p):
            if name.split("/")[0] == folder:
                out[POTATO[folder]].append((z, name))
    return out


def list_pp2021(src):
    out = defaultdict(list)
    z = zipfile.ZipFile(os.path.join(src, "plant-pathology-2021-fgvc8.zip"))
    with z.open("train.csv") as fh:
        for r in csv.DictReader(io.TextIOWrapper(fh, "utf-8")):
            label = r["labels"].strip()
            if label in PP2021:                      # single-label photos only
                out[PP2021[label]].append((z, f"train_images/{r['image']}"))
    return out


def list_cds(src):
    out = defaultdict(list)
    for z, name in zip_members(os.path.join(src, "s6ru5-osfstorage-Dataset_Original-archive.zip")):
        parts = name.split("/")
        folder = parts[-2].lower() if len(parts) >= 2 else ""
        if folder in CDS:
            out[CDS[folder]].append((z, name))
    return out


def list_tomato_village(src):
    out = defaultdict(list)
    for z, name in zip_members(os.path.join(src, "Tomato-Village-main.zip")):
        parts = name.split("/")
        if len(parts) >= 4 and parts[1].startswith("Variant-a") and parts[-2] in TOMATO_VILLAGE:
            out[TOMATO_VILLAGE[parts[-2]]].append((z, name))
    return out


def list_plantseg(src):
    out = defaultdict(list)
    z = zipfile.ZipFile(os.path.join(src, "plantseg.zip"))
    split_dir = {"Training": "train", "Validation": "val", "Test": "test"}
    names = set(z.namelist())
    with z.open("plantseg/Metadata.csv") as fh:
        for r in csv.DictReader(io.TextIOWrapper(fh, "utf-8-sig")):
            target = PLANTSEG.get(r["Disease"].strip().lower())
            path = f"plantseg/images/{split_dir.get(r['Split'], '')}/{r['Name']}"
            if target and path in names:
                out[target].append((z, path))
    return out


# ------------------------------------------------------------------ PlantSeg screening
def saved_name(member):
    """File name used under data/field/images for a zip member."""
    return os.path.splitext(safe_name(member.replace("/", "_")))[0] + ".jpg"


def plantseg_excluded():
    """Saved file names of the PlantSeg photos listed in ml/plantseg_exclude.txt."""
    if not os.path.exists(PLANTSEG_EXCLUDE):
        return set()
    with open(PLANTSEG_EXCLUDE, encoding="utf-8") as fh:
        names = [l.strip() for l in fh if l.strip() and not l.startswith("#")]
    return {saved_name(f"plantseg/images/{split}/{n}") for n in names for split in ("train", "val", "test")}


def filter_plantseg(rows, classes):
    """Drop the screened-out photos. Returns (kept rows, removed count per class)."""
    bad = plantseg_excluded()
    kept = [r for r in rows if os.path.basename(r[0]) not in bad]
    removed = Counter(classes[l] for p, l in rows if os.path.basename(p) in bad)
    return kept, removed


def write_rows(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "label"])
        w.writerows(rows)


def refilter_plantseg(out_dir):
    """Rewrite plantseg_test.csv from plantseg_test_all.csv with the current exclusion list."""
    classes = load_classes(out_dir)
    all_csv = os.path.join(out_dir, "plantseg_test_all.csv")
    if not os.path.exists(all_csv):                          # first run after the list was added
        shutil.copyfile(os.path.join(out_dir, "plantseg_test.csv"), all_csv)
    with open(all_csv, newline="", encoding="utf-8") as fh:
        rows = [(r["path"], int(r["label"])) for r in csv.DictReader(fh)]
    kept, removed = filter_plantseg(rows, classes)
    write_rows(os.path.join(out_dir, "plantseg_test.csv"), kept)
    summary_path = os.path.join(out_dir, "summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, encoding="utf-8") as fh:
            summary = json.load(fh)
        summary["plantseg_screening"] = plantseg_summary(rows, kept, removed, classes)
        summary["plantseg_test_per_class"] = dict(Counter(classes[l] for _, l in kept))
        summary["totals"]["plantseg_test"] = len(kept)
        summary["totals"]["plantseg_test_before_screening"] = len(rows)
        with open(summary_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
    print(f"PlantSeg test: {len(rows)} photos -> {len(kept)} leaf photos ({len(rows) - len(kept)} removed)")
    for c in classes:
        n_all = sum(1 for _, l in rows if classes[l] == c)
        if n_all:
            print(f"  {n_all - removed.get(c, 0):5d} of {n_all:4d}  {c}")


def plantseg_summary(rows, kept, removed, classes):
    return {"rule": "kept only photos whose main subject is one or more leaves; removed fruit, stems, collages, "
                    "figures, text slides, model screenshots and field views with no leaf in focus "
                    "(screened by eye, list in ml/plantseg_exclude.txt)",
            "before": len(rows), "after": len(kept), "removed_per_class": dict(removed)}


# ------------------------------------------------------------------ main
def plantdoc_rows(split):
    with open(os.path.join(PLANTDOC_DIR, f"{split}.csv"), newline="", encoding="utf-8") as fh:
        return [(r["path"], int(r["label"])) for r in csv.DictReader(fh)]


def hash_files(rows, into):
    for path, _ in rows:
        try:
            with Image.open(os.path.join(ROOT, path)) as im:
                into.add(*hashes_of(ImageOps.exif_transpose(im).convert("RGB")))
        except Exception:
            pass


def take(source, by_class, n_max, rng, index, out_dir, eval_set, train_set, own, block, stats):
    """Choose up to n_max photos per class that are not near-duplicates; save them; return rows."""
    rows = []
    for target in sorted(by_class):
        items = sorted(by_class[target], key=lambda t: t[1])
        rng.shuffle(items)
        s = stats[source][target]
        s["available"] = len(items)
        kept = 0
        for z, name in items:
            if n_max and kept >= n_max:
                break
            try:
                img = open_image(z.read(name))
            except Exception:
                s["unreadable"] += 1
                continue
            h = hashes_of(img)
            if eval_set.near(h, EVAL_DIST):
                s["dup_of_plantdoc_eval"] += 1
                continue
            if block is not None and block.near(h, EVAL_DIST):
                s["dup_of_training_photo"] += 1
                continue
            if own.near(h, TRAIN_DIST) or (train_set is not None and train_set.near(h, TRAIN_DIST)):
                s["dup_within"] += 1
                continue
            own.add(*h)
            rel = f"data/field/images/{source}/{index[target]:02d}/{saved_name(name)}"
            os.makedirs(os.path.dirname(os.path.join(ROOT, rel)), exist_ok=True)
            img.save(os.path.join(ROOT, rel), "JPEG", quality=92)
            rows.append((rel, index[target]))
            kept += 1
        s["kept"] = kept
        print(f"  {source:<15}{target:<52} kept {kept:5d} of {len(items):6d}  {dict((k, v) for k, v in s.items() if k.startswith(('dup', 'unread')) and v)}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=DEFAULT_SRC, help="folder with the downloaded zips")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--cap", type=int, default=300, help="photos per class per training source")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--plantseg-filter-only", action="store_true",
                    help="only re-apply ml/plantseg_exclude.txt to the PlantSeg test list (no images touched)")
    args = ap.parse_args()
    if args.plantseg_filter_only:
        refilter_plantseg(args.out)
        return

    classes = load_classes(PLANTDOC_DIR)
    index = {c: i for i, c in enumerate(classes)}
    rng = random.Random(args.seed)
    if os.path.isdir(os.path.join(args.out, "images")):
        shutil.rmtree(os.path.join(args.out, "images"))     # rebuild from scratch (only our own output)
    os.makedirs(args.out, exist_ok=True)

    pd_train, pd_val, pd_test = plantdoc_rows("train"), plantdoc_rows("val"), plantdoc_rows("test")
    print("Hashing PlantDoc photos ...")
    eval_set, train_set = HashSet(), HashSet()
    hash_files(pd_val + pd_test, eval_set)
    hash_files([r for r in pd_train if "plantdoc" in r[0]], train_set)
    print(f"  {len(eval_set) // 2} validation/test photos, {len(train_set) // 2} fine-tuning photos")

    stats = defaultdict(lambda: defaultdict(lambda: Counter()))
    new_rows = []
    for source, lister in (("potato_tz", list_potato), ("pp2021", list_pp2021),
                           ("cds", list_cds), ("tomato_village", list_tomato_village)):
        print(f"Reading {source} ...")
        own = HashSet()
        new_rows += take(source, lister(args.src), args.cap, rng, index, args.out, eval_set, train_set, own,
                         None, stats)
        train_set.add(*own.h.tolist()) if len(own) else None

    print("Reading plantseg (held-out test) ...")
    ps_rows = take("plantseg", list_plantseg(args.src), 0, rng, index, args.out, eval_set, None, HashSet(),
                   train_set, stats)

    ps_all = ps_rows
    ps_rows, ps_removed = filter_plantseg(ps_all, classes)
    train_rows = pd_train + new_rows
    rng.shuffle(train_rows)
    for name, rows in (("train", train_rows), ("val", pd_val), ("test", pd_test),
                       ("plantseg_test_all", ps_all), ("plantseg_test", ps_rows)):
        write_rows(os.path.join(args.out, f"{name}.csv"), rows)
    with open(os.path.join(args.out, "classes.json"), "w", encoding="utf-8") as fh:
        json.dump(classes, fh, indent=2)

    per_class = Counter(classes[l] for _, l in train_rows)
    summary = {
        "sources": SOURCES,
        "seed": args.seed, "cap_per_class_per_source": args.cap,
        "near_duplicate_rule": f"pHash (and mirrored) Hamming distance < {EVAL_DIST} to PlantDoc val/test "
                               f"or (for PlantSeg) to any training photo; < {TRAIN_DIST} to another chosen photo",
        "per_source": {s: {c: dict(v) for c, v in d.items()} for s, d in stats.items()},
        "train_per_class": {c: per_class.get(c, 0) for c in classes},
        "plantseg_screening": plantseg_summary(ps_all, ps_rows, ps_removed, classes),
        "plantseg_test_per_class": dict(Counter(classes[l] for _, l in ps_rows)),
        "totals": {"train": len(train_rows), "train_new_photos": len(new_rows), "val": len(pd_val),
                   "test": len(pd_test), "plantseg_test": len(ps_rows),
                   "plantseg_test_before_screening": len(ps_all)},
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nTraining photos per class:")
    for c in classes:
        print(f"  {per_class.get(c, 0):5d}  {c}")
    print(f"Totals: {summary['totals']}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
