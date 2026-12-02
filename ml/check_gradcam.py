"""Example figure for the report: photo | Grad-CAM heatmap | severity overlay.

    python -m ml.check_gradcam

Takes 6 PlantVillage test images and 6 PlantDoc test images (fixed seed, one per class where
possible), runs the app's model with explain=True, and saves outputs/phase4/gradcam_examples.jpg.
"""
import csv
import os
import random
from collections import defaultdict

from PIL import Image, ImageDraw, ImageOps

from ml.data import ROOT, SPLITS_DIR, load_classes
from ml.predict import Predictor

TILE = 220


def pick(manifest, n, seed):
    by_label = defaultdict(list)
    with open(manifest, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            by_label[int(r["label"])].append(r["path"])
    rng = random.Random(seed)
    labels = sorted(l for l in by_label if not load_classes()[l].endswith("healthy"))
    rng.shuffle(labels)
    return [(rng.choice(by_label[l]), l) for l in labels[:n]]


def square(img):
    return ImageOps.pad(img.convert("RGB"), (TILE, TILE), color=(245, 245, 245))


def main():
    classes = load_classes()
    p = Predictor()
    rows = [("PlantVillage (lab)", x) for x in pick(os.path.join(SPLITS_DIR, "test.csv"), 6, 1)]
    rows += [("PlantDoc (field)", x) for x in pick(os.path.join(ROOT, "data", "plantdoc", "test.csv"), 6, 2)]
    sheet = Image.new("RGB", (2 * 3 * TILE + 20, 6 * (TILE + 40)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (source, (path, label)) in enumerate(rows):
        img = Image.open(os.path.join(ROOT, path)).convert("RGB")
        crop = classes[label].split("___")[0].replace("Corn_(maize)", "Corn")
        r = p.predict(img, crop, explain=True)
        x0, y0 = (i // 6) * (3 * TILE + 20), (i % 6) * (TILE + 40)
        for k, tile in enumerate((img, r["heatmap"], r["severity"]["overlay"])):
            sheet.paste(square(tile), (x0 + k * TILE, y0))
        ok = "correct" if r["prediction"] == classes[label] else f"true: {classes[label].split('___')[1][:22]}"
        d.text((x0 + 4, y0 + TILE + 4), f"{source} | {r['prediction'].split('___')[1][:28]} "
               f"{100 * r['confidence']:.0f}% ({ok})", fill="black")
        d.text((x0 + 4, y0 + TILE + 20), f"severity {r['severity']['percent']:.1f}% {r['severity']['label']}"
               + ("  [unclear]" if r["unclear"] else ""), fill="#444444")
    out = os.path.join(ROOT, "outputs", "phase4")
    os.makedirs(out, exist_ok=True)
    sheet.save(os.path.join(out, "gradcam_examples.jpg"), quality=90)
    print(f"Saved {os.path.join('outputs', 'phase4', 'gradcam_examples.jpg')}")


if __name__ == "__main__":
    main()
