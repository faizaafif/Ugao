"""Redraw the heatmap image of saved results with the current heatmap code (ml/gradcam.py).

    python -m backend.refresh_heatmaps             # every saved result, all users
    python -m backend.refresh_heatmaps --dry-run   # only list what would be redrawn

The heatmap image is saved with each result, so results analysed before a heatmap change keep the
old picture. This recomputes it from the stored photo for the class that was predicted at the time,
using the app's current model. The diagnosis, confidence, severity and risk of each record are not
changed. Stop the Streamlit app first if it is running, so no one analyses a photo at the same time.
"""
import argparse
import json

from PIL import Image

from backend import db, detection, storage
from ml.gradcam import explain, overlay


def saved_results():
    with db.connect() as c:
        return [(r["id"], r["prediction"], json.loads(r["data"]))
                for r in c.execute("SELECT id, prediction, data FROM detections ORDER BY id")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = saved_results()
    predictor = None if args.dry_run else detection.get_predictor()
    done = skipped = 0
    for rid, prediction, data in rows:
        images = data.get("images") or {}
        photo_rel, heat_rel = images.get("photo"), images.get("heatmap")
        try:
            photo_path = storage.path_of(photo_rel) if photo_rel and heat_rel else None
            photo = Image.open(photo_path).convert("RGB") if photo_path else None
        except (OSError, ValueError):
            photo = None
        if photo is None:
            print(f"record {rid}: skipped (photo missing)")
            skipped += 1
            continue
        if args.dry_run:
            print(f"record {rid}: would redraw {heat_rel} ({prediction})")
            continue
        target = predictor.classes.index(prediction)
        cam = explain(predictor.model, photo, predictor.transform, target, predictor.device)
        folder, name = heat_rel.rsplit("/", 1)
        storage.save_image(overlay(photo, cam), folder, name.rsplit(".", 1)[0])
        print(f"record {rid}: redrawn ({prediction})")
        done += 1
    print(f"{done} redrawn, {skipped} skipped, {len(rows)} saved results")


if __name__ == "__main__":
    main()
