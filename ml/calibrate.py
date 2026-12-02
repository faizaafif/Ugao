"""Per-image predictions and the unclear-image threshold table.

    python -m ml.calibrate --checkpoint outputs/effb4_plantdoc/best.pt --manifest data/plantdoc/val.csv --name plantdoc_val

Predictions are made the way the app makes them: the true crop is selected, so only that
crop's classes are compared. Writes <checkpoint folder>/<name>_predictions.csv with, per image,
the true and predicted class (all 21 classes and crop-restricted), the crop-restricted top-1
probability and the gap to the second class. Then prints, for each confidence threshold,
how many images would be accepted and how accurate the accepted ones are.
"""
import argparse
import csv
import os

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ml.classes import crop_class_indices, crop_of
from ml.data import ROOT, ManifestDataset, build_transforms
from ml.model import load_model
from ml.predict import MIN_MARGIN


def predict_manifest(checkpoint, manifest, batch_size=16, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, meta = load_model(checkpoint, device)
    classes = meta["classes"]
    ds = ManifestDataset(manifest, build_transforms(meta["img_size"], False))
    crop_idx = crop_class_indices(classes)
    rows = []
    with torch.no_grad():
        for i, (x, y) in enumerate(tqdm(DataLoader(ds, batch_size), desc=os.path.basename(manifest))):
            logits = model(x.to(device)).float().cpu()
            for j, (row, t) in enumerate(zip(logits, y.tolist())):
                allowed = crop_idx[crop_of(classes[t])]
                probs = torch.softmax(row[allowed], 0)
                top = probs.topk(2)
                rows.append({
                    "path": ds.samples[i * batch_size + j][0],
                    "label": classes[t],
                    "pred": classes[int(row.argmax())],
                    "crop_pred": classes[allowed[int(top.indices[0])]],
                    "confidence": round(float(top.values[0]), 5),
                    "margin": round(float(top.values[0] - top.values[1]), 5),
                })
    return rows


def threshold_table(rows, thresholds=(0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), margin=MIN_MARGIN):
    out = []
    n = len(rows)
    for t in thresholds:
        acc = [r for r in rows if r["confidence"] >= t and (t == 0 or r["margin"] >= margin)]
        correct = sum(r["crop_pred"] == r["label"] for r in acc)
        wrong_flagged = sum(r["crop_pred"] != r["label"] for r in rows if r not in acc)
        wrong_total = sum(r["crop_pred"] != r["label"] for r in rows)
        out.append({"threshold": t, "accepted": len(acc) / n,
                    "accuracy_accepted": correct / len(acc) if acc else float("nan"),
                    "errors_caught": wrong_flagged / wrong_total if wrong_total else float("nan")})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    rows = predict_manifest(args.checkpoint, args.manifest, device=args.device)
    out = os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), f"{args.name}_predictions.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'min confidence':>15}{'accepted':>10}{'accuracy of accepted':>22}{'errors flagged':>16}")
    for r in threshold_table(rows):
        print(f"{r['threshold']:>15.2f}{100 * r['accepted']:>9.1f}%{100 * r['accuracy_accepted']:>21.1f}%"
              f"{100 * r['errors_caught']:>15.1f}%")
    print(f"(margin >= {MIN_MARGIN} also required for thresholds > 0)  Saved {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
