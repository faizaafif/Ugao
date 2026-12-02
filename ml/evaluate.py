"""Evaluate a trained checkpoint on a manifest (default: the PlantVillage test split).

    python -m ml.evaluate
    python -m ml.evaluate --manifest data/splits/test.csv --name plantvillage_test
    python -m ml.evaluate --checkpoint outputs/effb4_field/best.pt --manifest data/plantdoc/test.csv \
        --name plantdoc_field_tta --tta      # predict as the app does (ml.predict.TTA_VIEWS averaged)

With --tta, each photo is predicted on the app's four views (photo, mirror, upside down, centre zoom)
and the probabilities are averaged: over the crop's classes for the crop-restricted metrics (exactly
as ml.predict does), over all classes for the plain metrics.

Writes <out>/<name>_metrics.json, <name>_report.txt and <name>_confusion.png. Reports:
    accuracy and macro-F1 over all 21 classes, and
    crop-restricted accuracy/macro-F1 (only the true crop's classes are compared, as when the farmer selects the crop).
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from ml.classes import crop_class_indices, crop_of
from ml.data import ROOT, SPLITS_DIR, ManifestDataset, build_transforms
from ml.model import load_model


def short(name):
    return name.replace("Corn_(maize)", "Corn").replace("___", ": ").replace("_", " ")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "outputs", "effb4", "best.pt"))
    ap.add_argument("--manifest", default=os.path.join(SPLITS_DIR, "test.csv"))
    ap.add_argument("--name", default="plantvillage_test")
    ap.add_argument("--out", default=None, help="output folder (default: the checkpoint's folder)")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--workers", type=int, default=0 if os.name == "nt" else 4)
    ap.add_argument("--tta", action="store_true", help="average the app's test-time augmentation views")
    args = ap.parse_args()
    out_dir = args.out or os.path.dirname(os.path.abspath(args.checkpoint))
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_model(args.checkpoint, device)
    classes = meta["classes"]
    base = build_transforms(meta["img_size"], False)
    if args.tta:
        from ml.predict import tta_views
        transform = lambda img: torch.stack([base(v) for v in tta_views(img)])   # (views, C, H, W)
    else:
        transform = lambda img: base(img).unsqueeze(0)                            # (1, C, H, W)
    ds = ManifestDataset(args.manifest, transform)
    loader = DataLoader(ds, args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda")

    crop_idx = crop_class_indices(classes)
    labels, preds, crop_preds = [], [], []
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for x, y in tqdm(loader, desc=f"Evaluating {args.name}"):
            b, v = x.shape[:2]
            logits = model(x.flatten(0, 1).to(device)).float().cpu().view(b, v, -1)   # (batch, views, classes)
            preds += torch.softmax(logits, 2).mean(1).argmax(1).tolist()
            for row, t in zip(logits, y.tolist()):
                allowed = crop_idx[crop_of(classes[t])]
                crop_probs = torch.softmax(row[:, allowed], 1).mean(0)
                crop_preds.append(allowed[int(crop_probs.argmax())])
            labels += y.tolist()

    present = sorted(set(labels))
    names = [short(classes[i]) for i in present]
    metrics = {
        "checkpoint": os.path.relpath(args.checkpoint, ROOT),
        "manifest": os.path.relpath(args.manifest, ROOT),
        "images": len(labels),
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, labels=present, average="macro", zero_division=0),
        "crop_restricted_accuracy": accuracy_score(labels, crop_preds),
        "crop_restricted_macro_f1": f1_score(labels, crop_preds, labels=present, average="macro", zero_division=0),
    }
    report = classification_report(labels, preds, labels=present, target_names=names, digits=4, zero_division=0)

    with open(os.path.join(out_dir, f"{args.name}_metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    with open(os.path.join(out_dir, f"{args.name}_report.txt"), "w") as fh:
        fh.write(report)

    cm = confusion_matrix(labels, preds, labels=present)
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(names)), names, rotation=70, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    for i in range(len(names)):
        for j in range(len(names)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6.5,
                        color="white" if cm[i, j] > cm.max() / 2 else "#1b1b1b")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix: {args.name} (accuracy {100 * metrics['accuracy']:.2f}%)")
    fig.colorbar(im, fraction=0.03)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{args.name}_confusion.png"), dpi=130)

    print(report)
    for k in ("accuracy", "macro_f1", "crop_restricted_accuracy", "crop_restricted_macro_f1"):
        print(f"{k:<28}{metrics[k]:.4f}")
    print(f"Saved metrics, report and confusion matrix to {out_dir}")


if __name__ == "__main__":
    main()
