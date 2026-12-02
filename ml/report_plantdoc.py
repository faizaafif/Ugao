"""Phase 3 report: accuracy drop on field photos (PlantDoc) and recovery after fine-tuning.

    python -m ml.report_plantdoc

Needs (created by ml.evaluate and ml.calibrate):
    outputs/effb4/plantvillage_test_metrics.json
    outputs/effb4_plantdoc/plantvillage_after_finetune_metrics.json
    outputs/effb4/plantdoc_test_predictions.csv          (base model)
    outputs/effb4_plantdoc/plantdoc_test_predictions.csv (fine-tuned model)

Writes outputs/phase3/: plantdoc_comparison.md, plantdoc_comparison.json, plantdoc_comparison.png.
95% confidence intervals use a paired bootstrap over the 480 test images (2,000 resamples).
"""
import csv
import json
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

from ml.data import ROOT

OUT = os.path.join(ROOT, "outputs", "phase3")
BASE, TUNED = os.path.join(ROOT, "outputs", "effb4"), os.path.join(ROOT, "outputs", "effb4_plantdoc")
C_BASE, C_TUNED = "#257de0", "#f47230"   # categorical slots 1 and 2
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def short(name):
    return name.replace("Corn_(maize)", "Corn").replace("Cercospora_leaf_spot Gray_leaf_spot", "Gray leaf spot") \
        .replace("Spider_mites Two-spotted_spider_mite", "Spider mites").replace("Tomato_Yellow_Leaf_Curl_Virus",
        "Yellow Leaf Curl Virus").replace("Tomato_mosaic_virus", "Mosaic virus").replace("___", ": ").replace("_", " ").strip()


def load_preds(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def scores(rows, key):
    labels = [r["label"] for r in rows]
    preds = [r[key] for r in rows]
    present = sorted(set(labels))
    return (sum(p == t for p, t in zip(preds, labels)) / len(rows),
            f1_score(labels, preds, labels=present, average="macro", zero_division=0))


def paired_bootstrap(base, tuned, key, n=2000, seed=0):
    rng = random.Random(seed)
    idx = range(len(base))
    diffs = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        diffs.append(sum((tuned[i][key] == tuned[i]["label"]) - (base[i][key] == base[i]["label"]) for i in s) / len(s))
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n)]


def main():
    os.makedirs(OUT, exist_ok=True)
    pv_base = json.load(open(os.path.join(BASE, "plantvillage_test_metrics.json")))
    pv_tuned = json.load(open(os.path.join(TUNED, "plantvillage_after_finetune_metrics.json")))
    pd_base = load_preds(os.path.join(BASE, "plantdoc_test_predictions.csv"))
    pd_tuned = load_preds(os.path.join(TUNED, "plantdoc_test_predictions.csv"))
    assert [r["path"] for r in pd_base] == [r["path"] for r in pd_tuned], "prediction files must cover the same images"

    res = {"plantdoc_test_images": len(pd_base), "rows": []}
    table = [
        ("PlantVillage test (lab photos)", pv_base["images"],
         (pv_base["accuracy"], pv_base["macro_f1"]), (pv_tuned["accuracy"], pv_tuned["macro_f1"]), None),
        ("PlantDoc test (field photos)", len(pd_base),
         scores(pd_base, "pred"), scores(pd_tuned, "pred"), paired_bootstrap(pd_base, pd_tuned, "pred")),
        ("PlantDoc test, crop selected", len(pd_base),
         scores(pd_base, "crop_pred"), scores(pd_tuned, "crop_pred"), paired_bootstrap(pd_base, pd_tuned, "crop_pred")),
    ]
    md = ["# PlantDoc experiment: field photos before and after fine-tuning", "",
          "| Test set | Images | Base accuracy | Fine-tuned accuracy | Change (95% CI) | Base macro-F1 | Fine-tuned macro-F1 |",
          "|---|---|---|---|---|---|---|"]
    for name, n, b, t, ci in table:
        change = f"{100 * (t[0] - b[0]):+.1f} pts" + (f" ({100 * ci[0]:+.1f} to {100 * ci[1]:+.1f})" if ci else "")
        md.append(f"| {name} | {n} | {100 * b[0]:.2f}% | {100 * t[0]:.2f}% | {change} | {b[1]:.3f} | {t[1]:.3f} |")
        res["rows"].append({"test_set": name, "images": n, "base_accuracy": b[0], "tuned_accuracy": t[0],
                            "base_macro_f1": b[1], "tuned_macro_f1": t[1], "change_ci95": ci})
    drop = pv_base["accuracy"] - table[1][2][0]
    with open(os.path.join(ROOT, "data", "plantdoc", "summary.json"), encoding="utf-8") as fh:
        n_ft = sum(v["train"] for v in json.load(fh)["per_class"].values())
    md += ["", f"- Domain gap: accuracy falls by {100 * drop:.1f} points from lab photos to field photos.",
           f"- Fine-tuning on {n_ft} PlantDoc photos (plus a small PlantVillage replay set) recovers "
           f"{100 * (table[1][3][0] - table[1][2][0]):.1f} points; lab-photo accuracy changes by "
           f"{100 * (pv_tuned['accuracy'] - pv_base['accuracy']):+.2f} points.",
           "- 16 of the 21 classes exist in PlantDoc; Apple Black Rot, Corn healthy, Potato healthy, "
           "Tomato Target Spot and Spider Mites are not in the PlantDoc test set."]

    classes = sorted({r["label"] for r in pd_base})
    per_class = []
    for c in classes:
        fb = f1_score([r["label"] == c for r in pd_base], [r["pred"] == c for r in pd_base], zero_division=0)
        ft = f1_score([r["label"] == c for r in pd_tuned], [r["pred"] == c for r in pd_tuned], zero_division=0)
        per_class.append((c, fb, ft))
    per_class.sort(key=lambda x: x[2])
    md += ["", "| Class (PlantDoc test) | Base F1 | Fine-tuned F1 |", "|---|---|---|"]
    md += [f"| {short(c)} | {fb:.3f} | {ft:.3f} |" for c, fb, ft in reversed(per_class)]
    res["per_class_f1"] = {c: {"base": fb, "tuned": ft} for c, fb, ft in per_class}

    with open(os.path.join(OUT, "plantdoc_comparison.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    with open(os.path.join(OUT, "plantdoc_comparison.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)

    # ---- chart
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": MUTED, "text.color": INK})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1, 1.35]})
    labels = ["PlantVillage test\n(lab photos)", "PlantDoc test\n(field photos)", "PlantDoc test\n(crop selected)"]
    w = 0.36
    for k, (key, color, name) in enumerate(((2, C_BASE, "Base model"), (3, C_TUNED, "Fine-tuned on PlantDoc"))):
        vals = [100 * row[key][0] for row in table]
        xs = [i + (k - 0.5) * (w + 0.02) for i in range(len(table))]
        ax1.bar(xs, vals, w, color=color, label=name, zorder=3)
        for x, v in zip(xs, vals):
            ax1.text(x, v + 1.2, f"{v:.1f}%", ha="center", fontsize=9, color=INK)
    ax1.set_xticks(range(len(table)), labels)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Accuracy by test set", loc="left", fontsize=11)
    ax1.legend(frameon=False, loc="upper right", fontsize=9)

    ys = range(len(per_class))
    for y, (c, fb, ft) in zip(ys, per_class):
        ax2.plot([fb, ft], [y, y], color=GRID, lw=2.5, zorder=1, solid_capstyle="round")
    ax2.scatter([p[1] for p in per_class], ys, s=46, color=C_BASE, zorder=3, label="Base model",
                edgecolors="white", linewidths=1.5)
    ax2.scatter([p[2] for p in per_class], ys, s=46, color=C_TUNED, zorder=3, label="Fine-tuned",
                edgecolors="white", linewidths=1.5)
    ax2.set_yticks(list(ys), [short(p[0]) for p in per_class], fontsize=8.5, color=INK)
    ax2.set_xlim(-0.02, 1.0)
    ax2.set_xlabel("F1 score on PlantDoc test")
    ax2.set_title("Per-class F1 on field photos", loc="left", fontsize=11)
    ax2.legend(frameon=False, loc="lower right", fontsize=9)
    for ax in (ax1, ax2):
        ax.grid(axis="y" if ax is ax1 else "x", color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle("Lab-to-field gap: EfficientNet-B4 before and after PlantDoc fine-tuning", x=0.01, ha="left",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "plantdoc_comparison.png"), dpi=150, facecolor="white")
    print("\n".join(md))
    print(f"\nSaved to {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
