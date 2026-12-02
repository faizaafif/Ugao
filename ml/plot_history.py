"""Plot training curves from history.csv for the report.

    python -m ml.plot_history
    python -m ml.plot_history --history outputs/effb4/history.csv

Writes training_curves.png next to history.csv: accuracy (left) and loss (right) per epoch,
for the training and validation sets, with the saved best epoch marked.
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ml.data import ROOT

TRAIN, VAL = "#257de0", "#f47230"            # categorical slots 1 and 2
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--history", default=os.path.join(ROOT, "outputs", "effb4", "history.csv"))
    args = ap.parse_args()
    with open(args.history, newline="") as fh:
        rows = list(csv.DictReader(fh))
    ep = [int(r["epoch"]) for r in rows]
    col = lambda k, scale=1: [float(r[k]) * scale for r in rows]
    best = max(rows, key=lambda r: float(r["val_macro_f1"]))
    best_ep = int(best["epoch"])

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(11, 4.2))
    panels = [
        (ax_acc, "Accuracy (%)", col("train_acc", 100), col("val_acc", 100)),
        (ax_loss, "Loss", col("train_loss"), col("val_loss")),
    ]
    for ax, label, train, val in panels:
        ax.plot(ep, train, color=TRAIN, lw=2, marker="o", ms=5, label="Training")
        ax.plot(ep, val, color=VAL, lw=2, marker="o", ms=5, label="Validation")
        ax.axvline(best_ep, color=MUTED, lw=1, ls=(0, (3, 3)))
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_xticks(ep)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlim(ep[0] - 0.3, ep[-1] + 0.3)
        ax.legend(loc="lower right" if ax is ax_acc else "upper right", frameon=False, fontsize=9)

    va = float(best["val_acc"]) * 100
    ax_acc.annotate(f"Best (saved) model: epoch {best_ep}\nval accuracy {va:.2f}%, macro-F1 {float(best['val_macro_f1']):.4f}",
                    (best_ep, va), xytext=(-150, -70), textcoords="offset points", fontsize=8.5, color=INK,
                    arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    ax_loss.text(0.28, 0.58, "Training loss includes label smoothing and class weights,\n"
                 "so it stays higher than validation loss by design.",
                 transform=ax_loss.transAxes, fontsize=8, color=MUTED, zorder=5,
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
    ax_acc.set_title("Accuracy per epoch", loc="left", fontsize=11, color=INK)
    ax_loss.set_title("Loss per epoch", loc="left", fontsize=11, color=INK)
    fig.suptitle("EfficientNet-B4 fine-tuning on PlantVillage (21 classes, 320 px)", x=0.01, ha="left",
                 fontsize=12.5, fontweight="bold", color=INK)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(args.history)), "training_curves.png")
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
