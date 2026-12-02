"""Inference for a single leaf image: crop-restricted prediction plus an unclear-image check.

    python -m ml.predict leaf.jpg --crop Tomato
    python -m ml.predict leaf.jpg                 # no crop given: compare all 21 classes
    python -m ml.predict leaf.jpg --crop Tomato --save outputs/demo   # also Grad-CAM + severity

The farmer selects the crop, so only that crop's classes are compared (softmax over those
logits only). The probabilities are averaged over four copies of the photo (as is, mirrored,
upside down, centre zoom; see TTA_VIEWS). The result is marked "unclear" when the photo itself is poor (too small, too dark,
too bright or blurry) or when the model is not confident enough; the app then asks for a new photo.
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image, ImageOps

from ml import severity
from ml.classes import CROPS, crop_class_indices, crop_of
from ml.data import ROOT, build_transforms
from ml.gradcam import explain as gradcam_explain, overlay as gradcam_overlay
from ml.model import load_model

# Model used by the app (since 2026-12-01): the PlantVillage model fine-tuned on the multi-source field set
# (PlantDoc + Irish potato + Plant Pathology 2021 + CD&S + Tomato-Village, data/field/train.csv).
# Earlier models: outputs/effb4_plantdoc/best.pt (PlantDoc only) and outputs/effb4/best.pt (PlantVillage only).
DEFAULT_CHECKPOINT = os.path.join(ROOT, "outputs", "effb4_field", "best.pt")

# Thresholds for the unclear-image check. MIN_CONFIDENCE can be tuned after evaluation.
MIN_CONFIDENCE = 0.60   # top-1 probability (within the selected crop)
MIN_MARGIN = 0.15       # gap between the top-1 and top-2 probabilities
MIN_SIDE = 96           # pixels
DARK, BRIGHT = 25, 235  # mean grey level limits (0-255)
# Variance of the Laplacian; lower means blurry. Measured on PlantVillage: sharp photos >= 27.7
# (1st percentile), Gaussian-blurred or upscaled ones <= 7.8 (95th percentile).
MIN_SHARPNESS = 12.0

# Test-time augmentation: the photo, its mirror image, the photo upside down and the centre 80%.
# The crop-restricted probabilities of the four are averaged. Measured 2026-12-01 (crop selected):
# PlantDoc val 63.4 -> 67.2%, PlantDoc test 65.2 -> 65.8%, PlantSeg 66.9 -> 68.6% (ml.evaluate --tta).
TTA_VIEWS = ("photo", "mirror", "flip", "zoom")
ZOOM = 0.8


def tta_views(image: Image.Image) -> list[Image.Image]:
    w, h = image.size
    m = (1 - ZOOM) / 2
    zoom = image.crop((round(m * w), round(m * h), round((1 - m) * w), round((1 - m) * h)))
    return [image, ImageOps.mirror(image), ImageOps.flip(image), zoom]


def laplacian_variance(grey: Image.Image) -> float:
    a = np.asarray(grey, dtype=np.float32)
    lap = 4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]
    return float(lap.var())


def image_quality_issues(image: Image.Image) -> list[str]:
    """Problems with the photo itself, independent of the model."""
    issues = []
    if min(image.size) < MIN_SIDE:
        issues.append(f"image too small ({image.size[0]}x{image.size[1]} px)")
    grey = ImageOps.grayscale(image)
    grey.thumbnail((512, 512))
    mean = float(np.asarray(grey).mean())
    if mean < DARK:
        issues.append("image too dark")
    elif mean > BRIGHT:
        issues.append("image too bright / overexposed")
    if laplacian_variance(grey) < MIN_SHARPNESS:
        issues.append("image looks blurry")
    return issues


class Predictor:
    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, device=None, tta=True):
        self.tta = tta
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, meta = load_model(checkpoint, self.device)
        self.classes = meta["classes"]
        self.img_size = meta["img_size"]
        self.transform = build_transforms(self.img_size, False)
        self.crop_idx = crop_class_indices(self.classes)

    @torch.no_grad()
    def logits(self, image: Image.Image) -> torch.Tensor:
        x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        return self.model(x).float().squeeze(0).cpu()

    @torch.no_grad()
    def probabilities(self, image: Image.Image, allowed: list[int]) -> torch.Tensor:
        """Softmax over the allowed classes, averaged over the TTA views (or the photo alone)."""
        views = tta_views(image) if self.tta else [image]
        x = torch.stack([self.transform(v) for v in views]).to(self.device)
        logits = self.model(x).float().cpu()
        return torch.softmax(logits[:, allowed], dim=1).mean(0)

    def predict(self, image: Image.Image, crop: str | None = None, top_k: int = 3, explain: bool = False) -> dict:
        """Crop-restricted prediction. With explain=True the result also has a Grad-CAM heatmap
        for the predicted class ("heatmap", a PIL image) and the severity estimate ("severity")."""
        if crop is not None and crop not in self.crop_idx:
            raise ValueError(f"Unsupported crop {crop!r}; choose one of {CROPS}")
        image = image.convert("RGB")
        allowed = self.crop_idx[crop] if crop else list(range(len(self.classes)))
        probs = self.probabilities(image, allowed)
        order = probs.argsort(descending=True).tolist()
        if explain:
            # heatmap of the predicted class (ml/gradcam.py: two blocks, photo + mirror + flip)
            cam = gradcam_explain(self.model, image, self.transform, allowed[order[0]], self.device)

        top = [{"class": self.classes[allowed[i]], "probability": float(probs[i])} for i in order[:top_k]]
        all_probs = {self.classes[allowed[i]]: float(probs[i]) for i in order}
        best = top[0]
        margin = best["probability"] - (top[1]["probability"] if len(top) > 1 else 0.0)
        healthy = next((c for c in all_probs if c.endswith("healthy")), None)

        reasons = image_quality_issues(image)
        if best["probability"] < MIN_CONFIDENCE:
            reasons.append(f"low confidence ({100 * best['probability']:.0f}%)")
        elif margin < MIN_MARGIN:
            reasons.append("two diseases look equally likely")

        result = {
            "crop": crop or crop_of(best["class"]),
            "prediction": best["class"],
            "confidence": best["probability"],
            "is_healthy": best["class"].endswith("healthy"),
            # P in the risk formula: probability that the leaf is NOT healthy
            "p_disease": 1.0 - all_probs.get(healthy, 0.0),
            "unclear": bool(reasons),
            "unclear_reasons": reasons,
            "top_k": top,
            "probabilities": all_probs,
        }
        if explain:
            result["heatmap"] = gradcam_overlay(image, cam)
            # the heatmap's peak marks the diagnosed leaf: MobileSAM outlines the leaf under it
            cy, cx = np.unravel_index(int(cam.argmax()), cam.shape)
            focus = ((cx + 0.5) / cam.shape[1], (cy + 0.5) / cam.shape[0])
            result["severity"] = severity.estimate(image, predicted_healthy=result["is_healthy"], focus=focus)
        return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--crop", choices=CROPS, default=None)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--no-tta", action="store_true", help="predict on the photo alone (no flipped / zoomed copies)")
    ap.add_argument("--save", default=None,
                    help="folder to save the Grad-CAM heatmap and the severity overlay (adds both to the output)")
    args = ap.parse_args()
    result = Predictor(args.checkpoint, tta=not args.no_tta).predict(Image.open(args.image), args.crop, explain=bool(args.save))
    result.pop("probabilities")
    if args.save:
        os.makedirs(args.save, exist_ok=True)
        stem = os.path.splitext(os.path.basename(args.image))[0]
        result.pop("heatmap").save(os.path.join(args.save, f"{stem}_gradcam.jpg"), quality=90)
        result["severity"].pop("overlay").save(os.path.join(args.save, f"{stem}_severity.jpg"), quality=90)
        print(f"Saved heatmap and severity overlay to {args.save}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
