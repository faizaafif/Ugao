"""Leaf outline with MobileSAM (Zhang et al., 2023), a small Segment Anything model.

Used by ml/severity.py. The colour rule there builds the leaf outline from green pixels, so in field
photos green background (grass, other leaves) merges into the "leaf". Here MobileSAM is given one
point on the diagnosed leaf: severity.py takes the healthy-green pixel nearest to the classifier's
heatmap peak (the peak itself often sits on a lesion, and a point on a large lesion makes SAM
outline the lesion instead of the leaf).

MobileSAM returns three candidate masks for a point (roughly: the spot, part of the leaf, the whole
object). Candidates smaller than MIN_AREA of the photo are skipped (usually just the clicked spot), and so
are candidates that are mostly lesion-coloured.
The others are ranked by SAM's own predicted IoU times a stability score: the share of the mask
that stays when the logit cut-off moves from -1 to +1, as in SAM's automatic mask generator.
Speckled masks that leak into the background are unstable and rank low. If the best candidate
scores below MIN_QUALITY, None is returned and severity falls back to the colour outline.

Optional: needs the mobile_sam package and outputs/sam/mobile_sam.pt (see docs/PROJECT.md). Without
them available() is False and nothing changes.
"""
import os
import threading

import cv2
import numpy as np
import torch

from ml.data import ROOT

CHECKPOINT = os.path.join(ROOT, "outputs", "sam", "mobile_sam.pt")
MIN_AREA = 0.03        # share of the photo; smaller candidates are usually just a lesion
MIN_QUALITY = 0.70     # predicted IoU x stability; below this the colour outline is used
MAX_LESION_SHARE = 0.5  # a candidate more lesion-coloured than this is a lesion, not a leaf
STABILITY_OFFSET = 1.0

_lock = threading.Lock()
_predictor = None
_failed = False


def available():
    if _failed or not os.path.exists(CHECKPOINT):
        return False
    try:
        import mobile_sam  # noqa: F401
    except ImportError:
        return False
    return True


def _get_predictor():
    global _predictor, _failed
    if _predictor is None:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")       # timm deprecation notices from mobile_sam
            from mobile_sam import SamPredictor, sam_model_registry
            try:
                sam = sam_model_registry["vit_t"](checkpoint=CHECKPOINT)
            except Exception:
                _failed = True
                raise
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _predictor = SamPredictor(sam.to(device).eval())
    return _predictor


def _largest_filled(mask):
    """Largest connected region with its holes filled (lesions inside the leaf are leaf area)."""
    m = mask.astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    if contours:
        cv2.drawContours(out, [max(contours, key=cv2.contourArea)], -1, 1, thickness=cv2.FILLED)
    return out > 0


def outline(rgb: np.ndarray, point_xy, lesion_like=None):
    """Leaf mask (bool array, same height and width as rgb) for the leaf under point_xy (pixels),
    and its quality score; or None when no candidate is good enough.
    lesion_like: optional bool array of lesion-coloured pixels. A candidate that is mostly
    lesion-coloured is the lesion itself, not the leaf, and is skipped."""
    if not available():
        return None
    with _lock:
        predictor = _get_predictor()
        predictor.set_image(np.ascontiguousarray(rgb))
        logits, ious, _ = predictor.predict(point_coords=np.array([point_xy], dtype=np.float32),
                                            point_labels=np.array([1]), multimask_output=True,
                                            return_logits=True)
    best, best_q = None, 0.0
    for lg, iou in zip(logits, ious):
        mask = lg > 0
        if mask.mean() < MIN_AREA:
            continue
        if lesion_like is not None and lesion_like[mask].mean() > MAX_LESION_SHARE:
            continue
        hi, lo = (lg > STABILITY_OFFSET).sum(), (lg > -STABILITY_OFFSET).sum()
        quality = float(iou) * (hi / lo if lo else 0.0)
        if quality > best_q:
            best, best_q = mask, quality
    if best is None or best_q < MIN_QUALITY:
        return None
    return _largest_filled(best), best_q
