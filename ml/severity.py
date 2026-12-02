"""Disease severity: the percentage of the leaf area that is affected (OpenCV, HSV colour rules).

Method (as in the synopsis):
1. Leaf mask: pixels with plant colours (green, or the yellow/brown of lesions) in HSV space.
   Keep the largest connected region (one leaf per photo) and fill its outline, so lesions and
   holes inside the leaf count as leaf area.
2. Lesion mask: pixels inside the leaf that are brown, yellow, or dark instead of healthy green,
   plus saturated yellow halos next to those spots (chlorosis around rust or blight lesions).
3. Severity (%) = lesion pixels / leaf pixels x 100, and a label:
       Healthy  the classifier predicts a healthy leaf
       Mild     under 10 %  (a disease was found, so even a tiny measured area is at least Mild)
       Moderate 10 - 25 %
       Severe   25 % or more
These cut-offs are a documented design choice, not learned from data. On healthy PlantVillage
leaves the method measures a median of 0.0 % and a 95th percentile of about 3 % (noise from
shadows and veins; see ml/check_severity.py), well below the Moderate limit.

OpenCV hue runs 0-179 (degrees / 2).
"""
import cv2
import numpy as np
from PIL import Image

WORK_SIZE = 512  # longest side used for the analysis

# HSV thresholds (OpenCV ranges: H 0-179, S and V 0-255)
MIN_SAT, MIN_VAL = 40, 35          # below this: background (grey, white, black)
GREEN_H = (30, 90)                 # healthy green (also yellow-green)
LESION_H_MAX = 26                  # hue <= this (red/brown/orange/yellow) is lesion-coloured
LESION_MIN_SAT = 35                # inside the leaf (background already excluded)
EXTEND_MIN_SAT = 70                # strongly coloured lesions at the leaf edge extend the outline
EXTEND_PX = 31                     # how far (pixels at 512 px) the outline may grow into edge lesions
DARK_V = 80                        # dark, non-green pixels inside the leaf (necrosis, black rot)
GREEN_DARK_MIN_SAT = 35            # dark pixels this saturated with a green hue are shaded leaf, not lesion
# Yellow halos (chlorosis) around spots, e.g. rust, early blight: saturated yellow pixels counted as
# affected only when they are close to a lesion, so healthy yellow-green leaves are not counted.
# Tuned on PlantVillage test photos (30 per class): healthy leaves median 0.1 %, p95 3.7 -> 4.2 %;
# Cedar apple rust median 4.3 -> 6.0 %, Corn common rust 10.6 -> 15.7 %, Tomato early blight 7.4 -> 9.4 %.
HALO_H_MAX = 33                    # hue just above LESION_H_MAX up to this is yellow
HALO_MIN_SAT, HALO_MIN_VAL = 70, 90
HALO_NEAR_PX = 15                  # at 512 px: how far from a lesion a halo pixel may be
# The leaf outline is built from green pixels, so in field photos green background (grass, other
# leaves) can merge into the "leaf" and make the percentage too low. When the outline covers this
# share of the photo or more, the estimate is flagged as uncertain.
UNCERTAIN_COVERAGE = 0.85

LEVELS = [(2.0, "Healthy"), (10.0, "Mild"), (25.0, "Moderate"), (float("inf"), "Severe")]


def _resize(rgb):
    h, w = rgb.shape[:2]
    scale = WORK_SIZE / max(h, w)
    if scale < 1:
        rgb = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return rgb


def leaf_mask(hsv):
    """Green pixels -> close gaps left by lesions -> largest region -> fill its outline.
    Building the outline from green only keeps brownish backgrounds and shadows out."""
    h, s, v = cv2.split(hsv)
    green = (s >= MIN_SAT) & (v >= MIN_VAL) & (h >= GREEN_H[0]) & (h <= GREEN_H[1])
    mask = green.astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    core = _largest_filled(mask)
    if not core.any():
        return core
    # lesions along the leaf edge are not green: let the outline grow into strongly
    # brown/yellow pixels next to the green core (not dark pixels, so shadows stay out)
    edge_lesion = (h <= LESION_H_MAX) & (s >= EXTEND_MIN_SAT) & (v >= MIN_VAL)
    near = cv2.dilate(core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (EXTEND_PX, EXTEND_PX))) > 0
    grown = (core | (edge_lesion & near)).astype(np.uint8) * 255
    grown = cv2.morphologyEx(grown, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return _largest_filled(grown)


def _largest_filled(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    if contours:
        cv2.drawContours(filled, [max(contours, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)
    return filled > 0


def lesion_mask(hsv, leaf):
    h, s, v = cv2.split(hsv)
    brown_yellow = ((h <= LESION_H_MAX) | (h >= 160)) & (s >= LESION_MIN_SAT) & (v >= MIN_VAL)
    shaded_green = (h >= GREEN_H[0]) & (h <= GREEN_H[1]) & (s >= GREEN_DARK_MIN_SAT)
    dark = (v < DARK_V) & ~shaded_green
    lesion = (brown_yellow | dark) & leaf
    m = lesion.astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    # ignore a thin band along the leaf edge, where shadows and background blur in
    edge = cv2.erode(leaf.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    core = (m > 0) & edge
    # yellow halos around the spots count as affected too
    yellow = (h > LESION_H_MAX) & (h <= HALO_H_MAX) & (s >= HALO_MIN_SAT) & (v >= HALO_MIN_VAL) & edge
    near = cv2.dilate(core.astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (HALO_NEAR_PX, HALO_NEAR_PX))) > 0
    return core | (yellow & near)


def label_for(percent, predicted_healthy=False):
    if predicted_healthy:
        return "Healthy"
    if percent < LEVELS[0][0]:
        return "Mild"  # the classifier found a disease, so even a tiny area is at least Mild
    for limit, name in LEVELS[1:]:
        if percent < limit:
            return name
    return LEVELS[-1][1]


HEALTHY_GREEN_H = (GREEN_H[0] + 5, GREEN_H[1])   # clearly green, not the yellow of a halo


def _leaf_point(hsv, xy):
    """The healthy-green pixel nearest to xy, so the MobileSAM point lands on leaf tissue rather than
    on a lesion (the heatmap's peak is often on a lesion). xy itself if nothing is green."""
    h, s, v = cv2.split(hsv)
    green = ((h >= HEALTHY_GREEN_H[0]) & (h <= HEALTHY_GREEN_H[1]) & (s >= MIN_SAT) & (v >= MIN_VAL)).astype(np.uint8)
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    ys, xs = np.nonzero(green)
    if len(xs) == 0:
        return xy
    i = int(np.argmin((xs - xy[0]) ** 2 + (ys - xy[1]) ** 2))
    return float(xs[i]), float(ys[i])


def _lesion_coloured(hsv):
    """Brown, yellow, reddish or dark pixels anywhere in the photo (the lesion colours, no leaf limit)."""
    h, s, v = cv2.split(hsv)
    brown_yellow = ((h <= LESION_H_MAX) | (h >= 160)) & (s >= LESION_MIN_SAT) & (v >= MIN_VAL)
    shaded_green = (h >= GREEN_H[0]) & (h <= GREEN_H[1]) & (s >= GREEN_DARK_MIN_SAT)
    return brown_yellow | ((v < DARK_V) & ~shaded_green)


def estimate(image: Image.Image, predicted_healthy=False, focus=None) -> dict:
    """Severity of one leaf photo. Returns the percentage, the label, the risk-formula factor S
    (percent / 50, max 1), the leaf coverage of the photo, which outline was used, and an overlay
    image for display.

    focus: (x, y) as fractions of the photo's width and height, a point on the diagnosed leaf (the
    app passes the heatmap's peak). With a focus point and MobileSAM installed, the leaf outline
    comes from MobileSAM (ml/leaf_segment.py); otherwise, or if MobileSAM finds no good outline,
    from the green-colour rule (leaf_mask)."""
    rgb = _resize(np.asarray(image.convert("RGB")))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    leaf, method = None, "colour"
    if focus is not None:
        from ml import leaf_segment
        try:
            point = _leaf_point(hsv, (focus[0] * rgb.shape[1], focus[1] * rgb.shape[0]))
            found = leaf_segment.outline(rgb, point, lesion_like=_lesion_coloured(hsv))
        except Exception:          # a segmentation problem must never block a diagnosis
            found = None
        if found is not None:
            leaf, method = found[0], "sam"
    if leaf is None:
        leaf = leaf_mask(hsv)
    leaf_px = int(leaf.sum())
    lesion = lesion_mask(hsv, leaf) if leaf_px else np.zeros_like(leaf)
    percent = float(100.0 * lesion.sum() / leaf_px) if leaf_px else 0.0
    coverage = float(leaf_px / leaf.size)

    overlay = rgb.copy()
    overlay[~leaf] = (overlay[~leaf] * 0.35).astype(np.uint8)              # dim the background
    overlay[lesion] = (0.45 * overlay[lesion] + 0.55 * np.array([220, 40, 40])).astype(np.uint8)
    contours, _ = cv2.findContours(leaf.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 255, 255), 2)

    leaf_found = bool(coverage >= 0.05)
    return {
        "percent": round(percent, 2),
        "label": label_for(percent, predicted_healthy),
        "factor": round(min(percent / 50.0, 1.0), 4),   # S in the risk formula
        "leaf_coverage": round(coverage, 3),             # share of the photo that is leaf
        "leaf_found": leaf_found,
        "outline": method,                               # "sam" or "colour"
        # colour outline covering most of the photo: it probably took in green background, so the
        # percentage may be too low (a MobileSAM outline that fills the photo is a close-up)
        "uncertain": bool(leaf_found and not predicted_healthy and method == "colour"
                          and coverage >= UNCERTAIN_COVERAGE),
        "overlay": Image.fromarray(overlay),
    }
