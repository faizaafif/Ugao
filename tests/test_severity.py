"""Severity estimate (ml/severity.py) on synthetic leaves with known areas."""
import cv2
import numpy as np
from PIL import Image

from ml import severity

GREEN = (60, 140, 50)        # healthy leaf (OpenCV hue about 56)
BROWN = (130, 70, 30)        # lesion core (hue about 12)
YELLOW = (190, 190, 40)      # halo (hue 30): counts only next to a lesion
YELLOW_GREEN = (185, 190, 40)  # hue about 31, far from any lesion: healthy, must not count
WHITE = (255, 255, 255)


def leaf_photo(background=WHITE, spot=True, halo=True, far_patch=True):
    img = np.full((300, 400, 3), background, np.uint8)
    cv2.ellipse(img, (200, 150), (150, 100), 0, 0, 360, GREEN, -1)
    if far_patch:
        cv2.circle(img, (290, 150), 12, YELLOW_GREEN, -1)
    if halo:
        cv2.circle(img, (140, 150), 14, YELLOW, -1)
    if spot:
        cv2.circle(img, (140, 150), 8, BROWN, -1)
    return Image.fromarray(img)


def test_halo_next_to_a_spot_counts_as_affected():
    with_halo = severity.estimate(leaf_photo(halo=True))
    without_halo = severity.estimate(leaf_photo(halo=False))
    leaf_area = np.pi * 150 * 100
    assert abs(without_halo["percent"] - 100 * np.pi * 8 ** 2 / leaf_area) < 0.3     # core only, about 0.43 %
    assert abs(with_halo["percent"] - 100 * np.pi * 14 ** 2 / leaf_area) < 0.4       # core + halo, about 1.3 %


def test_yellow_green_far_from_spots_is_not_counted():
    r = severity.estimate(leaf_photo(spot=False, halo=False, far_patch=True))
    assert r["percent"] < 0.2


def test_leaf_on_plain_background_is_not_uncertain():
    r = severity.estimate(leaf_photo())
    assert r["leaf_found"] and not r["uncertain"]
    assert 0.3 < r["leaf_coverage"] < 0.5


def test_green_background_makes_the_estimate_uncertain():
    r = severity.estimate(leaf_photo(background=GREEN))      # the "leaf" now fills the whole photo
    assert r["leaf_coverage"] >= severity.UNCERTAIN_COVERAGE
    assert r["uncertain"]


def test_healthy_prediction_is_never_flagged_uncertain():
    r = severity.estimate(leaf_photo(background=GREEN), predicted_healthy=True)
    assert r["label"] == "Healthy" and not r["uncertain"]


# ---------------------------------------------------------------- MobileSAM outline (ml/leaf_segment.py)
def true_leaf_mask():
    m = np.zeros((300, 400), np.uint8)
    cv2.ellipse(m, (200, 150), (150, 100), 0, 0, 360, 1, -1)
    return m > 0


def test_sam_outline_replaces_the_colour_outline(monkeypatch):
    from ml import leaf_segment
    calls = []
    monkeypatch.setattr(leaf_segment, "outline",
                        lambda rgb, pt, lesion_like=None: calls.append(pt) or (true_leaf_mask(), 0.95))
    r = severity.estimate(leaf_photo(background=GREEN, halo=False), focus=(0.6, 0.5))
    assert calls == [(0.6 * 400, 0.5 * 300)]               # on green leaf tissue: used as given
    assert r["outline"] == "sam" and not r["uncertain"]
    assert abs(r["leaf_coverage"] - np.pi * 150 * 100 / (400 * 300)) < 0.02   # the leaf, not the photo
    assert abs(r["percent"] - 100 * 8 ** 2 / (150 * 100)) < 0.3                # spot / leaf, not spot / photo


def test_a_focus_on_a_lesion_moves_to_the_nearest_leaf_tissue(monkeypatch):
    from ml import leaf_segment
    calls = []
    monkeypatch.setattr(leaf_segment, "outline",
                        lambda rgb, pt, lesion_like=None: calls.append((pt, lesion_like)) or (true_leaf_mask(), 0.9))
    severity.estimate(leaf_photo(halo=False), focus=(140 / 400, 150 / 300))   # exactly on the brown spot
    (x, y), lesion_like = calls[0]
    assert 8 <= np.hypot(x - 140, y - 150) <= 14            # just outside the spot (radius 8)
    assert lesion_like[150, 140] and not lesion_like[150, 300]   # spot is lesion-coloured, leaf is not


def test_sam_candidate_that_is_mostly_lesion_is_skipped(monkeypatch):
    from ml import leaf_segment
    lesion = np.zeros((300, 400), bool)
    lesion[100:200, 100:200] = True
    logits = np.full((3, 300, 400), -5.0, np.float32)
    logits[0][lesion] = 5.0                        # candidate 0: the lesion itself (8 % of the photo)
    logits[1][true_leaf_mask()] = 5.0              # candidate 1: the leaf

    class FakeSam:
        def set_image(self, rgb):
            pass

        def predict(self, **kw):
            return logits, np.array([0.99, 0.9, 0.1]), None
    monkeypatch.setattr(leaf_segment, "available", lambda: True)
    monkeypatch.setattr(leaf_segment, "_get_predictor", lambda: FakeSam())
    mask, quality = leaf_segment.outline(np.zeros((300, 400, 3), np.uint8), (200, 150), lesion_like=lesion)
    assert mask[150, 300] and quality > 0.8        # the leaf was chosen, not the higher-scored lesion


def test_colour_outline_is_used_when_sam_finds_nothing(monkeypatch):
    from ml import leaf_segment
    monkeypatch.setattr(leaf_segment, "outline", lambda rgb, pt, lesion_like=None: None)
    r = severity.estimate(leaf_photo(background=GREEN), focus=(0.5, 0.5))
    assert r["outline"] == "colour" and r["uncertain"]


def test_a_sam_error_never_blocks_the_estimate(monkeypatch):
    from ml import leaf_segment

    def broken(rgb, pt, lesion_like=None):
        raise RuntimeError("model file damaged")
    monkeypatch.setattr(leaf_segment, "outline", broken)
    r = severity.estimate(leaf_photo(), focus=(0.5, 0.5))
    assert r["outline"] == "colour" and r["leaf_found"]


def test_without_a_focus_point_sam_is_not_used(monkeypatch):
    from ml import leaf_segment
    monkeypatch.setattr(leaf_segment, "outline",
                        lambda rgb, pt, lesion_like=None: (_ for _ in ()).throw(AssertionError("called")))
    assert severity.estimate(leaf_photo())["outline"] == "colour"
