"""Heatmap: which parts of the leaf made the model choose a class.

Method: LayerCAM (Jiang et al., 2021), a refinement of Grad-CAM (Selvaraju et al., 2017).
Grad-CAM on the last block gave one or two large blobs, because that block sees a 320 px photo
as a 10 x 10 grid, so leaves with many small spots (Septoria, scab, bacterial spot) looked wrong.
LayerCAM weights every position by its own positive gradient instead of one average per feature
map, so separate spots show up as separate hot spots.

Since 2026-12-01 the map is:
- fused from two blocks, features[-4] (20 x 20) and features[-6] (40 x 40, finer detail);
- averaged over the photo, its mirror image and the photo upside down (each map flipped back).
On 86 diseased PlantVillage test photos (6 per class, app model) the heat on lesions, measured
with the OpenCV lesion mask, rose from 1.52x the leaf average (one block, photo only) to 1.87x.

Display: the colour is drawn only where the heat is (cold areas keep the photo as it is), and the
heat outside the leaf is faded, using the same leaf outline as the severity estimate.
"""
import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

LAYERS = (-4, -6)     # model.features blocks: 20 x 20 and 40 x 40 at 320 px
OUTSIDE_LEAF = 0.25   # how much of the heat is kept outside the leaf outline
NOISE = 0.12          # heat below this share of the maximum is shown as none
GAMMA = 0.6           # < 1 brightens weaker spots so they are not lost next to the strongest one
BOOST = 2.0           # opacity reaches ALPHA at 1 / BOOST of the maximum heat
ALPHA = 0.6           # strongest colour opacity


def layercam(model, x, class_index, layers=LAYERS):
    """Run the model on batch x with gradients. Returns (logits, {layer: cams}), cams a float32
    array (batch, h, w), each map scaled to 0-1. class_index is the class to explain, or a
    function that picks it from the first row of logits."""
    store = {}

    def make_hook(layer):
        def hook(_, __, out):
            store[layer] = out
            out.register_hook(lambda g: store.__setitem__(("grad", layer), g))
        return hook

    handles = [model.features[L].register_forward_hook(make_hook(L)) for L in layers]
    try:
        with torch.enable_grad():
            logits = model(x)
            if callable(class_index):
                class_index = class_index(logits[0].detach())
            model.zero_grad(set_to_none=True)
            logits[:, class_index].sum().backward()
    finally:
        for h in handles:
            h.remove()
        model.zero_grad(set_to_none=True)  # do not keep parameter gradients in memory
    cams = {}
    for L in layers:
        act, grad = store[L].detach().float(), store[("grad", L)].detach().float()   # (B, C, h, w)
        cam = torch.relu((torch.relu(grad) * act).sum(1))                           # LayerCAM
        peak = cam.flatten(1).max(1).values.clamp_min(1e-12)[:, None, None]
        cams[L] = (cam / peak).cpu().numpy()
    return logits.detach(), cams


def explain(model, image: Image.Image, transform, class_index, device="cpu") -> np.ndarray:
    """Heatmap (h, w) in 0-1 for one photo: LAYERS fused, averaged over photo / mirror / flip."""
    views = [image, ImageOps.mirror(image), ImageOps.flip(image)]
    x = torch.stack([transform(v) for v in views]).to(device)
    _, cams = layercam(model, x, class_index)
    fine = max(c.shape[1] for c in cams.values())
    total = np.zeros((fine, fine), np.float32)
    for c in cams.values():
        c = np.stack([c[0], c[1][:, ::-1], c[2][::-1, :]]).mean(0)    # undo the flips, average
        c = c / c.max() if c.max() > 0 else c
        total += cv2.resize(np.ascontiguousarray(c), (fine, fine), interpolation=cv2.INTER_CUBIC)
    total = total.clip(0)
    return total / total.max() if total.max() > 0 else total


def _leaf_weight(rgb):
    """1 on the leaf, OUTSIDE_LEAF elsewhere, with a soft edge. All ones if no clear leaf is found
    (for example a field photo with many leaves), so nothing is hidden by mistake."""
    from ml import severity  # local import: severity is only needed for display
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (320, round(320 * h / w)) if w >= h else (round(320 * w / h), 320),
                       interpolation=cv2.INTER_AREA)
    leaf = severity.leaf_mask(cv2.cvtColor(small, cv2.COLOR_RGB2HSV))
    share = leaf.mean()
    if not 0.05 <= share <= 0.95:
        return np.ones((h, w), np.float32)
    soft = cv2.GaussianBlur(cv2.dilate(leaf.astype(np.float32), np.ones((9, 9), np.uint8)), (21, 21), 0)
    soft = cv2.resize(soft, (w, h), interpolation=cv2.INTER_LINEAR)
    return OUTSIDE_LEAF + (1 - OUTSIDE_LEAF) * soft


def overlay(image: Image.Image, cam: np.ndarray) -> Image.Image:
    """Colour the heat (blue = weak, red = strong) over the photo at full size, only where there
    is heat. The model squashes the photo to a square, so resizing the map to the photo's own size
    undoes that squash."""
    rgb = np.asarray(image.convert("RGB"))
    h, w = rgb.shape[:2]
    heat = cv2.resize(cam.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    heat = heat * _leaf_weight(rgb)
    heat = heat / heat.max() if heat.max() > 0 else heat
    heat = ((heat - NOISE) / (1 - NOISE)).clip(0, 1) ** GAMMA   # drop faint speckle, then brighten real spots
    colour = cv2.cvtColor(cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    a = (ALPHA * np.clip(heat * BOOST, 0, 1))[..., None]       # transparent where there is no heat
    return Image.fromarray((rgb * (1 - a) + colour * a).astype(np.uint8))
