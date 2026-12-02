"""EfficientNet-B4 classifier (ImageNet-pretrained backbone, new 21-class head)."""
import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B4_Weights, efficientnet_b4

ARCH = "efficientnet_b4"
DEFAULT_IMG_SIZE = 380  # EfficientNet-B4's native input resolution


def build_model(num_classes, pretrained=True, dropout=0.4):
    model = efficientnet_b4(weights=EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(dropout, inplace=True), nn.Linear(in_features, num_classes))
    return model


def save_checkpoint(path, model, classes, img_size, extra=None):
    torch.save({"arch": ARCH, "model": model.state_dict(), "classes": classes,
                "img_size": img_size, **(extra or {})}, path)


def load_model(path, device="cpu"):
    """Load a trained checkpoint. Returns (model in eval mode, checkpoint metadata)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    meta = {k: v for k, v in ckpt.items() if k not in ("model", "optimizer", "scaler", "scheduler")}
    return model, meta
