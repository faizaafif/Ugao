"""Datasets and image transforms."""
import csv
import json
import os

import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS_DIR = os.path.join(ROOT, "data", "splits")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_classes(splits_dir=SPLITS_DIR):
    with open(os.path.join(splits_dir, "classes.json"), encoding="utf-8") as fh:
        return json.load(fh)


class ManifestDataset(Dataset):
    """Images listed in a CSV manifest with columns path,label (paths relative to the project root)."""

    def __init__(self, manifest, transform):
        with open(manifest, newline="", encoding="utf-8") as fh:
            self.samples = [(os.path.join(ROOT, r["path"]), int(r["label"])) for r in csv.DictReader(fh)]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        return self.transform(Image.open(path).convert("RGB")), label

    def labels(self):
        return [label for _, label in self.samples]


def build_transforms(img_size, train):
    normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if not train:
        return T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), normalize])
    # Augmentation keeps most of the leaf in view (scale >= 0.6) so lesions are not cropped away,
    # and adds lighting, blur and viewpoint changes to help with field photos.
    return T.Compose([
        T.RandomResizedCrop(img_size, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(20),
        T.RandomApply([T.ColorJitter(0.3, 0.3, 0.3, 0.05)], p=0.8),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.2),
        T.RandomPerspective(0.2, p=0.2),
        T.ToTensor(),
        normalize,
    ])


def class_weights(labels, num_classes):
    """Inverse square-root frequency weights, normalised to mean 1, for the imbalanced classes."""
    counts = torch.bincount(torch.tensor(labels), minlength=num_classes).float().clamp(min=1)
    w = counts.rsqrt()
    return w * num_classes / w.sum()
