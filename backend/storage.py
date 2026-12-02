"""Local file storage for photos, heatmaps and severity overlays (replaces Supabase Storage).

Files live in data/media/detections/<folder>/ where <folder> is a random id, and are shown by
the app. Photos are re-encoded as JPEG, which also removes EXIF metadata such as
GPS position.
"""
import io
import os
import shutil
import uuid

from PIL import Image

from backend import config

MAX_SIDE = 1600  # stored photos are scaled down to this longest side


def new_folder():
    return f"detections/{uuid.uuid4().hex}"


def save_image(img: Image.Image, folder, name, max_side=MAX_SIDE):
    """Save a PIL image as JPEG and return its path relative to the media folder."""
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    rel = f"{folder}/{name}.jpg"
    path = os.path.join(config.media_dir(), *rel.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path, format="JPEG", quality=88)
    return rel


def path_of(rel):
    full = os.path.realpath(os.path.join(config.media_dir(), *rel.split("/")))
    if not full.startswith(os.path.realpath(config.media_dir()) + os.sep):
        raise ValueError("Invalid media path")
    return full


def read_bytes(rel):
    with open(path_of(rel), "rb") as fh:
        return fh.read()


def delete_folder(rel_file):
    """Delete the folder that holds a detection's images."""
    folder = os.path.dirname(path_of(rel_file))
    if os.path.basename(os.path.dirname(folder)) == "detections":
        shutil.rmtree(folder, ignore_errors=True)


def to_jpeg_bytes(img: Image.Image, max_side=900):
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()
