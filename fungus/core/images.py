"""Finding and reading the images (RAW and plain files), shrunk to the working width."""
from __future__ import annotations

import os
import re

import cv2
import numpy as np


RAW_EXTS = {".cr3", ".cr2", ".crw", ".nef", ".arw", ".dng", ".raf", ".orf", ".rw2", ".pef"}
PLAIN_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
IMAGE_EXTS = RAW_EXTS | PLAIN_EXTS
WORKING_WIDTH = 1400          # images are shrunk to this width; every pixel number refers to it


# ----------------------------------------------------------------------------------------------- images
def natural_key(text: str):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", text)]


# when the same picture exists in several formats (IMG_0039.PNG, .JPG, .CR3) only the first of these is listed
PREFERENCE = [".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"] + sorted(RAW_EXTS)


def _rank(name: str) -> int:
    ext = os.path.splitext(name)[1].lower()
    return PREFERENCE.index(ext) if ext in PREFERENCE else len(PREFERENCE)


def list_images(folder: str, recursive: bool = True, one_per_name: bool = True) -> list[str]:
    """Image paths relative to ``folder`` (forward slashes), in natural order.
    With ``one_per_name`` a picture that exists in several formats in the same folder is listed once
    (PNG preferred over JPG, and both over RAW)."""
    found = _all_images(folder, recursive)
    if one_per_name:
        best = {}
        for rel in found:
            head, name = os.path.split(rel)
            key = (head.lower(), os.path.splitext(name)[0].lower())
            if key not in best or _rank(rel) < _rank(best[key]):
                best[key] = rel
        found = list(best.values())
    return sorted(found, key=natural_key)


def _all_images(folder: str, recursive: bool) -> list[str]:
    found = []
    if not folder or not os.path.isdir(folder):
        return found
    if recursive:
        for root, _dirs, files in os.walk(folder):
            for name in files:
                if os.path.splitext(name)[1].lower() in IMAGE_EXTS:
                    found.append(os.path.relpath(os.path.join(root, name), folder).replace(os.sep, "/"))
    else:
        for name in os.listdir(folder):
            if os.path.isfile(os.path.join(folder, name)) and os.path.splitext(name)[1].lower() in IMAGE_EXTS:
                found.append(name)
    return found


def load_image(path: str, fixed_exposure: bool = True, max_width: int = WORKING_WIDTH) -> np.ndarray:
    """BGR uint8 image, shrunk to ``max_width`` if wider."""
    ext = os.path.splitext(path)[1].lower()
    if ext in RAW_EXTS:
        try:
            import rawpy
        except ImportError as exc:                                         # pragma: no cover
            raise RuntimeError("Reading RAW files needs the rawpy package:  pip install rawpy") from exc
        with rawpy.imread(path) as raw:
            # half_size is plenty: the picture is shrunk to 1400 px anyway, and it loads 3-4x faster
            rgb = raw.postprocess(use_camera_wb=True, output_bps=8, half_size=True,
                                  no_auto_bright=bool(fixed_exposure))
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    else:
        data = np.fromfile(path, dtype=np.uint8)                            # also works for non-ASCII paths
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Cannot read the image: {path}")
    if image.shape[1] > max_width:
        scale = max_width / image.shape[1]
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image


def lightness(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
