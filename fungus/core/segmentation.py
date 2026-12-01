"""Finding the colony in an image: the settings (Params), the selection, enhancing, thresholding and the overlay."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import cv2
import numpy as np


# overlay colours, BGR
OVERLAY_COLORS = {"Green": (0, 255, 0), "Cyan": (255, 255, 0), "Magenta": (255, 0, 255), "Yellow": (0, 255, 255)}


# ----------------------------------------------------------------------------------------------- parameters
@dataclass
class Params:
    clahe: int = 100        # "CLAHE Contrast" slider, clip limit = value / 10
    l_thresh: int = 172
    blur: int = 1
    morph: int = 3
    opacity: int = 20       # overlay fill, %
    color: str = "Green"
    outline_only: bool = False
    fixed_exposure: bool = True

    def clip_limit(self) -> float:
        return max(0.1, self.clahe / 10.0)

    def blur_size(self) -> int:
        size = max(1, int(self.blur))
        return size + 1 if size % 2 == 0 else size

    def morph_size(self) -> int:
        return max(1, int(self.morph))


DEFAULTS = Params()


# ----------------------------------------------------------------------------------------------- selection
@dataclass
class Selection:
    """A region drawn by the user, in image pixels.
    circle: [cx, cy, r]   rectangle: [x1, y1, x2, y2]   polygon / freehand: [x0, y0, x1, y1, ...]"""
    tool: str
    data: list = field(default_factory=list)

    def is_valid(self) -> bool:
        if self.tool == "circle":
            return len(self.data) == 3 and self.data[2] >= 3
        if self.tool == "rectangle":
            return len(self.data) == 4 and abs(self.data[2] - self.data[0]) >= 3 \
                and abs(self.data[3] - self.data[1]) >= 3
        if self.tool in ("polygon", "freehand"):
            return len(self.data) >= 6 and len(self.data) % 2 == 0
        return False

    def to_json(self) -> str:
        return json.dumps({"tool": self.tool, "data": [round(float(v), 1) for v in self.data]})

    @staticmethod
    def from_json(text: str) -> "Selection":
        raw = json.loads(text)
        return Selection(raw["tool"], list(raw["data"]))


def region_mask(sel: Selection, shape) -> np.ndarray:
    """255 inside the selection, same height/width as the image."""
    h, w = shape[:2]
    mask = np.zeros((h, w), np.uint8)
    d = sel.data
    if sel.tool == "circle":
        cv2.circle(mask, (int(round(d[0])), int(round(d[1]))), int(round(d[2])), 255, -1)
    elif sel.tool == "rectangle":
        x1, x2 = sorted((int(round(d[0])), int(round(d[2]))))
        y1, y2 = sorted((int(round(d[1])), int(round(d[3]))))
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
    else:
        pts = np.round(np.array(d, np.float32).reshape(-1, 2)).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)
    return mask


# ----------------------------------------------------------------------------------------------- segmentation
def enhance(l_channel: np.ndarray, params: Params) -> np.ndarray:
    """CLAHE on the whole lightness channel (never on a crop), then blur."""
    clahe = cv2.createCLAHE(clipLimit=params.clip_limit(), tileGridSize=(8, 8))
    return cv2.GaussianBlur(clahe.apply(l_channel), (params.blur_size(),) * 2, 0)


def segment(enhanced: np.ndarray, region: np.ndarray, params: Params):
    """Returns (colony mask, clipped).  ``clipped`` is True when the colony reaches the edge of the selection,
    which means the selection is probably too small and the area is under-estimated."""
    _, mask = cv2.threshold(enhanced, params.l_thresh, 255, cv2.THRESH_BINARY)
    mask = cv2.bitwise_and(mask, region)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (params.morph_size(),) * 2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    clean = clean_mask(mask)
    return clean, touches_border(clean, region)


def clean_mask(mask: np.ndarray) -> np.ndarray:
    """Keeps the largest connected blob (one colony per dish) and fills its holes, such as the dark plug."""
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean = np.zeros_like(mask)
    if n_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        clean[labels == largest] = 255
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(clean, contours, -1, 255, thickness=cv2.FILLED)
    return clean


def touches_border(clean: np.ndarray, region: np.ndarray) -> bool:
    """Does the colony touch the border of the selection?  (a 1-px ring just inside the region)"""
    inner = cv2.erode(region, np.ones((3, 3), np.uint8))
    ring = cv2.bitwise_and(region, cv2.bitwise_not(inner))
    return bool(np.count_nonzero(cv2.bitwise_and(clean, ring)) > 0)


def region_box(region: np.ndarray):
    """[x1, y1, x2, y2] around a selection's region (the box prompt for SAM), or None if it is empty."""
    ys, xs = np.nonzero(region)
    if xs.size == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


# ----------------------------------------------------------------------------------------------- overlay
def overlay_layer(mask: np.ndarray, params: Params) -> np.ndarray:
    """BGRA picture: the coloured fill (translucent) and a crisp red outline."""
    layer = np.zeros(mask.shape[:2] + (4,), np.uint8)
    alpha = 0 if params.outline_only else int(round(params.opacity * 2.55))
    if alpha > 0:
        layer[mask > 0] = (*OVERLAY_COLORS.get(params.color, (0, 255, 0)), alpha)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(layer, contours, -1, (0, 0, 255, 255), 1)
    return layer


def composite(image_bgr: np.ndarray, layer_bgra: np.ndarray) -> np.ndarray:
    a = layer_bgra[:, :, 3:4].astype(np.float32) / 255.0
    out = image_bgr.astype(np.float32) * (1.0 - a) + layer_bgra[:, :, :3].astype(np.float32) * a
    return out.astype(np.uint8)


def mask_bbox(mask: np.ndarray, pad: int = 15):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0, 0, mask.shape[1], mask.shape[0]
    h, w = mask.shape[:2]
    return (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
            min(w, int(xs.max()) + 1 + pad), min(h, int(ys.max()) + 1 + pad))
