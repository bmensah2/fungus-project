"""Finding the petri dishes in a picture: every round dish gets a number and is measured on its own.

The dishes are the same size (the calibrated dish) and do not touch each other, so each one is a separate round
blob.  The first method looks for those blobs (a dish is lighter or darker than the bench it stands on); when that
finds nothing it looks for circular rims instead.  A picture with no dish found is measured as a whole (one dish)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from fungus.core.calibration import DEFAULT_DISH_PX
from fungus.core.images import WORKING_WIDTH

RIM_RATIO = 1.10          # the outer edge of the plastic is this much wider than the inner diameter that is calibrated
REGION_MARGIN = 1.06      # the fungus is looked for inside the inner circle plus this margin (centre errors)
SIZE_LOW, SIZE_HIGH = 0.70, 1.55     # accepted blob size compared with the calibrated dish (equivalent diameter)
MAX_DISHES = 60


@dataclass(frozen=True)
class Dish:
    number: int
    cx: float
    cy: float
    outer: float          # radius of what was found (the outer edge of the plastic), px
    inner: float          # radius of the calibrated dish, px: the area that is measured
    cut: bool = False     # part of the dish is outside the picture (its circle was fitted to the rim that is visible)

    @property
    def center(self) -> tuple:
        return (self.cx, self.cy)


def expected_dish_px(cal, shape) -> float:
    """The inner diameter of one dish in this picture: the calibrated one, else the default scaled to its width."""
    if cal is not None and cal.applies_to(shape):
        return float(cal.dish_px)
    return DEFAULT_DISH_PX["base"] * shape[1] / WORKING_WIDTH


# ----------------------------------------------------------------------------------------------- finding
def find_dishes(image_bgr: np.ndarray, dish_px: float) -> list:
    """The dishes of a picture, numbered like text is read (top row first, left to right).  ``dish_px`` = the inner
    diameter of one dish in this picture.  [] when no round dish is found."""
    if image_bgr is None or dish_px <= 0:
        return []
    found = _blobs(image_bgr, dish_px) or _rims(image_bgr, dish_px)
    return _number(found, dish_px)


def _number(circles: list, dish_px: float) -> list:
    """[(cx, cy, outer, cut)] -> numbered Dish list in reading order (rows are found by the dish size)."""
    circles = sorted(circles, key=lambda c: c[1])[:MAX_DISHES]
    rows, row_h = [], dish_px * 0.5
    for c in circles:
        if rows and abs(c[1] - rows[-1][0][1]) <= row_h:
            rows[-1].append(c)
        else:
            rows.append([c])
    ordered = [c for row in rows for c in sorted(row, key=lambda c: c[0])]
    return [Dish(i, float(cx), float(cy), max(float(r), dish_px / 2.0), dish_px / 2.0, bool(cut))
            for i, (cx, cy, r, cut) in enumerate(ordered, 1)]


def _blobs(image: np.ndarray, dish_px: float) -> list:
    """Round blobs of the right size.  A dish is lighter (or darker) than the bench, but where exactly the line
    between them lies depends on the picture, so many grey levels are tried (both ways round, on a half-size copy to
    be quick) and every dish keeps the round shape that fits it best."""
    scale = 0.5 if image.shape[1] > 800 else 1.0
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1.0 else image
    px = dish_px * scale
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    k = max(3, int(px * 0.012) | 1)
    gray = cv2.GaussianBlur(gray, (k, k), 0)
    otsu, _b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    levels = sorted({int(otsu)} | {int(v) for v in np.percentile(gray, np.arange(8, 93, 7))})
    close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(px * 0.04) | 1),) * 2)
    candidates = []
    for level in levels:
        for mask in (np.where(gray > level, 255, 0).astype(np.uint8), np.where(gray <= level, 255, 0).astype(np.uint8)):
            mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close), cv2.MORPH_OPEN, close)
            candidates += _round_contours(mask, gray.shape, px)
    kept = []
    for score, cx, cy, r, cut in sorted(candidates, reverse=True):     # the best fitting first; one per dish
        if all(math.hypot(cx - k_[0], cy - k_[1]) >= 0.6 * px / 2.0 for k_ in kept):
            kept.append((cx, cy, r, cut))
    return [(cx / scale, cy / scale, r / scale, cut) for cx, cy, r, cut in kept]


def _round_contours(mask: np.ndarray, shape, dish_px: float) -> list:
    """[(score, cx, cy, radius, cut)] of the round blobs of about a dish's size in a 0/255 mask (a higher score is
    rounder and closer to the size of a dish with its rim).  A blob that touches the picture's edge is a dish that is cut
    off when a circle of the right size fits its visible rim (see _cut_circle)."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = shape[:2]
    out = []
    for c in contours:
        area = cv2.contourArea(c)
        perimeter = cv2.arcLength(c, True)
        if area < 50 or perimeter <= 0:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:         # touches the picture's edge
            fit = _cut_circle(c, shape, dish_px)
            if fit:
                out.append((*fit, True))
            continue
        diameter = 2.0 * math.sqrt(area / math.pi)
        if not SIZE_LOW * dish_px <= diameter <= SIZE_HIGH * dish_px:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(c)
        fill = area / (math.pi * r * r)
        circularity = 4.0 * math.pi * area / perimeter ** 2
        if fill < 0.82 or circularity < 0.80:
            continue                                                       # not round: a shadow, the bench, two dishes
        size_fit = abs(math.log(diameter / (dish_px * RIM_RATIO)))
        out.append((fill + circularity - 0.8 * size_fit, cx, cy, diameter / 2.0, False))
    return out


def _fit_circle(points: np.ndarray):
    """Least-squares circle through points (N x 2): (cx, cy, r, rms error), or None."""
    x, y = points[:, 0], points[:, 1]
    a = np.column_stack([x, y, np.ones(len(x))])
    b = x * x + y * y
    try:
        (c1, c2, c3), *_ = np.linalg.lstsq(a, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy = c1 / 2.0, c2 / 2.0
    r2 = c3 + cx * cx + cy * cy
    if r2 <= 0:
        return None
    r = math.sqrt(r2)
    return cx, cy, r, float(np.sqrt(np.mean((np.hypot(x - cx, y - cy) - r) ** 2)))


def _cut_circle(contour: np.ndarray, shape, dish_px: float):
    """A dish that runs off the picture: a circle fitted to the part of its outline that is not on the picture's edge,
    kept only when it has the size of a dish, the arc is long enough and the circle covers the blob.
    Returns (score, cx, cy, radius) or None."""
    h, w = shape[:2]
    pts = contour.reshape(-1, 2).astype(np.float64)
    inside = pts[(pts[:, 0] > 2) & (pts[:, 0] < w - 3) & (pts[:, 1] > 2) & (pts[:, 1] < h - 3)]
    if len(inside) < 40:
        return None
    fit = _fit_circle(inside)
    if fit is None:
        return None
    cx, cy, r, rms = fit
    for _ in range(2):                                                    # drop the points that do not lie on the rim
        keep = np.abs(np.hypot(inside[:, 0] - cx, inside[:, 1] - cy) - r) < max(3.0, 2.5 * rms)
        if keep.sum() < 40 or keep.all():
            break
        refit = _fit_circle(inside[keep])
        if refit is None:
            break
        (cx, cy, r, rms), inside = refit, inside[keep]
    expected = dish_px / 2.0 * RIM_RATIO
    if not 0.85 * dish_px / 2.0 <= r <= 1.2 * expected or rms > 0.02 * r:
        return None
    angles = np.sort(np.arctan2(inside[:, 1] - cy, inside[:, 0] - cx))
    gaps = np.diff(np.concatenate([angles, [angles[0] + 2 * np.pi]]))
    if 2 * np.pi - float(gaps.max()) < math.radians(100):                  # at least about a quarter of the rim is seen
        return None
    blob = np.zeros((h, w), np.uint8)
    cv2.drawContours(blob, [contour], -1, 1, thickness=cv2.FILLED)
    disc = np.zeros((h, w), np.uint8)
    cv2.circle(disc, (int(round(cx)), int(round(cy))), int(round(r)), 1, -1)
    union = np.count_nonzero(blob | disc)
    overlap = np.count_nonzero(blob & disc) / union if union else 0.0     # the circle must explain the whole blob
    if overlap < 0.85:
        return None
    return 1.0 + overlap - 0.8 * abs(math.log(r / expected)) - 0.5, cx, cy, r


def _rims(image: np.ndarray, dish_px: float) -> list:
    """Circular edges of the right size (Hough), each checked on how much of its rim really is an edge."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 2)
    r_in = dish_px / 2.0
    lo, hi = int(r_in * 0.85), int(r_in * RIM_RATIO * 1.2)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.5, minDist=max(10, r_in * 0.9), param1=110, param2=45,
                               minRadius=lo, maxRadius=hi)
    if circles is None:
        return []
    edges = cv2.Canny(gray, 40, 110)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8))
    h, w = gray.shape
    angles = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    scored = []
    for cx, cy, r in circles[0]:
        xs = np.round(cx + r * np.cos(angles)).astype(int)
        ys = np.round(cy + r * np.sin(angles)).astype(int)
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        if ok.mean() < 0.95:
            continue
        support = float(edges[ys[ok], xs[ok]].mean())
        if support >= 0.55:
            scored.append((support, float(cx), float(cy), float(r)))
    kept = []
    for _s, cx, cy, r in sorted(scored, reverse=True):                    # the best-supported first; no overlaps
        if all(math.hypot(cx - k[0], cy - k[1]) >= 0.9 * (r + k[2]) for k in kept):
            kept.append((cx, cy, r, False))
    return kept


# ----------------------------------------------------------------------------------------------- using them
def dish_region(shape, dish: Dish, margin: float = REGION_MARGIN) -> np.ndarray:
    """uint8 0/255 filled circle of the dish's inner area (a little wider), the same size as the picture."""
    region = np.zeros(shape[:2], np.uint8)
    cv2.circle(region, (int(round(dish.cx)), int(round(dish.cy))), int(math.ceil(dish.inner * margin)), 255, -1)
    return region
