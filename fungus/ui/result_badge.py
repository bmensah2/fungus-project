"""draw_badge: the results panel(s) burned into the overlay image that is saved (the screen paints them with the
same code, see fungus.ui.badge)."""
from __future__ import annotations

import cv2
import numpy as np
from PyQt5.QtGui import QImage, QPainter

from fungus.ui.badge import paint_badge, paint_dish
from fungus.ui.image_view import to_qimage


def draw_badges(image_bgr: np.ndarray, panels: list, dishes: list = ()) -> np.ndarray:
    """A copy of the BGR image with panels drawn on it.  panels = [(rows, k, at), ...] with rows = [(label, value)],
    k = size factor (None = follows the image width) and at = (x, y) of the top left corner (None = the picture's).
    dishes = [(number, cx, cy, radius)]: a dashed circle and the number on each dish (as on the screen)."""
    h, w = image_bgr.shape[:2]
    canvas = to_qimage(image_bgr).convertToFormat(QImage.Format_RGB888)
    painter = QPainter(canvas)
    for number, cx, cy, radius in dishes:
        paint_dish(painter, number, cx, cy, radius)
    for rows, k, at in panels:
        paint_badge(painter, w, rows, k, at)
    painter.end()
    ptr = canvas.constBits().asarray(canvas.bytesPerLine() * h)
    rgb = np.frombuffer(ptr, np.uint8).reshape(h, canvas.bytesPerLine())[:, :3 * w].reshape(h, w, 3)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def draw_badge(image_bgr: np.ndarray, rows: list) -> np.ndarray:
    """The one panel on the top left corner of the picture.  rows = [(label, value), ...]."""
    return draw_badges(image_bgr, [(rows, None, None)])
