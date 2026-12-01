"""Drawing the side-by-side result and the comparison picture saved next to the measurements."""
from __future__ import annotations

import cv2
import numpy as np


_FONT = cv2.FONT_HERSHEY_SIMPLEX
_INK = (230, 230, 230)


def _text_width(text: str, scale: float) -> int:
    return cv2.getTextSize(text, _FONT, scale, 1)[0][0]


def _fit_scale(text: str, max_width: int, start: float = 0.6, floor: float = 0.35) -> float:
    """The largest font scale (down to ``floor``) at which ``text`` fits in ``max_width`` pixels."""
    scale = start
    while scale > floor and _text_width(text, scale) > max_width:
        scale -= 0.02
    return scale


def _footer_lines(footer: str, room: int) -> list:
    """The footer on one line if it fits (the font may shrink a little), otherwise on two."""
    items = footer.split(" | ")
    if _text_width(footer, _fit_scale(footer, room, 0.6, 0.45)) <= room or len(items) <= 2:
        return [footer]
    return [" | ".join(items[:2]), " | ".join(items[2:])]


def _draw_footer(canvas: np.ndarray, lines: list, top: int, room: int) -> None:
    for i, line in enumerate(lines):
        scale = _fit_scale(line, room, 0.6 if len(lines) == 1 else 0.55)
        x = max(6, (canvas.shape[1] - _text_width(line, scale)) // 2)
        cv2.putText(canvas, line, (x, top + 24 + i * 26), _FONT, scale, _INK, 1, cv2.LINE_AA)


def _put_tile(canvas: np.ndarray, tile: np.ndarray, x: int, y: int, width: int) -> None:
    """Pastes ``tile`` at (x, y), centred in a column ``width`` wide."""
    h, w = tile.shape[:2]
    canvas[y:y + h, x + (width - w) // 2:x + (width - w) // 2 + w] = tile


def build_report(original: np.ndarray, name: str, raw_crop: np.ndarray, lightness_crop: np.ndarray,
                 overlay_crop: np.ndarray, footer: str) -> np.ndarray:
    """The saved figure.  Left: the whole picture, headed by its file name.  Right, top to bottom: the colony
    region as photographed, the same region as lightness (the contrast-enhanced view the threshold works on,
    which shows the real shape of the colony), and the region with the segmentation overlay.  Numbers underneath."""
    head, gap, divider = 30, 6, 8
    h, w = raw_crop.shape[:2]
    col_w = max(w, 220)                                                  # room for the titles of a small crop
    col_h = 3 * (head + h) + 2 * gap
    oh, ow = original.shape[:2]
    scale = min((col_h - head) / oh, 1.0)                                # shrunk to fit, never enlarged
    shown = cv2.resize(original, (max(1, round(ow * scale)), max(1, round(oh * scale))), interpolation=cv2.INTER_AREA)
    left_w = max(shown.shape[1], 220)
    total_w = left_w + divider + col_w
    lines = _footer_lines(footer, total_w - 12)
    footer_h = 36 if len(lines) == 1 else 62
    canvas = np.full((col_h + footer_h, total_w, 3), 30, np.uint8)

    def title(text, x, y, width):                                        # centred over its picture
        scale = _fit_scale(text, width - 16)
        cv2.putText(canvas, text, (x + max(8, (width - _text_width(text, scale)) // 2), y + 21), _FONT, scale, _INK, 1,
                    cv2.LINE_AA)

    title(name, 0, 0, left_w)
    _put_tile(canvas, shown, 0, head, left_w)
    x = left_w + divider
    for i, (text, tile) in enumerate((("Fungus ROI", raw_crop), ("CLAHE", lightness_crop),
                                      ("Segmented fungus overlay", overlay_crop))):
        y = i * (head + h + gap)
        title(text, x, y, col_w)
        _put_tile(canvas, tile, x, y + head, col_w)
    _draw_footer(canvas, lines, col_h, total_w - 12)
    return canvas


def build_comparison(raw_crop: np.ndarray, overlay_crop: np.ndarray, footer: str) -> np.ndarray:
    """Side-by-side figure: the colony region and the same region with the overlay, numbers underneath.
    The text is made smaller, or split over two lines, so that it is never cut off at the edge."""
    header_h, divider = 36, 6
    h, w = raw_crop.shape[:2]
    total_w = w * 2 + divider
    room = total_w - 12
    lines = _footer_lines(footer, room)
    footer_h = 36 if len(lines) == 1 else 62
    canvas = np.full((h + header_h + footer_h, total_w, 3), 30, np.uint8)

    for text, x0, width in (("Fungus ROI", 0, w), ("Segmented fungus overlay", w + divider, w)):
        scale = _fit_scale(text, width - 16)
        cv2.putText(canvas, text, (x0 + 8, 24), _FONT, scale, _INK, 1, cv2.LINE_AA)
    _draw_footer(canvas, lines, header_h + h, room)
    canvas[header_h:header_h + h, :w] = raw_crop
    canvas[header_h:header_h + h, w + divider:] = overlay_crop
    return canvas
