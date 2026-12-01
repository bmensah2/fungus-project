"""The results panel (image name, areas, percentage) painted in IMAGE pixels, so the screen and the saved overlay
show the very same panel: it sits on the top left of the image, grows and shrinks with the zoom, and every label
shares one baseline with its value.  Sizes follow the image width (1400 px = 1)."""
from __future__ import annotations

from functools import lru_cache

from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen

from fungus.ui.theme import BORDER, DIM, TEXT

REFERENCE_WIDTH = 1400.0
LABEL_PX = 24            # label and value have (almost) the same size, so they read as one line
VALUE_PX = 25
PAD, GAP, MARGIN, ROW_GAP, RADIUS = 14, 18, 12, 8, 4
MAX_SHARE = 0.62         # the panel never takes more than this share of the image width
BACKGROUND = QColor(30, 30, 30, 215)
DISH_CIRCLE = QColor(30, 144, 255)          # the dashed circle on each dish (blue)


class BadgeLayout:
    """Where everything goes (in image pixels) for an image `width` px wide."""

    def __init__(self, width: int, rows: list, k: float | None = None, at: tuple | None = None):
        """``k`` = size factor (default: follows the image width); ``at`` = (x, y) of the panel's top left corner in
        the image (default: the corner, with a margin)."""
        self.k = k = (max(width, 1) / REFERENCE_WIDTH) if k is None else k
        self.rows = [(str(label), str(value)) for label, value in rows]
        self.label_font, self.value_font = QFont(), QFont()
        self.label_font.setPixelSize(max(8, round(LABEL_PX * k)))
        self.value_font.setPixelSize(max(8, round(VALUE_PX * k)))
        self.value_font.setBold(True)
        label_fm, value_fm = QFontMetrics(self.label_font), QFontMetrics(self.value_font)
        self.pad, self.gap, self.margin = round(PAD * k), round(GAP * k), round(MARGIN * k)
        self.label_w = max((label_fm.horizontalAdvance(label) for label, _v in self.rows), default=0)
        room = max(int(width * MAX_SHARE) - 2 * self.pad - self.label_w - self.gap, 20)    # a long name is shortened
        self.values = [value_fm.elidedText(value, Qt.ElideMiddle, room) for _l, value in self.rows]
        value_w = max((value_fm.horizontalAdvance(v) for v in self.values), default=0)
        self.row_h = value_fm.height() + round(ROW_GAP * k)
        self.ascent = value_fm.ascent()
        self.text_pad = (self.row_h - value_fm.height()) / 2
        x, y = at if at is not None else (self.margin, self.margin)
        self.box = QRectF(x, y, 2 * self.pad + self.label_w + self.gap + value_w,
                          2 * self.pad + self.row_h * len(self.rows))

    def baseline(self, i: int) -> float:
        return self.box.top() + self.pad + i * self.row_h + self.text_pad + self.ascent


def fit_scale(rows: list, target_width: float) -> float:
    """The size factor that makes the panel of these rows ``target_width`` px wide."""
    natural = BadgeLayout(REFERENCE_WIDTH, rows, k=1.0).box.width()
    return max(target_width, 1.0) / natural if natural else 1.0


@lru_cache(maxsize=256)
def _cached_layout(width: int, rows: tuple, k, at) -> "BadgeLayout":
    return BadgeLayout(width, list(rows), k, at)


def layout_for(width: int, rows: list, k: float | None = None, at: tuple | None = None) -> "BadgeLayout":
    """BadgeLayout, remembered: the screen paints the panels again at every zoom or pan step, the numbers stay the same."""
    return _cached_layout(int(width), tuple((str(a), str(b)) for a, b in rows), k, tuple(at) if at is not None else None)


def common_scale(panels: list, outer: float) -> float:
    """One size factor for all the panels of a picture, so their text is equally big: the widest panel is about 0.6 of a
    dish wide (``outer`` = the radius of the smallest dish)."""
    return fit_scale_for_widest(panels, 1.25 * outer)


def fit_scale_for_widest(panels: list, target_width: float) -> float:
    widest = max((BadgeLayout(REFERENCE_WIDTH, rows, k=1.0).box.width() for rows in panels), default=0.0)
    return max(target_width, 1.0) / widest if widest else 1.0


def dish_panel_at(width: int, height: int, rows: list, cx: float, cy: float, outer: float, k: float) -> tuple:
    """(x, y) of the panel that belongs to a dish: always on the top left of the square around the dish (the same
    place on every dish), moved only as far as needed to stay inside the picture."""
    box = BadgeLayout(width, rows, k=k, at=(0, 0)).box
    x = min(max(cx - outer, 0.0), max(width - box.width(), 0.0))
    y = min(max(cy - outer, 0.0), max(height - box.height(), 0.0))
    return x, y


def paint_dish(painter: QPainter, number: int, cx: float, cy: float, radius: float) -> None:
    """A dashed circle on a dish and its number in a tag at the bottom of the dish (image pixels)."""
    painter.save()
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(QPen(DISH_CIRCLE, 2.5, Qt.DashLine))
    painter.setBrush(Qt.NoBrush)
    painter.drawEllipse(QPointF(cx, cy), radius, radius)
    font = painter.font()
    font.setPixelSize(max(12, int(radius * 0.16)))
    font.setBold(True)
    painter.setFont(font)
    tag = QRectF(cx - radius * 0.12, cy + radius * 0.74, radius * 0.24, radius * 0.2)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(30, 30, 30, 200))
    painter.drawRoundedRect(tag, 4, 4)
    painter.setPen(QColor(235, 235, 235))
    painter.drawText(tag, Qt.AlignCenter, str(number))
    painter.restore()


def paint_badge(painter: QPainter, width: int, rows: list, k: float | None = None, at: tuple | None = None) -> QRectF:
    """Paint the panel with `painter` in image pixels (origin = image top left); returns its rectangle."""
    lay = layout_for(width, rows, k, at)
    painter.save()
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setRenderHint(QPainter.TextAntialiasing)
    painter.setPen(QPen(QColor(BORDER), max(1.0, lay.k)))
    painter.setBrush(BACKGROUND)
    painter.drawRoundedRect(lay.box, RADIUS * lay.k, RADIUS * lay.k)
    x_label = lay.box.left() + lay.pad
    x_value = x_label + lay.label_w + lay.gap
    for i, ((label, _v), value) in enumerate(zip(lay.rows, lay.values)):
        y = lay.baseline(i)                                          # the same baseline for the label and its value
        painter.setFont(lay.label_font)
        painter.setPen(QColor(DIM))
        painter.drawText(QPointF(x_label, y), label)
        painter.setFont(lay.value_font)
        painter.setPen(QColor(TEXT))
        painter.drawText(QPointF(x_value, y), value)
    painter.restore()
    return lay.box
