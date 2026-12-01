"""ImageView: the image with zoom, pan and the selection / dish-circle tools."""
from __future__ import annotations

import math

import cv2
import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QCursor, QImage, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import QSizePolicy, QWidget

from fungus import core
from fungus.ui.badge import layout_for, paint_badge, paint_dish
from fungus.ui.theme import BG, DIM


def to_qimage(arr: np.ndarray) -> QImage:
    arr = np.ascontiguousarray(arr)
    h, w = arr.shape[:2]
    if arr.ndim == 2:
        return QImage(arr.data, w, h, w, QImage.Format_Grayscale8).copy()
    if arr.shape[2] == 4:                                                # BGRA == ARGB32 on little-endian
        return QImage(arr.data, w, h, 4 * w, QImage.Format_ARGB32).copy()
    rgb = np.ascontiguousarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


# =================================================================================================== picture
class ImageView(QWidget):
    """Shows the picture, lets the user draw a selection, zoom (wheel) and pan (middle button or Ctrl+drag)."""
    shapeFinished = pyqtSignal(object)      # core.Selection
    cancelled = pyqtSignal()                # Esc
    confirmed = pyqtSignal()                # Enter (when it does not close a polygon)
    message = pyqtSignal(str)
    ringEdited = pyqtSignal(float, float, float)     # centre x, y and radius of the dish circle after it was resized
    ringValueRequested = pyqtSignal(float)           # right-click on the dish circle: its current diameter (px)
    pointAdded = pyqtSignal(float, float, int)       # SAM: a click (picture pixels) and its label, 1 = fungus, 0 = not
    undoPoint = pyqtSignal()                         # SAM: Backspace

    GROW_KEYS = (Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Up, Qt.Key_Right)
    SHRINK_KEYS = (Qt.Key_Minus, Qt.Key_Underscore, Qt.Key_Down, Qt.Key_Left)
    RING_GRAB = 9                                    # how close to the circle's edge (screen px) a click grabs it

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(360, 260)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._base = None
        self._layer = None
        self._size = (0, 0)
        self._placeholder = ""
        self._tool = "rectangle"
        self._selection = None
        self._candidate = None              # the dish circle waiting for Accept
        self._dish = None                   # (cx, cy, r) reference circle of the saved calibration
        self._dish_visible = False          # hidden unless the user asks to check the dish size
        self._dish_off = QPointF(0, 0)      # how far the ring was dragged (image pixels); never saved
        self._dish_drag = False
        self._dish_last = None
        self._cursor_shape = None
        self._sam_on = False                # clicks become SAM points
        self._points = []                   # [(x, y, label)] drawn on the picture
        self._badge = None                  # [(rows, k, at)]: results panels painted on the picture (see fungus.ui.badge)
        self._dishes = []                   # [(number, cx, cy, radius)] numbered circles of the dishes found
        self._press_pos = None
        self._ring_drag = False             # the circle's edge is being dragged
        self._ring_move = False             # Shift+drag: the circle itself is being moved
        self._ring_key = False              # D is held: the circle follows the mouse
        self._ring_changed = False
        self._repeats = 0                   # auto-repeat count of a held +/- key (the longer held, the faster)
        self._zoom = 1.0
        self._pan = QPointF(0, 0)
        self._start = None
        self._cur = None
        self._pts = []
        self._drawing = False
        self._panning = False
        self._pan_last = None

    # ---- content
    def set_picture(self, arr, reset: bool = True):
        if arr is None:
            self._base, self._size = None, (0, 0)
        else:
            self._base = to_qimage(arr)
            self._size = (arr.shape[1], arr.shape[0])
        if reset:
            self.fit()
            self.cancel_drawing()
        self._update_cursor()
        self.update()

    def _normal_cursor(self):
        if self._base is None:
            return Qt.ArrowCursor
        if self._panning:
            return Qt.ClosedHandCursor
        if self._ring_key:
            return Qt.SizeFDiagCursor
        if self._tool == "pan":
            return Qt.OpenHandCursor
        return Qt.SizeAllCursor if self._dish_visible else Qt.CrossCursor

    def _update_cursor(self):
        """Cross-hair over the picture for drawing; a move cursor while the dish ring is dragged; a hand to pan."""
        self._use_cursor(self._normal_cursor())

    def _use_cursor(self, shape):
        if shape != self._cursor_shape:                      # only when it really changes
            self._cursor_shape = shape
            self.setCursor(shape)

    def set_placeholder(self, text: str):
        self._placeholder = text
        self.update()

    def set_layer(self, bgra):
        self._layer = None if bgra is None else to_qimage(bgra)
        self.update()

    def set_badge(self, rows):
        """The results panel on the picture itself (top left, scaled with the zoom); None hides it."""
        self.set_badges([(rows, None, None)] if rows else None)

    def set_badges(self, panels):
        """Several panels on the picture: [(rows, k, at)] (k = size factor, at = (x, y) in picture pixels, either may be
        None for the picture's own size / top left corner).  None or [] hides them."""
        self._badge = list(panels) if panels else None
        self.update()

    def set_dishes(self, dishes):
        """A thin circle and the dish number on each dish found: [(number, cx, cy, radius)]."""
        self._dishes = list(dishes or [])
        self.update()

    def badge_rects(self) -> list:
        """The panels' rectangles in widget pixels (empty when none is shown)."""
        if not self._badge or self._base is None:
            return []
        s, o = self._scale(), self._origin()
        out = []
        for rows, k, at in self._badge:
            box = layout_for(self._size[0], rows, k, at).box
            out.append(QRectF(o.x() + box.x() * s, o.y() + box.y() * s, box.width() * s, box.height() * s))
        return out

    def badge_rect(self):
        """The first panel's rectangle in widget pixels (None when it is not shown)."""
        rects = self.badge_rects()
        return rects[0] if rects else None

    def set_selection(self, sel):
        self._selection = sel
        self.update()

    def set_sam(self, on: bool):
        self._sam_on = bool(on)

    def set_points(self, points: list):
        self._points = list(points)
        self.update()

    def set_candidate(self, sel):
        self._candidate = sel
        self.update()

    def set_dish(self, dish):
        self._dish = dish
        self._dish_off = QPointF(0, 0)
        if dish is None:
            self.set_dish_visible(False)
        self.update()

    def set_dish_visible(self, on: bool):
        """Show the calibration ring (drag it over the dish to compare sizes) or hide it."""
        self._dish_visible = bool(on) and self._dish is not None
        self._dish_off = QPointF(0, 0)
        self._dish_drag = False
        if self._dish_visible:
            self.cancel_drawing()
        self._update_cursor()
        self.update()

    def set_tool(self, tool: str):
        self.cancel_drawing()
        self._tool = tool
        self._update_cursor()

    def fit(self):
        self._zoom = 1.0
        self._pan = QPointF(0, 0)
        self.update()

    def cancel_drawing(self):
        self._start = self._cur = None
        self._pts = []
        self._drawing = False
        self.update()

    # ---- the dish circle: resized by dragging its edge, holding D, holding +/-, or typing a value
    def _ring(self):
        """(cx, cy, r) of the circle that can be resized: the one waiting for Accept, else the visible check ring."""
        if self._candidate is not None:
            cx, cy, r = self._candidate.data
            return cx, cy, r
        if self._dish is not None and self._dish_visible:
            cx, cy, r = self._dish
            return cx + self._dish_off.x(), cy + self._dish_off.y(), r
        return None

    def _ring_distance(self, pos: QPointF):
        """(distance from the circle's centre, circle radius), both in screen pixels, or None."""
        ring = self._ring()
        if ring is None:
            return None
        c, s = self.to_widget(QPointF(ring[0], ring[1])), self._scale()
        return math.hypot(pos.x() - c.x(), pos.y() - c.y()), ring[2] * s

    def _on_ring_edge(self, pos: QPointF) -> bool:
        found = self._ring_distance(pos)
        return found is not None and abs(found[0] - found[1]) <= self.RING_GRAB

    def _in_ring(self, pos: QPointF) -> bool:
        found = self._ring_distance(pos)
        return found is not None and found[0] <= found[1] + self.RING_GRAB

    def _set_ring_radius(self, r: float):
        r = min(max(r, 5.0), 20000.0)
        if self._candidate is not None:
            d = self._candidate.data
            self._candidate = core.Selection("circle", [d[0], d[1], r])
        elif self._dish is not None:
            self._dish = (self._dish[0], self._dish[1], r)
        else:
            return
        self._ring_changed = True
        self.update()

    def _follow_mouse(self, pos: QPointF):
        """The radius becomes the distance from the circle's centre to the mouse."""
        ring = self._ring()
        if ring is not None:
            q = self.to_image(pos)
            self._set_ring_radius(math.hypot(q.x() - ring[0], q.y() - ring[1]))

    def _commit_ring(self):
        """Tells the window the circle has its final size (only if it was changed)."""
        if self._ring_changed and self._ring() is not None:
            self._ring_changed = False
            cx, cy, r = self._ring()
            self.ringEdited.emit(cx, cy, r)
        self._ring_changed = False

    def _shift_ring(self, dx: float, dy: float):
        """Moves the circle.  A circle waiting for Accept really moves; the check ring only slides (never saved)."""
        if self._candidate is not None:
            d = self._candidate.data
            self._candidate = core.Selection("circle", [d[0] + dx, d[1] + dy, d[2]])
            self._ring_changed = True
        elif self._dish is not None and self._dish_visible:
            self._dish_off += QPointF(dx, dy)
        self.update()

    def set_ring_diameter(self, diameter: float):
        """A typed value (right-click on the circle)."""
        if self._ring() is not None and diameter > 0:
            self._set_ring_radius(diameter / 2.0)
            self._commit_ring()

    # ---- geometry
    def _scale(self) -> float:
        w, h = self._size
        if not w or not h:
            return 1.0
        return min(self.width() / w, self.height() / h) * self._zoom

    def _origin(self) -> QPointF:
        w, h = self._size
        s = self._scale()
        return QPointF((self.width() - w * s) / 2 + self._pan.x(), (self.height() - h * s) / 2 + self._pan.y())

    def to_image(self, p: QPointF) -> QPointF:
        s, o = self._scale(), self._origin()
        return QPointF((p.x() - o.x()) / s, (p.y() - o.y()) / s)

    def to_widget(self, q: QPointF) -> QPointF:
        s, o = self._scale(), self._origin()
        return QPointF(q.x() * s + o.x(), q.y() * s + o.y())

    def _clamped(self, p: QPointF) -> QPointF:
        w, h = self._size
        return QPointF(min(max(p.x(), 0.0), w - 1.0), min(max(p.y(), 0.0), h - 1.0))

    # ---- painting
    def paintEvent(self, _event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(BG))
        if self._base is None:
            p.setPen(QColor(DIM))
            p.drawText(self.rect(), Qt.AlignCenter,
                       self._placeholder or "Choose a Parent folder, then select an image in the list")
            return
        s, o = self._scale(), self._origin()
        p.setRenderHint(QPainter.SmoothPixmapTransform, s < 1.0)
        p.save()
        p.translate(o)
        p.scale(s, s)
        p.drawImage(0, 0, self._base)
        if self._layer is not None:
            p.drawImage(0, 0, self._layer)
        for number, cx, cy, radius in self._dishes:                      # the dishes found, numbered
            paint_dish(p, number, cx, cy, radius)
        for rows, k, at in self._badge or []:
            paint_badge(p, self._size[0], rows, k, at)
        p.restore()
        p.setRenderHint(QPainter.Antialiasing, True)

        if self._dish is not None and self._dish_visible:                # the calibrated dish size, draggable
            cx, cy, r = self._dish
            p.setPen(QPen(QColor(0, 220, 255), 2, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(self.to_widget(QPointF(cx + self._dish_off.x(), cy + self._dish_off.y())), r * s, r * s)

        if self._selection is not None:
            self._draw_shape(p, self._selection.tool, self._selection.data, QPen(QColor(255, 215, 0), 2, Qt.DashLine))
        if self._candidate is not None:
            self._draw_shape(p, "circle", self._candidate.data, QPen(QColor(0, 220, 255), 2, Qt.SolidLine))
            c = self.to_widget(QPointF(self._candidate.data[0], self._candidate.data[1]))
            p.setBrush(QColor(255, 60, 60))
            p.drawEllipse(c, 3, 3)
        for x, y, label in self._points:                                 # SAM clicks: green = fungus, red = not
            c = self.to_widget(QPointF(x, y))
            p.setPen(QPen(QColor(255, 255, 255), 2))
            p.setBrush(QColor(60, 200, 90) if label else QColor(235, 70, 70))
            p.drawEllipse(c, 6, 6)
            if not label:
                p.drawLine(QPointF(c.x() - 3, c.y()), QPointF(c.x() + 3, c.y()))
        if self._drawing or (self._tool == "polygon" and self._pts):
            self._draw_in_progress(p)

    def _draw_shape(self, p: QPainter, tool: str, d: list, pen: QPen):
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        s = self._scale()
        if tool == "circle":
            p.drawEllipse(self.to_widget(QPointF(d[0], d[1])), d[2] * s, d[2] * s)
        elif tool == "rectangle":
            p.drawRect(QRectF(self.to_widget(QPointF(d[0], d[1])), self.to_widget(QPointF(d[2], d[3]))).normalized())
        else:
            p.drawPolygon(QPolygonF([self.to_widget(QPointF(d[i], d[i + 1])) for i in range(0, len(d), 2)]))

    def _draw_in_progress(self, p: QPainter):
        pen = QPen(QColor(255, 255, 255), 2, Qt.SolidLine)
        if self._tool == "circle" and self._start is not None and self._cur is not None:
            r = math.hypot(self._cur.x() - self._start.x(), self._cur.y() - self._start.y())
            self._draw_shape(p, "circle", [self._start.x(), self._start.y(), r], pen)
            p.setBrush(QColor(255, 60, 60))
            p.drawEllipse(self.to_widget(self._start), 3, 3)
        elif self._tool == "rectangle" and self._start is not None and self._cur is not None:
            self._draw_shape(p, "rectangle", [self._start.x(), self._start.y(), self._cur.x(), self._cur.y()], pen)
        elif self._tool in ("freehand", "polygon") and self._pts:
            pts = [self.to_widget(q) for q in self._pts]
            if self._tool == "polygon" and self._cur is not None:
                pts.append(self.to_widget(self._cur))
            p.setPen(pen)
            p.drawPolyline(QPolygonF(pts))
            if self._tool == "polygon":
                p.setBrush(QColor(255, 215, 0))
                for i, q in enumerate(self._pts):
                    p.drawEllipse(self.to_widget(q), 5 if i == 0 else 3, 5 if i == 0 else 3)

    # ---- mouse
    def mousePressEvent(self, e):
        if self._base is None:
            return
        self.setFocus()
        if e.button() == Qt.MiddleButton or (e.button() == Qt.LeftButton and e.modifiers() & Qt.ControlModifier):
            self._panning, self._pan_last = True, QPointF(e.pos())
            self._update_cursor()
            return
        if e.button() == Qt.RightButton:                                 # right-click on the circle: type its size
            if self._in_ring(QPointF(e.pos())):
                self.ringValueRequested.emit(2.0 * self._ring()[2])
            elif self._sam_on:                                           # SAM: right-click = "not fungus here"
                q = self._clamped(self.to_image(QPointF(e.pos())))
                self.pointAdded.emit(q.x(), q.y(), 0)
            return
        if e.button() != Qt.LeftButton:
            return
        if self._ring_key:                                               # D is held: this click sets the size
            self._ring_key = False
            self._commit_ring()
            self._update_cursor()
            return
        if self._on_ring_edge(QPointF(e.pos())):                         # grab the circle's edge and drag
            self._ring_drag, self._ring_changed = True, False
            return
        if e.modifiers() & Qt.ShiftModifier and self._in_ring(QPointF(e.pos())):   # Shift+drag moves the circle
            self._ring_move, self._ring_changed = True, False
            self._dish_last = self.to_image(QPointF(e.pos()))
            return
        if self._tool == "pan":                                          # the Pan tool: drag moves the picture
            self._panning, self._pan_last = True, QPointF(e.pos())
            self._update_cursor()
            return
        if self._dish_visible:                                           # check mode: dragging moves the ring
            self._dish_drag, self._dish_last = True, self.to_image(QPointF(e.pos()))
            return
        pos = self._clamped(self.to_image(QPointF(e.pos())))
        self._press_pos = QPointF(e.pos())
        if self._tool == "polygon":
            if len(self._pts) >= 3:
                first = self.to_widget(self._pts[0])
                if math.hypot(first.x() - e.pos().x(), first.y() - e.pos().y()) <= 10:
                    self._close_polygon()
                    return
            self._pts.append(pos)
            self._cur = pos
            self._drawing = True
            self.update()
            return
        self._start = self._cur = pos
        self._drawing = True
        self._pts = [pos] if self._tool == "freehand" else []
        self.update()

    def mouseMoveEvent(self, e):
        if self._panning:
            now = QPointF(e.pos())
            self._pan += now - self._pan_last
            self._pan_last = now
            self.update()
            return
        if self._ring_drag or self._ring_key:
            self._follow_mouse(QPointF(e.pos()))
            return
        if self._ring_move:
            now = self.to_image(QPointF(e.pos()))
            self._shift_ring(now.x() - self._dish_last.x(), now.y() - self._dish_last.y())
            self._dish_last = now
            return
        if self._dish_drag:
            now = self.to_image(QPointF(e.pos()))
            self._dish_off += now - self._dish_last
            self._dish_last = now
            self.update()
            return
        if self._base is None:
            return
        if not self._drawing:
            if not self._panning:                                        # hint that the circle's edge can be grabbed
                self._use_cursor(Qt.SizeFDiagCursor if self._on_ring_edge(QPointF(e.pos())) else self._normal_cursor())
            return
        pos = self._clamped(self.to_image(QPointF(e.pos())))
        self._cur = pos
        if self._tool == "freehand":
            last = self.to_widget(self._pts[-1])
            if math.hypot(last.x() - e.pos().x(), last.y() - e.pos().y()) >= 3:
                self._pts.append(pos)
        self.update()

    def mouseReleaseEvent(self, e):
        if self._panning and e.button() in (Qt.MiddleButton, Qt.LeftButton):
            self._panning = False
            self._update_cursor()
            return
        if self._ring_drag or self._ring_move:
            self._ring_drag = self._ring_move = False
            self._commit_ring()
            return
        if self._dish_drag:
            self._dish_drag = False
            return
        if e.button() != Qt.LeftButton or not self._drawing or self._tool == "polygon":
            return
        pos = self._clamped(self.to_image(QPointF(e.pos())))
        start, tool, pts = self._start, self._tool, list(self._pts)
        self.cancel_drawing()
        if (self._sam_on and self._press_pos is not None and tool in ("rectangle", "circle", "freehand")
                and math.hypot(e.pos().x() - self._press_pos.x(), e.pos().y() - self._press_pos.y()) < 5):
            self.pointAdded.emit(pos.x(), pos.y(), 1)                    # SAM: a click without a drag = "fungus here"
            return
        if tool == "circle":
            sel = core.Selection("circle", [start.x(), start.y(), math.hypot(pos.x() - start.x(), pos.y() - start.y())])
        elif tool == "rectangle":
            sel = core.Selection("rectangle", [start.x(), start.y(), pos.x(), pos.y()])
        else:
            pts.append(pos)
            arr = np.array([[q.x(), q.y()] for q in pts], np.float32).reshape(-1, 1, 2)
            approx = cv2.approxPolyDP(arr, 1.0, True).reshape(-1, 2)
            sel = core.Selection("freehand", [float(v) for v in approx.ravel()])
        self._finish(sel)

    def mouseDoubleClickEvent(self, e):
        if self._tool == "polygon" and e.button() == Qt.LeftButton:
            if self._pts:                                  # the double-click is also the last corner, unless the
                last = self.to_widget(self._pts[-1])       # first click of it already added that corner
                if math.hypot(last.x() - e.pos().x(), last.y() - e.pos().y()) > 4:
                    self._pts.append(self._clamped(self.to_image(QPointF(e.pos()))))
            self._close_polygon()

    def _close_polygon(self):
        pts = list(self._pts)
        self.cancel_drawing()
        if len(pts) < 3:
            self.message.emit("A polygon needs at least 3 points.")
            return
        self._finish(core.Selection("polygon", [v for q in pts for v in (q.x(), q.y())]))

    def _finish(self, sel):
        if sel.is_valid():
            self.shapeFinished.emit(sel)
        else:
            self.message.emit("That selection is too small - try again.")

    def wheelEvent(self, e):
        if self._base is None:
            return
        pos = QPointF(e.pos())
        before = self.to_image(pos)
        self._zoom = min(40.0, max(1.0, self._zoom * 1.2 ** (e.angleDelta().y() / 120.0)))
        if self._zoom == 1.0:
            self._pan = QPointF(0, 0)
        else:
            self._pan += pos - self.to_widget(before)
        self.update()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter):
            if self._tool == "polygon" and self._pts:
                self._close_polygon()
            else:
                self.confirmed.emit()
        elif e.key() == Qt.Key_Backspace and self._tool == "polygon" and self._pts:
            self._pts.pop()
            self._drawing = bool(self._pts)
            self.update()
        elif e.key() == Qt.Key_Backspace and self._sam_on and self._points:
            self.undoPoint.emit()
        elif e.key() == Qt.Key_Escape:
            self.cancel_drawing()
            self.cancelled.emit()
        elif e.key() == Qt.Key_F:
            self.fit()
        elif e.key() == Qt.Key_D and not e.isAutoRepeat() and self._ring() is not None:
            self._ring_key, self._ring_changed = True, False             # the circle follows the mouse until D is let go
            self._update_cursor()
            self._follow_mouse(QPointF(self.mapFromGlobal(QCursor.pos())))
        elif e.key() in self.GROW_KEYS + self.SHRINK_KEYS and self._ring() is not None:
            self._repeats = self._repeats + 1 if e.isAutoRepeat() else 0     # held: bigger steps the longer it is held
            step = 0.5 * (1 + self._repeats // 8) * (5 if e.modifiers() & Qt.ShiftModifier else 1)
            self._set_ring_radius(self._ring()[2] + (step if e.key() in self.GROW_KEYS else -step))
        else:
            super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if e.isAutoRepeat():
            return
        if e.key() == Qt.Key_D and self._ring_key:
            self._ring_key = False
            self._update_cursor()
            self._commit_ring()
        elif e.key() in self.GROW_KEYS + self.SHRINK_KEYS:
            self._repeats = 0
            self._commit_ring()
        else:
            super().keyReleaseEvent(e)

    def focusOutEvent(self, e):
        if self._ring_key or self._ring_drag or self._ring_move:
            self._ring_key = self._ring_drag = self._ring_move = False
            self._commit_ring()
        super().focusOutEvent(e)
