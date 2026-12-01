"""Fungus Area Measure.

Left   : Parent folder, Save folder, the list of images found, and the dish scale.
Middle : the picture, with the settings button and the selection tools (circle / rectangle / polygon /
         freehand) above it and the Measure button.
Right  : the table of measured fungus area
Run:  python -m apps.area_measure        (needs PyQt5, opencv-python, numpy, and rawpy for RAW files)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import OrderedDict
from dataclasses import replace

import cv2
import numpy as np
from PyQt5.QtCore import QPoint, QPointF, QRectF, Qt, QSettings, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QCursor, QFont, QImage, QKeySequence, QPainter, QPalette, QPen, QPolygonF
from PyQt5.QtWidgets import (
    QAbstractItemView, QAction, QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
    QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
    QPushButton, QShortcut, QSizePolicy, QSlider, QSpinBox, QSplitter, QStyle, QTableWidget, QTableWidgetItem,
    QTextBrowser, QToolButton, QVBoxLayout, QWidget)

from apps.area_measure import help_text
from fungus import core, sam as sam_engine, workers
from fungus.sam import jobs as sam_jobs
from fungus.utils import settings as _settings
from fungus.workers import Worker

TOOLS = [
    ("rectangle", "Rectangle", "Drag from one corner to the opposite corner."),
    ("circle", "Circle", "Drag from the centre of the colony outwards."),
    ("polygon", "Polygon", "Click each corner. Double-click or Enter closes it, Backspace removes the last point."),
    ("freehand", "Freehand", "Hold the mouse button and draw around the colony, then let go."),
    ("pan", "Pan", "Drag to move the picture. The dish circle can still be resized (drag its edge) and moved "
                   "(Shift+drag)."),
]
TOOL_KEYS = {"rectangle": "R", "circle": "C", "polygon": "P", "freehand": "B", "pan": "H"}   # keyboard shortcuts
CACHE_BUDGET = 1_500_000_000                  # bytes of pictures kept in memory (about 280 pictures)
ENTRY_GUESS = 5_300_000                       # a 1400 px picture plus its lightness channel
MASK_PARAMS = {"clahe", "l_thresh", "blur", "morph", "fixed_exposure"}      # settings that change the measured area

from fungus.ui.formulas_window import FormulasWindow
from fungus.ui.image_view import ImageView, to_qimage
from fungus.ui.theme import (ACCENT, BG, BORDER, DIM, GOOD, INFO, INPUT, PANEL, SELECT, STYLE, TEXT, WARN, apply_dark_theme,
                             dark_title_bar)


def make_settings() -> QSettings:
    return _settings.make_settings("Measure", "fungus.ini")




# =================================================================================================== settings window
class SettingsWindow(QDialog):
    """One non-modal window with every threshold, overlay and exposure setting."""
    changed = pyqtSignal(str)        # name of the Params field that changed
    resetAll = pyqtSignal()

    SLIDERS = [
        ("clahe", "CLAHE Contrast", 0, 100, "Local contrast boost on the lightness (clip limit = value / 10)."),
        ("l_thresh", "L Threshold", 0, 255, "Brighter than this counts as fungus. Lower it if the colony is missed."),
        ("blur", "Blur", 1, 31, "Smooths before the threshold (an even value is rounded up to odd)."),
        ("morph", "Morphology", 1, 31, "Smooths the outline: closes small notches, removes specks."),
    ]

    def __init__(self, parent, params: core.Params):
        super().__init__(parent, Qt.Tool)
        self.setWindowTitle("Threshold settings")
        self.setMinimumWidth(470)
        self.spins, self.sliders = {}, {}
        lay = QVBoxLayout(self)
        lay.setSpacing(6)
        bold = QFont()
        bold.setBold(True)
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(1)
        row = 0
        for key, title, lo, hi, hint in self.SLIDERS:
            name = QLabel(title)
            name.setFont(bold)
            name.setMinimumWidth(110)
            slider, spin = self._make_pair(key, lo, hi)
            reset = QPushButton("Reset")
            reset.setToolTip(f"Back to {getattr(core.DEFAULTS, key)}")
            reset.setStyleSheet("padding:2px 8px;")
            reset.clicked.connect(lambda _=False, k=key: self.spins[k].setValue(getattr(core.DEFAULTS, k)))
            note = QLabel(hint)
            note.setStyleSheet(f"color:{DIM};")
            grid.addWidget(name, row, 0)
            grid.addWidget(slider, row, 1)
            grid.addWidget(spin, row, 2)
            grid.addWidget(reset, row, 3)
            grid.addWidget(note, row + 1, 0, 1, 4)
            grid.setRowMinimumHeight(row + 2, 6)
            row += 3
        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)

        over = QGroupBox("Overlay (display only)")
        og = QGridLayout(over)
        og.addWidget(QLabel("Fill opacity (%)"), 0, 0)
        slider, spin = self._make_pair("opacity", 0, 100)
        og.addWidget(slider, 0, 1)
        og.addWidget(spin, 0, 2)
        og.addWidget(QLabel("Colour"), 1, 0)
        self.color = QComboBox()
        self.color.addItems(list(core.OVERLAY_COLORS))
        self.color.currentTextChanged.connect(lambda _: self.changed.emit("color"))
        og.addWidget(self.color, 1, 1)
        self.outline = QCheckBox("Outline only")
        self.outline.toggled.connect(lambda _: self.changed.emit("outline_only"))
        og.addWidget(self.outline, 1, 2)
        og.setColumnStretch(1, 1)
        lay.addWidget(over)

        expo = QGroupBox("Exposure")
        el = QVBoxLayout(expo)
        self.exposure = QCheckBox("Fixed exposure (recommended)")
        self.exposure.toggled.connect(lambda _: self.changed.emit("fixed_exposure"))
        el.addWidget(self.exposure)
        note = QLabel("Switches off auto-brightness so one L Threshold fits every photo. RAW files reload.")
        note.setStyleSheet(f"color:{DIM};")
        note.setWordWrap(True)
        el.addWidget(note)
        lay.addWidget(expo)

        bottom = QHBoxLayout()
        reset_all = QPushButton("Reset all to defaults")
        reset_all.clicked.connect(self.resetAll)
        bottom.addWidget(reset_all)
        bottom.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        bottom.addWidget(close)
        lay.addLayout(bottom)
        self.set_from(params)

    def _make_pair(self, key: str, lo: int, hi: int):
        slider = QSlider(Qt.Horizontal)
        slider.setRange(lo, hi)
        spin = QSpinBox()
        spin.setRange(lo, hi)
        spin.setMinimumWidth(62)
        slider.valueChanged.connect(spin.setValue)
        spin.valueChanged.connect(slider.setValue)
        spin.valueChanged.connect(lambda _v, k=key: self.changed.emit(k))
        self.sliders[key], self.spins[key] = slider, spin
        return slider, spin

    def _widgets(self):
        return [*self.sliders.values(), *self.spins.values(), self.color, self.outline, self.exposure]

    def set_from(self, params: core.Params):
        widgets = self._widgets()
        for w in widgets:
            w.blockSignals(True)
        for key, *_rest in self.SLIDERS:
            self.spins[key].setValue(getattr(params, key))
            self.sliders[key].setValue(getattr(params, key))
        self.spins["opacity"].setValue(params.opacity)
        self.sliders["opacity"].setValue(params.opacity)
        self.color.setCurrentText(params.color)
        self.outline.setChecked(params.outline_only)
        self.exposure.setChecked(params.fixed_exposure)
        for w in widgets:
            w.blockSignals(False)

    def value(self, name: str):
        if name == "color":
            return self.color.currentText()
        if name == "outline_only":
            return self.outline.isChecked()
        if name == "fixed_exposure":
            return self.exposure.isChecked()
        return self.spins[name].value()

    def showEvent(self, event):
        super().showEvent(event)
        dark_title_bar(self)


# =================================================================================================== main window
class SamSetupWindow(QDialog):
    """What SAM needs (packages, weights) and buttons to download or choose the weights."""
    chooseRequested = pyqtSignal()
    downloadRequested = pyqtSignal()

    def __init__(self, parent):
        super().__init__(parent, Qt.Tool)
        self.setWindowTitle("SAM setup")
        self.resize(640, 430)
        lay = QVBoxLayout(self)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.PlainText)
        lay.addWidget(self.status)
        self.help = QTextBrowser()
        self.help.setPlainText("To install SAM 2.1 on this PC:\n\n" + sam_engine.INSTALL_HELP +
                               "\n\nSAM runs on GPU if PyTorch can see one, otherwise on the CPU ")
        lay.addWidget(self.help, 1)
        row = QHBoxLayout()
        self.choose_btn = QPushButton("Choose weights file\u2026")
        self.choose_btn.clicked.connect(self.chooseRequested)
        self.download_btn = QPushButton(f"Download weights (about {sam_engine.CHECKPOINT_MB} MB)")
        self.download_btn.clicked.connect(self.downloadRequested)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        row.addWidget(self.choose_btn)
        row.addWidget(self.download_btn)
        row.addStretch(1)
        row.addWidget(close)
        lay.addLayout(row)

    def set_status(self, text: str, busy: bool = False):
        self.status.setText(text)
        self.download_btn.setEnabled(not busy)
        self.choose_btn.setEnabled(not busy)


class HelpWindow(QDialog):
    """Non-modal Help window: a list of topics on the left, the text on the right."""

    def __init__(self, parent):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("Help")
        self.resize(900, 640)
        lay = QHBoxLayout(self)
        self.topics = QListWidget()
        self.topics.setFixedWidth(250)
        for _key, title, _html in help_text.TOPICS:
            self.topics.addItem(title)
        self.topics.currentRowChanged.connect(self._show_row)
        lay.addWidget(self.topics)
        self.text = QTextBrowser()
        self.text.setOpenLinks(False)
        lay.addWidget(self.text, 1)

    def _show_row(self, row: int):
        if 0 <= row < len(help_text.TOPICS):
            html = help_text.TOPICS[row][2]
            self.text.setHtml(f'<body style="background:{BG}; color:{TEXT};">'
                              f'<style>h2 {{ color:#ffffff; }} h3 {{ color:{TEXT}; margin-top:14px; }} '
                              f'li, p, td {{ color:{TEXT}; }}</style>{html}</body>')

    def show_topic(self, key: str):
        row = next((i for i, (k, _t, _h) in enumerate(help_text.TOPICS) if k == key), 0)
        if self.topics.currentRow() == row:
            self._show_row(row)
        else:
            self.topics.setCurrentRow(row)
        self.show()
        self.raise_()
        self.activateWindow()


class MainWindow(QMainWindow):
    NAME_COLUMN_MAX = 190                                    # longer picture names are shortened in the middle
    TABLE_COLUMNS = [
        ("Image", "image_file", None), ("Area px", "area_pixels", "{:,.0f}"), ("Area mm²", "area_mm2", "{:,.1f}"),
        ("Area cm²", "area_cm2", "{:,.2f}"), ("Dish %", "dish_coverage_pct", "{:.1f}"),
        ("Ø mm", "equiv_diameter_mm", "{:.1f}"),
    ]

    def __init__(self):
        super().__init__()
        apply_dark_theme(QApplication.instance())
        self.setWindowTitle("Fungus Area Measure")
        self.cfg = make_settings()
        self.params = self._load_params()
        self.parent_dir = ""
        self.save_dir = ""
        self.image = None
        self.light = None
        self.rel = ""
        self.selection = None
        self.scales = core.DishScales()                 # Base and Lid: the defaults until a calibration file is read
        self.cal = self.scales.cal                      # the scale of the selected part
        self.cal_source = "default"
        self._calibrating = False
        self._cal_candidate = None
        self._prev_tool = "rectangle"
        self._showing_saved = False
        self._cache = OrderedDict()
        self._cur_key = None
        self._enh = None
        self._enh_key = None
        self._mask = None
        self._clipped = False
        self._table_select = ""
        self._load_info = {}
        self._measure_ctx = None
        self._cal_tokens = set()
        self.formulas = None
        self.sam_setup = None
        self.help_window = None
        self._sam_on = False
        self._sam_points = []                           # [(x, y, 1 = fungus / 0 = not fungus)] for the current selection
        self._mask_from_sam = False
        self._sam_stamp = None
        self._sam_state = ""
        self._sam_device = ""
        self._sam_pref = str(self.cfg.value("sam_checkpoint", "") or "")
        self._dish_window_placed = False
        self._tools_window_placed = False
        self._part_mm = self.scales.mm                  # inner diameter per dish part (the same dict as the scales')
        self._tok = {"sam": 0, "sam_prep": 0, "sam_setup": 0, "load": 0, "segment": 0, "layer": 0, "display": 0, "scan": 0, "rows": 0, "restore": 0}
        # every kind of slow work has its own thread, so none of them waits for another or for the window
        self.loader = Worker("loader", self)
        self.preview = Worker("preview", self)
        self.saver = Worker("saver", self)
        self.scanner = Worker("scanner", self)
        self.sam = Worker("sam", self)                  # SAM's model and embeddings live on this thread only
        self.preloader = Worker("preloader", self)      # reads the rest of the folder while you work
        self._preload_queue, self._preload_info, self._preload_gen, self._preload_stopped = [], {}, 0, False
        self.preloader.finished.connect(self._on_preloaded)
        self.preloader.failed.connect(self._on_preload_failed)
        self.loader.finished.connect(self._on_loaded)
        self.loader.failed.connect(self._on_load_failed)
        self.preview.finished.connect(self._on_preview_result)
        self.preview.failed.connect(self._on_job_failed)
        self.saver.finished.connect(self._on_saver_result)
        self.saver.failed.connect(self._on_saver_failed)
        self.sam.finished.connect(self._on_sam_result)
        self.sam.failed.connect(self._on_sam_failed)
        self.scanner.finished.connect(self._on_scanner_result)
        self.scanner.failed.connect(self._on_job_failed)

        self._build_ui()
        self._build_menus()
        self._preview_timer = QTimer(self, singleShot=True, interval=70)
        self._preview_timer.timeout.connect(self._update_preview)
        QShortcut("Ctrl+M", self, activated=self.measure)

        self.resize(1500, 860)
        geometry = self.cfg.value("geometry")
        if geometry:
            self.restoreGeometry(geometry)
        for key, (_label, mm) in core.DISH_PARTS.items():
            try:
                self._part_mm[key] = float(self.cfg.value(f"dish_{key}_mm", mm))
            except (TypeError, ValueError):
                pass
        part = str(self.cfg.value("dish_part", "base"))
        self._show_part(part if part in core.DISH_PARTS else "base")
        self.recursive_box.setChecked(str(self.cfg.value("recursive", "1")) != "0")
        self.dedupe_box.setChecked(str(self.cfg.value("dedupe", "1")) != "0")
        self._load_table(with_calibration=True)
        self._auto_tick_sam()

    def showEvent(self, event):
        super().showEvent(event)
        dark_title_bar(self)

    # ---------------------------------------------------------------- settings storage
    def _load_params(self) -> core.Params:
        params = core.Params()
        try:
            for key, value in json.loads(self.cfg.value("params", "{}")).items():
                if hasattr(params, key):
                    setattr(params, key, type(getattr(params, key))(value))
        except (ValueError, TypeError):
            pass
        return params

    def _save_params(self):
        self.cfg.setValue("params", json.dumps(self.params.__dict__))

    def _remembered(self, key: str) -> str:
        path = str(self.cfg.value(key, "") or "")
        return path if os.path.isdir(path) else ""

    # ---------------------------------------------------------------- layout
    def _build_ui(self):
        split = self.split = QSplitter(Qt.Horizontal)
        split.addWidget(self._build_left())
        split.addWidget(self._build_middle())
        split.addWidget(self._build_right())
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setStretchFactor(2, 0)
        split.setSizes([290, 760, 470])
        split.setChildrenCollapsible(False)
        self.setCentralWidget(split)
        self.statusBar().showMessage("Ready")

    def _folder_row(self, caption: str, edit: QLineEdit, slot) -> QVBoxLayout:
        box = QVBoxLayout()
        box.addWidget(QLabel(caption))
        row = QHBoxLayout()
        row.addWidget(edit, 1)
        button = QPushButton("Browse…")
        button.setIcon(self.style().standardIcon(QStyle.SP_DirOpenIcon))
        button.clicked.connect(slot)
        row.addWidget(button)
        box.addLayout(row)
        return box

    def _build_left(self) -> QWidget:
        panel = QWidget()
        lay = QVBoxLayout(panel)
        self.parent_edit = QLineEdit()
        self.parent_edit.setPlaceholderText("Folder with the pictures")
        self.parent_edit.editingFinished.connect(lambda: self._set_parent_dir(self.parent_edit.text().strip()))
        lay.addLayout(self._folder_row("Parent folder", self.parent_edit, self._browse_parent))
        self.save_edit = QLineEdit()
        self.save_edit.setPlaceholderText("Where to save results")
        self.save_edit.editingFinished.connect(lambda: self._set_save_dir(self.save_edit.text().strip()))
        lay.addLayout(self._folder_row("Save folder", self.save_edit, self._browse_save))
        # "Include subfolders" and "One file per picture" are not shown: both stay on (the last choice is remembered).
        self.recursive_box = QCheckBox("Include subfolders", panel)
        self.recursive_box.toggled.connect(lambda on: self._list_option("recursive", on))
        self.recursive_box.setVisible(False)
        self.dedupe_box = QCheckBox("One file per picture", panel)
        self.dedupe_box.toggled.connect(lambda on: self._list_option("dedupe", on))
        self.dedupe_box.setVisible(False)

        # ---- Outline method sits right under the folders
        sam = QGroupBox("Outline method")
        ml = QVBoxLayout(sam)
        top = QHBoxLayout()
        self.threshold_btn = QCheckBox("Threshold")
        self.threshold_btn.setToolTip("The colony is found with the L Threshold.")
        self.threshold_btn.setChecked(True)
        self.sam_btn = QCheckBox("SAM")
        self.sam_btn.setToolTip("SAM outlines the colony inside the box.")
        self.method_group = QButtonGroup(self)                  # two ticks, but only one can be ticked at a time
        self.method_group.setExclusive(True)
        self.method_group.addButton(self.threshold_btn)
        self.method_group.addButton(self.sam_btn)
        self.sam_btn.toggled.connect(self._toggle_sam)          # fires for both ticks: the two are exclusive
        self.sam_setup_btn = QPushButton("Setup\u2026")
        self.sam_setup_btn.setToolTip("Install notes, weights download and device")
        self.sam_setup_btn.clicked.connect(self._show_sam_setup)
        top.addWidget(self.threshold_btn)
        top.addWidget(self.sam_btn, 1)
        top.addWidget(self.sam_setup_btn)
        ml.addLayout(top)
        bottom = QHBoxLayout()
        self.sam_undo_btn = QPushButton("Undo point")
        self.sam_undo_btn.setToolTip("Remove the last click (Backspace)")
        self.sam_undo_btn.clicked.connect(self._undo_sam_point)
        self.sam_clear_btn = QPushButton("Clear points")
        self.sam_clear_btn.clicked.connect(self._clear_sam_points)
        bottom.addWidget(self.sam_undo_btn)
        bottom.addWidget(self.sam_clear_btn)
        ml.addLayout(bottom)
        self.sam_label = QLabel("")
        self.sam_label.setWordWrap(True)
        self.sam_label.setStyleSheet(f"color:{DIM};")
        ml.addWidget(self.sam_label)
        lay.addWidget(sam)

        self.count_label = QLabel("No folder chosen")
        lay.addWidget(self.count_label)
        self.file_list = QListWidget()
        self.file_list.currentItemChanged.connect(self._on_item_changed)
        self.file_list.itemDoubleClicked.connect(self._rename_item)
        self.file_list.setToolTip("Double-click a picture to rename it")
        lay.addWidget(self.file_list, 1)

        # ---- Dish scale lives in a small pop-out window (button "Dish scale..." next to Threshold settings)
        self.dish_window = QDialog(self, Qt.Tool)
        self.dish_window.setWindowTitle("Dish scale")
        self.dish_window.setMinimumWidth(340)
        sl = QVBoxLayout(self.dish_window)
        part_row = QHBoxLayout()
        part_row.addWidget(QLabel("Circle drawn on the"))
        self.dish_part_box = QComboBox()
        for key, (label, _mm) in core.DISH_PARTS.items():
            self.dish_part_box.addItem(label, key)
        self.dish_part_box.setToolTip("Base = the dish that holds the fungus (86 mm inside).\n"
                                      "Lid = the base cover that sits over it (90 mm inside).")
        part_row.addStretch(1)
        part_row.addWidget(self.dish_part_box)
        sl.addLayout(part_row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Inner diameter (mm)"))
        self.dish_spin = QDoubleSpinBox()
        self.dish_spin.setRange(10.0, 300.0)
        self.dish_spin.setDecimals(1)
        self.dish_spin.setSingleStep(0.5)
        self.dish_spin.setValue(core.DISH_PARTS["base"][1])
        self.dish_spin.valueChanged.connect(self._dish_mm_changed)
        self.dish_part_box.currentIndexChanged.connect(self._dish_part_changed)
        row.addStretch(1)
        row.addWidget(self.dish_spin)
        sl.addLayout(row)
        self.calibrate_btn = QPushButton("Calibrate dish")
        self.calibrate_btn.setToolTip("Drag from the dish centre to its inner rim")
        self.calibrate_btn.clicked.connect(self._start_calibration)
        sl.addWidget(self.calibrate_btn)
        self.check_dish_btn = QPushButton("Check dish size")
        self.check_dish_btn.setCheckable(True)
        self.check_dish_btn.setEnabled(False)
        self.check_dish_btn.setToolTip("Show the calibrated dish circle and drag it onto the dish to compare")
        self.check_dish_btn.toggled.connect(self._toggle_dish_check)
        sl.addWidget(self.check_dish_btn)
        accept_row = QHBoxLayout()
        self.accept_cal_btn = QPushButton("Accept")
        self.accept_cal_btn.setObjectName("accept")
        self.accept_cal_btn.setToolTip("Use this circle as the dish and save the scale (Enter)")
        self.accept_cal_btn.clicked.connect(self._accept_calibration)
        self.cancel_cal_btn = QPushButton("Cancel")
        self.cancel_cal_btn.clicked.connect(lambda: self._end_calibration("Calibration cancelled."))
        accept_row.addWidget(self.accept_cal_btn)
        accept_row.addWidget(self.cancel_cal_btn)
        self.accept_row = QWidget()
        self.accept_row.setLayout(accept_row)
        accept_row.setContentsMargins(0, 0, 0, 0)
        self.accept_row.setVisible(False)
        sl.addWidget(self.accept_row)
        self.scale_label = QLabel("")
        self.scale_label.setWordWrap(True)
        sl.addWidget(self.scale_label)
        self.dish_hint = QLabel("")                            # instructions while calibrating or checking the dish
        self.dish_hint.setWordWrap(True)
        self.dish_hint.setStyleSheet(f"color:{INFO};")
        self.dish_hint.setVisible(False)
        sl.addWidget(self.dish_hint)
        for button in self.dish_window.findChildren(QPushButton):     # Enter must not press a button in here
            button.setAutoDefault(False)

        self._update_sam_label()
        return panel

    def _build_middle(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(640)                 # the picture never gets squeezed to a thumbnail
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(4, 4, 4, 4)

        # ---- the result line is the only text; the tools, settings, dish scale and formulas are in the Tools menu
        self.result_label = QLabel("")
        self.result_label.setWordWrap(True)
        font = QFont()
        font.setBold(True)
        font.setPointSize(11)
        self.result_label.setFont(font)
        lay.addWidget(self.result_label)
        self.hint_label = QLabel("", panel)                  # keeps the current hint (the Help window has the text)
        self.hint_label.setVisible(False)
        self.tools_window = QDialog(self, Qt.Tool)
        self.tools_window.setWindowTitle("Annotation tools")
        tl = QVBoxLayout(self.tools_window)
        tl.setSpacing(4)
        tl.addWidget(QLabel("Select"))
        self.tool_group = QButtonGroup(self)
        self.tool_buttons = {}
        for key, label, _hint in TOOLS:
            button = QToolButton()
            button.setText(f"{label} ({TOOL_KEYS[key]})")
            button.setToolTip(f"{label} - key {TOOL_KEYS[key]}")
            button.setCheckable(True)
            button.setToolButtonStyle(Qt.ToolButtonTextOnly)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            self.tool_group.addButton(button)
            self.tool_buttons[key] = button
            button.clicked.connect(lambda _=False, k=key: self._set_tool(k))
            tl.addWidget(button)
        self.tool_buttons["rectangle"].setChecked(True)
        tl.addSpacing(6)
        self.clear_btn = QPushButton("Clear (X)")
        self.clear_btn.setToolTip("Clear the selection - key X")
        self.clear_btn.clicked.connect(self._clear_selection)
        tl.addWidget(self.clear_btn)
        self.fit_btn = QPushButton("Fit (F)")
        self.fit_btn.setToolTip("Show the whole picture - key F")
        self.fit_btn.clicked.connect(lambda: self.view.fit())
        tl.addWidget(self.fit_btn)
        self.lightness_btn = QPushButton("Lightness (L)")
        self.lightness_btn.setCheckable(True)
        self.lightness_btn.setToolTip("Show what the threshold sees - key L")
        self.lightness_btn.toggled.connect(lambda _: self._apply_display(reset=False))
        tl.addWidget(self.lightness_btn)
        for button in self.tools_window.findChildren(QPushButton):     # Enter must not press a button in here
            button.setAutoDefault(False)
        self.tools_window.setMinimumWidth(170)
        for host in (self, self.tools_window):                         # the keys work from the main window and the panel
            self._install_tool_shortcuts(host)
        self.settings = SettingsWindow(self, self.params)
        self.settings.changed.connect(self._on_setting)
        self.settings.resetAll.connect(self._reset_params)

        # ---- picture, Measure under it, then the messages
        self.view = ImageView()
        self.view.shapeFinished.connect(self._on_shape_done)
        self.view.cancelled.connect(self._on_view_cancelled)
        self.view.confirmed.connect(self._on_view_confirmed)
        self.view.message.connect(self._say)
        self.view.pointAdded.connect(self._on_sam_point)
        self.view.undoPoint.connect(self._undo_sam_point)
        self.view.ringEdited.connect(self._on_ring_edited)
        self.view.ringValueRequested.connect(self._ask_ring_diameter)
        lay.addWidget(self.view, 1)
        row = QHBoxLayout()
        row.addStretch(1)
        self.measure_btn = QPushButton("Measure")
        self.measure_btn.setObjectName("measure")
        self.measure_btn.setToolTip("Measure, save the figures and add to the CSV (Ctrl+M)")
        self.measure_btn.clicked.connect(self.measure)
        row.addWidget(self.measure_btn)
        row.addStretch(1)
        lay.addLayout(row)
        self._set_tool("rectangle")
        return panel

    def _build_right(self) -> QWidget:
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(4, 4, 4, 4)
        head = QHBoxLayout()
        self.table_label = QLabel("Measured samples")
        font = QFont()
        font.setBold(True)
        self.table_label.setFont(font)
        head.addWidget(self.table_label, 1)
        lay.addLayout(head)
        self.csv_label = QLabel("")
        self.csv_label.setStyleSheet(f"color:{DIM};")
        self.csv_label.setWordWrap(True)
        lay.addWidget(self.csv_label)
        self.table = QTableWidget(0, len(self.TABLE_COLUMNS))
        self.table.setHorizontalHeaderLabels([c[0] for c in self.TABLE_COLUMNS])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setTextElideMode(Qt.ElideMiddle)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)   # widths set by _fit_table_width
        self.table.cellDoubleClicked.connect(self._table_double_clicked)
        lay.addWidget(self.table, 1)
        return panel

    # ---------------------------------------------------------------- small helpers
    def _say(self, text: str):
        self.statusBar().showMessage(text, 6000)

    def _show_result(self, text: str, color: str = INFO):
        self.result_label.setText(text)
        self.result_label.setStyleSheet(f"color:{color};")
        self._refresh_formulas()

    def _show_formulas(self):
        if self.formulas is None:
            self.formulas = FormulasWindow(self)
        self._refresh_formulas(force=True)
        self.formulas.show()
        self.formulas.raise_()
        self.formulas.activateWindow()

    def _refresh_formulas(self, force: bool = False):
        """Fills the Formulas window (if it is open) with the picture on screen: its mask, scale and settings."""
        window = getattr(self, "formulas", None)
        if window is None or not (force or window.isVisible()):
            return
        area = int(np.count_nonzero(self._mask)) if self._mask is not None else None
        cal = self.cal if self._cal_applies() else None
        shown = f"{self.rel} - " if self.rel else ""
        note = (shown + ("numbers are for the colony currently outlined." if area is not None else
                         "draw a selection to fill in the numbers.")
                + ("" if cal is not None else " No dish scale yet: calibrate to get mm, cm\u00b2 and Dish %."))
        window.show_sections(core.formula_sections(area, cal, self.dish_spin.value(), self.params), note)

    def _show_settings(self):
        self.settings.show()
        self.settings.raise_()
        self.settings.activateWindow()

    def _build_menus(self):
        bar = self.menuBar()

        def add(menu, text, slot, shortcut: str = ""):
            action = QAction(text, self)
            if shortcut:
                action.setShortcut(QKeySequence(shortcut))
            action.triggered.connect(lambda _=False: slot())
            menu.addAction(action)
            return action

        file_menu = bar.addMenu("&File")
        self.act_parent = add(file_menu, "Parent folder\u2026", self._browse_parent, "Ctrl+O")
        self.act_save = add(file_menu, "Save folder\u2026", self._browse_save, "Ctrl+Shift+O")
        file_menu.addSeparator()
        self.act_measure = add(file_menu, "Measure\tCtrl+M", self.measure)       # Ctrl+M itself is a window shortcut
        file_menu.addSeparator()
        self.act_exit = add(file_menu, "Exit", self.close, "Ctrl+Q")

        tools_menu = bar.addMenu("&Tools")
        self.act_tools = add(tools_menu, "Annotation tools", self._show_tools)
        self.act_settings = add(tools_menu, "Threshold Settings", self._show_settings)
        self.act_dish = add(tools_menu, "Dish Scale", self._show_dish_scale)
        self.act_formulas = add(tools_menu, "Formulas", self._show_formulas)

        help_menu = bar.addMenu("&Help")
        self.act_help_general = add(help_menu, "General info", lambda: self._show_help("general"), "F1")
        self.act_help_howto = add(help_menu, "How to measure fungus area", lambda: self._show_help("howto"))
        self.act_help_keys = add(help_menu, "Mouse and keyboard", lambda: self._show_help("keys"))

    def _show_help(self, topic: str = "general"):
        if self.help_window is None:
            self.help_window = HelpWindow(self)
        self.help_window.show_topic(topic)

    def _auto_tick_sam(self):
        """SAM is the method the program starts with.  If it is not set up yet, Threshold stays ticked (no pop-up)."""
        ok, why = sam_engine.ready(self._sam_pref)
        if ok:
            self.sam_btn.setChecked(True)
        else:
            self._say(f"{why}  Threshold is ticked instead - press Setup\u2026 in the Outline method box to use SAM.")

    def _install_tool_shortcuts(self, host):
        for key, letter in TOOL_KEYS.items():
            QShortcut(QKeySequence(letter), host, activated=lambda k=key: self._set_tool(k))
        QShortcut(QKeySequence("X"), host, activated=self._clear_selection)
        QShortcut(QKeySequence("L"), host, activated=self.lightness_btn.toggle)
        QShortcut(QKeySequence("F"), host, activated=lambda: self.view.fit())

    def _show_tools(self):
        if not self.tools_window.isVisible() and not self._tools_window_placed:      # first time: under the button
            self._tools_window_placed = True
            self.tools_window.adjustSize()
            corner = self.view.mapToGlobal(QPoint(12, 12))               # top-left of the picture
            self.tools_window.move(corner.x(), corner.y())
        self.tools_window.show()
        self.tools_window.raise_()
        self.tools_window.activateWindow()

    def _show_dish_scale(self):
        if not self.dish_window.isVisible():
            if not self._dish_window_placed:                          # first time: just under the button
                self._dish_window_placed = True
                self.dish_window.adjustSize()
                corner = self.view.mapToGlobal(self.view.rect().topRight())  # top-right of the picture
                self.dish_window.move(corner.x() - self.dish_window.width() - 12, corner.y() + 12)
        self.dish_window.show()
        self.dish_window.raise_()
        self.dish_window.activateWindow()

    # ---------------------------------------------------------------- folders and list
    def _start_dir(self, *candidates: str) -> str:
        """Where a Browse dialog opens: the folder in use, else the last one used, else the home folder."""
        for path in candidates:
            if path and os.path.isdir(path):
                return path
        return os.path.expanduser("~")

    def _browse_parent(self):
        path = QFileDialog.getExistingDirectory(self, "Parent folder with the pictures",
                                                self._start_dir(self.parent_dir, self._remembered("parent_dir")))
        if path:
            self._set_parent_dir(path)

    def _browse_save(self):
        path = QFileDialog.getExistingDirectory(self, "Save folder for figures and the CSV",
                                                self._start_dir(self.save_dir, self._remembered("save_dir"),
                                                                self.parent_dir))
        if path:
            self._set_save_dir(path)

    def _set_parent_dir(self, path: str):
        path = os.path.normpath(path) if path else ""
        if path and not os.path.isdir(path):
            self._say(f"Folder not found: {path}")
            path = ""
        self.parent_edit.setText(path)
        if path == self.parent_dir:                          # e.g. the box lost focus without being changed
            return
        self.parent_dir = path
        self.cfg.setValue("parent_dir", path)
        self._preload_queue.clear()
        self._preload_gen += 1
        self._cache.clear()                                  # the pictures of the old folder are not needed
        self._clear_image()                                  # the old picture belonged to the old folder
        self._populate_list()

    def _set_save_dir(self, path: str):
        path = os.path.normpath(path) if path else ""
        self.save_edit.setText(path)
        if path == self.save_dir:
            return
        self.save_dir = path
        self.cfg.setValue("save_dir", path)
        self._load_table(with_calibration=True)              # reads the CSV and the calibration on the scanner thread
        self._update_scale_label()
        self._update_dish_overlay()

    def _list_option(self, key: str, on: bool):
        self.cfg.setValue(key, "1" if on else "0")
        self._populate_list()



    def _populate_list(self):
        """Lists the folder on the scanner thread; _fill_list shows the result."""
        self.count_label.setText("Scanning\u2026" if self.parent_dir else "No folder chosen")
        self._tok["scan"] = self.scanner.submit(workers.scan_job, self.parent_dir, self.recursive_box.isChecked(),
                                                self.dedupe_box.isChecked(), self.save_dir)

    def _fill_list(self, names: list, rows: list):
        keep = self.rel
        done = {r.get("image_file") for r in rows}
        self.file_list.blockSignals(True)
        self.file_list.clear()
        for name in names:
            item = QListWidgetItem(name)
            item.setData(Qt.UserRole, name)
            item.setToolTip(os.path.join(self.parent_dir, name))
            self._style_item(item, name in done)
            self.file_list.addItem(item)
        self.file_list.blockSignals(False)
        self.count_label.setText(f"{len(names)} image(s)" if self.parent_dir else "No folder chosen")
        if keep and keep in names:                           # same picture still listed: keep it as it is
            self.file_list.blockSignals(True)
            self.file_list.setCurrentRow(names.index(keep))
            self.file_list.blockSignals(False)
        elif self.image is not None:
            self._clear_image()
        self._start_preload()

    @staticmethod
    def _style_item(item: QListWidgetItem, measured: bool):
        name = item.data(Qt.UserRole)
        item.setText(("✓  " if measured else "") + name)
        item.setForeground(QColor(GOOD if measured else TEXT))

    def _apply_markers(self, rows: list):
        done = {r.get("image_file") for r in rows}
        for i in range(self.file_list.count()):
            item = self.file_list.item(i)
            self._style_item(item, item.data(Qt.UserRole) in done)

    # ---------------------------------------------------------------- loading an image
    def _on_item_changed(self, current, _previous):
        if current is None:
            return
        if self._calibrating:
            self._end_calibration("Calibration cancelled.")
        self._hide_dish_check()
        self.selection = None
        self._mask = None
        self._showing_saved = False
        self._reset_sam_points()
        self.view.set_selection(None)
        self.view.set_layer(None)
        self._load_current(current.data(Qt.UserRole), reset=True)

    def _clear_image(self):
        self.image = self.light = None
        self.rel = ""
        self.selection = None
        self._mask = None
        self._showing_saved = False
        self._tok["load"] = -1                               # a picture still being read is no longer wanted
        self.view.set_placeholder("")
        self.view.set_picture(None)
        self.view.set_selection(None)
        self.view.set_layer(None)
        self._show_result("")
        self._update_scale_label()

    def _load_current(self, rel: str, reset: bool):
        """Shows the picture; one that is not in memory yet is read on the loader thread."""
        path = os.path.join(self.parent_dir, rel)
        key = self._cache_key(rel)
        self.rel = rel
        if key in self._cache:
            self._cache.move_to_end(key)
            self._loaded(rel, reset, key)
            return
        self.image = self.light = None
        self.view.set_picture(None)
        self.view.set_placeholder(f"Loading {rel} \u2026")
        self.statusBar().showMessage(f"Loading {rel} \u2026")
        token = self.loader.submit(workers.load_job, path, self.params.fixed_exposure)
        self._tok["load"] = token
        self._load_info[token] = (rel, reset, key)

    def _on_loaded(self, token: int, res: dict):
        info = self._load_info.pop(token, None)
        if info is None:
            return
        rel, reset, key = info
        self._cache_put(key, (res["image"], res["light"]))
        if token == self._tok["load"]:                       # not replaced by a newer choice meanwhile
            self._loaded(rel, reset, key)
        self._update_count()

    # ---- the picture cache and the background preload of the whole folder
    def _cache_key(self, rel: str):
        """RAW pictures depend on the exposure setting, the others do not."""
        path = os.path.join(self.parent_dir, rel)
        raw = os.path.splitext(rel)[1].lower() in core.RAW_EXTS
        return (path, self.params.fixed_exposure if raw else None)

    def _cache_bytes(self) -> int:
        return sum(i.nbytes + l.nbytes for i, l in self._cache.values())

    def _cache_put(self, key, entry):
        self._cache[key] = entry
        self._cache.move_to_end(key)
        for old in list(self._cache):                        # oldest first, never the picture on screen
            if self._cache_bytes() <= CACHE_BUDGET:
                break
            if old != self._cur_key and old != key:
                del self._cache[old]

    def _drop_raw_cache(self):
        for key in [k for k in self._cache if k[1] is not None]:
            del self._cache[key]

    def _list_names(self) -> list:
        return [self.file_list.item(i).data(Qt.UserRole) for i in range(self.file_list.count())]

    def _update_count(self):
        names = self._list_names()
        if not self.parent_dir:
            self.count_label.setText("No folder chosen")
            return
        loaded = sum(1 for n in names if self._cache_key(n) in self._cache)
        if not names:
            text = "0 image(s)"
        elif loaded == len(names):
            text = f"{len(names)} image(s)  \u00b7  all loaded"
        else:
            text = f"{len(names)} image(s)  \u00b7  {loaded}/{len(names)} loaded"
            if self._preload_stopped:
                text += " (memory limit)"
        self.count_label.setText(text)

    def _start_preload(self):
        """Reads every picture of the folder on the preloader thread, starting at the one on screen, so that
        clicking a picture shows it at once."""
        self._preload_gen += 1
        self._preload_stopped = False
        names = self._list_names()
        row = max(0, self.file_list.currentRow())
        self._preload_queue = [n for n in names[row:] + names[:row] if self._cache_key(n) not in self._cache]
        self._update_count()
        self._preload_next()

    def _preload_next(self):
        while self._preload_queue:
            rel = self._preload_queue.pop(0)
            key = self._cache_key(rel)
            if key in self._cache:
                continue
            guess = self._cache_bytes() // len(self._cache) if self._cache else ENTRY_GUESS
            if self._cache_bytes() + guess > CACHE_BUDGET:
                self._preload_queue.clear()
                self._preload_stopped = True
                break
            token = self.preloader.submit(workers.load_job, os.path.join(self.parent_dir, rel),
                                          self.params.fixed_exposure)
            self._preload_info[token] = (self._preload_gen, rel, key)
            return
        self._update_count()

    def _on_preloaded(self, token: int, res: dict):
        gen, rel, key = self._preload_info.pop(token, (None, None, None))
        if gen == self._preload_gen:
            self._cache_put(key, (res["image"], res["light"]))
            for t, (wanted_rel, reset, wanted_key) in list(self._load_info.items()):
                if wanted_key == key and t == self._tok["load"]:   # the user is already waiting for this one
                    self._load_info.pop(t)
                    self._tok["load"] = -1
                    self._loaded(wanted_rel, reset, key)
            self._update_count()
            self._preload_next()

    def _on_preload_failed(self, token: int, _exc):
        gen, _rel, _key = self._preload_info.pop(token, (None, None, None))
        if gen == self._preload_gen:                         # an unreadable file: the click will say so
            self._preload_next()

    def _on_load_failed(self, token: int, exc):
        info = self._load_info.pop(token, None)
        if info is not None and token == self._tok["load"]:
            self._clear_image()
            self.view.set_placeholder(f"Cannot open {info[0]}")
            self._show_result(f"Cannot open {info[0]}: {exc}", WARN)

    def _loaded(self, rel: str, reset: bool, key):
        self.image, self.light = self._cache[key]
        self._cur_key, self.rel = key, rel
        self._enh, self._enh_key = None, None
        self.view.set_placeholder("")
        if reset:
            self._show_result("")
        self._apply_display(reset=reset)
        self._update_scale_label()
        self._update_dish_overlay()
        self._say(f"{rel}  ({self.image.shape[1]} x {self.image.shape[0]} px)")
        if reset:
            self._restore_saved()
            self._sam_prepare()
        self._schedule_preview()

    def _apply_display(self, reset: bool):
        if self.image is None:
            return
        if not self.lightness_btn.isChecked():
            self.view.set_picture(self.image, reset=reset)
            return
        if reset:
            self.view.set_picture(self.image, reset=True)
        key = (self._cur_key, self.params.clahe, self.params.blur_size())
        if self._enh is not None and self._enh_key == key:
            self.view.set_picture(self._enh, reset=False)
        else:                                                # the lightness view is made on the preview thread
            self._tok["display"] = self.preview.submit(workers.enhance_job, key, self.light, replace(self.params))



    def _restore_saved(self):
        """An image that was measured before comes back with its saved overlay and selection (scanner thread)."""
        if not self.save_dir or self.image is None:
            return
        self._tok["restore"] = self.scanner.submit(workers.restore_job, self.save_dir, self.rel, self.light,
                                                   self.image.shape, replace(self.params))

    def _apply_restored(self, res: dict):
        row = res["row"]
        if row is None:
            return
        text = "Saved \u2013 " + core.summary_from_row(row)
        mask = res["mask"]
        if mask is None:
            self._show_result(text, GOOD)
            return
        used = res["used"]
        self.selection, self._mask, self._showing_saved = res["sel"], mask, True
        self._mask_from_sam = False
        self._sam_points = list(res.get("points") or [])
        self.view.set_points(self._sam_points)
        self._update_sam_label()
        self.view.set_selection(res["sel"])
        self.view.set_layer(res["layer"])
        if any(getattr(used, k) != getattr(self.params, k) for k in ("clahe", "l_thresh", "blur", "morph")):
            text += (f"\nMeasured with CLAHE {used.clahe}, L {used.l_thresh}, Blur {used.blur}, Morph {used.morph} "
                     f"(your current settings differ).")
        self._show_result(text, GOOD)

    # ---------------------------------------------------------------- SAM (Segment Anything)
    def _sam_stamp_now(self):
        """What a SAM outline is made for: the picture, the box and the clicks."""
        sel = self.selection.to_json() if self.selection is not None else None
        return (self.rel, sel, tuple((round(x, 1), round(y, 1), int(label)) for x, y, label in self._sam_points))

    def _set_sam_state(self, text: str):
        self._sam_state = text
        self._update_sam_label()

    def _update_sam_label(self):
        if not self._sam_on:
            text = "Threshold: the colony is found with the L Threshold and the settings."
        else:
            text = "SAM: draw a box around the colony."
            if self._sam_points:
                text += f"  ({len(self._sam_points)} point{'s' if len(self._sam_points) != 1 else ''})"
            if self._sam_state:
                text += "\n" + self._sam_state
        self.sam_label.setText(text)
        self.sam_undo_btn.setEnabled(bool(self._sam_points))
        self.sam_clear_btn.setEnabled(bool(self._sam_points))

    def _tick_threshold(self):
        """Puts the tick back on Threshold without running the SAM switch-on / switch-off code."""
        self.sam_btn.blockSignals(True)
        self.threshold_btn.setChecked(True)
        self.sam_btn.blockSignals(False)

    def _toggle_sam(self, on: bool):
        if on:
            ok, why = sam_engine.ready(self._sam_pref)
            if not ok:                                         # not usable yet: stay off and show what is missing
                self._tick_threshold()
                self._say(why)
                self._show_sam_setup(why)
                return
        self._sam_on = on
        self.view.set_sam(on)
        self._mask_from_sam = False
        self._sam_state = ""
        self._update_sam_label()
        self._refresh_tool_hint()
        if on:
            self._sam_prepare()
        if self.selection is not None:
            self._showing_saved = False
            self._schedule_preview()

    def _sam_prepare(self):
        """Loads the model (first time) and embeds the picture on the SAM thread, so the outline appears quickly."""
        if not self._sam_on or self.image is None:
            return
        self._set_sam_state("SAM is preparing this picture \u2026")
        self._tok["sam_prep"] = self.sam.submit(sam_jobs.sam_prepare_job, sam_engine.find_checkpoint(self._sam_pref),
                                                self._cur_key, self.image)

    def _update_sam_preview(self):
        stamp = self._sam_stamp_now()
        params = replace(self.params)
        if self._mask is not None and self._mask_from_sam and self._sam_stamp == stamp:     # only the colours changed
            self._tok["layer"] = self.preview.submit(workers.recolor_job, self._mask, params)
            return
        self._set_sam_state("SAM is working \u2026")
        sel = core.Selection(self.selection.tool, list(self.selection.data))
        self._tok["sam"] = self.sam.submit(sam_jobs.sam_job, "sam", stamp, sam_engine.find_checkpoint(self._sam_pref),
                                           self._cur_key, self.image, sel, list(self._sam_points), params)

    def _reset_sam_points(self):
        self._sam_points = []
        self._mask_from_sam = False
        self.view.set_points([])
        self._update_sam_label()

    def _on_sam_point(self, x: float, y: float, label: int):
        if not self._sam_on or self.image is None:
            return
        if self.selection is None or not self.selection.is_valid():
            self._say("Draw a box around the colony first, then click to refine SAM's outline.")
            return
        self._sam_points.append((float(x), float(y), int(label)))
        self.view.set_points(self._sam_points)
        self._update_sam_label()
        self._schedule_preview()

    def _undo_sam_point(self):
        if self._sam_points:
            self._sam_points.pop()
            self.view.set_points(self._sam_points)
            self._update_sam_label()
            self._schedule_preview()

    def _clear_sam_points(self):
        if self._sam_points:
            self._reset_sam_points()
            self._schedule_preview()

    def _on_sam_result(self, token: int, res: dict):
        kind = res["kind"]
        if kind == "sam":
            if (token != self._tok["sam"] or self.image is None or not self._sam_on
                    or res["stamp"] != self._sam_stamp_now()):
                return
            self._mask, self._clipped = res["mask"], res["clipped"]
            self._mask_from_sam, self._sam_stamp, self._showing_saved = True, res["stamp"], False
            self.view.set_layer(res["layer"])
            self._sam_device = res.get("device") or self._sam_device
            self._set_sam_state(f"SAM ready ({self._sam_device}), score {res['score']:.2f}.")
            cal = self.cal if self._cal_applies() else None
            text = "SAM preview \u2013 " + core.summary_text(
                core.compute_metrics(res["area"], cal, self.dish_spin.value()))
            if res["area"] == 0:
                self._show_result("SAM found nothing inside the box. Click on the colony, or redraw the box.", WARN)
            elif res["clipped"]:
                self._show_result(text + "\nThe colony touches the edge of your box \u2013 draw it a little larger.", WARN)
            else:
                self._show_result(text, INFO)
        elif kind == "sam_ready":
            self._sam_device = res.get("device") or self._sam_device
            if self._sam_on and res["key"] == self._cur_key and not (self.selection is not None):
                self._set_sam_state(f"SAM ready ({self._sam_device}).")
            self._refresh_sam_setup()
        elif kind == "sam_downloaded":
            self._stop_download_timer()
            self._sam_pref = res["path"]
            self.cfg.setValue("sam_checkpoint", self._sam_pref)
            sam_engine.reset_engine()
            self._refresh_sam_setup("The weights are downloaded. Close this window and switch \"Use SAM\" on.")

    def _on_sam_failed(self, token: int, exc):
        if token == self._tok["sam_setup"]:
            self._stop_download_timer()
            self._refresh_sam_setup(f"The download failed: {exc}")
            return
        reason = str(exc) if isinstance(exc, sam_engine.SamUnavailable) else f"SAM failed: {exc}"
        self._sam_on = False                                   # fall back to the threshold, say why
        self.view.set_sam(False)
        self._tick_threshold()
        self._sam_state, self._mask_from_sam = "", False
        self._update_sam_label()
        self._show_result(reason, WARN)
        self._say(reason)
        self._refresh_sam_setup(reason)

    # ---- setup window
    def _show_sam_setup(self, note: str = ""):
        if self.sam_setup is None:
            self.sam_setup = SamSetupWindow(self)
            self.sam_setup.chooseRequested.connect(self._choose_sam_weights)
            self.sam_setup.downloadRequested.connect(self._download_sam_weights)
        self._refresh_sam_setup(note)
        self.sam_setup.show()
        self.sam_setup.raise_()
        self.sam_setup.activateWindow()

    def _sam_status_text(self, note: str = "") -> str:
        info = sam_engine.describe(self._sam_pref)
        lines = [f"PyTorch: {'installed' if info['torch'] else 'NOT installed'}",
                 f"sam2 package: {'installed' if info['sam2'] else 'NOT installed'}",
                 f"Weights: {info['checkpoint'] or 'not found (they would go to ' + sam_engine.models_dir() + ')'}",
                 f"Device: {self._sam_device or 'shown after SAM has run once'}"]
        return (note + "\n\n" if note else "") + "\n".join(lines)

    def _refresh_sam_setup(self, note: str = "", busy: bool = False):
        if self.sam_setup is not None:
            self.sam_setup.set_status(self._sam_status_text(note), busy)

    def _choose_sam_weights(self):
        path, _ = QFileDialog.getOpenFileName(self, "SAM weights", sam_engine.models_dir(), "PyTorch weights (*.pt)")
        if path:
            self._sam_pref = path
            self.cfg.setValue("sam_checkpoint", path)
            sam_engine.reset_engine()
            self._refresh_sam_setup("Weights chosen.")

    def _download_sam_weights(self):
        self._tok["sam_setup"] = self.sam.submit(sam_jobs.sam_download_job)
        self._refresh_sam_setup("Downloading \u2026", busy=True)
        if getattr(self, "_download_timer", None) is None:
            self._download_timer = QTimer(self, interval=500)
            self._download_timer.timeout.connect(self._poll_download)
        self._download_timer.start()

    def _poll_download(self):
        part = os.path.join(sam_engine.models_dir(), sam_engine.CHECKPOINT_FILE + ".part")
        done = os.path.getsize(part) / 1e6 if os.path.isfile(part) else 0.0
        self._refresh_sam_setup(f"Downloading \u2026 {done:.0f} of about {sam_engine.CHECKPOINT_MB} MB", busy=True)

    def _stop_download_timer(self):
        if getattr(self, "_download_timer", None) is not None:
            self._download_timer.stop()

    def _set_hint(self, text: str):
        """The hint is only shown (in the Dish scale window) while calibrating or checking the dish."""
        self.hint_label.setText(text)
        show = bool(text) and (self._calibrating or self.check_dish_btn.isChecked())
        self.dish_hint.setText(text if show else "")
        self.dish_hint.setVisible(show)
        if self.dish_window.isVisible():
            self.dish_window.adjustSize()

    def _refresh_tool_hint(self):
        if self._calibrating or self.check_dish_btn.isChecked():
            return
        self._show_tool_hint(next(k for k, b in self.tool_buttons.items() if b.isChecked()))

    # ---------------------------------------------------------------- tools and selection
    def _set_tool(self, tool: str):
        keeps_circle = tool == "pan" or (tool == "circle" and self._calibrating)   # both leave the dish circle alone
        if self._calibrating and not keeps_circle:
            self._end_calibration("Calibration cancelled.")
        if tool != "pan":
            self._hide_dish_check()
        self.tool_buttons[tool].setChecked(True)
        self.view.set_tool(tool)
        if self._calibrating:
            self._set_hint(self._calibrating_hint(tool))
        elif not (tool == "pan" and self.check_dish_btn.isChecked()):
            self._show_tool_hint(tool)

    def _show_tool_hint(self, tool: str):
        hint = next(h for k, _l, h in TOOLS if k == tool)
        extra = "   SAM: click = fungus, right-click = not fungus, Backspace = undo." if self._sam_on else ""
        self._set_hint(hint + extra + "   Wheel = zoom, middle button or Ctrl+drag = pan, F = fit.")

    def _clear_selection(self):
        self.selection = None
        self._mask = None
        self._showing_saved = False
        self._reset_sam_points()
        self.view.set_selection(None)
        self.view.set_layer(None)
        self.view.cancel_drawing()
        self._show_result("")

    def _on_shape_done(self, sel):
        if self._calibrating:
            if sel.tool == "circle":
                self._cal_candidate = sel
                self.view.set_candidate(sel)
                self.accept_cal_btn.setEnabled(True)
                diameter = 2.0 * sel.data[2]
                self._show_result(f"Dish circle: {diameter:.0f} px across = {self.dish_spin.value():g} mm "
                                  f"({self.dish_spin.value() / diameter:.4f} mm/px).  Fine-tune it, then Accept.", INFO)
            return
        self.selection = sel
        self._showing_saved = False
        self._reset_sam_points()                              # a new box starts with no clicks
        self.view.set_selection(sel)
        self._schedule_preview()

    def _on_ring_edited(self, cx: float, cy: float, r: float):
        """The dish circle was resized.  A circle that was already accepted becomes a new candidate to Accept."""
        if self.image is None:
            return
        if not self._calibrating:
            self._start_calibration()
        self._on_shape_done(core.Selection("circle", [cx, cy, r]))
        self.view.setFocus()

    def _ask_ring_diameter(self, diameter: float):
        value, ok = QInputDialog.getDouble(
            self, "Dish diameter", "Inner diameter of the dish circle, in picture pixels:", diameter, 20.0, 20000.0, 1)
        if ok:
            self.view.set_ring_diameter(value)

    def _on_view_cancelled(self):
        if self._calibrating:
            self._end_calibration("Calibration cancelled.")
        self._hide_dish_check()

    def _on_view_confirmed(self):
        if self._calibrating and self._cal_candidate is not None:
            self._accept_calibration()

    # ---------------------------------------------------------------- parameters
    def _on_setting(self, name: str):
        setattr(self.params, name, self.settings.value(name))
        self._params_updated(name)

    def _params_updated(self, name: str | None):
        self._save_params()
        self._refresh_formulas()
        if name in MASK_PARAMS:
            self._showing_saved = False
        if name == "fixed_exposure":
            self._drop_raw_cache()
            self._start_preload()
            if self.rel and os.path.splitext(self.rel)[1].lower() in core.RAW_EXTS:
                self._load_current(self.rel, reset=False)
                return
        if self.lightness_btn.isChecked():
            self._apply_display(reset=False)
        self._schedule_preview()

    def _reset_params(self):
        fixed_before = self.params.fixed_exposure
        self.params = core.Params()
        self.settings.set_from(self.params)
        self._params_updated("fixed_exposure" if fixed_before != self.params.fixed_exposure else "clahe")

    # ---------------------------------------------------------------- dish scale
    def _part(self) -> str:
        return self.dish_part_box.currentData() or "base"

    def _show_part(self, part: str, mm: float | None = None):
        """Shows which dish part (and its diameter) is in use without triggering a save."""
        if mm is not None:
            self._part_mm[part] = mm
        self.scales.select(part)
        self.cal = self.scales.cal
        for widget in (self.dish_part_box, self.dish_spin):
            widget.blockSignals(True)
        self.dish_part_box.setCurrentIndex(max(0, self.dish_part_box.findData(part)))
        self.dish_spin.setValue(self._part_mm[part])
        for widget in (self.dish_part_box, self.dish_spin):
            widget.blockSignals(False)

    def _dish_part_changed(self, _index: int):
        part = self._part()
        self.cfg.setValue("dish_part", part)
        self._show_part(part)                                 # the saved scale of that part is selected
        self._save_calibration_file()                         # the file remembers which part is selected
        self._update_scale_label()
        self._update_dish_overlay()
        self._schedule_preview()

    def _dish_mm_changed(self, value: float):
        self._part_mm[self._part()] = value
        self.cfg.setValue(f"dish_{self._part()}_mm", value)
        self._save_calibration_file()
        self._update_scale_label()
        self._schedule_preview()

    def _cal_applies(self) -> bool:
        return self.cal is not None and self.image is not None and self.cal.applies_to(self.image.shape)

    def _update_scale_label(self):
        self._refresh_formulas()
        if self.cal is None:
            text = "No scale yet. Click “Calibrate dish” and drag from the dish centre to its inner rim."
        elif self.image is not None and not self._cal_applies():
            text = (f"The scale was set on a {self.cal.width} x {self.cal.height} picture; this one is "
                    f"{self.image.shape[1]} x {self.image.shape[0]}. Calibrate again.")
        else:
            mm_px = self.cal.mm_per_pixel(self.dish_spin.value())
            part = core.DISH_PARTS[self._part()][0].lower()
            text = f"{mm_px:.4f} mm/px  ({part} {self.cal.dish_px:.0f} px = {self.dish_spin.value():g} mm"
            text += f", {'default' if self.cal.source == 'default' else 'set on ' + self.cal.source})" if self.cal.source else ")"
        self.scale_label.setText(text)
        if self.dish_window.isVisible():                              # the wrapped text may need another line
            self.dish_window.adjustSize()

    def _update_dish_overlay(self):
        """The calibration ring is hidden; "Check dish size" shows it so it can be dragged onto the dish."""
        if self._cal_applies():
            cx, cy = self.cal.center or (self.image.shape[1] / 2.0, self.image.shape[0] / 2.0)
            self.view.set_dish((cx, cy, self.cal.dish_px / 2.0))
        else:
            self._hide_dish_check()
            self.view.set_dish(None)
        self.check_dish_btn.setEnabled(self._cal_applies() and not self._calibrating)

    def _hide_dish_check(self):
        if self.check_dish_btn.isChecked():
            self.check_dish_btn.setChecked(False)

    def _toggle_dish_check(self, on: bool):
        self.view.set_dish_visible(on)
        if on:
            self._set_hint(
                f"Drag the dashed ring onto the dish: if it fits the rim, the dish is the same size as when it was "
                f"calibrated ({self.cal.dish_px:.0f} px across). To change the size drag its edge, hold D and move "
                f"the mouse, hold + or -, or right-click it to type a value; then Accept. Esc hides it.")
            self.view.setFocus()
        else:
            self._show_tool_hint(next(k for k, b in self.tool_buttons.items() if b.isChecked()))

    def _start_calibration(self):
        if self.image is None:
            self._say("Select an image first.")
            return
        self._show_dish_scale()                                       # Accept and Cancel are in this window
        self._hide_dish_check()
        self.check_dish_btn.setEnabled(False)
        self._prev_tool = next(k for k, b in self.tool_buttons.items() if b.isChecked())
        self._calibrating = True
        self._cal_candidate = None
        self.view.set_selection(None)                       # keep the picture clear while the dish is drawn
        self.view.set_layer(None)
        self.view.set_tool("pan" if self._prev_tool == "pan" else "circle")      # Pan stays if it was chosen
        self.calibrate_btn.setEnabled(False)
        self.accept_cal_btn.setEnabled(False)
        self.accept_row.setVisible(True)
        self._set_hint(self._calibrating_hint(self._prev_tool))
        self._show_result("")
        self.view.setFocus()

    @staticmethod
    def _calibrating_hint(tool: str) -> str:
        text = ("CALIBRATING: drag from the dish centre to its inner rim. Then fine-tune the size: drag the circle's "
                "edge, hold D and move the mouse (let go to set), hold + or -, or right-click the circle to type it. "
                "Shift+drag moves the circle. Accept (Enter) saves. Esc cancels.")
        if tool == "pan":
            text += "  PAN: drag the picture to move it; choose Circle to draw a new circle."
        return text

    def _accept_calibration(self):
        if not self._calibrating or self._cal_candidate is None:
            return
        cx, cy, r = self._cal_candidate.data
        self.scales.set(self._part(), core.Calibration(2.0 * r, self.image.shape[1], self.image.shape[0], (cx, cy),
                                                       self.rel, self._part()), self.dish_spin.value())
        self.cal, self.cal_source = self.scales.cal, "project"
        self._save_calibration_file()                         # the json is written now, not before
        mm_px = self.cal.mm_per_pixel(self.dish_spin.value())
        where = "project folder and Save folder" if self.save_dir else "project folder"
        self._end_calibration(f"Dish scale accepted: {mm_px:.4f} mm/px (saved in the {where})")

    def _end_calibration(self, message: str):
        self._calibrating = False
        self._cal_candidate = None
        self.view.set_candidate(None)
        self.accept_row.setVisible(False)
        self.calibrate_btn.setEnabled(True)
        self._set_tool(self._prev_tool)
        self.view.set_selection(self.selection)
        self._update_scale_label()
        self._update_dish_overlay()
        self._schedule_preview()
        self._say(message)

    def _save_calibration_file(self):
        """Writes the calibration json on the saver thread."""
        project = core.project_calibration_path()          # the project folder's file is the one loaded first
        main = os.path.join(self.save_dir, core.CALIBRATION_NAME) if self.save_dir else project
        also = [project] if self.save_dir else []
        token = self.saver.submit(workers.calibration_job, main, self.scales.copy(), also)
        self._cal_tokens.add(token)

    # ---------------------------------------------------------------- preview and measuring
    def _schedule_preview(self):
        self._preview_timer.start()



    @staticmethod
    def _stamp(rel, sel, params):
        """What a segmentation result was made for; a result that no longer matches the window is dropped."""
        return (rel, sel.to_json() if sel is not None else None, params.clahe, params.l_thresh, params.blur_size(),
                params.morph_size(), params.fixed_exposure)

    def _update_preview(self):
        """Segments the selection on the preview thread; _on_preview_result shows it."""
        if self._calibrating or self.image is None or self.selection is None or not self.selection.is_valid():
            return
        if self._sam_on:                                                   # SAM outlines the colony, not the threshold
            self._update_sam_preview()
            return
        params = replace(self.params)
        if self._showing_saved and self._mask is not None:                 # show the saved result, just re-colour it
            self._tok["layer"] = self.preview.submit(workers.recolor_job, self._mask, params)
            return
        sel = core.Selection(self.selection.tool, list(self.selection.data))
        key = (self._cur_key, params.clahe, params.blur_size())
        self._tok["segment"] = self.preview.submit(
            workers.segment_job, "segment", self._stamp(self.rel, sel, params), self.light, self._enh, self._enh_key,
            key, params, sel, self.image.shape)

    def _remember_enhanced(self, res: dict):
        if res["key"][0] == self._cur_key:
            self._enh, self._enh_key = res["enh"], res["key"]

    def _on_preview_result(self, token: int, res: dict):
        kind = res["kind"]
        if kind == "display":
            self._remember_enhanced(res)
            if token == self._tok["display"] and self.lightness_btn.isChecked() and res["key"][0] == self._cur_key:
                self.view.set_picture(res["enh"], reset=False)
        elif kind == "layer":
            if token == self._tok["layer"] and (self._showing_saved or self._mask_from_sam) and res["mask"] is self._mask:
                self.view.set_layer(res["layer"])
        elif kind == "segment":
            self._mask_from_sam = False
            self._remember_enhanced(res)
            if (token != self._tok["segment"] or self.image is None
                    or res["stamp"] != self._stamp(self.rel, self.selection, self.params)):
                return
            self._mask, self._clipped, self._showing_saved = res["mask"], res["clipped"], False
            self.view.set_layer(res["layer"])
            cal = self.cal if self._cal_applies() else None
            text = "Preview \u2013 " + core.summary_text(
                core.compute_metrics(res["area"], cal, self.dish_spin.value()))
            if res["area"] == 0:
                self._show_result("Nothing found inside the selection. Lower the L Threshold or redraw the "
                                  "selection.", WARN)
            elif res["clipped"]:
                self._show_result(text + "\nThe colony touches the edge of your selection \u2013 draw it a little "
                                  "larger.", WARN)
            else:
                self._show_result(text, INFO)

    def measure(self):
        """Validates, then measures and saves on the saver thread (_on_saver_result continues)."""
        if self.image is None:
            self._say("Select an image first.")
            return
        if self.selection is None or not self.selection.is_valid():
            QMessageBox.information(self, "Select the fungus", "Draw a region around the fungus first, using one of "
                                    "the Select tools (circle, rectangle, polygon or freehand).")
            return
        if not self.save_dir:
            QMessageBox.information(self, "Save folder", "Choose a Save folder first (left panel).")
            return
        if self._measure_ctx is not None:
            self._say("Still measuring the previous one \u2026")
            return
        self._preview_timer.stop()                          # a late preview must not replace the saved result
        params = replace(self.params)
        sel = core.Selection(self.selection.tool, list(self.selection.data))
        if self._sam_on and not (self._mask is not None and self._mask_from_sam
                                 and self._sam_stamp == self._sam_stamp_now()):
            self._say("SAM is still outlining the colony \u2013 press Measure again when its outline appears.")
            self._schedule_preview()
            return
        self._measure_ctx = {"rel": self.rel, "image": self.image, "params": params, "sel": sel,
                             "save_dir": self.save_dir, "cal": self.cal if self._cal_applies() else None,
                             "dish_mm": self.dish_spin.value(),
                             "method": "sam" if self._sam_on else "threshold",
                             "points": [list(p) for p in self._sam_points] if self._sam_on else None}
        self.measure_btn.setEnabled(False)
        if self._sam_on:                                   # the outline on screen is what is measured and saved
            mask = self._mask
            self._on_saver_result(-1, {"kind": "measure", "mask": mask, "area": int(np.count_nonzero(mask)),
                                       "clipped": self._clipped, "layer": core.overlay_layer(mask, params)})
            return
        self._say("Measuring \u2026")
        key = (self._cur_key, params.clahe, params.blur_size())
        self.saver.submit(workers.segment_job, "measure", None, self.light, self._enh, self._enh_key, key, params,
                          sel, self.image.shape)

    def _end_measure(self):
        self._measure_ctx = None
        self.measure_btn.setEnabled(True)

    def _on_saver_result(self, token: int, res: dict):
        kind = res["kind"]
        if kind == "calibration_saved":
            self._cal_tokens.discard(token)
            return
        ctx = self._measure_ctx
        if ctx is None:
            return
        if kind == "measure":
            if "key" in res:
                self._remember_enhanced(res)
            mask, area = res["mask"], res["area"]
            if area == 0:
                QMessageBox.warning(self, "Nothing found", "No fungus was found inside the selection.\n" + (
                    "Click on the colony, or redraw the box." if ctx["method"] == "sam" else
                    "Lower the L Threshold or redraw the selection."))
                self._end_measure()
                return
            if ctx["cal"] is None and QMessageBox.question(
                    self, "No dish scale", "There is no dish scale for this picture, so the result would be in "
                    "pixels only.\n\nMeasure anyway?") != QMessageBox.Yes:
                self._end_measure()
                return
            if res["clipped"] and QMessageBox.question(
                    self, "Selection too small", "The colony touches the edge of your selection, so the area is "
                    "probably under-estimated.\n\nMeasure anyway?") != QMessageBox.Yes:
                self._end_measure()
                return
            metrics = core.compute_metrics(area, ctx["cal"], ctx["dish_mm"])
            ctx.update(mask=mask, metrics=metrics, layer=res["layer"])
            self.saver.submit(workers.save_job, ctx["save_dir"], ctx["rel"], ctx["image"], mask, ctx["params"],
                              metrics, ctx["sel"], ctx["method"], ctx["points"])
        elif kind == "save":
            same = (ctx["rel"] == self.rel and self.image is ctx["image"] and self.selection is not None
                    and self.selection.to_json() == ctx["sel"].to_json())     # the window still shows this one
            if same:
                self._mask, self._showing_saved = ctx["mask"], False
                self.view.set_layer(ctx["layer"])
                self._show_result("Saved \u2013 " + core.summary_text(ctx["metrics"])
                                  + ("  (SAM)" if ctx["method"] == "sam" else ""), GOOD)
            self._say(f"Saved {os.path.basename(res['comparison'])} and the CSV row in {ctx['save_dir']}")
            rel = ctx["rel"]
            self._end_measure()
            self._load_table(select=rel)

    def _on_saver_failed(self, token: int, exc):
        if token in self._cal_tokens:
            self._cal_tokens.discard(token)
            self._say(f"Could not save the calibration: {exc}")
            return
        if self._measure_ctx is None:
            return
        if isinstance(exc, PermissionError):
            QMessageBox.critical(self, "Cannot write the CSV", "The CSV file is open in another program (Excel?).\n"
                                 "Close it and press Measure again.")
        else:
            QMessageBox.critical(self, "Could not save", str(exc))
        self._end_measure()

    def _on_job_failed(self, _token: int, exc):
        self._say(f"Background task failed: {exc}")

    def _on_scanner_result(self, token: int, res: dict):
        kind = res["kind"]
        if kind == "scan":
            if token == self._tok["scan"] and res["parent"] == self.parent_dir:
                self._fill_list(res["names"], res["rows"])
                self._fill_table(res["rows"])
        elif kind == "rows":
            if token != self._tok["rows"] or res["save_dir"] != self.save_dir:
                return
            if res["with_calibration"]:
                self.scales = res["scales"]                        # both dish parts, from the file or the defaults
                self._part_mm = self.scales.mm
                self.cal_source = res.get("cal_source", "")
                self._show_part(self.scales.part)
                if res.get("cal_source") == "project" and self.save_dir and not res.get("save_has_file"):
                    self._save_calibration_file()                  # keep a copy beside the results
                self._update_scale_label()
                self._update_dish_overlay()
                self._schedule_preview()
            self._fill_table(res["rows"], select=self._table_select)
            self._apply_markers(res["rows"])
        elif kind == "restore":
            if (token == self._tok["restore"] and res["rel"] == self.rel and self.image is not None
                    and self.selection is None):
                self._apply_restored(res)

    # ---------------------------------------------------------------- waiting (tests, scripts)
    def idle(self) -> bool:
        return all(w.idle for w in self._all_workers()) and not self._preview_timer.isActive()

    def _all_workers(self):
        return (self.loader, self.preview, self.saver, self.scanner, self.preloader, self.sam)

    def wait_until_idle(self, timeout_ms: int = 20000) -> bool:
        """Processes events until every background job has been delivered (used by the tests)."""
        deadline, quiet = time.monotonic() + timeout_ms / 1000.0, 0
        while time.monotonic() < deadline:
            QApplication.processEvents()
            quiet = quiet + 1 if self.idle() else 0
            if quiet >= 3:
                return True
            time.sleep(0.005)
        return False

    # ---------------------------------------------------------------- results table
    def _load_table(self, select: str = "", with_calibration: bool = False):
        """Reads the CSV (and optionally the calibration) on the scanner thread; _fill_table shows it."""
        self._table_select = select
        self._tok["rows"] = self.scanner.submit(workers.rows_job, self.save_dir, with_calibration)

    def _fill_table(self, rows: list, select: str = ""):
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, (_title, key, fmt) in enumerate(self.TABLE_COLUMNS):
                text = row.get(key) or ""
                if fmt and text:
                    try:
                        text = fmt.format(float(text))
                    except ValueError:
                        pass
                item = QTableWidgetItem(text)
                if c == 0:
                    item.setToolTip(text)
                if fmt:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(r, c, item)
            if select and row.get("image_file") == select:
                self.table.selectRow(r)
                self.table.scrollToItem(self.table.item(r, 0))
        self.table_label.setText(f"Measured samples: {len(rows)}")
        self._fit_table_width()
        self.csv_label.setText(os.path.join(self.save_dir, core.CSV_NAME) if self.save_dir
                               else "Choose a Save folder")

    def _fit_table_width(self):
        """Makes the right panel exactly wide enough to show every column, so nobody has to drag or scroll.
        The picture panel gives up the space; the window grows only if the picture would get too small."""
        table = self.table
        body, head = table.fontMetrics(), table.horizontalHeader().fontMetrics()
        pad = 2 * table.style().pixelMetric(QStyle.PM_HeaderMargin) + 18      # cell padding and sort-arrow room
        widths = []
        for c in range(table.columnCount()):
            texts = [table.item(r, c).text() for r in range(table.rowCount()) if table.item(r, c)]
            widest = max([body.horizontalAdvance(t) for t in texts] + [0])
            if c == 0:
                widest = min(widest, self.NAME_COLUMN_MAX)
            widths.append(max(head.horizontalAdvance(table.horizontalHeaderItem(c).text()) + 12, widest) + pad)
        for c, width in enumerate(widths):
            table.setColumnWidth(c, width)
        needed = (sum(widths)
                  + table.verticalHeader().width() + 2 * table.frameWidth()
                  + table.verticalScrollBar().sizeHint().width() + 4)
        panel = table.parentWidget()
        margins = panel.layout().contentsMargins() if panel is not None and panel.layout() else None
        wanted = max(430, needed + (margins.left() + margins.right() if margins else 0))
        sizes = self.split.sizes()
        total = sum(sizes)
        if abs(sizes[2] - wanted) < 2 or total <= 0:
            return
        sizes[0] = max(self.split.widget(0).minimumSizeHint().width(), min(sizes[0], 300))   # folders panel stays slim
        middle = self.split.widget(1)
        room = max(middle.minimumSizeHint().width(), middle.minimumWidth())   # the picture panel is never squeezed below this
        deficit = max(0, room - (total - sizes[0] - wanted))
        if deficit and self.isVisible() and not self.isMaximized() and not self.isFullScreen():
            screen = self.screen().availableGeometry().width() if self.screen() else self.width() + deficit
            grow = min(deficit, max(0, screen - self.width()))
            self.resize(self.width() + grow, self.height())
            total += grow
        self.split.setSizes([sizes[0], max(room, total - sizes[0] - wanted), wanted])

    def _rename_item(self, item):
        """Double-click on a listed picture: ask for the new name and rename it."""
        rel = item.data(Qt.UserRole)
        if not rel:
            return
        name = os.path.basename(rel)
        stem, ext = os.path.splitext(name)
        text, ok = QInputDialog.getText(
            self, "Rename picture", f"New name for {name}\n(the extension stays; a RAW file with the same name "
            f"is renamed with it):", QLineEdit.Normal, stem)
        if not ok:
            return
        text = text.strip()
        if text.lower().endswith(ext.lower()):
            text = text[:-len(ext)]
        if text and text != stem:
            problem = self.rename_picture(rel, text)
            if problem:
                QMessageBox.warning(self, "Rename picture", problem)

    def rename_picture(self, rel: str, new_stem: str) -> str:
        """Renames the picture, its same-name RAW/PNG partner and its saved results.  Returns "" or what went wrong."""
        if not self.saver.idle:
            return "A measurement is still being saved. Try again in a moment."
        self._preload_queue.clear()                           # stop reading ahead while files move
        self._preload_gen += 1
        try:
            pairs, note = core.rename_picture(self.parent_dir, rel, new_stem, self.save_dir)
        except (ValueError, FileExistsError, FileNotFoundError) as exc:
            return str(exc) or "That picture was not found."
        except OSError as exc:
            self._start_preload()
            return f"The picture could not be renamed (is it open in another program?)\n{exc}"
        moved = {os.path.join(self.parent_dir, o): os.path.join(self.parent_dir, n) for o, n in pairs}
        self._cache = OrderedDict(((moved.get(k[0], k[0]), k[1]), v) for k, v in self._cache.items())
        if self._cur_key and self._cur_key[0] in moved:
            self._cur_key = (moved[self._cur_key[0]], self._cur_key[1])
        was_current = self.rel in dict(pairs)
        if was_current:
            self.rel = dict(pairs)[self.rel]
        self._load_info.clear()
        self._enh, self._enh_key = None, None
        self._populate_list()                                  # the list, the markers and the table take the new names
        if was_current and self.image is None:
            self._load_current(self.rel, reset=True)
        elif was_current:
            self._schedule_preview()
        also = f" (and {len(pairs) - 1} more with the same name)" if len(pairs) > 1 else ""
        self._say(f"Renamed {pairs[0][0]} to {pairs[0][1]}{also}")
        return note                                           # "" unless the CSV could not be updated

    def _table_double_clicked(self, row: int, _col: int):
        name = self.table.item(row, 0).text()
        for i in range(self.file_list.count()):
            if self.file_list.item(i).data(Qt.UserRole) == name:
                self.file_list.setCurrentRow(i)
                return
        self._say(f"{name} is not in the current Parent folder list.")

    # ---------------------------------------------------------------- closing
    def closeEvent(self, event):
        self.cfg.setValue("geometry", self.saveGeometry())
        self._save_params()
        self.settings.close()
        if self.formulas is not None:
            self.formulas.close()
        if self.sam_setup is not None:
            self.sam_setup.close()
        if self.help_window is not None:
            self.help_window.close()
        self._stop_download_timer()
        self._preview_timer.stop()
        self._preload_queue.clear()
        for worker in self._all_workers():
            worker.shutdown()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    apply_dark_theme(app)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
