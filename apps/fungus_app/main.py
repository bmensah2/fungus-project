"""Fungus App - measures the fungus area on new images with a trained model (no outlining by hand).

Left   : Model (drop-down), Image folder, Save folder, and the list of images.
Middle : the image with the fungus outlined, and the Measure button under it.
Right  : the result of the image on screen (Image Name, Total Dish area, Fungus area, Fungus %).
         Every measured image is also added to fungus_area.csv in the Save folder, and its overlay is saved there.

Models: the Model folder has one subfolder per model, each holding the trained .pt file (the Fungus Training Studio
saves its settings inside model.pt; export_model.py converts older runs). A folder called "trained_model" in the project
folder (beside this program) is found when the app opens; otherwise press Browse to choose the Model folder.
The dish scale is set here (Tools > Dish Scale) and saved in the Save folder as fungus_calibration.json.
Run:  python -m apps.fungus_app        (needs PyQt5, opencv-python, numpy, torch)
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
from collections import OrderedDict

import cv2
import numpy as np
from PyQt5.QtCore import QSettings, Qt
from PyQt5.QtGui import QColor, QKeySequence
from PyQt5.QtWidgets import (
    QAction, QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QGridLayout,
    QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QProgressBar,
    QPushButton, QShortcut, QSizePolicy, QSlider, QSpinBox, QSplitter, QStyle, QTextBrowser, QVBoxLayout,
    QWidget)

from apps.fungus_app import help_text
from fungus import core
from fungus.ml.predict import Predictor
from fungus.ml.config import POST_MODES
from fungus.ui.formulas_window import FormulasWindow
from fungus.ui.image_view import ImageView
from fungus.ui.result_badge import draw_badges
from fungus.ui.theme import BG, DIM, GOOD, INFO, TEXT, WARN, apply_dark_theme, dark_title_bar
from fungus.utils import applog
from fungus.utils import settings as _settings
from fungus.utils.paths import project_dir
from fungus.workers.worker import Worker

CSV_NAME = "fungus_area.csv"
MODEL_FOLDER_NAME = "trained_model"                                 # looked for in the project folder when the app opens
OVERLAY_DIR = "overlays"
# The CSV uses plain "mm2" (Excel reads it correctly everywhere); the window shows mm².
FIELDS = ["Image Name", "Dish #", "Total Dish area (mm2)", "Fungus area (mm2)", "Fungus %",
          "Fungus area (px)", "Overlay file", "Time"]                # the columns of fungus_area.csv
# What the app needs to redraw the dish circles and panels of an image it measured earlier is kept beside the CSV, not in it.
DETAIL_FIELDS = ["Model", "Dish x (px)", "Dish y (px)", "Dish radius (px)", "Cut off"]
DETAILS_NAME = "fungus_area_details.json"
OLD_PERCENT = "Dish %"                                               # the name of the "Fungus %" column in older files
CUT_DISH, CUT_COLONY = "dish cut off", "colony cut off"            # "Cut off": part of the dish / colony is outside
RESULT_ROWS = [("Image Name", "Image Name"), ("Total Dish area (mm²)", "Total Dish area (mm2)"),
               ("Fungus area (mm²)", "Fungus area (mm2)"), ("Fungus %", "Fungus %")]      # shown label, CSV column
NONE = "–"                                                    # shown where there is no value
DISH_LABEL = "Dish"                                           # first row of the panel on a dish (several dishes in a picture)
QWIDGETSIZE_MAX = 16777215                                          # Qt's "no maximum size"
DISH_TEXT_WIDTH = 340                                               # width of the wrapped texts of the Dish scale window
CACHE_PICTURES = 6                                                  # images kept in memory for quick re-selecting


# =================================================================================================== settings
def make_settings() -> QSettings:
    return _settings.make_settings("App", "fungus_app.ini")


# =================================================================================================== pure helpers
def default_model_folder() -> str:
    """The "trained_model" folder in the project folder (where this program runs), or "" when it is not there
    or has no model in it."""
    path = os.path.join(project_dir(), MODEL_FOLDER_NAME)
    return path if find_models(path) else ""


def find_models(path: str) -> list:
    """[(name, .pt file)] in the Model folder: one model per subfolder (named after the subfolder; a subfolder with
    several .pt files lists each as "subfolder/file.pt"), plus any .pt file placed directly in the folder."""
    path = os.path.normpath(path) if path else ""
    if not path or not os.path.isdir(path):
        return []
    found = []
    for entry in sorted(os.listdir(path), key=core.natural_key):
        full = os.path.join(path, entry)
        if os.path.isdir(full):
            files = sorted((f for f in os.listdir(full) if f.lower().endswith(".pt")), key=core.natural_key)
            for f in files:
                found.append((entry if len(files) == 1 else f"{entry}/{f}", os.path.join(full, f)))
        elif entry.lower().endswith(".pt"):
            found.append((os.path.splitext(entry)[0], full))
    return found


def dish_area_mm2(dish_mm: float) -> float:
    return math.pi * (dish_mm / 2.0) ** 2


def _fmt(value, spec: str) -> str:
    return NONE if value in ("", None) else format(float(value), spec)


def result_values(rel: str, row: dict | None) -> dict:
    """The four results of an image as they are shown (on the image, in the line under it and in the saved overlay):
    its saved values when it was measured, else dashes."""
    values = {"Image Name": rel or NONE, "Total Dish area (mm2)": NONE, "Fungus area (mm2)": NONE, "Fungus %": NONE}
    if row:
        values["Total Dish area (mm2)"] = _fmt(row.get("Total Dish area (mm2)"), ",.2f")
        values["Fungus area (mm2)"] = _fmt(row.get("Fungus area (mm2)"), ",.2f")
        pct = row.get("Fungus %", row.get(OLD_PERCENT))
        values["Fungus %"] = NONE if pct in ("", None) else f"{float(pct):.2f} %"
    return values


def dish_number(row: dict) -> int:
    try:
        return int(float(row.get("Dish #") or 1))
    except (TypeError, ValueError):
        return 1


def group_rows(rows: list) -> dict:
    """Image Name -> its CSV rows, one per dish in dish order (a file from before the dishes had no "Dish #": 1)."""
    grouped = {}
    for row in rows:
        grouped.setdefault(row.get("Image Name"), []).append(row)
    return {name: sorted(rs, key=dish_number) for name, rs in grouped.items()}


def csv_row(rel: str, m: dict, dish_mm: float | None, model: str, overlay_file: str, dish=None, number: int = 1,
            cut: str = "") -> dict:
    """One row of fungus_area.csv (one per dish); the mm columns stay empty when the image has no dish scale.
    ``cut`` = CUT_DISH / CUT_COLONY when the dish / its colony runs off the picture (then the numbers are not complete)."""
    from datetime import datetime
    scaled = m["has_scale"]
    return {
        "Image Name": rel, "Dish #": number,
        "Total Dish area (mm2)": f"{dish_area_mm2(dish_mm):.2f}" if scaled else "",
        "Fungus area (mm2)": f"{m['area_mm2']:.2f}" if scaled else "",
        "Fungus %": f"{m['pct_coverage']:.2f}" if scaled else "",
        "Fungus area (px)": m["area_pixels"], "Model": model, "Overlay file": overlay_file,
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Dish x (px)": f"{dish.cx:.1f}" if dish else "", "Dish y (px)": f"{dish.cy:.1f}" if dish else "",
        "Dish radius (px)": f"{dish.outer:.1f}" if dish else "", "Cut off": cut,
    }


def _details_path(csv_path: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(csv_path)), DETAILS_NAME)


def _read_details(csv_path: str) -> dict:
    """{Image Name: {Dish #: {detail field: value}}} from the file beside the CSV ({} when there is none)."""
    from fungus.utils.files import read_json
    data = read_json(_details_path(csv_path))
    return data if isinstance(data, dict) else {}


def read_results(csv_path: str) -> list:
    """The rows of fungus_area.csv as the app uses them: the old name of the Fungus % column is understood, and the
    dish position, cut-off flag and model name (kept beside the CSV, or still in the file of an older version) are
    put back into every row."""
    rows = core.read_rows(csv_path)
    details = _read_details(csv_path) if rows else {}
    for row in rows:
        if "Fungus %" not in row and OLD_PERCENT in row:
            row["Fungus %"] = row.pop(OLD_PERCENT)
        row.pop(OLD_PERCENT, None)
        saved = (details.get(row.get("Image Name")) or {}).get(str(dish_number(row)), {})
        for key in DETAIL_FIELDS:
            if row.get(key) in (None, ""):
                row[key] = saved.get(key, "")
    return rows


def upsert(csv_path: str, new_rows: list) -> None:
    """The rows of one image (one per dish): measuring an image again replaces all its old rows, at the same place in
    the file.  The columns in DETAIL_FIELDS go to the file beside the CSV.  PermissionError = the file is open in Excel."""
    rel = new_rows[0]["Image Name"]
    rows = read_results(csv_path)
    for row in rows:
        if not row.get("Dish #"):                         # a file from before the dishes: one dish per picture
            row["Dish #"] = "1"
    at = next((i for i, old in enumerate(rows) if old.get("Image Name") == rel), len(rows))
    rows = [old for old in rows if old.get("Image Name") != rel]
    rows[at:at] = new_rows
    details = {}
    for row in rows:
        kept = {key: row[key] for key in DETAIL_FIELDS if row.get(key) not in (None, "")}
        if kept:
            details.setdefault(row["Image Name"], {})[str(dish_number(row))] = kept
    from fungus.utils.files import atomic_write
    core.write_rows(csv_path, [{key: row.get(key, "") for key in FIELDS} for row in rows], FIELDS)
    atomic_write(_details_path(csv_path), json.dumps(details, indent=1))


def panel_rows(row: dict, many: bool) -> list:
    """What the panel of one dish says: the four results; with several dishes in the picture "Image Name" becomes
    "Dish n" (the picture's name is in the line under it)."""
    values = result_values(row.get("Image Name"), row)
    rows = [(label, values[key]) for label, key in RESULT_ROWS]
    if many:
        cut = " (cut off)" if row.get("Cut off") else ""
        rows[0] = (DISH_LABEL, f"{DISH_LABEL} {dish_number(row)}{cut}")
    return rows


def dish_geometry(row: dict):
    """(x, y, radius) of the dish of a CSV row in the picture, or None (no dish was found: the whole picture was
    measured)."""
    try:
        return float(row["Dish x (px)"]), float(row["Dish y (px)"]), float(row["Dish radius (px)"])
    except (KeyError, TypeError, ValueError):
        return None


def dish_panels(shape, rows: list) -> list:
    """[(rows, k, at)] for fungus.ui.badge.  Several dishes: a panel on each dish (always on the top left of the dish,
    all with the same text size).  One dish, or none found: one panel at the top left of the picture, with the picture's
    name (rows = the CSV rows of the picture, with the dish positions).  A single dish keeps its dashed circle and
    number tag (dish_circles), only the panel is not on it."""
    if not rows or len(rows) == 1 or not all(dish_geometry(r) for r in rows):
        return [(panel_rows(rows[0], False), None, None)]
    from fungus.ui.badge import common_scale, dish_panel_at
    h, w = shape[:2]
    panels = [panel_rows(row, True) for row in rows]
    geometry = [dish_geometry(row) for row in rows]
    k = common_scale(panels, min(outer for _x, _y, outer in geometry))
    return [(panel, k, dish_panel_at(w, h, panel, cx, cy, outer, k)) for panel, (cx, cy, outer) in zip(panels, geometry)]


def dish_circles(rows: list) -> list:
    """[(number, cx, cy, radius)] of the dishes that were found in a picture."""
    return [(dish_number(r), *geo) for r in rows if (geo := dish_geometry(r))]


# =================================================================================================== background jobs
def scan_job(folder: str, save_dir: str) -> dict:
    names = core.list_images(folder, True, True)
    rows = read_results(os.path.join(save_dir, CSV_NAME)) if save_dir else []
    return {"kind": "scan", "folder": folder, "names": names, "rows": rows}


def rows_job(save_dir: str) -> dict:
    rows = read_results(os.path.join(save_dir, CSV_NAME)) if save_dir else []
    return {"kind": "rows", "save_dir": save_dir, "rows": rows}


def load_job(path: str, rel: str, overlay_path: str) -> dict:
    """The picture, and the overlay saved for it before (when there is one of the same size)."""
    image = core.load_image(path, True)
    saved = None
    if overlay_path and os.path.isfile(overlay_path):
        saved = cv2.imdecode(np.fromfile(overlay_path, np.uint8), cv2.IMREAD_COLOR)
        if saved is not None and saved.shape != image.shape:
            saved = None
    return {"kind": "load", "rel": rel, "image": image, "saved": saved}


def model_job(model_file: str) -> dict:
    predictor = Predictor(model_file)
    return {"kind": "model", "path": model_file, "predictor": predictor, "device": predictor.device,
            "arch": predictor.cfg.arch}


def detect_job(image, dish_px: float, rel: str, key) -> dict:
    """Finds the round dishes of a picture (on the io thread, so the window never waits for it)."""
    return {"kind": "dishes", "rel": rel, "key": key, "dishes": core.find_dishes(image, dish_px)}


def measure_job(predictor, image, rel: str, cal, dish_mm, params, save_dir: str, model: str, dishes=None) -> dict:
    """Outlines the colony of every dish with the model (no dish found = the whole picture is one dish), saves the
    overlay image with a panel on each dish and adds one row per dish to fungus_area.csv.  ``dishes`` = the dishes
    already found on screen; None = not known yet, they are found here."""
    use = cal if cal is not None and cal.applies_to(image.shape) else None
    if dishes is None:
        dishes = core.find_dishes(image, core.expected_dish_px(cal, image.shape))
    dishes = list(dishes)
    if dishes:
        masks = predictor.masks(image, [core.dish_region(image.shape, d) for d in dishes])
    else:
        masks = [predictor.mask(image)]
    mask = np.zeros(image.shape[:2], np.uint8)
    for each in masks:
        mask |= each
    overlay_rel = f"{OVERLAY_DIR}/{core.safe_stem(rel)}_overlay.png"
    rows = []
    for i, each in enumerate(masks):
        dish = dishes[i] if dishes else None
        m = core.compute_metrics(int(np.count_nonzero(each)), use, dish_mm)
        touches = bool(each[0].any() or each[-1].any() or each[:, 0].any() or each[:, -1].any())
        cut = CUT_COLONY if touches else CUT_DISH if dish is not None and dish.cut else ""
        rows.append(csv_row(rel, m, dish_mm, model, overlay_rel, dish, dish.number if dish else 1, cut))
    layer = core.overlay_layer(mask, params)
    picture = core.composite(image, layer)
    saved = draw_badges(picture, dish_panels(image.shape, rows), dish_circles(rows))     # dish numbers + panels
    os.makedirs(os.path.join(save_dir, OVERLAY_DIR), exist_ok=True)
    core.save_png(os.path.join(save_dir, overlay_rel), saved)             # the numbers are on the saved image too
    error = ""
    try:
        upsert(os.path.join(save_dir, CSV_NAME), rows)
    except PermissionError:
        error = f"Could not write {CSV_NAME}: close it in Excel and press Measure again."
    area_px = int(np.count_nonzero(mask))
    return {"kind": "measure", "rel": rel, "mask": mask, "layer": layer, "rows": rows, "has_scale": use is not None,
            "area_px": area_px, "error": error, "dishes": len(rows), "found": bool(dishes), "found_dishes": dishes,
            "saved": saved,
            "cut": [r["Dish #"] for r in rows if r["Cut off"]]}


def batch_job(predictor, path: str, rel: str, cal, dish_mm, params, save_dir: str, model: str) -> dict:
    """One image of Measure All: opens it and measures it like Measure does (all on the model thread)."""
    image = core.load_image(path, True)
    result = measure_job(predictor, image, rel, cal, dish_mm, params, save_dir, model)
    result["kind"], result["shape"] = "batch", image.shape
    return result


# =================================================================================================== windows
class OverlayWindow(QDialog):
    """Overlay colour, fill and outline (the same choices as in Fungus Area Measure)."""

    def __init__(self, parent, params: core.Params, changed):
        super().__init__(parent, Qt.Tool)
        self.setWindowTitle("Overlay settings")
        self.setMinimumWidth(380)
        lay = QVBoxLayout(self)
        grid = QGridLayout()
        grid.addWidget(QLabel("Fill opacity (%)"), 0, 0)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 100)
        self.spin = QSpinBox()
        self.spin.setRange(0, 100)
        self.slider.valueChanged.connect(self.spin.setValue)
        self.spin.valueChanged.connect(self.slider.setValue)
        grid.addWidget(self.slider, 0, 1)
        grid.addWidget(self.spin, 0, 2)
        grid.addWidget(QLabel("Colour"), 1, 0)
        self.color = QComboBox()
        self.color.addItems(list(core.OVERLAY_COLORS))
        grid.addWidget(self.color, 1, 1)
        self.outline = QCheckBox("Outline only")
        grid.addWidget(self.outline, 1, 2)
        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)
        note = QLabel("Display and saved overlay images are not affected by these settings.")
        note.setWordWrap(True)
        note.setStyleSheet(f"color:{DIM};")
        lay.addWidget(note)
        row = QHBoxLayout()
        reset = QPushButton("Reset")
        reset.clicked.connect(lambda: self.set_from(core.DEFAULTS, emit=True))
        row.addWidget(reset)
        row.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        row.addWidget(close)
        lay.addLayout(row)
        self.set_from(params)
        for widget, signal in ((self.spin, self.spin.valueChanged), (self.color, self.color.currentTextChanged),
                               (self.outline, self.outline.toggled)):
            signal.connect(lambda *_: changed())

    def set_from(self, params: core.Params, emit: bool = False):
        widgets = (self.slider, self.spin, self.color, self.outline)
        if not emit:
            for w in widgets:
                w.blockSignals(True)
        self.spin.setValue(params.opacity)
        self.slider.setValue(params.opacity)
        self.color.setCurrentText(params.color)
        self.outline.setChecked(params.outline_only)
        for w in widgets:
            w.blockSignals(False)

    def showEvent(self, event):
        super().showEvent(event)
        dark_title_bar(self)


class HelpWindow(QDialog):
    """Non-modal Help window: topics on the left, text on the right."""

    def __init__(self, parent):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("Help")
        self.resize(860, 600)
        lay = QHBoxLayout(self)
        self.topics = QListWidget()
        self.topics.setFixedWidth(230)
        for _key, title, _html in help_text.TOPICS:
            self.topics.addItem(title)
        self.topics.currentRowChanged.connect(self._show_row)
        lay.addWidget(self.topics)
        self.text = QTextBrowser()
        self.text.setOpenLinks(False)
        lay.addWidget(self.text, 1)

    def _show_row(self, row: int):
        if 0 <= row < len(help_text.TOPICS):
            self.text.setHtml(f'<body style="background:{BG}; color:{TEXT};">'
                              f'<style>h2 {{ color:#ffffff; }} h3 {{ color:{TEXT}; margin-top:14px; }} '
                              f'li, p, td {{ color:{TEXT}; }}</style>{help_text.TOPICS[row][2]}</body>')

    def show_topic(self, key: str):
        row = next((i for i, (k, _t, _h) in enumerate(help_text.TOPICS) if k == key), 0)
        if self.topics.currentRow() == row:
            self._show_row(row)
        else:
            self.topics.setCurrentRow(row)
        self.show()
        self.raise_()
        self.activateWindow()


# =================================================================================================== main window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        apply_dark_theme(QApplication.instance())
        self.setWindowTitle("Fungus App")
        self.cfg = make_settings()
        self.params = self._load_params()
        self.image_dir = ""
        self.save_dir = ""
        self.rel = ""                                   # the image on screen
        self.image = None
        self._saved = None                              # the overlay image saved for it, while that is what is shown
        self.rows = {}                                  # Image Name -> its CSV rows (one per dish), for the Save folder
        self.dishes = []                                # the dishes found on the picture on screen (core.Dish)
        self._dish_key = None                           # (image name, dish size in px) the dishes above are for
        self._dish_cache = {}                           # _dish_key -> dishes ([] = none found): found once per picture
        self._saved_cache = OrderedDict()               # image name -> its saved overlay, already decoded
        self.predictor = None
        self.model_file = ""                            # the .pt file of the loaded (or loading) model
        self.model_name = ""
        self._mask = None
        self._cache = OrderedDict()
        self.scales = core.DishScales()                 # Base and Lid: the defaults until a calibration is found
        self.cal, self.cal_source = self.scales.cal, "default"      # the scale of the selected part
        self._calibrating = False
        self._cal_candidate = None
        self._dish_window_placed = False
        self.help_window = None
        self.formulas = None
        self.values = {}
        self._measuring = False                         # a Measure or a Measure All is running
        self._batch = None                              # the state of a running Measure All (None = not running)
        self._part_mm = self.scales.mm                  # inner diameter per dish part (the same dict as the scales')
        self._tok = {"scan": 0, "rows": 0, "load": 0, "model": 0, "dishes": 0}
        self.io = Worker("io", self)                    # folders and images
        self.engine = Worker("model", self)             # the model lives on this thread only
        self.io.finished.connect(self._on_io_result)
        self.io.failed.connect(self._on_io_failed)
        self.engine.finished.connect(self._on_engine_result)
        self.engine.failed.connect(self._on_engine_failed)
        self._build_ui()
        self._build_menus()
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
        self._load_calibration()
        self._show_values()
        self._update_measure_enabled()
        default_models = default_model_folder()
        if default_models:                              # found beside the program: no need to browse
            self.set_model_folder(default_models, remember=False)

    def showEvent(self, event):
        super().showEvent(event)
        dark_title_bar(self)

    # ---------------------------------------------------------------- settings
    def _load_params(self) -> core.Params:
        """The overlay settings this program remembers (the defaults are those of Fungus Area Measure)."""
        params = core.Params()
        try:
            for key, value in json.loads(self.cfg.value("params", "") or "{}").items():
                if key in ("opacity", "color", "outline_only") and hasattr(params, key):
                    setattr(params, key, type(getattr(params, key))(value))
        except (ValueError, TypeError):
            pass
        return params

    def _start_dir(self, key: str, *current: str) -> str:
        for path in (*current, str(self.cfg.value(key, "") or "")):
            if path and os.path.isdir(path):
                return path
        return ""

    # ---------------------------------------------------------------- layout
    def _build_ui(self):
        self._browse_buttons = []                       # locked while Measure All runs
        split = self.split = QSplitter(Qt.Horizontal)
        split.addWidget(self._build_left())
        split.addWidget(self._build_middle())
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([330, 1170])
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
        self._browse_buttons.append(button)
        row.addWidget(button)
        box.addLayout(row)
        return box

    def _build_left(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(300)
        lay = QVBoxLayout(panel)
        box = QVBoxLayout()
        box.addWidget(QLabel("Model"))
        row = QHBoxLayout()
        self.model_box = QComboBox()
        self.model_box.setToolTip("A trained model from the Model folder (press Browse… to choose that folder)")
        self.model_box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.model_box.setMinimumContentsLength(14)
        self._reset_models([])
        self.model_box.currentIndexChanged.connect(self._model_chosen)
        row.addWidget(self.model_box, 1)
        self.model_browse = QPushButton("Browse…")
        self.model_browse.setIcon(self.style().standardIcon(QStyle.SP_DirOpenIcon))
        self.model_browse.setToolTip("Choose the Model folder: one subfolder per model, each with its trained .pt file")
        self.model_browse.clicked.connect(self._browse_models)
        row.addWidget(self.model_browse)
        box.addLayout(row)
        self.model_label = QLabel("")
        self.model_label.setWordWrap(True)
        self.model_label.setMinimumHeight(34)                     # room for a two-line message
        self.model_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.model_label.setStyleSheet(f"color:{DIM};")
        box.addWidget(self.model_label)
        lay.addLayout(box)

        self.image_edit = QLineEdit()
        self.image_edit.setPlaceholderText("Folder with the images to measure")
        self.image_edit.editingFinished.connect(lambda: self._set_image_dir(self.image_edit.text().strip()))
        lay.addLayout(self._folder_row("Image folder", self.image_edit, self._browse_images))
        self.save_edit = QLineEdit()
        self.save_edit.setPlaceholderText("Where fungus_area.csv and the overlays are saved")
        self.save_edit.editingFinished.connect(lambda: self._set_save_dir(self.save_edit.text().strip()))
        lay.addLayout(self._folder_row("Save folder", self.save_edit, self._browse_save))

        self.count_label = QLabel("No folder chosen")
        lay.addWidget(self.count_label)
        self.file_list = QListWidget()
        self.file_list.currentItemChanged.connect(self._on_item_changed)
        lay.addWidget(self.file_list, 1)
        return panel

    def _build_middle(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(560)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(4, 4, 4, 4)
        self.view = ImageView()
        self.view.set_tool("pan")                       # nothing is drawn here: dragging moves the image
        self.view.set_placeholder("Choose the Image folder, then click an image")
        self.view.message.connect(self._say)
        self.view.shapeFinished.connect(self._on_shape_done)
        self.view.cancelled.connect(self._on_view_cancelled)
        self.view.confirmed.connect(self._on_view_confirmed)
        self.view.ringEdited.connect(self._on_ring_edited)
        self.view.ringValueRequested.connect(self._ask_ring_diameter)
        lay.addWidget(self.view, 1)
        self.badge_panels = []                          # the numbers of this image, painted on it: [(rows, k, at)]
        self.result_note = QLabel("")                   # the same numbers in one line, under the image
        self.result_note.setStyleSheet(f"color:{DIM};")
        self.result_note.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)   # a long name never widens the window
        lay.addWidget(self.result_note)
        row = QHBoxLayout()
        row.addStretch(1)
        self.measure_btn = QPushButton("Measure")
        self.measure_btn.setObjectName("measure")
        self.measure_btn.setToolTip("Measure the fungus area of this image and add it to the CSV (Ctrl+M)")
        self.measure_btn.clicked.connect(self.measure)
        row.addWidget(self.measure_btn)
        self.measure_all_btn = QPushButton("Measure All")
        self.measure_all_btn.setToolTip("Measure every image of the Image folder, one after the other, and add them to the CSV")
        self.measure_all_btn.clicked.connect(self.measure_all)
        row.addWidget(self.measure_all_btn)
        row.addStretch(1)
        lay.addLayout(row)
        bar_row = QHBoxLayout()
        bar_row.addStretch(1)
        self.progress = QProgressBar()                  # small: only seen while Measure All runs
        self.progress.setFixedSize(300, 16)
        self.progress.setFormat("%v / %m")
        self.progress.setVisible(False)
        bar_row.addWidget(self.progress)
        bar_row.addStretch(1)
        lay.addLayout(bar_row)
        return panel

    def _build_dish_window(self):
        """The full dish calibration window (the same as in Fungus Area Measure)."""
        self.dish_window = QDialog(self, Qt.Tool)
        self.dish_window.setWindowTitle("Dish scale")
        sl = QVBoxLayout(self.dish_window)               # the window follows its content: see _fit_dish_window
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
        self.scale_label.setFixedWidth(DISH_TEXT_WIDTH)
        sl.addWidget(self.scale_label)
        self.dish_hint = QLabel("")                            # instructions while calibrating or checking the dish
        self.dish_hint.setWordWrap(True)
        self.dish_hint.setFixedWidth(DISH_TEXT_WIDTH)
        self.dish_hint.setStyleSheet(f"color:{INFO};")
        self.dish_hint.setVisible(False)
        sl.addWidget(self.dish_hint)
        for button in self.dish_window.findChildren(QPushButton):     # Enter must not press a button in here
            button.setAutoDefault(False)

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
        self.act_images = add(file_menu, "Image folder…", self._browse_images, "Ctrl+O")
        self.act_save = add(file_menu, "Save folder…", self._browse_save, "Ctrl+Shift+O")
        self.act_models = add(file_menu, "Model folder…", self._browse_models, "Ctrl+Shift+M")
        file_menu.addSeparator()
        self.act_measure = add(file_menu, "Measure\tCtrl+M", self.measure)           # Ctrl+M itself is a window shortcut
        self.act_measure_all = add(file_menu, "Measure All", self.measure_all)
        file_menu.addSeparator()
        self.act_exit = add(file_menu, "Exit", self.close, "Ctrl+Q")
        tools_menu = bar.addMenu("&Tools")
        self.act_dish = add(tools_menu, "Dish Scale", self._show_dish)
        self.act_overlay = add(tools_menu, "Overlay Settings", self._show_overlay)
        self.act_formulas = add(tools_menu, "Formulas", self._show_formulas)
        help_menu = bar.addMenu("&Help")
        self.act_help = add(help_menu, "How to measure fungus area", lambda: self._show_help("howto"), "F1")
        self.act_help_general = add(help_menu, "General info", lambda: self._show_help("general"))
        help_menu.addSeparator()
        self.act_logs = add(help_menu, "Open the log folder", self._open_logs)
        self.overlay_window = OverlayWindow(self, self.params, self._overlay_changed)
        self._build_dish_window()

    def _open_logs(self):
        """Shows the folder with the log files (what the program did, and what went wrong when it crashed or hung)."""
        from PyQt5.QtCore import QUrl
        from PyQt5.QtGui import QDesktopServices
        folder = os.path.dirname(applog.path()) if applog.path() else applog.log_dir()
        os.makedirs(folder, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(folder))
        self._say(f"Log files: {folder}", 8000)

    # ---------------------------------------------------------------- small helpers
    def _say(self, text: str, ms: int = 6000):
        self.statusBar().showMessage(text, ms)

    def _show_help(self, topic: str = "howto"):
        if self.help_window is None:
            self.help_window = HelpWindow(self)
        self.help_window.show_topic(topic)

    def _show_overlay(self):
        self.overlay_window.show()
        self.overlay_window.raise_()
        self.overlay_window.activateWindow()

    def _show_dish(self):
        if not self.dish_window.isVisible() and not self._dish_window_placed:     # first time: top right of the picture
            self._dish_window_placed = True
            corner = self.view.mapToGlobal(self.view.rect().topRight())
            self.dish_window.move(corner.x() - self.dish_window.sizeHint().width() - 12, corner.y() + 12)
        self._fit_dish_window()
        self.dish_window.show()
        self.dish_window.raise_()
        self.dish_window.activateWindow()

    # ---------------------------------------------------------------- the model
    def _reset_models(self, found: list):
        self.model_box.blockSignals(True)
        self.model_box.clear()
        self.model_box.addItem("Choose a model…", None)
        for name, path in found:
            self.model_box.addItem(name, path)
            self.model_box.setItemData(self.model_box.count() - 1, path, Qt.ToolTipRole)
        self.model_box.blockSignals(False)
        self.model_box.setCurrentIndex(0)

    def _browse_models(self):
        path = QFileDialog.getExistingDirectory(self, "Model folder (one subfolder per trained model)",
                                                self._start_dir("last_model_dir"))
        if path:
            self.set_model_folder(path)

    def set_model_folder(self, path: str, remember: bool = True):
        found = find_models(path)
        if remember:
            self.cfg.setValue("last_model_dir", path)
        self._reset_models(found)
        if not found:
            self._forget_model()
            self.model_label.setText("No model (.pt file) found in the subfolders of that folder.")
            self.model_label.setStyleSheet(f"color:{WARN};")
        elif len(found) == 1:
            self.model_box.setCurrentIndex(1)           # the only model: use it
        else:
            self._forget_model()
            self.model_label.setText(f"{len(found)} models found.")
            self.model_label.setStyleSheet(f"color:{DIM};")

    def _forget_model(self):
        self.predictor, self.model_file, self.model_name = None, "", ""
        self._tok["model"] += 1
        self._update_measure_enabled()
        self._refresh_formulas()

    def _update_measure_enabled(self):
        """Measure is grey until a model is loaded and a picture is on screen, and while a measurement runs."""
        ok = self.predictor is not None and self.image is not None and not self._measuring
        self.measure_btn.setEnabled(ok)
        self.act_measure.setEnabled(ok)
        many = self.predictor is not None and self.file_list.count() > 0 and not self._measuring
        stoppable = self._batch is not None and not self._batch["stop"]       # the button is "Stop" while it runs
        self.measure_all_btn.setEnabled(many or stoppable)
        self.act_measure_all.setEnabled(many or stoppable)
        self._update_badge()

    def _model_chosen(self, index: int):
        path = self.model_box.itemData(index)
        self._forget_model()
        if not path:
            self.model_label.setText("")
            return
        self.model_file, self.model_name = path, self.model_box.itemText(index)
        self.model_label.setText("Loading the model…")
        self.model_label.setStyleSheet(f"color:{DIM};")
        applog.write(f"Loading the model {self.model_name}: {path}")
        self._tok["model"] = self.engine.submit(model_job, path)

    # ---------------------------------------------------------------- folders
    def _browse_images(self):
        path = QFileDialog.getExistingDirectory(self, "Image folder with the pictures",
                                                self._start_dir("last_image_dir", self.image_dir))
        if path:
            self._set_image_dir(path)

    def _browse_save(self):
        path = QFileDialog.getExistingDirectory(self, "Save folder for fungus_area.csv and the overlays",
                                                self._start_dir("last_save_dir", self.save_dir, self.image_dir))
        if path:
            self._set_save_dir(path)

    def _set_image_dir(self, path: str):
        path = os.path.normpath(path) if path else ""
        if path and not os.path.isdir(path):
            self._say(f"Folder not found: {path}")
            path = ""
        self.image_edit.setText(path)
        if path == self.image_dir:
            return
        self.image_dir = path
        if path:
            self.cfg.setValue("last_image_dir", path)
        self._cache.clear()
        self._saved_cache.clear()
        self._dish_cache.clear()
        self._clear_picture()
        self.count_label.setText("Scanning…" if path else "No folder chosen")
        self._tok["scan"] = self.io.submit(scan_job, path, self.save_dir)

    def _set_save_dir(self, path: str):
        path = os.path.normpath(path) if path else ""
        self.save_edit.setText(path)
        if path == self.save_dir:
            return
        if self._calibrating:
            self._end_calibration("Calibration cancelled.")
        self.save_dir = path
        if path:
            self.cfg.setValue("last_save_dir", path)
        self._load_calibration()
        self._saved_cache.clear()                                # the overlays of the old Save folder are not these
        self._tok["rows"] = self.io.submit(rows_job, path)

    # ---------------------------------------------------------------- the dish scale
    def _dish_mm(self) -> float:
        return self.dish_spin.value()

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
        self._show_part(part)                                    # the saved scale of that part is selected
        self._save_calibration()                                 # the file remembers which part is selected
        self._update_scale_label()
        self._update_dish_overlay()

    def _dish_mm_changed(self, value: float):
        self._part_mm[self._part()] = value
        self.cfg.setValue(f"dish_{self._part()}_mm", value)
        self._save_calibration()
        self._update_scale_label()

    def _load_calibration(self):
        """Both dish scales: the Save folder's file first (it belongs to those images), else the last ones set in this
        program, else the defaults (Base 500 px = 86 mm, Lid 522 px = 90 mm on 1400 x 933 images)."""
        found, source = None, "default"
        if self.save_dir:
            found, source = core.load_scales(os.path.join(self.save_dir, core.CALIBRATION_NAME)), "the Save folder"
        if not found:
            try:
                found, source = core.DishScales.from_json(json.loads(self.cfg.value("calibration", "") or "{}")), "this program"
            except ValueError:
                found = None
        if found:
            self.scales, self.cal_source = found, source
            if source == "this program" and self.save_dir:
                self._save_calibration()                         # keep a copy beside the results
        else:
            self.scales, self.cal_source = core.DishScales(), "default"
        self._part_mm = self.scales.mm
        self._show_part(self.scales.part)
        self._update_scale_label()
        self._update_dish_overlay()

    def _save_calibration(self):
        """Both dish scales, in one file: remembered by this program and copied into the Save folder."""
        self.cfg.setValue("calibration", json.dumps(self.scales.to_json()))
        if self.save_dir:
            try:
                core.save_scales(os.path.join(self.save_dir, core.CALIBRATION_NAME), self.scales)
            except OSError as exc:
                self._say(f"Could not save the calibration in the Save folder: {exc}")

    def _cal_applies(self) -> bool:
        return self.cal is not None and self.image is not None and self.cal.applies_to(self.image.shape)

    def _update_scale_label(self):
        if self.cal is None:
            text = "No scale yet. Click “Calibrate dish” and drag from the dish centre to its inner rim."
        elif self.image is not None and not self._cal_applies():
            text = (f"The scale was set on a {self.cal.width} x {self.cal.height} picture; this one is "
                    f"{self.image.shape[1]} x {self.image.shape[0]}. Calibrate again.")
        else:
            mm_px = self.cal.mm_per_pixel(self._dish_mm())
            part = core.DISH_PARTS[self._part()][0].lower()
            text = f"{mm_px:.4f} mm/px  ({part} {self.cal.dish_px:.0f} px = {self._dish_mm():g} mm"
            text += f", {'default' if self.cal.source == 'default' else 'set on ' + self.cal.source})" if self.cal.source else ")"
        self.scale_label.setText(text)
        self._fit_text(self.scale_label)
        self._fit_dish_window()
        self._refresh_formulas()

    def _set_dish_hint(self, text: str):
        """Instructions, shown in the Dish scale window only while calibrating or checking the dish."""
        show = bool(text) and (self._calibrating or self.check_dish_btn.isChecked())
        self.dish_hint.setText(text if show else "")
        self._fit_text(self.dish_hint)
        self.dish_hint.setVisible(show)
        self._fit_dish_window()

    def _fit_dish_window(self):
        """The Dish scale window is exactly as big as its content (it has no handles to resize it).  The old limits
        are lifted first, then the new size is set, then fixed: Windows refuses a resize that clashes with a fixed
        size still in force (the "Unable to set geometry" warning)."""
        window = self.dish_window
        layout = window.layout()
        layout.invalidate()
        layout.activate()
        size = layout.sizeHint().expandedTo(layout.minimumSize())
        window.setMinimumSize(0, 0)
        window.setMaximumSize(QWIDGETSIZE_MAX, QWIDGETSIZE_MAX)
        window.resize(size)
        window.setFixedSize(size)

    @staticmethod
    def _fit_text(label: QLabel):
        """A wrapped label of fixed width is as tall as its text needs (the fonts differ between computers, and
        the window around it follows its content, so a label that is too short would cut the text off)."""
        label.setMinimumHeight(label.heightForWidth(DISH_TEXT_WIDTH) if label.text() else 0)

    def _dish_px(self) -> float:
        return core.expected_dish_px(self.cal if self._cal_applies() else None, self.image.shape)

    def _dishes_key(self):
        return (self.rel, round(self._dish_px(), 1))

    def _dishes_known(self) -> bool:
        """The dishes of the picture on screen are known (found, or none there); False while they are being looked for."""
        return self.image is None or self._calibrating or self._dishes_key() in self._dish_cache

    def _detect_dishes(self):
        """Finds the round dishes of the picture on screen (the calibrated size); every dish gets a number.  The search
        runs on the io thread and is remembered per picture and dish size, so the window never waits for it."""
        if self.image is None or self._calibrating:
            self.dishes, self._dish_key = [], None
            return
        key = self._dishes_key()
        if key == self._dish_key:
            return
        self._dish_key = key
        if key in self._dish_cache:
            self.dishes = self._dish_cache[key]
            return
        self.dishes = []                                                # until the thread answers
        self._tok["dishes"] = self.io.submit(detect_job, self.image, self._dish_px(), self.rel, key)

    def _remember_dishes(self, key, dishes: list):
        self._dish_cache[key] = dishes
        while len(self._dish_cache) > 200:
            self._dish_cache.pop(next(iter(self._dish_cache)))
        if key == self._dish_key:
            self.dishes = dishes

    def _update_dish_overlay(self):
        """The calibration ring is hidden; "Check dish size" shows it so it can be dragged onto the dish."""
        self._detect_dishes()
        self._update_badge()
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
        self._update_badge()
        self.view.set_dish_visible(on)
        self.view.set_tool("rectangle" if on else "pan")      # Pan would move the picture; here a drag moves the ring
        if on:
            self._set_dish_hint(
                f"Drag the dashed ring onto the dish (middle button or Ctrl+drag moves the "
                f"image): if it fits the rim, the dish is the same size as when it was calibrated "
                f"({self.cal.dish_px:.0f} px across). To change the size drag its edge, hold D and move "
                f"the mouse, hold + or -, or right-click it to type a value; then Accept. Esc hides it.")
            self.view.setFocus()
        else:
            self._set_dish_hint("")

    def _start_calibration(self):
        if self._batch is not None:
            self._say("Measure All is running - stop it first (or wait for it) before calibrating.")
            return
        if self.image is None:
            self._say("Select an image first.")
            return
        self._show_dish()                                             # Accept and Cancel are in this window
        self._hide_dish_check()
        self.check_dish_btn.setEnabled(False)
        self._calibrating = True
        self._update_badge()
        self._cal_candidate = None
        self.view.set_picture(self.image, reset=False)                # the plain image, without any overlay
        self.view.set_layer(None)
        self.view.set_tool("circle")
        self.calibrate_btn.setEnabled(False)
        self.accept_cal_btn.setEnabled(False)
        self.accept_row.setVisible(True)
        self._fit_dish_window()
        self._set_dish_hint("CALIBRATING: drag from the dish centre to its inner rim. Then fine-tune the size: drag the "
                            "circle's edge, hold D and move the mouse (let go to set), hold + or -, or right-click the "
                            "circle to type it. Shift+drag moves the circle. Accept (Enter) saves. Esc cancels.")
        self.view.setFocus()

    def _on_shape_done(self, sel):
        if not self._calibrating or sel.tool != "circle":
            return
        self._cal_candidate = sel
        self.view.set_candidate(sel)
        self.accept_cal_btn.setEnabled(True)
        diameter = 2.0 * sel.data[2]
        self._say(f"Dish circle: {diameter:.0f} px across = {self._dish_mm():g} mm "
                  f"({self._dish_mm() / diameter:.4f} mm/px).  Fine-tune it, then Accept.")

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
            self, "Dish diameter", "Inner diameter of the dish circle, in image pixels:", diameter, 20.0, 20000.0, 1)
        if ok:
            self.view.set_ring_diameter(value)

    def _on_view_cancelled(self):
        if self._calibrating:
            self._end_calibration("Calibration cancelled.")
        self._hide_dish_check()

    def _on_view_confirmed(self):
        if self._calibrating and self._cal_candidate is not None:
            self._accept_calibration()

    def _accept_calibration(self):
        if not self._calibrating or self._cal_candidate is None:
            return
        cx, cy, r = self._cal_candidate.data
        self.scales.set(self._part(), core.Calibration(2.0 * r, self.image.shape[1], self.image.shape[0], (cx, cy),
                                                       self.rel, self._part()), self._dish_mm())
        self.cal, self.cal_source = self.scales.cal, "this program"
        self._save_calibration()
        where = "the Save folder" if self.save_dir else "this program (choose a Save folder to keep a copy with the results)"
        self._end_calibration(f"Dish scale accepted: {self.cal.mm_per_pixel(self._dish_mm()):.4f} mm/px (saved in {where})")

    def _end_calibration(self, message: str):
        self._calibrating = False
        self._update_badge()
        self._cal_candidate = None
        self.view.set_candidate(None)
        self.view.set_tool("pan")
        self.accept_row.setVisible(False)
        self._fit_dish_window()
        self.calibrate_btn.setEnabled(True)
        self._set_dish_hint("")
        if self.image is not None:                                    # back to what was on screen
            self.view.set_picture(self._saved if self._saved is not None else self.image, reset=False)
            if self._mask is not None:
                self.view.set_layer(core.overlay_layer(self._mask, self.params))
        self._update_scale_label()
        self._update_dish_overlay()
        self._say(message)

    # ---------------------------------------------------------------- the picture list and loading
    def _fill_list(self, names: list):
        keep = self.rel
        self.file_list.blockSignals(True)
        self.file_list.clear()
        for name in names:
            item = QListWidgetItem(name)
            item.setData(Qt.UserRole, name)
            item.setToolTip(os.path.join(self.image_dir, name))
            self._style_item(item, name in self.rows)
            self.file_list.addItem(item)
        self.file_list.blockSignals(False)
        self.count_label.setText(f"{len(names)} image(s)" if self.image_dir else "No folder chosen")
        self._update_measure_enabled()
        if keep and keep in names:
            self.file_list.blockSignals(True)
            self.file_list.setCurrentRow(names.index(keep))
            self.file_list.blockSignals(False)

    @staticmethod
    def _style_item(item: QListWidgetItem, measured: bool):
        item.setText(("✓  " if measured else "") + item.data(Qt.UserRole))
        item.setForeground(QColor(GOOD if measured else TEXT))

    def _mark_measured(self):
        for i in range(self.file_list.count()):
            item = self.file_list.item(i)
            self._style_item(item, item.data(Qt.UserRole) in self.rows)

    def _clear_picture(self):
        if self._calibrating:
            self._end_calibration("Calibration cancelled.")
        self.rel, self.image, self._mask, self._saved = "", None, None, None
        self._tok["load"] += 1
        self.view.set_picture(None)
        self.view.set_layer(None)
        self.file_list.blockSignals(True)
        self.file_list.clear()
        self.file_list.blockSignals(False)
        self._show_values()
        self._update_dish_overlay()
        self._update_scale_label()
        self._update_measure_enabled()

    def _on_item_changed(self, current, _previous):
        if current is None:
            return
        if self._calibrating:
            self._end_calibration("Calibration cancelled.")
        self._hide_dish_check()
        self.rel = current.data(Qt.UserRole)
        self._mask, self._saved = None, None
        self.view.set_layer(None)
        self._show_values()
        row = self._row_of(self.rel)
        if self.rel in self._cache:
            self._cache.move_to_end(self.rel)
            self.image = self._cache[self.rel]
            self._display(self._saved_overlay_for(self.rel))
            self._update_measure_enabled()
            return
        self.image = None
        self._update_measure_enabled()
        self.view.set_picture(None)
        self.view.set_placeholder("Loading…")
        path = os.path.join(self.image_dir, self.rel)
        self._tok["load"] = self.io.submit(load_job, path, self.rel, self._overlay_path(row))

    def _row_of(self, rel: str):
        """The CSV row of dish 1 of a measured picture (None when it was not measured)."""
        rows = self.rows.get(rel)
        return rows[0] if rows else None

    def _overlay_path(self, row) -> str:
        if row and row.get("Overlay file") and self.save_dir:
            return os.path.join(self.save_dir, row["Overlay file"])
        return ""

    def _saved_overlay_for(self, rel: str):
        """The image saved by an earlier Measure of ``rel`` (None when it was not measured or the file is gone)."""
        saved = self._saved_cache.get(rel)
        if saved is None:                                        # not read yet: (rare) from the file
            path = self._overlay_path(self._row_of(rel))
            if not path or not os.path.isfile(path):
                return None
            saved = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            self._remember_saved(rel, saved)
        return saved if saved is not None and self.image is not None and saved.shape == self.image.shape else None

    def _remember_saved(self, rel: str, saved):
        if saved is None:
            return
        self._saved_cache[rel] = saved
        self._saved_cache.move_to_end(rel)
        while len(self._saved_cache) > CACHE_PICTURES:
            self._saved_cache.popitem(last=False)

    def _display(self, saved=None):
        """The image on screen: what was saved when it was measured before, else the plain image."""
        self._saved = saved
        self._update_badge()
        self.view.set_picture(saved if saved is not None else self.image, reset=True)
        self.view.set_layer(None)
        self._update_scale_label()
        self._update_dish_overlay()
        self.view.setFocus()

    def _on_io_result(self, token: int, result):
        kind = result.get("kind")
        if kind == "scan":
            if token != self._tok["scan"] or result["folder"] != self.image_dir:
                return
            self.rows = group_rows(result["rows"])
            self._fill_list(result["names"])
            self._say(f"{len(result['names'])} image(s) found." if result["names"] else "No images found there.")
        elif kind == "rows":
            if token != self._tok["rows"] or result["save_dir"] != self.save_dir:
                return
            self.rows = group_rows(result["rows"])
            self._mark_measured()
            self._show_values()
        elif kind == "dishes":
            self._remember_dishes(result["key"], result["dishes"])       # also an answer for a picture left meanwhile
            self._update_badge()
        elif kind == "load":
            if token != self._tok["load"] or result["rel"] != self.rel:
                return
            self.image = result["image"]
            self._remember_saved(self.rel, result["saved"])
            self._cache[self.rel] = self.image
            while len(self._cache) > CACHE_PICTURES:
                self._cache.popitem(last=False)
            self._display(result["saved"])
            self._update_measure_enabled()

    def _on_io_failed(self, token: int, exc):
        if token == self._tok["load"]:
            self.view.set_picture(None)
            self.view.set_placeholder("")
            self._say(f"Could not open {self.rel}: {exc}", 10000)
        else:
            self._say(f"Error: {exc}", 10000)

    # ---------------------------------------------------------------- the results on screen
    def _show_values(self):
        """The four numbers of the image on screen (its saved values when it was measured, else dashes): on the
        image (top left) and in one line under it."""
        rows = self.rows.get(self.rel) if self.rel else None
        values = result_values(self.rel, rows[0] if rows else None)
        self.values = values                                                    # (dish 1 when there are several)
        if rows and self.image is not None:
            self.badge_panels = dish_panels(self.image.shape, rows)
        else:
            self.badge_panels = [(panel_rows({"Image Name": self.rel}, False), None, None)]
        if rows and len(rows) > 1:
            parts = [values["Image Name"]] + [
                f"{DISH_LABEL} {dish_number(r)}: {result_values(self.rel, r)['Fungus area (mm2)']} mm\u00b2, "
                f"{result_values(self.rel, r)['Fungus %']}" for r in rows]
        else:
            parts = [values["Image Name"]] + [f"{label} {values[key]}" for label, key in RESULT_ROWS[1:]]
        self.result_note.setText("   |   ".join(parts) if self.rel else "")
        self.result_note.setToolTip(self.result_note.text())
        self._update_badge()
        self._refresh_formulas()

    def _update_badge(self):
        """The panels cover the picture, so they step aside while the dish circle is being set; a saved overlay has
        them (and the dish circles) drawn on it already."""
        busy = self._calibrating or self.check_dish_btn.isChecked()
        burned_in = self._saved is not None
        show = bool(self.rel) and self.image is not None and not busy and not burned_in
        found = bool(self.dishes)
        measured = bool(self.rows.get(self.rel))
        waiting = show and not measured and not self._dishes_known()                            # being looked for
        self.view.set_badges(self.badge_panels if show and (measured or not found) and not waiting else None)
        self.view.set_dishes([(d.number, d.cx, d.cy, d.outer) for d in self.dishes] if show and found else [])

    # ---------------------------------------------------------------- the formulas
    def _show_formulas(self):
        if self.formulas is None:
            self.formulas = FormulasWindow(self)
        self._refresh_formulas(force=True)
        self.formulas.show()
        self.formulas.raise_()
        self.formulas.activateWindow()

    def _refresh_formulas(self, force: bool = False):
        """Fills the Formulas window (when it is open) with the numbers of the image on screen."""
        window = self.formulas
        if window is None or not (force or window.isVisible()):
            return
        area, row = None, self._row_of(self.rel)
        if row:
            try:
                area = int(float(row.get("Fungus area (px)")))
            except (TypeError, ValueError):
                area = None
        elif self._mask is not None:
            area = int(np.count_nonzero(self._mask))
        cal = self.cal if self._cal_applies() else None
        shown = f"{self.rel} - " if self.rel else ""
        several = len(self.rows.get(self.rel) or []) > 1
        note = (shown + (("numbers are for Dish 1 (of several)." if several else "numbers are for the measured fungus area.")
                         if area is not None else
                         "press Measure to fill in the numbers.")
                + ("" if cal is not None else " No dish scale for this image size: set it in Tools > Dish Scale "
                                              "to get mm, cm\u00b2 and Fungus %."))
        window.show_sections(core.formula_sections(area, cal, self._dish_mm(), self.params,
                                                   self._model_formula_rows(area), "Fungus %"), note)

    def _model_formula_rows(self, area) -> list:
        """Section 1 of the formulas: how the model finds the colony (instead of the threshold of Fungus Area Measure)."""
        cfg = self.predictor.cfg if self.predictor is not None else None
        model = f"{self.model_name}: {cfg.arch}" if cfg else (self.model_name or "no model chosen yet")
        return [
            ("Image", "shrunk to 1,400 px wide (the working size)", ""),
            ("Model", "trained U-Net; the image is shrunk so that its long side is the size it was trained with",
             f"{model}, long side {cfg.long_side} px" if cfg else model),
            ("Probability", "the model gives every pixel a probability of being fungus", ""),
            ("Threshold", "fungus = probability \u2265 threshold", f"\u2265 {cfg.threshold:g}" if cfg else ""),
            ("Cleaning", "post-processing of the blobs",
             POST_MODES.get(cfg.postprocess, cfg.postprocess) if cfg else ""),
            ("Area (px)", "number of pixels in the final mask", f"{area:,} px" if area is not None else ""),
        ]

    # ---------------------------------------------------------------- measuring
    def measure(self):
        if self._measuring:
            return
        problem = self._problem()
        if problem:
            self._say(problem, 8000)
            return
        self._measuring = True
        self._update_measure_enabled()
        self._say(f"Measuring {self.rel}…", 0)
        applog.watch(f"Measure {self.rel} ({self.image.shape[1]}x{self.image.shape[0]}, model {self.model_name})")
        cal = self.cal if self._cal_applies() else None
        known = self._dish_cache.get(self._dishes_key())                  # None: not found yet, the job finds them
        self.engine.submit(measure_job, self.predictor, self.image, self.rel, cal, self._dish_mm(), self.params,
                           self.save_dir, self.model_name, None if known is None else list(known))

    def _problem(self) -> str:
        if self._calibrating:
            return "Finish the dish calibration first (Accept or Cancel in the Dish scale window)."
        if not self.model_file:
            return "Choose a model first."
        if self.predictor is None:
            return "The model is still loading - try again in a moment."
        if not self.image_dir or not self.rel:
            return "Choose the Image folder and click an image first."
        if self.image is None:
            return "The image is still loading."
        if not self.save_dir:
            return "Choose the Save folder first (fungus_area.csv and the overlays are saved there)."
        return ""

    def _on_engine_result(self, token: int, result):
        kind = result.get("kind")
        if kind == "model":
            if token != self._tok["model"] or result["path"] != self.model_file:
                return
            self.predictor = result["predictor"]
            applog.write(f"Model loaded: {self.model_name} ({result['arch']}, {result['device']})")
            self._update_measure_enabled()
            self.model_label.setText(f"Model Loaded ({result['arch']}, {result['device']})")
            self.model_label.setStyleSheet(f"color:{GOOD};")
            self._refresh_formulas()
        elif kind == "batch":
            self._batch_result(result)
        elif kind == "measure":
            applog.unwatch(f"Measured {result['rel']}: {result['dishes']} dish(es), {result['area_px']:,} px"
                           + (f"; {result['error']}" if result["error"] else ""))
            self._measuring = False
            self._update_measure_enabled()
            self._store_result(result)
            if result["error"]:
                self._say(result["error"], 10000)
            elif not result["has_scale"]:
                self._say("No dish scale for this image size - only pixels were saved. Set it in Tools > Dish Scale.",
                          10000)
            elif not result["found"]:
                self._say(f"{result['rel']}: no round dish of the calibrated size was found, so the whole picture was "
                          f"measured as one dish. If it shows several dishes, calibrate on one of them "
                          f"(Tools > Dish Scale) so the program knows their size.", 12000)
            elif result["cut"]:
                numbers = ", ".join(str(n) for n in result["cut"])
                self._say(f"{result['rel']} measured. Dish {numbers} runs off the edge of the picture, so its numbers may "
                          f"be incomplete (its panel says cut off).", 12000)
            else:
                count = f" ({result['dishes']} dishes)" if result["dishes"] > 1 else ""
                self._say(f"{result['rel']} measured{count} and added to {os.path.join(self.save_dir, CSV_NAME)}")

    def _store_result(self, result, shape=None):
        """What a finished measurement changes in the window: its rows, saved overlay, dishes and (if it is the image
        on screen) the outline and numbers.  ``shape`` = the size of an image that is not the one on screen."""
        rel = result["rel"]
        self.rows[rel] = result["rows"]
        self._remember_saved(rel, result["saved"])
        if rel == self.rel and not self._calibrating and self.image is not None:
            self._remember_dishes(self._dishes_key(), result["found_dishes"])
        elif shape is not None and rel != self.rel:
            self._remember_dishes((rel, round(core.expected_dish_px(self.cal, shape), 1)), list(result["found_dishes"]))
        self._mark_measured()
        if rel == self.rel:
            self._mask, self._saved = result["mask"], None
            if not self._calibrating:
                self.view.set_picture(self.image, reset=False)
                self.view.set_layer(result["layer"])
            self._show_values()

    # ---------------------------------------------------------------- Measure All
    def _batch_problem(self) -> str:
        if self._calibrating:
            return "Finish the dish calibration first (Accept or Cancel in the Dish scale window)."
        if not self.model_file:
            return "Choose a model first."
        if self.predictor is None:
            return "The model is still loading - try again in a moment."
        if not self.image_dir or not self.file_list.count():
            return "Choose an Image folder with images in it first."
        if not self.save_dir:
            return "Choose the Save folder first (fungus_area.csv and the overlays are saved there)."
        return ""

    def _lock_inputs(self, locked: bool):
        """The folders, the model and the dish scale stay as they are while Measure All runs."""
        for widget in (self.model_box, self.model_browse, self.image_edit, self.save_edit, *self._browse_buttons,
                       self.act_images, self.act_save, self.act_models, self.act_dish):
            widget.setEnabled(not locked)
        if self.dish_window.isVisible() and locked:
            self.dish_window.hide()

    def measure_all(self):
        """Measures every image of the Image folder, one after the other.  While it runs the button reads Stop."""
        if self._batch is not None:
            self._stop_batch()
            return
        if self._measuring:
            return
        problem = self._batch_problem()
        if problem:
            self._say(problem, 8000)
            return
        names = [self.file_list.item(i).data(Qt.UserRole) for i in range(self.file_list.count())]
        self._batch = {"names": names, "i": 0, "token": None, "stop": False, "failed": [], "no_scale": 0, "cut": [],
                       "error": "", "done": 0, "cal": self.cal, "dish_mm": self._dish_mm(),
                       "params": copy.copy(self.params), "model": self.model_name, "save_dir": self.save_dir,
                       "image_dir": self.image_dir}
        self._measuring = True
        applog.write(f"Measure All started: {len(names)} image(s), model {self.model_name}, Save folder {self.save_dir}")
        self.measure_all_btn.setText("Stop")
        self.progress.setRange(0, len(names))
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self._lock_inputs(True)
        self._update_measure_enabled()
        self._batch_next()

    def _stop_batch(self):
        b = self._batch
        if b is not None and not b["stop"]:
            b["stop"] = True
            self.measure_all_btn.setText("Stopping…")
            self._update_measure_enabled()
            self._say("Stopping after the image that is being measured…", 0)

    def _batch_next(self):
        b = self._batch
        if b["stop"] or b["error"] or b["i"] >= len(b["names"]):
            self._batch_finished()
            return
        rel = b["names"][b["i"]]
        applog.watch(f"Measure All: {rel} ({b['i'] + 1} of {len(b['names'])})", 120.0)
        self.progress.setValue(b["i"])
        self._say(f"Measure All: measuring {rel} ({b['i'] + 1} of {len(b['names'])})…", 0)
        b["token"] = self.engine.submit(batch_job, self.predictor, os.path.join(b["image_dir"], rel), rel, b["cal"],
                                        b["dish_mm"], b["params"], b["save_dir"], b["model"])
        if b["token"] == -1:                                    # the window is closing
            self._batch = None

    def _batch_result(self, result):
        b = self._batch
        if b is None:
            return
        applog.unwatch()
        b["i"] += 1
        b["done"] += 1
        self._store_result(result, result["shape"])
        if not result["has_scale"]:
            b["no_scale"] += 1
        if result["cut"]:
            b["cut"].append(result["rel"])
        if result["error"]:
            b["error"] = result["error"]
        self.progress.setValue(b["i"])
        self._batch_next()

    def _batch_failed(self, exc):
        b = self._batch
        b["failed"].append((b["names"][b["i"]], exc))
        b["i"] += 1
        self.progress.setValue(b["i"])
        self._batch_next()

    def _batch_finished(self):
        b, self._batch = self._batch, None
        applog.unwatch(f"Measure All ended: {b['done']} of {len(b['names'])} measured"
                       + (", stopped by the user" if b["stop"] else "") + (f", {len(b['failed'])} failed" if b["failed"] else "")
                       + (f", error: {b['error']}" if b["error"] else ""))
        self._measuring = False
        self.progress.setVisible(False)
        self.measure_all_btn.setText("Measure All")
        self._lock_inputs(False)
        self._update_measure_enabled()
        self._mark_measured()
        self._refresh_formulas()
        total = len(b["names"])
        if b["error"]:
            self._say(b["error"].replace("press Measure again", "press Measure All again")
                      + f" ({b['done']} of {total} images were measured before that.)", 15000)
            return
        text = f"Measure All: {b['done']} of {total} images measured and added to {os.path.join(b['save_dir'], CSV_NAME)}"
        if b["stop"]:
            text = f"Measure All stopped: {b['done']} of {total} images measured and added to {CSV_NAME}"
        if b["no_scale"]:
            text += f". {b['no_scale']} had no dish scale for their size (only pixels saved: Tools > Dish Scale)"
        if b["cut"]:
            text += f". {len(b['cut'])} with a dish or colony cut off by the image edge (their numbers may be incomplete)"
        if b["failed"]:
            names = ", ".join(rel for rel, _ in b["failed"][:3]) + (" …" if len(b["failed"]) > 3 else "")
            text += f". {len(b['failed'])} failed ({names}): {b['failed'][0][1]}"
        self._say(text, 20000)

    def _on_engine_failed(self, token: int, exc):
        applog.unwatch()
        applog.error("A background job failed", exc)
        if self._batch is not None and token == self._batch["token"]:
            self._batch_failed(exc)
            return
        if token == self._tok["model"]:
            self._forget_model()
            self.model_label.setText(f"Could not load the model: {exc}")
            self.model_label.setStyleSheet(f"color:{WARN};")
            return
        self._measuring = False
        self._update_measure_enabled()
        self._say(f"Measuring failed: {exc}", 10000)

    # ---------------------------------------------------------------- overlay
    def _overlay_changed(self):
        w = self.overlay_window
        self.params.opacity = w.spin.value()
        self.params.color = w.color.currentText()
        self.params.outline_only = w.outline.isChecked()
        if self._mask is not None and self.image is not None and not self._calibrating:
            self.view.set_layer(core.overlay_layer(self._mask, self.params))

    def closeEvent(self, event):
        applog.write("The window is being closed" + (" while Measure All was running" if self._batch is not None else "")
                     + (" while an image was being measured" if self._measuring and self._batch is None else ""))
        if self._batch is not None:
            self._batch["stop"] = True
        self.cfg.setValue("geometry", self.saveGeometry())
        self.cfg.setValue("params", json.dumps({"opacity": self.params.opacity, "color": self.params.color,
                                                "outline_only": self.params.outline_only}))
        for window in (self.overlay_window, self.dish_window, self.help_window, self.formulas):
            if window is not None:
                window.close()
        if getattr(sys, "frozen", False):
            # Whatever blocks while the program shuts down (a thread still inside PyTorch, say), the process ends
            # after a few seconds: a copy left running in the background would hold the model and slow the next start.
            import threading
            watchdog = threading.Timer(8.0, lambda: (applog.write("Shutdown took too long: the process was ended"),
                                                     applog.finish(0), os._exit(0)))
            watchdog.daemon = True
            watchdog.start()
        for worker in (self.io, self.engine):
            worker.shutdown()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    apply_dark_theme(app)
    window = MainWindow()
    window.show()
    code = app.exec_()
    applog.finish(code)
    if getattr(sys, "frozen", False):
        # A measuring thread may still be inside PyTorch: end the process now so that no copy of the program is left
        # running in the background (a second start would then compete with it).
        window.cfg.sync()
        sys.stdout and sys.stdout.flush()
        os._exit(code)
    sys.exit(code)
