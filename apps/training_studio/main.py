"""Fungus Training Studio - trains a U-Net on the masks collected by the measuring program.

Laid out like the HSLab deep-learning workflow:
    Pipeline            Data | Preprocess | Split | Models
    Evaluate & Predict  Log | Summary | Runs | Training | Prediction | Predict
Run:  run_training.bat   (or  funlab\\Scripts\\python -m apps.training_studio)
"""
import html
import os
import sys
import threading
import time
import traceback

import cv2
import numpy as np
from PyQt5.QtCore import QPointF, QRectF, QSettings, Qt, QThread, QUrl, pyqtSignal
from PyQt5.QtGui import QColor, QCursor, QDesktopServices, QFont, QPainter, QPen
from PyQt5.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
    QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox,
    QListWidget, QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget,
    QToolButton, QToolTip, QVBoxLayout, QWidget)

from fungus import core, train as ft
from fungus.ui.image_view import ImageView
from fungus.ui.theme import ACCENT, BG, BORDER, DIM, TEXT, WARN, apply_dark_theme, dark_title_bar
from fungus.utils import settings as _settings

SET_COLORS = {"train": "#89d185", "val": "#d7ba7d", "test": "#569cd6", "held-out": "#c586c0"}
TAB_STYLE = f"""
QTabWidget::pane {{ border:1px solid #3c3c3c; top:-1px; }}
QTabBar::tab {{ background:#2d2d2d; color:{DIM}; padding:6px 16px; border:1px solid #3c3c3c; border-bottom:0;
               margin-right:2px; }}
QTabBar::tab:selected {{ background:{BG}; color:#ffffff; border-top:2px solid {ACCENT}; }}
QTabBar::tab:hover {{ color:#ffffff; }}
QToolButton#info {{ border:1px solid {BORDER}; border-radius:9px; min-width:16px; max-width:16px; min-height:16px;
                   max-height:16px; padding:0; color:{DIM}; font-size:10px; font-weight:bold; background:transparent; }}
QToolButton#info:hover {{ color:#ffffff; border-color:{ACCENT}; }}
QProgressBar {{ border:1px solid {BORDER}; border-radius:3px; text-align:center; background:{BG}; height:16px; }}
QProgressBar::chunk {{ background:{ACCENT}; }}
QPlainTextEdit {{ background:{BG}; border:1px solid #3c3c3c; font-family:Consolas, monospace; }}
"""


def make_settings() -> QSettings:
    return _settings.make_settings("Train", "fungus_train.ini")


def info_icon(text: str = "") -> QToolButton:
    """A small (i); the text is behind the icon, not in the layout.  Hover or click it to read it."""
    btn = QToolButton()
    btn.setObjectName("info")
    btn.setText("i")
    btn.setCursor(Qt.PointingHandCursor)
    btn.setToolTip(text)
    btn.clicked.connect(lambda: QToolTip.showText(QCursor.pos(), btn.toolTip(), btn))
    return btn


def rich(notes: list) -> str:
    """[(name, explanation), ...] -> one tooltip that explains each item of a group."""
    return "".join(f"<p style='margin:0 0 5px 0'><b>{html.escape(n)}</b>: {html.escape(t).replace(chr(10), '<br>')}</p>"
                   for n, t in notes if t)


class Form(QGridLayout):
    """label | control rows.  One (i) at the top explains every setting of the group."""

    def __init__(self, title: str = ""):
        super().__init__()
        self.setHorizontalSpacing(8)
        self.setVerticalSpacing(7)
        self.setColumnStretch(1, 1)
        self._row = 0
        self._notes = []
        self._info = None
        if title:
            self.addWidget(QLabel(f"<b>{html.escape(title)}</b>"), 0, 0, 1, 2)
            self._info = info_icon()
            self.addWidget(self._info, 0, 2)
            self._row = 1

    def add(self, label: str, widget, info: str = ""):
        if label:
            self.addWidget(QLabel(label), self._row, 0)
        if isinstance(widget, QWidget):
            self.addWidget(widget, self._row, 1)
        else:
            self.addLayout(widget, self._row, 1)
        if info:
            name = label or (widget.text() if isinstance(widget, QCheckBox) else "")
            self._notes.append((name, info))
            if self._info is not None:
                self._info.setToolTip(rich(self._notes))
        self._row += 1


def fit_height(table: QTableWidget) -> None:
    """Exactly tall enough for its header and rows (whatever the screen scaling), so no row is hidden."""
    table.setFixedHeight(table.horizontalHeader().height() + table.verticalHeader().length() + 6)


def fit_width(table: QTableWidget) -> None:
    """Wide enough for every column, so the picture next to the table gets the rest of the window."""
    total = sum(table.columnWidth(c) for c in range(table.columnCount())) + table.verticalScrollBar().sizeHint().width() + 6
    table.setFixedWidth(total)


def make_table(headers: list, stretch_last: bool = False) -> QTableWidget:
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().setVisible(False)
    t.setSelectionBehavior(QAbstractItemView.SelectRows)
    t.setSelectionMode(QAbstractItemView.SingleSelection)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.setAlternatingRowColors(True)
    t.horizontalHeader().setStretchLastSection(stretch_last)
    return t


def set_cell(table: QTableWidget, row: int, col: int, text, align=Qt.AlignLeft, color: str | None = None) -> None:
    item = QTableWidgetItem(str(text))
    item.setTextAlignment(align | Qt.AlignVCenter)
    if color:
        item.setForeground(QColor(color))
    table.setItem(row, col, item)


def fit_columns(table: QTableWidget, pad: int = 14) -> None:
    table.resizeColumnsToContents()
    for c in range(table.columnCount()):
        table.setColumnWidth(c, table.columnWidth(c) + pad)


def fmt(value, digits: int = 3) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return ""


# =================================================================================================== background
class BackgroundJob(QThread):
    """Runs ``fn(job)`` off the window thread.  ``fn`` reports through job.log / job.progress / job.epoch."""
    log = pyqtSignal(str)
    progress = pyqtSignal(int, int)
    epoch = pyqtSignal(dict)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn
        self.stop_event = threading.Event()

    def run(self):
        try:
            result = self.fn(self)
        except BaseException as exc:                                  # reported in the window, never lost
            self.log.emit(traceback.format_exc())
            self.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.done.emit(result)


# =================================================================================================== curves
class CurveChart(QWidget):
    """A small line chart (epoch on x) - painted here so no plotting package is needed."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.title = title
        self.series = {}                      # name -> (ys, colour)
        self.setMinimumSize(280, 190)

    def set_series(self, series: dict) -> None:
        self.series = series
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(BG))
        p.setPen(QColor(TEXT))
        p.setFont(QFont(self.font().family(), 9, QFont.Bold))
        p.drawText(10, 18, self.title)
        left, top, right, bottom = 48, 30, 14, 28
        plot = QRectF(left, top, max(10, self.width() - left - right), max(10, self.height() - top - bottom))
        p.setPen(QPen(QColor("#3c3c3c")))
        p.drawRect(plot)
        values = [v for ys, _ in self.series.values() for v in ys]
        if not values:
            p.setPen(QColor(DIM))
            p.drawText(plot, Qt.AlignCenter, "No epochs yet")
            return
        n = max(len(ys) for ys, _ in self.series.values())
        lo, hi = min(values), max(values)
        if hi - lo < 1e-9:
            lo, hi = lo - 0.5, hi + 0.5
        pad = (hi - lo) * 0.06
        lo, hi = lo - pad, hi + pad

        def pt(i, v):
            x = plot.left() + (plot.width() * (i / max(1, n - 1)) if n > 1 else plot.width() / 2)
            return QPointF(x, plot.bottom() - (v - lo) / (hi - lo) * plot.height())

        p.setPen(QColor(DIM))
        p.setFont(QFont(self.font().family(), 8))
        for k in range(5):
            v = lo + (hi - lo) * k / 4
            y = plot.bottom() - plot.height() * k / 4
            p.drawText(QRectF(0, y - 8, left - 6, 16), Qt.AlignRight | Qt.AlignVCenter, f"{v:.2f}")
            p.setPen(QPen(QColor("#2d2d2d")))
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            p.setPen(QColor(DIM))
        p.drawText(QRectF(plot.left(), plot.bottom() + 4, plot.width(), 16), Qt.AlignLeft, "1")
        p.drawText(QRectF(plot.left(), plot.bottom() + 4, plot.width(), 16), Qt.AlignRight, f"epoch {n}")
        x = plot.left() + 8
        for name, (ys, color) in self.series.items():
            p.setPen(QPen(QColor(color), 2))
            for i in range(1, len(ys)):
                p.drawLine(pt(i - 1, ys[i - 1]), pt(i, ys[i]))
            if len(ys) == 1:
                p.drawPoint(pt(0, ys[0]))
            p.setPen(QColor(color))
            p.drawText(QPointF(x, plot.top() + 14), "● " + name)
            x += 110


# =================================================================================================== fine-tune dialog
class FineTuneDialog(QDialog):
    """Choose what to fine-tune on; shows exactly what is trained, what is frozen and where the result goes."""

    DEFAULT_LR = {"decoder": 1e-3, "all": 1e-4}

    def __init__(self, parent, run_name: str, dataset_dir: str, start_dir):
        super().__init__(parent)
        self.setWindowTitle("Fine-tune a run")
        self.start_dir = start_dir
        self.setMinimumWidth(520)
        form = Form("Fine-tune settings")
        form.add("Run", QLabel(f"<b>{run_name}</b>"))
        self.data_edit = QLineEdit(dataset_dir)
        self.data_edit.setPlaceholderText("The dataset folder with the new pictures")
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.data_edit, 1)
        row.addWidget(browse)
        form.add("New data", row, "Choose the dataset folder that holds the new pictures (a 'dataset' folder written by "
                                  "the measuring program).  The new run is split and evaluated on these pictures.")
        self.mode = QComboBox()
        for key, text in ft.FINE_TUNE_MODES.items():
            self.mode.addItem(text, key)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        form.add("Layers", self.mode, "Decoder only: the encoder keeps what it learned and only the decoder adapts "
                                      "(default; right for a small new dataset).\nEntire network: everything is "
                                      "updated (for large changes, such as another camera or lighting).")
        self.lr = QDoubleSpinBox()
        self.lr.setDecimals(5)
        self.lr.setRange(0.00001, 0.1)
        self.lr.setSingleStep(0.0001)
        self.lr.setValue(self.DEFAULT_LR["decoder"])
        form.add("Learning rate", self.lr, "Suggested: 0.001 for the decoder only, 0.0001 for the entire network.")
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 1000)
        self.epochs.setValue(30)
        form.add("Epochs", self.epochs)
        self.name = QLineEdit(f"{run_name}_finetune")
        form.add("New run name", self.name, "The result is a new run folder.  The original run is never changed.")
        self.config_box = QLabel()
        self.config_box.setWordWrap(True)
        self.config_box.setStyleSheet(f"color:{DIM}; border:1px solid #3c3c3c; padding:8px;")
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        ok = QPushButton("Start fine-tuning")
        ok.setObjectName("accept")
        ok.clicked.connect(self.accept)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        buttons.addWidget(ok)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.config_box)
        lay.addLayout(buttons)
        self._mode_changed()

    def _browse(self):
        path = QFileDialog.getExistingDirectory(self, "Dataset folder with the new pictures", self.start_dir())
        if path:
            self.data_edit.setText(os.path.normpath(path))

    def _mode_changed(self):
        mode = self.mode.currentData()
        self.lr.setValue(self.DEFAULT_LR[mode])
        trainable = "decoder and output layer" if mode == "decoder" else "the entire network"
        frozen = "encoder" if mode == "decoder" else "nothing"
        self.config_box.setText(f"Trainable: {trainable}\nFrozen: {frozen}\nOriginal model: preserved (never "
                                f"overwritten)\nOutput: a new run, evaluated on the same new test pictures as the original")

    def values(self) -> dict:
        return {"dataset": self.data_edit.text().strip(), "mode": self.mode.currentData(), "lr": self.lr.value(),
                "epochs": self.epochs.value(), "name": self.name.text().strip()}


# =================================================================================================== the window
class TrainWindow(QMainWindow):
    PRED_TAB, VIZ_TAB, PREDICT_TAB = 4, 5, 6

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Fungus Training Pipeline")
        self.cfg = make_settings()
        self.samples, self.split, self.notes = [], {}, []
        self.dataset_dir, self.runs_dir = "", ""
        self.job = None
        self.current_run = ""                     # the folder shown in Summary / Training / Prediction
        self.training_run = ""
        self._predictor, self._predictor_path = None, ""
        self._pred_rows = []
        self._runs = []
        self._bundle = None
        self._viz_dirty = True
        self._building = True
        self.setStyleSheet(TAB_STYLE)
        self.resize(1500, 880)

        top = QTabWidget()
        self.top_tabs = top
        top.addTab(self._build_pipeline(), "Pipeline")
        top.addTab(self._build_evaluate(), "Evaluate && Predict")
        self.setCentralWidget(top)
        self.statusBar().showMessage("Choose the dataset folder.")
        self._load_settings()
        self._building = False
        self._update_device_label()
        self._refresh_buttons()

    # ------------------------------------------------------------------ settings and folders
    def _remembered(self, key: str) -> str:
        path = str(self.cfg.value(key, "") or "")
        return path if os.path.isdir(path) else ""

    def _start_dir(self, key: str):
        return lambda: self._remembered(key) or os.path.expanduser("~")

    def _choose_folder(self, title: str, key: str, edit: QLineEdit):
        path = QFileDialog.getExistingDirectory(self, title, self._start_dir(key)())
        if path:
            edit.setText(os.path.normpath(path))
            edit.editingFinished.emit()

    def _load_settings(self):
        c = self.cfg
        geometry = c.value("geometry")
        if geometry:
            self.restoreGeometry(geometry)

        def num(key, default, cast):
            try:
                return cast(c.value(key, default))
            except (TypeError, ValueError):
                return default

        def flag(key, default):
            return str(c.value(key, "1" if default else "0")) != "0"
        d = ft.TrainConfig()
        self.only_checked.setChecked(flag("only_checked", d.only_checked))
        self.long_side.setValue(num("long_side", d.long_side, int))
        self.patch.setCurrentText(str(num("patch", d.patch, int)))
        self.patches_per_image.setValue(num("patches_per_image", d.patches_per_image, int))
        for name, default in (("flip", d.aug_flip), ("rotate", d.aug_rotate), ("scale", d.aug_scale),
                              ("color", d.aug_color), ("noise", d.aug_noise)):
            self.aug[name].setChecked(flag(f"aug_{name}", default))
        self.group_size.setValue(num("group_size", d.group_size, int))
        self.val_pct.setValue(num("val_pct", int(d.val_frac * 100), int))
        self.test_pct.setValue(num("test_pct", int(d.test_frac * 100), int))
        self.seed.setValue(num("seed", d.seed, int))
        self._select_data(self.arch, str(c.value("arch", d.arch)))
        self.pretrained.setChecked(flag("pretrained", d.pretrained))
        self.epochs.setValue(num("epochs", d.epochs, int))
        self.batch.setValue(num("batch", d.batch, int))
        self.workers.setValue(num("workers", d.workers, int))
        self.lr.setValue(num("lr", d.lr, float))
        self.patience.setValue(num("patience", d.patience, int))
        self.threshold.setValue(num("threshold", d.threshold, float))
        self._select_data(self.post, str(c.value("postprocess", d.postprocess)))

    def _save_settings(self):
        if self._building:
            return
        cfg = self.make_config()
        c = self.cfg
        for key, value in (("only_checked", int(cfg.only_checked)), ("long_side", cfg.long_side), ("patch", cfg.patch),
                           ("patches_per_image", cfg.patches_per_image), ("aug_flip", int(cfg.aug_flip)),
                           ("aug_rotate", int(cfg.aug_rotate)), ("aug_scale", int(cfg.aug_scale)),
                           ("aug_color", int(cfg.aug_color)), ("aug_noise", int(cfg.aug_noise)),
                           ("group_size", cfg.group_size), ("val_pct", self.val_pct.value()),
                           ("test_pct", self.test_pct.value()), ("seed", cfg.seed), ("arch", cfg.arch),
                           ("pretrained", int(cfg.pretrained)), ("epochs", cfg.epochs), ("batch", cfg.batch), ("workers", cfg.workers),
                           ("lr", cfg.lr), ("patience", cfg.patience), ("threshold", cfg.threshold),
                           ("postprocess", cfg.postprocess)):
            c.setValue(key, value)

    @staticmethod
    def _select_data(combo: QComboBox, data) -> None:
        i = combo.findData(data)
        if i >= 0:
            combo.setCurrentIndex(i)

    def make_config(self) -> ft.TrainConfig:
        return ft.TrainConfig(
            only_checked=self.only_checked.isChecked(), group_size=self.group_size.value(),
            val_frac=self.val_pct.value() / 100.0, test_frac=self.test_pct.value() / 100.0, seed=self.seed.value(),
            long_side=self.long_side.value(), patch=int(self.patch.currentText()),
            patches_per_image=self.patches_per_image.value(), aug_flip=self.aug["flip"].isChecked(),
            aug_rotate=self.aug["rotate"].isChecked(), aug_scale=self.aug["scale"].isChecked(),
            aug_color=self.aug["color"].isChecked(), aug_noise=self.aug["noise"].isChecked(),
            arch=self.arch.currentData(), pretrained=self.pretrained.isChecked(), epochs=self.epochs.value(),
            batch=self.batch.value(), workers=self.workers.value(), lr=self.lr.value(), patience=self.patience.value(),
            threshold=self.threshold.value(), postprocess=self.post.currentData())

    def apply_config(self, cfg: ft.TrainConfig) -> None:
        """Puts the settings of a run back into the controls (Re-train)."""
        self._building = True
        self.only_checked.setChecked(cfg.only_checked)
        self.long_side.setValue(cfg.long_side)
        self.patch.setCurrentText(str(cfg.patch))
        self.patches_per_image.setValue(cfg.patches_per_image)
        for name, value in (("flip", cfg.aug_flip), ("rotate", cfg.aug_rotate), ("scale", cfg.aug_scale),
                            ("color", cfg.aug_color), ("noise", cfg.aug_noise)):
            self.aug[name].setChecked(value)
        self.group_size.setValue(cfg.group_size)
        self.val_pct.setValue(int(round(cfg.val_frac * 100)))
        self.test_pct.setValue(int(round(cfg.test_frac * 100)))
        self.seed.setValue(cfg.seed)
        self._select_data(self.arch, cfg.arch)
        self.pretrained.setChecked(cfg.pretrained)
        self.epochs.setValue(cfg.epochs)
        self.batch.setValue(cfg.batch)
        self.workers.setValue(cfg.workers)
        self.lr.setValue(cfg.lr)
        self.patience.setValue(cfg.patience)
        self.threshold.setValue(cfg.threshold)
        self._select_data(self.post, cfg.postprocess)
        self._building = False
        self._save_settings()

    # ================================================================== PIPELINE
    def _build_pipeline(self) -> QTabWidget:
        tabs = QTabWidget()
        self.pipe_tabs = tabs
        tabs.addTab(self._build_data(), "Data && Calibration")
        tabs.addTab(self._build_preprocess(), "Preprocess")
        tabs.addTab(self._build_split(), "Split")
        tabs.addTab(self._build_models(), "Models")
        return tabs

    # ---- Data
    def _build_data(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        row = QHBoxLayout()
        row.addWidget(QLabel("Dataset folder"))
        self.data_edit = QLineEdit()
        self.data_edit.setPlaceholderText("The 'dataset' folder (images, masks and manifest.csv)")
        self.data_edit.editingFinished.connect(lambda: self.set_dataset(self.data_edit.text().strip()))
        browse = QPushButton("Browse…")
        browse.clicked.connect(lambda: self._choose_folder("Dataset folder", "dataset_dir", self.data_edit))
        self.only_checked = QCheckBox("Only pictures with checked = 1")
        self.only_checked.toggled.connect(lambda _=None: self.set_dataset(self.dataset_dir, force=True))
        row.addWidget(self.data_edit, 1)
        row.addWidget(browse)
        row.addWidget(self.only_checked)
        row.addWidget(info_icon("The measuring program writes every accepted outline to <Save folder>/dataset with a "
                                "manifest.csv.  Set checked to 0 in the manifest for an outline you do not trust and "
                                "it is left out of training."))
        lay.addLayout(row)
        split = QSplitter(Qt.Horizontal)
        self.data_table = make_table(["Picture", "Method", "Area px", "Group", "Set"])
        self.data_table.itemSelectionChanged.connect(self._show_sample)
        split.addWidget(self.data_table)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.data_view = ImageView()
        self.data_view.set_tool("pan")
        self.data_view.set_placeholder("Select a picture to see its mask")
        rl.addWidget(self.data_view, 1)
        self.data_caption = QLabel("")
        self.data_caption.setStyleSheet(f"color:{DIM};")
        rl.addWidget(self.data_caption)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([460, 900])
        lay.addWidget(split, 1)
        self.data_summary = QLabel("No dataset chosen.")
        self.data_summary.setWordWrap(True)
        lay.addWidget(self.data_summary)
        self.data_notes = QLabel("")
        self.data_notes.setWordWrap(True)
        self.data_notes.setStyleSheet(f"color:{WARN};")
        lay.addWidget(self.data_notes)
        return page

    def set_dataset(self, path: str, force: bool = False) -> None:
        path = os.path.normpath(path) if path else ""
        if self._building:
            return
        if path == self.dataset_dir and not force:
            return
        self.dataset_dir = ""
        self.samples, self.split, self.notes = [], {}, []
        self.data_edit.setText(path)
        if not path:
            self._fill_data()
            return
        try:
            self.samples, self.notes = ft.load_samples(path, self.only_checked.isChecked())
        except (OSError, ValueError) as exc:
            self._fill_data(str(exc))
            self._refresh_buttons()
            return
        self.dataset_dir = path
        self.cfg.setValue("dataset_dir", path)
        if not self.runs_dir:                                     # runs go beside the dataset folder unless she chooses another
            self.set_runs_dir(os.path.dirname(path))
        self._remake_split()
        self._fill_data()
        self._refresh_buttons()

    def _calibration_text(self) -> str:
        cal, dish_mm, source = core.find_calibration(os.path.dirname(self.dataset_dir) if self.dataset_dir else "")
        return core.scale_text(cal, dish_mm, source)

    def _fill_data(self, error: str = "") -> None:
        t = self.data_table
        t.setRowCount(len(self.samples))
        sets = {stem: name for name, stems in self.split.items() if isinstance(stems, list) for stem in stems}
        for r, s in enumerate(self.samples):
            set_cell(t, r, 0, s.stem)
            set_cell(t, r, 1, s.method)
            set_cell(t, r, 2, f"{s.area:,}", Qt.AlignRight)
            set_cell(t, r, 3, s.group, Qt.AlignRight)
            name = sets.get(s.stem, "")
            set_cell(t, r, 4, name, color=SET_COLORS.get(name))
        fit_columns(t)
        self.data_notes.setText("\n".join(self.notes))
        if error:
            self.data_summary.setText(error)
            self.data_summary.setStyleSheet(f"color:{WARN};")
            return
        self.data_summary.setStyleSheet("")
        if not self.samples:
            self.data_summary.setText("No dataset chosen." if not self.dataset_dir else "The dataset has no usable pictures.")
            return
        methods = {}
        for s in self.samples:
            methods[s.method or "?"] = methods.get(s.method or "?", 0) + 1
        sizes = {cv2.imread(s.mask, cv2.IMREAD_GRAYSCALE).shape[::-1] for s in self.samples[:20]}
        size = "x".join(map(str, next(iter(sizes)))) if len(sizes) == 1 else "different sizes"
        self.data_summary.setText(
            f"{len(self.samples)} pictures ({', '.join(f'{n} {m}' for m, n in sorted(methods.items()))}), {size} px.  "
            + self._calibration_text())

    def _show_sample(self) -> None:
        rows = self.data_table.selectionModel().selectedRows()
        if not rows or rows[0].row() >= len(self.samples):
            return
        s = self.samples[rows[0].row()]
        bgr, mask = cv2.imread(s.image), cv2.imread(s.mask, cv2.IMREAD_GRAYSCALE)
        if bgr is None or mask is None:
            return
        self.data_view.set_picture(ft.outline_overlay(bgr, np.zeros_like(mask), mask))
        self.data_caption.setText(f"{s.stem}: true mask in green - {s.area:,} px ({s.method})")

    # ---- Preprocess
    def _build_preprocess(self) -> QWidget:
        page = QWidget()
        lay = QHBoxLayout(page)
        side = QWidget()
        side.setFixedWidth(360)
        sl = QVBoxLayout(side)
        form = Form("Picture and crops")
        self.long_side = QSpinBox()
        self.long_side.setRange(256, 1400)
        self.long_side.setSingleStep(64)
        form.add("Picture size (long side, px)", self.long_side,
                 "Every picture is shrunk so that its long side has this many pixels before it goes to the network. "
                 "Smaller is faster; larger keeps the colony edge sharper.  768 is a good start for 1400 px pictures.")
        self.patch = QComboBox()
        for n in (192, 256, 320, 384, 448, 512):
            self.patch.addItem(str(n))
        form.add("Training crop (px)", self.patch,
                 "Training uses random square crops of this size instead of the whole picture.  Prediction always "
                 "uses the whole picture.")
        self.patches_per_image = QSpinBox()
        self.patches_per_image.setRange(1, 32)
        form.add("Crops per picture per epoch", self.patches_per_image,
                 "How many random crops are taken from each training picture in one epoch.")
        sl.addLayout(form)
        box = QGroupBox("Augmentation")
        bl = QVBoxLayout(box)
        head = QHBoxLayout()
        head.addStretch(1)
        aug_info = info_icon()
        head.addWidget(aug_info)
        bl.addLayout(head)
        self.aug = {}
        texts = {"flip": ("Flips", "Mirrors the crop left-right and up-down."),
                 "rotate": ("Rotation (any angle)", "Turns the crop by a random angle.  A colony has no 'up'."),
                 "scale": ("Scale 0.8 - 1.25", "Zooms the crop a little in or out, so colonies of other sizes look familiar."),
                 "color": ("Brightness, contrast, colour", "Changes the light a little, so the model copes with exposure differences."),
                 "noise": ("Noise", "Adds a little camera noise.")}
        for key, (text, tip) in texts.items():
            cb = QCheckBox(text)
            self.aug[key] = cb
            bl.addWidget(cb)
        aug_info.setToolTip(rich(list(texts.values())))
        sl.addWidget(box)
        self.preview_btn = QPushButton("Preview augmentations")
        self.preview_btn.clicked.connect(self._preview_augment)
        sl.addWidget(self.preview_btn)
        self.pre_label = QLabel("")
        self.pre_label.setWordWrap(True)
        self.pre_label.setStyleSheet(f"color:{DIM};")
        sl.addWidget(self.pre_label)
        sl.addStretch(1)
        lay.addWidget(side)
        self.pre_view = ImageView()
        self.pre_view.set_tool("pan")
        self.pre_view.set_placeholder("Press 'Preview augmentations' to see six random training crops")
        lay.addWidget(self.pre_view, 1)
        for w in (self.long_side, self.patches_per_image):
            w.valueChanged.connect(lambda _=None: self._save_settings())
        self.patch.currentIndexChanged.connect(lambda _=None: self._save_settings())
        for cb in self.aug.values():
            cb.toggled.connect(lambda _=None: self._save_settings())
        return page

    def _preview_augment(self) -> None:
        if not self.samples:
            self.pre_label.setText("Load a dataset first (Data tab).")
            return
        cfg = self.make_config()
        rng = np.random.default_rng(int(time.time()) % 100000)
        tiles = []
        for _ in range(6):
            s = self.samples[int(rng.integers(len(self.samples)))]
            img, mask = ft.read_pair(s, cfg.long_side)
            a, m = ft.augment(img, mask, cfg, rng)
            bgr = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
            tiles.append(ft.outline_overlay(bgr, np.zeros_like(m), m * 255))
        rows = [np.hstack(tiles[i:i + 3]) for i in (0, 3)]
        self.pre_view.set_picture(np.vstack(rows))
        s0 = self.samples[0]
        h, w = cv2.imread(s0.mask, cv2.IMREAD_GRAYSCALE).shape
        nw, nh = ft.fit_size((h, w), cfg.long_side)
        self.pre_label.setText(f"The network sees {nw}x{nh} px pictures (from {w}x{h}).  Green = true mask on the crop.")

    # ---- Split
    def _build_split(self) -> QWidget:
        page = QWidget()
        lay = QHBoxLayout(page)
        side = QWidget()
        side.setFixedWidth(360)
        sl = QVBoxLayout(side)
        form = Form("Split")
        self.group_size = QSpinBox()
        self.group_size.setRange(1, 50)
        form.add("Pictures per group", self.group_size,
                 "Pictures that show the same colony (for example two photos in a row) must stay together.  "
                 "Consecutive pictures in name order form a group, and a whole group goes to train, validation or "
                 "test - so the model is never tested on a colony it has already seen.  Use 1 if every picture is a "
                 "different colony.")
        self.val_pct = QSpinBox()
        self.val_pct.setRange(0, 60)
        self.val_pct.setSuffix(" %")
        form.add("Validation", self.val_pct, "Used during training to pick the best epoch and to stop early.")
        self.test_pct = QSpinBox()
        self.test_pct.setRange(0, 60)
        self.test_pct.setSuffix(" %")
        form.add("Test", self.test_pct, "Never used for training or choosing the epoch: the honest score.")
        self.seed = QSpinBox()
        self.seed.setRange(0, 999999)
        form.add("Seed", self.seed, "The same seed gives the same split.")
        sl.addLayout(form)
        row = QHBoxLayout()
        make = QPushButton("Make split")
        make.clicked.connect(self._remake_split_clicked)
        shuffle = QPushButton("New seed")
        shuffle.clicked.connect(self._new_seed)
        row.addWidget(make)
        row.addWidget(shuffle)
        sl.addLayout(row)
        self.split_label = QLabel("")
        self.split_label.setWordWrap(True)
        sl.addWidget(self.split_label)
        hint = QLabel("Right-click a group to move it to another set.")
        hint.setStyleSheet(f"color:{DIM};")
        sl.addWidget(hint)
        sl.addStretch(1)
        lay.addWidget(side)
        self.split_table = make_table(["Group", "Pictures", "Set"], stretch_last=True)
        self.split_table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.split_table.customContextMenuRequested.connect(self._split_menu)
        lay.addWidget(self.split_table, 1)
        for w in (self.group_size, self.val_pct, self.test_pct, self.seed):
            w.valueChanged.connect(lambda _=None: self._save_settings())
        return page

    def _new_seed(self):
        self.seed.setValue(int(time.time()) % 100000)
        self._remake_split_clicked()

    def _remake_split_clicked(self):
        self._remake_split()
        self._fill_data()
        self._refresh_buttons()

    def _remake_split(self) -> None:
        if not self.samples:
            self.split = {}
        else:
            cfg = self.make_config()
            ft.assign_groups(self.samples, cfg.group_size)
            self.split = ft.make_split(self.samples, cfg.val_frac, cfg.test_frac, cfg.seed)
        self._fill_split()

    def _fill_split(self) -> None:
        t = self.split_table
        groups = {}
        for s in self.samples:
            groups.setdefault(s.group, []).append(s.stem)
        sets = {stem: name for name, stems in self.split.items() if isinstance(stems, list) for stem in stems}
        t.setRowCount(len(groups))
        for r, (g, stems) in enumerate(sorted(groups.items())):
            name = sets.get(stems[0], "")
            set_cell(t, r, 0, g, Qt.AlignRight)
            set_cell(t, r, 1, ", ".join(stems))
            set_cell(t, r, 2, name, color=SET_COLORS.get(name))
        fit_columns(t)
        if not self.samples:
            self.split_label.setText("Load a dataset first.")
            return
        counts = {k: len(self.split.get(k, [])) for k in ft.SPLITS}
        problems = ft.check_split(self.samples, self.split)
        text = f"train {counts['train']} - validation {counts['val']} - test {counts['test']} pictures.\n"
        text += ("Check: no group is shared between sets." if not problems else "Problem: " + " ".join(problems))
        self.split_label.setText(text)
        self.split_label.setStyleSheet("" if not problems else f"color:{WARN};")
        if hasattr(self, "start_btn"):
            self._refresh_buttons()

    def _split_menu(self, pos) -> None:
        row = self.split_table.rowAt(pos.y())
        if row < 0:
            return
        group = int(self.split_table.item(row, 0).text())
        menu = QMenu(self)
        actions = {menu.addAction(f"Move group {group} to {name}"): name for name in ft.SPLITS}
        chosen = menu.exec_(self.split_table.viewport().mapToGlobal(pos))
        if chosen in actions:
            stems = [s.stem for s in self.samples if s.group == group]
            for name in ft.SPLITS:
                self.split[name] = [x for x in self.split.get(name, []) if x not in stems]
            self.split[actions[chosen]] += stems
            self._fill_split()
            self._fill_data()
            self._refresh_buttons()

    # ---- Models
    def _build_models(self) -> QWidget:
        page = QWidget()
        lay = QHBoxLayout(page)
        side = QWidget()
        side.setFixedWidth(500)
        sl = QVBoxLayout(side)
        form = Form("Model and training")
        self.arch = QComboBox()
        for key, text in ft.ARCHS.items():
            self.arch.addItem(text, key)
        form.add("Model", self.arch,
                 "U-Net with a ResNet-18 encoder: starts from ImageNet weights, which helps a lot with a small "
                 "dataset (needs a download of about 45 MB the first time).\nSmall U-Net: trained from scratch, "
                 "lighter, no download.")
        self.pretrained = QCheckBox("Start from ImageNet weights")
        form.add("", self.pretrained, "Only for the ResNet-18 model.  If the weights cannot be downloaded the "
                                      "encoder starts from scratch and the Log says so.")
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 1000)
        form.add("Epochs", self.epochs, "The most epochs to train.  Training stops earlier when the validation Dice "
                                        "does not improve (Patience).")
        self.batch = QSpinBox()
        self.batch.setRange(1, 64)
        form.add("Batch size", self.batch, "Crops per step.  Lower it if the PC runs out of memory.")
        self.workers = QSpinBox()
        self.workers.setRange(0, 64)
        self.workers.setSpecialValueText("Automatic")
        form.add("Loader threads", self.workers, "Threads that prepare (crop, rotate, colour) the next batches while the "
                                                 "graphics card trains.  Automatic = most of the CPU cores.")
        self.lr = QDoubleSpinBox()
        self.lr.setDecimals(5)
        self.lr.setRange(0.00001, 0.1)
        self.lr.setSingleStep(0.0005)
        form.add("Learning rate", self.lr, "The step size.  0.001 is a good start; it decays during training.")
        self.patience = QSpinBox()
        self.patience.setRange(1, 500)
        form.add("Patience", self.patience, "Stop when the validation Dice has not improved for this many epochs.")
        self.threshold = QDoubleSpinBox()
        self.threshold.setDecimals(2)
        self.threshold.setRange(0.05, 0.95)
        self.threshold.setSingleStep(0.05)
        form.add("Mask threshold", self.threshold, "A pixel is colony when the model's probability is at least this.")
        self.post = QComboBox()
        for key, text in ft.POST_MODES.items():
            self.post.addItem(text, key)
        form.add("Clean-up", self.post, "Your dataset marks one colony per picture, so 'largest blob' matches it.  "
                                         "Use 'every blob' when a picture can hold several colonies.")
        sl.addLayout(form)
        self.device_label = QLabel("")
        self.device_label.setWordWrap(True)
        sl.addWidget(self.device_label)
        bl = Form("Run")
        self.runs_edit = QLineEdit()
        self.runs_edit.setPlaceholderText("Folder that holds all runs")
        self.runs_edit.editingFinished.connect(lambda: self.set_runs_dir(self.runs_edit.text().strip()))
        rb = QPushButton("Browse…")
        rb.clicked.connect(lambda: self._choose_folder("Runs folder", "runs_dir", self.runs_edit))
        row = QHBoxLayout()
        row.addWidget(self.runs_edit, 1)
        row.addWidget(rb)
        bl.add("Runs folder", row, "Every training run gets its own folder here with the weights, settings, split, "
                                    "history and predictions.  Choose it once; nothing is created until you train.")
        self.run_name = QLineEdit()
        self.run_name.setPlaceholderText("Optional (a date is used when empty)")
        bl.add("Run name", self.run_name)
        sl.addLayout(bl)
        row = QHBoxLayout()
        self.start_btn = QPushButton("Start training")
        self.start_btn.setObjectName("measure")
        self.start_btn.clicked.connect(self.start_training)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop_job)
        row.addWidget(self.start_btn)
        row.addWidget(self.stop_btn)
        sl.addLayout(row)
        self.start_note = QLabel("")
        self.start_note.setWordWrap(True)
        self.start_note.setStyleSheet(f"color:{WARN};")
        sl.addWidget(self.start_note)
        sl.addStretch(1)
        lay.addWidget(side)
        lay.addStretch(1)
        for w in (self.epochs, self.batch, self.workers, self.lr, self.patience, self.threshold):
            w.valueChanged.connect(lambda _=None: self._save_settings())
        for w in (self.arch, self.post):
            w.currentIndexChanged.connect(lambda _=None: self._save_settings())
        self.pretrained.toggled.connect(lambda _=None: self._save_settings())
        self.arch.currentIndexChanged.connect(lambda _=None: self.pretrained.setEnabled(self.arch.currentData() == "unet_resnet18"))
        return page

    def set_runs_dir(self, path: str) -> None:
        path = os.path.normpath(path) if path else ""
        self.runs_dir = path
        self.runs_edit.setText(path)
        if path:
            self.cfg.setValue("runs_dir", path)
        self.refresh_runs()
        self._refresh_buttons()

    def _update_device_label(self) -> None:
        import importlib.util
        if importlib.util.find_spec("torch") is None:
            self.device_label.setText("PyTorch is not installed in this environment - run setup_env.bat.")
            self.device_label.setStyleSheet(f"color:{WARN};")
            return
        import torch
        dev = "GPU (CUDA): " + torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (no CUDA GPU found)"
        self.device_label.setText("Training device: " + dev)
        self.device_label.setStyleSheet(f"color:{DIM};")

    # ================================================================== EVALUATE & PREDICT
    def _build_evaluate(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Run"))
        self.run_combo = QComboBox()
        self.run_combo.setMinimumWidth(320)
        self.run_combo.currentIndexChanged.connect(self._run_chosen)
        bar.addWidget(self.run_combo)
        bar.addWidget(info_icon("The run shown in Summary, Training and Prediction, and used by Predict."))
        bar.addStretch(1)
        lay.addLayout(bar)
        tabs = QTabWidget()
        self.eval_tabs = tabs
        tabs.addTab(self._build_log(), "Log")
        tabs.addTab(self._build_summary(), "Summary")
        tabs.addTab(self._build_runs(), "Runs")
        tabs.addTab(self._build_training(), "Training")
        tabs.addTab(self._build_prediction(), "Prediction")
        tabs.addTab(self._build_visualization(), "Visualization")
        tabs.addTab(self._build_predict(), "Predict")
        tabs.currentChanged.connect(lambda _=None: self._refresh_visualization())
        self.top_tabs.currentChanged.connect(lambda _=None: self._refresh_visualization())
        lay.addWidget(tabs, 1)
        return page

    # ---- Log
    def _build_log(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        lay.addWidget(self.progress)
        self.job_label = QLabel("Idle.")
        lay.addWidget(self.job_label)
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(5000)
        lay.addWidget(self.log_box, 1)
        return page

    def log(self, text: str) -> None:
        self.log_box.appendPlainText(text)

    # ---- Summary
    def _build_summary(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        self.summary_info = QLabel("No run chosen.")
        self.summary_info.setWordWrap(True)
        lay.addWidget(self.summary_info)
        self.summary_table = make_table(["Set", "Pictures", "IoU", "Dice", "Mean |area error| %", "Mean area error %"])
        lay.addWidget(self.summary_table)
        self.parent_label = QLabel("")
        lay.addWidget(self.parent_label)
        self.parent_table = make_table(["Model", "Set", "Pictures", "IoU", "Dice", "Mean |area error| %"])
        self.parent_table.setVisible(False)
        lay.addWidget(self.parent_table)
        lay.addStretch(1)
        return page

    def _fill_summary(self) -> None:
        run = ft.load_run(self.current_run) if self.current_run else None
        t, pt = self.summary_table, self.parent_table
        t.setRowCount(0)
        pt.setRowCount(0)
        pt.setVisible(False)
        fit_height(t)
        self.parent_label.setText("")
        if not run or not run["config"]:
            self.summary_info.setText("No run chosen.")
            return
        cfg, m = run["config"], run["metrics"]
        if not m:
            self.summary_info.setText(f"{run['name']}: not finished yet (no metrics).")
            return
        self.summary_info.setText(
            f"<b>{run['name']}</b> - {ft.ARCHS.get(cfg.get('arch'), cfg.get('arch'))}, {m.get('epochs_run')} epochs "
            f"(best: {m.get('best_epoch')}), {m.get('seconds', 0):.0f} s on {m.get('device')}"
            + (" - stopped by you" if m.get("stopped") else "") + f".<br>Data: {cfg.get('dataset', '')}")
        splits = m.get("splits", {})
        t.setRowCount(len(splits))
        for r, (name, s) in enumerate(splits.items()):
            set_cell(t, r, 0, name, color=SET_COLORS.get(name))
            for c, v in enumerate((s["n"], fmt(s["iou"]), fmt(s["dice"]), fmt(s["area_error_abs_pct"], 2),
                                   fmt(s["area_error_pct"], 2)), 1):
                set_cell(t, r, c, v, Qt.AlignRight)
        fit_columns(t)
        fit_height(t)
        if "parent" in m:
            rows = [(f"{m['parent']['name']} (original)", m["parent"]["splits"]), (f"{run['name']} (fine-tuned)", splits)]
            self.parent_label.setText("Original and fine-tuned model on the same new pictures:")
            pt.setRowCount(sum(len(s) for _, s in rows))
            r = 0
            for label, spl in rows:
                for name, s in spl.items():
                    set_cell(pt, r, 0, label)
                    set_cell(pt, r, 1, name, color=SET_COLORS.get(name))
                    for c, v in enumerate((s["n"], fmt(s["iou"]), fmt(s["dice"]), fmt(s["area_error_abs_pct"], 2)), 2):
                        set_cell(pt, r, c, v, Qt.AlignRight)
                    r += 1
            fit_columns(pt)
            fit_height(pt)
            pt.setVisible(True)

    # ---- Runs
    def _build_runs(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        row = QHBoxLayout()
        for text, slot in (("Refresh", self.refresh_runs), ("Open folder", self._open_run_folder),
                           ("Re-train\u2026", self._retrain), ("Fine-tune\u2026", self._fine_tune)):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, f=slot: f())
            row.addWidget(b)
        row.addWidget(info_icon(rich([
            ("Re-train", "Loads this run's settings into the Models tab so you can change them and train a new run. "
                         "The original run is kept."),
            ("Fine-tune", "Continues from this run's weights on new pictures and saves a new run. The original run "
                          "is never overwritten.")])))
        row.addStretch(1)
        lay.addLayout(row)
        self.runs_table = make_table(["Run", "Model", "Created", "Epochs", "Best val Dice", "Test Dice",
                                      "Test |area error| %", "From run"])
        self.runs_table.itemSelectionChanged.connect(self._runs_selected)
        self.runs_table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.runs_table.customContextMenuRequested.connect(self._runs_menu)
        lay.addWidget(self.runs_table, 1)
        return page

    def refresh_runs(self) -> None:
        runs = ft.list_runs(self.runs_dir)
        self._runs = runs
        t = self.runs_table
        t.blockSignals(True)
        t.setRowCount(len(runs))
        for r, run in enumerate(runs):
            cfg, m = run["config"], run["metrics"]
            test = m.get("splits", {}).get("test", {})
            set_cell(t, r, 0, run["name"])
            set_cell(t, r, 1, ft.ARCHS.get(cfg.get("arch"), cfg.get("arch", "")))
            set_cell(t, r, 2, time.strftime("%Y-%m-%d %H:%M", time.localtime(run["created"])))
            set_cell(t, r, 3, m.get("epochs_run", "running" if not run["has_model"] else ""), Qt.AlignRight)
            set_cell(t, r, 4, fmt(m.get("best_val_dice")), Qt.AlignRight)
            set_cell(t, r, 5, fmt(test.get("dice")), Qt.AlignRight)
            set_cell(t, r, 6, fmt(test.get("area_error_abs_pct"), 2), Qt.AlignRight)
            set_cell(t, r, 7, os.path.basename(cfg.get("init_from", "") or ""))
        fit_columns(t)
        t.blockSignals(False)
        self.run_combo.blockSignals(True)
        self.run_combo.clear()
        for run in runs:
            self.run_combo.addItem(run["name"], run["path"])
        i = self.run_combo.findData(self.current_run)
        self.run_combo.setCurrentIndex(i if i >= 0 else (0 if runs else -1))
        self.run_combo.blockSignals(False)
        self._run_chosen()

    def _selected_run(self) -> dict | None:
        rows = self.runs_table.selectionModel().selectedRows()
        if rows and rows[0].row() < len(self._runs):
            return self._runs[rows[0].row()]
        i = self.run_combo.currentIndex()
        return self._runs[i] if 0 <= i < len(self._runs) else None

    def _runs_selected(self) -> None:
        rows = self.runs_table.selectionModel().selectedRows()
        if rows:
            self.run_combo.setCurrentIndex(rows[0].row())

    def _runs_menu(self, pos) -> None:
        if self.runs_table.rowAt(pos.y()) < 0:
            return
        self.runs_table.selectRow(self.runs_table.rowAt(pos.y()))
        menu = QMenu(self)
        a1, a2, a3 = menu.addAction("Re-train…"), menu.addAction("Fine-tune…"), menu.addAction("Open folder")
        chosen = menu.exec_(self.runs_table.viewport().mapToGlobal(pos))
        {a1: self._retrain, a2: self._fine_tune, a3: self._open_run_folder}.get(chosen, lambda: None)()

    def _run_chosen(self) -> None:
        i = self.run_combo.currentIndex()
        self.current_run = self.run_combo.itemData(i) if i >= 0 else ""
        self._fill_summary()
        self._fill_training()
        self._refresh_scores()
        self._fill_prediction()
        self._viz_dirty = True
        self._refresh_visualization()
        self._refresh_buttons()

    def _open_run_folder(self) -> None:
        run = self._selected_run()
        if not run:
            self.statusBar().showMessage("There is no run to open yet.")
        else:
            self._show_folder(run["path"])

    def _show_folder(self, folder: str) -> None:
        if not (core.open_folder(folder) or QDesktopServices.openUrl(QUrl.fromLocalFile(folder))):
            self.statusBar().showMessage(f"Could not open the folder. It is here: {folder}")

    def _retrain(self) -> None:
        run = self._selected_run()
        if not run:
            return
        self.apply_config(ft.copy_run_config(run["path"]))
        data = run["config"].get("dataset", "")
        if data and os.path.isdir(data):
            self.set_dataset(data, force=True)
        self.run_name.setText(f"{run['name']}_retrain")
        self.top_tabs.setCurrentIndex(0)
        self.pipe_tabs.setCurrentIndex(3)
        self.statusBar().showMessage(f"The settings of {run['name']} are loaded - change what you want and press Start training.")

    def _fine_tune(self) -> None:
        run = self._selected_run()
        if not run or not run["has_model"]:
            QMessageBox.information(self, "Fine-tune", "Choose a finished run first.")
            return
        if not self._need_runs_dir():
            return
        dlg = FineTuneDialog(self, run["name"], self.dataset_dir, self._start_dir("dataset_dir"))
        if dlg.exec_() != QDialog.Accepted:
            return
        v = dlg.values()
        if not os.path.isfile(os.path.join(v["dataset"], core.MANIFEST_NAME)):
            QMessageBox.warning(self, "Fine-tune", "That folder has no manifest.csv - choose a 'dataset' folder.")
            return
        cfg = ft.copy_run_config(run["path"])
        cfg.init_from, cfg.fine_tune, cfg.lr, cfg.epochs = run["path"], v["mode"], v["lr"], v["epochs"]
        cfg.pretrained = False
        self._launch(cfg, v["dataset"], v["name"])

    # ---- Training curves
    def _build_training(self) -> QWidget:
        page = QWidget()
        lay = QHBoxLayout(page)
        self.loss_chart = CurveChart("Training loss (BCE + Dice)")
        self.dice_chart = CurveChart("Validation Dice and IoU")
        lay.addWidget(self.loss_chart, 1)
        lay.addWidget(self.dice_chart, 1)
        return page

    def _fill_training(self, extra: list | None = None) -> None:
        rows = extra if extra is not None else (ft.read_csv(os.path.join(self.current_run, "history.csv"))
                                                if self.current_run else [])
        self.loss_chart.set_series({"loss": ([float(r["train_loss"]) for r in rows], "#d7ba7d")})
        self.dice_chart.set_series({"val Dice": ([float(r["val_dice"]) for r in rows], "#89d185"),
                                    "val IoU": ([float(r["val_iou"]) for r in rows], "#569cd6")})

    # ---- Visualization
    def _build_visualization(self) -> QWidget:
        page = QWidget()
        lay = QHBoxLayout(page)
        side = QWidget()
        side.setFixedWidth(270)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 0)
        head = QHBoxLayout()
        head.addWidget(QLabel("<b>Figures</b>"))
        head.addStretch(1)
        head.addWidget(info_icon(rich([
            ("What you see", "The figures of the run chosen at the top: training curves, the metrics of the train, "
                             "validation and test sets, the area error plots, and the best and worst outlines."),
            ("Zoom and save", "The toolbar above a figure zooms, pans and saves that figure. 'Save all figures' "
                              "writes every figure as a PNG into the run's figures folder."),
            ("Test set", "Judge the model on the test figures; train and validation were used while training.")])))
        sl.addLayout(head)
        self.viz_list = QListWidget()
        self.viz_list.currentRowChanged.connect(self._viz_selected)
        sl.addWidget(self.viz_list, 1)
        self.viz_save = QPushButton("Save all figures")
        self.viz_save.clicked.connect(self._save_figures)
        sl.addWidget(self.viz_save)
        lay.addWidget(side)
        self.viz_holder = QVBoxLayout()
        lay.addLayout(self.viz_holder, 1)
        self.viz_note = QLabel("")
        self.viz_note.setWordWrap(True)
        self.viz_note.setAlignment(Qt.AlignCenter)
        self.viz_holder.addWidget(self.viz_note)
        return page

    def _viz_visible(self) -> bool:
        return self.top_tabs.currentIndex() == 1 and self.eval_tabs.currentIndex() == self.VIZ_TAB

    def _clear_viz(self) -> None:
        while self.viz_holder.count():
            item = self.viz_holder.takeAt(0)
            if item.widget() is not None and item.widget() is not self.viz_note:
                item.widget().deleteLater()
        self.viz_holder.addWidget(self.viz_note)

    def _refresh_visualization(self) -> None:
        """Rebuilds the figure list when the run changed and the tab is in front (drawing is not free)."""
        if not self._viz_dirty or not self._viz_visible():
            return
        self._viz_dirty = False
        self._clear_viz()
        previous = self.viz_list.currentItem().text() if self.viz_list.currentItem() else ""
        self.viz_list.blockSignals(True)
        self.viz_list.clear()
        self.viz_list.blockSignals(False)
        self._bundle = None
        if not self.current_run or not os.path.isfile(os.path.join(self.current_run, "config.json")):
            self.viz_note.setText("Choose a run (the Run box at the top) or train one.")
            return
        try:
            from fungus.train import plots as fungus_plots
        except ImportError:
            self.viz_note.setText("The figures need matplotlib.  Run setup_env.bat again (or: funlab\\Scripts\\pip "
                                  "install matplotlib).")
            return
        self._bundle = fungus_plots.bundle(self.current_run)
        names = fungus_plots.available(self._bundle, self._runs)
        self.viz_list.addItems(names)
        self.viz_list.setCurrentRow(names.index(previous) if previous in names else 0)

    def _viz_selected(self, row: int) -> None:
        if row < 0 or self._bundle is None:
            return
        from fungus.train import plots as fungus_plots
        from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
        fig = fungus_plots.render(self.viz_list.item(row).text(), self._bundle, self._runs)
        canvas = FigureCanvasQTAgg(fig)
        toolbar = NavigationToolbar2QT(canvas, self)
        self._clear_viz()
        self.viz_note.setText("")
        self.viz_holder.insertWidget(0, toolbar)
        self.viz_holder.insertWidget(1, canvas, 1)

    def _save_figures(self) -> None:
        if self._bundle is None:
            return
        from fungus.train import plots as fungus_plots
        paths = fungus_plots.save_all(self._bundle, self._runs)
        folder = os.path.dirname(paths[0]) if paths else self.current_run
        self.statusBar().showMessage(f"{len(paths)} figures saved in {folder}")
        self._show_folder(folder)

    # ---- Prediction (the run on the dataset)
    def _build_prediction(self) -> QWidget:
        page = QWidget()
        lay = QHBoxLayout(page)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("Show"))
        self.pred_filter = QComboBox()
        self.pred_filter.addItems(["all", *ft.SPLITS])
        self.pred_filter.currentIndexChanged.connect(self._fill_prediction)
        row.addWidget(self.pred_filter)
        row.addWidget(QLabel("Data"))
        self.pred_source = QComboBox()
        self.pred_source.addItem("this run's dataset", "")
        self.pred_source.currentIndexChanged.connect(self._fill_prediction)
        row.addWidget(self.pred_source, 1)
        ll.addLayout(row)
        row = QHBoxLayout()
        self.score_btn = QPushButton("Score on another dataset\u2026")
        self.score_btn.clicked.connect(self.start_scoring)
        row.addWidget(self.score_btn)
        row.addWidget(info_icon(rich([
            ("Score on another dataset", "Measures how well this run outlines pictures it never trained on. Choose a "
                                         "dataset folder from the measuring program (images, masks, manifest.csv) "
                                         "whose pictures you measured with SAM. Nothing is trained or changed; the "
                                         "result is saved inside the run and listed under Data."),
            ("Fair score", "Pictures with the same name as ones this run trained on or validated on are left out, "
                           "so the score is not inflated."),
            ("Data", "Switches the table between this run's own train, val and test pictures and a saved held-out "
                     "score.")])))
        row.addStretch(1)
        ll.addLayout(row)
        self.score_label = QLabel("")
        self.score_label.setWordWrap(True)
        self.score_label.setStyleSheet(f"color:{DIM};")
        ll.addWidget(self.score_label)
        self.pred_table = make_table(["Picture", "Set", "True px", "Model px", "Area error %", "IoU", "Dice"])
        self.pred_table.itemSelectionChanged.connect(self._show_prediction)
        ll.addWidget(self.pred_table, 1)
        self.pred_left = left
        self._fit_pred_table()
        lay.addWidget(left, 0)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.pred_view = ImageView()
        self.pred_view.set_tool("pan")
        self.pred_view.set_placeholder("Select a picture")
        rl.addWidget(self.pred_view, 1)
        self.pred_caption = QLabel("Green = true mask, red = the model.")
        self.pred_caption.setStyleSheet(f"color:{DIM};")
        rl.addWidget(self.pred_caption)
        lay.addWidget(right, 1)
        return page

    def _refresh_scores(self, select: str = "") -> None:
        """The Data box: this run's dataset plus every held-out score saved in the run."""
        box = self.pred_source
        keep = select or box.currentData() or ""
        box.blockSignals(True)
        box.clear()
        box.addItem("this run's dataset", "")
        for info in (ft.external_scores(self.current_run) if self.current_run else []):
            box.addItem(f"held-out: {info['name']}", info["path"])
        i = box.findData(keep)
        box.setCurrentIndex(i if i >= 0 else 0)
        box.blockSignals(False)

    def _fill_prediction(self) -> None:
        src = self.pred_source.currentData() or ""
        self.pred_filter.setEnabled(not src)
        folder = src or self.current_run
        rows = ft.read_csv(os.path.join(folder, "predictions.csv")) if folder else []
        want = self.pred_filter.currentText()
        if not src:
            rows = [r for r in rows if want == "all" or r["split"] == want]
        self._fill_score_label(src, rows)
        self._pred_rows = rows
        t = self.pred_table
        t.blockSignals(True)
        t.setRowCount(len(rows))
        for r, row in enumerate(rows):
            set_cell(t, r, 0, row["stem"])
            set_cell(t, r, 1, row["split"], color=SET_COLORS.get(row["split"]))
            for c, key, digits in ((2, "true_area_px", 0), (3, "pred_area_px", 0), (4, "area_error_pct", 2),
                                   (5, "iou", 3), (6, "dice", 3)):
                set_cell(t, r, c, f"{float(row[key]):,.{digits}f}", Qt.AlignRight)
        fit_columns(t)
        self._fit_pred_table()
        t.blockSignals(False)
        self.pred_view.set_picture(None)

    def _fill_score_label(self, src: str, rows: list) -> None:
        info = ft.read_json(os.path.join(src, "score.json")) if src else None
        if not info:
            self.score_label.setText("")
            return
        s = info.get("summary", {})
        left = len(info.get("left_out_seen_in_training", []))
        self.score_label.setText(
            f"Held-out score on {s.get('n', len(rows))} pictures from {info.get('dataset', '')}: "
            f"IoU {s.get('iou', 0):.3f}, Dice {s.get('dice', 0):.3f}, mean |area error| "
            f"{s.get('area_error_abs_pct', 0):.1f} % (mean {s.get('area_error_pct', 0):+.1f} %)."
            + (f" {left} picture(s) left out because this run trained on them." if left else ""))

    def _fit_pred_table(self) -> None:
        fit_columns(self.pred_table)
        fit_width(self.pred_table)
        self.pred_left.setFixedWidth(self.pred_table.width())

    def _show_prediction(self) -> None:
        rows = self.pred_table.selectionModel().selectedRows()
        if not rows or rows[0].row() >= len(self._pred_rows):
            return
        row = self._pred_rows[rows[0].row()]
        src = self.pred_source.currentData() or ""
        if src:
            data = (ft.read_json(os.path.join(src, "score.json")) or {}).get("dataset", "")
        else:
            data = ft.load_run(self.current_run)["config"].get("dataset", "")
        folder = src or self.current_run
        stem = row["stem"]
        bgr = cv2.imread(os.path.join(data, "images", stem + ".png"))
        true = cv2.imread(os.path.join(data, "masks", stem + ".png"), cv2.IMREAD_GRAYSCALE)
        pred = cv2.imread(os.path.join(folder, "predictions", stem + ".png"), cv2.IMREAD_GRAYSCALE)
        if bgr is None or pred is None:
            self.pred_caption.setText("The dataset or prediction files could not be found.")
            return
        self.pred_view.set_picture(ft.outline_overlay(bgr, pred, true))
        self.pred_caption.setText(f"{stem} ({row['split']}): green = true mask, red = the model - IoU "
                                  f"{float(row['iou']):.3f}, area error {float(row['area_error_pct']):+.1f} %")

    # ---- Predict (new pictures)
    def _build_predict(self) -> QWidget:
        page = QWidget()
        lay = QHBoxLayout(page)
        side = QWidget()
        side.setFixedWidth(420)
        sl = QVBoxLayout(side)
        form = Form("Pictures to measure")
        self.in_edit = QLineEdit()
        self.in_edit.setPlaceholderText("A folder of pictures, or one picture")
        self.in_edit.editingFinished.connect(self._update_scale_label)
        ib = QPushButton("Folder…")
        ib.clicked.connect(lambda: self._choose_folder("Pictures to measure", "predict_in", self.in_edit))
        fb = QPushButton("Picture…")
        fb.clicked.connect(self._choose_picture)
        row = QHBoxLayout()
        row.addWidget(self.in_edit, 1)
        row.addWidget(ib)
        row.addWidget(fb)
        form.add("Pictures", row, "All pictures in the folder (and its subfolders) are measured; RAW files are read "
                                   "like in the measuring program.")
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("Where masks, overlays and predictions.csv go")
        self.out_edit.editingFinished.connect(self._update_scale_label)
        ob = QPushButton("Browse…")
        ob.clicked.connect(lambda: self._choose_folder("Output folder", "predict_out", self.out_edit))
        row = QHBoxLayout()
        row.addWidget(self.out_edit, 1)
        row.addWidget(ob)
        form.add("Output folder", row, "Writes masks/, overlays/ and predictions.csv here.")
        self.pred_threshold = QDoubleSpinBox()
        self.pred_threshold.setDecimals(2)
        self.pred_threshold.setRange(0.05, 0.95)
        self.pred_threshold.setSingleStep(0.05)
        self.pred_threshold.setValue(0.5)
        form.add("Mask threshold", self.pred_threshold, "Probability needed for a pixel to count as colony.")
        sl.addLayout(form)
        self.scale_label = QLabel("")
        self.scale_label.setWordWrap(True)
        self.scale_label.setStyleSheet(f"color:{DIM};")
        sl.addWidget(self.scale_label)
        self.predict_btn = QPushButton("Run prediction")
        self.predict_btn.setObjectName("measure")
        self.predict_btn.clicked.connect(self.start_prediction)
        sl.addWidget(self.predict_btn)
        sl.addStretch(1)
        lay.addWidget(side)
        self.result_view = ImageView()
        self.result_view.set_tool("pan")
        self.result_view.set_placeholder("The model's outline appears here")
        lay.addWidget(self.result_view, 1)                                # the picture is in the middle
        self.result_table = make_table(["Picture", "Area px", "Area mm²", "Area cm²", "% of dish", "Diameter mm"])
        self.result_table.itemSelectionChanged.connect(self._show_result)
        fit_columns(self.result_table, 4)
        fit_width(self.result_table)
        lay.addWidget(self.result_table, 0)                               # and the table is on the right
        self._results, self._result_out = [], ""
        return page

    def _choose_picture(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Picture to measure", self._start_dir("predict_in")())
        if path:
            self.in_edit.setText(os.path.normpath(path))
            self.cfg.setValue("predict_in", os.path.dirname(path))
            self._update_scale_label()

    def _update_scale_label(self) -> None:
        cal, dish_mm, source = core.find_calibration(self.out_edit.text().strip())
        self.scale_label.setText(core.scale_text(cal, dish_mm, source) + " Areas of other image sizes are in pixels only.")

    def _input_files(self) -> list:
        path = self.in_edit.text().strip()
        if os.path.isfile(path):
            return [path]
        if os.path.isdir(path):
            self.cfg.setValue("predict_in", path)
            return [os.path.join(path, rel) for rel in core.list_images(path, True, True)]     # the list is relative
        return []

    def start_prediction(self) -> None:
        files, out = self._input_files(), self.out_edit.text().strip()
        if not self.current_run or not os.path.isfile(os.path.join(self.current_run, "model.pt")):
            QMessageBox.information(self, "Predict", "Choose a finished run first (the Run box at the top).")
            return
        if not files:
            QMessageBox.information(self, "Predict", "Choose a folder with pictures, or one picture.")
            return
        if not out:
            QMessageBox.information(self, "Predict", "Choose an output folder.")
            return
        self.cfg.setValue("predict_out", out)
        cal, dish_mm, _source = core.find_calibration(out)
        run_path, thr = self.current_run, self.pred_threshold.value()

        def work(job: BackgroundJob):
            if self._predictor is None or self._predictor_path != run_path:
                job.log.emit(f"Loading {os.path.basename(run_path)} ...")
                self._predictor, self._predictor_path = ft.Predictor(run_path), run_path
            return ft.predict_folder(self._predictor, files, out, cal, dish_mm, threshold=thr, log=job.log.emit,
                                     progress=job.progress.emit, stop=job.stop_event, console=True)

        self._result_out = out
        self._run_job(work, f"Predicting {len(files)} picture(s) ...", self._prediction_done)

    def start_scoring(self, folder: str = "") -> None:
        run_path = self.current_run
        if not run_path or not os.path.isfile(os.path.join(run_path, "model.pt")):
            QMessageBox.information(self, "Score", "Choose a finished run first (the Run box at the top).")
            return
        if not folder:
            folder = QFileDialog.getExistingDirectory(self, "Dataset folder to score (images, masks, manifest.csv)",
                                                      self._start_dir("score_dir")())
        if not folder:
            return
        folder = os.path.normpath(folder)
        self.cfg.setValue("score_dir", folder)

        def work(job: BackgroundJob):
            if self._predictor is None or self._predictor_path != run_path:
                job.log.emit(f"Loading {os.path.basename(run_path)} ...")
                self._predictor, self._predictor_path = ft.Predictor(run_path), run_path
            return ft.score_dataset(run_path, folder, log=job.log.emit, progress=job.progress.emit,
                                    stop=job.stop_event, console=True, predictor=self._predictor)

        self._run_job(work, f"Scoring {os.path.basename(folder) or folder} ...", self._scoring_done)

    def _scoring_done(self, info) -> None:
        if not info:
            self.statusBar().showMessage("Scoring stopped - nothing was saved.")
            return
        self._refresh_scores(info["path"])
        self._fill_prediction()
        self.eval_tabs.setCurrentIndex(self.PRED_TAB)
        s = info["summary"]
        self.statusBar().showMessage(f"Held-out score: Dice {s['dice']:.3f}, area error {s['area_error_abs_pct']:.1f} % "
                                     f"on {s['n']} pictures.")

    def _prediction_done(self, rows: list) -> None:
        self._results = rows
        t = self.result_table
        t.setRowCount(len(rows))
        for r, row in enumerate(rows):
            set_cell(t, r, 0, row["image_file"])
            for c, key, digits in ((1, "area_pixels", 0), (2, "area_mm2", 1), (3, "area_cm2", 2),
                                   (4, "pct_coverage", 1), (5, "equiv_diam_mm", 1)):
                set_cell(t, r, c, f"{float(row[key]):,.{digits}f}" if row[key] != "" else "", Qt.AlignRight)
        fit_columns(t, 4)
        fit_width(t)
        if rows:
            t.selectRow(0)
        self.statusBar().showMessage(f"Predicted {len(rows)} picture(s) - see predictions.csv in {self._result_out}")
        self.eval_tabs.setCurrentIndex(self.PREDICT_TAB)

    def _show_result(self) -> None:
        rows = self.result_table.selectionModel().selectedRows()
        if rows and rows[0].row() < len(self._results):
            img = cv2.imread(os.path.join(self._result_out, self._results[rows[0].row()]["overlay_file"]))
            if img is not None:
                self.result_view.set_picture(img)

    # ================================================================== training control
    def _need_runs_dir(self) -> bool:
        if self.runs_dir and os.path.isdir(self.runs_dir):
            return True
        if self.runs_dir:                                                # a folder that does not exist yet is made
            try:
                os.makedirs(self.runs_dir, exist_ok=True)
                return True
            except OSError:
                pass
        QMessageBox.information(self, "Runs folder", "Choose a Runs folder first (Pipeline > Models > Run).")
        self.top_tabs.setCurrentIndex(0)
        self.pipe_tabs.setCurrentIndex(3)
        return False

    def _refresh_buttons(self) -> None:
        import importlib.util
        has_torch = importlib.util.find_spec("torch") is not None
        busy = self.job is not None and self.job.isRunning()
        ready = has_torch and bool(self.samples) and not busy and not ft.check_split(self.samples, self.split)
        self.start_btn.setEnabled(ready)
        self.stop_btn.setEnabled(busy)
        self.predict_btn.setEnabled(has_torch and not busy)
        self.score_btn.setEnabled(has_torch and not busy)
        note = ""
        if not has_torch:
            note = "PyTorch is missing - run setup_env.bat."
        elif not self.samples:
            note = "Load a dataset first (Data tab)."
        elif ft.check_split(self.samples, self.split):
            note = "The split has a problem (Split tab)."
        self.start_note.setText(note)

    def start_training(self) -> None:
        if not self.samples:
            return
        problems = ft.check_split(self.samples, self.split)
        if problems:
            QMessageBox.warning(self, "Split", " ".join(problems))
            return
        if not self._need_runs_dir():
            return
        self._launch(self.make_config(), self.dataset_dir, self.run_name.text().strip(), self.split)

    def _launch(self, cfg: ft.TrainConfig, dataset: str, name: str, split: dict | None = None) -> None:
        if self.job is not None and self.job.isRunning():
            return
        run_dir = ft.new_run_dir(self.runs_dir, name)
        self.training_run = run_dir
        self.current_run = run_dir
        self.log_box.clear()
        self.eval_tabs.setCurrentIndex(0)
        self.top_tabs.setCurrentIndex(1)
        self._rows = []

        def work(job: BackgroundJob):
            return ft.train(cfg, dataset, run_dir, split, log=job.log.emit, progress=job.progress.emit,
                            on_epoch=job.epoch.emit, stop=job.stop_event, console=True)    # tqdm bars in the console

        self._run_job(work, f"Training {os.path.basename(run_dir)} ...", self._training_done, on_epoch=self._epoch)

    def _run_job(self, work, label: str, done, on_epoch=None) -> None:
        if self.job is not None and self.job.isRunning():
            return
        job = BackgroundJob(work, self)
        job.log.connect(self.log)
        job.progress.connect(self._progress)
        if on_epoch:
            job.epoch.connect(on_epoch)
        job.done.connect(lambda result, f=done: self._job_finished(f, result))
        job.failed.connect(self._job_failed)
        job.finished.connect(self._refresh_buttons)
        self.job = job
        self.job_label.setText(label)
        self.progress.setValue(0)
        self._refresh_buttons()
        job.start()

    def _progress(self, i: int, n: int) -> None:
        self.progress.setValue(int(100 * i / max(1, n)))
        self.job_label.setText(f"{self.job_label.text().split(' - ')[0]} - {i}/{n}")

    def _epoch(self, row: dict) -> None:
        self._rows.append(row)
        if len(self._rows) == 1:                               # the run's folder has its config by now: list and show it
            self.refresh_runs()
            i = self.run_combo.findData(self.training_run)
            if i >= 0:
                self.run_combo.setCurrentIndex(i)
        if self.current_run == self.training_run:
            self._fill_training(self._rows)

    def _job_finished(self, done, result) -> None:
        self.progress.setValue(100)
        self.job_label.setText("Done.")
        self._refresh_buttons()
        done(result)

    def _job_failed(self, message: str) -> None:
        self.job_label.setText("Failed.")
        self.statusBar().showMessage(message)
        if self.training_run:
            ft.remove_incomplete(self.training_run)
            self.training_run = ""
            self.refresh_runs()
        QMessageBox.warning(self, "Something went wrong", message)
        self._refresh_buttons()

    def _training_done(self, metrics: dict) -> None:
        self.refresh_runs()
        i = self.run_combo.findData(self.training_run)
        if i >= 0:
            self.run_combo.setCurrentIndex(i)
        test = metrics.get("splits", {}).get("test") or metrics.get("splits", {}).get("val") or {}
        self.statusBar().showMessage(f"Training finished - Dice {fmt(test.get('dice'))}, area error "
                                     f"{fmt(test.get('area_error_abs_pct'), 1)} %.")
        self.eval_tabs.setCurrentIndex(1)

    def stop_job(self) -> None:
        if self.job is not None and self.job.isRunning():
            self.job.stop_event.set()
            self.job_label.setText("Stopping after this step ... the best model so far is kept." if self.training_run
                                   else "Stopping ...")

    def closeEvent(self, event):
        if self.job is not None and self.job.isRunning():
            self.job.stop_event.set()
            self.job.wait(20000)
        self._save_settings()
        self.cfg.setValue("geometry", self.saveGeometry())
        super().closeEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        dark_title_bar(self)


def main():
    app = QApplication(sys.argv)
    apply_dark_theme(app)
    window = TrainWindow()
    window.show()
    sys.exit(app.exec_())
