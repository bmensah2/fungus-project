"""The dark theme of all Fungus programs: colours, style sheet, dark title bar."""
from __future__ import annotations

import sys

from PyQt5.QtGui import QColor, QPalette
from PyQt5.QtWidgets import QApplication, QWidget


# VS Code "Dark+" colours
BG, PANEL, INPUT, BORDER = "#1e1e1e", "#252526", "#3c3c3c", "#454545"
TEXT, DIM, ACCENT, SELECT = "#cccccc", "#9d9d9d", "#0e639c", "#094771"
GOOD, WARN, INFO = "#89d185", "#cca700", DIM
STYLE = f"""
QMainWindow, QDialog {{ background:{PANEL}; }}
QToolTip {{ background:{PANEL}; color:{TEXT}; border:1px solid {BORDER}; padding:3px; }}
QLabel {{ background:transparent; }}
QPushButton, QToolButton {{ background:#3a3d41; color:{TEXT}; border:1px solid {BORDER}; border-radius:3px;
                           padding:4px 10px; }}
QPushButton:hover, QToolButton:hover {{ background:#45494e; }}
QPushButton:pressed {{ background:{SELECT}; }}
QPushButton:checked, QToolButton:checked {{ background:{SELECT}; border:1px solid {ACCENT}; color:#ffffff; }}
QPushButton:disabled, QToolButton:disabled {{ background:#2d2d2d; color:#6b6b6b; border:1px solid #333333; }}
QPushButton#measure {{ background:#2d8a3e; border:1px solid #2d8a3e; color:#ffffff; font-weight:bold;
                      padding:6px 28px; }}
QPushButton#measure:hover {{ background:#359b49; }}
QPushButton#measure:disabled {{ background:#2d2d2d; color:#6b6b6b; border:1px solid #333333; }}
QPushButton#accept {{ background:{ACCENT}; border:1px solid {ACCENT}; color:#ffffff; font-weight:bold; }}
QPushButton#accept:hover {{ background:#1177bb; }}
QPushButton#accept:disabled {{ background:#2d2d2d; color:#6b6b6b; border:1px solid #333333; }}
QListWidget, QTableWidget {{ background:{BG}; border:1px solid #3c3c3c; alternate-background-color:{PANEL};
                            gridline-color:#2d2d2d; }}
QListWidget::item:selected, QTableWidget::item:selected {{ background:{SELECT}; color:#ffffff; }}
QListWidget::item:hover {{ background:#2a2d2e; }}
QHeaderView::section {{ background:#333333; color:{TEXT}; border:0; border-right:1px solid {PANEL};
                       padding:4px 8px; }}
QTableCornerButton::section {{ background:#333333; border:0; }}
QGroupBox {{ border:1px solid #3c3c3c; border-radius:4px; margin-top:12px; padding-top:8px; }}
QGroupBox::title {{ subcontrol-origin:margin; left:10px; padding:0 4px; }}
QSlider::groove:horizontal {{ height:4px; background:{INPUT}; border-radius:2px; }}
QSlider::sub-page:horizontal {{ background:{ACCENT}; border-radius:2px; }}
QSlider::handle:horizontal {{ background:{TEXT}; width:12px; margin:-5px 0; border-radius:6px; }}
QScrollBar:vertical {{ background:{BG}; width:12px; margin:0; }}
QScrollBar:horizontal {{ background:{BG}; height:12px; margin:0; }}
QScrollBar::handle:vertical {{ background:#424242; min-height:28px; }}
QScrollBar::handle:horizontal {{ background:#424242; min-width:28px; }}
QScrollBar::handle:hover {{ background:#4f4f4f; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width:0; height:0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background:transparent; }}
QSplitter::handle {{ background:{BG}; }}
QSplitter::handle:hover {{ background:{ACCENT}; }}
QMenuBar {{ background:#333333; color:{TEXT}; }}
QMenuBar::item {{ background:transparent; padding:4px 10px; }}
QMenuBar::item:selected {{ background:#45494e; }}
QMenu {{ background:{PANEL}; color:{TEXT}; border:1px solid {BORDER}; padding:3px 0; }}
QMenu::item {{ padding:5px 28px 5px 22px; }}
QMenu::item:selected {{ background:{SELECT}; color:#ffffff; }}
QMenu::separator {{ height:1px; background:{BORDER}; margin:4px 8px; }}
QStatusBar {{ background:#007acc; color:#ffffff; }}
QStatusBar QLabel {{ color:#ffffff; }}
"""


def apply_dark_theme(app: QApplication) -> None:
    if app.property("fungus_dark"):
        return
    app.setStyle("Fusion")
    pal = QPalette()
    for role, color in ((QPalette.Window, PANEL), (QPalette.WindowText, TEXT), (QPalette.Base, INPUT),
                        (QPalette.AlternateBase, PANEL), (QPalette.Text, TEXT), (QPalette.Button, "#3a3d41"),
                        (QPalette.ButtonText, TEXT), (QPalette.ToolTipBase, PANEL), (QPalette.ToolTipText, TEXT),
                        (QPalette.Highlight, SELECT), (QPalette.HighlightedText, "#ffffff"),
                        (QPalette.BrightText, "#ffffff"), (QPalette.Link, "#3794ff"), (QPalette.Light, "#4a4a4a"),
                        (QPalette.Midlight, "#3a3a3a"), (QPalette.Mid, "#333333"), (QPalette.Dark, "#1b1b1b"),
                        (QPalette.Shadow, "#000000")):
        pal.setColor(role, QColor(color))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        pal.setColor(QPalette.Disabled, role, QColor("#6b6b6b"))
    app.setPalette(pal)
    app.setStyleSheet(STYLE)
    app.setProperty("fungus_dark", True)


def dark_title_bar(widget: QWidget) -> None:
    """Dark window title bar on Windows 10/11 (does nothing elsewhere)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        hwnd = int(widget.winId())
        value = ctypes.c_int(1)
        for attribute in (20, 19):
            if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attribute, ctypes.byref(value),
                                                          ctypes.sizeof(value)) == 0:
                break
    except Exception:
        pass
