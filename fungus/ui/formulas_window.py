"""The Formulas window: every calculation of a measurement, with the numbers of the image on screen filled in."""
from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QDialog, QHBoxLayout, QPushButton, QTextBrowser, QVBoxLayout

from fungus.ui.theme import BG, DIM, GOOD, TEXT


class FormulasWindow(QDialog):
    """Non-modal window listing every calculation, with the numbers of the picture on screen filled in."""

    def __init__(self, parent):
        super().__init__(parent, Qt.Tool)
        self.setWindowTitle("Formulas")
        self.resize(760, 640)
        lay = QVBoxLayout(self)
        self.text = QTextBrowser()
        self.text.setOpenLinks(False)
        lay.addWidget(self.text)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(close)
        lay.addLayout(row)

    def show_sections(self, sections: list, note: str):
        rows = []
        for title, items in sections:
            rows.append(f'<h3 style="color:{TEXT}; margin:14px 0 4px 0;">{title}</h3>'
                        f'<table cellspacing="0" cellpadding="3" width="100%">')
            for what, formula, working in items:
                rows.append(f'<tr><td width="22%" style="color:{TEXT};"><b>{what}</b></td>'
                            f'<td style="color:{DIM};">{formula}</td></tr>')
                if working:
                    rows.append(f'<tr><td></td><td style="color:{GOOD};">{working}</td></tr>')
            rows.append("</table>")
        html = (f'<body style="background:{BG}; color:{TEXT};">'
                f'<p style="color:{DIM};">{note}</p>{"".join(rows)}</body>')
        bar = self.text.verticalScrollBar().value()
        self.text.setHtml(html)
        self.text.verticalScrollBar().setValue(bar)
