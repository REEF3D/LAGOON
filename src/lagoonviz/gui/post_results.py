# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Run mode › *Wave tanks*: a row of numbers per post-processed run (incident height,
Kr, spurious waves, the height lost along the tank, notes), saved for a spreadsheet
(the numbers: :mod:`lagoonviz.core.nwt`)."""

from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.nwt import Result, write_table
from lagoonviz.gui.theme import COLORS

#: the columns: title, key of Result.row(), format, what it is
RESULT_COLUMNS = (
    ("Run", "case", "", "Double-click a row to open its results"),
    ("Waves", "waves", "", "The waves of ctrl.txt"),
    ("H, Hs [m]", "H incident [m]", "4g", "Height of the incident waves (irregular: Hm0)"),
    ("of target", "H incident / target", "%", "Incident wave height over that of ctrl.txt"),
    ("Kr", "Kr", "3f", "Reflection coefficient: reflected over incident wave height"),
    (
        "±",
        "Kr +/-",
        "3f",
        "How much Kr changes without one of the gauges, or from the first to the second half "
        "of the time window",
    ),
    (
        "Lost per L",
        "height lost per wave length",
        "%",
        "Wave height lost along the tank per wave length: numerical damping, friction",
    ),
    (
        "Free 2nd",
        "free 2nd harmonic / H",
        "%",
        "Regular waves: the spurious second harmonic, of the wave's amplitude",
    ),
    (
        "Free long",
        "free long waves / Hs",
        "%",
        "Irregular waves: the spurious long waves below half the peak frequency, of Hs",
    ),
    ("Notes", "notes", "", "What the analysis says about itself"),
)


def shown_value(value, how: str) -> str:
    if value is None or not math.isfinite(value):
        return "–"
    if how == "%":
        return f"{round(value, 3) + 0.0:.1%}"  # (+ 0.0: no "-0.0%")
    return f"{value:.{how}}"


class PostResults(QWidget):
    """The table. ``chosen`` and ``opened``: a run's id."""

    chosen = Signal(str)
    opened = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("postResults")
        self.results: list[tuple[str, Result]] = []
        self.table = QTableWidget(0, len(RESULT_COLUMNS))
        self.table.setObjectName("postResultsTable")
        self.table.setHorizontalHeaderLabels([c[0] for c in RESULT_COLUMNS])
        for index, column in enumerate(RESULT_COLUMNS):
            self.table.horizontalHeaderItem(index).setToolTip(column[3])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.cellClicked.connect(lambda r, _c: self.chosen.emit(self.results[r][0]))
        self.table.cellDoubleClicked.connect(lambda r, _c: self.opened.emit(self.results[r][0]))
        self.save_button = QPushButton("Save table…")
        self.save_button.setToolTip("The table as Excel or CSV")
        self.save_button.clicked.connect(lambda: self.save())
        self.hint = QLabel("A dash: the gauges do not tell it, the notes say why.")
        self.hint.setStyleSheet(f"color: {COLORS['dim']};")
        top = QHBoxLayout()
        top.addWidget(self.hint, 1)
        top.addWidget(self.save_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addWidget(self.table, 1)

    def show_results(self, results: list[tuple[str, Result]]) -> None:
        self.results = results
        self.table.setRowCount(len(results))
        for r, (_job_id, result) in enumerate(results):
            row = result.row()
            for c, (_title, key, how, _tip) in enumerate(RESULT_COLUMNS):
                value = row[key]
                cell = QTableWidgetItem(shown_value(value, how) if how else str(value or ""))
                if how:
                    cell.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                elif key == "notes":
                    cell.setToolTip("\n".join(result.notes))
                self.table.setItem(r, c, cell)

    def select_run(self, job_id: str) -> None:
        row = next((r for r, (one, _res) in enumerate(self.results) if one == job_id), -1)
        if row >= 0:
            self.table.selectRow(row)
        else:
            self.table.clearSelection()

    def save(self, path: str | None = None) -> str | None:
        if not path:
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Save the table",
                str(Path.home() / "wave tanks.xlsx"),
                "Excel (*.xlsx);;CSV (*.csv)",
            )
        if not path:
            return None
        try:
            return str(write_table([result for _id, result in self.results], path))
        except OSError as error:
            QMessageBox.warning(self, "Not saved", f"{path}: {error.strerror or error}")
            return None


__all__ = ["RESULT_COLUMNS", "PostResults", "shown_value"]
