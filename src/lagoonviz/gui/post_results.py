# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Run mode › *Wave tanks*: a row of numbers per post-processed run (incident height,
Kr, spurious waves, the height lost along the tank, notes), and › *Discharge and flood*
(:class:`FloodResults`: discharges, water balances, flooded land), saved for a spreadsheet
(the numbers: :mod:`lagoonviz.core.nwt`, :mod:`lagoonviz.core.flood`)."""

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

from lagoonviz.core import flood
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
    NAME, FILE = "postResults", "wave tanks.xlsx"
    HINT = "A dash: the gauges do not tell it, the notes say why."

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName(self.NAME)
        self.results: list[tuple[str, Result]] = []
        self.table = QTableWidget(0, 0)
        self.table.setObjectName(f"{self.NAME}Table")
        self._heads([(c[0], c[3]) for c in RESULT_COLUMNS])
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
        self.hint = QLabel(self.HINT)
        self.hint.setStyleSheet(f"color: {COLORS['dim']};")
        top = QHBoxLayout()
        top.addWidget(self.hint, 1)
        top.addWidget(self.save_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addWidget(self.table, 1)

    def _heads(self, heads: list[tuple[str, str]]) -> None:
        """The columns: (title, what it is)."""
        self.table.setColumnCount(len(heads))
        self.table.setHorizontalHeaderLabels([title for title, _tip in heads])
        for index, (_title, tip) in enumerate(heads):
            self.table.horizontalHeaderItem(index).setToolTip(tip)

    @staticmethod
    def has(result: Result) -> bool:
        """Whether a run belongs in this table."""
        return bool(result.waves) or not flood.has_flood(result)

    def show_results(self, results: list[tuple[str, Result]]) -> None:
        self.results = [(i, one) for i, one in results if self.has(one)]
        self._fill()

    def _fill(self) -> None:
        results = self.results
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
                str(Path.home() / self.FILE),
                "Excel (*.xlsx);;CSV (*.csv)",
            )
        if not path:
            return None
        try:
            return str(write_table([result for _id, result in self.results], path))
        except OSError as error:
            QMessageBox.warning(self, "Not saved", f"{path}: {error.strerror or error}")
            return None


class FloodResults(PostResults):
    """Discharges through lines, water balances and the flooded land, a row per run: the
    columns are the lines the runs have, after what their campaign varied."""

    NAME, FILE = "floodResults", "discharge and flood.xlsx"
    HINT = "The same lines for all runs of a series: Post-processing…, Discharge and flood."

    @staticmethod
    def has(result: Result) -> bool:
        return flood.has_flood(result)

    def _fill(self) -> None:
        columns, rows = flood.table([one for _id, one in self.results])
        self._heads([(_two_lines(name), name) for name in columns])
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                number = isinstance(value, int | float) or value is None
                cell = QTableWidgetItem(flood.said(value) if number else str(value))
                if number:
                    cell.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                elif columns[c] == "notes":
                    cell.setToolTip("\n".join(self.results[r][1].notes))
                self.table.setItem(r, c, cell)


def _two_lines(name: str) -> str:
    """A line's name over its number's: "Weir: volume [m3]"."""
    line, colon, rest = name.partition(": ")
    text = f"{line}\n{rest}" if colon else name[:1].upper() + name[1:]
    return text.replace("m3", "m³").replace("m2", "m²").replace("+/-", "±")


__all__ = ["RESULT_COLUMNS", "FloodResults", "PostResults", "shown_value"]
