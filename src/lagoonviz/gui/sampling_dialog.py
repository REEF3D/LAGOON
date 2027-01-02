# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Gauges or a section to read from a finished run: where, from which output, what.

The places come from clicks in the 2D view; here they are seen as numbers, changed or
typed (or pasted from a table), and the output and its variables chosen.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core import discharge, sampling, verticals
from lagoonviz.core.session_parts.results import sources_of

#: what the variables are called here (others: by their own name)
NAMES = {"velocity": "velocity", "depth": "water depth", "Hs": "Hs", "pressure": "pressure",
         "kin": "turbulent energy"}  # fmt: skip


class SamplingDialog(QDialog):
    """``recipe`` as it is so far; :meth:`recipe` as wanted. ``again``: the places are to
    be clicked again (*Pick in the view*)."""

    def __init__(
        self, session, case_id: str, recipe, parent: QWidget | None = None, also: str = ""
    ) -> None:
        super().__init__(parent)
        self.session, self.case_id = session, case_id
        self.kind = recipe.kind
        self.again = False
        gauges, self.flows = self.kind == "gauges", self.kind in sampling.FLOWS
        upright = self.kind == "verticals"
        self.setObjectName("samplingDialog")
        titles = {
            "gauges": "Gauges after the run",
            "section": "Section after the run",
            "discharge": "Discharge through a line",
            "balance": "Water balance of an area",
            "verticals": "Vertical profiles after the run",
        }
        self.setWindowTitle(titles[self.kind])
        self.setMinimumWidth(460)
        self.name = QLineEdit(recipe.name)
        self.name.setObjectName("samplingName")
        self.where = QComboBox()
        self.where.setObjectName("samplingWhere")
        self.where.addItem("on the water surface", False)
        case = session.data.case(case_id)
        if gauges and sampling.sources(case, volume=True):
            self.where.addItem("in the water, at a height z each", True)
        self.source = QComboBox()
        self.source.setObjectName("samplingSource")
        self.table = QTableWidget(0, 3)
        self.table.setObjectName("samplingPoints")
        self.table.setHorizontalHeaderLabels(["x [m]", "y [m]", "z [m]"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setMinimumHeight(130)
        self.table.setToolTip("Rows of x and y can be pasted from a spreadsheet")
        paste = QShortcut(QKeySequence.Paste, self.table)
        paste.setContext(Qt.WidgetShortcut)
        paste.activated.connect(self.paste)
        add, remove = QPushButton("Add"), QPushButton("Remove")
        add.clicked.connect(lambda: self._add_row(self._after_last()))
        remove.clicked.connect(self._remove_rows)
        pick = QPushButton("Pick in the view")
        pick.setObjectName("samplingPick")
        pick.setToolTip("Click them in the 2D view from above; those here are taken up")
        pick.clicked.connect(self._pick)
        side = QVBoxLayout()
        for button in (add, remove, pick):
            button.setAutoDefault(False)
            side.addWidget(button)
        side.addStretch(1)
        places = QHBoxLayout()
        places.addWidget(self.table, 1)
        places.addLayout(side)
        self.boxes: dict[str, QCheckBox] = {}
        self.variables = QGridLayout()
        self._wanted = recipe.variables
        self.spacing = QDoubleSpinBox()
        self.spacing.setObjectName("samplingSpacing")
        self.spacing.setDecimals(3)
        self.spacing.setRange(0.0, 1e6)
        self.spacing.setSuffix(" m")
        self.spacing.setSpecialValueText("the grid's")
        self.spacing.setValue(recipe.spacing)
        self.positive = QComboBox()
        self.positive.setObjectName("samplingPositive")
        self.positive.addItem("to the left of the line, along it", False)
        self.positive.addItem("to the right of the line, along it", True)
        self.positive.setCurrentIndex(int(recipe.turned))
        self.positive.setToolTip("Shown by the arrow on the line in the view")
        self.other = QComboBox()
        self.other.setObjectName("samplingOther")
        self.other.setToolTip("The same places in another case, drawn dashed with this one")
        self.other.addItem("no other run", "")
        for item in session.scene:
            if item.kind == "case" and item.id != case_id:
                self.other.addItem(item.name, item.id)
        self.other.setCurrentIndex(max(self.other.findData(also), 0))
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setEnabled(False)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        form.addRow("Name", self.name)
        if self.where.count() > 1:
            form.addRow("Measured", self.where)
        form.addRow("Read from", self.source)
        form.addRow("Places" if gauges or upright else "Corners", places)
        if not self.flows:
            form.addRow("Values" if upright else "Also", self.variables)
        if self.kind == "discharge":
            form.addRow("Positive", self.positive)
        if not gauges and not upright:
            form.addRow("A point every", self.spacing)
        if self.other.count() > 1:
            form.addRow("Compare with", self.other)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Read the outputs")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.note)
        layout.addWidget(self.buttons)
        for point in recipe.points:
            self._add_row(point)
        if recipe.in_volume:
            self.where.setCurrentIndex(max(self.where.findData(True), 0))
        self._sources(recipe.source)
        self.where.currentIndexChanged.connect(lambda _i: self._sources())
        self.source.currentIndexChanged.connect(lambda _i: self._source_chosen())
        self.table.itemChanged.connect(lambda _item: self._tell())

    # ------------------------------------------------------------- places
    @property
    def in_volume(self) -> bool:
        return bool(self.where.currentData())

    def _add_row(self, point) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        for column in range(3):
            text = f"{point[column]:.10g}" if column < len(point) else ""
            self.table.setItem(row, column, QTableWidgetItem(text))

    def _after_last(self) -> tuple[float, ...]:
        try:
            return self.points()[-1]
        except (ValueError, IndexError):
            return (0.0, 0.0)

    def _remove_rows(self) -> None:
        rows = {i.row() for i in self.table.selectedIndexes()} or {self.table.rowCount() - 1}
        for row in sorted(rows, reverse=True):
            self.table.removeRow(row)
        self._tell()

    def paste(self, text: str = "") -> None:
        """Rows of two or three numbers from the clipboard, added to the table."""
        text = text or QGuiApplication.clipboard().text()
        for line in text.splitlines():
            decimal_comma = "." not in line and "," in line and ("\t" in line or ";" in line)
            line = line.replace(",", "." if decimal_comma else " ").replace(";", " ")
            try:
                numbers = [float(v) for v in line.split()]
            except ValueError:
                continue  # a heading
            if len(numbers) in (2, 3):
                self._add_row(numbers)
        self._tell()

    def points(self) -> list[tuple[float, ...]]:
        """The places as typed; ValueError says which is no number."""
        found = []
        for row in range(self.table.rowCount()):
            texts = [
                (self.table.item(row, c).text() if self.table.item(row, c) else "").strip()
                for c in range(3 if self.in_volume else 2)
            ]
            if not any(texts):
                continue
            try:
                found.append(tuple(float(t.replace(",", ".")) for t in texts))
            except ValueError:
                raise ValueError(f"Row {row + 1}: a number is missing") from None
        return found

    def _pick(self) -> None:
        self.again = True
        self.reject()

    # ------------------------------------------------------------- outputs
    def _sources(self, wanted: str = "") -> None:
        self.table.setColumnHidden(2, not self.in_volume)
        self.source.blockSignals(True)
        self.source.clear()
        asked = sampling.Recipe(self.kind, [(0.0, k, 0.0)[: 2 + self.in_volume] for k in range(3)])
        for dataset in sources_of(self.session.data.case(self.case_id), asked):
            self.source.addItem(dataset.label, dataset.key)
        self.source.setCurrentIndex(max(self.source.findData(wanted), 0))
        self.source.blockSignals(False)
        self._source_chosen()

    def dataset(self):
        return self.session.data.case(self.case_id).datasets.get(self.source.currentData() or "")

    def _source_chosen(self) -> None:
        dataset = self.dataset()
        for box in self.boxes.values():
            self.variables.removeWidget(box)
            box.deleteLater()
        self.boxes = {}
        if dataset is not None:
            wanted, known = self._wanted, sampling.variables_of(dataset)
            if self.kind == "verticals":
                known = verticals.variables_of(dataset)
                wanted = verticals.usual_variables(dataset) if wanted is None else wanted
            if wanted is None:
                wanted = sampling.usual_variables(dataset, self.in_volume)
            for k, name in enumerate(known):
                box = QCheckBox(NAMES.get(name, name))
                box.setObjectName(f"sampling_{name}")
                box.setChecked(name in wanted)
                box.toggled.connect(lambda _on: self._tell())
                self.boxes[name] = box
                self.variables.addWidget(box, k // 3, k % 3)
        self._tell()

    def _tell(self) -> None:
        """What the outputs allow: their number and interval."""
        dataset = self.dataset()
        ok = self.buttons.button(QDialogButtonBox.Ok)
        try:
            count = len(self.points())
        except ValueError as error:
            self.note.setText(str(error))
            ok.setEnabled(False)
            return
        whole = self.kind == "balance" and not count
        enough = whole or count >= sampling.KINDS[self.kind][1]
        if self.kind == "verticals":  # (the height itself is no value)
            enough = enough and any(box.isChecked() for box in self.boxes.values())
        ok.setEnabled(dataset is not None and enough)
        if dataset is None:
            self.note.setText("The case has no outputs to read from")
            return
        times = np.asarray(self.session.data.dataset_times(dataset))
        if self.flows:
            self.note.setText(self._flow_note(dataset, times, whole))
            return
        text = f"{len(times)} outputs"
        if self.kind == "verticals":
            text += ", each read from the bed to the surface at the grid's own levels"
        elif len(times) > 1 and self.session.data.time_in_seconds():
            step = float(np.median(np.diff(times)))
            text += (
                f", one every {step:.3g} s: good for waves of about {10 * step:.2g} s and "
                "longer; a shorter peak, as of an impact, falls between them"
            )
        self.note.setText(text)

    def _flow_note(self, dataset, times, whole: bool) -> str:
        text = f"{len(times)} outputs"
        if len(times) > 1 and self.session.data.time_in_seconds():
            text += f", one every {float(np.median(np.diff(times))):.3g} s"
        if whole:
            text = f"No corners: the whole domain but its outermost cells. {text}"
        if discharge.is_approximate(dataset):
            text += (
                ". The velocity at the surface stands in for that over the depth: right for "
                "long waves, too much under short ones and in currents"
            )
        return text

    def other_case(self) -> str:
        """The case to read the same places in too ("": none)."""
        return str(self.other.currentData() or "")

    def recipe(self) -> sampling.Recipe:
        """As chosen (the name empty: the next free one)."""
        first = self.source.currentIndex() == 0
        return sampling.Recipe(
            self.kind,
            self.points(),
            "" if first else str(self.source.currentData()),
            None if self.flows else [n for n, box in self.boxes.items() if box.isChecked()],
            float(self.spacing.value()) if self.kind == "section" else 0.0,
            self.name.text().strip(),
            self.kind == "discharge" and bool(self.positive.currentData()),
        )
