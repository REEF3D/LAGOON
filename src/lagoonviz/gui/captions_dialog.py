# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""View → Captions: a title, a line under it, a note and numbers of the run on films and
saved images (lagoonviz.core.captions). Each row of the table is a number: what stands over
it, the time series and the column it is read from, and how it is written. Kept with the
session.
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core import Session
from lagoonviz.core.captions import (
    NUMBER,
    SIZE_LIMITS,
    captions,
    numbers_at,
    series_named,
    sources,
)

FIXED = "a fixed number"
HEADS = (
    ("Label", "What stands over the number"),
    ("Read from", "The time series of the run, or a fixed number"),
    (
        "Column",
        "The column of the series, or the fixed number. Several, by commas or with *, give the "
        "highest: peg_*_tension",
    ),
    ("Times", "The number is multiplied by this: 0.001 turns N into kN"),
    ("Unit", "What stands after the number"),
    ("Decimals", ""),
    ("Change", "The change since the start of the record, not the value itself"),
    ("+ / \u2212 words", "Two words by a comma instead of the sign: forward, aft"),
    ("Now", "At the time shown"),
)


class CaptionsDialog(QDialog):
    def __init__(self, parent: QWidget, session: Session) -> None:
        super().__init__(parent)
        self.setWindowTitle("Captions")
        self.session = session
        self._quiet = False
        box = QVBoxLayout(self)
        form = QFormLayout()
        self.fields: dict[str, QLineEdit] = {}
        for key, label, tip in (
            ("title", "Title", "Upper left, bold"),
            ("subtitle", "Under it", "A line under the title"),
            ("note", "Note", "Lower right, such as: 8 times real time"),
        ):
            field = self.fields[key] = QLineEdit()
            field.setToolTip(tip)
            field.editingFinished.connect(self._changed)
            form.addRow(label, field)
        self.size_ = QSpinBox()
        self.size_.setRange(*(round(100 * v) for v in SIZE_LIMITS))
        self.size_.setSingleStep(10)
        self.size_.setSuffix(" %")
        self.size_.valueChanged.connect(self._changed)
        form.addRow("Size", self.size_)
        box.addLayout(form)
        self.table = QTableWidget(0, len(HEADS))
        self.table.setHorizontalHeaderLabels([h for h, _ in HEADS])
        for k, (_, tip) in enumerate(HEADS):
            self.table.horizontalHeaderItem(k).setToolTip(tip)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setMinimumSize(900, 170)
        box.addWidget(self.table)
        row = QHBoxLayout()
        self.add = QPushButton("Add a number")
        self.add.clicked.connect(lambda _on=False: self._add())
        self.remove = QPushButton("Remove")
        self.remove.clicked.connect(lambda _on=False: self._remove())
        row.addWidget(self.add)
        row.addWidget(self.remove)
        row.addStretch(1)
        box.addLayout(row)
        note = QLabel("Films, saved images and lagoon-render show them; the 3D view does not.")
        note.setEnabled(False)
        box.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        self.none = QPushButton("No captions")
        buttons.addButton(self.none, QDialogButtonBox.ResetRole)
        self.none.clicked.connect(lambda _on=False: self.session.set_captions(reset=True))
        buttons.rejected.connect(self.close)
        box.addWidget(buttons)
        self.show_captions()

    # ------------------------------------------------------------- showing
    def on_scene(self, event: str, _item: str = "") -> None:
        if event in ("captions", "reset") and not self._quiet:
            self.show_captions()

    def show_captions(self) -> None:
        """The fields as the session has them."""
        said = captions(self.session.scene.captions)
        self._quiet = True
        try:
            for key, field in self.fields.items():
                field.setText(said[key])
            self.size_.setValue(round(100 * said["size"]))
            self.table.setRowCount(0)
            for number in said["numbers"]:
                self._row(number)
        finally:
            self._quiet = False
        self._show_now()

    def _row(self, n: dict) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)

        def line(column: int, text: str, width: int = 0) -> None:
            field = QLineEdit(text)
            field.setToolTip(HEADS[column][1])
            if width:
                field.setMinimumWidth(width)
            field.editingFinished.connect(self._changed)
            self.table.setCellWidget(row, column, field)

        line(0, n["label"], 150)
        source = QComboBox()
        source.addItem(FIXED, "")
        for key, label in sources(self.session).items():
            source.addItem(label, key)
        fixed = n["value"] is not None
        if not fixed and source.findData(n["source"]) < 0:
            source.addItem(n["source"], n["source"])  # not in the cases that are open
        source.setCurrentIndex(0 if fixed else source.findData(n["source"]))
        self.table.setCellWidget(row, 1, source)
        column = QComboBox()
        column.setEditable(True)
        column.setMinimumWidth(150)
        column.setToolTip(HEADS[2][1])
        self.table.setCellWidget(row, 2, column)
        self._columns(row)
        column.setCurrentText(f"{n['value']:g}" if fixed else n["columns"])
        source.currentIndexChanged.connect(lambda _i, c=column: self._other_source(c))
        column.lineEdit().editingFinished.connect(self._changed)
        column.activated.connect(self._changed)
        line(3, f"{n['factor']:g}", 60)
        line(4, n["unit"], 60)
        decimals = QSpinBox()
        decimals.setRange(0, 6)
        decimals.setValue(n["decimals"])
        decimals.valueChanged.connect(self._changed)
        self.table.setCellWidget(row, 5, decimals)
        change = QCheckBox()
        change.setToolTip(HEADS[6][1])
        change.setChecked(n["from_start"])
        change.toggled.connect(self._changed)
        self.table.setCellWidget(row, 6, change)
        line(7, ", ".join(n["signs"] or []), 90)
        self.table.setCellWidget(row, 8, QLabel())

    def _columns(self, row: int) -> None:
        source, column = self.table.cellWidget(row, 1), self.table.cellWidget(row, 2)
        column.clear()
        series = series_named(self.session, source.currentData() or "")
        if series is not None:
            column.addItems(series.names)

    def _show_now(self) -> None:
        for row, (_, value, unit) in enumerate(
            numbers_at(self.session, self.session.scene.time)[: self.table.rowCount()]
        ):
            self.table.cellWidget(row, 8).setText(f"{value} {unit}".strip())
        self.remove.setEnabled(self.table.rowCount() > 0)
        self.none.setEnabled(bool(self.session.scene.captions))

    # ------------------------------------------------------------- changing
    def _other_source(self, column: QComboBox) -> None:
        for row in range(self.table.rowCount()):
            if self.table.cellWidget(row, 2) is column:
                self._quiet, before = True, self._quiet
                self._columns(row)
                if not self.table.cellWidget(row, 1).currentData():
                    column.setCurrentText("0")
                self._quiet = before
        self._changed()

    def _add(self) -> None:
        known = list(sources(self.session))
        new = {"source": known[0]} if known else {"value": 0.0}
        self._row(NUMBER | {"label": "Number"} | new)
        self._changed()
        self.table.selectRow(self.table.rowCount() - 1)

    def _remove(self) -> None:
        row = self.table.currentRow()
        self.table.removeRow(row if row >= 0 else self.table.rowCount() - 1)
        self._changed()

    def _changed(self, *_args) -> None:
        if self._quiet:
            return
        numbers = []
        for row in range(self.table.rowCount()):
            cell = [self.table.cellWidget(row, k) for k in range(8)]
            source, column = cell[1].currentData(), cell[2].currentText().strip()
            signs = [w.strip() for w in cell[7].text().split(",") if w.strip()]
            numbers.append(
                {
                    "label": cell[0].text(),
                    "source": source or "",
                    "columns": column if source else "",
                    "value": None if source else _float(column, 0.0),
                    "factor": _float(cell[3].text(), 1.0),
                    "unit": cell[4].text(),
                    "decimals": cell[5].value(),
                    "from_start": cell[6].isChecked(),
                    "signs": signs if len(signs) == 2 else None,
                }
            )
        self._quiet = True  # (the fields are what the session gets)
        try:
            self.session.set_captions(
                **{k: f.text() for k, f in self.fields.items()},
                size=self.size_.value() / 100,
                numbers=numbers,
            )
        finally:
            self._quiet = False
        self._show_now()


def _float(text: str, otherwise: float) -> float:
    try:
        return float(text.replace(",", "."))
    except ValueError:
        return otherwise
