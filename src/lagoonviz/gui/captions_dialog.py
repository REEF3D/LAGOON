# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""View → Captions: a title, a line under it, a note and numbers of the run on films and
saved images (lagoonviz.core.captions). Each row of the table is a number: what stands over
it, the time series and the column it is read from, and how it is written. A logo stands in a
corner. Kept with the session. The same window, without the logo, has the captions of a shot
(View → Shots).
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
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
    LOGO_LIMITS,
    LOGOS,
    NUMBER,
    SIZE_LIMITS,
    captions,
    numbers_at,
    series_named,
    sources,
)
from lagoonviz.core.legend import CORNERS
from lagoonviz.core.shots import captions_of

FIXED = "a fixed number"
#: the entry of the logos that asks for a file
FILE = "Picture file..."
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
    def __init__(self, parent: QWidget, session: Session, shot: int | None = None) -> None:
        """``shot``: the number of a shot whose own captions these are; None: the session's."""
        super().__init__(parent)
        self.setWindowTitle("Captions" if shot is None else f"Captions of shot {shot + 1}")
        self.session, self.shot = session, shot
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
        self._logo_row(form)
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
        note = QLabel(
            "Films, saved images and lagoon-render show them; the 3D view does not."
            if shot is None
            else "In place of the film's captions while this shot lasts; the logo stays."
        )
        note.setEnabled(False)
        box.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        self.none = QPushButton("No captions" if shot is None else "The film's captions")
        buttons.addButton(self.none, QDialogButtonBox.ResetRole)
        self.none.clicked.connect(lambda _on=False: self._take_away())
        buttons.rejected.connect(self.close)
        box.addWidget(buttons)
        self.show_captions()

    def _logo_row(self, form: QFormLayout) -> None:
        self.logo = QComboBox()
        self.logo.setToolTip("A logo in a corner of films and saved images")
        self.corner = QComboBox()
        for corner in CORNERS:
            self.corner.addItem(corner.capitalize(), corner)
        self.logo_size = QSpinBox()
        self.logo_size.setRange(*(round(100 * v) for v in LOGO_LIMITS))
        self.logo_size.setSingleStep(10)
        self.logo_size.setSuffix(" %")
        self.logo_size.setToolTip("100 %: a sixth of a wide picture")
        self.plate = QCheckBox("Light plate")
        self.plate.setToolTip("A light ground behind the logo, so that it is seen on dark water")
        line = QWidget()
        row = QHBoxLayout(line)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.logo, 1)
        for widget in (self.corner, self.logo_size, self.plate):
            row.addWidget(widget)
        form.addRow("Logo", line)
        self.logo.activated.connect(self._logo_chosen)
        self.corner.currentIndexChanged.connect(self._changed)
        self.logo_size.valueChanged.connect(self._changed)
        self.plate.toggled.connect(self._changed)
        if self.shot is not None:  # (a film has one logo)
            form.setRowVisible(line, False)

    def _show_logo(self, name: str) -> None:
        self.logo.clear()
        self.logo.addItem("None", "")
        for own in LOGOS:
            self.logo.addItem(own, own)
        own = {k.lower(): k for k in LOGOS}.get(name.lower(), name)
        if own and self.logo.findData(own) < 0:
            self.logo.addItem(Path(own).name, own)
        self.logo.addItem(FILE, FILE)
        self.logo.setCurrentIndex(max(self.logo.findData(own), 0))

    def _logo_chosen(self, _index: int = 0) -> None:
        if self.logo.currentData() == FILE:
            path, _ = QFileDialog.getOpenFileName(
                self, "Logo", "", "Pictures (*.png *.jpg *.jpeg *.tif *.tiff *.webp)"
            )
            self._quiet = True
            try:
                self._show_logo(path or self._said()["logo"])
            finally:
                self._quiet = False
        self._changed()

    # ------------------------------------------------------------- whose they are
    def _said(self) -> dict:
        """The captions shown here, whole."""
        scene = self.session.scene
        if self.shot is None or not self.shot < len(scene.shots):
            return captions(scene.captions)
        return captions(captions_of(scene.captions, scene.shots[self.shot]))

    def _say(self, **settings) -> None:
        if self.shot is None:
            self.session.set_captions(**settings)
        elif self.shot < len(self.session.scene.shots):
            words = {k: v for k, v in settings.items() if not k.startswith("logo")}
            self.session.change_shot(self.shot, captions=words)

    def _take_away(self) -> None:
        if self.shot is None:
            self.session.set_captions(reset=True)
        elif self.shot < len(self.session.scene.shots):
            self.session.change_shot(self.shot, captions=None)

    # ------------------------------------------------------------- showing
    def on_scene(self, event: str, _item: str = "") -> None:
        if event in ("captions", "shots", "reset") and not self._quiet:
            self.show_captions()

    def show_captions(self) -> None:
        """The fields as the session has them."""
        said = self._said()
        self._quiet = True
        try:
            for key, field in self.fields.items():
                field.setText(said[key])
            self.size_.setValue(round(100 * said["size"]))
            self._show_logo(said["logo"])
            self.corner.setCurrentIndex(self.corner.findData(said["logo_corner"]))
            self.logo_size.setValue(round(100 * said["logo_size"]))
            self.plate.setChecked(said["logo_plate"])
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
            numbers_at(self.session, self.session.scene.time, self._said())
        ):
            if row >= self.table.rowCount():
                break
            self.table.cellWidget(row, 8).setText(f"{value} {unit}".strip())
        self.remove.setEnabled(self.table.rowCount() > 0)
        for widget in (self.corner, self.logo_size, self.plate):
            widget.setEnabled(bool(self.logo.currentData()))
        shots = self.session.scene.shots
        if self.shot is None:
            self.none.setEnabled(bool(self.session.scene.captions))
        elif self.shot < len(shots):
            self.none.setEnabled(shots[self.shot]["captions"] is not None)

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
            self._say(
                **{k: f.text() for k, f in self.fields.items()},
                size=self.size_.value() / 100,
                numbers=numbers,
                logo=self.logo.currentData() or "",
                logo_corner=self.corner.currentData(),
                logo_size=self.logo_size.value() / 100,
                logo_plate=self.plate.isChecked(),
            )
        finally:
            self._quiet = False
        self._show_now()


def _float(text: str, otherwise: float) -> float:
    try:
        return float(text.replace(",", "."))
    except ValueError:
        return otherwise
