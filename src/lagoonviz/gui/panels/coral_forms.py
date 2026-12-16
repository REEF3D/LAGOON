# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A form of the CORAL tool drawn from its description (``core.coral.forms``):
group boxes of fields, choices, check boxes, notes and tables, filled from a model
and saying each change as ``changed(path, value)`` (a table: its whole list).

    form = SpecForm(FORMS["floating"])
    form.changed.connect(lambda path, value: ...)
    form.fill(model)
"""

from __future__ import annotations

import dataclasses
import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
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

from lagoonviz.core.coral.forms import Check, Choice, Field, Note, Table, get


def number_text(value: float) -> str:
    if value == 0:
        return "0"
    if abs(value) >= 1e6 or abs(value) < 1e-3:
        return f"{value:.4g}"
    return f"{value:.6g}"


class SpecForm(QWidget):
    """The groups of a kind's form (module doc)."""

    #: a value changed: (path, value); a table: (path, its rows)
    changed = Signal(str, object)
    #: a value refused: (message)
    refused = Signal(str)

    def __init__(self, groups, parent=None) -> None:
        super().__init__(parent)
        self.groups = groups
        self.model = None
        self._filling = False
        self._boxes: list[tuple[QGroupBox, object]] = []
        self._widgets: list[tuple[object, QWidget]] = []
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        for group in groups:
            box = QGroupBox(group.title)
            form = QFormLayout(box)
            for item in group.items:
                widget = self._widget(item)
                if isinstance(item, (Field, Choice)):
                    form.addRow(item.label, widget)
                else:
                    form.addRow(widget)
                self._widgets.append((item, widget))
            column.addWidget(box)
            self._boxes.append((box, group))

    # ------------------------------------------------------------ widgets
    def _widget(self, item) -> QWidget:
        if isinstance(item, Field):
            field = QLineEdit()
            field.setObjectName(f"coral_{item.path}")
            field.setToolTip(item.tip)
            field.editingFinished.connect(lambda i=item, w=field: self._field(i, w))
            return field
        if isinstance(item, Choice):
            box = QComboBox()
            box.setObjectName(f"coral_{item.path}")
            for key, text in item.options.items():
                box.addItem(text, key)
            box.setToolTip(item.tip)
            box.currentIndexChanged.connect(lambda _i, i=item, w=box: self._choice(i, w))
            return box
        if isinstance(item, Check):
            box = QCheckBox(item.label)
            box.setObjectName(f"coral_{item.path}")
            box.setToolTip(item.tip)
            box.toggled.connect(lambda on, i=item: self._say(i.path, bool(on)))
            return box
        if isinstance(item, Note):
            label = QLabel()
            label.setWordWrap(True)
            return label
        if isinstance(item, Table):
            return _TableWidget(self, item)
        raise TypeError(item)

    def table(self, path: str):
        """The table widget of a path (tests)."""
        return next(w for i, w in self._widgets if isinstance(i, Table) and i.path == path)

    def text_of_notes(self) -> str:
        """The notes' texts of the visible groups (tests)."""
        out = []
        for box, group in self._boxes:
            if box.isVisible():
                out += [
                    w.text() for i, w in self._widgets if isinstance(i, Note) and i in group.items
                ]
        return "\n".join(out)

    def field(self, path: str) -> QWidget:
        return next(w for i, w in self._widgets if getattr(i, "path", None) == path)

    # -------------------------------------------------------------- fill
    def fill(self, model) -> None:
        self.model = model
        self._filling = True
        try:
            for box, group in self._boxes:
                box.setVisible(group.visible is None or bool(group.visible(model)))
            for item, widget in self._widgets:
                if isinstance(item, Field):
                    widget.setText(number_text(get(model, item.path) / item.factor))
                    widget.setEnabled(item.when is None or bool(item.when(model)))
                elif isinstance(item, Choice):
                    widget.setCurrentIndex(max(0, widget.findData(get(model, item.path))))
                elif isinstance(item, Check):
                    widget.setChecked(bool(get(model, item.path)))
                elif isinstance(item, Note):
                    widget.setText(item.text(model))
                elif isinstance(item, Table):
                    widget.fill(model)
        finally:
            self._filling = False

    # ------------------------------------------------------------ changes
    def _say(self, path: str, value) -> None:
        if not self._filling and self.model is not None:
            self.changed.emit(path, value)

    def _field(self, item: Field, widget: QLineEdit) -> None:
        if self._filling or self.model is None:
            return
        try:
            value = float(widget.text().replace(",", ".")) * item.factor
        except ValueError:
            self.refused.emit(f"{widget.text()!r} is not a number")
            self.fill(self.model)
            return
        if not math.isfinite(value):
            self.fill(self.model)
            return
        if value != get(self.model, item.path):
            self._say(item.path, value)

    def _choice(self, item: Choice, box: QComboBox) -> None:
        if (
            not self._filling
            and self.model is not None
            and box.currentData() != get(self.model, item.path)
        ):
            self._say(item.path, box.currentData())


class _TableWidget(QWidget):
    """A table of a form: its rows (dataclasses or numbers), rows added and removed."""

    def __init__(self, form: SpecForm, item: Table) -> None:
        super().__init__()
        self.form, self.item = form, item
        self.columns = []
        self.grid = QTableWidget(0, 1)
        self.grid.setObjectName(f"coral_{item.path}")
        self.grid.setToolTip(item.tip)
        self.grid.verticalHeader().setVisible(False)
        self.grid.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.grid.setMinimumHeight(110)
        self.grid.cellChanged.connect(lambda _r, _c: self._commit())
        add, remove = QPushButton("Add row"), QPushButton("Remove row")
        add.clicked.connect(self.add_row)
        remove.clicked.connect(self.remove_row)
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.addWidget(add)
        buttons.addWidget(remove)
        buttons.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.grid)
        layout.addLayout(buttons)

    def rows(self) -> list:
        return list(get(self.form.model, self.item.path))

    def fill(self, model) -> None:
        columns = self.item.columns
        self.columns = columns(model) if callable(columns) else columns
        rows = list(get(model, self.item.path))
        self.grid.blockSignals(True)
        self.grid.setColumnCount(len(self.columns))
        self.grid.setHorizontalHeaderLabels([c.header for c in self.columns])
        self.grid.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, col in enumerate(self.columns):
                value = row if not col.attr else getattr(row, col.attr)
                if col.flag:
                    cell = QTableWidgetItem()
                    cell.setFlags(cell.flags() | Qt.ItemIsUserCheckable)
                    cell.setCheckState(Qt.Checked if value else Qt.Unchecked)
                elif col.text:
                    cell = QTableWidgetItem(str(value))
                else:
                    cell = QTableWidgetItem(number_text(value / col.factor))
                self.grid.setItem(r, c, cell)
        self.grid.blockSignals(False)

    def _read(self) -> list | None:
        old = self.rows()
        rows = []
        for r in range(self.grid.rowCount()):
            base = old[r] if r < len(old) else self._new(old)
            row = dataclasses.replace(base) if dataclasses.is_dataclass(base) else base
            for c, col in enumerate(self.columns):
                cell = self.grid.item(r, c)
                if col.flag:
                    value = cell is not None and cell.checkState() == Qt.Checked
                elif col.text:
                    value = cell.text().strip() if cell is not None else ""
                else:
                    try:
                        value = float(cell.text().replace(",", ".")) * col.factor
                    except (AttributeError, ValueError):
                        return None
                if col.attr:
                    setattr(row, col.attr, value)
                else:
                    row = value
            rows.append(row)
        return rows

    def _new(self, old: list):
        if old:
            last = old[-1]
            return dataclasses.replace(last) if dataclasses.is_dataclass(last) else last
        return self.item.row()

    def _commit(self) -> None:
        if self.form._filling or self.form.model is None:
            return
        rows = self._read()
        if rows is None:
            self.form.refused.emit("Each cell of the table needs a number")
            self.form.fill(self.form.model)
            return
        self.form._say(self.item.path, rows)

    def add_row(self) -> None:
        rows = self.rows()
        r = self.grid.currentRow()
        new = self._new(rows[: r + 1] if 0 <= r < len(rows) else rows)
        if isinstance(new, float) and rows:  # a level: halfway, or above the last
            new = 0.5 * (rows[r] + rows[r + 1]) if 0 <= r < len(rows) - 1 else rows[-1] + 10.0
        rows.insert(r + 1 if 0 <= r < len(rows) else len(rows), new)
        self.form._say(self.item.path, rows)

    def remove_row(self) -> None:
        rows = self.rows()
        r = self.grid.currentRow()
        if not 0 <= r < len(rows) or len(rows) <= self.item.least:
            self.form.refused.emit(f"Select a row; {self.item.least} rows stay at least")
            return
        del rows[r]
        self.form._say(self.item.path, rows)
