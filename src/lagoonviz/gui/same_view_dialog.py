# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""View › Same view for another run: which run, in place of the one shown or beside it.

The list has the other open cases and the runs in the same folder, so that the next run of a
series is one double click away."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
)

from lagoonviz.core.same_view import runs_beside

#: settings: beside it or in its place, and the ranges of colours
BESIDE, COLOURS = "same_view/beside", "same_view/colours"
TARGET = Qt.UserRole


class SameViewDialog(QDialog):
    """Which run gets the view (module doc)."""

    def __init__(self, session, settings, case: str, start: str, parent=None) -> None:
        super().__init__(parent)
        self.session, self.settings, self.start = session, settings, start
        self.setObjectName("same_view")
        self.setWindowTitle("Same view for another run")
        self.of = QComboBox()
        self.of.setObjectName("same_view_of")
        for first in self._groups():
            self.of.addItem(self._name(first), first)
        group = self.session.cases_together(case)[0]
        self.of.setCurrentIndex(max(self.of.findData(group), 0))
        several = self.of.count() > 1
        self.about = QLabel()
        self.about.setWordWrap(True)
        self.runs = QListWidget()
        self.runs.setObjectName("same_view_runs")
        self.runs.setMinimumSize(420, 220)
        self.runs.itemDoubleClicked.connect(lambda _item: self.accept())
        self.folder = QPushButton("Another folder…")
        self.folder.clicked.connect(self.choose_folder)
        self.instead = QRadioButton("In its place")
        self.instead.setToolTip("Undo brings the run shown now back")
        self.beside = QRadioButton("Beside it, to compare")
        self.beside.setToolTip("Two 3D views side by side, camera and time together")
        self.beside.setChecked(settings.value(BESIDE, False, type=bool))
        self.instead.setChecked(not self.beside.isChecked())
        self.same = QCheckBox("Same colours for the same values")
        self.same.setToolTip(
            "On: automatic colour ranges are fixed as they are now, so that two pictures can be "
            "compared. Off: each run has a range of its own"
        )
        self.same.setChecked(str(settings.value(COLOURS, "same")) == "same")
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Show")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        if several:
            row = QHBoxLayout()
            row.addWidget(QLabel("The view of"))
            row.addWidget(self.of, 1)
            layout.addLayout(row)
        layout.addWidget(self.about)
        layout.addWidget(self.runs, 1)
        row = QHBoxLayout()
        row.addWidget(self.folder)
        row.addStretch(1)
        layout.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(self.instead)
        row.addWidget(self.beside)
        row.addStretch(1)
        layout.addLayout(row)
        layout.addWidget(self.same)
        layout.addWidget(self.buttons)
        self.of.currentIndexChanged.connect(lambda _index: self.fill())
        self.runs.currentItemChanged.connect(lambda *_: self._chosen())
        self.fill()

    # ------------------------------------------------------------- what there is
    def _groups(self) -> list[str]:
        """The open cases with results, the models of a coupled run as one."""
        found: list[str] = []
        for item in self.session.scene:
            if item.kind != "case":
                continue
            case = self.session.data.case(item.id)
            first = self.session.cases_together(item.id)[0]
            if case is not None and not case.setup_only and first not in found:
                found.append(first)
        return found

    def _name(self, case: str) -> str:
        together = self.session.cases_together(case)
        if len(together) > 1:
            return self.session.data.case_folder(case).parent.name
        return self.session.scene.get(case).name

    def fill(self) -> None:
        """The runs the view can go to: the open ones, then those in the same folder."""
        of = self.of.currentData()
        self.runs.clear()
        opened = set()
        for case in self._groups():
            together = self.session.cases_together(case)
            for one in together:
                folder = self.session.data.case_folder(one)
                opened |= {folder, folder.parent if len(together) > 1 else folder}
                opened.add(Path(str(self.session.scene.get(one).properties["path"])))
            if case != of:
                self._add(f"{self._name(case)}  (open)", case, str(folder))
        for path in runs_beside(self.session, of):
            if path not in opened:
                self._add(path.name, path, str(path))
        name = self._name(of)
        self.about.setText(
            f"Show another run as <b>{name}</b> is shown now: its items, colours, cuts, camera "
            "and light." + ("" if self.runs.count() else " There is no other run in its folder.")
        )
        self.runs.setCurrentRow(0)
        self._chosen()

    def _add(self, text: str, target, tip: str) -> QListWidgetItem:
        item = QListWidgetItem(text)
        item.setData(TARGET, target)
        item.setToolTip(tip)
        self.runs.addItem(item)
        return item

    def choose_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "The other run", self.start)
        if path:
            self.runs.setCurrentItem(self._add(Path(path).name, Path(path), path))

    def _chosen(self) -> None:
        target = self.target()
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(target is not None)
        # an open one only takes the view over: it is there already
        for button in (self.instead, self.beside):
            button.setEnabled(not isinstance(target, str))

    # ------------------------------------------------------------- what was chosen
    def target(self) -> str | Path | None:
        """A case item that is open, or the folder of a run."""
        item = self.runs.currentItem()
        return item.data(TARGET) if item is not None else None

    def colours(self) -> str:
        return "same" if self.same.isChecked() else "own"

    def accept(self) -> None:
        if self.target() is None:
            return
        self.settings.setValue(BESIDE, self.beside.isChecked())
        self.settings.setValue(COLOURS, self.colours())
        super().accept()
