# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""View → Sea look: what the Sea look draws besides the results, for the 3D view and films.

The background ocean, the spray and the grass on land on or off, and sliders for how strong
the short waves on the water and the spray are; the 3D view follows at once. The dialog stays open
beside the window. In the other looks its settings are grey, with a button to the Sea look.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core import Session
from lagoonviz.core.looks import SEA_MOST, SEA_OPTIONS, SKY_LOOKS, sea_options


class SeaDialog(QDialog):
    def __init__(self, parent: QWidget, session: Session, look, choose) -> None:
        super().__init__(parent)
        self.setWindowTitle("Sea look")
        self.session = session
        self.look = look  # the viewport's look now
        self._quiet = False
        box = QVBoxLayout(self)
        self.other = QWidget()
        row = QHBoxLayout(self.other)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("The view has another look now."), 1)
        self.choose = QPushButton("Use the Sea look")
        self.choose.clicked.connect(lambda _on=False: choose())
        row.addWidget(self.choose)
        box.addWidget(self.other)
        self.settings = QWidget()
        inner = QVBoxLayout(self.settings)
        inner.setContentsMargins(0, 0, 0, 0)
        self.boxes: dict[str, QCheckBox] = {}
        self.amounts: dict[str, QSpinBox] = {}
        self.sliders: dict[str, QSlider] = {}
        rows = QGridLayout()
        rows.setColumnStretch(1, 1)
        for name, (label, tip, own) in SEA_OPTIONS.items():
            if isinstance(own, bool):
                check = self.boxes[name] = QCheckBox(label)
                check.setToolTip(tip)
                check.toggled.connect(lambda on, n=name: self._changed(n, on))
                inner.addWidget(check)
            else:
                self._amount(rows, name, label, tip)
        inner.addLayout(rows)
        box.addWidget(self.settings)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        self.own = QPushButton("Defaults")
        self.own.setToolTip("All of them as the Sea look has them by itself")
        buttons.addButton(self.own, QDialogButtonBox.ResetRole)
        self.own.clicked.connect(lambda _on=False: self.session.set_sea_look(**sea_options()))
        buttons.rejected.connect(self.close)
        box.addWidget(buttons)
        self.show_options()

    def _amount(self, rows: QGridLayout, name: str, label: str, tip: str) -> None:
        most = round(100 * SEA_MOST[name])
        slider = self.sliders[name] = QSlider(Qt.Horizontal)
        slider.setRange(0, most)
        slider.setMinimumWidth(160)
        spin = self.amounts[name] = QSpinBox()
        spin.setRange(0, most)
        spin.setSingleStep(10)
        spin.setSuffix(" %")
        for widget in (slider, spin):
            widget.setToolTip(tip)
        slider.valueChanged.connect(spin.setValue)
        spin.valueChanged.connect(slider.setValue)
        spin.valueChanged.connect(lambda v: self._changed(name, v / 100))
        row = rows.rowCount()
        for column, widget in enumerate((QLabel(label), slider, spin)):
            rows.addWidget(widget, row, column)

    def on_scene(self, event: str, _item: str = "") -> None:
        if event in ("sea_look", "reset"):
            self.show_options()

    def show_options(self) -> None:
        """The settings as the session has them."""
        options = sea_options(self.session.scene.sea_look)
        self._quiet = True
        for name, check in self.boxes.items():
            check.setChecked(options[name])
        for name, spin in self.amounts.items():
            spin.setValue(round(100 * options[name]))
        for widget in (self.amounts["spray_strength"], self.sliders["spray_strength"]):
            widget.setEnabled(options["spray"])
        self._quiet = False
        sea = self.look() in SKY_LOOKS
        self.settings.setEnabled(sea)
        self.other.setVisible(not sea)
        self.own.setEnabled(sea and bool(self.session.scene.sea_look))

    def _changed(self, name: str, value) -> None:
        if not self._quiet:
            self.session.set_sea_look(**{name: value})
