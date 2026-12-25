# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The speed of smooth playing and smooth films: a box with a number, and beside it the
same in words (real speed, slow motion, faster)."""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QHBoxLayout, QWidget

from lagoonviz.core.smooth import speed_name, speeds


class SpeedBox(QDoubleSpinBox):
    """How many times the real speed: 0.25 ×, 1 ×, 2000 ×."""

    def __init__(self, suffix: str = " ×") -> None:
        super().__init__()
        self.setRange(0.001, 999_999.0)
        self.setDecimals(3)
        self.setStepType(QDoubleSpinBox.AdaptiveDecimalStepType)
        self.setKeyboardTracking(False)  # (not at 2 on the way to 2000)
        self.setValue(1.0)
        self.setSuffix(suffix)

    def textFromValue(self, value: float) -> str:  # noqa: N802 (Qt naming)
        return f"{value:g}".replace(".", self.locale().decimalPoint())


class SpeedChoice(QWidget):
    """A speed chosen in words or typed as a number; each follows the other."""

    valueChanged = Signal(float)

    def __init__(self, fit: float = 1.0) -> None:
        super().__init__()
        self.words = QComboBox()
        self.box = SpeedBox(" × the real speed")
        for value, name in speeds(fit):
            self.words.addItem(name, value)
        self.words.addItem("", None)  # a speed of one's own, named as it is typed
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.words, 1)
        layout.addWidget(self.box)
        self.words.activated.connect(self._chosen)
        self.box.valueChanged.connect(self._typed)
        self.setValue(fit)
        self._name()

    def value(self) -> float:
        return self.box.value()

    def setValue(self, value: float) -> None:  # noqa: N802 (as a Qt box)
        self.box.setValue(value)

    def _chosen(self, index: int) -> None:
        value = self.words.itemData(index)
        if value is not None:
            self.box.setValue(float(value))

    def _typed(self, value: float) -> None:
        self._name()
        self.valueChanged.emit(value)

    def _name(self) -> None:
        """The words that go with the number."""
        value, own = self.box.value(), self.words.count() - 1
        index = next((i for i in range(own) if abs(self.words.itemData(i) / value - 1) < 1e-6), own)
        with QSignalBlocker(self.words):
            self.words.setItemText(own, speed_name(value) if index == own else "Another speed")
            self.words.setCurrentIndex(index)
