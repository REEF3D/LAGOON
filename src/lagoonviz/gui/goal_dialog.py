# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""*Goal…* in the campaign dialog: what is looked for, in a sentence of boxes: the lowest
(crest above the water) between … and … for which (the transmission) is at most ….
LAGOON then chooses the runs one after another (``lagoonviz.core.goal``)."""

from __future__ import annotations

import html
from pathlib import Path

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.campaigns import GRID, parameters
from lagoonviz.core.goal import Goal, candidates, goal_for

RED = "#c0392b"


class GoalDialog(QDialog):
    """What a campaign of ``case`` looks for. ``parameter``: the key of the one chosen
    already."""

    def __init__(
        self,
        case: str | Path,
        parent: QWidget | None = None,
        parameter: str = "",
        cores: int = 1,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("goalDialog")
        self.setWindowTitle("Look for a goal")
        self.setMinimumWidth(620)
        self.case = Path(case)
        self.parameters = [
            p for p in parameters(case) if p.kind == "float" and p.value and p.key != GRID
        ]
        self.candidates = candidates(case)
        self.which = QComboBox()
        self.which.addItem("the lowest", "lowest")
        self.which.addItem("the highest", "highest")
        self.parameter = QComboBox()
        self.parameter.setObjectName("goalParameter")
        self.parameter.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        for one in self.parameters:
            self.parameter.addItem(one.title, one.key)
        self.low, self.high = self._number(), self._number()
        self.number = QComboBox()
        self.number.setObjectName("goalNumber")
        self.number.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        for k, one in enumerate(self.candidates):
            self.number.addItem(f"{one.label} [{one.unit}]" if one.unit else one.label, k)
        self.wanted = QComboBox()
        for name, text in (
            ("at most", "is at most"),
            ("at least", "is at least"),
            ("equal", "is equal to"),
            ("largest", "is largest"),
            ("smallest", "is smallest"),
        ):
            self.wanted.addItem(text, name)
        self.target = self._number()
        self.tolerance = self._number()
        self.tolerance.setToolTip("How close the value has to be known: the closer, the more runs")
        self.most = QSpinBox()
        self.most.setRange(3, 200)
        self.most.setValue(12)
        self.batch = QSpinBox()
        self.batch.setRange(1, 3)
        self.batch.setToolTip("More at a time where there are cores for them: sooner there")
        self.batch.setValue(2 if cores >= 8 else 1)

        def row(*widgets) -> QHBoxLayout:
            line = QHBoxLayout()
            for widget, stretch in widgets:
                line.addWidget(QLabel(widget) if isinstance(widget, str) else widget, stretch)
            return line

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        form.addRow("Find", row((self.which, 0), (self.parameter, 1)))
        form.addRow("between", row((self.low, 1), ("and", 0), (self.high, 1)))
        form.addRow("for which", self.number)
        form.addRow("", row((self.wanted, 1), (self.target, 1)))
        form.addRow("to within", self.tolerance)
        form.addRow(
            "with at most", row((self.most, 0), ("runs,", 0), (self.batch, 0), ("at a time", 1))
        )
        self.said = QLabel()
        self.said.setObjectName("goalSaid")
        self.said.setWordWrap(True)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.said)
        layout.addWidget(self.buttons)
        self.parameter.currentIndexChanged.connect(self._parameter_chosen)
        for box in (self.which, self.number, self.wanted):
            box.currentIndexChanged.connect(self._say)
        for box in (self.low, self.high, self.target, self.tolerance, self.most, self.batch):
            box.valueChanged.connect(self._say)
        at = self.parameter.findData(parameter)
        self.parameter.setCurrentIndex(max(at, 0))
        self._parameter_chosen()

    @staticmethod
    def _number() -> QDoubleSpinBox:
        box = QDoubleSpinBox()
        box.setDecimals(5)
        box.setRange(-1e9, 1e9)
        box.setKeyboardTracking(False)
        return box

    def _parameter_chosen(self, *_args) -> None:
        """A range around the case's own value, a hundredth of it as the tolerance."""
        one = self._chosen()
        if one is None:
            return
        value = float(one.value)
        reach = 0.5 * abs(value) or 1.0
        low, high = max(value - reach, one.low), min(value + reach, one.high)
        for box, number in ((self.low, low), (self.high, high)):
            box.blockSignals(True)
            box.setValue(float(f"{number:.4g}"))
            box.setSuffix(f" {one.unit}" if one.unit else "")
            box.blockSignals(False)
        self.tolerance.blockSignals(True)
        self.tolerance.setValue(float(f"{(high - low) / 50:.1g}"))
        self.tolerance.setSuffix(f" {one.unit}" if one.unit else "")
        self.tolerance.blockSignals(False)
        self._say()

    def _chosen(self):
        key = self.parameter.currentData()
        return next((p for p in self.parameters if p.key == key), None)

    def goal(self) -> Goal:
        """The goal; ValueError when it cannot be looked for."""
        one, k = self._chosen(), self.number.currentData()
        if one is None or k is None:
            raise ValueError("this case has no parameter or no number to go by")
        return goal_for(
            self.case,
            one,
            self.candidates[k],
            low=self.low.value(),
            high=self.high.value(),
            wanted=str(self.wanted.currentData()),
            target=self.target.value(),
            which=str(self.which.currentData()),
            tolerance=self.tolerance.value(),
            most=self.most.value(),
            batch=self.batch.value(),
        )

    def _say(self, *_args) -> None:
        peak = self.wanted.currentData() in ("largest", "smallest")
        self.which.setEnabled(not peak)
        self.target.setEnabled(not peak)
        ok = self.buttons.button(QDialogButtonBox.Ok)
        try:
            goal = self.goal()
        except ValueError as error:
            self.said.setText(f"<span style='color:{RED}'>{html.escape(str(error))}</span>")
            ok.setEnabled(False)
            return
        shape = "has one peak in this range" if peak else "goes one way over this range, up or down"
        self.said.setText(
            f"{html.escape(goal.text())}. It starts with {len(goal.first())} runs over the range "
            f"and chooses the others from their results. This takes for granted that the number "
            f"{shape}."
        )
        ok.setEnabled(True)


__all__ = ["GoalDialog"]
