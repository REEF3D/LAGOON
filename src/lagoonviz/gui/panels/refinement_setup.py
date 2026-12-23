# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The mesh refinement of a case in the set-up: its levels and its boxes
(Guided › Domain and grid › Mesh refinement; ``core.data.refinement``).

The table lists the levels as REEF3D will lay them out: cell size, how many columns
(SFLOW, FNPF, NHFLOW) or cells (CFD) each has, and what a grid as fine everywhere
would have. *Levels* sets G 1; *Add box* puts a box in the middle of the domain, *Draw*
drags its plan in the 2D top view of the 3D view: G 10, in CFD G 15 with its heights.
The boxes' values are in the page's rows below, the refined tiles in the 3D view and
the sketch.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.data.refinement import SOLVERS, check_refinement, level_color

PURPOSE = "refinement box"
WARNING = "#d9822b"


def _count(count: int) -> str:
    if count >= 1e6:
        return f"{count / 1e6:.3g} million"
    return f"{count:,}".replace(",", "\u2009")


class RefinementTab(QWidget):
    """The mesh refinement's levels and boxes (module doc)."""

    #: draw an area in the 2D top view: (case id, purpose)
    drawArea = Signal(str, str)
    #: a message for the panel's status line: (text, error)
    message = Signal(str, bool)
    #: takes the height it needs in the page: its settings below are the boxes
    compact = True

    def __init__(self, panel, parent=None) -> None:
        super().__init__(parent)
        self.panel = panel
        self.session = panel.session
        self.note = QLabel()
        self.note.setWordWrap(True)

        self.levels_box = QSpinBox()
        self.levels_box.setRange(0, 8)
        self.levels_box.setSpecialValueText("none")
        self.levels_box.setToolTip(
            "How many times the cells are halved (G 1): 2 levels make them a quarter as large"
        )
        self.levels_box.setKeyboardTracking(False)
        self.levels_box.valueChanged.connect(self._levels_changed)
        self.add_button = QPushButton("Add box")
        self.add_button.setToolTip("Refine a box in the middle of the domain; change it below")
        self.add_button.clicked.connect(lambda: self.add())
        self.draw_button = QPushButton("Draw box")
        self.draw_button.setToolTip(
            "Drag the box's plan in the 2D top view of the 3D view (Esc stops)"
        )
        self.draw_button.clicked.connect(self.draw)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("Levels"))
        row.addWidget(self.levels_box)
        row.addStretch(1)
        row.addWidget(self.add_button)
        row.addWidget(self.draw_button)

        self.table = QTreeWidget()
        self.table.setObjectName("refinementLevels")
        self.table.setHeaderLabels(["Level", "Cell size", "Cells", "Where"])
        self.table.setRootIsDecorated(False)
        self.table.setSelectionMode(QTreeWidget.NoSelection)
        self.table.setFocusPolicy(Qt.NoFocus)
        self.table.header().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.header().setStretchLastSection(True)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.warnings = QLabel()
        self.warnings.setWordWrap(True)
        self.warnings.setStyleSheet(f"color: {WARNING};")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.note)
        layout.addLayout(row)
        layout.addWidget(self.table)
        layout.addWidget(self.summary)
        layout.addWidget(self.warnings)
        layout.addStretch(1)
        self.refresh()

    # -------------------------------------------------------------- the view
    def _setup(self):
        case = self.panel.case_id
        if not case or case not in self.session.scene:
            return None
        return self.session.data.case_setup(case)

    def refresh(self) -> None:
        setup = self._setup()
        solver = setup.solver if setup is not None else ""
        able = solver in SOLVERS
        for widget in (self.levels_box, self.add_button, self.draw_button):
            widget.setEnabled(able)
        self.levels_box.blockSignals(True)
        self.levels_box.setValue(setup.ctrl.int("G 1", 0) if able else 0)
        self.levels_box.blockSignals(False)
        self.table.clear()
        plan = setup.refinement() if able else None
        self.table.setVisible(plan is not None)
        self.summary.setVisible(plan is not None)
        if plan is None:
            self.note.setText(
                "Finer cells only where they are needed: around a structure, along the free "
                "surface, near the coast."
                if able or setup is None
                else f"{solver or 'This case'} has no mesh refinement."
            )
        else:
            self._fill(plan)
        self.note.setVisible(plan is None)
        found = check_refinement(setup, plan) if able else []
        self.warnings.setText("\n".join(f"{where}: {text}" for where, text in found))
        self.warnings.setVisible(bool(found))

    def _fill(self, plan) -> None:
        self.table.setHeaderLabels(["Level", "Cell size", plan.unit.capitalize(), "Where"])
        for level in plan.levels:
            size = f"{level.size:.3g}"
            if level.size_max > 1.05 * level.size:
                size += f" – {level.size_max:.3g}"
            known = level.level == 0 or level.tiles is not None
            item = QTreeWidgetItem(
                [
                    str(level.level),
                    f"{size} m",
                    _count(level.cells) if known else "?",
                    level.where,
                ]
            )
            if level.level:
                item.setForeground(0, QBrush(QColor(level_color(level.level))))
            self.table.addTopLevelItem(item)
        rows = len(plan.levels)
        height = self.table.sizeHintForRow(0) if rows else 0
        self.table.setFixedHeight(self.table.header().sizeHint().height() + rows * height + 6)
        lines = []
        if plan.refined:
            share = plan.uniform / max(plan.total, 1)
            lines.append(
                f"Together {_count(plan.total)} {plan.unit}; {plan.levels[-1].size:.3g} m "
                f"everywhere would take {_count(plan.uniform)}, {share:.2g} times as many."
            )
        if plan.flagged:
            lines.append("The run refines more by itself: " + ", ".join(plan.flagged) + ".")
        lines += [note[0].upper() + note[1:] + "." for note in plan.notes]
        self.summary.setText("\n".join(lines))
        self.summary.setVisible(bool(lines))

    def highlight(self) -> None:
        """Nothing selected here: the boxes light up from their rows below."""
        if self.panel.case_id:
            self.session.data.set_highlight(self.panel.case_id, "", "")

    # ------------------------------------------------------------- edits
    def _levels_changed(self, value: int) -> None:
        case = self.panel.case_id
        if not case or self._setup() is None:
            return
        if value > 0:
            self.session.set_input("ctrl.txt", "G 1", [str(value)], case=case)
        else:
            self.session.remove_input("ctrl.txt", "G 1", case=case)

    def add(self, area=None) -> int | None:
        """A box in the middle of the domain, or over a plan area."""
        if not self.panel.case_id:
            return None
        try:
            occurrence = self.session.add_refinement_box(area=area, case=self.panel.case_id)
        except ValueError as error:
            self.message.emit(str(error), True)
            return None
        self.message.emit("Added a refinement box: change it below; Save writes ctrl.txt", False)
        return occurrence

    def draw(self) -> None:
        if self.panel.case_id:
            self.drawArea.emit(self.panel.case_id, PURPOSE)

    def area_drawn(self, purpose: str, area) -> None:
        if purpose == PURPOSE and self.panel.case_id:
            self.add(tuple(float(v) for v in area))
