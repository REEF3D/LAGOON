# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""File › New case from a scenario: a wave flume or an open channel in a few values.

On the left the scenarios; in the middle what each asks, in words and units (the
water depth, the wave or the discharge, the length, how fine), with the solver and
what it is for; on the right what LAGOON works out from them as they are typed: the
wavelength or the Froude number, the grid, the time steps, the output and a rough
run time, and what is likely not meant. *Create* writes control.txt and ctrl.txt
(``lagoonviz.core.scenarios``) into the folder and opens the case in the set-up, at
its *Ready to run?* page.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.scenarios import SCENARIOS, SOLVER_USE
from lagoonviz.gui.theme import COLORS

COLOURS = {"error": "#c0392b", "warning": "#b8860b", "note": "#2b6fb6"}


@dataclass(frozen=True)
class Field:
    """A value a scenario asks: its attribute, words, unit, range and a line of help."""

    name: str
    label: str
    unit: str = ""
    low: float = 0.0
    high: float = 1e6
    decimals: int = 3
    step: float = 0.1
    help: str = ""
    #: shown for 0 (the value LAGOON works out)
    zero: str = ""
    kind: str = "float"  # "float", "int", "bool"


FIELDS: dict[str, list[Field]] = {
    "wave_flume": [
        Field("depth", "Water depth", "m", 0.01, 1e4, 3, 0.1, "Still water depth in the flume"),
        Field("height", "Wave height", "m", 0.0, 1e3, 3, 0.01, "From trough to crest"),
        Field("period", "Wave period", "s", 0.1, 1e3, 3, 0.1, "Regular waves"),
        Field(
            "test_section",
            "Test section",
            "wavelengths",
            0.5,
            100,
            1,
            1.0,
            "Between the generation zone (one wavelength) and the beach (two)",
        ),
        Field(
            "width",
            "Width",
            "m",
            0.0,
            1e4,
            3,
            0.1,
            "0: a 2D flume, a vertical slice along it",
            zero="2D (a slice)",
        ),
        Field(
            "resolution",
            "Resolution",
            "cells",
            0.0,
            1000,
            0,
            5,
            "Cells per wavelength (FNPF, NHFLOW) or over the wave height (CFD)",
            zero="recommended",
        ),
        Field("layers", "Layers in z", "", 2, 200, 0, 1, "FNPF and NHFLOW", kind="int"),
        Field(
            "duration",
            "Simulated time",
            "s",
            0.0,
            1e7,
            1,
            1.0,
            "0: until the waves have crossed the flume, plus ten periods",
            zero="worked out",
        ),
        Field("processes", "Processes", "", 1, 100000, 0, 1, "MPI processes", kind="int"),
    ],
    "open_channel": [
        Field("discharge", "Discharge", "m³/s", 0.0, 1e6, 4, 0.1, "Through the whole width"),
        Field("width", "Channel width", "m", 0.01, 1e5, 3, 0.1),
        Field("depth", "Water depth", "m", 0.01, 1e4, 3, 0.1, "At the outflow"),
        Field("length", "Channel length", "m", 0.1, 1e6, 2, 1.0),
        Field(
            "roughness",
            "Bed roughness ks",
            "m",
            0.0,
            10,
            4,
            0.001,
            "Equivalent sand roughness: about 2.5 grain sizes",
        ),
        Field(
            "two_d",
            "2D (a slice along the channel)",
            kind="bool",
            help="Off: the whole width with its side walls",
        ),
        Field(
            "resolution",
            "Cells over the depth",
            "",
            0.0,
            500,
            0,
            1,
            "CFD: cells, NHFLOW: layers",
            zero="recommended",
        ),
        Field(
            "duration",
            "Simulated time",
            "s",
            0.0,
            1e7,
            1,
            1.0,
            "0: three times the time the water needs to pass through",
            zero="worked out",
        ),
        Field("processes", "Processes", "", 1, 100000, 0, 1, "MPI processes", kind="int"),
    ],
}

DESCRIPTIONS = {
    "wave_flume": "Regular waves along a flume: a generation zone, the test section, a "
    "numerical beach. Wave gauges along it.",
    "open_channel": "A straight channel with a level bed: a discharge comes in, a water "
    "level holds it at the outflow.",
}


class ScenarioDialog(QDialog):
    """New case from a scenario (module doc)."""

    def __init__(self, folder: str | Path = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("scenarioDialog")
        self.setWindowTitle("New case from a scenario")
        self.resize(980, 560)
        self.base = Path(folder).expanduser() if folder else Path.home()
        self.widgets: dict[str, QWidget] = {}
        self._name_edited = False

        self.list = QListWidget()
        self.list.setObjectName("scenarioList")
        self.list.setMaximumWidth(230)
        self.list.setWordWrap(True)
        for name, kind in SCENARIOS.items():
            item = QListWidgetItem(f"{kind.title}\n{DESCRIPTIONS.get(name, '')}")
            item.setData(Qt.UserRole, name)
            self.list.addItem(item)

        self.form_holder = QWidget()
        self.form_layout = QVBoxLayout(self.form_holder)
        self.form_layout.setContentsMargins(0, 0, 0, 0)

        self.view = QTextBrowser()
        self.view.setObjectName("scenarioFacts")
        self.view.setMinimumWidth(320)

        self.folder = QLineEdit()
        self.folder.setObjectName("scenarioFolder")
        self.folder.textEdited.connect(self._folder_typed)
        browse = QPushButton("Choose…")
        browse.clicked.connect(self._browse)
        where = QHBoxLayout()
        where.addWidget(QLabel("Folder"))
        where.addWidget(self.folder, 1)
        where.addWidget(browse)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Create")
        self.buttons.accepted.connect(self._create)
        self.buttons.rejected.connect(self.reject)

        middle = QHBoxLayout()
        middle.addWidget(self.list)
        middle.addWidget(self.form_holder, 1)
        middle.addWidget(self.view, 1)
        layout = QVBoxLayout(self)
        layout.addLayout(middle, 1)
        layout.addLayout(where)
        layout.addWidget(self.buttons)

        self.list.currentRowChanged.connect(self._chosen)
        self.list.setCurrentRow(0)

    # ------------------------------------------------------------- the form
    @property
    def name(self) -> str:
        item = self.list.currentItem()
        return str(item.data(Qt.UserRole)) if item is not None else "wave_flume"

    def _chosen(self, _row: int) -> None:
        old = self.form_holder.layout().takeAt(0)
        while old is not None:
            widget = old.widget()
            if widget is not None:  # gone at once (deleteLater waits for the event loop)
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()
            old = self.form_holder.layout().takeAt(0)
        kind = SCENARIOS[self.name]
        default = kind()
        form_widget = QWidget()
        form = QFormLayout(form_widget)
        form.setContentsMargins(0, 0, 0, 0)
        self.widgets = {}
        solver = QComboBox()
        solver.setObjectName("scenarioSolver")
        for name in kind.solvers:
            solver.addItem(name, name)
            solver.setItemData(solver.count() - 1, SOLVER_USE.get(name, ""), Qt.ToolTipRole)
        solver.setCurrentIndex(max(solver.findData(default.solver), 0))
        solver.currentIndexChanged.connect(self.update_view)
        self.solver_use = QLabel()
        self.solver_use.setWordWrap(True)
        self.solver_use.setStyleSheet(f"color: {COLORS['dim']}; font-size: small;")
        form.addRow("Solver", solver)
        form.addRow("", self.solver_use)
        self.widgets["solver"] = solver
        for spec in FIELDS[self.name]:
            widget = self._widget(spec, getattr(default, spec.name))
            widget.setObjectName(f"scenario_{spec.name}")
            widget.setToolTip(spec.help)
            self.widgets[spec.name] = widget
            label = QLabel(spec.label)
            label.setToolTip(spec.help)
            form.addRow(label, widget)
        self.form_layout.addWidget(form_widget)
        self.form_layout.addStretch(1)
        if not self._name_edited:
            self.folder.setText(str(_free(self.base / self.name)))
        self.update_view()

    def _widget(self, spec: Field, value) -> QWidget:
        if spec.kind == "bool":
            box = QCheckBox()
            box.setChecked(bool(value))
            box.toggled.connect(self.update_view)
            return box
        if spec.kind == "int":
            spin = QSpinBox()
            spin.setRange(int(spec.low), int(min(spec.high, 2**31 - 1)))
            spin.setValue(int(value))
        else:
            spin = QDoubleSpinBox()
            spin.setDecimals(spec.decimals)
            spin.setRange(spec.low, spec.high)
            spin.setSingleStep(spec.step)
            spin.setValue(float(value))
        if spec.unit:
            spin.setSuffix(f" {spec.unit}")
        if spec.zero:
            spin.setSpecialValueText(spec.zero)
        spin.setKeyboardTracking(False)
        spin.valueChanged.connect(self.update_view)
        return spin

    def values(self) -> dict:
        out = {}
        for name, widget in self.widgets.items():
            if isinstance(widget, QComboBox):
                out[name] = str(widget.currentData())
            elif isinstance(widget, QCheckBox):
                out[name] = widget.isChecked()
            else:
                out[name] = widget.value()
        return out

    def scenario(self):
        return SCENARIOS[self.name](**self.values())

    # ------------------------------------------------------------- what it makes
    def update_view(self, *_args) -> None:
        scenario = self.scenario()
        self.solver_use.setText(SOLVER_USE.get(scenario.solver, ""))
        if "layers" in self.widgets:
            self.widgets["layers"].setEnabled(scenario.solver != "CFD")
        try:
            facts = scenario.facts()
            findings = scenario.findings()
        except (ValueError, ZeroDivisionError, OverflowError) as error:
            facts, findings = [], [("error", f"these values do not make a case: {error}")]
        rows = "".join(
            f"<tr><td style='color:{COLORS['dim']}'>{html.escape(n)}</td>"
            f"<td>{html.escape(t)}</td></tr>"
            for n, t in facts
        )
        found = "".join(
            f"<p style='color:{COLOURS.get(level, COLORS['dim'])}'><b>{level}</b>: "
            f"{html.escape(text)}</p>"
            for level, text in findings
        )
        self.view.setHtml(
            f"<h3>What you get</h3><table cellspacing='4'>{rows}</table>{found}"
            "<p style='color:gray'>The run time is a rough guess; the first run in the "
            "folder measures it.</p>"
        )
        self.errors = [text for level, text in findings if level == "error"]
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(not self.errors)

    # ------------------------------------------------------------- where
    def _folder_typed(self, _text: str) -> None:
        self._name_edited = True

    def _browse(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Where the case folder goes", str(self.base))
        if path:
            self.base = Path(path)
            self.folder.setText(str(_free(self.base / self.name)))
            self._name_edited = True

    def target(self) -> Path:
        return Path(self.folder.text().strip()).expanduser()

    def _create(self) -> None:
        folder = self.target()
        taken = [n for n in ("control.txt", "ctrl.txt") if (folder / n).exists()]
        if not self.folder.text().strip():
            self.view.append("<p style='color:#c0392b'>Choose a folder for the case.</p>")
            return
        if taken:
            self.view.append(
                f"<p style='color:#c0392b'>{html.escape(str(folder))} has "
                f"{' and '.join(taken)} already: choose another folder.</p>"
            )
            return
        self.accept()


def _free(path: Path) -> Path:
    """``path``, or ``path_2``, ``path_3`` ... the first that does not exist."""
    if not path.exists():
        return path
    n = 2
    while path.with_name(f"{path.name}_{n}").exists():
        n += 1
    return path.with_name(f"{path.name}_{n}")


__all__ = ["FIELDS", "ScenarioDialog"]
