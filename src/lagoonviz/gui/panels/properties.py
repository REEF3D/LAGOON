# SPDX-License-Identifier: GPL-3.0-or-later
"""Properties panel: settings of the selected item, generated from the kind's property specs."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from PySide6.QtCore import QLocale, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QValidator
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.data.manager import is_water
from lagoonviz.core.kinds import ALONG_A_LINE, AT_AN_ANGLE, PropertySpec, kind_spec
from lagoonviz.core.plotting import number_text, parse_number, partial_number, range_step
from lagoonviz.core.verticals import MEAN
from lagoonviz.gui.bridge import SessionBridge
from lagoonviz.gui.panels.colour_button import ColourButton
from lagoonviz.gui.panels.timeline import ClickSlider

#: the buttons of gauges and sections placed after the run: what, text, tip
SAMPLING_BUTTONS = (
    ("edit", "Edit…", "The places, the output, the variables and the name"),
    ("update", "Update", "Read the outputs again (a run that has written more since)"),
    ("save", "Save table…", "The values as a CSV table"),
    ("delete", "Delete…", "The item and its file in the case folder"),
)

#: those of a difference of two runs
DIFFERENCE_BUTTONS = (
    ("compute", "Compute", "Over the whole run: read the outputs of both runs (again)"),
    ("numbers", "Save numbers…", "Mean, rms, highest and lowest at every output as a CSV table"),
)


class PropertiesPanel(QWidget):
    #: a button of placed gauges or a section ("edit", ...; the item)
    samplingWanted = Signal(str, str)

    def __init__(self, bridge: SessionBridge, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("properties")
        self.bridge = bridge
        self.session = bridge.session
        self.item_id = ""
        self.editors: dict[str, QWidget] = {}
        self.info = QLabel()
        self.problem = QLabel()

        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._scroll)
        bridge.sceneChanged.connect(self._on_scene)
        #: a difference's numbers, once the time stands still
        self._numbers = QTimer(self)
        self._numbers.setSingleShot(True)
        self._numbers.setInterval(350)
        self._numbers.timeout.connect(self._show_numbers)
        bridge.timeChanged.connect(self._on_time)
        self.show_item("")

    # ------------------------------------------------------------- building
    def show_item(self, item_id: str) -> None:
        self.item_id = item_id if item_id in self.session.scene else ""
        self.editors = {}
        self._rows: dict[str, QWidget] = {}
        self.fit_button = None
        self.sync_button: QToolButton | None = None
        body = QWidget()
        form = QFormLayout(body)
        self._form = form
        if not self.item_id:
            hint = QLabel("Select an item in the scene tree.")
            hint.setEnabled(False)
            form.addRow(hint)
            self._scroll.setWidget(body)
            return

        item = self.session.scene.get(self.item_id)
        spec = kind_spec(item.kind)

        # why the item is not shown (the 3D view could not read or draw it)
        self.problem = QLabel()
        self.problem.setWordWrap(True)
        self.problem.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.problem.setStyleSheet("color: #e5484d;")
        form.addRow(self.problem)
        self.show_problem(self.item_id)
        name = QLineEdit(item.name)
        name.editingFinished.connect(lambda: self._rename(name.text()))
        form.addRow("Name", name)
        self.editors["name"] = name
        form.addRow("Kind", QLabel(spec.label))
        visible = QCheckBox()
        visible.setChecked(item.visible)
        visible.toggled.connect(lambda on: self.session.set_visible(self.item_id, on))
        form.addRow("Visible", visible)
        self.editors["visible"] = visible
        if item.kind == "difference":  # what it says comes first
            self._add_info(form)

        for key, prop in spec.properties.items():
            if key == "sync_exaggeration":
                continue  # the Sync button beside the exaggeration slider
            if key in ("shows", "band", "against") and self.session.sampling_file(item.id) is None:
                continue  # of a section only
            if key in ("lines", "theory") and self.session.sampling_file(item.id):
                continue  # of REEF3D's lines
            editor = self._editor(key, prop, item.properties[key])
            if prop.tip:
                editor.setToolTip(prop.tip)
            self.editors[key] = editor
            row = self._with_file_button(key, prop, editor)
            self._rows[key] = row
            form.addRow(prop.label, row)
            if key == "vmax" and "auto_range" in spec.properties:
                # directly under the range it sets
                fit = QPushButton("Fit range to this frame")
                fit.setToolTip(
                    "Fix the colour range to the values of the current frame "
                    f"({QKeySequence('Ctrl+F').toString(QKeySequence.NativeText)})"
                )
                fit.clicked.connect(self._fit_range)
                form.addRow("", fit)
                self.fit_button = fit
        if item.kind == "statistics":
            compute = QPushButton("Compute")
            compute.setToolTip(
                "Read the outputs of the window and work the map out (again: a map kept "
                "for the same settings is replaced)"
            )
            compute.clicked.connect(self._compute_statistics)
            form.addRow("", compute)
        placed = self.session.sampling_file(item.id)
        buttons = SAMPLING_BUTTONS if placed is not None else ()
        if item.kind == "difference":
            buttons = DIFFERENCE_BUTTONS
        if buttons:  # gauges or a section placed after the run
            row = QGridLayout()
            for k, (what, text, tip) in enumerate(buttons):
                button = QPushButton(text)
                button.setObjectName(f"sampling_{what}")
                button.setToolTip(tip)
                button.clicked.connect(
                    lambda _=False, w=what: self.samplingWanted.emit(w, self.item_id)
                )
                row.addWidget(button, k // 2, k % 2)
            form.addRow("", row)
        if item.kind == "corridor":
            reset = QPushButton("Reset")
            reset.setToolTip(
                "Lay the corridor out again as it was made (along the domain, over the "
                "area drawn, along the thalweg): the dragged points are dropped"
            )
            reset.clicked.connect(self._reset_corridor)
            form.addRow("", reset)
        if item.kind != "difference":
            self._add_info(form)
        self._scroll.setWidget(body)
        self._show_range(read=self.session.data.quick_to_read(self.item_id))
        self._show_synced()
        self._show_solid()
        self._show_white_water()
        self._show_cut()
        self._show_profiles()

    def _add_info(self, form: QFormLayout) -> None:
        self.info = QLabel(self._data_info(self.item_id))
        self.info.setWordWrap(True)
        self.info.setEnabled(self.session.scene.get(self.item_id).kind == "difference")
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        form.addRow(self.info)

    def _choices(self, prop: PropertySpec, value: Any, key: str = "") -> list[tuple[str, str]]:
        """(label, value) pairs for a choice property; the current value is always listed.
        Colour by: "none" is *Solid colour*."""
        if prop.provider is None:
            choices = [(c, c) for c in prop.choices or ()]
        else:
            choices = self.session.data.labelled_choices(self.item_id, prop.provider)
        if str(value) not in [v for _, v in choices]:
            choices.append((str(value), str(value)))
        if key == "variable":
            choices = [("Solid colour" if v == "none" else label, v) for label, v in choices]
        return choices

    @staticmethod
    def _fill(box: QComboBox, choices: list[tuple[str, str]], value: Any) -> None:
        current = [(box.itemText(i), box.itemData(i)) for i in range(box.count())]
        if current != choices:
            box.clear()
            for label, data in choices:
                box.addItem(label, data)
        box.setCurrentIndex(max(box.findData(str(value)), 0))

    def _editor(self, key: str, prop: PropertySpec, value: Any) -> QWidget:
        default = prop.default
        if prop.colour:
            item_id = self.item_id
            kind = kind_spec(self.session.scene.get(item_id).kind).label
            button = ColourButton(lambda: self.session.data.automatic_color(item_id), kind)
            button.set_colour(str(value or ""))
            button.colourChosen.connect(self._set_solid)
            button.everyKind.connect(self._solid_for_kind)
            return button
        if prop.choices is not None or prop.provider is not None:
            box = QComboBox()
            # long file and dataset names must not widen the panel
            box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            box.setMinimumContentsLength(10)
            self._fill(box, self._choices(prop, value, key), value)
            # (an index of -1 - the list emptied - is no choice: nothing set)
            box.currentIndexChanged.connect(
                lambda i, b=box: self._set(key, b.currentData()) if i >= 0 else None
            )
            return box
        if isinstance(default, bool):
            check = QCheckBox()
            check.setChecked(bool(value))
            check.toggled.connect(lambda on: self._set(key, on))
            return check
        if isinstance(default, int | float):
            spin = _number_box(prop)
            spin.setValue(float(value))
            if prop.slider == "log" and prop.minimum and prop.maximum:
                both = _LogSlider(spin, prop.minimum, prop.maximum)
                if key == "exaggeration":
                    both.valueChanged.connect(self._set_exaggeration)
                    self.sync_button = self._sync_button()
                    both.add_below(self.sync_button)  # the slider keeps the whole width
                else:
                    both.valueChanged.connect(lambda v: self._set(key, v, merge=True))
                both.released.connect(self.session.stack.end_merge)
                spin.editingFinished.connect(self.session.stack.end_merge)
                return both
            if prop.slider == "linear" and None not in (prop.minimum, prop.maximum):
                both = _LinearSlider(spin, prop.minimum, prop.maximum)
                both.valueChanged.connect(lambda v: self._set(key, v, merge=True))
                both.released.connect(self.session.stack.end_merge)
                spin.editingFinished.connect(self.session.stack.end_merge)
                return both
            if key in ("vmin", "vmax"):
                # significant digits, not three decimals: k (1e-6), epsilon (1e-10)
                # and the eddy viscosity of a free surface must not show as 0.000
                spin = _RangeBox()
                spin.setValue(float(value))
                # typing a bound fixes the range (automatic range off), the other
                # bound stays where the colours are now
                spin.valueChanged.connect(lambda v: self._set_bound(key, v))
                spin.editingFinished.connect(self.session.stack.end_merge)
                return spin
            # dragging or stepping folds into one undo step until editing finishes
            spin.valueChanged.connect(lambda v: self._set(key, v, merge=True))
            spin.editingFinished.connect(self.session.stack.end_merge)
            return spin
        line = QLineEdit(str(value))
        line.editingFinished.connect(lambda: self._set(key, line.text()))
        return line

    def _with_file_button(self, key: str, prop: PropertySpec, editor: QWidget) -> QWidget:
        """A file property: its text and "…" to choose the file; a slice's line: its points
        and "Draw…"."""
        drawn = key == "line" and self.session.scene.get(self.item_id).kind == "slice"
        if not (prop.file or drawn) or not isinstance(editor, QLineEdit):
            return editor
        button = QToolButton()
        button.setText("Draw…" if drawn else "…")
        if drawn:
            button.setToolTip("Draw the line on the result seen from above, or drag its points")
            button.clicked.connect(lambda: self.samplingWanted.emit("draw", self.item_id))
        else:
            button.setToolTip(f"Choose the {prop.label.lower()}")
            button.clicked.connect(lambda: self._choose_file(key, prop))
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(editor, 1)
        layout.addWidget(button)
        return row

    def _choose_file(self, key: str, prop: PropertySpec) -> None:
        """The file dialog of a file property; inside the case folder the name is kept
        relative to it."""
        from PySide6.QtWidgets import QFileDialog

        if not self.item_id:
            return
        folder = self.session.data.case_folder(self.item_id)
        start = str(folder) if folder is not None else ""
        path, _ = QFileDialog.getOpenFileName(self, prop.label, start, prop.file or "")
        if not path:
            return
        chosen = Path(path)
        if folder is not None:
            try:
                chosen = chosen.resolve().relative_to(Path(folder).resolve())
            except ValueError:
                pass
        self._set(key, str(chosen))

    def _sync_button(self) -> QToolButton:
        button = QToolButton()
        button.setText("Sync")
        button.setCheckable(True)
        button.setToolTip(
            "On: one vertical scale for the whole case (every item follows "
            "this slider). Off: each item has its own."
        )
        button.toggled.connect(self._sync_exaggeration)
        return button

    # ------------------------------------------------------------- actions
    def _set_exaggeration(self, value: float) -> None:
        """The slider: the case's exaggeration while synced, else the item's own."""
        if not self.item_id or self.session.data.exaggeration(self.item_id) == value:
            return
        self.session.set_exaggeration(self.item_id, value, merge=True)

    def _sync_exaggeration(self, on: bool) -> None:
        if self.item_id and self._case_synced() != on:
            self.session.sync_exaggeration(self.item_id, on)

    def _set(self, key: str, value: Any, merge: bool = False) -> None:
        if not self.item_id:
            return
        if self.session.scene.get(self.item_id).properties[key] == value:
            return
        self.session.set_property(self.item_id, key, value, merge=merge)

    def _set_solid(self, colour: str) -> None:
        """A solid colour chosen: the item drawn in it (Colour by: Solid colour)."""
        if self.item_id:
            self.session.set_solid_color(self.item_id, colour)

    def _solid_for_kind(self) -> None:
        """The item's solid colour for every item of its kind."""
        if self.item_id:
            props = self.session.scene.get(self.item_id).properties
            colour = str(props.get("solid_color", "") or "")
            self.session.set_solid_color(self.item_id, colour, same_kind=True)

    def _show_solid(self) -> None:
        """The Colour row only for a solid colour (Colour by: Solid colour)."""
        editor = self.editors.get("solid_color")
        if editor is None or self.item_id not in self.session.scene:
            return
        props = self.session.scene.get(self.item_id).properties
        self._form.setRowVisible(editor, str(props.get("variable", "none")) == "none")

    def _show_white_water(self) -> None:
        """The White water row of an iso-surface only where it is water: CFD's free surface."""
        editor = self.editors.get("foam")
        if editor is not None and self.item_id in self.session.scene:
            self._form.setRowVisible(editor, is_water(self.session.scene.get(self.item_id)))

    def _fits(self, item_id: str) -> str:
        """What is wrong with the measured file, and the logarithmic law of the mean at each
        place (that of a moment stands over its plot)."""
        lines, props = [], self.session.scene.get(item_id).properties
        try:
            self.session.data.measured_table(item_id)
        except ValueError as error:
            lines.append(f"Measured: {error}")
        if props.get("log_law") and props.get("when") == MEAN:
            for curve in self.session.data.vertical_curves(item_id):
                said = "no logarithmic profile there"
                if curve.fit is not None:
                    said = f"{curve.fit.text()}, r² = {curve.fit.right:.3f}"
                lines.append(f"P{curve.number}: {said}")
        return "".join(f"\n{line}" for line in lines)

    def _show_profiles(self) -> None:
        """Of vertical profiles the rows that go with what is chosen."""
        if self.item_id not in self.session.scene:
            return
        item = self.session.scene.get(self.item_id)
        if item.kind != "vertical":
            return
        props = item.properties
        window = props.get("when") == MEAN or bool(props.get("band"))
        for key, on in {
            "start": window, "end": window, "fit_to": bool(props.get("log_law")),
            "size": bool(props.get("profile_3d")),
        }.items():  # fmt: skip
            if key in self._rows:
                self._form.setRowVisible(self._rows[key], on)

    def _show_cut(self) -> None:
        """Of a slice the rows that go with its normal: an axis and the place on it, an angle
        and a point, or a line."""
        if self.item_id not in self.session.scene:
            return
        item = self.session.scene.get(self.item_id)
        if item.kind != "slice":
            return
        normal = item.properties.get("normal")
        angle = ("direction", "lean", "through_x", "through_y", "through_z")
        for key in ("position", *angle, "line"):
            row = self._rows.get(key)
            if row is not None:
                on = key in angle if normal == AT_AN_ANGLE else False
                on = key == "line" if normal == ALONG_A_LINE else on or key == "position"
                self._form.setRowVisible(row, on)

    def _set_bound(self, key: str, value: float) -> None:
        """Range min or max typed: with the automatic range on, it is switched off and
        the other bound keeps the value shown (the automatic one)."""
        if not self.item_id:
            return
        props = self.session.scene.get(self.item_id).properties
        if not props.get("auto_range", True):
            self._set(key, value, merge=True)
            return
        other = "vmax" if key == "vmin" else "vmin"
        shown = float(self.editors[other].value())
        self.session.set_properties(self.item_id, auto_range=False, **{key: value, other: shown})

    def _fit_range(self) -> None:
        if not self.item_id:
            return
        try:
            self.session.fit_range(self.item_id)
        except (ValueError, KeyError) as error:
            self.info.setText(str(error))

    def _data_info(self, item_id: str) -> str:
        """A line about the data behind an item: frames and points, or why there is none."""
        data = self.session.data
        item = self.session.scene.get(item_id)
        if item.kind == "case":
            case = data.case(item_id)
            if case is None:
                return data.error(item_id) or ""
            parts = [f"{d.label}: {len(d)} frames" for d in case.datasets.values()]
            if case.series:
                parts.append(f"{len(case.series)} gauge, 6DOF or force files")
            return "\n".join(parts)
        if item.kind == "setup":
            setup = data.case_setup(item_id)
            if setup is None:
                return "No input files (control.txt, ctrl.txt) in the case folder"
            return setup.describe().split("\n", 1)[-1].replace("  ", "")
        if item.kind == "grid":
            grid = data.grid(item_id)
            if grid is None:
                setup = data.case_setup(item_id)
                if setup is not None and setup.stretched:
                    return "A stretched grid (B 101 - B 103): run DIVEMesh to see it"
                return "No grid: control.txt has no domain (B 10) and cells (B 1, B 2)"
            nx, ny, nz = grid.cells
            sizes = ", ".join(
                f"d{a} {lo:.4g}" + (f"–{hi:.4g}" if hi > lo * 1.0001 else "")
                for a, (lo, hi) in zip("xyz", grid.spacing(), strict=True)
            )
            source = (
                "DIVEMesh's grid" if grid.source == "DIVEMesh" else "from control.txt (not run)"
            )
            return f"{source}\n{nx} × {ny} × {nz} = {nx * ny * nz:,} cells\n{sizes} m"
        if item.kind == "statistics":
            dataset = data.dataset(item_id)
            if dataset is None:
                return (
                    "Not worked out for these settings yet: Compute (it reads every output "
                    "of the window)"
                )
            f = dataset.facts
            return (
                f"{dataset.label}: {f.get('outputs', 0)} outputs of {f.get('label', '')}\n"
                f"Variables: {', '.join(f.get('variables', []))}"
                + (f"; wet from {f['wetness']}" if f.get("wetness") else "")
                + f"\nFields: {', '.join(dataset.components)}"
            )
        if item.kind == "difference":
            return self._difference_info(item_id)
        if item.kind == "corridor":
            setup = data.case_setup(item_id)
            corridor = setup.corridor if setup is not None else None
            if corridor is None:
                return "No corridor.json in the case folder: Set-up → River → Start"
            from lagoonviz.core import corridor as corridors

            made = (corridor.extra.get("made") or {}).get("how", "")
            how = {
                "thalweg": "along the thalweg",
                "area": "over an area drawn",
                "domain": "along the domain",
            }.get(made, "")
            lines = [f"{len(corridor.left)} points on each bank" + (f", laid {how}" if how else "")]
            try:
                lines.append(corridors.quality(*corridor.grid()).text())
            except (ValueError, FloatingPointError) as error:
                lines.append(f"No grid: {error}")
            lines.append("Drag its points in Set-up → River (Drag points)")
            return "\n".join(lines)
        if item.kind == "multiblock":
            setup = data.case_setup(item_id)
            topology = setup.multiblock if setup is not None else None
            if topology is None:
                return "No blocks.json in the case folder: Set-up → Blocks → Start"
            from lagoonviz.core import multiblock as mb

            issues = mb.check(topology)
            errors = [i for i in issues if i.level == "error"]
            lines = [
                f"{mb.count(len(topology.blocks), 'block')}, "
                f"{mb.count(len(topology.edges), 'edge')}"
            ]
            if errors:
                lines.append(f"{mb.count(len(errors), 'rule')} broken: {errors[0].text}")
            else:
                lines.append(mb.quality(topology).text())
            warnings = len(issues) - len(errors)
            if warnings:
                lines.append(f"{mb.count(warnings, 'warning')} (Set-up → Blocks → Rules)")
            lines.append("Edit the blocks in Set-up → Blocks")
            return "\n".join(lines)
        if item.kind == "geodat":
            dataset = data.dataset(item_id)
            if dataset is None:
                return "No geo.dat in the case folder: Set-up → Map → Make geo.dat"
            try:
                facts = dataset.facts()
            except (OSError, ValueError) as error:
                return f"geo.dat: {error}"
            lines = [f"{k}: {v}" for k, v in facts.items()]
            setup = data.case_setup(item_id)
            if setup is not None and setup.control.int("G 10", 0) <= 0:
                lines.append("Not read by DIVEMesh without G 10 1 (control.txt)")
            return "\n".join(lines)
        if item.kind == "profile":
            found = data.profile_set(item_id)
            if found is None:
                return "No free surface lines: draw a section on the result, or P 52 in ctrl.txt"
            return found.label
        if item.kind == "vertical":
            found = data.vertical_set(item_id)
            if found is None:
                return "No vertical profiles: Add → Vertical profiles after the run…"
            return f"{found.label}\nRead from {found.made_from}{self._fits(item_id)}"
        if item.kind == "series":
            found = data.series_file(item_id)
            table = data.series(item_id)
            if found is None or table is None:
                return "No time series: open a case with gauge, 6DOF or force output"
            span = f"{table.time[0]:g}–{table.time[-1]:g} s" if len(table) else "empty"
            return f"{found.label}\n{len(table)} rows, {span}\nColumns: {', '.join(table.names)}"
        dataset = data.dataset(item_id)
        if dataset is None:
            return (
                "No data: open a case (File → Open case…)"
                if item.kind
                in (
                    "free_surface",
                    "bathymetry",
                    "volume",
                )
                else ""
            )
        return f"{dataset.label} · {len(dataset)} frames · {dataset.folder.name}"

    def _difference_info(self, item_id: str) -> str:
        """The two runs and their difference in numbers, at the time shown."""
        data = self.session.data
        dataset = data.dataset(item_id)
        if dataset is None:
            try:
                data.difference_pair(
                    data.case_item(item_id), self.session.scene.get(item_id).properties
                )
            except (AttributeError, OSError, ValueError) as error:
                return str(error)
            return "Not worked out for these settings yet: Compute (it reads both runs)"
        lines = [dataset.label]
        try:
            lines += self.session.difference_numbers(item_id).lines(data.origin(item_id).shift)
            index = data.frame_index(item_id)
            if not dataset.still and index is not None and dataset.between(index):
                lines.append("the reference between two of its outputs")
        except (OSError, ValueError, KeyError) as error:
            lines.append(str(error))
        return "\n".join(lines)

    def _on_time(self, _time: float) -> None:
        if self.item_id in self.session.scene:
            if self.session.scene.get(self.item_id).kind == "difference":
                self._numbers.start()

    def _show_numbers(self) -> None:
        if self.item_id in self.session.scene:
            if self.session.scene.get(self.item_id).kind == "difference":
                self.info.setText(self._data_info(self.item_id))

    def _compute_statistics(self) -> None:
        from lagoonviz.gui.jobs import run_job

        item_id = self.item_id
        try:
            job = self.session.statistics_job(item_id, again=True)
        except ValueError as error:
            self.info.setText(str(error))
            return

        def finish(_result) -> None:
            job.finish()
            if self.item_id == item_id:
                self.info.setText(self._data_info(item_id))

        def failed(message: str) -> None:
            if self.item_id == item_id:
                self.info.setText(message)

        run_job(self, "Statistics", job.run, finish, failed)

    def _reset_corridor(self) -> None:
        if not self.item_id:
            return
        owner = self.session.data.case_item(self.item_id)
        try:
            self.session.reset_corridor(case=owner.id if owner is not None else None)
        except ValueError as error:
            self.info.setText(str(error))

    def _rename(self, text: str) -> None:
        text = text.strip()
        if self.item_id and text and text != self.session.scene.get(self.item_id).name:
            self.session.rename(self.item_id, text)

    # ------------------------------------------------------------- updates
    def _on_scene(self, event: str, item_id: str) -> None:
        if event in ("removed", "reset") and self.item_id not in self.session.scene:
            self.show_item("")
        elif event == "inputs" and self.item_id in self.session.scene:
            kinds = ("setup", "grid", "geodat", "corridor", "multiblock")
            if self.session.scene.get(self.item_id).kind in kinds:
                self.info.setText(self._data_info(self.item_id))  # the set-up's facts
        elif event == "changed" and item_id == self.item_id:
            self._refresh()
        elif event == "time" and self.item_id in self.session.scene:
            self._show_range(read=False)  # the frame's range, if it is read already
        elif (
            event == "changed"
            and self.item_id in self.session.scene
            and item_id in self.session.scene
            and self.session.scene.get(item_id).kind == "case"
        ):
            self._show_synced()  # the case's exaggeration may apply to this item

    def _refresh(self) -> None:
        """Update editor values in place (no rebuild, so focus and cursor stay)."""
        item = self.session.scene.get(self.item_id)
        values: dict[str, Any] = {"name": item.name, "visible": item.visible, **item.properties}
        spec = kind_spec(item.kind)
        for key, editor in self.editors.items():
            value = values[key]
            editor.blockSignals(True)
            if isinstance(editor, ColourButton):
                editor.set_colour(str(value or ""))
            elif isinstance(editor, QComboBox):
                prop = spec.properties.get(key)
                if prop is not None:
                    self._fill(editor, self._choices(prop, value, key), value)
            elif isinstance(editor, QCheckBox):
                editor.setChecked(bool(value))
            elif isinstance(editor, QDoubleSpinBox) and editor.hasFocus():
                pass  # being typed in: an update elsewhere must not overwrite it
            elif isinstance(editor, QDoubleSpinBox | _LogSlider):
                editor.setValue(float(value))
            elif isinstance(editor, QLineEdit) and not editor.hasFocus():
                editor.setText(str(value))
            editor.blockSignals(False)
        self.info.setText(self._data_info(self.item_id))
        self._show_range(read=self.session.data.quick_to_read(self.item_id))
        self._show_synced()
        self._show_solid()
        self._show_white_water()
        self._show_cut()
        self._show_profiles()

    def _case_synced(self) -> bool | None:
        """Whether the item's case has one exaggeration for all items (None: no case)."""
        case = self.session.data.case_item(self.item_id)
        if case is None:
            return None
        return bool(case.properties.get("sync_exaggeration", True))

    def _show_synced(self) -> None:
        """The exaggeration slider shows what is drawn (the case's value while synced),
        and the Sync button the case's setting."""
        editor = self.editors.get("exaggeration")
        if not isinstance(editor, _LogSlider) or self.item_id not in self.session.scene:
            return
        item = self.session.scene.get(self.item_id)
        synced = self._case_synced()
        editor.setValue(self.session.data.exaggeration(self.item_id))
        if self.sync_button is not None:
            self.sync_button.blockSignals(True)
            self.sync_button.setChecked(bool(synced))
            self.sync_button.blockSignals(False)
            self.sync_button.setEnabled(synced is not None)
        if item.kind == "case":
            # the case's own value is only used while synced
            editor.slider.setEnabled(bool(synced))
            editor.spin.setEnabled(bool(synced))
            text = (
                "Scales heights about the still water level, for every item of the case"
                if synced
                else "Sync is off: each item has its own vertical scale"
            )
        elif synced:
            text = "Sync is on: this sets the vertical scale of the whole case"
        else:
            text = "Scales heights about the still water level, for this item only"
        editor.slider.setToolTip(text)
        editor.spin.setToolTip(text)

    def show_problem(self, item_id: str) -> None:
        """The item's problem (why the 3D view does not show it), if it is the one shown."""
        if item_id != self.item_id:
            return
        text = self.session.data.problems.get(item_id, "")
        try:
            self.problem.setText(f"Not shown: {text}" if text else "")
            self.problem.setVisible(bool(text))
        except RuntimeError:  # the panel was built again meanwhile
            pass

    def frame_shown(self, item_id: str) -> None:
        """A frame of an item was drawn: with an automatic range, the min and max boxes
        show the range of that frame."""
        if item_id == self.item_id and item_id in self.session.scene:
            self._show_range(read=False)

    def _show_range(self, read: bool = True) -> None:
        """With an automatic range, the min and max boxes show it; typing in them fixes
        the range. ``read``: from the disk if need be, here (small frames only: the window
        waits; else the range comes with the frame, :meth:`frame_shown`). In a solid colour
        (Colour by: Solid colour), the colour map and range are greyed out."""
        low_box, high_box = self.editors.get("vmin"), self.editors.get("vmax")
        if low_box is None or high_box is None or self.item_id not in self.session.scene:
            return
        props = self.session.scene.get(self.item_id).properties
        coloured = str(props.get("variable", "none")) != "none"
        hint = 'Solid colour: choose a variable in "Colour by" to use a colour range'
        auto_box = self.editors.get("auto_range")
        if auto_box is not None:
            auto_box.setEnabled(coloured)
            auto_box.setToolTip("" if coloured else hint)
        colormap_box = self.editors.get("colormap")
        if colormap_box is not None:
            # coloured by nothing, a surface takes one colour of the map (white: white);
            # bodies and structures take their material's
            uses_material = "material" in props
            colormap_box.setEnabled(coloured or not uses_material)
            colormap_box.setToolTip(
                ""
                if coloured
                else 'Solid colour: the material sets the colour; choose a variable in "Colour by"'
                " to use a colour map"
                if uses_material
                else "Solid colour (automatic): the surface takes one colour of this map"
            )
        if getattr(self, "fit_button", None) is not None:
            self.fit_button.setEnabled(coloured)
        for key in ("range_percent", "range_from"):  # greyed out as the range is
            box = self.editors.get(key)
            if box is not None:
                box.setEnabled(coloured)
                box.setToolTip(
                    hint if not coloured else kind_spec_tip(self.session, self.item_id, key)
                )
        auto = bool(props.get("auto_range", True))
        for box in (low_box, high_box):
            # always editable while coloured: typing a bound fixes the range
            box.setEnabled(coloured)
            box.setToolTip(
                hint
                if not coloured
                else "Automatic now: type a value to fix the range"
                if auto
                else ""
            )
        if not auto or not coloured:
            _show_bounds(low_box, high_box)
            return
        try:
            shown = self.session.data.automatic_range(self.item_id, read=read)
        except Exception:  # noqa: BLE001 (no data yet: the boxes stay as they are)
            shown = None
        if shown is None:
            _show_bounds(low_box, high_box)
            return
        for box, value in zip((low_box, high_box), shown, strict=True):
            box.blockSignals(True)
            box.setValue(float(value))
            box.blockSignals(False)
        _show_bounds(low_box, high_box)


class _SpinBox(QDoubleSpinBox):
    """A spin box that leaves the mouse wheel to the panel unless it has focus, so
    scrolling the property panel never changes a value by accident."""

    def __init__(self) -> None:
        super().__init__()
        self.setFocusPolicy(Qt.StrongFocus)

    def wheelEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class _RangeBox(_SpinBox):
    """A colour range bound: shown and typed with six significant digits (1.15e-06,
    0.000156909, 2.448), kept as typed (not rounded to decimals), its arrows stepping
    by a tenth of the range's order of magnitude."""

    #: decimals Qt keeps (it rounds the value to them); the text shows what matters
    DECIMALS = 30

    def __init__(self) -> None:
        super().__init__()
        self.setDecimals(self.DECIMALS)
        self.setRange(-1e30, 1e30)
        self.setSingleStep(0.1)
        self.setKeyboardTracking(False)

    def textFromValue(self, value: float) -> str:  # noqa: N802 (Qt naming)
        return number_text(value)

    def valueFromText(self, text: str) -> float:  # noqa: N802 (Qt naming)
        value = parse_number(text)
        return self.value() if value is None else value

    def validate(self, text: str, pos: int):
        if parse_number(text) is not None:
            return QValidator.State.Acceptable, text, pos
        if partial_number(text):
            return QValidator.State.Intermediate, text, pos
        return QValidator.State.Invalid, text, pos

    def fixup(self, text: str) -> str:
        return text if parse_number(text) is not None else number_text(self.value())


def _show_bounds(low_box: QDoubleSpinBox, high_box: QDoubleSpinBox) -> None:
    """The range boxes' arrows step to suit the range they show."""
    step = range_step(low_box.value(), high_box.value())
    for box in (low_box, high_box):
        box.setSingleStep(step)


def _number_box(prop: PropertySpec) -> _SpinBox:
    spin = _SpinBox()
    # a decimal point whatever the system language, as in scripts and papers
    number_locale = QLocale.c()
    number_locale.setNumberOptions(QLocale.OmitGroupSeparator)
    spin.setLocale(number_locale)
    if isinstance(prop.default, int):
        spin.setDecimals(0)
    else:  # as many decimals as the smallest value needs (a sphere's 0.25 mm: 0.00025)
        small = prop.minimum if prop.minimum and 0 < prop.minimum < 1 else 1.0
        spin.setDecimals(max(3, min(8, math.ceil(-math.log10(small)) + 1)))
    spin.setRange(
        prop.minimum if prop.minimum is not None else -1e9,
        prop.maximum if prop.maximum is not None else 1e9,
    )
    spin.setSingleStep(0.1 if (prop.maximum or 10) <= 1 else 1.0)
    spin.setKeyboardTracking(False)
    return spin


class _LogSlider(QWidget):
    """A slider on a log scale with the spin box beside it, for factors like the
    vertical exaggeration (0.1 to 100: the middle of the slider is 3.16)."""

    STEPS = 1000
    valueChanged = Signal(float)
    released = Signal()

    def __init__(self, spin: _SpinBox, minimum: float, maximum: float) -> None:
        super().__init__()
        self.spin = spin
        self._low, self._high = math.log10(minimum), math.log10(maximum)
        # goes where it is clicked and follows the mouse, like the timeline
        self.slider = ClickSlider(Qt.Horizontal, ranged=False)  # no play range stripes
        self.slider.setRange(0, self.STEPS)
        self.slider.setFocusPolicy(Qt.StrongFocus)
        self._rows = QVBoxLayout(self)
        self._rows.setContentsMargins(0, 0, 0, 0)
        self._rows.setSpacing(2)
        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.slider, 1)
        layout.addWidget(spin)
        self._rows.addLayout(layout)
        spin.setMaximumWidth(80)
        self._place(spin.value())
        self.slider.valueChanged.connect(self._slid)
        self.slider.sliderReleased.connect(self.released)
        spin.valueChanged.connect(self._typed)

    def add_below(self, widget: QWidget) -> None:
        """A widget (the Sync button) on a row under the slider."""
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(widget)
        row.addStretch(1)
        self._rows.addLayout(row)

    def to_value(self, position: int) -> float:
        value = 10 ** (self._low + position / self.STEPS * (self._high - self._low))
        return float(f"{value:.3g}")  # 1.0, 2.5, 10: round numbers while dragging

    def to_position(self, value: float) -> int:
        if value <= 0:
            return 0
        share = (math.log10(value) - self._low) / (self._high - self._low)
        return round(min(max(share, 0.0), 1.0) * self.STEPS)

    def value(self) -> float:
        return self.spin.value()

    def setValue(self, value: float) -> None:  # noqa: N802 (Qt naming)
        self.spin.blockSignals(True)
        self.spin.setValue(value)
        self.spin.blockSignals(False)
        self._place(value)

    def _place(self, value: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(self.to_position(value))
        self.slider.blockSignals(False)

    def _slid(self, position: int) -> None:
        value = self.to_value(position)
        self.spin.blockSignals(True)
        self.spin.setValue(value)
        self.spin.blockSignals(False)
        self.valueChanged.emit(self.spin.value())

    def _typed(self, value: float) -> None:
        self._place(value)
        self.valueChanged.emit(value)


class _LinearSlider(_LogSlider):
    """A slider on an even scale with the spin box beside it, for angles: whole degrees while
    it is dragged, any number typed."""

    def __init__(self, spin: _SpinBox, minimum: float, maximum: float) -> None:
        super().__init__(spin, 1.0, 10.0)
        self._low, self._high = float(minimum), float(maximum)
        self.slider.blockSignals(True)
        self.slider.setRange(0, round(self._high - self._low))
        self.slider.blockSignals(False)
        self._place(spin.value())

    def to_value(self, position: int) -> float:
        return self._low + position

    def to_position(self, value: float) -> int:
        return round(min(max(value, self._low), self._high) - self._low)


def kind_spec_tip(session, item_id: str, key: str) -> str:
    """The tooltip of an item's property, as its kind gives it."""
    from lagoonviz.core.kinds import kind_spec

    prop = kind_spec(session.scene.get(item_id).kind).properties.get(key)
    return prop.tip if prop is not None else ""
