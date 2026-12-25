# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""File › New coupled case: a CFD (or NHFLOW) box in an FNPF case, the two run together.

At the top the FNPF case the waves come from (an open one, a folder, or a new flume from
a scenario). The sketch shows it from the side, and from above when the box has a width:
its generation zone and beach, and the box, which is dragged along or by its ends. Below
it what can be set, everything 0 worked out; on the right what comes out of it and what
does not fit. *Create* makes a folder with both cases (``lagoonviz.core.coupling``) and
opens them; *Run REEF3D* then runs them together.
"""

from __future__ import annotations

import html
import math
import tempfile
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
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
    QPushButton,
    QSpinBox,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.coupling import CouplingSpec
from lagoonviz.core.scenarios import SOLVER_USE
from lagoonviz.gui.panels.scenario_dialog import COLOURS, ScenarioDialog, _free
from lagoonviz.gui.theme import COLORS

WATER, BOX, ZONE = QColor(74, 144, 200), QColor(214, 120, 40), QColor(128, 128, 128)


class CouplingSketch(QWidget):
    """The FNPF case from the side (and from above) with the box in it."""

    #: the box was dragged: its new x start and end
    moved = Signal(float, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(190)
        self.setMouseTracking(True)
        self.spec: CouplingSpec | None = None
        self._grab: tuple[str, float, float, float] | None = None

    def show_spec(self, spec: CouplingSpec | None) -> None:
        self.spec = spec
        self.updateGeometry()
        self.update()

    # --------------------------------------------------------------- places
    def _frame(self) -> QRectF:
        return QRectF(self.rect()).adjusted(14, 12, -14, -24)

    def _x(self, x: float) -> float:
        frame, domain = self._frame(), self.spec.source.domain
        return frame.left() + (x - domain[0]) / (domain[1] - domain[0]) * frame.width()

    def _value(self, px: float) -> float:
        frame, domain = self._frame(), self.spec.source.domain
        return domain[0] + (px - frame.left()) / frame.width() * (domain[1] - domain[0])

    # --------------------------------------------------------------- drawn
    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt's name
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        text = self.palette().text().color()
        if self.spec is None:
            painter.setPen(QColor(COLORS["dim"]))
            painter.drawText(
                self.rect(), Qt.AlignCenter, "Choose the FNPF case the waves come from"
            )
            return
        frame = self._frame()
        above = self.spec.suggested().width > 0 and self.spec.grid()[1][1] > 1
        side = QRectF(frame)
        if above:
            side.setHeight(frame.height() * 0.52)
        self._paint_side(painter, side)
        if above:
            plan = QRectF(frame)
            plan.setTop(side.bottom() + 14)
            self._paint_above(painter, plan)
        painter.setPen(text)
        domain = self.spec.source.domain
        for x in (domain[0], *self.spec.free(), domain[1]):
            place = QRectF(self._x(x) - 40, self.height() - 22, 80, 18)
            place.moveLeft(min(max(place.left(), 0), self.width() - 80))
            align = Qt.AlignLeft if x == domain[0] else Qt.AlignRight if x == domain[1] else 0
            painter.drawText(place, align or Qt.AlignHCenter, f"{x:.4g}")

    def _zones(self, painter: QPainter, where: QRectF, first, last, colour: QColor) -> None:
        shade = QColor(colour)
        shade.setAlpha(60)
        for x0, x1 in (first, last):
            a, b = self._x(x0), self._x(x1)
            if b > a:
                painter.fillRect(QRectF(a, where.top(), b - a, where.height()), shade)

    def _paint_side(self, painter: QPainter, where: QRectF) -> None:
        spec, s = self.spec, self.spec.suggested()
        source = spec.source.domain
        box, _ = spec.grid()
        low, high = source[4], max(box[5], spec.level + 1.5 * spec.height)

        def z(value: float) -> float:
            return where.bottom() - (value - low) / max(high - low, 1e-9) * where.height()

        # the water with its wave (from the generation zone to the beach)
        free = spec.free()
        water = QPainterPath(QPointF(where.left(), where.bottom()))
        length = spec.wavelength
        generation, beach = max(free[0] - source[0], 1e-9), max(source[1] - free[1], 1e-9)
        for n in range(401):
            x = source[0] + n / 400 * (source[1] - source[0])
            grown = min(1.0, (x - source[0]) / generation, (source[1] - x) / beach)
            eta = 0.5 * spec.height * grown * math.cos(2 * math.pi * x / length)
            water.lineTo(self._x(x), z(spec.level + eta))
        water.lineTo(where.right(), where.bottom())
        fill = QColor(WATER)
        fill.setAlpha(90)
        painter.fillPath(water, fill)
        self._zones(painter, where, (source[0], free[0]), (free[1], source[1]), ZONE)
        painter.setPen(QPen(WATER, 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(QRectF(where.left(), z(spec.level), where.width(), z(low) - z(spec.level)))
        # the box and its zones
        area = QRectF(self._x(box[0]), z(box[5]), self._x(box[1]) - self._x(box[0]), 0)
        area.setBottom(z(low))
        ends = (box[0], box[0] + s.zone_in), (box[1] - s.zone_out, box[1])
        self._zones(painter, area, *ends, BOX)
        painter.setPen(QPen(BOX, 2))
        painter.drawRect(area)
        painter.drawText(area.adjusted(6, 0, -6, -4), Qt.AlignHCenter | Qt.AlignBottom, s.solver)
        feedback = spec.feedback_box()
        if feedback is not None:
            painter.setPen(QPen(BOX, 1.5, Qt.DashLine))
            top = z(spec.level + spec.height)
            painter.drawRect(
                QRectF(
                    self._x(feedback[0]),
                    top,
                    self._x(feedback[1]) - self._x(feedback[0]),
                    z(spec.level - spec.height) - top,
                )
            )

    def _paint_above(self, painter: QPainter, where: QRectF) -> None:
        spec, s = self.spec, self.spec.suggested()
        source, (box, _) = spec.source.domain, spec.grid()
        y0, y1 = (box[2], box[3]) if spec.source.two_d else (source[2], source[3])

        def y(value: float) -> float:
            return where.bottom() - (value - y0) / max(y1 - y0, 1e-9) * where.height()

        fill = QColor(WATER)
        fill.setAlpha(90)
        painter.fillRect(where, fill)
        free = spec.free()
        self._zones(painter, where, (source[0], free[0]), (free[1], source[1]), ZONE)
        x0, x1 = self._x(box[0]), self._x(box[1])
        area = QRectF(QPointF(x0, y(box[3])), QPointF(x1, y(box[2])))
        ends = (box[0], box[0] + s.zone_in), (box[1] - s.zone_out, box[1])
        self._zones(painter, area, *ends, BOX)
        if s.side_zones > 0:
            shade = QColor(BOX)
            shade.setAlpha(60)
            deep = min(y(box[2]) - y(box[2] + s.side_zones), area.height() / 2)
            painter.fillRect(QRectF(x0, area.top(), area.width(), deep), shade)
            painter.fillRect(QRectF(x0, area.bottom() - deep, area.width(), deep), shade)
        painter.setPen(QPen(BOX, 2))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(area)

    # --------------------------------------------------------------- dragged
    def _part(self, px: float) -> str:
        box, _ = self.spec.grid()
        a, b = self._x(box[0]), self._x(box[1])
        if abs(px - a) < 7:
            return "start"
        if abs(px - b) < 7:
            return "end"
        return "all" if a < px < b else ""

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt's name
        if self.spec is None or event.button() != Qt.LeftButton:
            return
        part = self._part(event.position().x())
        if part:
            box, _ = self.spec.grid()
            self._grab = (part, self._value(event.position().x()), box[0], box[1])

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt's name
        if self.spec is None:
            return
        if self._grab is None:
            part = self._part(event.position().x())
            shape = {"start": Qt.SizeHorCursor, "end": Qt.SizeHorCursor, "all": Qt.OpenHandCursor}
            self.setCursor(shape.get(part, Qt.ArrowCursor))
            return
        part, at, x0, x1 = self._grab
        by = self._value(event.position().x()) - at
        domain = self.spec.source.domain
        if part == "all":
            by = min(max(by, domain[0] - x0), domain[1] - x1)
            x0, x1 = x0 + by, x1 + by
        elif part == "start":
            x0 = min(max(x0 + by, domain[0]), x1 - 0.1 * self.spec.wavelength)
        else:
            x1 = max(min(x1 + by, domain[1]), x0 + 0.1 * self.spec.wavelength)
        self.moved.emit(round(x0, 3), round(x1, 3))

    def mouseReleaseEvent(self, _event) -> None:  # noqa: N802 - Qt's name
        self._grab = None


class CouplingDialog(QDialog):
    """New coupled case (module doc). ``cases``: the folders of the open cases."""

    def __init__(self, cases=(), folder: str | Path = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("couplingDialog")
        self.setWindowTitle("New coupled case: a CFD box in FNPF waves")
        self.resize(1120, 720)
        self.base = Path(folder).expanduser() if folder else Path.home()
        self.spec: CouplingSpec | None = None
        self.errors: list[str] = []
        self._temporary: list[tempfile.TemporaryDirectory] = []
        self._name_edited = False

        self.source = QComboBox()
        self.source.setObjectName("couplingSource")
        for case in cases:
            try:
                CouplingSpec(case)
            except (OSError, ValueError):
                continue  # not an FNPF case with waves
            self.source.addItem(Path(case).name, str(case))
        self.source.currentIndexChanged.connect(self._source_chosen)
        browse = QPushButton("Choose…")
        browse.setToolTip("The folder of an FNPF case (it stays as it is)")
        browse.clicked.connect(self._browse_source)
        new = QPushButton("New flume…")
        new.setToolTip("Make the FNPF case from a scenario: a wave flume, irregular waves")
        new.clicked.connect(self._new_source)
        top = QHBoxLayout()
        top.addWidget(QLabel("Waves from the FNPF case"))
        top.addWidget(self.source, 1)
        top.addWidget(browse)
        top.addWidget(new)

        self.sketch = CouplingSketch()
        self.sketch.moved.connect(self._dragged)

        form = QFormLayout()
        self.widgets: dict[str, QWidget] = {}
        solver = QComboBox()
        for name in ("CFD", "NHFLOW"):
            solver.addItem(name, name)
            solver.setItemData(solver.count() - 1, SOLVER_USE[name], Qt.ToolTipRole)
        self._row(form, "solver", "Model in the box", solver, "What runs in the box")
        worked = "worked out"
        for name, label, unit, step, help_ in (
            ("x_start", "Box from x", "m", 0.5, "Its start: clear of FNPF's generation zone"),
            ("x_end", "Box to x", "m", 0.5, "Where it ends: before FNPF's beach"),
            ("width", "Width", "m", 0.1, "0: 2D, one cell across. A 2D FNPF gives the same "
                "waves at every y"),
            ("side_zones", "Waves driven at the sides", "m", 0.1, "A zone along both sides "
                "with FNPF's waves: for a box in a wider FNPF domain. 0: symmetry planes"),
            ("cell", "Cell size", "m", 0.005, "CFD: cubes; NHFLOW: along x and y"),
            ("air", "Air above the water", "m", 0.05, "CFD: up to the top of the box"),
            ("zone_in", "Zone where the waves come in", "m", 0.1, "0.8 wavelengths or more"),
            ("zone_out", "Zone at the end", "m", 0.1, "The beach; with the way back, FNPF's waves"),
        ):  # fmt: skip
            spin = QDoubleSpinBox()
            spin.setDecimals(4 if name == "cell" else 3)
            spin.setRange(-1e6 if name == "x_start" else 0.0, 1e6)
            spin.setSingleStep(step)
            spin.setSuffix(f" {unit}")
            if name == "width":
                spin.setSpecialValueText("2D")
            elif name == "side_zones":
                spin.setSpecialValueText("none")
            elif name not in ("x_start", "x_end"):
                spin.setSpecialValueText(worked)
            self._row(form, name, label, spin, help_)
        second = QFormLayout()
        layers = QSpinBox()
        layers.setRange(2, 200)
        layers.setValue(10)
        self._row(second, "layers", "Layers in z", layers, "NHFLOW: σ layers over the depth")
        two_way = QCheckBox("FNPF follows the CFD")
        self._row(
            second,
            "two_way",
            "Way back",
            two_way,
            "What a structure in the box reflects goes on into FNPF. FNPF then waits for the CFD "
            "at every step",
        )
        for name, label, special, help_ in (
            ("start", "Box starts at", "0 s, at rest", "The time of FNPF at which the "
             "box starts, with the waves that are there then: the waves need not come first"),
            ("duration", "Box runs for", "to FNPF's end", "The simulated time of the box; FNPF is "
             "made to run long enough"),
        ):  # fmt: skip
            spin = QDoubleSpinBox()
            spin.setDecimals(3)
            spin.setRange(0.0, 1e6)
            spin.setSuffix(" s")
            spin.setSpecialValueText(special)
            self._row(second, name, label, spin, help_)
        processes = QSpinBox()
        processes.setRange(1, 4096)
        self._row(second, "processes", "Processes of the box", processes, "M 10 of the box; FNPF "
                  "keeps its own")  # fmt: skip
        note = QLabel(
            "A structure goes into the box afterwards: open its case in the set-up. The bed and "
            "the structures of the FNPF case are in it already."
        )
        note.setWordWrap(True)
        note.setFixedWidth(330)
        note.setStyleSheet(f"color: {COLORS['dim']};")

        self.view = QTextBrowser()
        self.view.setObjectName("couplingFacts")
        self.folder = QLineEdit()
        self.folder.setObjectName("couplingFolder")
        self.folder.textEdited.connect(self._folder_typed)
        where = QHBoxLayout()
        where.addWidget(QLabel("Folder"))
        where.addWidget(self.folder, 1)
        choose = QPushButton("Choose…")
        choose.clicked.connect(self._browse_target)
        where.addWidget(choose)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Create")
        self.buttons.accepted.connect(self._create)
        self.buttons.rejected.connect(self.reject)

        lower = QHBoxLayout()
        lower.addLayout(form)
        lower.addSpacing(12)
        beside = QVBoxLayout()
        beside.addLayout(second)
        beside.addWidget(note)
        beside.addStretch(1)
        lower.addLayout(beside)
        lower.addSpacing(12)
        lower.addWidget(self.view, 1)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.sketch, 1)
        layout.addLayout(lower, 2)
        layout.addLayout(where)
        layout.addWidget(self.buttons)
        self.folder.setText(str(_free(self.base / "coupled")))
        self._source_chosen()

    def _row(self, form: QFormLayout, name: str, label: str, widget: QWidget, help_: str) -> None:
        widget.setObjectName(f"coupling_{name}")
        widget.setToolTip(help_)
        self.widgets[name] = widget
        if isinstance(widget, QComboBox):
            widget.currentIndexChanged.connect(self.update_view)
        elif isinstance(widget, QCheckBox):
            widget.toggled.connect(self.update_view)
        else:
            widget.setKeyboardTracking(False)
            widget.valueChanged.connect(self.update_view)
        if not isinstance(widget, QCheckBox):
            widget.setFixedWidth(150)
        text = QLabel(label)
        text.setToolTip(help_)
        form.addRow(text, widget)

    # ------------------------------------------------------------- the source
    def set_source(self, case: str | Path) -> bool:
        """The FNPF case the waves come from; False (said below) when it cannot be."""
        try:
            CouplingSpec(case)
        except (OSError, ValueError) as error:
            self.view.setHtml(f"<p style='color:{COLOURS['error']}'>{html.escape(str(error))}</p>")
            return False
        at = self.source.findData(str(case))
        if at < 0:
            self.source.addItem(Path(case).name, str(case))
            at = self.source.count() - 1
        self.source.setCurrentIndex(at)
        return True

    def _browse_source(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "The FNPF case", str(self.base))
        if path:
            self.set_source(path)

    def _new_source(self) -> None:
        dialog = ScenarioDialog(self.base, self)
        dialog.choose("wave_flume")
        solver = dialog.widgets["solver"]
        solver.setCurrentIndex(max(solver.findData("FNPF"), 0))
        dialog.folder.setEnabled(False)
        dialog.folder.setText("goes into the coupled case")
        dialog.buttons.accepted.disconnect()
        dialog.buttons.accepted.connect(dialog.accept)
        if dialog.exec() == QDialog.Accepted:
            self.source_from(dialog.scenario())

    def source_from(self, scenario) -> bool:
        """The FNPF case made from a scenario, kept only in the coupled case."""
        keep = tempfile.TemporaryDirectory(prefix="lagoon-fnpf-")
        self._temporary.append(keep)
        return self.set_source(scenario.write(Path(keep.name) / scenario.key))

    def _source_chosen(self, *_args) -> None:
        case = self.source.currentData()
        self.spec = None
        if case:
            try:
                self.spec = CouplingSpec(case)
            except (OSError, ValueError):
                self.spec = None
        if self.spec is not None:
            worked_out = self.spec.suggested()
            self._set("x_start", worked_out.x_start)
            self._set("x_end", worked_out.x_end)
            self._set("width", 0.0 if self.spec.source.two_d else worked_out.width)
        self.update_view()

    def _set(self, name: str, value: float) -> None:
        widget = self.widgets[name]
        widget.blockSignals(True)
        widget.setValue(value)
        widget.blockSignals(False)

    def _dragged(self, x_start: float, x_end: float) -> None:
        self._set("x_start", x_start)
        self._set("x_end", x_end)
        self.update_view()

    # ------------------------------------------------------------- what it makes
    def values(self) -> dict:
        out = {}
        for name, widget in self.widgets.items():
            if isinstance(widget, QComboBox):
                out[name] = widget.currentData()
            elif isinstance(widget, QCheckBox):
                out[name] = widget.isChecked()
            else:
                out[name] = widget.value()
        return out

    def update_view(self, *_args) -> None:
        cfd = self.widgets["solver"].currentData() == "CFD"
        for name, used in (("air", cfd), ("two_way", cfd), ("layers", not cfd)):
            self.widgets[name].setEnabled(used)
        self.widgets["side_zones"].setEnabled(self.widgets["width"].value() > 0)
        ok = self.buttons.button(QDialogButtonBox.Ok)
        if self.spec is None:
            self.sketch.show_spec(None)
            self.view.setHtml(
                "<p>The waves come from an FNPF case: choose one, or make a <i>New flume…</i></p>"
            )
            ok.setEnabled(False)
            return
        values = self.values()
        if not cfd:
            values["two_way"] = False
        try:
            spec = replace(self.spec, **values)
            facts, findings = spec.facts(), spec.findings()
        except (ValueError, ZeroDivisionError, OverflowError) as error:
            self.errors = [str(error)]
            self.view.setHtml(f"<p style='color:{COLOURS['error']}'>{html.escape(str(error))}</p>")
            ok.setEnabled(False)
            return
        self.spec = spec
        self.sketch.show_spec(spec)
        rows = "".join(
            f"<tr><td style='color:{COLORS['dim']}'>{html.escape(n)}</td>"
            f"<td>{html.escape(t)}</td></tr>"
            for n, t in facts
        )
        found = "".join(
            f"<p style='color:{COLOURS[f.level]}'><b>{f.level}</b> ({html.escape(f.where)}): "
            f"{html.escape(f.message)}</p>"
            for f in findings
        )
        self.view.setHtml(f"<h3>What you get</h3><table cellspacing='4'>{rows}</table>{found}")
        self.errors = [f.message for f in findings if f.level == "error"]
        ok.setEnabled(not self.errors)

    # ------------------------------------------------------------- where
    def _folder_typed(self, _text: str) -> None:
        self._name_edited = True

    def _browse_target(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Where the folder goes", str(self.base))
        if path:
            self.base = Path(path)
            self.folder.setText(str(_free(self.base / "coupled")))

    def target(self) -> Path:
        return Path(self.folder.text().strip()).expanduser()

    def _create(self) -> None:
        """Make the coupled case; stays open, saying why, when it cannot be made."""
        if self.spec is None or not self.folder.text().strip():
            self.view.append(f"<p style='color:{COLOURS['error']}'>Choose a folder.</p>")
            return
        try:
            self.spec.write(self.target())
        except (OSError, ValueError) as error:
            self.view.append(f"<p style='color:{COLOURS['error']}'>{html.escape(str(error))}</p>")
            return
        self.accept()

    def done(self, result: int) -> None:
        for keep in self._temporary:
            keep.cleanup()
        self._temporary = []
        super().done(result)


__all__ = ["CouplingDialog", "CouplingSketch"]
