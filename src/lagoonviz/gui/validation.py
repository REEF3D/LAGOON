# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The validation library in the Run mode (``lagoonviz.core.validation``).

:class:`ValidationDialog` lists the cases with a known answer, theory and measurements,
with the solvers each is for, its cells and roughly how long it takes; those ticked are
made and queued as a validation, a campaign of its own. :class:`ValidationView` is what
the Run mode shows as its results: a row per number, REEF3D's beside the reference with
the difference and what it may be, the run's curve on the reference's, and the same of an
earlier validation beside it: what a change of REEF3D has moved.
"""

from __future__ import annotations

import datetime
import html
import logging
import math
import threading
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.run_monitor import duration
from lagoonviz.core.validation import (
    Checked,
    compare_suites,
    evaluate_suite,
    library,
    save_table,
    suites_beside,
)
from lagoonviz.gui.campaign_results import _axis
from lagoonviz.gui.theme import COLORS

log = logging.getLogger(__name__)

GREEN, RED, AMBER = "#2e8b57", "#c0392b", "#b8860b"
#: a case below this counts as quick [s, of one process]
QUICK = 600.0
#: the reference and the run, in the plot
LINES = (("#8a939c", Qt.SolidLine, 3.0), ("#257de0", Qt.SolidLine, 1.6))


class CurvesPlot(QWidget):
    """Lines over time: the references broad and grey, REEF3D's thin and blue on them."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.curves: list = []
        self.x_label = self.y_label = self.empty = ""

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt naming)
        return QSize(500, 240)

    def show_curves(self, curves, x_label: str = "", y_label: str = "", empty: str = "") -> None:
        self.curves = [c for c in curves if np.isfinite(c.y).any()]
        self.x_label, self.y_label, self.empty = x_label, y_label, empty
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt naming)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(COLORS["base"]))
        text, dim = QColor(COLORS["text"]), QColor(COLORS["dim"])
        if not self.curves:
            painter.setPen(dim)
            painter.drawText(self.rect(), Qt.AlignCenter | Qt.TextWordWrap, self.empty)
            return
        small = QFont(self.font())
        if small.pointSizeF() > 0:
            small.setPointSizeF(max(small.pointSizeF() - 1.0, 7.5))
        painter.setFont(small)
        frame = QRectF(self.rect()).adjusted(64, 24, -12, -38)
        x_ticks, x_low, x_high = _axis(
            min(float(np.min(c.x)) for c in self.curves),
            max(float(np.max(c.x)) for c in self.curves),
        )
        y_ticks, y_low, y_high = _axis(
            min(float(np.nanmin(c.y)) for c in self.curves),
            max(float(np.nanmax(c.y)) for c in self.curves),
        )

        def places(x, y):
            across = frame.left() + (x - x_low) / (x_high - x_low) * frame.width()
            up = frame.bottom() - (y - y_low) / (y_high - y_low) * frame.height()
            return across, up

        grid = QColor(COLORS["border"])
        grid.setAlphaF(0.55)
        for tick in y_ticks:
            y = places(x_low, tick)[1]
            painter.setPen(QPen(grid, 1))
            painter.drawLine(QPointF(frame.left(), y), QPointF(frame.right(), y))
            painter.setPen(dim)
            box = QRectF(0, y - 9, frame.left() - 6, 18)
            painter.drawText(box, Qt.AlignRight | Qt.AlignVCenter, f"{tick:.6g}")
        for tick in x_ticks:
            x = places(tick, y_low)[0]
            painter.drawText(
                QRectF(x - 40, frame.bottom() + 4, 80, 16), Qt.AlignCenter, f"{tick:.6g}"
            )
        painter.setPen(QPen(dim, 1))
        painter.drawLine(frame.bottomLeft(), frame.bottomRight())
        painter.setPen(text)
        painter.drawText(
            QRectF(frame.left(), frame.bottom() + 20, frame.width(), 18),
            Qt.AlignCenter,
            self.x_label,
        )
        painter.drawText(QRectF(4, 3, 200, 18), Qt.AlignLeft, self.y_label)
        for curve in sorted(self.curves, key=lambda c: not c.reference):
            colour, style, width = LINES[0 if curve.reference else 1]
            good = np.isfinite(curve.y)
            step = max(1, int(good.sum() // 4000))
            across, up = places(
                np.asarray(curve.x)[good][::step], np.asarray(curve.y)[good][::step]
            )
            points = [QPointF(float(x), float(y)) for x, y in zip(across, up, strict=True)]
            painter.setPen(QPen(QColor(colour), width, style))
            painter.drawPolyline(QPolygonF(points))
        # the names, from the right
        right = self.width() - 12.0
        names = {c.label.split(",")[0]: c.reference for c in self.curves}
        for name, reference in reversed(names.items()):
            colour, style, width = LINES[0 if reference else 1]
            wide = painter.fontMetrics().horizontalAdvance(name)
            painter.setPen(text)
            painter.drawText(QPointF(right - wide, 16), name)
            painter.setPen(QPen(QColor(colour), width, style))
            painter.drawLine(QPointF(right - wide - 26, 12), QPointF(right - wide - 6, 12))
            right -= wide + 44


# ======================================================================== the dialog
class ValidationDialog(QDialog):
    """Which cases to run (module doc). ``cores``: how many the runs may take together."""

    def __init__(
        self,
        parent_folder: str | Path,
        own: str = "",
        cores: int = 1,
        parent: QWidget | None = None,
        chosen: list[tuple[str, str]] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("validationDialog")
        self.setWindowTitle("Validation")
        self.resize(900, 560)
        self.own = own
        self.cores = max(cores, 1)
        self.cases: dict = {}
        self.tree = QTreeWidget()
        self.tree.setObjectName("validationCases")
        self.tree.setHeaderLabels(["Case", "Cells", "Roughly", "Compared with"])
        self.tree.itemChanged.connect(self._say)
        self.processes = QSpinBox()
        self.processes.setRange(1, 4096)
        self.processes.setValue(1)
        self.processes.setToolTip("M 10 of every run")
        self.processes.valueChanged.connect(self._times)
        self.name = QLineEdit(f"validation_{datetime.date.today():%y%m%d}")
        self.name.setObjectName("validationName")
        self.name.textChanged.connect(self._say)
        self.folder = QLineEdit(str(parent_folder))
        self.folder.setObjectName("validationFolder")
        self.folder.textChanged.connect(self._say)
        browse = QPushButton("Choose…")
        browse.clicked.connect(self._browse)
        own_button = QPushButton("My cases…")
        own_button.setToolTip(
            "A folder with validation cases of your own: a case folder each, with the measured "
            "data and a validation.json (see the guide)"
        )
        own_button.clicked.connect(self._choose_own)
        quick = QPushButton("Only the quick ones")
        quick.clicked.connect(self.choose_quick)
        top = QHBoxLayout()
        words = QLabel(
            "Cases with a known answer. REEF3D runs them, LAGOON holds the results against theory "
            "or measurements. Run them again after a change of REEF3D to see what it moved."
        )
        words.setWordWrap(True)
        top.addWidget(words, 1)
        top.addWidget(quick)
        top.addWidget(own_button)
        where = QHBoxLayout()
        where.addWidget(QLabel("Name"))
        where.addWidget(self.name, 2)
        where.addWidget(QLabel("in"))
        where.addWidget(self.folder, 2)
        where.addWidget(browse)
        where.addSpacing(12)
        where.addWidget(QLabel("Processes per run"))
        where.addWidget(self.processes)
        self.said = QLabel()
        self.said.setObjectName("validationSaid")
        self.said.setWordWrap(True)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok = self.buttons.button(QDialogButtonBox.Ok)
        self.ok.setText("Create and queue")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.tree, 1)
        layout.addLayout(where)
        layout.addWidget(self.said)
        layout.addWidget(self.buttons)
        self.fill(chosen)

    def fill(self, chosen: list[tuple[str, str]] | None = None) -> None:
        self.cases = library(self.own or None)
        self.tree.blockSignals(True)
        self.tree.clear()
        bold = QFont(self.tree.font())
        bold.setBold(True)
        for key, case in self.cases.items():
            top = QTreeWidgetItem([case.title, "", "", case.reference])
            top.setFont(0, bold)
            top.setFlags(Qt.ItemIsEnabled)
            top.setToolTip(3, case.reference)
            self.tree.addTopLevelItem(top)
            for solver in case.solvers:
                try:
                    cells, seconds = case.cost(solver)
                except (OSError, ValueError, KeyError):
                    cells, seconds = 0, math.nan
                item = QTreeWidgetItem([solver, f"{cells:,}" if cells else "?", "", ""])
                item.setData(0, Qt.UserRole, (key, solver))
                item.setData(2, Qt.UserRole, seconds)
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
                on = (key, solver) in chosen if chosen is not None else seconds < QUICK
                item.setCheckState(0, Qt.Checked if on else Qt.Unchecked)
                top.addChild(item)
            top.setExpanded(True)
        self.tree.blockSignals(False)
        self._times()
        for column in range(3):
            self.tree.resizeColumnToContents(column)

    def _items(self):
        for k in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(k)
            for n in range(top.childCount()):
                yield top.child(n)

    def choose_quick(self) -> None:
        for item in self._items():
            quick = item.data(2, Qt.UserRole) < QUICK
            item.setCheckState(0, Qt.Checked if quick else Qt.Unchecked)

    def _times(self, *_args) -> None:
        self.tree.blockSignals(True)
        for item in self._items():
            seconds = item.data(2, Qt.UserRole) / self.processes.value()
            item.setText(2, duration(seconds) if math.isfinite(seconds) else "?")
        self.tree.blockSignals(False)
        self._say()

    def chosen(self) -> list[tuple]:
        """[(case, solver)] of what is ticked."""
        out = []
        for item in self._items():
            if item.checkState(0) == Qt.Checked:
                key, solver = item.data(0, Qt.UserRole)
                out.append((self.cases[key], solver))
        return out

    def _say(self, *_args) -> None:
        count = len(self.chosen())
        seconds = [
            item.data(2, Qt.UserRole) for item in self._items() if item.checkState(0) == Qt.Checked
        ]
        target = Path(self.folder.text()).expanduser() / self.name.text().strip()
        wrong = ""
        if not count:
            wrong = "Tick at least one case."
        elif target.exists():
            wrong = f"{target} is there already: another name."
        text = f"{count} run{'s' if count != 1 else ''}"
        if seconds and all(math.isfinite(s) for s in seconds):
            cores = max(self.cores, self.processes.value())
            longest = max(seconds) / self.processes.value()
            text += f", roughly {duration(max(sum(seconds) / cores, longest))} on {cores} cores"
        self.said.setText(
            f"<span style='color:{RED}'>{html.escape(wrong)}</span>" if wrong else text
        )
        self.ok.setEnabled(not wrong)

    def _browse(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Where validations go", self.folder.text())
        if path:
            self.folder.setText(path)

    def _choose_own(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "My validation cases", self.own)
        if path:
            self.set_own(path)

    def set_own(self, path: str) -> None:
        now = [(case.key, solver) for case, solver in self.chosen()]
        before = set(self.cases)
        self.own = path
        self.fill(now)
        if set(self.cases) == before:
            self.said.setText(
                f"<span style='color:{AMBER}'>No validation case in {html.escape(path)}: each is a "
                "folder with control.txt, ctrl.txt and validation.json.</span>"
            )


# ======================================================================== the view
class ValidationView(QWidget):
    """The outcome of a validation (module doc)."""

    runChosen = Signal(str)  # a run's case folder
    openRequested = Signal(str)
    againRequested = Signal(str)  # the validation's folder: its cases once more

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("validationView")
        self.folder: Path | None = None
        self.own = ""
        self.checked: list[Checked] = []
        self.before: list[Checked] = []
        self._result: tuple | None = None
        self._thread: threading.Thread | None = None
        self._again = False
        self._filling = False

        self.with_box = QComboBox()
        self.with_box.setObjectName("validationBefore")
        self.with_box.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.with_box.setToolTip("Another validation in the same folder: what has moved since")
        self.with_box.currentIndexChanged.connect(self._before_chosen)
        self.again_button = QPushButton("Run these again…")
        self.again_button.setToolTip("The same cases with the REEF3D there is now")
        self.again_button.clicked.connect(lambda: self.againRequested.emit(str(self.folder)))
        self.save_button = QPushButton("Save table…")
        self.save_button.clicked.connect(self._save)
        top = QHBoxLayout()
        self.said = QLabel()
        self.said.setObjectName("validationState")
        self.said.setWordWrap(True)
        top.addWidget(self.said, 1)
        top.addWidget(QLabel("beside"))
        top.addWidget(self.with_box)
        top.addWidget(self.again_button)
        top.addWidget(self.save_button)
        self.table = QTableWidget()
        self.table.setObjectName("validationTable")
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.itemSelectionChanged.connect(self._row_chosen)
        self.table.cellDoubleClicked.connect(self._row_opened)
        self.plot = CurvesPlot()
        self.note = QLabel()
        self.note.setObjectName("validationNote")
        self.note.setTextFormat(Qt.PlainText)
        self.note.setWordWrap(True)
        self.note.setStyleSheet(f"color: {COLORS['dim']};")
        below = QWidget()
        lower = QVBoxLayout(below)
        lower.setContentsMargins(0, 4, 0, 0)
        lower.addWidget(self.plot, 1)
        lower.addWidget(self.note)
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.table)
        split.addWidget(below)
        split.setChildrenCollapsible(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addWidget(split, 1)
        self.poll = QTimer(self)
        self.poll.setInterval(80)
        self.poll.timeout.connect(self._polled)

    # --------------------------------------------------------------- worked out
    def show_campaign(self, folder: str | Path) -> None:
        """A validation's folder."""
        folder = Path(folder).resolve()
        if folder != self.folder:
            self.folder, self.checked, self.before = folder, [], []
            self.table.setRowCount(0)
            self._filling = True
            self.with_box.clear()
            self.with_box.addItem("nothing", "")
            for other in suites_beside(folder):
                self.with_box.addItem(other.name, str(other))
            self._filling = False
        self.update_runs()

    def update_runs(self) -> None:
        """Runs have finished: hold them against their references (a thread)."""
        if self.folder is None:
            return
        if self._thread is not None and self._thread.is_alive():
            self._again = True
            return
        self._again = False
        folder, other = self.folder, self.with_box.currentData() or ""
        own = self.own or None

        def work() -> None:
            try:
                now = evaluate_suite(folder, own)
                before = evaluate_suite(other, own) if other else []
                self._result = (folder, other, now, before, "")
            except Exception as error:  # noqa: BLE001 - said in the view
                log.exception("a validation")
                self._result = (folder, other, [], [], str(error) or type(error).__name__)

        self._thread = threading.Thread(target=work, name="lagoon-validation", daemon=True)
        self._thread.start()
        self.poll.start()

    def _polled(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self.poll.stop()
        if self._result is not None:
            folder, other, now, before, problem = self._result
            self._result = None
            if folder == self.folder and other == (self.with_box.currentData() or ""):
                self.checked, self.before = now, before
                self.fill()
                if problem:
                    self.said.setText(html.escape(problem))
            else:
                self._again = True
        if self._again:
            self.update_runs()

    def wait(self) -> None:
        """Until it is all there (tests)."""
        while self._thread is not None and (self._thread.is_alive() or self._result is not None):
            self._thread.join(30.0)
            self._polled()

    def stop(self) -> None:
        self._again = False

    # --------------------------------------------------------------- shown
    def fill(self) -> None:
        chosen = self._selected()
        moved = {
            (c.title, c.solver, c.measure): c for c in compare_suites(self.before, self.checked)
        }
        head = ["Case", "Solver", "", "Number", "REEF3D", "Reference", "Difference", "May be"]
        if self.before:
            head += ["Before", "Moved"]
        rows: list[tuple] = []
        for k, one in enumerate(self.checked):
            if one.outcome is None:
                rows.append((k, one, None))
                continue
            rows += [(k, one, m) for m in one.outcome.measures]
        self._filling = True
        self.table.setColumnCount(len(head))
        self.table.setHorizontalHeaderLabels(head)
        self.table.setRowCount(len(rows))
        for r, (k, one, measure) in enumerate(rows):
            cells = [one.title, one.solver]
            colour = COLORS["dim"]
            if measure is None:
                cells += ["…" if one.why == "not finished" else "–", one.why, "", "", "", ""]
            else:
                colour = GREEN if measure.passed else RED
                cells += [
                    "✓ agrees" if measure.passed else "✗ differs",
                    measure.name,
                    f"{measure.value:.4g} {measure.unit}".strip(),
                    f"{measure.reference:.4g} {measure.unit}".strip() if measure.reference else "",
                    f"{measure.error:+.2g} %",
                    f"{measure.limit:g} %",
                ]
            if self.before:
                change = moved.get((one.title, one.solver, measure.name)) if measure else None
                cells += (
                    [f"{change.before.error:+.2g} %", f"{change.moved:+.2g}"]
                    if change
                    else ["", ""]
                )
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setData(Qt.UserRole, k)
                if c == 2:
                    item.setForeground(QColor(colour))
                elif measure is None and c > 1:
                    item.setForeground(QColor(COLORS["dim"]))
                elif c == 9 and abs(moved_by(text)) >= 0.5:
                    item.setForeground(QColor(AMBER))
                if c >= 4:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(r, c, item)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self._filling = False
        done = [c for c in self.checked if c.outcome is not None]
        agree = sum(c.outcome.passed for c in done)
        parts = [f"<b>{agree} of {len(done)}</b> agree with their reference"] if done else []
        left = len(self.checked) - len(done)
        if left:
            parts.append(f"{left} without a result yet")
        versions = list(dict.fromkeys(c.version for c in self.checked if c.version))
        if versions:
            parts.append(f"REEF3D {html.escape(max(versions, key=len))}")
        self.said.setText(" · ".join(parts))
        self.save_button.setEnabled(bool(done))
        self.select_run(chosen or (done[0].run.name if done else ""))

    def _selected(self) -> str:
        rows = self.table.selectedItems()
        k = rows[0].data(Qt.UserRole) if rows else None
        return self.checked[k].run.name if k is not None and k < len(self.checked) else ""

    def select_run(self, name: str) -> None:
        was, self._filling = self._filling, True
        for r in range(self.table.rowCount()):
            if self.checked[self.table.item(r, 0).data(Qt.UserRole)].run.name == name:
                if self._selected() != name:
                    self.table.selectRow(r)
                break
        self._filling = was
        self._show(name)

    def _show(self, name: str) -> None:
        one = next((c for c in self.checked if c.run.name == name), None)
        if one is None or one.outcome is None:
            self.plot.show_curves([], empty=one.why if one else "The curves of a finished run")
            self.note.setText(f"Compared with {one.reference}" if one else "")
            return
        out = one.outcome
        self.plot.show_curves(out.curves, out.x_label, out.y_label)
        said = [f"Compared with {one.reference}", *out.notes]
        self.note.setText(". ".join(s.rstrip(".") for s in said if s) + ".")

    def _row_chosen(self) -> None:
        name = self._selected()
        if self._filling or not name:
            return
        self._show(name)
        self.runChosen.emit(str(next(c.run for c in self.checked if c.run.name == name)))

    def _row_opened(self, row: int, _column: int) -> None:
        self.openRequested.emit(str(self.checked[self.table.item(row, 0).data(Qt.UserRole)].run))

    def _before_chosen(self, *_args) -> None:
        if not self._filling:
            self.update_runs()

    def _save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save the table", str(self.folder / f"{self.folder.name}.csv"), "CSV (*.csv)"
        )
        if path:
            try:
                save_table(self.checked, path)
            except OSError as error:
                QMessageBox.warning(self, "Not saved", str(error))


def moved_by(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return 0.0


__all__ = ["CurvesPlot", "ValidationDialog", "ValidationView"]
