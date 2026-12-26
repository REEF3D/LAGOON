# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The Results of a campaign on the Run page: a row per run with its parameters and the
numbers chosen, and below it a plot of a number against a parameter.

*Add number…* takes a statistic of anything the runs wrote (wave gauges, forces, run-up,
bodies, probes), the reflection coefficient or a fact of the run; *Formula…* works with
the columns (``Fx_peak / (1000 * 9.81 * H)``). A right click on a column's head puts it
on the plot or removes it. The numbers are worked out in a thread (no Qt in it) as runs
finish (``lagoonviz.core.campaign_results``); what is chosen stays in the campaign's
folder. A point under the mouse says which run it is; a click selects the run.
"""

from __future__ import annotations

import html
import logging
import math
import threading
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.campaign_results import (
    FLOODED,
    REFLECTION,
    RUN_FACTS,
    STATISTICS,
    Column,
    Number,
    Results,
    Window,
)
from lagoonviz.core.goal import progress_text
from lagoonviz.gui.theme import COLORS
from lagoonviz.render.campaign_figure import COLOURS, MARKERS

log = logging.getLogger(__name__)

POLL = 80  # how often the thread is asked whether it is through [ms]
WINDOWS = (
    ("auto", "the settled part", ""),
    ("all", "the whole run", ""),
    ("periods", "the last wave periods", ""),
    ("last", "the last seconds", " s"),
    ("from", "from a time on", " s"),
)


def _dark() -> bool:
    return QColor(COLORS["base"]).lightness() < 128


# ======================================================================== the thread
class _Worker:
    """Works out a campaign's numbers in a thread that touches no Qt object."""

    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._again = False
        self._stop = False
        self.at = ""  # the run being read
        self.problem = ""

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, results: Results) -> None:
        if self.busy:
            self._again = True
            return
        self._stop = self._again = False

        def progress(_fraction: float, text: str) -> None:
            self.at = text
            if self._stop:
                raise InterruptedError

        def work() -> None:
            while True:
                self._again, self.problem = False, ""
                try:
                    results.compute(progress)
                    results.sources()
                except InterruptedError:
                    return
                except Exception as error:  # noqa: BLE001 - said in the view
                    log.exception("a campaign's results")
                    self.problem = str(error) or type(error).__name__
                if not self._again:
                    return

        self._thread = threading.Thread(target=work, name="lagoon-results", daemon=True)
        self._thread.start()

    def take_again(self) -> bool:
        """Asked for once more just as the thread ended."""
        if self.busy:
            return False
        again, self._again = self._again, False
        return again

    def stop(self) -> None:
        self._stop = True

    def wait(self, timeout: float = 30.0) -> None:
        if self._thread is not None:
            self._thread.join(timeout)


# ======================================================================== the plot
class RunsPlot(QWidget):
    """The runs as points: colour and marker by group, joined where only x changes; the
    run under the mouse is named, a click selects it."""

    chosen = Signal(int)  # the run's row

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("runsPlot")
        self.setMinimumHeight(150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.groups: list = []
        self.x_label = self.y_label = self.empty = ""
        self.names: list[str] = []
        self.selected = -1
        self._at: list[tuple[QPointF, int, int, int]] = []  # place, row, group, point

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt naming)
        return QSize(500, 260)

    def show_groups(self, groups, x_label: str, y_label: str, names, empty: str = "") -> None:
        self.groups, self.x_label, self.y_label = groups, x_label, y_label
        self.names, self.empty = list(names), empty
        self.update()

    # --------------------------------------------------------------- drawing
    def _frame(self) -> QRectF:
        right = 12.0
        if len(self.groups) > 1:
            metrics = self.fontMetrics()
            right += 26 + max(metrics.horizontalAdvance(g.label) for g in self.groups)
        return QRectF(self.rect()).adjusted(64, 22, -right, -38)

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt naming)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(COLORS["base"]))
        self._at = []
        text, dim = QColor(COLORS["text"]), QColor(COLORS["dim"])
        if not self.groups:
            painter.setPen(dim)
            painter.drawText(self.rect(), Qt.AlignCenter | Qt.TextWordWrap, self.empty)
            return
        frame = self._frame()
        curves = [g.fit.curve() if g.fit is not None else ([], []) for g in self.groups]
        xs = np.concatenate([*(g.x for g in self.groups), *(c[0] for c in curves)])
        ys = np.concatenate([*(g.y for g in self.groups), *(c[1] for c in curves)])
        x_ticks, x_low, x_high = _axis(float(xs.min()), float(xs.max()))
        y_ticks, y_low, y_high = _axis(float(ys.min()), float(ys.max()))

        def place(x: float, y: float) -> QPointF:
            return QPointF(
                frame.left() + (x - x_low) / (x_high - x_low) * frame.width(),
                frame.bottom() - (y - y_low) / (y_high - y_low) * frame.height(),
            )

        small = QFont(self.font())
        if small.pointSizeF() > 0:
            small.setPointSizeF(max(small.pointSizeF() - 1.0, 7.5))
        painter.setFont(small)
        grid = QColor(COLORS["border"])
        grid.setAlphaF(0.55)
        for tick in y_ticks:
            y = place(x_low, tick).y()
            painter.setPen(QPen(grid, 1))
            painter.drawLine(QPointF(frame.left(), y), QPointF(frame.right(), y))
            painter.setPen(dim)
            box = QRectF(0, y - 9, frame.left() - 6, 18)
            painter.drawText(box, Qt.AlignRight | Qt.AlignVCenter, f"{tick:.6g}")
        for tick in x_ticks:
            x = place(tick, y_low).x()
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
        painter.drawText(QRectF(4, 2, self.width() - 8, 18), Qt.AlignLeft, self.y_label)
        colours = COLOURS["dark" if _dark() else "light"]
        for k, group in enumerate(self.groups):
            colour = QColor(colours[k % len(colours)])
            points = [place(x, y) for x, y in zip(group.x, group.y, strict=True)]
            if curves[k][0]:  # over the cell size: the fit, down to no grid error
                curve = [place(x, y) for x, y in zip(*curves[k], strict=True)]
                painter.setPen(QPen(colour, 1.5, Qt.DashLine))
                painter.drawPolyline(QPolygonF(curve))
                painter.setPen(QPen(colour, 2))
                painter.setBrush(QColor(COLORS["base"]))
                painter.drawEllipse(curve[0], 4.5, 4.5)
            elif group.line:
                painter.setPen(QPen(colour, 2))
                painter.drawPolyline(QPolygonF(points))
        for k, group in enumerate(self.groups):  # over all lines
            colour = QColor(colours[k % len(colours)])
            points = zip(group.x, group.y, group.rows, strict=True)
            for n, (x, y, row) in enumerate(points):
                at = place(x, y)
                self._at.append((at, row, k, n))
                chosen = row == self.selected
                if chosen:
                    painter.setPen(QPen(text, 2))
                    painter.setBrush(Qt.NoBrush)
                    painter.drawEllipse(at, 9, 9)
                painter.setPen(QPen(QColor(COLORS["base"]), 2))
                painter.setBrush(colour)
                _marker(painter, at, MARKERS[k % len(MARKERS)], 5.5)
            if len(self.groups) > 1:  # its name at the right
                y = frame.top() + 9 + 19 * k
                painter.setPen(Qt.NoPen)
                painter.setBrush(colour)
                _marker(painter, QPointF(frame.right() + 16, y), MARKERS[k % len(MARKERS)], 4.5)
                painter.setPen(text)
                box = QRectF(frame.right() + 26, y - 9, self.width(), 18)
                painter.drawText(box, Qt.AlignVCenter, group.label)

    # --------------------------------------------------------------- the mouse
    def _near(self, where: QPointF):
        best = None
        for at, row, k, n in self._at:
            distance = math.hypot(at.x() - where.x(), at.y() - where.y())
            if distance < 14 and (best is None or distance < best[0]):
                best = (distance, row, k, n)
        return best

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        near = self._near(event.position())
        self.setCursor(Qt.PointingHandCursor if near else Qt.ArrowCursor)
        if near is None:
            QToolTip.hideText()
            return
        _distance, row, k, n = near
        group = self.groups[k]
        QToolTip.showText(
            event.globalPosition().toPoint(),
            f"{self.names[row]}\n{self.x_label}: {group.x[n]:.5g}\n"
            f"{self.y_label}: {group.y[n]:.5g}",
            self,
        )

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        near = self._near(event.position())
        if near is not None and event.button() == Qt.LeftButton:
            self.chosen.emit(near[1])


def _marker(painter: QPainter, at: QPointF, kind: str, size: float) -> None:
    x, y, r = at.x(), at.y(), size
    if kind == "o":
        painter.drawEllipse(at, r, r)
        return
    shapes = {
        "s": [(-0.9, -0.9), (0.9, -0.9), (0.9, 0.9), (-0.9, 0.9)],
        "^": [(0, -1.15), (1.05, 0.85), (-1.05, 0.85)],
        "v": [(0, 1.15), (1.05, -0.85), (-1.05, -0.85)],
        "D": [(0, -1.2), (1.2, 0), (0, 1.2), (-1.2, 0)],
    }
    a, b = 0.4, 1.1  # the plus; turned for the cross
    plus = [(-a, -b), (a, -b), (a, -a), (b, -a), (b, a), (a, a)]
    plus += [(a, b), (-a, b), (-a, a), (-b, a), (-b, -a), (-a, -a)]
    shapes["P"] = plus
    shapes["X"] = [(0.707 * (p - q), 0.707 * (p + q)) for p, q in plus]
    painter.drawPolygon(QPolygonF([QPointF(x + r * p, y + r * q) for p, q in shapes[kind]]))


def _axis(low: float, high: float) -> tuple[list[float], float, float]:
    """(ticks, low, high) of an axis: round steps, a little room at both ends."""
    if high - low <= 1e-9 * max(abs(high), abs(low), 1e-12):
        room = 0.1 * abs(high) or 1.0
        low, high = low - room, high + room
    span = high - low
    low, high = low - 0.06 * span, high + 0.06 * span
    raw = (high - low) / 5
    power = 10.0 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1, 2, 2.5, 5, 10) if m * power >= raw)
    first = math.ceil(low / step - 1e-9)
    ticks = [k * step for k in range(first, int(math.floor(high / step + 1e-9)) + 1)]
    return [0.0 if abs(t) < 1e-12 * span else t for t in ticks], low, high


# ======================================================================== the view
class _Cell(QTableWidgetItem):
    """A number shown short and sorted as a number; none last."""

    def __init__(self, value, why: str = "") -> None:
        self.value = value
        number = isinstance(value, float)
        text = value if not number else f"{value:.4g}" if math.isfinite(value) else "–"
        super().__init__(str(text))
        self.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        if number:
            self.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
        if why:
            self.setToolTip(why)
            self.setForeground(QColor(COLORS["dim"]))

    def __lt__(self, other) -> bool:
        a, b = self.value, getattr(other, "value", None)
        if isinstance(a, float) and isinstance(b, float):
            if math.isnan(a) or math.isnan(b):  # (turned round when sorted downwards)
                header = self.tableWidget().horizontalHeader()
                up = header.sortIndicatorOrder() == Qt.AscendingOrder
                return not math.isnan(a) if up else math.isnan(a) and not math.isnan(b)
            return a < b
        return str(a) < str(b)


class ResultsView(QWidget):
    """The results of one campaign (module doc)."""

    runChosen = Signal(str)  # a run's case folder
    openRequested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("resultsView")
        self.results: Results | None = None
        self.worker = _Worker()
        self.columns: list[Column] = []
        self._filling = False

        self.add_button = QPushButton("Add number…")
        self.add_button.setToolTip("A wave height, a force, a run-up, the reflection …")
        self.add_button.clicked.connect(self._add_dialog)
        self.formula_button = QPushButton("Formula…")
        self.formula_button.setToolTip("A column worked out from the others, e.g. H_P3 / H")
        self.formula_button.clicked.connect(self._formula_dialog)
        self.window_box = QComboBox()
        self.window_box.setObjectName("resultsWindow")
        self.window_box.setToolTip(
            "The part of each run the numbers are taken over. The settled part: the last eight "
            "periods of regular waves, all but the first quarter of irregular ones, else the "
            "whole run"
        )
        for kind, text, _unit in WINDOWS:
            self.window_box.addItem(text, kind)
        self.window_value = QDoubleSpinBox()
        self.window_value.setRange(0.0, 1e7)
        self.window_value.setDecimals(3)
        self.window_value.setKeyboardTracking(False)
        self.window_box.currentIndexChanged.connect(self._window_chosen)
        self.window_value.valueChanged.connect(self._window_chosen)
        self.save_button = QPushButton("Save table…")
        self.save_button.clicked.connect(self._save_table)
        self.copy_button = QPushButton("Copy")
        self.copy_button.setToolTip("The table on the clipboard, for Excel")
        self.copy_button.clicked.connect(self.copy)
        top = QHBoxLayout()
        top.addWidget(self.add_button)
        top.addWidget(self.formula_button)
        top.addWidget(QLabel("over"))
        top.addWidget(self.window_box)
        top.addWidget(self.window_value)
        top.addStretch(1)
        top.addWidget(self.copy_button)
        top.addWidget(self.save_button)

        self.table = QTableWidget()
        self.table.setObjectName("resultsTable")
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.itemSelectionChanged.connect(self._row_chosen)
        self.table.cellDoubleClicked.connect(self._row_opened)
        header = self.table.horizontalHeader()
        header.setContextMenuPolicy(Qt.CustomContextMenu)
        header.customContextMenuRequested.connect(self._header_menu)

        self.y_box, self.x_box, self.by_box = QComboBox(), QComboBox(), QComboBox()
        for box, name in ((self.y_box, "plotY"), (self.x_box, "plotX"), (self.by_box, "plotBy")):
            box.setObjectName(name)
            box.setSizeAdjustPolicy(QComboBox.AdjustToContents)
            box.currentIndexChanged.connect(self._plot_chosen)
        self.figure_button = QPushButton("Save figure…")
        self.figure_button.clicked.connect(self._save_figure)
        axes = QHBoxLayout()
        axes.addWidget(self.y_box)
        axes.addWidget(QLabel("over"))
        axes.addWidget(self.x_box)
        axes.addWidget(QLabel("a line per"))
        axes.addWidget(self.by_box)
        self.only_box = QComboBox()
        self.only_box.setObjectName("plotOnly")
        self.only_box.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.only_box.setToolTip("All runs, or those with one value of another parameter")
        self.only_box.currentIndexChanged.connect(self._plot_chosen)
        axes.addWidget(self.only_box)
        axes.addStretch(1)
        axes.addWidget(self.figure_button)
        self.plot = RunsPlot()
        self.plot.chosen.connect(self._point_chosen)
        below = QWidget()
        lower = QVBoxLayout(below)
        lower.setContentsMargins(0, 4, 0, 0)
        lower.addLayout(axes)
        lower.addWidget(self.plot, 1)
        self.study = QLabel()
        self.study.setObjectName("gridStudy")
        self.study.setWordWrap(True)
        self.study.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.study.hide()
        lower.addWidget(self.study)

        self.said = QLabel()
        self.said.setObjectName("resultsSaid")
        self.said.setWordWrap(True)
        self.said.setStyleSheet(f"color: {COLORS['dim']};")
        self.goal = QLabel()
        self.goal.setObjectName("resultsGoal")
        self.goal.setTextFormat(Qt.PlainText)
        self.goal.setWordWrap(True)
        self.goal.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.goal.hide()
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.table)
        split.addWidget(below)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        split.setChildrenCollapsible(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addWidget(self.said)
        layout.addWidget(self.goal)
        layout.addWidget(split, 1)
        self.poll = QTimer(self)
        self.poll.setInterval(POLL)
        self.poll.timeout.connect(self._polled)

    # --------------------------------------------------------------- the campaign
    def show_campaign(self, folder: str | Path) -> None:
        """The results of a campaign's folder."""
        folder = Path(folder)
        if self.results is not None and self.results.folder == folder.resolve():
            self.update_runs()
            return
        self.worker.stop()
        self.worker = _Worker()  # (the one before ends by itself)
        try:
            self.results = Results(folder)
        except (OSError, ValueError) as error:
            self.results = None
            self.columns = []
            self.fill()
            self.said.setText(html.escape(str(error)))
            return
        self._filling = True
        self.window_box.setCurrentIndex(self.window_box.findData(self.results.window.kind))
        self.window_value.setValue(self.results.window.value)
        self._filling = False
        self._show_window_value()
        self.update_runs()

    def update_runs(self) -> None:
        """Runs have finished or were added: their numbers."""
        if self.results is None:
            return
        try:
            self.results.reload()
        except (OSError, ValueError) as error:
            self.said.setText(html.escape(str(error)))
            return
        if not self.results.chosen and not self.worker.busy:
            self.results.numbers = self.results.defaults()
            self.results.formulas = self.results.default_formulas()
        self._work()

    def _work(self) -> None:
        self.worker.start(self.results)
        self.poll.start()
        self.fill()

    def _polled(self) -> None:
        if self.results is None:
            self.poll.stop()
            return
        if self.worker.busy:
            self._say()
            return
        self.poll.stop()
        if self.worker.take_again():
            self._work()
            return
        self.fill()

    def wait(self) -> None:
        """Until all numbers are there (tests)."""
        self.worker.wait()
        self._polled()

    def stop(self) -> None:
        self.worker.stop()

    def _keep(self) -> None:
        try:
            self.results.keep()
        except OSError as error:  # a folder that can only be read
            log.warning("the choice of results is not kept: %s", error)

    # --------------------------------------------------------------- what is shown
    def fill(self) -> None:
        results = self.results
        self.columns = columns = results.columns() if results is not None else []
        runs = results.runs if results is not None else []
        states = results.states() if results is not None else []
        chosen = self._selected_run()
        self._filling = True
        header = self.table.horizontalHeader()
        sorted_by, order = header.sortIndicatorSection(), header.sortIndicatorOrder()
        was = self.table.isSortingEnabled()
        self.table.setSortingEnabled(False)
        self.table.setUpdatesEnabled(False)
        self.table.setRowCount(len(runs))
        self.table.setColumnCount(len(columns) + 1 if results is not None else 0)
        self.table.setHorizontalHeaderLabels(["run", *(c.title for c in columns)])
        for c, column in enumerate(columns, 1):
            self.table.horizontalHeaderItem(c).setToolTip(
                f"{column.label}\nRight click: on the plot, remove"
            )
        for r, run in enumerate(runs):
            why = {"done": "", "failed": "this run failed"}.get(states[r], "not finished")
            name = _Cell(run.name, why)
            name.setData(Qt.UserRole, r)
            self.table.setItem(r, 0, name)
            for c, column in enumerate(columns, 1):
                self.table.setItem(r, c, _Cell(column.values[r], column.reasons.get(r, "")))
        header.setSectionResizeMode(QHeaderView.Interactive)
        self.table.resizeColumnsToContents()
        self.table.setSortingEnabled(True)
        if was and sorted_by <= len(columns):
            self.table.sortByColumn(sorted_by, order)
        else:
            self.table.sortByColumn(0, Qt.AscendingOrder)
        self.table.setUpdatesEnabled(True)
        self._fill_axes()
        self._filling = False
        for button in (self.formula_button, self.save_button, self.copy_button):
            button.setEnabled(bool(columns))
        self.add_button.setEnabled(results is not None)
        found = progress_text(results.folder, results) if results is not None else ""
        self.goal.setText(found)
        self.goal.setVisible(bool(found))
        self._draw()
        self.select_run(chosen)
        self._say()

    def _fill_axes(self) -> None:
        numeric = [c for c in self.columns if c.numeric]
        x, y, by = self.results.plot_choice(self.columns) if self.results else ("", "", "")
        for box, choices, now in (
            (self.x_box, numeric, x),
            (self.y_box, numeric, y),
            (self.by_box, [c for c in self.columns if c.kind == "parameter"], by),
        ):
            box.clear()
            if box is self.by_box:
                box.addItem("–", "")
            for column in choices:
                box.addItem(column.symbol, column.symbol)
                box.setItemData(box.count() - 1, column.label, Qt.ToolTipRole)
            box.setCurrentIndex(max(box.findData(now), 0) if box.count() else -1)

    def _fill_only(self, x: str, by: str) -> tuple | None:
        """The values of the other parameters that vary, to plot some runs only."""
        others = self.results.others(x, by, self.columns) if self.results else []
        values = [
            (f"{c.symbol} = {v:g}" if isinstance(v, float) else f"{v}", c.symbol, v)
            for c in others
            for v in dict.fromkeys(c.values)
        ]
        now = self.results.plot.get("only", "") if self.results else ""
        was, self._filling = self._filling, True
        self.only_box.clear()
        self.only_box.addItem("all runs", "")
        for text, _symbol, _value in values:
            self.only_box.addItem(text, text)
        self.only_box.setCurrentIndex(max(self.only_box.findData(now), 0))
        self.only_box.setVisible(bool(values))
        self._filling = was
        return next(((c, v) for text, c, v in values if text == now), None)

    def _draw(self) -> None:
        x, y, by = (b.currentData() or "" for b in (self.x_box, self.y_box, self.by_box))
        only = self._fill_only(x, by)
        by_symbol = {c.symbol: c for c in self.columns}
        groups, empty = [], "The plot comes with the first finished run"
        if self.results is not None and x and y:
            groups = self.results.groups(x, y, by, self.columns, only)
            if len(groups) > len(MARKERS):
                empty = (
                    f"{len(groups)} values of {by}: too many lines to tell apart. "
                    "Choose another parameter, or – for the points alone"
                )
                groups = []
        labels = [by_symbol[s].title if s in by_symbol else "" for s in (x, y)]
        names = [run.name for run in self.results.runs] if self.results else []
        self.plot.show_groups(groups, *labels, names, empty)
        self._say_grids(groups, by_symbol[y].unit if y in by_symbol else "")
        self.figure_button.setEnabled(bool(groups))

    def _say_grids(self, groups, unit: str) -> None:
        """Below a plot over the cell size: what the grids say (core.grid_study)."""
        lines = []
        for group in groups:
            if group.fit is not None:
                name = f"<b>{html.escape(group.label)}</b>: " if len(groups) > 1 else ""
                lines.append(name + html.escape(group.fit.text(unit)))
        self.study.setText("<br>".join(lines))
        self.study.setToolTip(
            "Eça and Hoekstra (2014), with three grids the grid convergence index: 1.25 times "
            "the estimated error of the finest grid, 3 times where the order is not safe. "
            "Dashed: the fit, to its value without grid error"
        )
        self.study.setVisible(bool(lines))

    def _say(self) -> None:
        if self.results is None:
            return
        states = self.results.states()
        parts = [f"{states.count('done')} of {len(states)} runs finished"]
        if self.worker.busy:
            parts.append(f"reading {html.escape(self.worker.at)} …")
        elif self.worker.problem:
            parts.append(f"<span style='color:#c0392b'>{html.escape(self.worker.problem)}</span>")
        else:
            lacking: dict[str, int] = {}
            for column in self.columns:
                for row, why in column.reasons.items():
                    if states[row] == "done":
                        text = f"{column.symbol}: {why}"
                        lacking[text] = lacking.get(text, 0) + 1
            for text, count in list(lacking.items())[:3]:
                where = "" if count == len(states) else f" ({count} run{'s' if count > 1 else ''})"
                parts.append(f"<span style='color:#b8860b'>{html.escape(text)}{where}</span>")
        self.said.setText("<br>".join([parts[0], *parts[1:]]))

    # --------------------------------------------------------------- the runs
    def _run_row(self, table_row: int) -> int:
        item = self.table.item(table_row, 0)
        return int(item.data(Qt.UserRole)) if item is not None else -1

    def _selected_run(self) -> str:
        rows = self.table.selectionModel().selectedRows() if self.table.columnCount() else []
        item = self.table.item(rows[0].row(), 0) if rows else None
        return item.text() if item is not None else ""

    def select_run(self, name: str) -> None:
        """The run of a folder name marked in the table and on the plot."""
        self._filling = True
        self.plot.selected = -1
        self.table.clearSelection()
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if name and item is not None and item.text() == name:
                self.table.selectRow(row)
                self.plot.selected = self._run_row(row)
                break
        self._filling = False
        self.plot.update()

    def _row_chosen(self) -> None:
        if self._filling or self.results is None:
            return
        rows = self.table.selectionModel().selectedRows()
        if rows:
            run = self._run_row(rows[0].row())
            self.plot.selected = run
            self.plot.update()
            self.runChosen.emit(str(self.results.runs[run]))

    def _row_opened(self, table_row: int, _column: int) -> None:
        self.openRequested.emit(str(self.results.runs[self._run_row(table_row)]))

    def _point_chosen(self, run: int) -> None:
        self.select_run(self.results.runs[run].name)
        self.runChosen.emit(str(self.results.runs[run]))

    # --------------------------------------------------------------- what is chosen
    def add_number(self, number: Number) -> None:
        if number not in self.results.numbers:
            self.results.numbers.append(number)
        self._keep()
        self._work()

    def add_formula(self, name: str, text: str) -> None:
        self.results.add_formula(name, text)
        self._keep()
        self.fill()

    def remove_column(self, symbol: str) -> None:
        """A number or a formula out of the table."""
        column = next((c for c in self.columns if c.symbol == symbol), None)
        if column is None or column.kind == "parameter":
            return
        same = [c for c in self.columns if c.kind == column.kind]
        index = same.index(column)
        if column.kind == "number":
            del self.results.numbers[index]
        else:
            del self.results.formulas[list(self.results.formulas)[index]]
        self._keep()
        self.fill()

    def header_menu(self, index: int) -> QMenu | None:
        """The menu of a column's head."""
        if not 1 <= index <= len(self.columns):
            return None
        column = self.columns[index - 1]
        menu = QMenu(self)
        for text, box in (("Plot it (up)", self.y_box), ("Plot over it", self.x_box)):
            action = menu.addAction(text)
            action.setEnabled(column.numeric)
            action.triggered.connect(
                lambda _c=False, b=box: b.setCurrentIndex(b.findData(column.symbol))
            )
        if column.kind == "formula":
            menu.addAction("Change…").triggered.connect(
                lambda: self._formula_dialog(column.symbol, self.results.formulas[column.symbol])
            )
        if column.kind != "parameter":
            menu.addSeparator()
            menu.addAction("Remove").triggered.connect(lambda: self.remove_column(column.symbol))
        return menu

    def _header_menu(self, where) -> None:
        header = self.table.horizontalHeader()
        menu = self.header_menu(header.logicalIndexAt(where))
        if menu is not None:
            menu.exec(header.mapToGlobal(where))
            menu.deleteLater()

    def _add_dialog(self) -> None:
        dialog = NumberDialog(self.results, self)
        if dialog.exec() == QDialog.Accepted and dialog.number() is not None:
            self.add_number(dialog.number())
        dialog.deleteLater()

    def _formula_dialog(self, name: str = "", text: str = "") -> None:
        dialog = FormulaDialog(self.results, str(name or ""), str(text or ""), self)
        if dialog.exec() == QDialog.Accepted:
            self._keep()
            self.fill()
        dialog.deleteLater()

    def _show_window_value(self) -> None:
        kind = self.window_box.currentData()
        unit = next(u for k, _t, u in WINDOWS if k == kind)
        self.window_value.setVisible(kind in ("periods", "last", "from"))
        self.window_value.setSuffix(unit)

    def _window_chosen(self, *_args) -> None:
        if self._filling or self.results is None:
            return
        self._show_window_value()
        self.results.window = Window(self.window_box.currentData(), self.window_value.value())
        self._keep()
        self._work()

    def _plot_chosen(self, *_args) -> None:
        if self._filling or self.results is None:
            return
        self.results.plot = {
            "x": self.x_box.currentData() or "",
            "y": self.y_box.currentData() or "",
            "by": self.by_box.currentData() or "",
            "only": self.only_box.currentData() or "",
        }
        self._keep()
        self._draw()

    # --------------------------------------------------------------- out of LAGOON
    def copy(self) -> None:
        head, rows = self.results.rows()
        lines = ["\t".join(head)]
        for row in rows:
            cells = [
                ("" if math.isnan(v) else f"{v:.8g}") if isinstance(v, float) else str(v)
                for v in row
            ]
            lines.append("\t".join(cells))
        QGuiApplication.clipboard().setText("\n".join(lines))

    def _save_table(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save the table",
            str(self.results.folder / f"{self.results.folder.name}_results.xlsx"),
            "Excel (*.xlsx);;CSV (*.csv)",
        )
        if path:
            self._try(lambda: self.results.save_table(path))

    def save_figure(self, path: str | Path) -> None:
        from lagoonviz.render.campaign_figure import campaign_figure
        from lagoonviz.render.figure import FigureSpec, save_figure

        by_symbol = {c.symbol: c for c in self.columns}
        axes = [
            (by_symbol[box.currentData()].symbol, by_symbol[box.currentData()].unit)
            for box in (self.x_box, self.y_box)
        ]
        spec = FigureSpec.from_style("REEF3D", width_mm=90.0)
        save_figure(campaign_figure(self.plot.groups, *axes, spec), path, spec)

    def _save_figure(self) -> None:
        y, x = self.y_box.currentData(), self.x_box.currentData()
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save the figure",
            str(self.results.folder / f"{self.results.folder.name}_{y}_{x}.pdf"),
            "PDF (*.pdf);;SVG (*.svg);;PNG (*.png)",
        )
        if path:
            self._try(lambda: self.save_figure(path))

    def _try(self, act) -> None:
        try:
            act()
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Not saved", str(error))


# ======================================================================== dialogs
class NumberDialog(QDialog):
    """What to take from each run: of which output, which column, which statistic."""

    def __init__(self, results: Results, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("numberDialog")
        self.setWindowTitle("Add a number")
        self.setMinimumWidth(460)
        self.sources = {s.name: s for s in results.sources()}
        self.source, self.column, self.statistic = QComboBox(), QComboBox(), QComboBox()
        for name in self.sources:
            self.source.addItem(name, name)
        gauges = self.sources.get("Wave gauges")
        if gauges is not None and len(gauges.columns) > 1:
            self.source.addItem("Reflection and spurious waves (wave gauges)", "reflection")
        self.source.addItem("Flooded land (post-processing)", "flood")
        self.source.addItem("The run itself", "run")
        self.gauges = QLineEdit()
        self.gauges.setPlaceholderText("those in front of a structure, or e.g. P1 P2 P3")
        self.form = form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        form.addRow("From", self.source)
        form.addRow("Which", self.column)
        form.addRow("Gauges", self.gauges)
        form.addRow("Take", self.statistic)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setStyleSheet(f"color: {COLORS['dim']};")
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.note)
        layout.addWidget(self.buttons)
        self.source.currentIndexChanged.connect(self._source_chosen)
        self._source_chosen()

    def _source_chosen(self, *_args) -> None:
        name = self.source.currentData()
        source = self.sources.get(name)
        self.column.clear()
        self.statistic.clear()
        self.form.setRowVisible(self.column, source is not None)
        self.form.setRowVisible(self.gauges, name == "reflection")
        note = ""
        if source is not None:
            for column in source.columns:
                place = source.locations.get(column)
                where = f"  (x {place[0]:.4g}, y {place[1]:.4g} m)" if place else ""
                self.column.addItem(column + where, column)
            for key, one in STATISTICS.items():
                self.statistic.addItem(one.label, key)
            waves = source.group == "wave gauges"
            self.statistic.setCurrentIndex(
                self.statistic.findData(
                    "height" if waves else "absmax" if "force" in source.group.lower() else "max"
                )
            )
            if source.locations:
                note = "The places are those of the first run: they may follow the parameters."
        else:
            facts = {"reflection": REFLECTION, "flood": FLOODED}.get(name, RUN_FACTS)
            for key, (label, unit, _symbol) in facts.items():
                self.statistic.addItem(f"{label} [{unit}]" if unit else label, key)
            if name == "flood":
                note = "Of runs that Post-processing… looked at for the land that was flooded."
            if name == "reflection":
                note = (
                    "The incident and the reflected wave that fit the gauges best, and the free "
                    "waves the wave generation made. Named or not: gauges that see the same "
                    "waves, in front of a body, structure or slope."
                )
        self.note.setText(note)

    def number(self) -> Number | None:
        name, statistic = self.source.currentData(), self.statistic.currentData()
        if name is None or statistic is None:
            return None
        column = {
            "reflection": " ".join(self.gauges.text().replace(",", " ").split()),
            "run": "",
            "flood": "",
        }.get(name, self.column.currentData() or "")
        return Number(name, column, statistic)


class FormulaDialog(QDialog):
    """A column worked out from the others."""

    def __init__(self, results: Results, name="", text="", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("formulaDialog")
        self.setWindowTitle("A formula")
        self.setMinimumWidth(480)
        self.results, self.before = results, name
        self.name = QLineEdit(name)
        self.name.setPlaceholderText("Cf")
        self.text = QLineEdit(text)
        self.text.setPlaceholderText("Fx_peak / (1000 * 9.81 * H * d)")
        form = QFormLayout()
        form.addRow("Name", self.name)
        form.addRow("=", self.text)
        hint = QLabel(f"With {', '.join(results.formula_names())}; pi, sqrt, exp, log, abs …")
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {COLORS['dim']};")
        self.said = QLabel()
        self.said.setWordWrap(True)
        self.said.setStyleSheet("color: #c0392b;")
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(hint)
        layout.addWidget(self.said)
        layout.addWidget(self.buttons)

    def accept(self) -> None:
        name = self.name.text().strip()
        try:
            self.results.add_formula(name, self.text.text())
        except ValueError as error:
            self.said.setText(str(error))
            return
        if self.before and self.before != name:
            self.results.formulas.pop(self.before, None)
        super().accept()


__all__ = ["FormulaDialog", "NumberDialog", "ResultsView", "RunsPlot"]
