# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The Run mode: the runs of this Mac, as a page that fills the window.

On the left the machines (this Mac: its cores as blocks, filled while busy; its
memory and GPU). In the middle the queue in four columns, *Waiting*, *Running*,
*Done*, *Needs a look*: a card per run with its solver and cores, a progress bar
and the time left while it runs, the reason in words when it went wrong. On the
right the selected run: how far it is, a wave gauge and its time step over the last
iterations, the run monitor's warnings, the end of its output; *Stop*, *Retry*,
*Remove*, *Show folder* and *Open in Results*. Above: *Add case…*, *Add the open
cases*, *Pause queue* and *Programs…* (REEF3D, DIVEMesh and mpirun, found or chosen
once). Waiting cards are dragged up and down to change the order; a right click on a
card has its actions.

The queue (``lagoonviz.core.runs.RunQueue``) starts the waiting runs up to the cores
allowed, DIVEMesh first where the grid is missing or old; the runs go on when LAGOON
closes and are found again when it opens. Every two seconds a thread follows them
(:class:`_Follower`, no Qt in it), whichever mode the window is in, so that a big
case's input check never holds the window.
"""

from __future__ import annotations

import html
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path

from PySide6.QtCore import QMimeData, QPoint, QRectF, QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QDrag, QFont, QPainter
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.run_monitor import duration
from lagoonviz.core.runs import COLUMNS, Job, RunQueue, find_programs, has_results
from lagoonviz.gui.panels.run_monitor import Sparkline
from lagoonviz.gui.theme import COLORS

log = logging.getLogger(__name__)

#: how often the queue is followed, and how often its thread is asked whether it is
#: through [ms]
STEP_MS, POLL_MS = 2000, 60
#: a run going on for longer than this is not stopped without asking [s]
ASK_AFTER = 120.0
#: a dragged card
CARD_MIME = "application/x-lagoon-run"
SETTINGS = {"reef3d": "run/reef3d", "divemesh": "divemesh/program", "mpirun": "run/mpirun"}
STATE_COLOURS = {
    "waiting": "#6a7684",
    "running": "#2b6fb6",
    "done": "#2e8b57",
    "failed": "#c0392b",
    "stopped": "#b8860b",
}


class _Follower:
    """One step of the queue at a time in a thread of its own. The thread touches no Qt
    object: the page asks for what came out (:meth:`take`)."""

    def __init__(self, queue: RunQueue) -> None:
        self.queue = queue
        self._thread: threading.Thread | None = None
        self._again = False
        self._changed: list[Job] = []
        self._problem = ""

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.busy:
            self._again = True  # what was just changed is seen by one more step
            return
        self._thread = threading.Thread(target=self._work, name="lagoon-runs", daemon=True)
        self._thread.start()

    def _work(self) -> None:
        while True:
            self._again = False
            try:
                self._changed += self.queue.step()
                self._problem = ""
            except Exception as error:  # noqa: BLE001 - said on the page; the next step tries again
                log.exception("the queue of runs")
                self._problem = str(error) or type(error).__name__
            if not self._again:
                return

    @property
    def asked_again(self) -> bool:
        return self._again

    def wait(self, timeout: float = 30.0) -> bool:
        if self._thread is not None:
            self._thread.join(timeout)
        return not self.busy

    def take(self) -> tuple[list[Job], str]:
        """(jobs whose state changed since last asked, what went wrong)."""
        changed, self._changed = self._changed, []
        return changed, self._problem


def programs_from(settings: QSettings):
    return find_programs(
        **{k: str(settings.value(v, "") or "") or None for k, v in SETTINGS.items()}
    )


# ======================================================================== machines
class CoresBar(QWidget):
    """A Mac's cores as blocks, the busy ones filled."""

    def __init__(self, cores: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.cores, self.busy = max(cores, 1), 0
        self.setMinimumHeight(12)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt naming)
        return QSize(180, 12)

    def set_busy(self, busy: int) -> None:
        self.busy = busy
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt naming)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        gap = 2.0
        width = (self.width() - gap * (self.cores - 1)) / self.cores
        over = self.busy > self.cores  # more processes than cores: all red
        for index in range(self.cores):
            colour = COLORS["accent"] if index < self.busy else COLORS["border"]
            if over:
                colour = "#c0392b"
            painter.setBrush(QColor(colour))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(QRectF(index * (width + gap), 1, width, 10), 2, 2)


class MachineCard(QFrame):
    """A machine: its name, model, cores, memory, GPU, how busy it is, and how many of
    its cores the runs may take."""

    coresChanged = Signal(int)

    def __init__(self, machine, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("machineCard")
        self.setFrameShape(QFrame.StyledPanel)
        self.machine = machine
        name = QLabel(f"<b>● {html.escape(machine.name)}</b>")
        name.setStyleSheet("color: #2e8b57;")
        model = QLabel(html.escape(machine.model or ""))
        model.setWordWrap(True)
        model.setStyleSheet(f"color: {COLORS['dim']};")
        facts = QLabel(machine.describe())
        facts.setStyleSheet(f"color: {COLORS['dim']};")
        self.bar = CoresBar(machine.cores)
        self.load = QLabel()
        self.load.setObjectName("machineLoad")
        self.load.setStyleSheet(f"color: {COLORS['dim']};")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(3)
        for widget in (name, model, facts, self.bar, self.load):
            layout.addWidget(widget)
        self.limit = QSpinBox()
        self.limit.setObjectName("coresLimit")
        self.limit.setRange(1, machine.cores)
        self.limit.setKeyboardTracking(False)
        self.limit.setToolTip(
            "How many cores the runs may take together"
            + (
                f". Usual: the {machine.fast_cores} fast ones; a run waits for its slowest "
                "process, and the efficiency cores are slow"
                if machine.fast_cores
                else ""
            )
        )
        self.limit.valueChanged.connect(self.coresChanged)
        row = QHBoxLayout()
        row.addWidget(QLabel("Cores for runs"))
        row.addStretch(1)
        row.addWidget(self.limit)
        layout.addLayout(row)

    def set_limit(self, cores: int) -> None:
        if self.limit.value() != cores and not self.limit.hasFocus():
            self.limit.blockSignals(True)
            self.limit.setValue(cores)
            self.limit.blockSignals(False)

    def update_load(self, runs: int, busy: int) -> None:
        self.bar.set_busy(busy)
        if runs:
            self.load.setText(
                f"{runs} run{'s' if runs != 1 else ''} · {busy} of {self.machine.cores} cores"
            )
        else:
            self.load.setText("idle")


# ======================================================================== the queue
class RunCard(QFrame):
    """A run in the queue: its name, solver and cores; progress and time left while it
    runs; why, when it went wrong."""

    clicked = Signal(str)
    menuRequested = Signal(str, QPoint)

    def __init__(self, job: Job, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.job_id = job.id
        self.setObjectName("runCard")
        self.setFrameShape(QFrame.StyledPanel)
        self.setCursor(Qt.PointingHandCursor)
        self.title = QLabel()
        self.title.setWordWrap(True)
        self.tags = QLabel()
        self.tags.setWordWrap(True)
        self.tags.setStyleSheet(f"color: {COLORS['dim']};")
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setStyleSheet(f"color: {COLORS['dim']};")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(2)
        for widget in (self.title, self.tags, self.bar, self.note):
            layout.addWidget(widget)
        self.waiting = False
        self._pressed: QPoint | None = None

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        self._pressed = event.position().toPoint() if event.button() == Qt.LeftButton else None
        self.clicked.emit(self.job_id)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        """A waiting card is dragged to its place in the order."""
        moved = event.position().toPoint()
        if (
            not self.waiting
            or self._pressed is None
            or (moved - self._pressed).manhattanLength() < QApplication.startDragDistance()
        ):
            return
        drag = QDrag(self)
        data = QMimeData()
        data.setData(CARD_MIME, self.job_id.encode())
        drag.setMimeData(data)
        drag.setPixmap(self.grab())
        drag.setHotSpot(self._pressed)
        self._pressed = None
        drag.exec(Qt.MoveAction)

    def contextMenuEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        self.menuRequested.emit(self.job_id, event.globalPos())

    def show_job(self, job: Job, progress, selected: bool) -> None:
        self.title.setText(f"<b>{html.escape(job.name)}</b>")
        parts = [job.solver or "REEF3D", f"{job.processes} core{'s' if job.processes > 1 else ''}"]
        if job.cells:
            parts.append(f"{job.cells:,} cells")
        self.tags.setText(" · ".join(parts))
        self.waiting = job.state == "waiting"
        running = job.state == "running"
        self.bar.setVisible(running)
        fraction = progress.fraction if progress is not None else None
        if running:
            self.bar.setValue(int(1000 * (fraction or 0.0)))
            note = []
            if progress is not None and progress.time is not None:
                end = f" / {progress.end:g}" if progress.end else ""
                note.append(f"t {progress.time:.3g}{end} s")
            if progress is not None and progress.eta is not None:
                note.append(f"{duration(progress.eta)} left")
            elif not note:
                stage = progress.stage if progress is not None else ""
                note.append("DIVEMesh makes the grid" if stage == "divemesh" else "starting")
            if job.stopping:
                note = ["stopping…"]
            self.note.setText(" · ".join(note))
        elif job.state == "done":
            took = job.ended - job.started if job.started and job.ended else 0.0
            self.note.setText(f"finished in {duration(took)}" if took else "finished")
        elif job.state in ("failed", "stopped"):
            self.note.setText(job.message or job.state)
        else:
            self.note.setText(job.message or "waiting")
        colour = STATE_COLOURS.get(job.state, COLORS["dim"])
        border = (
            COLORS["accent"]
            if selected
            else colour
            if job.state in ("failed",)
            else COLORS["border"]
        )
        width = 2 if selected else 1
        self.setStyleSheet(
            f"QFrame#runCard {{ background: {COLORS['base']}; border: {width}px solid {border};"
            " border-radius: 6px; }"
        )
        if job.state == "failed":
            self.note.setStyleSheet(f"color: {STATE_COLOURS['failed']};")
        else:
            self.note.setStyleSheet(f"color: {COLORS['dim']};")


class Lane(QFrame):
    """A column of the queue: its title with the count, the cards below. ``takes``:
    waiting cards can be dropped at another place in it (``dropped``: run, place)."""

    dropped = Signal(str, int)

    def __init__(self, title: str, takes: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(takes)
        self.setObjectName("runLane")
        self.title = title
        self.heading = QLabel()
        self.heading.setObjectName("laneHeading")
        # as high as a button, so that all lanes start level (Done has Clear)
        self.heading.setMinimumHeight(QPushButton("Clear").sizeHint().height())
        self.holder = QWidget()
        self.cards = QVBoxLayout(self.holder)
        self.cards.setContentsMargins(0, 0, 0, 0)
        self.cards.setSpacing(6)
        self.cards.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)  # the cards wrap
        scroll.setWidget(self.holder)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        self.top = QHBoxLayout()
        self.top.addWidget(self.heading, 1)
        layout.addLayout(self.top)
        layout.addWidget(scroll, 1)
        self.setStyleSheet(
            f"QFrame#runLane {{ background: {COLORS['panel']}; border-radius: 8px; }}"
        )
        self.set_count(0)

    def set_count(self, n: int) -> None:
        self.heading.setText(f"<b>{html.escape(self.title)}</b> · {n}")

    def place(self, card: RunCard, index: int) -> None:
        self.cards.insertWidget(index, card)

    def place_at(self, y: int) -> int:
        """The place in the order at a height of the lane (between which cards)."""
        place = 0
        for index in range(self.cards.count()):
            card = self.cards.itemAt(index).widget()
            if card is not None:
                middle = card.mapTo(self, QPoint(0, card.height() // 2)).y()
                place += y > middle
        return place

    def dragEnterEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if event.mimeData().hasFormat(CARD_MIME):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        job_id = bytes(event.mimeData().data(CARD_MIME)).decode()
        self.dropped.emit(job_id, self.place_at(event.position().toPoint().y()))
        event.acceptProposedAction()


# ======================================================================== the page
class RunPage(QWidget):
    """The Run mode (module doc). ``openRequested`` asks the window to open a case's
    results."""

    openRequested = Signal(str)
    message = Signal(str)

    def __init__(self, settings: QSettings, queue: RunQueue | None = None, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("runPage")
        # small, so that it does not widen the window's middle in the other modes (a
        # stacked page's minimum is the stack's: the wide set-up would get narrower)
        self.setMinimumSize(320, 240)
        self.settings = settings
        self.queue = queue if queue is not None else RunQueue.load(programs=programs_from(settings))
        self.follower = _Follower(self.queue)
        #: asks before something that cannot be undone: (text, the button's words)
        self.ask = self._ask
        self.selected = ""
        self._cards: dict[str, RunCard] = {}
        self._problem = ""
        self._log_of = ""  # the run whose output is shown
        self.open_cases = lambda: []  # the window gives the case folders it has open

        # ---- above
        self.add_button = QPushButton("Add case…")
        self.add_button.setToolTip("Add a case folder (control.txt, ctrl.txt) to the queue")
        self.add_button.clicked.connect(self._add_dialog)
        self.add_open_button = QPushButton("Add the open cases")
        self.add_open_button.setToolTip("Add the cases open in LAGOON that are not in the queue")
        self.add_open_button.clicked.connect(self.add_open)
        self.pause_button = QPushButton("Pause queue")
        self.pause_button.setCheckable(True)
        self.pause_button.setToolTip("Start no more runs (the running ones go on); again to go on")
        self.pause_button.toggled.connect(self._pause)
        self.programs_button = QPushButton("Programs…")
        self.programs_button.setToolTip("Where REEF3D, DIVEMesh and mpirun are")
        self.programs_button.clicked.connect(self.programs_dialog)
        top = QHBoxLayout()
        title = QLabel("<b>Run</b>")
        title.setStyleSheet("font-size: 15px;")
        top.addWidget(title)
        self.summary = QLabel()
        self.summary.setObjectName("runSummary")
        self.summary.setStyleSheet(f"color: {COLORS['dim']};")
        top.addWidget(self.summary, 1)
        for button in (
            self.add_button,
            self.add_open_button,
            self.pause_button,
            self.programs_button,
        ):
            top.addWidget(button)

        # ---- the machines
        self.machine_card = MachineCard(self.queue.machine)
        self.machine_card.set_limit(self.queue.cores)
        self.machine_card.coresChanged.connect(
            lambda n: self._change(lambda: self.queue.limit_cores(n))
        )
        machines = QFrame()
        machines.setObjectName("runMachines")
        left = QVBoxLayout(machines)
        left.addWidget(QLabel("<b>MACHINES</b>"))
        left.addWidget(self.machine_card)
        hint = QLabel("Other Macs come in a later version: runs here use this Mac.")
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {COLORS['dim']};")
        left.addWidget(hint)
        left.addStretch(1)
        machines.setMinimumWidth(200)
        machines.setMaximumWidth(280)

        # ---- the queue
        self.lanes = {column: Lane(column, takes=column == "Waiting") for column in COLUMNS}
        self.lanes["Waiting"].dropped.connect(self._dropped)
        self.clear_button = QPushButton("Clear")
        self.clear_button.setFlat(True)
        self.clear_button.setToolTip("The finished runs out of the queue; their folders stay")
        self.clear_button.clicked.connect(lambda: self._change(self.queue.clear_done))
        self.lanes["Done"].top.addWidget(self.clear_button)
        lanes = QWidget()
        lanes_layout = QHBoxLayout(lanes)
        lanes_layout.setContentsMargins(0, 0, 0, 0)
        for lane in self.lanes.values():
            lanes_layout.addWidget(lane, 1)
        self.empty = QLabel(
            "No runs yet. *Add case…* takes a case folder, *Add the open cases* the cases "
            "open in LAGOON; in the set-up, *Ready to run?* › *Run REEF3D* adds its case."
        )
        self.empty.setWordWrap(True)
        self.empty.setTextFormat(Qt.MarkdownText)
        self.empty.setStyleSheet(f"color: {COLORS['dim']};")
        middle = QWidget()
        middle_layout = QVBoxLayout(middle)
        middle_layout.setContentsMargins(0, 0, 0, 0)
        middle_layout.addWidget(QLabel("<b>QUEUE</b>"))
        self.notice = QLabel()
        self.notice.setObjectName("runNotice")
        self.notice.setWordWrap(True)
        self.notice.setStyleSheet("color: #c0392b;")
        self.notice.setVisible(False)
        middle_layout.addWidget(self.notice)
        middle_layout.addWidget(self.empty)
        middle_layout.addWidget(lanes, 1)

        # ---- the selected run
        self.detail_title = QLabel()
        self.detail_title.setObjectName("runTitle")
        self.detail_title.setWordWrap(True)
        self.detail_info = QLabel()
        self.detail_info.setWordWrap(True)
        self.detail_info.setStyleSheet(f"color: {COLORS['dim']};")
        self.detail_bar = QProgressBar()
        self.detail_bar.setRange(0, 1000)
        self.detail_bar.setTextVisible(False)
        self.detail_bar.setFixedHeight(8)
        self.detail_progress = QLabel()
        self.detail_progress.setObjectName("runProgress")
        self.detail_progress.setWordWrap(True)
        self.detail_warnings = QLabel()
        self.detail_warnings.setWordWrap(True)
        self.detail_warnings.setStyleSheet("color: #b8860b;")
        self.gauge_plot = Sparkline("wave gauge", "m")
        self.dt_plot = Sparkline("time step", "s")
        self.log = QPlainTextEdit()
        self.log.setObjectName("runLog")
        self.log.setReadOnly(True)
        mono = QFont("Menlo" if sys.platform == "darwin" else "monospace")
        mono.setStyleHint(QFont.Monospace)
        mono.setPointSizeF(max(self.font().pointSizeF() - 1.5, 8))
        self.log.setFont(mono)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(lambda: self._act("stop"))
        self.retry_button = QPushButton("Retry")
        self.retry_button.clicked.connect(lambda: self._act("retry"))
        self.remove_button = QPushButton("Remove")
        self.remove_button.setToolTip("Out of the queue; the case folder and its results stay")
        self.remove_button.clicked.connect(lambda: self._act("remove"))
        self.folder_button = QPushButton("Show folder")
        self.folder_button.clicked.connect(lambda: self._act("folder"))
        self.open_button = QPushButton("Open in Results")
        self.open_button.setDefault(True)
        self.open_button.clicked.connect(lambda: self._act("open"))
        buttons = QHBoxLayout()
        for button in (self.stop_button, self.retry_button, self.remove_button):
            buttons.addWidget(button)
        buttons.addStretch(1)
        buttons2 = QHBoxLayout()
        buttons2.addWidget(self.folder_button)
        buttons2.addStretch(1)
        buttons2.addWidget(self.open_button)
        detail = QFrame()
        detail.setObjectName("runDetail")
        right = QVBoxLayout(detail)
        right.addWidget(self.detail_title)
        right.addWidget(self.detail_info)
        right.addWidget(self.detail_bar)
        right.addWidget(self.detail_progress)
        right.addWidget(self.detail_warnings)
        right.addWidget(self.gauge_plot)
        right.addWidget(self.dt_plot)
        right.addWidget(self.log, 1)
        right.addLayout(buttons)
        right.addLayout(buttons2)
        detail.setMinimumWidth(280)
        self.detail = detail

        split = QSplitter(Qt.Horizontal)
        split.addWidget(machines)
        split.addWidget(middle)
        split.addWidget(detail)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 3)
        split.setStretchFactor(2, 2)
        split.setChildrenCollapsible(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.addLayout(top)
        layout.addWidget(split, 1)

        self.timer = QTimer(self)
        self.timer.setInterval(STEP_MS)
        self.timer.timeout.connect(self._tick)
        self.timer.start()
        self.poll = QTimer(self)
        self.poll.setInterval(POLL_MS)
        self.poll.timeout.connect(self._stepped)
        self.pause_button.blockSignals(True)
        self.pause_button.setChecked(self.queue.paused)
        self.pause_button.blockSignals(False)
        self.refresh()

    # --------------------------------------------------------------- the queue
    def add(self, folder: str | Path, ask: bool = True) -> Job | None:
        """A case folder into the queue (not twice while it waits or runs); one with
        results is asked about first, as the new run writes over them."""
        resolved = Path(folder).expanduser().resolve()
        known = self.queue.of_case(resolved)
        if known is not None and known.state in ("waiting", "running"):
            self.select(known.id)
            self.message.emit(f"{known.name} is in the queue already")
            return known
        if (
            ask
            and has_results(resolved)
            and not self.ask(
                f"{resolved.name} has results. Running it again writes over them.", "Run again"
            )
        ):
            return None
        try:
            job = self.queue.add(resolved)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Not added", str(error))
            return None
        self.select(job.id)
        self.step()
        return job

    def add_open(self) -> list[Job]:
        folders = [Path(f) for f in self.open_cases() if (Path(f) / "ctrl.txt").is_file()]
        busy = {j.case for j in self.queue.jobs if j.state in ("waiting", "running")}
        folders = [f for f in folders if str(f.expanduser().resolve()) not in busy]
        again = [f.name for f in folders if has_results(f)]
        if again and not self.ask(
            f"{', '.join(again)}: results are there. Running again writes over them.",
            "Run again",
        ):
            folders = [f for f in folders if f.name not in again]
        added = [job for f in folders if (job := self.add(f, ask=False)) is not None]
        if not added:
            self.message.emit("No open case with a ctrl.txt to add")
        return added

    def _add_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "A case folder to run", str(Path.home()))
        if folder:
            self.add(folder)

    def _ask(self, text: str, button: str) -> bool:
        box = QMessageBox(QMessageBox.Question, "Run", text, parent=self)
        yes = box.addButton(button, QMessageBox.AcceptRole)
        box.setDefaultButton(box.addButton(QMessageBox.Cancel))
        box.exec()
        return box.clickedButton() is yes

    def _change(self, change) -> bool:
        """A change of the queue, then the next step at once; a queue that cannot be
        written says so."""
        try:
            change()
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Run", str(error))
            self.refresh()
            return False
        self.step()
        return True

    def _pause(self, on: bool) -> None:
        self._change(lambda: self.queue.pause(on))

    def _dropped(self, job_id: str, place: int) -> None:
        waiting = self.queue.in_column("Waiting")
        job = self.queue.get(job_id)
        if job not in waiting:  # it has started meanwhile
            return
        place -= place > waiting.index(job)  # (it is taken out before it is put in)
        self._change(lambda: self.queue.move(job, place))

    def _tick(self) -> None:
        if not self.queue.idle:
            self.step()

    def step(self) -> None:
        """Follow the queue, in its thread: start what fits, see what ended."""
        self.follower.start()
        self.poll.start()
        if self.isVisible():
            self.refresh()

    def wait(self, timeout: float = 30.0) -> bool:
        """Until the step going on is through, and shown (closing the window; tests)."""
        start = time.monotonic()
        while self.follower.wait(max(0.0, timeout - (time.monotonic() - start))):
            self._stepped()
            if not self.follower.busy:
                return True
        return False

    def _stepped(self) -> None:
        if self.follower.busy:
            return
        self.poll.stop()
        if self.follower.asked_again:  # asked for just as the thread was ending
            self.step()
            return
        changed, problem = self.follower.take()
        ended = False
        for job in changed:
            if job.state == "done":
                self.message.emit(f"Run finished: {job.name}")
            elif job.state == "failed":
                self.message.emit(f"Run needs a look: {job.name}: {job.message}")
            ended |= job.state in ("done", "failed")
        if ended:  # (the Dock icon jumps when LAGOON is not in front)
            QApplication.alert(self.window())
        self._problem = problem
        if self.isVisible() or changed:
            self.refresh()

    # --------------------------------------------------------------- the view
    def refresh(self) -> None:
        jobs = self.queue.jobs
        self.empty.setVisible(not jobs)
        alive = {job.id for job in jobs}
        for job_id in list(self._cards):
            if job_id not in alive:
                card = self._cards.pop(job_id)
                card.setParent(None)
                card.deleteLater()
        if self.selected not in alive:
            self.selected = ""
        for column, lane in self.lanes.items():
            in_lane = [j for j in jobs if j.state in COLUMNS[column]]
            lane.set_count(len(in_lane))
            for index, job in enumerate(in_lane):
                card = self._cards.get(job.id)
                if card is None:
                    card = RunCard(job)
                    card.clicked.connect(self.select)
                    card.menuRequested.connect(self._menu)
                    self._cards[job.id] = card
                progress = self.queue.progress(job) if job.state == "running" else None
                card.show_job(job, progress, job.id == self.selected)
                if card.parent() is not lane.holder or lane.cards.indexOf(card) != index:
                    lane.place(card, index)
        running = [j for j in jobs if j.state == "running"]
        self.machine_card.update_load(len(running), self.queue.busy_cores())
        self.machine_card.set_limit(self.queue.cores)
        self.clear_button.setVisible(bool(self.queue.in_column("Done")))
        self.pause_button.blockSignals(True)  # (another window may have paused it)
        self.pause_button.setChecked(self.queue.paused)
        self.pause_button.blockSignals(False)
        self.pause_button.setText("Resume queue" if self.queue.paused else "Pause queue")
        notice = self._problem or (self.queue.blocked if self.queue.in_column("Waiting") else "")
        self.notice.setText(notice)
        self.notice.setVisible(bool(notice))
        counts = {c: len(self.queue.in_column(c)) for c in COLUMNS}
        self.summary.setText(
            "  ·  ".join(f"{n} {c.lower()}" for c, n in counts.items() if n)
            + ("  ·  paused" if self.queue.paused else "")
        )
        self._show_detail()

    def select(self, job_id: str) -> None:
        self.selected = job_id
        self.refresh()

    def _show_detail(self) -> None:
        job = self.queue.get(self.selected) if self.selected else None
        self.detail.setEnabled(job is not None)
        if job is None:
            self.detail_title.setText("<b>No run selected</b>")
            self.detail_info.setText("Click a run in the queue.")
            for widget in (self.detail_bar, self.detail_progress, self.detail_warnings):
                widget.setVisible(False)
            self.dt_plot.set_data(None, None)
            self.gauge_plot.setVisible(False)
            self.log.setPlainText("")
            for button in (self.stop_button, self.retry_button, self.remove_button):
                button.setEnabled(False)
            return
        self.detail_title.setText(f"<b>{html.escape(job.name)}</b> · {html.escape(job.machine)}")
        info = [
            job.solver or "REEF3D",
            f"{job.processes} process{'es' if job.processes > 1 else ''}",
        ]
        if job.cells:
            info.append(f"{job.cells:,} cells")
        info.append(job.case)
        self.detail_info.setText(" · ".join(html.escape(p) for p in info))
        progress = self.queue.progress(job) if job.started else None
        fraction = progress.fraction if progress is not None else None
        self.detail_bar.setVisible(fraction is not None)
        self.detail_bar.setValue(int(1000 * (fraction or 0.0)))
        text = {
            "waiting": "Waiting: " + (job.message or "for free cores"),
            "running": "Stopping…" if job.stopping else "Running",
            "done": "Finished",
            "failed": "Needs a look: " + (job.message or "failed"),
            "stopped": "Stopped",
        }[job.state]
        if progress is not None and progress.time is not None:
            end = f" of {progress.end:g}" if progress.end else ""
            text += f" · t {progress.time:.4g}{end} s"
        if progress is not None and progress.eta is not None and job.state == "running":
            text += f" · {duration(progress.eta)} left"
        if job.state == "done" and job.started and job.ended:
            text += f" in {duration(job.ended - job.started)}"
        self.detail_progress.setVisible(True)
        self.detail_progress.setText(text)
        self.detail_progress.setStyleSheet(
            f"color: {STATE_COLOURS.get(job.state, COLORS['text'])};"
        )
        warnings = progress.warnings if progress is not None else []
        self.detail_warnings.setVisible(bool(warnings))
        self.detail_warnings.setText("\n".join(warnings[:4]))
        status = self.queue.status(job) if job.started else None
        history = status.history if status is not None else {}
        self.dt_plot.set_data(history.get("iteration"), history.get("dt"))
        self.dt_plot.setVisible(bool(history))
        gauge = self.queue.gauge(job) if job.started else None
        self.gauge_plot.setVisible(gauge is not None)
        if gauge is not None:
            self.gauge_plot.title = gauge[0]
            self.gauge_plot.set_data(gauge[1], gauge[2])
        self._show_log(job)
        self.stop_button.setEnabled(job.state == "running" and not job.stopping)
        self.remove_button.setEnabled(job.state != "running")
        self.retry_button.setEnabled(job.state in ("failed", "stopped", "done"))
        self.retry_button.setText("Run again" if job.state == "done" else "Retry")
        self.open_button.setEnabled(job.state != "waiting")

    def _show_log(self, job: Job) -> None:
        """The end of the output: followed, unless the reader has scrolled up in it."""
        tail = self.queue.log_tail(job, 200)
        if tail == self.log.toPlainText():
            return
        bar = self.log.verticalScrollBar()
        reading = job.id == self._log_of and bar.value() < bar.maximum() - 2
        if reading or self.log.textCursor().hasSelection() and job.id == self._log_of:
            return
        self._log_of = job.id
        self.log.setPlainText(tail)
        bar.setValue(bar.maximum())

    def _menu(self, job_id: str, where: QPoint) -> None:
        self.select(job_id)
        menu = self.card_menu(job_id)
        menu.exec(where)
        menu.deleteLater()

    def card_menu(self, job_id: str) -> QMenu:
        """A card's right-click menu."""
        job = self.queue.get(job_id)
        menu = QMenu(self)
        if job is None:
            return menu
        if job.state == "waiting":
            waiting = self.queue.in_column("Waiting")
            place = waiting.index(job)
            for text, to, there in (
                ("Run next", 0, place > 0),
                ("Move up", place - 1, place > 0),
                ("Move down", place + 1, place < len(waiting) - 1),
            ):
                action = menu.addAction(text)
                action.setEnabled(there)
                action.triggered.connect(
                    lambda _c=False, to=to: self._change(lambda: self.queue.move(job, to))
                )
            menu.addSeparator()
        for button, what in (
            (self.stop_button, "stop"),
            (self.retry_button, "retry"),
            (self.remove_button, "remove"),
            (self.folder_button, "folder"),
            (self.open_button, "open"),
        ):
            action = menu.addAction(button.text())
            action.setEnabled(button.isEnabled())
            action.triggered.connect(lambda _c=False, what=what: self._act(what))
        return menu

    def _act(self, what: str) -> None:
        job = self.queue.get(self.selected)
        if job is None:
            return
        if what == "stop":
            going = time.time() - job.started
            if going < ASK_AFTER or self.ask(
                f"{job.name} has run for {duration(going)}. Stop it? What it has written "
                "stays; running it again starts from the beginning.",
                "Stop the run",
            ):
                self._change(lambda: self.queue.stop(job))
        elif what == "retry":
            if job.state != "done" or self.ask(
                f"{job.name} has finished. Running it again writes over its results.",
                "Run again",
            ):
                self._change(lambda: self.queue.retry(job))
        elif what == "remove":
            self._change(lambda: self.queue.remove(job))
        elif what == "folder":
            _show_folder(job.folder)
        elif what == "open":
            self.openRequested.emit(job.case)
        self.refresh()

    # --------------------------------------------------------------- programs
    def programs_dialog(self) -> bool:
        dialog = ProgramsDialog(self.settings, self)
        if dialog.exec() != QDialog.Accepted:
            return False
        self.queue.programs = programs_from(self.settings)
        self.step()
        return True


class ProgramsDialog(QDialog):
    """Where REEF3D, DIVEMesh and mpirun are: found, or chosen (kept in the settings)."""

    def __init__(self, settings: QSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Programs for the runs")
        self.settings = settings
        found = programs_from(settings)
        self.edits: dict[str, QLineEdit] = {}
        form = QFormLayout()
        for key, label in (("reef3d", "REEF3D"), ("divemesh", "DIVEMesh"), ("mpirun", "mpirun")):
            edit = QLineEdit(str(getattr(found, key) or ""))
            edit.setPlaceholderText("not found: choose it")
            edit.setMinimumWidth(380)
            browse = QPushButton("Choose…")
            browse.clicked.connect(lambda _c=False, e=edit, t=label: self._choose(e, t))
            row = QHBoxLayout()
            row.addWidget(edit, 1)
            row.addWidget(browse)
            form.addRow(label, row)
            self.edits[key] = edit
        note = QLabel(
            "mpirun runs REEF3D on several processes (M 10 in ctrl.txt); on a Mac it comes "
            "with Open MPI (brew install open-mpi)."
        )
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {COLORS['dim']};")
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._keep)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(note)
        layout.addWidget(buttons)

    def _choose(self, edit: QLineEdit, title: str) -> None:
        path, _ = QFileDialog.getOpenFileName(self, f"Where is {title}?", str(Path.home()))
        if path:
            edit.setText(path)

    def _keep(self) -> None:
        for key, edit in self.edits.items():
            self.settings.setValue(SETTINGS[key], edit.text().strip())
        self.accept()


def _show_folder(folder: Path) -> None:
    if sys.platform == "darwin":
        command = ["open", str(folder)]
    elif sys.platform.startswith("win"):
        command = ["explorer", str(folder)]
    else:
        command = ["xdg-open", str(folder)]
    try:
        subprocess.Popen(command)
    except OSError:
        pass


__all__ = ["RunPage", "ProgramsDialog"]
