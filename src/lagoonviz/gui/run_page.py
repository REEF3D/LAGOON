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
card has its actions. *New campaign…* makes many runs from a case and a table of
parameters (``gui.campaign_dialog``); on the left each campaign with how far it is, a
click shows its runs only, and *Results* what came out of them
(``gui.campaign_results``).

*Post-processing…* says what is made of a run when it is done: wave spectra,
reflection, spurious waves, pictures at given times (``lagoonviz.core.nwt``); *Post-
process* does it for the selected run, *Add results…* takes cases that ran elsewhere.
*Wave tanks* and *Discharge and flood* show a row of its numbers per run
(``gui.post_results``).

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
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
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
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.goal import progress_text
from lagoonviz.core.goal import write as write_goal
from lagoonviz.core.nwt import POST_FOLDER
from lagoonviz.core.run_monitor import duration
from lagoonviz.core.runs import (
    COLUMNS,
    Job,
    RunQueue,
    find_programs,
    has_results,
    run_folder_of,
)
from lagoonviz.core.validation import is_suite, make_suite
from lagoonviz.gui.campaign_results import ResultsView
from lagoonviz.gui.panels.run_monitor import Sparkline
from lagoonviz.gui.post_results import FloodResults, PostResults
from lagoonviz.gui.schedule_dialog import ScheduleDialog, WhenDialog, when_words
from lagoonviz.gui.theme import COLORS
from lagoonviz.gui.validation import ValidationDialog, ValidationView

log = logging.getLogger(__name__)

#: settings: where validations go, and the folder of the user's own cases
VALIDATIONS, OWN_CASES = "run/validations", "run/validation_cases"
#: how often the queue is followed, and how often its thread is asked whether it is
#: through [ms]
STEP_MS, POLL_MS = 2000, 60
#: a run going on for longer than this is not stopped without asking [s]
ASK_AFTER = 120.0
#: a column shows at most this many cards (a campaign may have hundreds of runs)
MOST_CARDS = 150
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
        self._posted: list[Job] = []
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
                self._posted += self.queue.posted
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

    def take(self) -> tuple[list[Job], list[Job], str]:
        """(jobs whose state changed since last asked, those whose post-processing ended,
        what went wrong)."""
        changed, self._changed = self._changed, []
        posted, self._posted = self._posted, []
        return changed, posted, self._problem


def programs_from(settings: QSettings):
    return find_programs(
        **{k: str(settings.value(v, "") or "") or None for k, v in SETTINGS.items()}
    )


def _bar(height: int) -> QProgressBar:
    """A thin progress bar in the accent colour (the theme's selection is too pale)."""
    bar = QProgressBar()
    bar.setRange(0, 1000)
    bar.setTextVisible(False)
    bar.setFixedHeight(height)
    round_ = f"border: none; border-radius: {height // 2}px;"
    bar.setStyleSheet(
        f"QProgressBar {{ background: {COLORS['border']}; {round_} }}"
        f"QProgressBar::chunk {{ background: {COLORS['accent']}; {round_} }}"
    )
    return bar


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
        #: which REEF3D the runs take
        self.program = QLabel()
        self.program.setObjectName("runProgram")
        self.program.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(QLabel("Cores for runs"))
        row.addStretch(1)
        row.addWidget(self.limit)
        layout.addLayout(row)
        layout.addWidget(self.program)

    def show_program(self, age) -> None:
        """When the REEF3D in use was built, and whether a newer one, or newer source, is
        there (:class:`lagoonviz.core.builds.Age`; None: no REEF3D)."""
        self.program.setVisible(age is not None)
        if age is None:
            return
        self.program.setText(age.text() or f"REEF3D of {age.when}")
        self.program.setToolTip(str(age.program))
        self.program.setStyleSheet(f"color: {'#b8860b' if age.behind else COLORS['dim']};")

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
        self.bar = _bar(6)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setStyleSheet(f"color: {COLORS['dim']};")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(2)
        for widget in (self.title, self.tags, self.bar, self.note):
            layout.addWidget(widget)
        self.waiting = False
        self._shown: tuple | None = None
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

    def show_job(
        self, job: Job, progress, selected: bool, campaign: bool = True, held: bool = False
    ) -> None:
        """``campaign``: say which campaign the run is of; ``held``: that one is held."""
        shown = (
            *(job.name, job.solver, job.processes, job.cells, job.state, job.message),
            *(job.started, job.ended, job.stopping, selected, campaign, held),
            *(job.not_before, job.not_before > time.time()),
            *((progress.fraction, progress.time, progress.stage) if progress else ()),
        )
        if shown == self._shown:  # (drawing hundreds of cards again takes time)
            return
        self._shown = shown
        # (a long name of a campaign's run may break after each _)
        self.title.setText(f"<b>{html.escape(job.name).replace('_', '_&#8203;')}</b>")
        parts = [job.solver or "REEF3D", f"{job.processes} core{'s' if job.processes > 1 else ''}"]
        if job.cells:
            parts.append(f"{job.cells:,} cells")
        if campaign and job.campaign:
            parts.append(Path(job.campaign).name)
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
                note = [job.message or "stopping…"]
            self.note.setText(" · ".join(note))
        elif job.state == "done":
            took = job.ended - job.started if job.started and job.ended else 0.0
            self.note.setText(
                ("settled after " if job.settled else "finished in ") + duration(took)
                if took
                else "finished"
            )
        elif job.state in ("failed", "stopped"):
            self.note.setText(job.message or job.state)
        else:
            later = (
                f"not before {when_words(job.not_before)}" if job.not_before > time.time() else ""
            )
            self.note.setText(
                "its campaign is paused" if held else later or job.message or "waiting"
            )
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
        self.more = QLabel()
        self.more.setStyleSheet(f"color: {COLORS['dim']};")
        self.more.setVisible(False)
        self.cards.addWidget(self.more)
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
            if isinstance(card, RunCard):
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


class CampaignCard(QFrame):
    """A campaign: its name and how far it is. A click shows its runs only."""

    clicked = Signal(str)
    menuRequested = Signal(str, QPoint)
    pauseRequested = Signal(str)

    def __init__(self, folder: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.folder = folder
        self.setObjectName("campaignCard")
        self.setFrameShape(QFrame.StyledPanel)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(f"{folder}\nClick: show its runs only. Right click: its actions")
        title = QLabel(f"<b>{html.escape(Path(folder).name)}</b>")
        title.setWordWrap(True)
        self.bar = _bar(6)
        self.note = QLabel()
        self.note.setObjectName("campaignNote")
        self.note.setWordWrap(True)
        self.note.setStyleSheet(f"color: {COLORS['dim']};")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(2)
        self.pause = QPushButton("Pause")
        self.pause.setObjectName("campaignPause")
        self.pause.clicked.connect(lambda: self.pauseRequested.emit(self.folder))
        top = QHBoxLayout()
        top.addWidget(title, 1)
        top.addWidget(self.pause)
        layout.addLayout(top)
        for widget in (self.bar, self.note):
            layout.addWidget(widget)

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.folder)

    def contextMenuEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        self.menuRequested.emit(self.folder, event.globalPos())

    def show_runs(
        self, jobs: list[Job], cores: int, selected: bool, held: str = "", by: str = ""
    ) -> None:
        """``held``: why none of its runs is started ("": they are); ``by``: the other
        program that alone lets it go on."""
        done = [j for j in jobs if j.state == "done"]
        running = [j for j in jobs if j.state == "running"]
        look = sum(j.state in ("failed", "stopped") for j in jobs)
        going = sum(j.progress or 0.0 for j in running)
        self.bar.setValue(int(1000 * (len(done) + look + going) / max(len(jobs), 1)))
        note = [f"{len(done)} of {len(jobs)} done"]
        if running:
            note.append(f"{len(running)} running")
        if look:
            note.append(f"{look} need{'s' if look == 1 else ''} a look")
        left = sum(j.state == "waiting" for j in jobs) + len(running) - going
        if done and left > 0:  # as long as the finished ones took, on the cores there are
            work = [(j.ended - j.started) * j.processes for j in done]
            note.append(f"roughly {duration(left * sum(work) / len(work) / cores)} left")
        text = html.escape(" · ".join(note))
        if held:
            colour = COLORS["dim"] if held in ("paused", "opened") else STATE_COLOURS["failed"]
            why = "paused" if held in ("paused", "opened") else f"held: {held}"
            why = f"held by {by}: {held}" if by else why
            text += f"<br><span style='color:{colour}'>{html.escape(why)}</span>"
        self.note.setText(text)
        self.pause.setText("Go on" if held else "Pause")
        self.pause.setVisible(bool(held) or any(j.state == "waiting" for j in jobs))
        self.pause.setEnabled(not by)
        self.pause.setToolTip(
            f"{by} holds it: it goes on from there"
            if by
            else "Start its waiting runs"
            if held
            else "Start no more of its runs (the running ones go on)"
        )
        border = COLORS["accent"] if selected else COLORS["border"]
        self.setStyleSheet(
            f"QFrame#campaignCard {{ background: {COLORS['base']}; "
            f"border: {2 if selected else 1}px solid {border}; border-radius: 6px; }}"
        )


# ======================================================================== the page
class RunPage(QWidget):
    """The Run mode (module doc). ``openRequested`` asks the window to open a case's
    results."""

    openRequested = Signal(str)
    reportRequested = Signal(str)  # a case folder: its report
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
        #: the open cases with unsaved edits (names); ``save_open(True)`` saves them
        self.save_open = lambda save=False: []
        self._campaign_cards: dict[str, CampaignCard] = {}
        self.campaign = ""  # the one whose runs are shown ("": all runs)

        # ---- above
        self.add_button = QPushButton("Add case…")
        self.add_button.setToolTip("Add a case folder (control.txt, ctrl.txt) to the queue")
        self.add_button.clicked.connect(self._add_dialog)
        self.add_open_button = QPushButton("Add the open cases")
        self.add_open_button.setToolTip("Add the cases open in LAGOON that are not in the queue")
        self.add_open_button.clicked.connect(self.add_open)
        self.campaign_button = QPushButton("New campaign…")
        self.campaign_button.setToolTip("Many runs from one case and a table of parameters")
        self.campaign_button.clicked.connect(lambda: self.new_campaign())
        self.schedule_button = QPushButton("Schedule…")
        self.schedule_button.setToolTip("Start runs at a set time, or only at night")
        self.schedule_button.clicked.connect(self.schedule_dialog)
        self.validation_button = QPushButton("Validation…")
        self.validation_button.setToolTip(
            "Cases with a known answer, run and held against theory and measurements"
        )
        self.validation_button.clicked.connect(lambda: self.new_validation())
        self.pause_button = QPushButton("Pause queue")
        self.pause_button.setCheckable(True)
        self.pause_button.setToolTip("Start no more runs (the running ones go on); again to go on")
        self.pause_button.toggled.connect(self._pause)
        self.add_results_button = QPushButton("Add results…")
        self.add_results_button.setToolTip(
            "Cases that have run already, here or on another computer: a case folder or a "
            "folder of them, to post-process and compare (they are not run)"
        )
        self.add_results_button.clicked.connect(self._add_results_dialog)
        self.open_campaign_button = QPushButton("Open a campaign…")
        self.open_campaign_button.setToolTip(
            "A campaign's folder (also a validation's, or runs another program made) into "
            "the queue, with the runs it still lacks"
        )
        self.open_campaign_button.clicked.connect(self._open_campaign)
        self.post_settings_button = QPushButton("Post-processing…")
        self.post_settings_button.setToolTip(
            "What is made of a run when it is done: wave spectra, reflection, spurious waves, "
            "discharge, flooded land, GIS maps, pictures at given times"
        )
        self.post_settings_button.clicked.connect(self.post_dialog)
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
            self.schedule_button,
            self.pause_button,
            self.post_settings_button,
            self.programs_button,
        ):
            top.addWidget(button)
        adding = QHBoxLayout()
        for button in (
            self.add_button,
            self.add_open_button,
            self.add_results_button,
            self.campaign_button,
            self.open_campaign_button,
            self.validation_button,
        ):
            adding.addWidget(button)
        adding.addStretch(1)

        # ---- the machines
        self.machine_card = MachineCard(self.queue.machine)
        self.machine_card.set_limit(self.queue.cores)
        self.machine_card.coresChanged.connect(
            lambda n: self._change(lambda: self.queue.limit_cores(n))
        )
        machines = QFrame()
        machines.setObjectName("runMachines")
        left = QVBoxLayout(machines)
        left.addWidget(QLabel("<b>MACHINE</b>"))
        left.addWidget(self.machine_card)
        # the campaigns: only there when there is one
        self.sets_box = QWidget()
        sets = QVBoxLayout(self.sets_box)
        sets.setContentsMargins(0, 10, 0, 0)
        sets.addWidget(QLabel("<b>CAMPAIGNS</b>"))
        self.campaigns_holder = QWidget()
        self.campaigns_list = QVBoxLayout(self.campaigns_holder)
        self.campaigns_list.setContentsMargins(0, 0, 0, 0)
        self.campaigns_list.addStretch(1)
        campaigns = QScrollArea()
        campaigns.setWidgetResizable(True)
        campaigns.setFrameShape(QFrame.NoFrame)
        campaigns.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        campaigns.setWidget(self.campaigns_holder)
        sets.addWidget(campaigns, 1)
        left.addWidget(self.sets_box, 1)
        left.addStretch(0)  # (without campaigns, the machine stays at the top)
        # (as wide as what is in it needs, which a fixed width overruled)
        need = machines.layout().minimumSize().width()
        machines.setMinimumWidth(max(225, need))
        machines.setMaximumWidth(max(280, need))
        self.sets_box.hide()

        # ---- the queue
        self.lanes = {column: Lane(column, takes=column == "Waiting") for column in COLUMNS}
        self.lanes["Waiting"].dropped.connect(self._dropped)
        self.clear_button = QPushButton("Clear")
        self.clear_button.setFlat(True)
        self.clear_button.setToolTip(
            "The finished runs shown out of the queue; their folders stay. A campaign that "
            "goes on keeps its finished ones"
        )
        self.clear_button.clicked.connect(
            lambda: self._change(lambda: self.queue.clear_done(self.campaign))
        )
        self.lanes["Done"].top.addWidget(self.clear_button)
        lanes = QWidget()
        lanes_layout = QHBoxLayout(lanes)
        lanes_layout.setContentsMargins(0, 0, 0, 0)
        for lane in self.lanes.values():
            lanes_layout.addWidget(lane, 1)
        self.empty = QLabel(
            "No runs yet. *Add case…* takes a case folder, *Add the open cases* the cases "
            "open in LAGOON, *New campaign…* makes many runs from one case; in the set-up, "
            "*Ready to run?* › *Run REEF3D* adds its case."
        )
        self.empty.setWordWrap(True)
        self.empty.setTextFormat(Qt.MarkdownText)
        self.empty.setStyleSheet(f"color: {COLORS['dim']};")
        middle = QWidget()
        middle_layout = QVBoxLayout(middle)
        middle_layout.setContentsMargins(0, 0, 0, 0)
        self.queue_title = QLabel("<b>QUEUE</b>")
        self.queue_title.setObjectName("queueTitle")
        self.all_button = QPushButton("Show all runs")
        self.all_button.setFlat(True)
        self.all_button.clicked.connect(lambda: self.show_campaign(""))
        heading = QHBoxLayout()
        heading.addWidget(self.queue_title)
        heading.addWidget(self.all_button)
        heading.addStretch(1)
        # a campaign's runs in their columns, or its results
        self.runs_button, self.results_button = QPushButton("Runs"), QPushButton("Results")
        self.results_button.setObjectName("campaignResults")
        self.results_button.setToolTip("A row per run with its numbers, and a plot of them")
        for button, results in ((self.runs_button, False), (self.results_button, True)):
            button.setCheckable(True)
            button.clicked.connect(lambda _c=False, on=results: self.show_results(on))
            heading.addWidget(button)
        self.tanks_button = QPushButton("Wave tanks")
        self.tanks_button.setObjectName("waveTanks")
        self.tanks_button.setToolTip(
            "A row per post-processed run: incident height, reflection, spurious waves"
        )
        self.tanks_button.setCheckable(True)
        self.tanks_button.clicked.connect(lambda _c=False: self.show_tanks())
        heading.addWidget(self.tanks_button)
        self.floods_button = QPushButton("Discharge and flood")
        self.floods_button.setObjectName("floodTable")
        self.floods_button.setToolTip(
            "A row per post-processed run: highest discharge and volume through each line, "
            "water balance, flooded land"
        )
        self.floods_button.setCheckable(True)
        self.floods_button.clicked.connect(lambda _c=False: self.show_floods())
        heading.addWidget(self.floods_button)
        middle_layout.addLayout(heading)
        self.notice = QLabel()
        self.notice.setObjectName("runNotice")
        self.notice.setWordWrap(True)
        self.notice.setStyleSheet("color: #c0392b;")
        self.notice.setVisible(False)
        middle_layout.addWidget(self.notice)
        middle_layout.addWidget(self.empty)
        self.results_view = ResultsView()
        self.results_view.runChosen.connect(self._result_chosen)
        self.results_view.openRequested.connect(self.openRequested)
        self.middle = QStackedWidget()
        self.middle.addWidget(lanes)
        self.middle.addWidget(self.results_view)
        self.validation_view = ValidationView()
        self.validation_view.own = str(self.settings.value(OWN_CASES, "") or "")
        self.validation_view.runChosen.connect(self._result_chosen)
        self.validation_view.openRequested.connect(self.openRequested)
        self.validation_view.againRequested.connect(self._validate_again)
        self.middle.addWidget(self.validation_view)
        self.tanks, self.floods = PostResults(), FloodResults()
        for table in (self.tanks, self.floods):
            table.chosen.connect(self.select)
            table.opened.connect(self._open_job)
            self.middle.addWidget(table)
        self._tanks_of: list | None = None  # the runs in the table, and when they were made
        middle_layout.addWidget(self.middle, 1)

        # ---- the selected run
        self.detail_title = QLabel()
        self.detail_title.setObjectName("runTitle")
        self.detail_title.setWordWrap(True)
        self.detail_info = QLabel()
        self.detail_info.setWordWrap(True)
        self.detail_info.setStyleSheet(f"color: {COLORS['dim']};")
        self.detail_bar = _bar(8)
        self.detail_progress = QLabel()
        self.detail_progress.setObjectName("runProgress")
        self.detail_progress.setWordWrap(True)
        self.detail_warnings = QLabel()
        self.detail_warnings.setWordWrap(True)
        self.detail_warnings.setStyleSheet("color: #b8860b;")
        self.detail_post = QLabel()
        self.detail_post.setObjectName("runPost")
        self.detail_post.setWordWrap(True)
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
        self.go_on_button = QPushButton("Go on…")
        self.go_on_button.setToolTip(
            "The run goes on from where it ended, to a later time (from REEF3D's checkpoint)"
        )
        self.go_on_button.clicked.connect(lambda: self._act("go on"))
        self.remove_button = QPushButton("Remove")
        self.remove_button.setToolTip("Out of the queue; the case folder and its results stay")
        self.remove_button.clicked.connect(lambda: self._act("remove"))
        self.folder_button = QPushButton("Show folder")
        self.folder_button.clicked.connect(lambda: self._act("folder"))
        self.report_button = QPushButton("Report…")
        self.report_button.setToolTip("The case as a Word or PDF file, with its main results")
        self.report_button.clicked.connect(lambda: self._act("report"))
        self.open_button = QPushButton("Open in Results")
        self.open_button.setDefault(True)
        self.open_button.clicked.connect(lambda: self._act("open"))
        self.post_button = QPushButton("Post-process")
        self.post_button.setToolTip(
            "Wave spectra, reflection, discharge, flooded land and pictures, now"
        )
        self.post_button.clicked.connect(lambda: self._act("post"))
        self.show_post_button = QPushButton("Show figures")
        self.show_post_button.setToolTip("The folder of the figures, pictures and numbers")
        self.show_post_button.clicked.connect(lambda: self._act("show post"))
        buttons = QGridLayout()  # (the results first, then the run, then what is made of it)
        for k, button in enumerate(
            (
                self.open_button, self.report_button, self.folder_button,
                self.stop_button, self.go_on_button, self.retry_button,
                self.post_button, self.show_post_button, self.remove_button,
            )
        ):  # fmt: skip
            buttons.addWidget(button, k // 3, k % 3)
        detail = QFrame()
        detail.setObjectName("runDetail")
        right = QVBoxLayout(detail)
        right.addWidget(self.detail_title)
        right.addWidget(self.detail_info)
        right.addWidget(self.detail_bar)
        right.addWidget(self.detail_progress)
        right.addWidget(self.detail_warnings)
        right.addWidget(self.detail_post)
        right.addWidget(self.gauge_plot)
        right.addWidget(self.dt_plot)
        right.addWidget(self.log, 1)
        right.addLayout(buttons)
        detail.setMinimumWidth(max(365, right.minimumSize().width()))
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
        layout.addLayout(adding)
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
        # (the cards of a long queue are made when the page is first shown, not at the start)
        self._to_fill = len(self.queue.jobs) > 20
        if not self._to_fill:
            self.refresh()

    def showEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        super().showEvent(event)
        self.look_for_programs()
        if self._to_fill:
            self.refresh()

    def look_for_programs(self) -> None:
        """The programs found anew (REEF3D may have been built again meanwhile), and how old
        the REEF3D in use is."""
        from lagoonviz.core.builds import age_of

        self.queue.programs = programs_from(self.settings)
        self.machine_card.show_program(age_of(self.queue.programs.reef3d))

    # --------------------------------------------------------------- the queue
    def add(self, folder: str | Path, ask: bool = True) -> Job | None:
        """A case folder into the queue (not twice while it waits or runs); one with
        results is asked about first, as the new run writes over them."""
        resolved = run_folder_of(folder)  # (a model of a coupled run: the whole run)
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
        folders = [run_folder_of(f) for f in self.open_cases() if (Path(f) / "ctrl.txt").is_file()]
        busy = {j.case for j in self.queue.jobs if j.state in ("waiting", "running")}
        folders = [f for f in dict.fromkeys(folders) if str(f) not in busy]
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

    def add_results(self, folder: str | Path) -> list[Job]:
        """A case that has run already, or every such case in a folder, into the queue as
        done and in line for the post-processing."""
        from lagoonviz.render.post import case_folders

        added: list[Job] = []
        left: list[str] = []

        def change() -> None:
            with self.queue.together():
                for case in case_folders([folder]):
                    try:
                        added.append(self.queue.add_finished(case))
                    except (OSError, ValueError) as error:
                        left.append(str(error))
                self.queue.post_process(*(j for j in added if j.post != "done"))

        if not self._change(change):
            return []
        if added:
            self.select(added[0].id)
            text = f"{len(added)} run{'s' if len(added) > 1 else ''} with results"
            self.message.emit(text + (f"; left out: {'; '.join(left[:3])}" if left else ""))
        else:
            self.message.emit(left[0] if left else f"No case (a ctrl.txt) in {folder}")
        return added

    def _add_results_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "A case that has run, or a folder of them", str(Path.home())
        )
        if folder:
            self.add_results(folder)

    # --------------------------------------------------------------- campaigns
    def new_campaign(self, case: str | Path | None = None, grids: bool = False):
        """The dialog of a new campaign, then its runs made and queued; ``grids``: with
        the table of a grid study."""
        from lagoonviz.gui.campaign_dialog import CampaignDialog

        unsaved = self.save_open()
        if unsaved and self.ask(
            f"{', '.join(unsaved)}: edited and not saved. A campaign starts from the files.",
            "Save",
        ):
            self.save_open(True)
        if case and run_folder_of(case) != Path(case).expanduser().resolve():
            QMessageBox.information(
                self,
                "New campaign",
                f"{Path(case).name} is a model of a coupled run: campaigns are of single cases.",
            )
            return
        cases = [str(case)] if case else []
        cases += self.open_cases()
        cases += [j.case for j in self.queue.jobs if not j.campaign]
        cases = [str(Path(c).expanduser().resolve()) for c in dict.fromkeys(cases)]
        cases = [
            c
            for c in dict.fromkeys(cases)
            if (Path(c) / "ctrl.txt").is_file() and str(run_folder_of(c)) == c
        ]
        dialog = CampaignDialog(cases, self.queue.cores, self, self._most())
        if grids:
            dialog.grid_study()
        self._campaign_dialog(dialog)

    def _most(self) -> int:
        return self.queue.machine.cores

    def _campaign_dialog(self, dialog) -> None:
        if dialog.exec() == QDialog.Accepted:
            self.create_campaign(dialog.campaign, dialog.goal)
        dialog.deleteLater()

    # --------------------------------------------------------------- validation
    def new_validation(self, chosen: list[tuple[str, str]] | None = None) -> None:
        """The dialog of the validation library, then its cases made and queued;
        ``chosen``: (case, solver) ticked at the start."""
        place = str(self.settings.value(VALIDATIONS, "") or Path.home() / "LAGOON validation")
        own = str(self.settings.value(OWN_CASES, "") or "")
        dialog = ValidationDialog(place, own, self.queue.cores, self, chosen)
        if dialog.exec() == QDialog.Accepted:
            self.settings.setValue(VALIDATIONS, dialog.folder.text())
            self.settings.setValue(OWN_CASES, dialog.own)
            self.validation_view.own = dialog.own
            self.create_validation(
                dialog.folder.text(),
                dialog.name.text().strip(),
                dialog.chosen(),
                dialog.processes.value(),
            )
        dialog.deleteLater()

    def create_validation(self, parent, name: str, chosen, processes: int = 1) -> bool:
        """Make a validation's runs and queue them; False (said) when it cannot be."""
        try:
            Path(parent).expanduser().mkdir(parents=True, exist_ok=True)
            folder, runs = make_suite(parent, name, chosen, processes)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "The validation was not made", str(error))
            return False
        self._change(lambda: self.queue.add_many(runs, folder))
        self.show_campaign(str(folder.resolve()))
        self.message.emit(f"{name}: {len(runs)} runs in the queue")
        self.step()
        return True

    def _validate_again(self, folder: str) -> None:
        cases = [(c.key, c.solver) for c in self.validation_view.checked]
        self.settings.setValue(VALIDATIONS, str(Path(folder).parent))
        self.new_validation(cases)

    def add_runs(self, folder: str) -> None:
        """The dialog that adds runs to a campaign that is there."""
        from lagoonviz.core.campaigns import Campaign
        from lagoonviz.gui.campaign_dialog import CampaignDialog

        try:
            campaign = Campaign.open(folder)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Runs cannot be added", str(error))
            return
        self._campaign_dialog(
            CampaignDialog((), self.queue.cores, self, self._most(), campaign=campaign)
        )

    def _open_campaign(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "A campaign's folder", str(Path.home()))
        if folder:
            self.open_campaign(folder)

    def open_campaign(self, folder: str | Path) -> None:
        """A campaign's folder back into the queue: what has finished as done, the rest
        waiting, but held until *Go on*."""
        resolved = str(Path(folder).expanduser().resolve())
        if self._change(lambda: self.queue.open_campaign(resolved)):
            jobs = self.queue.campaigns().get(resolved, [])
            left = sum(j.state == "waiting" for j in jobs)
            self.message.emit(
                f"{Path(resolved).name}: {left} of {len(jobs)} runs to do"
                + (" (Go on starts them)" if resolved in self.queue.held else "")
            )
            self.show_campaign(resolved)

    def pause_campaign(self, folder: str) -> None:
        if folder in self.queue.held:
            self._change(lambda: self.queue.release_campaign(folder))
        else:
            self._change(lambda: self.queue.hold_campaign(folder))

    def create_campaign(self, campaign, goal=None) -> None:
        """Make a campaign's case folders and queue them (a thread, with its progress);
        ``goal``: what it looks for (core.goal), the queue adds the runs it needs."""
        from lagoonviz.gui.jobs import run_job

        def work(progress):
            folders = campaign.create(progress)
            if goal is not None:
                write_goal(campaign.folder, goal)
            return self.queue.add_many(folders, campaign.folder)

        def finish(jobs) -> None:
            self.show_campaign(str(campaign.folder.resolve()))
            self.message.emit(f"{campaign.name}: {len(jobs)} runs in the queue")
            self.step()

        run_job(
            self.window(),
            "Making the campaign's runs",
            work,
            finish,
            lambda text: QMessageBox.warning(self, "The campaign was not made", text),
        )

    def show_campaign(self, folder: str) -> None:
        """Only the runs of a campaign in the columns ("": all)."""
        self.campaign = folder
        if self.results_shown:
            self.show_results(bool(folder))
        self.refresh()

    @property
    def results_shown(self) -> bool:
        return self.middle.currentWidget() in (self.results_view, self.validation_view)

    @property
    def _results(self):
        """The view of the shown campaign's results: a validation has one of its own."""
        there = self.campaign and is_suite(self.campaign)
        return self.validation_view if there else self.results_view

    def show_results(self, on: bool = True) -> None:
        """The results of the campaign that is shown, or its runs in their columns."""
        on = bool(on and self.campaign)
        view = self._results
        if on:
            self.middle.setCurrentWidget(view)
            view.show_campaign(self.campaign)
            job = self.queue.get(self.selected)
            view.select_run(Path(job.case).name if job is not None else "")
        else:
            self.middle.setCurrentIndex(0)
        self.refresh()

    @property
    def tanks_shown(self) -> bool:
        return self.middle.currentWidget() is self.tanks

    @property
    def floods_shown(self) -> bool:
        return self.middle.currentWidget() is self.floods

    def show_floods(self) -> None:
        """The discharges and the flooded land of the post-processed runs."""
        self.middle.setCurrentWidget(self.floods)
        self.refresh()
        self.floods.select_run(self.selected)

    def show_tanks(self) -> None:
        """The numbers of the post-processed runs (of the campaign shown, or all)."""
        self.middle.setCurrentWidget(self.tanks)
        self.refresh()
        self.tanks.select_run(self.selected)

    def _open_job(self, job_id: str) -> None:
        job = self.queue.get(job_id)
        if job is not None:
            self.openRequested.emit(job.case)

    def _result_chosen(self, case: str) -> None:
        job = self.queue.of_case(case)
        if job is not None:
            self.select(job.id)

    def _campaign_clicked(self, folder: str) -> None:
        self.show_campaign("" if folder == self.campaign else folder)

    def _campaign_menu(self, folder: str, where: QPoint) -> None:
        menu = self.campaign_menu(folder)
        menu.exec(where)
        menu.deleteLater()

    def campaign_menu(self, folder: str) -> QMenu:
        """A campaign's right-click menu."""
        jobs = self.queue.campaigns().get(folder, [])
        look = [j for j in jobs if j.state in ("failed", "stopped")]
        waiting = [j for j in jobs if j.state == "waiting"]
        running = [j for j in jobs if j.state == "running"]
        done = [j for j in jobs if j.state == "done" and j.post not in ("waiting", "running")]
        menu = QMenu(self)
        for text, there, act in (
            ("Results", True, lambda: self._campaign_results(folder)),
            ("Add runs…", not is_suite(folder), lambda: self.add_runs(folder)),
            (
                "Post-process its finished runs",
                done,
                lambda: self._change(lambda: self.queue.post_process(*done)),
            ),
            ("Run its next runs first", waiting, lambda: self._each(self._first, waiting[::-1])),
            ("Run again what needs a look", look, lambda: self._again(folder, look)),
            ("Stop the campaign", running, lambda: self._stop_all(folder, running)),
            (
                "Take the waiting ones out",
                waiting,
                lambda: self._each(self.queue.remove, waiting),
            ),
            (
                "Take the campaign out of the queue",
                jobs and not running,
                lambda: self._each(self.queue.remove, jobs),
            ),
        ):
            action = menu.addAction(text)
            action.setEnabled(bool(there))
            action.triggered.connect(lambda _c=False, act=act: act())
        menu.addSeparator()
        left = [j for j in jobs if j.state in ("waiting", "running")]
        steady = menu.addAction("End its runs once they have settled")
        steady.setCheckable(True)
        steady.setEnabled(bool(left))
        steady.setChecked(bool(left) and all(j.steady for j in left))
        steady.triggered.connect(lambda on: self.until_steady(on, *left))
        menu.addAction("Show folder").triggered.connect(lambda: _show_folder(Path(folder)))
        return menu

    def _campaign_results(self, folder: str) -> None:
        self.show_campaign(folder)
        self.show_results()

    def _first(self, job: Job) -> None:
        self.queue.move(job, 0)

    def _again(self, folder: str, jobs: list[Job]) -> None:
        if self._change(lambda: self.queue.release_campaign(folder)):
            self._each(self.queue.retry, jobs)

    def _stop_all(self, folder: str, jobs: list[Job]) -> None:
        if self.ask(
            f"Stop {len(jobs)} running run{'s' if len(jobs) > 1 else ''} of "
            f"{Path(folder).name}? The waiting ones stay, paused.",
            "Stop",
        ):
            if self._change(lambda: self.queue.hold_campaign(folder)):
                self._each(self.queue.stop, jobs)

    def _each(self, act, jobs: list[Job]) -> None:
        def change() -> None:
            with self.queue.together():
                for job in jobs:
                    if self.queue.get(job.id) is not None:
                        act(job)

        self._change(change)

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

    # --------------------------------------------------------------- the clock
    def schedule_dialog(self) -> bool:
        """When runs may start (*Schedule…*)."""
        dialog = ScheduleDialog(self.queue, self)
        accepted = dialog.exec() == QDialog.Accepted
        if accepted:
            when, hours, keep = dialog.values()

            def change() -> None:
                with self.queue.together():
                    self.queue.start_at(when)
                    self.queue.only_between(*hours)
                    self.queue.keep_checkpoints = keep

            self._change(change)
            self.step()
        dialog.deleteLater()
        return accepted

    def postpone_dialog(self, job: Job) -> None:
        """A single run at a set time."""
        dialog = WhenDialog(job.name, job.not_before, self)
        if dialog.exec() == QDialog.Accepted:
            self._change(lambda: self.queue.postpone(job, dialog.when()))
        dialog.deleteLater()

    def until_steady(self, on: bool, *jobs: Job) -> None:
        """End these runs once they have settled, or let them run to their end."""
        from lagoonviz.core.steady import can_settle

        if on:
            whys = {}
            for job in jobs:
                try:
                    why = can_settle(job.results)
                except (OSError, ValueError) as error:
                    why = str(error)
                if why:
                    whys[job.id] = why
            if whys:
                self.message.emit(f"{len(whys)} left as they are: {next(iter(whys.values()))}")
            jobs = tuple(j for j in jobs if j.id not in whys)
        self._change(lambda: self.queue.until_steady(*jobs, tolerance=2.0 if on else 0.0))

    def _go_on(self, job: Job) -> None:
        reached = self.queue.progress(job).time or 0.0
        end = self.queue.progress(job).end or reached
        value, ok = QInputDialog.getDouble(
            self,
            "Go on",
            f"{job.name} is at {reached:.4g} s. Go on to which simulated time [s]? "
            "(It goes into N 41 of its ctrl.txt.)",
            end if end > reached * 1.001 else float(f"{1.5 * reached:.3g}"),
            reached,
            1e9,
            3,
        )
        if ok:
            self._change(lambda: self.queue.go_on(job, value))
            self.step()

    def _pause(self, on: bool) -> None:
        self._change(lambda: self.queue.pause(on))

    def _dropped(self, job_id: str, place: int) -> None:
        waiting = self.queue.in_column("Waiting")
        job = self.queue.get(job_id)
        if job not in waiting:  # it has started meanwhile
            return
        if self.campaign:  # among the campaign's runs: before the one it was put before
            own = [j for j in waiting if j.campaign == self.campaign]
            place = waiting.index(own[place]) if place < len(own) else waiting.index(own[-1]) + 1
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
        changed, posted, problem = self.follower.take()
        ended = False
        campaigns = self.queue.campaigns()
        for job in posted:
            if job.post == "done":
                self.message.emit(f"Post-processed: {job.name}")
            elif job.post == "failed":
                self.message.emit(f"Not post-processed: {job.name}: {job.post_message}")
        for job in changed:
            if job.state == "done":
                self.message.emit(f"Run finished: {job.name}")
            elif job.state == "failed":
                self.message.emit(f"Run needs a look: {job.name}: {job.message}")
            ended |= job.state in ("done", "failed") and not job.campaign
        for folder in {j.campaign for j in changed if j.campaign and j.state != "running"}:
            runs, name = campaigns.get(folder, []), Path(folder).name
            if folder in self.queue.held and self.queue.held[folder] not in ("paused", "opened"):
                self.message.emit(f"{name} is held: {self.queue.held[folder]}")
                ended = True
            elif runs and not any(j.state in ("waiting", "running") for j in runs):
                look = sum(j.state != "done" for j in runs)
                self.message.emit(
                    f"Campaign finished: {name}, {len(runs) - look} of {len(runs)} done"
                )
                ended = True
        for folder in list(self.queue.goals):
            if not self.queue.goals.pop(folder, 0):  # it has ended: what was found
                self.message.emit(f"{Path(folder).name}: {progress_text(folder)}")
                ended = True
        if self.results_shown and any(j.campaign == self.campaign for j in changed):
            self._results.update_runs()
        if ended:  # (the Dock icon jumps when LAGOON is not in front; once a campaign)
            QApplication.alert(self.window())
        self._problem = problem
        if self.isVisible() or changed or posted:
            self.refresh()

    # --------------------------------------------------------------- the view
    def refresh(self) -> None:
        self._to_fill = False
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
        self._refresh_campaigns()
        if self.campaign:
            jobs = [j for j in jobs if j.campaign == self.campaign]
        shown = set()
        for column, lane in self.lanes.items():
            in_lane = [j for j in jobs if j.state in COLUMNS[column]]
            lane.set_count(len(in_lane))
            lane.more.setText(f"… and {len(in_lane) - MOST_CARDS} more")
            lane.more.setVisible(len(in_lane) > MOST_CARDS)
            in_lane = in_lane[:MOST_CARDS]
            shown.update(j.id for j in in_lane)
            for index, job in enumerate(in_lane):
                card = self._cards.get(job.id)
                if card is None:
                    card = RunCard(job)
                    card.clicked.connect(self.select)
                    card.menuRequested.connect(self._menu)
                    self._cards[job.id] = card
                progress = self.queue.progress(job) if job.state == "running" else None
                card.show_job(
                    job,
                    progress,
                    job.id == self.selected,
                    not self.campaign,
                    job.campaign in self.queue.held,
                )
                if card.parent() is not lane.holder or lane.cards.indexOf(card) != index:
                    lane.place(card, index)
                card.setVisible(True)
        for job_id, card in self._cards.items():
            if job_id not in shown:
                card.setVisible(False)
        jobs = self.queue.jobs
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
            + (f"  ·  {clock}" if (clock := self._clock_words()) else "")
        )
        self._show_detail()

    def _clock_words(self) -> str:
        opens = self.queue.opens()
        return f"starts {when_words(opens)}" if opens and self.queue.in_column("Waiting") else ""

    def _refresh_campaigns(self) -> None:
        campaigns = self.queue.campaigns()
        if self.campaign not in campaigns:
            self.campaign = ""
        for folder in list(self._campaign_cards):
            if folder not in campaigns:
                card = self._campaign_cards.pop(folder)
                card.setParent(None)
                card.deleteLater()
        for index, (folder, jobs) in enumerate(campaigns.items()):
            card = self._campaign_cards.get(folder)
            if card is None:
                card = CampaignCard(folder)
                card.clicked.connect(self._campaign_clicked)
                card.menuRequested.connect(self._campaign_menu)
                card.pauseRequested.connect(self.pause_campaign)
                self._campaign_cards[folder] = card
                self.campaigns_list.insertWidget(index, card)
            held = self.queue.held.get(folder, "")
            by = self.queue.kept_by(folder)
            card.show_runs(jobs, self.queue.cores, folder == self.campaign, held, by)
        self.sets_box.setVisible(bool(campaigns))
        self.all_button.setVisible(bool(self.campaign))
        self._refresh_tanks()
        shown = self.middle.currentWidget()
        if (
            (not self.campaign and self.results_shown)
            or shown in (self.tanks, self.floods)
            and not shown.results
        ):
            self.middle.setCurrentIndex(0)
        other = self.results_shown or self.tanks_shown or self.floods_shown
        posted = bool(self.tanks.results or self.floods.results)
        for button, on, there in (
            (self.runs_button, not other, bool(self.campaign or posted)),
            (self.results_button, self.results_shown, bool(self.campaign)),
            (self.tanks_button, self.tanks_shown, bool(self.tanks.results)),
            (self.floods_button, self.floods_shown, bool(self.floods.results)),
        ):
            button.setVisible(there)
            button.setChecked(on)
        name = html.escape(Path(self.campaign).name)
        self.queue_title.setText(f"<b>QUEUE</b> · {name}" if self.campaign else "<b>QUEUE</b>")

    def _refresh_tanks(self) -> None:
        """The table of the post-processed runs, read again when one more is there."""
        done = [
            j
            for j in self.queue.jobs
            if j.post == "done" and (not self.campaign or j.campaign == self.campaign)
        ]
        shown = [(j.id, j.post_started) for j in done]
        if shown == self._tanks_of:
            return
        self._tanks_of = shown
        found = [(j.id, one) for j in done if (one := self.queue.result(j)) is not None]
        for table in (self.tanks, self.floods):
            table.show_results(found)
            table.select_run(self.selected)

    def select(self, job_id: str) -> None:
        job = self.queue.get(job_id)
        if job is not None and self.campaign and job.campaign != self.campaign:
            self.campaign = ""
        self.selected = job_id
        self.refresh()
        self.tanks.select_run(job_id)
        self.floods.select_run(job_id)

    def _show_detail(self) -> None:
        job = self.queue.get(self.selected) if self.selected else None
        self.detail.setEnabled(job is not None)
        if job is None:
            self.detail_title.setText("<b>No run selected</b>")
            self.detail_info.setText("Click a run in the queue.")
            for widget in (
                self.detail_bar,
                self.detail_progress,
                self.detail_warnings,
                self.detail_post,
            ):
                widget.setVisible(False)
            self.dt_plot.set_data(None, None)
            self.gauge_plot.setVisible(False)
            self.log.setPlainText("")
            for button in (
                self.stop_button,
                self.go_on_button,
                self.retry_button,
                self.remove_button,
                self.post_button,
                self.show_post_button,
            ):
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
            "waiting": "Waiting: "
            + (
                "its campaign is paused (Go on)"
                if job.campaign in self.queue.held
                else f"not before {when_words(job.not_before)}"
                if job.not_before > time.time()
                else self._clock_words() or job.message or "for free cores"
            ),
            "running": job.message.capitalize() if job.stopping else "Running",
            "done": "Finished" + (f" ({job.message})" if job.message else ""),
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
        self.stop_button.setEnabled(
            job.state == "running" and (not job.stopping or job.saving) and not job.settled
        )
        self.stop_button.setText("Stop now" if job.saving else "Stop")
        self.go_on_button.setEnabled(job.state in ("failed", "stopped", "done") and job.can_go_on)
        self.remove_button.setEnabled(job.state != "running")
        self.retry_button.setEnabled(job.state in ("failed", "stopped", "done"))
        self.retry_button.setText("Run again" if job.state == "done" else "Retry")
        self.open_button.setEnabled(job.state != "waiting")
        self.report_button.setEnabled(job.state != "waiting")
        self._show_post(job)

    def _show_post(self, job: Job) -> None:
        """The selected run's post-processing: how it goes, or its numbers in a line."""
        text = {
            "waiting": "Post-processing: waiting",
            "running": "Post-processing…",
            "failed": f"Not post-processed: {job.post_message}",
        }.get(job.post, "")
        if job.post == "done":
            every = [*self.tanks.results, *self.floods.results]
            result = next((r for i, r in every if i == job.id), None)
            if result is not None:
                from lagoonviz.render.post import summary

                text = summary(result)
                self.detail_post.setToolTip("\n".join(result.notes))
        self.detail_post.setText(text)
        self.detail_post.setVisible(bool(text))
        colour = STATE_COLOURS["failed"] if job.post == "failed" else COLORS["text"]
        self.detail_post.setStyleSheet(f"color: {colour};")
        ended = job.state in ("done", "failed", "stopped")
        self.post_button.setEnabled(ended and job.post not in ("waiting", "running"))
        self.show_post_button.setEnabled(job.post == "done")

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
            later = menu.addAction("Not before…")
            later.setToolTip("Start it at a set time")
            later.triggered.connect(lambda _c=False: self.postpone_dialog(job))
        if job.state in ("waiting", "running"):
            steady = menu.addAction("End it once it has settled")
            steady.setCheckable(True)
            steady.setChecked(bool(job.steady))
            steady.triggered.connect(lambda on: self.until_steady(on, job))
            menu.addSeparator()
        for button, what in (
            (self.stop_button, "stop"),
            (self.go_on_button, "go on"),
            (self.retry_button, "retry"),
            (self.remove_button, "remove"),
            (self.post_button, "post"),
            (self.show_post_button, "show post"),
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
                + (
                    "stays, and it can go on from there later."
                    if self.queue.saves(job)
                    else "stays; running it again starts from the beginning."
                ),
                "Stop the run",
            ):
                self._change(lambda: self.queue.stop(job))
        elif what == "retry":
            if job.state != "done" or self.ask(
                f"{job.name} has finished. Running it again writes over its results.",
                "Run again",
            ):
                self._change(lambda: self.queue.retry(job))
        elif what == "go on":
            self._go_on(job)
        elif what == "remove":
            self._change(lambda: self.queue.remove(job))
        elif what == "folder":
            _show_folder(job.folder)
        elif what == "post":
            self._change(lambda: self.queue.post_process(job))
        elif what == "show post":
            _show_folder(job.results / POST_FOLDER)
        elif what == "report":
            self.reportRequested.emit(str(job.results))
        elif what == "open":
            self.openRequested.emit(job.case)
        self.refresh()

    # --------------------------------------------------------------- post-processing
    def post_dialog(self) -> bool:
        from lagoonviz.gui.post_dialog import PostDialog

        runs = [(j.name, str(j.results)) for j in self.queue.jobs if j.state == "done"]
        dialog = PostDialog(self.queue.recipe, self.queue.post_after, self, runs)
        kept = dialog.exec() == QDialog.Accepted
        if kept:
            kept = self._change(
                lambda: self.queue.set_post(dialog.recipe(), dialog.after.isChecked())
            )
        dialog.deleteLater()
        return kept

    # --------------------------------------------------------------- programs
    def programs_dialog(self) -> bool:
        dialog = ProgramsDialog(self.settings, self)
        if dialog.exec() != QDialog.Accepted:
            return False
        self.look_for_programs()
        self.step()
        return True


class ProgramsDialog(QDialog):
    """Where REEF3D, DIVEMesh and mpirun are: found, or chosen (kept in the settings)."""

    def __init__(self, settings: QSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Programs for the runs")
        self.settings = settings
        found = programs_from(settings)
        #: what is found without a choice: not kept as one, so that a newer build is found
        self.usual = find_programs()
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
            "with Open MPI (brew install open-mpi). Left as found, LAGOON takes the newest "
            "REEF3D you have built."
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
            text = edit.text().strip()
            if text == str(getattr(self.usual, key) or ""):
                text = ""
            self.settings.setValue(SETTINGS[key], text)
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
