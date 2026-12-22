# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The Run mode: the runs of this Mac, as a page that fills the window.

On the left the machines (this Mac: its cores as blocks, filled while busy; its
memory and GPU). In the middle the queue in four columns, *Waiting*, *Running*,
*Done*, *Needs a look*: a card per run with its solver and cores, a progress bar
and the time left while it runs, the reason in words when it went wrong. On the
right the selected run: how far it is, its time step over the last iterations, the
run monitor's warnings, the end of its output; *Stop*, *Retry*, *Remove*, *Show
folder* and *Open in Results*. Above: *Add case…*, *Add the open cases*, *Pause
queue* and *Programs…* (REEF3D, DIVEMesh and mpirun, found or chosen once).

The queue (``lagoonviz.core.runs.RunQueue``) starts the waiting runs up to the
Mac's cores, DIVEMesh first where the grid is missing or old; the runs go on when
LAGOON closes and are found again when it opens. A timer follows them every two
seconds, whichever mode the window is in.
"""

from __future__ import annotations

import html
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import QRectF, QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.run_monitor import duration
from lagoonviz.core.runs import COLUMNS, Job, RunQueue, find_programs
from lagoonviz.gui.panels.run_monitor import Sparkline
from lagoonviz.gui.theme import COLORS

#: how often the queue is followed [ms]
STEP_MS = 2000
SETTINGS = {"reef3d": "run/reef3d", "divemesh": "divemesh/program", "mpirun": "run/mpirun"}
STATE_COLOURS = {
    "waiting": "#6a7684",
    "running": "#2b6fb6",
    "done": "#2e8b57",
    "failed": "#c0392b",
    "stopped": "#b8860b",
}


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
    """A machine: its name, model, cores, memory, GPU, and how busy it is."""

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

    def __init__(self, job: Job, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.job_id = job.id
        self.setObjectName("runCard")
        self.setFrameShape(QFrame.StyledPanel)
        self.setCursor(Qt.PointingHandCursor)
        self.title = QLabel()
        self.title.setWordWrap(True)
        self.tags = QLabel()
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
        self.selected = False

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        self.clicked.emit(self.job_id)
        super().mousePressEvent(event)

    def show_job(self, job: Job, progress, selected: bool) -> None:
        self.title.setText(f"<b>{html.escape(job.name)}</b>")
        parts = [job.solver or "REEF3D", f"{job.processes} core{'s' if job.processes > 1 else ''}"]
        if job.cells:
            parts.append(f"{job.cells:,} cells")
        self.tags.setText(" · ".join(parts))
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
                note.append("starting (DIVEMesh, then REEF3D)")
            self.note.setText(" · ".join(note))
        elif job.state == "done":
            took = job.ended - job.started if job.started and job.ended else 0.0
            self.note.setText(f"finished in {duration(took)}" if took else "finished")
        elif job.state in ("failed", "stopped"):
            self.note.setText(job.message or job.state)
        else:
            self.note.setText("waiting")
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
    """A column of the queue: its title with the count, the cards below."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("runLane")
        self.title = title
        self.heading = QLabel()
        self.heading.setObjectName("laneHeading")
        self.holder = QWidget()
        self.cards = QVBoxLayout(self.holder)
        self.cards.setContentsMargins(0, 0, 0, 0)
        self.cards.setSpacing(6)
        self.cards.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(self.holder)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(self.heading)
        layout.addWidget(scroll, 1)
        self.setStyleSheet(
            f"QFrame#runLane {{ background: {COLORS['panel']}; border-radius: 8px; }}"
        )
        self.set_count(0)

    def set_count(self, n: int) -> None:
        self.heading.setText(f"<b>{html.escape(self.title)}</b> · {n}")

    def place(self, card: RunCard, index: int) -> None:
        self.cards.insertWidget(index, card)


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
        self.selected = ""
        self._cards: dict[str, RunCard] = {}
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
        self.lanes = {column: Lane(column) for column in COLUMNS}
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
        self.timer.timeout.connect(self.step)
        self.timer.start()
        self.pause_button.blockSignals(True)
        self.pause_button.setChecked(self.queue.paused)
        self.pause_button.blockSignals(False)
        self.refresh()

    # --------------------------------------------------------------- the queue
    def add(self, folder: str | Path) -> Job | None:
        """A case folder into the queue (not twice while it waits or runs)."""
        resolved = str(Path(folder).expanduser().resolve())
        for job in self.queue.jobs:
            if job.case == resolved and job.state in ("waiting", "running"):
                self.select(job.id)
                self.message.emit(f"{job.name} is in the queue already")
                return job
        try:
            job = self.queue.add(resolved)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Not added", str(error))
            return None
        self.select(job.id)
        self.step()
        return job

    def add_open(self) -> list[Job]:
        added = []
        for folder in self.open_cases():
            if (Path(folder) / "ctrl.txt").is_file():
                job = self.add(folder)
                if job is not None:
                    added.append(job)
        if not added:
            self.message.emit("No open case with a ctrl.txt to add")
        return added

    def _add_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "A case folder to run", str(Path.home()))
        if folder:
            self.add(folder)

    def _pause(self, on: bool) -> None:
        self.queue.paused = on
        self.queue.save()
        self.pause_button.setText("Resume queue" if on else "Pause queue")
        self.step()

    def step(self) -> None:
        """Follow the queue: start what fits, see what ended (the timer)."""
        changed = self.queue.step()
        for job in changed:
            if job.state == "done":
                self.message.emit(f"Run finished: {job.name}")
            elif job.state == "failed":
                self.message.emit(f"Run needs a look: {job.name}: {job.message}")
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
                    self._cards[job.id] = card
                progress = self.queue.progress(job) if job.state == "running" else None
                card.show_job(job, progress, job.id == self.selected)
                if card.parent() is not lane.holder or lane.cards.indexOf(card) != index:
                    lane.place(card, index)
        running = [j for j in jobs if j.state == "running"]
        self.machine_card.update_load(len(running), self.queue.busy_cores())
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
            self.log.setPlainText("")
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
            "waiting": "Waiting for free cores",
            "running": "Running",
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
        tail = self.queue.log_tail(job, 60)
        if tail != self.log.toPlainText():
            self.log.setPlainText(tail)
            self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())
        self.stop_button.setEnabled(job.state == "running")
        self.retry_button.setEnabled(job.state in ("failed", "stopped", "done"))
        self.retry_button.setText("Run again" if job.state == "done" else "Retry")
        self.open_button.setEnabled(job.state != "waiting")

    def _act(self, what: str) -> None:
        job = self.queue.get(self.selected)
        if job is None:
            return
        if what == "stop":
            self.queue.stop(job)
        elif what == "retry":
            self.queue.retry(job)
            self.step()
        elif what == "remove":
            self.queue.remove(job)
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
        self.refresh()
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
