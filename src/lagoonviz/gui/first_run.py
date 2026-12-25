# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Help › First run: a strip above the window's middle that leads from a small case to a
figure in five steps: choose, set-up, run, results, figure.

It does nothing the window could not do without it: each button is one of the window's own
commands, and the strip follows what is there (the run in the queue, the window's mode), so a
step done by hand counts as well. It stays while the modes change and can be closed at any
time; the case is an ordinary one.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.first_run import CHOICES, STEPS, choice, folder_for, missing_text
from lagoonviz.gui.theme import COLORS

#: how often the strip looks how far things are [ms]
LOOK_MS = 400
CHOOSE, SETUP, RUN, RESULTS, FIGURE, DONE = range(6)
SEEN_KEY = "first_run/seen"


class FirstRun(QToolBar):
    """The strip (module doc). ``step``: where it is, :data:`CHOOSE` to :data:`DONE`."""

    def __init__(self, window) -> None:
        super().__init__("First run", window)
        self.window_ = window
        self.setObjectName("firstRunBar")
        self.setMovable(False)
        self.toggleViewAction().setVisible(False)
        self.step = CHOOSE
        self.folder = folder_for(CHOICES[0].key)
        self.chosen_folder = False
        self.case = ""
        self.figure = ""
        holder = QWidget()
        holder.setObjectName("firstRun")
        holder.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.steps = QLabel()
        self.steps.setObjectName("firstRunSteps")
        self.steps.setTextFormat(Qt.RichText)
        self.text = QLabel()
        self.text.setObjectName("firstRunText")
        self.text.setWordWrap(True)
        self.text.setTextFormat(Qt.PlainText)
        self.text.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.choices = QComboBox()
        self.choices.setObjectName("firstRunChoice")
        for one in CHOICES:
            self.choices.addItem(one.title, one.key)
        self.choices.currentIndexChanged.connect(self._chosen)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedSize(180, 8)
        self.second = QPushButton()
        self.second.setObjectName("firstRunSecond")
        self.second.clicked.connect(self._second)
        self.button = QPushButton()
        self.button.setObjectName("firstRunButton")
        self.button.setDefault(True)
        self.button.clicked.connect(self._go)
        close = QToolButton()
        close.setObjectName("firstRunClose")
        close.setText("✕")
        close.setAutoRaise(True)
        close.setToolTip("Close the guide (Help › First run brings it back)")
        close.clicked.connect(self.end)
        words = QVBoxLayout()
        words.setSpacing(2)
        words.addWidget(self.steps)
        words.addWidget(self.text)
        row = QHBoxLayout(holder)
        row.setContentsMargins(10, 6, 6, 6)
        row.setSpacing(8)
        row.addLayout(words, 1)
        for widget in (self.choices, self.bar, self.second, self.button, close):
            row.addWidget(widget, 0, Qt.AlignVCenter)
        self.addWidget(holder)
        self.timer = QTimer(self)
        self.timer.setInterval(LOOK_MS)
        self.timer.timeout.connect(self.look)
        self.show_step()
        self.timer.start()

    # ------------------------------------------------------------- what is there
    @property
    def choice(self):
        return choice(self.choices.currentData())

    def _missing(self) -> list[str]:
        return self.window_.run_page.queue.programs.missing(1, grid=True)

    def _job(self):
        if not self.case:
            return None
        return self.window_.run_page.queue.of_case(self.folder)

    def _case_open(self) -> bool:
        return bool(self.case) and self.case in self.window_.session.scene

    def look(self) -> None:
        """How far things are: the run started, ended or stopped, the results opened; also
        when it was done without the strip's buttons."""
        window = self.window_
        if window.closed:
            self.timer.stop()
            return
        if window.full_screen:
            return
        if SETUP <= self.step <= FIGURE and not self._case_open():
            self._go_to(CHOOSE)  # (the case was taken out of the session)
            return
        job = self._job()
        if self.step == SETUP and job is not None and job.state in ("waiting", "running"):
            self._go_to(RUN)
        elif self.step == RUN:
            if job is None:
                self._go_to(SETUP)  # (taken out of the queue)
            else:
                self.show_step()

    # ------------------------------------------------------------- what is said
    def _go_to(self, step: int) -> None:
        self.step = step
        self.show_step()

    def _say(self, text: str, button: str, second: str = "", ready: bool = True) -> None:
        if self.text.text() != text:
            self.text.setText(text)
        if self.button.text() != button:
            self.button.setText(button)
        self.button.setEnabled(ready)
        self.second.setText(second)
        self.second.setVisible(bool(second))

    def show_step(self) -> None:
        step = self.step
        parts = []
        for k, name in enumerate(STEPS):
            if k < step:
                parts.append(f"<span style='color:{COLORS['dim']}'>✓ {name}</span>")
            elif k == step:
                parts.append(f"<b style='color:{COLORS['accent']}'>{k + 1} {name}</b>")
            else:
                parts.append(f"<span style='color:{COLORS['dim']}'>{k + 1} {name}</span>")
        words = "<b>First run</b> &nbsp; " + " &nbsp;›&nbsp; ".join(parts)
        if self.steps.text() != words:
            self.steps.setText(words)
        self.choices.setVisible(step == CHOOSE)
        self.bar.setVisible(step == RUN)
        if step == CHOOSE:
            self._say(
                "From nothing to a figure in about five minutes: LAGOON makes a small case, "
                "REEF3D computes it in less than a minute, and you look at the result.\n"
                f"The case goes to {_short(self.folder)}",
                "Make the case",
                "Other folder…",
            )
        elif step == SETUP:
            missing = self._missing()
            if missing:
                self._say(missing_text(missing), "Say where…")
            else:
                self._say(
                    "This is the case before it runs. The tasks on the left hold its settings in "
                    "plain words, the picture shows the tank, the water and the gauges. Nothing "
                    "has to be changed: the grid that is still missing is made when it runs.",
                    "Run it",
                )
        elif step == RUN:
            self._show_run()
        elif step == RESULTS:
            drag = "drag to move it" if self.choice.side else "drag to turn"
            self._say(
                f"{self.choice.look} Play starts and stops it; {drag}, scroll to zoom. A "
                "click on Free surface in the Scene list shows its settings: try Colour by.",
                "On to the figure",
                "Play",
            )
        elif step == FIGURE:
            self._say(
                f"{self.choice.plots} Click in a plot to go to that time. A figure for a paper "
                "or a slide is these curves drawn again, in the style and size you choose.",
                "Make the figure…",
                "Without one",
            )
        else:
            made = f"The figure is {_short(Path(self.figure))}. " if self.figure else ""
            self._say(
                f"{made}That was all of it: set-up, run, results. Next, change a value in the "
                "set-up and run again, begin another case with File › New case from a scenario, "
                "or run several at once with Campaign… in the Run mode.",
                "Close",
                "To the set-up",
            )

    def _show_run(self) -> None:
        job = self._job()
        if job.state == "failed" or job.state == "stopped":
            why = job.message or "it did not end as it should"
            self._say(
                f"The run did not get through: {why}. Its output is on this page; Run again "
                "starts it once more.",
                "Run again",
            )
            return
        done = job.state == "done"
        progress = self.window_.run_page.queue.progress(job)
        self.bar.setValue(round(1000 * (1.0 if done else progress.fraction or 0.0)))
        text = (
            "This is the Run mode: the runs wait, run and finish in its columns, one after the "
            "other or side by side, as many as this computer has cores for. "
        )
        if done:
            text += "Yours is done."
        elif job.state == "waiting":
            text += "Yours waits: another run has the cores, or the queue is paused."
        elif progress.time is not None and progress.end:
            text += f"Yours is at {progress.time:.3g} of {progress.end:.3g} s."
        else:
            text += "Yours has begun."
        self._say(text, "See the results", ready=done)

    # ------------------------------------------------------------- what is done
    def _chosen(self, _index: int) -> None:
        if not self.chosen_folder:
            self.folder = folder_for(self.choice.key)
        self.show_step()

    def _second(self) -> None:
        window = self.window_
        if self.step == CHOOSE:
            where = QFileDialog.getExistingDirectory(
                self, "A folder for the case", window._last_dir()
            )
            if where:
                self.chosen_folder = True
                self.folder = folder_for(self.choice.key, where)
                self.show_step()
        elif self.step == RESULTS:
            window.timeline.play_button.toggle()
        elif self.step == FIGURE:
            self._go_to(DONE)
        elif self.step == DONE:
            window.set_mode("setup")
            self.end()

    def _go(self) -> None:
        if self.step == CHOOSE:
            self._make()
        elif self.step == SETUP:
            self._run()
        elif self.step == RUN:
            job = self._job()
            if job is not None and job.state == "done":
                self._open_results()
            elif job is not None:
                self.window_.run_page.queue.retry(job)
                self.window_.run_page.step()
        elif self.step == RESULTS:
            self._open_plots()
        elif self.step == FIGURE:
            made = self.window_.export_figure()
            if made:
                self.figure = made
                self._go_to(DONE)
        else:
            self.end()

    def _make(self) -> None:
        if self.folder.exists():  # (made meanwhile)
            self.folder = folder_for(self.folder.name, self.folder.parent)
        window = self.window_
        window.set_mode("setup")
        case = window.create_scenario_case(self.choice.make(), self.folder)
        if case:
            self.case = case
            self._go_to(SETUP)

    def _run(self) -> None:
        window = self.window_
        if self._missing():
            window.run_page.programs_dialog()
            self.show_step()
            return
        if window.session.inputs_modified(self.case):  # (a value tried out: it counts)
            window.session.save_inputs(self.case)
        window.run_case(self.folder)
        if self._job() is not None:
            self._go_to(RUN)

    def _open_results(self) -> None:
        window, chosen = self.window_, self.choice
        window.open_run_results(str(self.folder))
        session = window.session
        found = [i for i in session.scene if i.kind == "case"]
        mine = next(
            (i.id for i in found if session.data.case_folder(i.id) == self.folder.resolve()), ""
        )
        self.case = mine or self.case
        water = next(
            (
                i.id
                for i in session.scene
                if i.kind == "free_surface"
                and (owner := session.data.case_item(i.id)) is not None
                and owner.id == self.case
            ),
            None,
        )
        if chosen.exaggeration != 1.0:
            session.set_property(self.case, "exaggeration", chosen.exaggeration)
        if water and chosen.colours in session.data.variable_choices(water):
            session.set_property(water, "variable", chosen.colours)
        session.set_time(chosen.time)
        if chosen.side:
            window.viewport.set_2d(True, chosen.side)
        window.viewport.reframe()
        if water:
            window.scene_tree.select(water)
        self._go_to(RESULTS)

    def _open_plots(self) -> None:
        window = self.window_
        window.timeline.play_button.setChecked(False)
        for item in list(window.session.scene):
            owner = window.session.data.case_item(item.id)
            if item.kind == "series" and owner is not None and owner.id == self.case:
                if not item.visible:
                    window.session.set_visible(item.id, True)
                window._show_plot_panel("changed", item.id)
                break
        self._go_to(FIGURE)

    def end(self) -> None:
        """The strip closed; the case and all else stay."""
        self.timer.stop()
        self.window_.end_first_run()


def _short(path: Path) -> str:
    try:
        return "~/" + str(path.relative_to(Path.home()))
    except ValueError:
        return str(path)


__all__ = ["CHOOSE", "DONE", "FIGURE", "RESULTS", "RUN", "SETUP", "FirstRun"]
