# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The Guided tab's last page: Ready to run?

The input check of the case (``lagoonviz.core.input_check``) as a page: what REEF3D
or DIVEMesh would stop at, what is likely not meant (too few cells per wavelength
or over the depth, a beach shorter than two wavelengths, a channel run too short
to be steady ...), and what the run will be (the waves or the flow, the grid, the
cost). Below it the steps: save, run DIVEMesh, then *Run REEF3D* (into the Run
mode's queue on this Mac), or start REEF3D in a terminal with the command shown
(copied with a click). A finding in a line of a file goes
to that line.
"""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.gui.theme import COLORS


class ReadyPage(QWidget):
    """Ready to run? (module doc). ``panel`` is the SetupPanel."""

    message = Signal(str, bool)

    def __init__(self, panel) -> None:
        super().__init__(panel)
        self.setObjectName("readyPage")
        self.panel = panel
        self.session = panel.session
        self.report = None
        self.view = QTextBrowser()
        self.view.setObjectName("readyReport")
        self.view.setOpenLinks(False)
        self.view.anchorClicked.connect(self._chosen)
        self.check_button = QPushButton("Check again")
        self.check_button.setToolTip("Check the saved input files again")
        self.check_button.clicked.connect(self.refresh)
        self.save_button = QPushButton("Save")
        self.save_button.setToolTip("Write the edited input files, then check them")
        self.save_button.clicked.connect(self._save)
        self.divemesh_button = QPushButton("Run DIVEMesh")
        self.divemesh_button.setToolTip("Make the grid for these files (control.txt)")
        self.divemesh_button.clicked.connect(self._divemesh)
        self.run_button = QPushButton("Run REEF3D")
        self.run_button.setObjectName("readyRun")
        self.run_button.setToolTip(
            "Into the Run mode's queue: DIVEMesh first if the grid is missing or old, then "
            "REEF3D on this Mac (the run goes on when LAGOON closes)"
        )
        self.run_button.clicked.connect(self._run)
        self.campaign_button = QPushButton("Campaign…")
        self.campaign_button.setObjectName("readyCampaign")
        self.campaign_button.setToolTip(
            "Many runs from this case: a table of the values that vary (Run mode)"
        )
        self.campaign_button.clicked.connect(self._campaign)
        self.grids_button = QPushButton("Grid study…")
        self.grids_button.setObjectName("readyGrids")
        self.grids_button.setToolTip(
            "The same case on three grids: the order of convergence and the error of the grid "
            "(Run mode)"
        )
        self.grids_button.clicked.connect(lambda: self._in_run_mode("new_grid_study"))
        self.copy_button = QPushButton("Copy the REEF3D command")
        self.copy_button.setToolTip(
            "The command that starts REEF3D in the case folder, for a terminal"
        )
        self.copy_button.clicked.connect(self._copy)
        self.command = QLabel()
        self.command.setObjectName("readyCommand")
        self.command.setWordWrap(True)
        self.command.setStyleSheet(f"color: {COLORS['dim']};")
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        for button in (self.save_button, self.divemesh_button, self.check_button):
            buttons.addWidget(button)
        buttons.addStretch(1)
        runs = QHBoxLayout()
        runs.setContentsMargins(0, 0, 0, 0)
        for button in (self.run_button, self.campaign_button, self.grids_button):
            runs.addWidget(button)
        runs.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view, 1)
        layout.addLayout(buttons)
        layout.addLayout(runs)
        run = QHBoxLayout()
        run.setContentsMargins(0, 0, 0, 0)
        run.addWidget(self.command, 1)
        run.addWidget(self.copy_button)
        layout.addLayout(run)

    # ------------------------------------------------------------- the check
    def showEvent(self, event) -> None:  # noqa: N802 - Qt's name
        super().showEvent(event)
        self.refresh()

    def refresh(self) -> None:
        """Check the case's saved input files and show what was found."""
        from lagoonviz.core.coupling import coupled_above, read_coupled
        from lagoonviz.gui.panels.setup_editor import report_html

        case = self.panel.case_id
        has_case = bool(case) and case in self.session.scene
        for button in (
            self.check_button,
            self.divemesh_button,
            self.copy_button,
            self.run_button,
            self.campaign_button,
            self.grids_button,
        ):
            button.setEnabled(has_case)
        unsaved = self.session.inputs_modified(case) if has_case else []
        self.save_button.setEnabled(bool(unsaved))
        if not has_case:
            self.report = None
            self.view.setHtml(
                "<p>Open a case (File › Open case) or start one from a scenario "
                "(File › New case from a scenario) to check it here.</p>"
            )
            self.command.setText("")
            return
        try:
            report = self.session.check_input(case)
        except (OSError, ValueError) as error:
            self.report = None
            self.view.setHtml(f"<p>{error}</p>")
            return
        self.report = report
        steps = _steps(report, unsaved)
        self.view.setHtml(steps + report_html(report, unsaved))
        folder = self.session.data.case_folder(case)
        ranks = _ranks(self.session, case)
        launch = f"mpirun -np {ranks} REEF3D" if ranks > 1 else "REEF3D"
        there = self.session.data.case(case)
        where = f"in {folder}"
        if getattr(there, "address", None) is not None:  # a case on another computer
            folder = there.folder
            where = f"on {there.address.host} in {folder}"
        elif (above := coupled_above(folder)) is not None:  # a model of a coupled run
            folder = above
            launch = read_coupled(above).command()
            where = f"in {folder}, for all its models together"
        self.command.setText(f"Then, in a terminal {where}: <code>{launch}</code>")
        self._launch = f'cd "{folder}" && {launch}'

    # ------------------------------------------------------------- the steps
    def _save(self) -> None:
        self.panel.save()
        self.refresh()

    def _divemesh(self) -> None:
        self.panel.run_divemesh()

    def _run(self) -> None:
        """The case into the Run mode's queue (saved first), the Run mode shown."""
        self._in_run_mode("run_case")

    def _campaign(self) -> None:
        self._in_run_mode("new_campaign")

    def _in_run_mode(self, what: str) -> None:
        case = self.panel.case_id
        if not case:
            return
        if self.session.inputs_modified(case):
            self.panel.save()
        folder = self.session.data.case_folder(case)
        window = self.window()
        if folder is not None and hasattr(window, what):
            getattr(window, what)(folder)

    def _copy(self) -> None:
        text = getattr(self, "_launch", "")
        if text:
            QApplication.clipboard().setText(text)
            self.message.emit(f"Copied: {text}", False)

    def _chosen(self, url) -> None:
        text = url.toString()
        if text.startswith("line:"):
            _, file, number = text.split(":", 2)
            if number.isdigit():
                self.panel.show_line(file, int(number))


def _ranks(session, case: str) -> int:
    try:
        ctrl = session.input_file("ctrl.txt", case)
    except (OSError, ValueError):
        return 1
    return max(ctrl.int("M 10", 1), 1) if ctrl is not None else 1


def _steps(report, unsaved: list[str]) -> str:
    """The way to a run in three steps, each ticked when it is done."""
    from lagoonviz.core.input_check import GRID_FOLDER

    no_grid = any(f.where == GRID_FOLDER and f.level == "error" for f in report.problems)
    old_grid = any(
        "run DIVEMesh again" in f.message and f.level == "error" for f in report.problems
    )
    other_errors = [
        f for f in report.errors if f.where != GRID_FOLDER and "run DIVEMesh again" not in f.message
    ]
    ok, todo = "&#10003;", "&#9675;"
    rows = [
        (not unsaved, "Save the input files" + (f" ({', '.join(unsaved)})" if unsaved else "")),
        (not other_errors, "No errors in them" if not other_errors else "Fix the errors below"),
        (not (no_grid or old_grid), "Run DIVEMesh: the grid for these files"),
    ]
    done = all(state for state, _ in rows)
    lines = "".join(
        f"<tr><td style='color:{'#2e9e5b' if state else COLORS['dim']}'>"
        f"{ok if state else todo}</td><td>{text}</td></tr>"
        for state, text in rows
    )
    head = "Ready to run REEF3D" if done else "Before the run"
    return f"<h3>{head}</h3><table cellspacing='4'>{lines}</table>"


__all__ = ["ReadyPage"]
