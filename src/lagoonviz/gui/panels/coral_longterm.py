# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Long-term fatigue in the CORAL tool (``lagoonviz.core.coral.longterm``): the
case's scatter diagram of sea states as a table, filled by hand, from a file
(*Import table*) or binned from the hindcast at the turbine (*From the
hindcast*); how the sea states are run; *Run the sea states* (CORAL in each, in
parallel, in the background: *Stop* ends them, a later run goes on where it
stopped) or *Write the runs only*; the damage per year and the life of the worst
hot spots (the tower base, a monopile at the mudline, a jacket's joints) with the
sea states that cause most of it.

Each change of the table or the settings writes ``coral_scatter.csv`` at once
(one undo step).
"""

from __future__ import annotations

import threading

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.coral import longterm as lt
from lagoonviz.gui.panels.setup_actions import run_action

COLUMNS = (("Hs (m)", "Hs"), ("Tp (s)", "Tp"), ("Direction (°)", "direction"),
           ("U hub (m/s)", "U"), ("Probability (%)", "probability"))  # fmt: skip
SETTINGS = (
    ("Counted per run (s)", "duration", "After the transient"),
    ("Transient (s)", "transient", "Left out at the start of each run"),
    ("Seeds per sea state", "seeds", "Random wave phases; their damage averaged"),
    ("Wave components (0: 200)", "components", "Fewer run faster (64 are often enough)"),
    ("Runs at once (0: cores but one)", "cores", "CORAL runs in parallel"),
    ("Design fatigue factor", "dff", "Life = 1 / (DFF × damage per year)"),
    ("Tower base SCF", "tower_scf", "Of the girth weld (D curve in air)"),
    ("Monopile SCF at the mudline", "pile_scf", "Of the girth weld (D curve, seawater, CP)"),
)
INTEGERS = {"seeds", "cores", "components"}


class _Signals(QObject):
    progressed = Signal(float, str)
    done = Signal(object, object)


class LongTermBox(QGroupBox):
    """The long-term fatigue of a turbine of the builder (module doc)."""

    #: a message for the panel's status line: (text, error)
    message = Signal(str, bool)

    def __init__(self, tab, parent=None) -> None:
        super().__init__("Long-term fatigue (scatter diagram of sea states)", parent)
        self.setObjectName("coral_longterm")
        self.tab = tab
        self.session = tab.session
        self.scatter: lt.Scatter | None = None
        self.result: lt.LongTerm | None = None
        self._filling = False
        self._stop: threading.Event | None = None
        self._signals = _Signals()
        self._signals.progressed.connect(self._progressed)
        self._signals.done.connect(self._finished)

        self.note = QLabel()
        self.note.setWordWrap(True)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setObjectName("coralScatter")
        self.table.setHorizontalHeaderLabels([c[0] for c in COLUMNS])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(160)
        self.table.cellChanged.connect(lambda _r, _c: self._commit_table())

        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        for text, tip, slot in (
            ("Add", "A sea state below the selected one", self.add_row),
            ("Remove", "Remove the selected sea states", self.remove_rows),
            ("Import table…", "Hs, Tp, probability (or hours), optionally direction and wind "
             "(CSV, semicolons or blanks)", lambda: self.import_table()),
            ("From the hindcast…", "Hs, Tp, direction and wind binned from the hourly hindcast "
             "at the turbine (NORA3 or ERA5; the case needs a georeference)",
             lambda: self.from_hindcast()),
            ("Scale to 100 %", "The probabilities scaled to sum to 100 %", self.normalize),
        ):  # fmt: skip
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            buttons.addWidget(b)
        buttons.addStretch(1)

        self.form = QFormLayout()
        self.fields: dict[str, QLineEdit] = {}
        for label, key, tip in SETTINGS:
            field = QLineEdit()
            field.setObjectName(f"coralLongterm_{key}")
            field.setToolTip(tip)
            field.editingFinished.connect(lambda k=key, w=field: self._commit_setting(k, w))
            self.fields[key] = field
            self.form.addRow(label, field)
        self.auto_rotor = QCheckBox("Rotor operating between cut-in and cut-out, idling outside")
        self.auto_rotor.setToolTip("Else the rotor as the model has it, in every sea state")
        self.auto_rotor.toggled.connect(
            lambda on: self._commit_setting_value("rotor", "auto" if on else "model")
        )
        self.form.addRow(self.auto_rotor)
        self.settle = QCheckBox("Start settled (with the mean thrust when operating)")
        self.settle.setObjectName("coralLongterm_settle")
        self.settle.setToolTip(
            "CORAL's static equilibrium before each run: an operating rotor's thrust and the "
            "structure's weight at rest, so a short transient does (CORAL patch 0179)"
        )
        self.settle.toggled.connect(self._toggle_settle)
        self.form.addRow(self.settle)

        run = QHBoxLayout()
        run.setContentsMargins(0, 0, 0, 0)
        self.run_button = QPushButton("Run the sea states")
        self.run_button.setToolTip(
            "CORAL in every sea state not run yet (CORAL_longterm in the case folder), in "
            "the background; then the damage"
        )
        self.run_button.clicked.connect(self.run)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setToolTip("End the runs going on (run again to go on from there)")
        self.stop_button.clicked.connect(self.stop)
        self.write_button = QPushButton("Write the runs only")
        self.write_button.setToolTip(
            "The folders of the runs with their coral.txt and run_all.sh, to run elsewhere; "
            "Evaluate reads them back"
        )
        self.write_button.clicked.connect(self.write_only)
        self.evaluate_button = QPushButton("Evaluate")
        self.evaluate_button.setToolTip("The damage from the runs there are")
        self.evaluate_button.clicked.connect(self.evaluate)
        for b in (self.run_button, self.stop_button, self.write_button, self.evaluate_button):
            run.addWidget(b)
        run.addStretch(1)
        self.progress = QLabel()
        self.progress.setObjectName("coralLongtermProgress")
        self.results = QLabel()
        self.results.setObjectName("coralLongtermResults")
        self.results.setWordWrap(True)
        self.results.setTextInteractionFlags(Qt.TextSelectableByMouse)

        holder = QWidget()
        holder.setLayout(self.form)
        column = QVBoxLayout(self)
        column.addWidget(self.note)
        column.addWidget(self.table)
        column.addLayout(buttons)
        column.addWidget(holder)
        column.addLayout(run)
        column.addWidget(self.progress)
        column.addWidget(self.results)
        self.stop_button.setEnabled(False)

    # ------------------------------------------------------------ filling
    @property
    def case_id(self) -> str:
        return self.tab.case_id

    def refresh(self) -> None:
        try:
            self.scatter = self.session.coral_scatter(self.case_id) if self.case_id else None
        except ValueError:
            self.scatter = None
        scatter = self.scatter or lt.Scatter()
        self._filling = True
        self.table.setRowCount(len(scatter.states))
        for r, s in enumerate(scatter.states):
            for c, (_label, key) in enumerate(COLUMNS):
                value = getattr(s, key) * (100.0 if key == "probability" else 1.0)
                self.table.setItem(r, c, QTableWidgetItem(f"{value:.6g}"))
        settings = scatter.settings
        for key, field in self.fields.items():
            field.setText(f"{getattr(settings, key):g}")
        self.auto_rotor.setChecked(settings.rotor == "auto")
        self.settle.setChecked(settings.settle)
        self._filling = False
        total = 100 * scatter.total
        self.note.setText(
            "No scatter diagram yet: add sea states, import a table or bin the hindcast."
            if not scatter.states
            else f"{len(scatter.states)} sea states, {total:.4g} % of the time"
            + (f" ({scatter.source})" if scatter.source else "")
            + ("" if abs(total - 100) < 0.01 else ": Scale to 100 % for a whole year")
        )
        running = self._stop is not None
        has = bool(scatter.states)
        self.run_button.setEnabled(has and not running)
        self.write_button.setEnabled(has and not running)
        self.evaluate_button.setEnabled(has and not running)
        self.stop_button.setEnabled(running)

    # ------------------------------------------------------------ changes
    def _set(self, scatter: lt.Scatter, done: str = "") -> None:
        case = self.case_id
        run_action(self.tab, lambda: self.session.set_coral_scatter(scatter, case=case), done)

    def _rows(self) -> list[lt.SeaState] | None:
        states = []
        for r in range(self.table.rowCount()):
            values = []
            for c in range(len(COLUMNS)):
                item = self.table.item(r, c)
                text = item.text().strip().replace(",", ".") if item else ""
                try:
                    values.append(float(text) if text else 0.0)
                except ValueError:
                    self.message.emit(f"{text!r} is not a number", True)
                    return None
            Hs, Tp, d, U, p = values
            states.append(lt.SeaState(Hs, Tp, d, U, p / 100.0))
        return states

    def _current(self) -> lt.Scatter:
        return self.scatter or lt.Scatter()

    def _commit_table(self) -> None:
        if self._filling:
            return
        states = self._rows()
        if states is None:
            self.refresh()
            return
        s = self._current()
        self._set(lt.Scatter(states, s.settings, s.source))

    def _commit_setting(self, key: str, field: QLineEdit) -> None:
        if self._filling:
            return
        try:
            value = float(field.text().replace(",", "."))
        except ValueError:
            self.message.emit(f"{field.text()!r} is not a number", True)
            self.refresh()
            return
        self._commit_setting_value(key, int(value) if key in INTEGERS else value)

    def _toggle_settle(self, on: bool) -> None:
        """Settled or not, one undo step; a transient at the other choice's default
        follows it."""
        if self._filling:
            return
        s = self._current()
        if s.settings.settle == bool(on):
            return
        values = {**s.settings.__dict__, "settle": bool(on)}
        before, after = (
            (lt.TRANSIENT_UNSETTLED, lt.TRANSIENT_SETTLED)
            if on
            else (lt.TRANSIENT_SETTLED, lt.TRANSIENT_UNSETTLED)
        )
        if s.settings.transient == before:
            values["transient"] = after
        self._set(lt.Scatter(s.states, lt.Settings(**values), s.source))

    def _commit_setting_value(self, key: str, value) -> None:
        if self._filling:
            return
        s = self._current()
        if getattr(s.settings, key) == value:
            return
        settings = lt.Settings(**{**s.settings.__dict__, key: value})
        self._set(lt.Scatter(s.states, settings, s.source))

    def add_row(self) -> None:
        s = self._current()
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        at = rows[-1] + 1 if rows else len(s.states)
        new = list(s.states)
        base = new[at - 1] if new and at > 0 else lt.SeaState(2.0, 8.0, 0.0, 10.0, 0.0)
        new.insert(at, lt.SeaState(base.Hs, base.Tp, base.direction, base.U, 0.0, base.gamma))
        self._set(lt.Scatter(new, s.settings, s.source))

    def remove_rows(self) -> None:
        s = self._current()
        rows = {i.row() for i in self.table.selectedIndexes()}
        if rows:
            states = [st for k, st in enumerate(s.states) if k not in rows]
            self._set(lt.Scatter(states, s.settings, s.source))

    def normalize(self) -> None:
        s = self._current()
        if s.total > 0:
            self._set(s.normalized(), "the probabilities sum to 100 %")

    def import_table(self, path: str | None = None) -> None:
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, "A scatter diagram", "", "Tables (*.csv *.txt *.dat);;All files (*)"
            )
            if not path:
                return

        def work():
            with open(path, encoding="utf-8", errors="replace") as f:
                found = lt.read_csv(f.read())
            if not found.source:
                found.source = f"from {path.rsplit('/', 1)[-1]}"
            if found.settings == lt.Settings():  # a plain table: the settings kept
                found.settings = self._current().settings
            self.session.set_coral_scatter(found, case=self.case_id)

        run_action(self.tab, work, "scatter diagram imported")

    def from_hindcast(self, first: int | None = None, last: int | None = None, ask=True) -> None:
        """The scatter binned from the hindcast (a small dialog for the years, the bins
        and the sectors)."""
        import datetime as dt

        from lagoonviz.gui.jobs import run_job

        year = dt.date.today().year - 1
        values = {"first": first or year - 9, "last": last or year, "hs": 1.0, "tp": 2.0,
                  "sectors": 8}  # fmt: skip
        if ask:
            dialog = QDialog(self)
            dialog.setWindowTitle("Scatter diagram from the hindcast")
            form = QFormLayout(dialog)
            spins = {}
            asked = (
                ("first", "From the year", 1940, year + 1),
                ("last", "To the year", 1940, year + 1),
                ("sectors", "Direction sectors (1: all)", 1, 36),
            )
            for key, label, lo, hi in asked:
                spin = QSpinBox()
                spin.setRange(lo, hi)
                spin.setValue(int(values[key]))
                spins[key] = spin
                form.addRow(label, spin)
            bins = {}
            for key, label in (("hs", "Hs bins (m)"), ("tp", "Tp bins (s)")):
                field = QLineEdit(f"{values[key]:g}")
                bins[key] = field
                form.addRow(label, field)
            box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            box.accepted.connect(dialog.accept)
            box.rejected.connect(dialog.reject)
            form.addRow(box)
            if dialog.exec() != QDialog.Accepted:
                return
            for key, spin in spins.items():
                values[key] = spin.value()
            try:
                for key, field in bins.items():
                    values[key] = float(field.text().replace(",", "."))
            except ValueError:
                self.message.emit("the bins must be numbers", True)
                return
        case, settings = self.case_id, self._current().settings

        def work(progress):
            return self.session.coral_scatter_from_hindcast(
                int(values["first"]), int(values["last"]), case, values["hs"], values["tp"],
                int(values["sectors"]), progress=progress,
            )  # fmt: skip

        def finish(found):
            found.settings = settings
            self._set(found, f"{len(found.states)} sea states from the hindcast")

        run_job(self, "The hindcast's sea states", work, finish,
                lambda text: self.message.emit(text, True))  # fmt: skip

    # ------------------------------------------------------------ the runs
    def write_only(self) -> None:
        found = {}

        def work():
            found["cases"] = self.session.coral_longterm_cases(self.case_id)

        if run_action(self.tab, work):
            cases = found["cases"]
            where = cases[0].parent if cases else ""
            self.message.emit(f"{len(cases)} runs written in {where} (run_all.sh runs them)", False)

    def run(self) -> None:
        if self._stop is not None:
            return
        try:
            self.session.coral_longterm_cases(self.case_id)
        except (ValueError, OSError) as error:
            self.message.emit(str(error), True)
            return
        self._stop = threading.Event()
        stop, case = self._stop, self.case_id
        signals = self._signals
        self.refresh()
        self.progress.setText("Starting the runs…")

        def go():
            try:
                result = self.session.run_coral_longterm(
                    case, lambda f, t: signals.progressed.emit(f, t), stop
                )
            except Exception as error:  # noqa: BLE001 - said in the window
                signals.done.emit(None, error)
                return
            signals.done.emit(result, None)

        threading.Thread(target=go, daemon=True).start()

    def stop(self) -> None:
        if self._stop is not None:
            self._stop.set()
            self.progress.setText("Stopping…")

    def _progressed(self, fraction: float, text: str) -> None:
        self.progress.setText(f"{text} ({100 * fraction:.0f} %)")

    def _finished(self, result, error) -> None:
        stopped = self._stop is not None and self._stop.is_set()
        self._stop = None
        self.refresh()
        if error is not None:
            self.progress.setText("")
            self.message.emit(str(error) or type(error).__name__, True)
            return
        found, problems = result
        self.progress.setText(
            "Stopped: run again to go on." if stopped else
            ("; ".join(problems[:3]) if problems else "All sea states run.")
        )  # fmt: skip
        self.show_result(found)

    def evaluate(self) -> None:
        found = {}

        def work():
            found["result"] = self.session.coral_longterm(self.case_id)

        if run_action(self.tab, work):
            self.show_result(found["result"])

    def show_result(self, result: lt.LongTerm) -> None:
        self.result = result
        lines = self.result_lines(result, self._current())
        self.results.setText("<br>".join(lines))

    @staticmethod
    def result_lines(result: lt.LongTerm, scatter: lt.Scatter) -> list[str]:
        dff = result.dff
        lines = [
            f"<b>Long-term fatigue</b>: {result.counted} sea states counted, "
            f"{100 * result.coverage:.4g} % of the time; DFF {dff:g}"
        ]
        for spot in sorted(result.by_place().values(), key=lambda s: -s.per_year)[:8]:
            where = spot.where if spot.side == "section" else f"{spot.where} {spot.side}"
            life = spot.life(dff)
            top = sorted(range(len(spot.by_state)), key=lambda i: -spot.by_state[i])[:3]
            parts = ", ".join(
                f"Hs {scatter.states[i].Hs:g} Tp {scatter.states[i].Tp:g} "
                f"{100 * spot.by_state[i] / spot.per_year:.0f} %"
                for i in top
                if spot.per_year > 0 and i < len(scatter.states) and spot.by_state[i] > 0
            )
            lines.append(
                f"{where} point {spot.point}: damage {spot.per_year:.3g} per year, life "
                f"<b>{life:.3g} years</b>" + (f" (most from {parts})" if parts else "")
            )
        lines += [f"<span style='color:#d9822b'>{n}</span>" for n in result.notes[:4]]
        return lines
