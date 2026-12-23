# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""New campaign: many runs from one case and a table of parameters.

Above, the case and the campaign's name (its folder, beside the case). Then the
parameters: chosen from the case's (its scenario's first: the grid, zones and time
follow them; then every number of ctrl.txt and control.txt), or typed ("N 47",
"B 93:2"). The table has a row per run; it is typed, pasted from Excel, read from a
CSV or Excel file, or made as *All combinations* of the values given for each
parameter. Each run is checked as it would be made (the input check, in a thread);
below, how many runs, what is wrong, roughly how long and how much output.

*Create and queue* makes the case folders (``lagoonviz.core.campaigns``) and puts them
into the Run mode's queue.
"""

from __future__ import annotations

import html
import logging
import threading
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QGuiApplication, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QCompleter,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.campaigns import (
    Campaign,
    Checked,
    hand_changes,
    parameters,
    parse_table,
    parse_values,
    read_table_file,
)
from lagoonviz.core.run_monitor import duration
from lagoonviz.gui.theme import COLORS

log = logging.getLogger(__name__)

RED, AMBER, GREEN = "#c0392b", "#b8860b", "#2e8b57"
#: how long after the last change the runs are checked, how often the thread is asked [ms]
CHECK_AFTER, POLL = 350, 80


class _Checker:
    """The input check of a campaign's runs in a thread that touches no Qt object. A
    newer table stops the older one's check."""

    def __init__(self) -> None:
        self._version = 0
        self._thread: threading.Thread | None = None
        self.results: dict[tuple, Checked] = {}

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, campaign: Campaign) -> None:
        self._version += 1
        version, before = self._version, self._thread
        columns = tuple(c.key for c in campaign.columns)
        wanted = [
            (index, key)
            for index, row in enumerate(campaign.rows)
            if (key := (str(campaign.case), columns, tuple(row))) not in self.results
        ]
        work = Campaign(campaign.case, campaign.name, campaign.parent)
        work.columns = list(campaign.columns)
        work.rows = [list(r) for r in campaign.rows]

        def check() -> None:
            if before is not None:
                before.join()
            for index, key in wanted:
                if version != self._version:
                    return
                try:
                    self.results[key] = work.check(index)
                except Exception as error:  # noqa: BLE001 - said in the run's row
                    log.exception("the check of a run")
                    self.results[key] = Checked([str(error) or type(error).__name__])

        self._thread = threading.Thread(target=check, name="lagoon-campaign", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._version += 1

    def of(self, campaign: Campaign, index: int) -> Checked | None:
        columns = tuple(c.key for c in campaign.columns)
        return self.results.get((str(campaign.case), columns, tuple(campaign.rows[index])))


class _Table(QTableWidget):
    """The runs: pasting a block of cells from Excel, deleting rows."""

    def __init__(self, dialog: CampaignDialog) -> None:
        super().__init__()
        self.dialog = dialog

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if event.matches(QKeySequence.Paste):
            self.dialog.paste()
        elif event.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            self.dialog.delete_rows()
        else:
            super().keyPressEvent(event)


class CampaignDialog(QDialog):
    """New campaign (module doc). ``cases``: the case folders offered; ``cores``: how
    many the runs may take together (for the time)."""

    def __init__(self, cases=(), cores: int = 1, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("campaignDialog")
        self.setWindowTitle("New campaign")
        self.resize(980, 640)
        self.cores = max(cores, 1)
        self.campaign: Campaign | None = None
        self.checker = _Checker()
        self._filling = False
        self._name_typed = False

        self.case_box = QComboBox()
        self.case_box.setObjectName("campaignCase")
        self.case_box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        for case in cases:
            self.case_box.addItem(str(case), str(case))
        browse = QPushButton("Choose…")
        browse.clicked.connect(self._browse)
        self.name = QLineEdit()
        self.name.setObjectName("campaignName")
        self.name.textEdited.connect(self._name_changed)
        self.where = QLabel()
        self.where.setStyleSheet(f"color: {COLORS['dim']};")
        self.where.setWordWrap(True)
        case_row = QHBoxLayout()
        case_row.addWidget(self.case_box, 1)
        case_row.addWidget(browse)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        form.addRow("The case", case_row)
        form.addRow("Name", self.name)
        form.addRow("", self.where)

        self.choice = QComboBox()
        self.choice.setObjectName("campaignParameter")
        self.choice.setEditable(True)
        self.choice.setInsertPolicy(QComboBox.NoInsert)
        self.choice.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.choice.lineEdit().setPlaceholderText("choose or type: Wave height, N 47, B 93:2 …")
        self.choice.lineEdit().returnPressed.connect(self.add_parameter)
        self.add_button = QPushButton("Add parameter")
        self.add_button.setAutoDefault(False)
        self.add_button.clicked.connect(self.add_parameter)
        what = QHBoxLayout()
        what.addWidget(QLabel("What varies"))
        what.addWidget(self.choice, 1)
        what.addWidget(self.add_button)
        self.help = QLabel()
        self.help.setWordWrap(True)
        self.help.setStyleSheet(f"color: {COLORS['dim']};")

        self.table = _Table(self)
        self.table.setObjectName("campaignTable")
        self.table.setSelectionBehavior(QAbstractItemView.SelectItems)
        self.table.verticalHeader().setVisible(False)
        self.table.cellChanged.connect(self._cell_changed)
        header = self.table.horizontalHeader()
        header.setContextMenuPolicy(Qt.CustomContextMenu)
        header.customContextMenuRequested.connect(self._header_menu)

        self.combine_button = QPushButton("All combinations…")
        self.combine_button.setToolTip("The values of each parameter; a run for every combination")
        self.combine_button.clicked.connect(self.combine_dialog)
        self.row_button = QPushButton("Add run")
        self.row_button.clicked.connect(self.add_row)
        self.delete_button = QPushButton("Delete runs")
        self.delete_button.setToolTip("The runs of the selected cells")
        self.delete_button.clicked.connect(self.delete_rows)
        self.paste_button = QPushButton("Paste")
        self.paste_button.setToolTip(
            "A table copied in Excel; a first line of names chooses the parameters"
        )
        self.paste_button.clicked.connect(self.paste)
        self.file_button = QPushButton("From file…")
        self.file_button.setToolTip("A CSV or Excel file; its first line names the parameters")
        self.file_button.clicked.connect(self._from_file)
        tools = QHBoxLayout()
        for button in (
            self.combine_button,
            self.row_button,
            self.delete_button,
            self.paste_button,
            self.file_button,
        ):
            button.setAutoDefault(False)
            tools.addWidget(button)
        tools.addStretch(1)

        self.said = QLabel()
        self.said.setObjectName("campaignSaid")
        self.said.setWordWrap(True)
        self.said.setTextFormat(Qt.RichText)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok = self.buttons.button(QDialogButtonBox.Ok)
        self.ok.setText("Create and queue")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addLayout(what)
        layout.addWidget(self.help)
        layout.addWidget(self.table, 1)
        layout.addLayout(tools)
        layout.addWidget(self.said)
        layout.addWidget(self.buttons)

        self._later = QTimer(self)
        self._later.setSingleShot(True)
        self._later.setInterval(CHECK_AFTER)
        self._later.timeout.connect(self._check)
        self._poll = QTimer(self)
        self._poll.setInterval(POLL)
        self._poll.timeout.connect(self._checked)
        self.case_box.currentIndexChanged.connect(self._case_chosen)
        self._message = ""
        self._case_chosen()

    # --------------------------------------------------------------- the case
    def _browse(self) -> None:
        start = self.case_box.currentData() or str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "The case to vary", start)
        if folder:
            self.set_case(folder)

    def set_case(self, folder: str | Path) -> None:
        index = self.case_box.findData(str(folder))
        if index < 0:
            self.case_box.addItem(str(folder), str(folder))
            index = self.case_box.count() - 1
        self.case_box.setCurrentIndex(index)

    def _case_chosen(self, *_args) -> None:
        self.campaign, self._message = None, ""
        folder = self.case_box.currentData()
        self.choice.clear()
        if folder:
            try:
                self.campaign = Campaign(folder)
            except (OSError, ValueError) as error:
                self._message = str(error)
        if self.campaign is not None:
            known = parameters(self.campaign.case)
            for one in known:
                now = one.zero if one.zero and one.value == "0" else one.value
                self.choice.addItem(f"{one.title}   (now {now})", one.key)
                self.choice.setItemData(self.choice.count() - 1, one.help, Qt.ToolTipRole)
            if known and known[0].of_scenario:
                self.choice.insertSeparator(sum(p.of_scenario for p in known))
                text = (
                    "The first ones are of the scenario the case was made from: the grid, the "
                    "zones, the gauges and the simulated time follow them. Of the others only "
                    "the value itself changes."
                )
                kept = [c if f == "ctrl.txt" else f"control {c}" for f, c in hand_changes(folder)]
                if kept:
                    text += f" Every run keeps what was changed by hand: {', '.join(kept)}."
            else:
                text = (
                    "Only the value itself changes from run to run: the grid, the zones and the "
                    "simulated time stay as in the case."
                )
            self.help.setText(text)
            completer = QCompleter(self.choice.model(), self.choice)
            completer.setFilterMode(Qt.MatchContains)
            completer.setCaseSensitivity(Qt.CaseInsensitive)
            self.choice.setCompleter(completer)
            if not self._name_typed:
                self.name.setText(_free(self.campaign.parent, self.campaign.name))
        self.choice.setCurrentIndex(-1)
        self.choice.setEditText("")
        self._name_changed()
        self.fill()

    def _name_changed(self, *typed) -> None:
        self._name_typed = self._name_typed or bool(typed)
        if self.campaign is None:
            self.where.setText("")
            return
        self.campaign.name = self.name.text().strip()
        self.where.setText(f"A folder per run in {self.campaign.folder}")
        self._say()

    # --------------------------------------------------------------- the parameters
    def add_parameter(self, *_args) -> bool:
        if self.campaign is None:
            return False
        text = self.choice.currentText().strip()
        index = self.choice.findText(text)
        if not text:
            return False
        try:
            self.campaign.add_column(self.choice.itemData(index) if index >= 0 else text)
        except ValueError as error:
            self._message = str(error)
            self._say()
            return False
        if not self.campaign.rows:
            self.campaign.add_row()
        self._message = ""
        self.choice.setCurrentIndex(-1)
        self.choice.setEditText("")
        self.fill()
        return True

    def _header_menu(self, where) -> None:
        column = self.table.horizontalHeader().logicalIndexAt(where) - 1
        if self.campaign is None or not 0 <= column < len(self.campaign.columns):
            return
        menu = QMenu(self)
        action = menu.addAction(f"Remove {self.campaign.columns[column].label}")
        action.triggered.connect(lambda: self.remove_parameter(column))
        menu.exec(self.table.horizontalHeader().mapToGlobal(where))
        menu.deleteLater()

    def remove_parameter(self, column: int) -> None:
        self.campaign.remove_column(column)
        self.fill()

    # --------------------------------------------------------------- the runs
    def add_row(self) -> None:
        if self.campaign is not None and self.campaign.columns:
            rows = self.campaign.rows
            self.campaign.add_row(rows[-1] if rows else None)
            self.fill()
            self.table.setCurrentCell(len(rows) - 1, 1)
            self.table.setFocus()

    def delete_rows(self) -> None:
        chosen = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for row in chosen:
            del self.campaign.rows[row]
        if chosen:
            self.fill()

    def paste(self) -> None:
        self.take_text(QGuiApplication.clipboard().text())

    def take_text(self, text: str) -> None:
        """A pasted table: with a line of names a new table; else over the cells from
        the current one on, with more runs where they are missing."""
        header, rows = parse_table(text)
        if self.campaign is None or not (header or rows):
            return
        if header and not (len(header) == 1 and self.campaign.columns and not rows):
            self._take(header, rows)
            return
        if header:  # one word into one cell
            rows = [header]
        columns = self.campaign.columns
        top = max(self.table.currentRow(), 0)
        left = max(self.table.currentColumn() - 1, 0)
        if not columns or left + max(len(r) for r in rows) > len(columns):
            self._message = "Add the parameters first, or copy the line with their names too."
            self._say()
            return
        for k, row in enumerate(rows):
            while top + k >= len(self.campaign.rows):
                self.campaign.add_row()
            for n, cell in enumerate(row):
                self.campaign.rows[top + k][left + n] = cell
        self._message = ""
        self.fill()

    def _take(self, header, rows) -> None:
        try:
            self.campaign.take_table(header, rows)
            self._message = ""
        except ValueError as error:
            self._message = str(error)
        self.fill()

    def _from_file(self) -> None:
        if self.campaign is None:
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "The campaign's table",
            str(self.campaign.parent),
            "Tables (*.csv *.txt *.dat *.xlsx *.xlsm);;All files (*)",
        )
        if path:
            self.read_file(path)

    def read_file(self, path: str | Path) -> None:
        try:
            header, rows = read_table_file(path)
            if not rows:
                raise ValueError(f"{Path(path).name}: no runs found")
        except Exception as error:  # noqa: BLE001 - whatever a broken workbook raises
            self._message = str(error) or f"{Path(path).name} does not read"
            self._say()
            return
        self._take(header, rows)

    def combine_dialog(self) -> None:
        if self.campaign is None or not self.campaign.columns:
            self._message = "Add a parameter first."
            self._say()
            return
        dialog = CombineDialog(self.campaign, self)
        if dialog.exec() == QDialog.Accepted:
            self.combine(dialog.values())

    def combine(self, values: dict[str, str]) -> None:
        try:
            self.campaign.combine(values)
            self._message = ""
        except ValueError as error:
            self._message = str(error)
        self.fill()

    # --------------------------------------------------------------- the table shown
    def fill(self) -> None:
        columns = self.campaign.columns if self.campaign is not None else []
        rows = self.campaign.rows if self.campaign is not None else []
        self._filling = True
        self.table.setUpdatesEnabled(False)
        self.table.setColumnCount(len(columns) + 2 if columns else 0)
        self.table.setRowCount(len(rows))
        if columns:
            self.table.setHorizontalHeaderLabels(["Run", *(c.title for c in columns), "Check"])
            for k, one in enumerate(columns):
                item = self.table.horizontalHeaderItem(k + 1)
                item.setToolTip(f"{one.help}\nIn the case: {one.value or '-'}\nRight click: remove")
            for r, row in enumerate(rows):
                for c in (0, len(columns) + 1):
                    item = QTableWidgetItem("")
                    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                    item.setForeground(QColor(COLORS["dim"]))
                    self.table.setItem(r, c, item)
                for c, text in enumerate(row):
                    self.table.setItem(r, c + 1, QTableWidgetItem(text))
            header = self.table.horizontalHeader()
            header.setSectionResizeMode(QHeaderView.ResizeToContents)
            header.setSectionResizeMode(len(columns) + 1, QHeaderView.Stretch)
        self.table.setUpdatesEnabled(True)
        self._filling = False
        for button in (self.combine_button, self.row_button, self.delete_button):
            button.setEnabled(bool(columns))
        self._changed()

    def _cell_changed(self, row: int, column: int) -> None:
        if self._filling or not 1 <= column <= len(self.campaign.columns):
            return
        self.campaign.rows[row][column - 1] = self.table.item(row, column).text().strip()
        self._message = ""
        self._changed()

    def _changed(self) -> None:
        self.checker.stop()
        self._show_checks()
        self._later.start()

    def _check(self) -> None:
        if self.campaign is not None and self.campaign.columns and self.campaign.rows:
            self.checker.start(self.campaign)
            self._poll.start()
        self._show_checks()

    def _checked(self) -> None:
        if not self.checker.busy:
            self._poll.stop()
        self._show_checks()

    def wait(self) -> None:
        """Until the runs are checked (tests)."""
        self._later.stop()
        self._check()
        if self.checker._thread is not None:
            self.checker._thread.join()
        self._checked()

    def _show_checks(self) -> None:
        if self.campaign is None or not self.campaign.columns:
            self._say()
            return
        names, wrong = self.campaign.names(), self.campaign.problems()
        self._filling = True
        last = len(self.campaign.columns) + 1
        for row, name in enumerate(names):
            self.table.item(row, 0).setText(name)
            seen = self.checker.of(self.campaign, row)
            item = self.table.item(row, last)
            if row in wrong:
                text, colour = wrong[row], RED
            elif seen is None:
                text, colour = "…", COLORS["dim"]
            elif seen.errors:
                text, colour = "; ".join(seen.errors), RED
            elif seen.warnings:
                text, colour = "; ".join(seen.warnings), AMBER
            else:
                text, colour = "good", GREEN
            if seen is not None and row not in wrong and seen.cells and not seen.errors:
                text = f"{seen.cells:,} cells · {text}"
            item.setText(text)
            item.setToolTip(text)
            item.setForeground(QColor(colour))
        self._filling = False
        self._say(wrong)

    def _say(self, wrong: dict | None = None) -> None:
        """The line below the table: how many, what is wrong, how long, how much."""
        parts, bad = [], bool(self._message)
        campaign = self.campaign
        rows = campaign.rows if campaign is not None else []
        if self._message:
            parts.append(f"<span style='color:{RED}'>{html.escape(self._message)}</span>")
        if campaign is None:
            parts.append("Choose the case to vary.")
        elif not campaign.columns:
            parts.append("Choose what varies, then give the values of each run.")
        else:
            seen = [self.checker.of(campaign, k) for k in range(len(rows))]
            wrong = campaign.problems() if wrong is None else wrong
            errors = sum(k in wrong or bool(s and s.errors) for k, s in enumerate(seen))
            careful = sum(k not in wrong and bool(s and s.warnings) for k, s in enumerate(seen))
            text = f"<b>{len(rows)} run{'s' if len(rows) != 1 else ''}</b>"
            work = [s.work for s in seen if s is not None and s.work is not None]
            output = [s.output for s in seen if s is not None and s.output is not None]
            if rows and len(work) == len(rows):
                text += f" · roughly {duration(sum(work) / self.cores)} on {self.cores} core"
                text += "s" if self.cores != 1 else ""
            if rows and len(output) == len(rows):
                text += f" · about {_size(sum(output))} of output"
            parts.append(text)
            if errors:
                bad = True
                parts.append(
                    f"<span style='color:{RED}'>{errors} cannot run as "
                    f"{'they are' if errors > 1 else 'it is'}: see Check</span>"
                )
            if careful:
                parts.append(f"<span style='color:{AMBER}'>{careful} with a warning</span>")
            for label, codes in campaign.kept().items():
                parts.append(
                    f"<span style='color:{AMBER}'>{', '.join(codes)}: changed by hand in the "
                    f"case, so the same in every run, whatever the {label.lower()}</span>"
                )
            if any(s is None for s in seen):
                parts.append("checking …")
            if campaign.folder.exists() and campaign.name:
                bad = True
                parts.append(f"<span style='color:{RED}'>this name is taken</span>")
        self.said.setText(" · ".join(parts[:2]) + "".join(f"<br>{p}" for p in parts[2:]))
        self.ok.setEnabled(bool(rows) and not bad and bool(campaign and campaign.name))

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            return  # Return adds a parameter or ends a cell; only the button creates
        super().keyPressEvent(event)

    def done(self, result: int) -> None:
        self.checker.stop()
        self._later.stop()
        self._poll.stop()
        super().done(result)


class CombineDialog(QDialog):
    """The values of each parameter, for a run with every combination."""

    def __init__(self, campaign: Campaign, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("combineDialog")
        self.setWindowTitle("All combinations")
        self.setMinimumWidth(520)
        self.campaign = campaign
        self.edits: dict[str, QLineEdit] = {}
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        for k, one in enumerate(campaign.columns):
            there = list(dict.fromkeys(row[k] for row in campaign.rows if row[k]))
            edit = QLineEdit(", ".join(there) or one.value)
            edit.setPlaceholderText(
                ", ".join(one.options) or "0.05, 0.1, 0.15  or  1 to 3 step 0.5"
            )
            edit.textChanged.connect(self._count)
            form.addRow(one.title, edit)
            self.edits[one.key] = edit
        hint = QLabel(
            "Values with commas between them (0.05, 0.1, 0.15), a range (1 to 3 step 0.5) or "
            "a number of values (5 from 1 to 3). The last parameter changes fastest. The runs "
            "in the table are replaced."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {COLORS['dim']};")
        self.count = QLabel()
        self.count.setObjectName("combineCount")
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(hint)
        layout.addWidget(self.count)
        layout.addWidget(self.buttons)
        self._count()

    def values(self) -> dict[str, str]:
        return {key: edit.text() for key, edit in self.edits.items()}

    def _count(self, *_args) -> None:
        total, sizes, wrong = 1, [], ""
        for one in self.campaign.columns:
            try:
                found = [one.parse(v) for v in parse_values(self.edits[one.key].text())]
            except ValueError as error:
                wrong = str(error)
                break
            if not found:
                wrong = f"{one.label}: no value"
                break
            sizes.append(len(found))
            total *= len(found)
        if wrong:
            self.count.setText(f"<span style='color:{RED}'>{html.escape(wrong)}</span>")
        else:
            self.count.setText(f"{' × '.join(map(str, sizes))} = <b>{total:,} runs</b>")
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(not wrong)


def _size(n: float) -> str:
    for unit in ("B", "kB", "MB", "GB"):
        if n < 1000:
            return f"{n:.3g} {unit}"
        n /= 1000
    return f"{n:.3g} TB"


def _free(parent: Path, name: str) -> str:
    """``name``, or with a number where a folder has it already."""
    if not (parent / name).exists():
        return name
    number = 2
    while (parent / f"{name}_{number}").exists():
        number += 1
    return f"{name}_{number}"


__all__ = ["CampaignDialog", "CombineDialog"]
