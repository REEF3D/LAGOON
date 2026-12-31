# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Set-up panel: a case's input files, by task or line by line, and DIVEMesh run.

The *Guided* tab (``setup_guided``) shows the commands of both files by task (Model,
Domain and grid, Bed and terrain, ... Numerics) as forms, at a level (Basic,
Standard, Expert) and for the case's solver; the set-up's tools sit in its nodes:
*Map* places the case on the Earth (georeference, the domain on a background map,
geo.dat from a bathymetry file; ``map_setup``), *Porous* and *Solids* add, draw and
change porous structures and solids (``structures_setup``), *River* lays a river
corridor and its curvilinear grid (``corridor_setup``), *Blocks* a multi-block grid
(``multiblock_setup``), *Sea* reads the sea at the case (``sea_setup``).

Two tabs, ``control.txt`` (DIVEMesh) and ``ctrl.txt`` (REEF3D), list the commands
of each file by section (B · Boundary, P · Printer, ...). Selecting one shows what
the user guide says about it and its values, ready to change; its signs light up
in the 3D view. *Add* finds any command of the program by number or by words
("wave gauge"), *Remove* takes a line out, and *Text* edits the file as text.
Every change is a command of the session (undo, script); the files are written
with *Save*. *Run DIVEMesh* saves control.txt and runs DIVEMesh in the case folder,
its output in the last tab; its grid, solids and bed then show in the set-up.
"""

from __future__ import annotations

import html
import logging
import math
from pathlib import Path

from PySide6.QtCore import QProcess, QSettings, QStringListModel, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFontDatabase, QKeySequence, QShortcut, QTextCursor
from PySide6.QtWidgets import (
    QComboBox,
    QCompleter,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QTextBrowser,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.block_files import STRUCTURES, TRANSPORT, VEGETATION
from lagoonviz.core.data.controlfile import CommandInfo, catalog_for, format_value
from lagoonviz.core.divemesh_run import LOG, divemesh_command, find_divemesh
from lagoonviz.gui.bridge import SessionBridge
from lagoonviz.gui.panels.blockfiles_setup import BlockFileTab, SubgridTab
from lagoonviz.gui.panels.coral_setup import CoralTab
from lagoonviz.gui.panels.corridor_setup import CorridorTab
from lagoonviz.gui.panels.map_setup import MapTab
from lagoonviz.gui.panels.multiblock_setup import MultiblockTab
from lagoonviz.gui.panels.refinement_setup import RefinementTab
from lagoonviz.gui.panels.sea_setup import SeaTab
from lagoonviz.gui.panels.setup_guided import TOOLS, GuidedSetup
from lagoonviz.gui.panels.setup_ready import ReadyPage
from lagoonviz.gui.panels.setup_start import WAYS, SetupStart
from lagoonviz.gui.panels.solid_builder import SolidBuilderTab
from lagoonviz.gui.panels.structures_setup import StructuresTab
from lagoonviz.gui.theme import COLORS

log = logging.getLogger(__name__)

FILES = ("control.txt", "ctrl.txt")
TITLES = {"control.txt": "control.txt · DIVEMesh", "ctrl.txt": "ctrl.txt · REEF3D"}
KEY_ROLE = Qt.UserRole
#: the "code" of a listed line that is no command (its key: (TEXT_LINE, line number))
TEXT_LINE = "#line"


def _value_problem(value: str, kind: str) -> str:
    """What is wrong with a value typed for a command ("" when nothing): empty, not a
    number, not finite, not a whole number where one is asked for."""
    text = value.strip()
    if not text:
        return "every value up to the last must be given"
    try:
        number = float(text)
    except ValueError:
        return f"{text!r} is not a number" + (
            " (a decimal point, not a comma)" if "," in text else ""
        )
    if not math.isfinite(number):
        return f"{text!r} is no finite number"
    if kind == "int" and number != int(number):
        return f"{text} is not a whole number"
    return ""


class InputEditor(QWidget):
    """One input file of the current case: its commands, the selected one's values."""

    #: (code, occurrence) of the selected line, or ("", 0)
    selected = Signal(str, int)

    def __init__(self, panel: SetupPanel, file: str):
        super().__init__(panel)
        self.panel = panel
        self.session = panel.session
        self.file = file
        self.catalog = catalog_for(file)
        self._key: tuple[str, int] = ("", 0)
        #: the line whose values the form shows, and its fields
        self._shown: tuple[str, int] | None = None
        self._fields: list[QWidget] = []
        #: the problems of the file by line number (Problem), as last listed
        self._problems: dict[int, list] = {}
        #: the text the Text page was filled with: typed changes are kept until applied
        self._loaded_text = ""

        # ---- the row of buttons: add a command, remove a line, text
        self.find = QLineEdit()
        self.find.setPlaceholderText("Add a command: its number or words (wave gauge)")
        self.find.setClearButtonEnabled(True)
        entries = [f"{c.code} · {c.title}" for c in self.catalog.commands.values()]
        self.completer = QCompleter(QStringListModel(entries, self), self)
        self.completer.setCaseSensitivity(Qt.CaseInsensitive)
        self.completer.setFilterMode(Qt.MatchContains)
        self.completer.setMaxVisibleItems(16)
        self.find.setCompleter(self.completer)
        self.completer.activated.connect(self._add_from)
        self.find.returnPressed.connect(lambda: self._add_from(self.find.text()))
        self.add_button = QPushButton("Add")
        self.add_button.setToolTip("Add the command typed beside (a new line of it)")
        self.add_button.clicked.connect(lambda: self._add_from(self.find.text()))
        self.remove_button = QPushButton("Remove")
        self.remove_button.setToolTip("Remove the selected line from the file")
        self.remove_button.clicked.connect(self.remove_selected)
        self.text_button = QToolButton()
        self.text_button.setText("Text")
        self.text_button.setCheckable(True)
        self.text_button.setToolTip("Edit the whole file as text")
        self.text_button.toggled.connect(self._show_text)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.find, 1)
        row.addWidget(self.add_button)
        row.addWidget(self.remove_button)
        row.addWidget(self.text_button)

        # ---- the commands, by section, and the selected one's values
        self.tree = QTreeWidget()
        self.tree.setObjectName(f"commands_{file.split('.')[0]}")
        self.tree.setHeaderLabels(["Command", "Values"])
        self.tree.setRootIsDecorated(True)
        self.tree.setUniformRowHeights(True)
        self.tree.itemSelectionChanged.connect(self._on_select)
        self.tree.itemActivated.connect(lambda _item, _column: self._focus_first_field())
        # Delete or Backspace on a line: it goes (undo brings it back)
        for keys in (QKeySequence.Delete, QKeySequence(Qt.Key_Backspace)):
            shortcut = QShortcut(keys, self.tree)
            shortcut.setContext(Qt.WidgetShortcut)
            shortcut.activated.connect(self.remove_selected)
        self.problems = QLabel()
        self.problems.setWordWrap(True)
        self.next_problem = QToolButton()
        self.next_problem.setText("Next problem")
        self.next_problem.setToolTip("Select the next line REEF3D or DIVEMesh would stumble over")
        self.next_problem.clicked.connect(self.select_next_problem)
        problems_row = QHBoxLayout()
        problems_row.setContentsMargins(0, 0, 0, 0)
        problems_row.addWidget(self.problems, 1)
        problems_row.addWidget(self.next_problem)
        listing = QWidget()
        listing_layout = QVBoxLayout(listing)
        listing_layout.setContentsMargins(0, 0, 0, 0)
        listing_layout.addWidget(self.tree, 1)
        listing_layout.addLayout(problems_row)
        self.details = QScrollArea()
        self.details.setWidgetResizable(True)
        split = QSplitter(Qt.Vertical)
        split.addWidget(listing)
        split.addWidget(self.details)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)

        # ---- the file as text
        self.text = QPlainTextEdit()
        self.text.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.text.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.apply_text = QPushButton("Apply text")
        self.apply_text.setToolTip(
            "The text into the file (also when you leave Text); Save writes it to disk"
        )
        self.apply_text.setEnabled(False)
        self.apply_text.clicked.connect(self._apply_text)
        self.text.textChanged.connect(
            lambda: self.apply_text.setEnabled(self.text.toPlainText() != self._loaded_text)
        )
        text_page = QWidget()
        text_layout = QVBoxLayout(text_page)
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.addWidget(self.text)
        text_layout.addWidget(self.apply_text, 0, Qt.AlignRight)

        self.pages = QStackedWidget()
        self.pages.addWidget(split)
        self.pages.addWidget(text_page)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(row)
        layout.addWidget(self.pages, 1)

    # ------------------------------------------------------------- the file
    def control(self):
        """The file being edited (None without a case)."""
        case = self.panel.case_id
        if not case or case not in self.session.scene:
            return None
        try:
            return self.session.input_file(self.file, case)
        except (OSError, ValueError):
            return None

    def refresh(self) -> None:
        """The list again from the file, the selection kept."""
        control = self.control()
        key = self._key
        self.tree.blockSignals(True)
        self.tree.clear()
        if control is None:
            self.tree.blockSignals(False)
            self._problems = {}
            self._show_problem_count()
            self._show_details(None, None)
            return
        problems: dict[int, list] = {}
        try:
            found_problems = self.catalog.check(control, self.panel.solver())
        except Exception:  # noqa: BLE001 - a check that fails lists nothing, the file shows
            log.exception("%s: its check failed", self.file)
            found_problems = []
        for problem in found_problems:
            problems.setdefault(problem.line, []).append(problem)
        self._problems = problems
        sections: dict[str, QTreeWidgetItem] = {}
        counts: dict[str, int] = {}
        chosen = None
        for number, line in enumerate(control.lines, start=1):
            if line.code is None:
                if number in problems:  # text the program would stumble over: listed
                    section = sections.get("")
                    if section is None:
                        section = QTreeWidgetItem(["Not a command", ""])
                        section.setFlags(Qt.ItemIsEnabled)
                        self.tree.addTopLevelItem(section)
                        sections[""] = section
                    entry = QTreeWidgetItem([f"line {number}", line.text.strip()])
                    entry.setData(0, KEY_ROLE, (TEXT_LINE, number))
                    entry.setData(1, KEY_ROLE, number)
                    for column in (0, 1):
                        entry.setForeground(column, QBrush(QColor("#e5484d")))
                    entry.setToolTip(0, "\n".join(p.message for p in problems[number]))
                    section.addChild(entry)
                    if (TEXT_LINE, number) == key:
                        chosen = entry
                continue
            letter = line.code.split()[0]
            section = sections.get(letter)
            if section is None:
                title = self.catalog.sections.get(letter, "")
                section = QTreeWidgetItem([f"{letter} · {title}" if title else letter, ""])
                section.setFlags(Qt.ItemIsEnabled)
                self.tree.addTopLevelItem(section)
                sections[letter] = section
            occurrence = counts.get(line.code, 0)
            counts[line.code] = occurrence + 1
            info = self.catalog.get(line.code)
            label = line.code + (f" · {info.title}" if info and info.title else "")
            if info is not None and info.repeat:
                label += f"  #{occurrence + 1}"
            entry = QTreeWidgetItem([label, " ".join(line.values)])
            entry.setData(0, KEY_ROLE, (line.code, occurrence))
            entry.setData(1, KEY_ROLE, number)  # its line in the file
            tip = info.text if info is not None else "Not a command of " + self.catalog.program
            found = problems.get(number, [])
            if found:
                colour = "#e5484d" if any(p.level == "error" for p in found) else "#d9822b"
                for column in (0, 1):
                    entry.setForeground(column, QBrush(QColor(colour)))
                tip = "\n".join(p.message for p in found) + ("\n\n" + tip if tip else "")
            entry.setToolTip(0, tip)
            entry.setToolTip(1, line.text)
            section.addChild(entry)
            if (line.code, occurrence) == key:
                chosen = entry
        self.tree.expandAll()
        self.tree.resizeColumnToContents(0)
        self._show_problem_count()
        if chosen is not None:
            self.tree.setCurrentItem(chosen)
        self.tree.blockSignals(False)
        if chosen is not None:
            if self._shown == key and self._fields:
                self._update_fields(*key)  # in place: the field being typed in keeps focus
            else:
                self._show_details(*key)
        else:
            self._key = ("", 0)
            self._show_details(None, None)
        if self.text_button.isChecked() and not self.text.hasFocus() and not self._text_changed():
            self._load_text(control.text())

    # ------------------------------------------------------------- selection
    def _on_select(self) -> None:
        items = self.tree.selectedItems()
        key = items[0].data(0, KEY_ROLE) if items else None
        if not key:
            self._key = ("", 0)
            self._show_details(None, None)
        else:
            self._key = (str(key[0]), int(key[1]))
            self._show_details(*self._key)
        self.selected.emit(*(("", 0) if self._key[0] == TEXT_LINE else self._key))

    def select_line(self, number: int) -> bool:
        """Select the listed line ``number`` of the file (1 = the first); False when
        it is not listed (an empty line, a comment)."""
        for top in range(self.tree.topLevelItemCount()):
            section = self.tree.topLevelItem(top)
            for n in range(section.childCount()):
                entry = section.child(n)
                if entry.data(1, KEY_ROLE) == number:
                    self.tree.setCurrentItem(entry)
                    self.tree.scrollToItem(entry)
                    return True
        return False

    def select(self, code: str, occurrence: int = 0) -> None:
        self._key = (code, occurrence)
        self.refresh()
        self.selected.emit(*self._key)

    def _show_details(self, code: str | None, occurrence: int | None) -> None:
        """The selected line: what it is, its values to change, what the guide says."""
        body = QWidget()
        form = QFormLayout(body)
        self._fields = []
        control = self.control()
        self._shown = (code, occurrence) if code is not None else None
        if code is None or control is None:
            hint = QLabel("Select a command to see and change its values.")
            hint.setEnabled(False)
            hint.setWordWrap(True)
            form.addRow(hint)
            self.details.setWidget(body)
            self.remove_button.setEnabled(False)
            return
        self.remove_button.setEnabled(True)
        if code == TEXT_LINE:  # a line that is no command: what is wrong with it
            number = int(occurrence)
            text = control.lines[number - 1].text.strip() if number <= len(control.lines) else ""
            title = QLabel(f"<b>Line {number}</b>: {html.escape(text)}")
            title.setWordWrap(True)
            form.addRow(title)
            for problem in self._problems.get(number, []):
                note = QLabel(problem.message)
                note.setWordWrap(True)
                note.setStyleSheet("color: #e5484d;")
                form.addRow(note)
            hint = QLabel("Remove takes the line out; in Text, // before it makes it a comment.")
            hint.setWordWrap(True)
            hint.setEnabled(False)
            form.addRow(hint)
            self.details.setWidget(body)
            return
        info = self.catalog.get(code)
        lines = control.entries(code)
        values = lines[occurrence].values if occurrence < len(lines) else []
        title = QLabel(f"<b>{info.label() if info else code}</b>")
        title.setWordWrap(True)
        form.addRow(title)
        for problem in self._problems_of(code, occurrence):
            colour = "#e5484d" if problem.level == "error" else "#d9822b"
            note = QLabel(problem.message)
            note.setWordWrap(True)
            note.setStyleSheet(f"color: {colour};")
            form.addRow(note)
        if info is None:
            note = QLabel(f"Not a command of {self.catalog.program}: it is ignored.")
            note.setWordWrap(True)
            form.addRow(note)
        names = info.names() if info else [f"value {i + 1}" for i in range(len(values))]
        count = len(names) if info and info.count else max(len(values), len(names))
        kinds = info.kinds(count) if info else ["double"] * count
        for index in range(count):
            name = names[index] if index < len(names) else f"value {index + 1}"
            value = values[index] if index < len(values) else ""
            default = info.default[index] if info and index < len(info.default) else ""
            field = self._field(info, value, default, kinds[index], count)
            self._fields.append(field)
            form.addRow(name or "value", field)
        if info is not None and info.repeat:
            again = QPushButton("Add another")
            again.setToolTip(f"One more line of {code} (another one of these)")
            again.clicked.connect(lambda: self._add_line(code, values))
            form.addRow("", again)
        if info is not None:
            facts = []
            if info.default_text or info.default:
                facts.append("Default: " + (info.default_text or " ".join(info.default)))
            if info.modules:
                names = {"S": "SFLOW", "F": "FNPF", "N": "NHFLOW", "C": "CFD"}
                facts.append("Used by: " + ", ".join(names[m] for m in info.modules))
            if info.repeat:
                facts.append("May be given several times, one line each")
            if facts:
                fact = QLabel("\n".join(facts))
                fact.setWordWrap(True)
                fact.setEnabled(False)
                form.addRow(fact)
            if info.text:
                text = QLabel(info.text)
                text.setWordWrap(True)
                text.setTextInteractionFlags(Qt.TextSelectableByMouse)
                form.addRow(text)
        self.details.setWidget(body)

    def _update_fields(self, code: str, occurrence: int) -> None:
        """The form's fields from the file again (after an edit, an undo)."""
        control = self.control()
        lines = control.entries(code) if control is not None else []
        values = lines[occurrence].values if occurrence < len(lines) else []
        for index, field in enumerate(self._fields):
            value = values[index] if index < len(values) else ""
            if field.hasFocus():
                continue
            field.blockSignals(True)
            if isinstance(field, QComboBox):
                found = field.findData(value)
                if found >= 0:
                    field.setCurrentIndex(found)
                else:
                    field.setEditText(value)
            else:
                field.setText(value)
            field.blockSignals(False)

    def _field(self, info: CommandInfo | None, value: str, default: str, kind: str, count: int):
        if info is not None and info.options and count == 1:
            box = QComboBox()
            box.setEditable(True)  # a value the guide does not list can still be typed
            for key, label in info.options.items():
                box.addItem(f"{key} · {label}", key)
            index = box.findData(value)
            if index >= 0:
                box.setCurrentIndex(index)
            else:
                box.setEditText(value)
            box.activated.connect(lambda _i: self._commit())
            box.lineEdit().editingFinished.connect(self._commit)
            return box
        edit = QLineEdit(value)
        if default:
            edit.setPlaceholderText(default)
        edit.setToolTip("An integer" if kind == "int" else "A number")
        edit.editingFinished.connect(self._commit)
        return edit

    def _field_values(self) -> list[str]:
        """The values in the form: a choice's value ("2" of "2 · SFLOW"), or as typed."""
        return [
            (field.currentText() if isinstance(field, QComboBox) else field.text())
            .split("·")[0]
            .strip()
            for field in self._fields
        ]

    # ------------------------------------------------------------- edits
    def _commit(self) -> None:
        """The values of the form into the file (a command of the session)."""
        code, occurrence = self._key
        control = self.control()
        if not code or control is None:
            return
        values = self._field_values()
        while values and not values[-1]:
            values.pop()  # trailing empty fields: not given
        info = self.catalog.get(code)
        kinds = info.kinds(len(values)) if info else ["double"] * len(values)
        numbers = []
        for index, (value, kind) in enumerate(zip(values, kinds, strict=False)):
            problem = _value_problem(value, kind)
            if problem:
                self._mark(index, problem)
                self.panel.status(f"{code}, {self._field_name(index)}: {problem}", error=True)
                return
            numbers.append(float(value))
        self._mark(None)
        lines = control.entries(code)
        if occurrence < len(lines) and lines[occurrence].numbers() == numbers:
            return
        texts = [format_value(n, k) for n, k in zip(numbers, kinds, strict=False)]
        self.session.set_input(self.file, code, texts, occurrence, case=self.panel.case_id)

    def _add_from(self, text: str) -> None:
        text = str(text).split("·")[0].strip()
        if not text:
            return
        found = self.catalog.search(text, self.panel.solver())
        info = found[0] if found else None
        if info is None:
            self.panel.status(f"No {self.catalog.program} command matches {text!r}", error=True)
            return
        control = self.control()
        if control is None:
            return
        if info.code in control and not info.repeat:
            self.select(info.code, 0)  # given once only: show the one there is
            self.panel.status(f"{info.code} is in the file already: change its values")
            self.find.clear()
            return
        values = list(info.default) if info.default else ["0"] * (info.count or 1)
        self._add_line(info.code, values)
        self.find.clear()

    def _add_line(self, code: str, values) -> None:
        occurrence = self.session.add_input(self.file, code, list(values), case=self.panel.case_id)
        self.select(code, occurrence)

    def remove_selected(self) -> None:
        code, occurrence = self._key
        control = self.control()
        if code == TEXT_LINE and control is not None:  # a line that is no command
            lines = control.text().splitlines(keepends=True)
            number = int(occurrence)
            if 1 <= number <= len(lines):
                del lines[number - 1]
                self.session.set_input_text(self.file, "".join(lines), case=self.panel.case_id)
            self._key = ("", 0)
            self.refresh()
            self.selected.emit("", 0)
            return
        if code:
            self.session.remove_input(self.file, code, occurrence, case=self.panel.case_id)
            self._key = ("", 0)
            self.refresh()
            self.selected.emit("", 0)

    def _show_text(self, on: bool) -> None:
        control = self.control()
        if not on and self.text.toPlainText() != self._loaded_text:
            self._apply_text()  # leaving the text: what was typed goes into the file
        self.pages.setCurrentIndex(1 if on else 0)
        if on and control is not None:
            self._load_text(control.text())

    def _load_text(self, text: str) -> None:
        self._loaded_text = text
        self.text.setPlainText(text)
        self.apply_text.setEnabled(False)

    def _text_changed(self) -> bool:
        """Typed in the Text page and not applied yet."""
        return self.text_button.isChecked() and self.text.toPlainText() != self._loaded_text

    def _apply_text(self) -> None:
        if self.control() is None:
            return
        text = self.text.toPlainText()
        try:
            self.session.set_input_text(self.file, text, case=self.panel.case_id)
        except (OSError, ValueError) as error:
            self.panel.status(f"{self.file}: the text not taken ({error})", error=True)
            return
        self._loaded_text = text
        self.apply_text.setEnabled(False)
        self.panel.status(f"{self.file}: the text taken (Save writes it)")

    # ------------------------------------------------------------- problems
    def _problems_of(self, code: str, occurrence: int) -> list:
        """The problems of the selected line (code, occurrence)."""
        control = self.control()
        if control is None:
            return []
        count = 0
        for number, line in enumerate(control.lines, start=1):
            if line.code == code:
                if count == occurrence:
                    return list(self._problems.get(number, []))
                count += 1
        return []

    def _show_problem_count(self) -> None:
        found = [p for ps in self._problems.values() for p in ps]
        errors = sum(p.level == "error" for p in found)
        notes = len(found) - errors
        parts = []
        if errors:
            parts.append(f"{errors} error{'s' if errors != 1 else ''}")
        if notes:
            parts.append(f"{notes} warning{'s' if notes != 1 else ''}")
        if parts:
            self.problems.setText(", ".join(parts) + " (in colour above)")
            colour = "#e5484d" if errors else "#d9822b"
            self.problems.setStyleSheet(f"color: {colour};")
        else:
            self.problems.setText("No problems found" if self.control() is not None else "")
            self.problems.setStyleSheet("")
        self.next_problem.setEnabled(bool(found))

    def select_next_problem(self) -> None:
        """The next line with a problem after the selected one (round to the first)."""
        entries = []
        for top in range(self.tree.topLevelItemCount()):
            section = self.tree.topLevelItem(top)
            for n in range(section.childCount()):
                entry = section.child(n)
                number = entry.data(1, KEY_ROLE)
                if number in self._problems:
                    entries.append((int(number), entry))
        if not entries:
            return
        entries.sort(key=lambda pair: pair[0])
        current = self.tree.currentItem()
        at = current.data(1, KEY_ROLE) if current is not None else None
        after = [e for n, e in entries if at is None or n > int(at)]
        self.tree.setCurrentItem((after or [entries[0][1]])[0])

    # ------------------------------------------------------------- the form
    def _field_name(self, index: int) -> str:
        code = self._key[0]
        info = self.catalog.get(code)
        names = info.names() if info else []
        return names[index] if index < len(names) and names[index] else f"value {index + 1}"

    def _mark(self, index: int | None, problem: str = "") -> None:
        """The field ``index`` marked as not taken (its problem as its tip), the
        others plain; None: all plain."""
        for number, field in enumerate(self._fields):
            bad = number == index
            if field.property("tip") is None:
                field.setProperty("tip", field.toolTip())  # its own tip, kept
            field.setStyleSheet("border: 1px solid #e5484d;" if bad else "")
            field.setToolTip(problem if bad else str(field.property("tip")))

    def _focus_first_field(self) -> None:
        if self._fields:
            self._fields[0].setFocus()
            if isinstance(self._fields[0], QLineEdit):
                self._fields[0].selectAll()


#: said with no case open
NO_CASE = "No case is open: start a new one, or open one."


class SetupPanel(QWidget):
    """The set-up of the current case: its input files and DIVEMesh (module doc)."""

    def __init__(
        self, bridge: SessionBridge, settings: QSettings | None = None, parent=None
    ) -> None:
        super().__init__(parent)
        self.setObjectName("setupPanel")
        self.bridge = bridge
        self.session = bridge.session
        self.settings = settings if settings is not None else QSettings()
        self.case_id = ""
        self.process: QProcess | None = None
        self._log_file = None

        self.case_box = QComboBox()
        self.case_box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.case_box.setMinimumContentsLength(12)
        self.case_box.currentIndexChanged.connect(self._case_chosen)
        #: start another case (its menu: :meth:`offer_starts`)
        self.new_button = QPushButton("New")
        self.new_button.setObjectName("setupNew")
        self.new_button.setToolTip("Start a new case")
        self.new_button.setEnabled(False)
        self.save_button = QPushButton("Save")
        self.save_button.setToolTip("Write the edited input files of the case")
        self.save_button.clicked.connect(self.save)
        self.run_button = QPushButton("Run DIVEMesh")
        self.run_button.setToolTip(
            "Save control.txt and run DIVEMesh in the case folder: the grid, solids and bed"
        )
        self.run_button.clicked.connect(
            lambda: self.stop_divemesh() if self.process is not None else self.run_divemesh()
        )
        self.check_button = QPushButton("Check")
        self.check_button.setToolTip(
            "Check the input before a run: ctrl.txt and control.txt together, DIVEMesh's "
            "grid for them, and what the run will cost"
        )
        self.check_button.clicked.connect(lambda: self.check_input())
        top = QHBoxLayout()
        top.setContentsMargins(4, 4, 4, 0)
        top.addWidget(QLabel("Case"))
        top.addWidget(self.case_box, 1)
        top.addWidget(self.new_button)
        top.addWidget(self.save_button)
        top.addWidget(self.run_button)
        top.addWidget(self.check_button)
        self.map_button = QPushButton("Map")
        self.map_button.setObjectName("setupMap")
        self.map_button.setToolTip(
            "The Map tool: find the place, georeference the case, draw its domain on a "
            "background map (Guided › Bed and terrain › Map and bathymetry)"
        )
        self.map_button.clicked.connect(lambda: self.show_tool(self.map_tab))
        top.addWidget(self.map_button)
        self.top = top

        self.tabs = QTabWidget()
        # arrows when the panel is narrow (macOS would make it as wide as all tabs)
        self.tabs.setUsesScrollButtons(True)
        self.tabs.tabBar().setExpanding(False)
        self.editors = {name: InputEditor(self, name) for name in FILES}
        for name, editor in self.editors.items():
            editor.selected.connect(lambda code, n, f=name: self._highlight(f, code, n))
        # the tools: shown in the Guided tab's nodes (TOOLS)
        self.porous_tab = StructuresTab(self, "porous")
        self.solids_tab = StructuresTab(self, "solid")
        self.builder_tab = SolidBuilderTab(self)
        self.hydraulic_tab = BlockFileTab(self, STRUCTURES)
        self.plants_tab = BlockFileTab(self, VEGETATION)
        self.transport_tab = BlockFileTab(self, TRANSPORT)
        self.subgrid_tab = SubgridTab(self)
        self.refinement_tab = RefinementTab(self)
        self.river_tab = CorridorTab(self)
        self.blocks_tab = MultiblockTab(self)
        self.map_tab = MapTab(self)
        self.sea_tab = SeaTab(self)
        self.coral_tab = CoralTab(self)
        self.ready_tab = ReadyPage(self)
        for tab in self.tools():
            tab.message.connect(self.status)
        self.guided = GuidedSetup(self)
        for node, name in TOOLS.items():
            self.guided.add_tool(node, getattr(self, name))
        self.tabs.addTab(self.guided, "Guided")
        for name, editor in self.editors.items():
            self.tabs.addTab(editor, TITLES[name])
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.log.setPlaceholderText("DIVEMesh's output appears here when it runs.")
        self.tabs.addTab(self.log, "DIVEMesh")
        self.tabs.currentChanged.connect(self._tab_changed)

        self.message = QLabel()
        self.message.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        #: with no case: how to start one, instead of settings that belong to none
        self.start_page = SetupStart()
        self.pages = QStackedWidget()
        self.pages.addWidget(self.start_page)
        self.pages.addWidget(self.tabs)
        layout.addWidget(self.pages, 1)
        layout.addWidget(self.message)

        self._tool_first = False
        self._due = False  # cases came or went while more was coming
        bridge.sceneChanged.connect(self._on_scene)
        self._fill_cases()

    def offer_starts(self, actions: dict) -> None:
        """The window's actions that start or open a case (``setup_start.WAYS``): for the page
        shown with no case, and in the *New* button's menu."""
        self.start_page.offer(actions)
        menu = QMenu(self.new_button)
        for key, words, about in WAYS:
            if key in actions and key not in ("open", "first run"):
                entry = menu.addAction(words)
                entry.setToolTip(about)
                entry.triggered.connect(lambda _c=False, a=actions[key]: a.trigger())
        self.new_button.setMenu(menu)
        self.new_button.setEnabled(True)

    def add_action_button(self, action) -> QToolButton:
        """A button for a window's action at the end of the top row (Wide set-up)."""
        button = QToolButton()
        button.setDefaultAction(action)
        button.setObjectName("setup_" + action.text().replace("&", "").replace(" ", "_").lower())
        self.top.addWidget(button)
        return button

    # ------------------------------------------------------------- cases
    def solver(self) -> str:
        setup = self.session.data.case_setup(self.case_id) if self.case_id else None
        return setup.solver if setup is not None else ""

    def _fill_cases(self) -> None:
        cases = [(i.name, i.id) for i in self.session.scene if i.kind == "case"]
        box = self.case_box
        box.blockSignals(True)
        box.clear()
        for name, item_id in cases:
            box.addItem(name, item_id)
        index = box.findData(self.case_id)
        if index < 0 and cases:
            index = 0
        box.setCurrentIndex(index)
        box.blockSignals(False)
        self.case_id = box.currentData() or ""
        self.refresh()

    def _case_chosen(self, _index: int) -> None:
        self.case_id = self.case_box.currentData() or ""
        self.refresh()

    def refresh(self) -> None:
        has_case = bool(self.case_id)
        self._tool_first = self._tool_first and not has_case
        shown = self.tabs if has_case or self._tool_first else self.start_page
        self.pages.setCurrentWidget(shown)
        for editor in self.editors.values():
            editor.setEnabled(has_case)
            editor.refresh()
        modified = self.session.inputs_modified(self.case_id) if has_case else []
        for name, editor in self.editors.items():
            self.tabs.setTabText(
                self.tabs.indexOf(editor), TITLES[name] + (" *" if name in modified else "")
            )
        self.save_button.setEnabled(bool(modified))
        if hasattr(self, "solids_tab"):
            self.porous_tab.refresh()
            self.solids_tab.refresh()
            self.builder_tab.refresh()
            self.refinement_tab.refresh()
            for tab in (*self.block_file_tabs(), self.subgrid_tab):
                tab.refresh()
        if hasattr(self, "river_tab"):
            self.river_tab.refresh()
        if hasattr(self, "blocks_tab"):
            self.blocks_tab.refresh()
        if hasattr(self, "map_tab"):
            self.map_tab.refresh()
        if hasattr(self, "sea_tab"):
            self.sea_tab.refresh()
        if hasattr(self, "coral_tab"):
            self.coral_tab.refresh()
        if hasattr(self, "guided"):
            self.guided.refresh()
        if hasattr(self, "ready_tab") and self.ready_tab.isVisible():
            self.ready_tab.refresh()
        running = self.process is not None
        self.run_button.setEnabled(has_case or running)
        self.check_button.setEnabled(has_case)
        self.run_button.setText("Stop DIVEMesh" if running else "Run DIVEMesh")
        self.run_button.setToolTip(
            "DIVEMesh is running: stop it (what it wrote so far stays)"
            if running
            else "Save control.txt and run DIVEMesh in the case folder: the grid, solids and bed"
        )
        if not has_case:
            self.status(NO_CASE)
        elif self.message.text() in ("", NO_CASE):
            self._describe()

    def check_input(self):
        """The input check of the case in a window (lagoonviz.core.input_check)."""
        if not self.case_id:
            return None
        try:
            report = self.session.check_input(self.case_id)
        except (OSError, ValueError) as error:
            self.status(str(error), error=True)
            return None
        unsaved = self.session.inputs_modified(self.case_id)
        dialog = InputCheckDialog(report, unsaved, self)
        dialog.lineChosen.connect(self.show_line)
        self.status(f"Input check: {report.summary()}", error=not report.ok)
        dialog.show()
        self._check_dialog = dialog  # kept while it is open
        return report

    def show_line(self, file: str, number: int) -> None:
        """The editor of ``file`` with its line ``number`` selected (an input check's
        finding clicked); a line of coral.txt: its part in the CORAL page."""
        if file == "coral.txt":
            self.show_tool(self.coral_tab)
            if not self.coral_tab.select_line(number):
                self.status(f"{file}, line {number}")
            return
        editor = self.editors.get(file)
        if editor is None:
            return
        if editor.text_button.isChecked():
            editor.text_button.setChecked(False)
        self.tabs.setCurrentWidget(editor)
        if not editor.select_line(number):
            self.status(f"{file}, line {number}: not a command (see Text)")

    def _describe(self) -> None:
        setup = self.session.data.case_setup(self.case_id)
        if setup is None:
            self.status("No input files yet: add commands and save to write them.")
            return
        facts = setup.describe().split("\n")[1:4]
        self.status(" · ".join(f.strip() for f in facts))

    def status(self, text: str, error: bool = False) -> None:
        colour = "#e5484d" if error else COLORS["dim"]
        self.message.setStyleSheet(f"color: {colour};")
        self.message.setText(text)

    def _on_scene(self, event: str, item_id: str) -> None:
        if self.bridge.more_coming:
            self._due = self._due or event in ("added", "removed", "reset")
            return
        due, self._due = self._due, False
        if (
            due
            or event in ("added", "removed", "reset")
            or (
                event == "changed"
                and item_id in self.session.scene
                and self.session.scene.get(item_id).kind == "case"
            )
        ):
            self._fill_cases()
        elif event == "inputs" and item_id == self.case_id:
            self.message.clear()
            self.refresh()

    def _highlight(self, file: str, code: str, occurrence: int) -> None:
        if self.case_id:
            self.session.data.set_highlight(self.case_id, file, code, occurrence)

    def tools(self) -> list[QWidget]:
        """The set-up's tools (Porous, Solids, Build a solid, hydraulic structures, plants, water
        quality, Subgrid, Refinement, River, Blocks, Map, Sea, CORAL)."""
        return [
            self.porous_tab,
            self.solids_tab,
            self.builder_tab,
            *self.block_file_tabs(),
            self.subgrid_tab,
            self.refinement_tab,
            self.river_tab,
            self.blocks_tab,
            self.map_tab,
            self.sea_tab,
            self.coral_tab,
            self.ready_tab,
        ]

    def block_file_tabs(self) -> list[BlockFileTab]:
        """Hydraulic structures, plants, water quality and mud (their .dat files)."""
        return [self.hydraulic_tab, self.plants_tab, self.transport_tab]

    def show_tool(self, tool: QWidget) -> None:
        """The Guided tab at the node of a tool (``self.map_tab`` ...)."""
        self._tool_first = not self.case_id  # (the map helps to start a case, too)
        self.pages.setCurrentWidget(self.tabs)
        self.tabs.setCurrentWidget(self.guided)
        node = self.guided.node_of_tool(tool)
        if node:
            self.guided.select(node)

    def tool_shown(self, tool: QWidget) -> None:
        """A tool came into sight in the Guided tab."""
        lit = (
            self.porous_tab,
            self.solids_tab,
            self.builder_tab,
            self.refinement_tab,
            self.coral_tab,
        )
        if tool in (*lit, *self.block_file_tabs()):
            tool.highlight()  # its selected structure, the CORAL structure
        elif self.case_id:
            self.session.data.set_highlight(self.case_id, "", "")
        if tool is self.map_tab and not self.case_id:
            self.map_tab.start_default()  # no case: start at Trondheim, on the map

    def current_tool(self) -> QWidget | None:
        """The tool in sight (None: another page, another tab)."""
        if self.tabs.currentWidget() is not self.guided:
            return None
        node = self.guided.current_node()
        return next((getattr(self, n) for k, n in TOOLS.items() if k == node), None)

    def _tab_changed(self, index: int) -> None:
        widget = self.tabs.widget(index)
        if widget is self.guided:
            tool = self.current_tool()
            if tool is not None:
                self.tool_shown(tool)
        elif widget not in self.editors.values() and self.case_id:
            self.session.data.set_highlight(self.case_id, "", "")

    # ------------------------------------------------------------- saving
    def save(self) -> list[Path]:
        if not self.case_id:
            return []
        try:
            written = self.session.save_inputs(self.case_id)
        except OSError as error:
            self.status(f"Not saved: {error.strerror or error} ({error.filename or ''})", True)
            self.refresh()
            return []
        if written:
            self.status("Saved " + ", ".join(p.name for p in written))
        self.refresh()
        return written

    def ask_to_save(self, parent=None) -> bool:
        """Before closing: save the edited input files of every case, or not. False:
        cancelled."""
        cases = [i.id for i in self.session.scene if i.kind == "case"]
        modified = [(c, self.session.inputs_modified(c)) for c in cases]
        modified = [(c, files) for c, files in modified if files]
        if not modified:
            return True
        names = ", ".join(f"{self.session.scene.get(c).name}: {' '.join(f)}" for c, f in modified)
        answer = QMessageBox.question(
            parent or self,
            "Edited input files",
            f"Input files have edits that are not saved ({names}). Save them?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Save,
        )
        if answer == QMessageBox.Cancel:
            return False
        if answer == QMessageBox.Save:
            for case_id, _ in modified:
                try:
                    self.session.save_inputs(case_id)
                except OSError as error:  # not closed: the edits would be lost
                    QMessageBox.warning(
                        parent or self,
                        "Edited input files",
                        f"{self.session.scene.get(case_id).name}: not saved "
                        f"({error.strerror or error}). Nothing is closed.",
                    )
                    return False
        return True

    # ------------------------------------------------------------- DIVEMesh
    def divemesh_program(self, ask: bool = True) -> Path | None:
        """The DIVEMesh program: the one chosen before, else found; else asked for."""
        saved = str(self.settings.value("divemesh/program", "") or "")
        program = find_divemesh(saved or None)
        if program is None and ask:
            chosen, _ = QFileDialog.getOpenFileName(
                self, "Where is DIVEMesh? (the DiveMESH program)", str(Path.home())
            )
            if chosen:
                program = find_divemesh(chosen)
        if program is not None:
            self.settings.setValue("divemesh/program", str(program))
        return program

    #: what run_divemesh does with a geo.dat that no longer fits, without asking (tests)
    stale_geo_dat: str | None = None

    def _ask_geo_dat(self, state: str) -> str:
        """ "remake", "run" (as it is) or "cancel"."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Run DIVEMesh")
        box.setText(f"{state[0].upper()}{state[1:]}.")
        box.setInformativeText(
            "geo.dat is in model coordinates: DIVEMesh would mesh the bed as it lay "
            "before. Make geo.dat again from the same source first?"
        )
        remake = box.addButton("Make geo.dat again, then run", QMessageBox.AcceptRole)
        run = box.addButton("Run as it is", QMessageBox.DestructiveRole)
        box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(remake)
        box.exec()
        clicked = box.clickedButton()
        return "remake" if clicked is remake else "run" if clicked is run else "cancel"

    def run_divemesh(self, check_geo_dat: bool = True) -> bool:
        """Save control.txt and run DIVEMesh on the case (in the background). A geo.dat
        made before the model was turned or moved on the map is made again first, if
        wanted."""
        if not self.case_id or self.process is not None:
            return False
        state = self.map_tab.geo_dat_state() if check_geo_dat else ""
        if state:
            answer = self.stale_geo_dat or self._ask_geo_dat(state)
            if answer == "cancel":
                return False
            if answer == "remake":
                return self.map_tab.remake_geo_dat(
                    then=lambda: self.run_divemesh(check_geo_dat=False)
                )
        folder = self.session.data.case_folder(self.case_id)
        control = self.session.input_file("control.txt", self.case_id)
        if folder is None or not control:
            self.status("The case has no control.txt: add DIVEMesh's commands first", True)
            return False
        if control.modified:
            try:
                control.write()  # DIVEMesh reads the file
            except OSError as error:
                self.status(f"control.txt not written ({error.strerror or error}): not run", True)
                return False
            self.session.scene.inputs_changed(self.case_id)
        program = self.divemesh_program()
        if program is None:
            self.status("DIVEMesh was not found: choose the DiveMESH program to run it", True)
            return False
        self.log.clear()
        self.tabs.setCurrentWidget(self.log)
        try:
            (folder / LOG).parent.mkdir(parents=True, exist_ok=True)
            self._log_file = (folder / LOG).open("w", encoding="utf-8")
        except OSError:
            self._log_file = None
        process = QProcess(self)
        process.setWorkingDirectory(str(folder))
        process.setProcessChannelMode(QProcess.MergedChannels)
        command = divemesh_command(program)
        process.setProgram(command[0])
        process.setArguments(command[1:])
        process.readyReadStandardOutput.connect(self._read_output)
        process.finished.connect(self._finished)
        process.errorOccurred.connect(self._failed)
        self.process = process
        self._running_case = self.case_id
        self.log.appendPlainText(f"$ {program}   (in {folder})")
        self.status("DIVEMesh is running…")
        process.start()
        self.refresh()
        return True

    def stop_divemesh(self) -> None:
        """Stop DIVEMesh (asked to end, then ended)."""
        if self.process is None:
            return
        self._stopping = True
        self.log.appendPlainText("Stopped.")
        self.process.terminate()
        if not self.process.waitForFinished(3000) and self.process is not None:
            self.process.kill()

    _stopping = False

    def _read_output(self) -> None:
        if self.process is None:
            return
        text = bytes(self.process.readAllStandardOutput()).decode("utf-8", "replace")
        if self._log_file is not None:
            self._log_file.write(text)
        self.log.moveCursor(QTextCursor.End)
        self.log.insertPlainText(text)
        self.log.ensureCursorVisible()

    def _finished(self, code: int, _status=None) -> None:
        self._read_output()
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        self.process = None
        case_id = self._running_case
        stopped, self._stopping = self._stopping, False
        if stopped:
            self.status("DIVEMesh stopped: what it wrote so far stays", True)
        elif code == 0 and case_id in self.session.scene:
            try:
                self.session.divemesh_done(case_id)
            except (OSError, ValueError) as error:
                self.status(f"DIVEMesh finished, but its output was not read: {error}", True)
            else:
                self.status("DIVEMesh finished: its grid, solids and bed are shown")
        else:
            self.status(f"DIVEMesh stopped with code {code}: see its output", True)
        self.refresh()

    def _failed(self, error) -> None:
        if self.process is None or error != QProcess.FailedToStart:
            return
        self.log.appendPlainText(f"DIVEMesh could not be started: {self.process.errorString()}")
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        self.process = None
        self.status("DIVEMesh could not be started (see its output)", True)
        self.refresh()


#: the colours of the findings of an input check
FINDING_COLOURS = {"error": "#c0392b", "warning": "#b8860b", "note": "#2b6fb6"}


def report_html(report, unsaved: list[str]) -> str:
    """An input check's findings (errors first; a finding in a line of a file links
    to it: ``line:<file>:<number>``) and what the run will be, as HTML."""
    rows = []
    for finding in report.problems:
        colour = FINDING_COLOURS.get(finding.level, COLORS["dim"])
        where = f"<code>{html.escape(finding.where)}</code>"
        file, _, line = finding.where.partition(":")
        if file in (*FILES, "coral.txt") and line.isdigit():
            where = f'<a href="line:{file}:{line}">{where}</a>'
        rows.append(
            f'<tr><td style="color:{colour}"><b>{finding.level}</b></td>'
            f"<td>{where}</td>"
            f"<td>{html.escape(finding.message)}</td></tr>"
        )
    facts = "".join(
        f'<tr><td style="color:{COLORS["dim"]}">{html.escape(name)}</td>'
        f"<td>{html.escape(value)}</td></tr>"
        for name, value in report.facts
    )
    note = (
        f"<p><i>Not saved yet, not checked: {html.escape(', '.join(unsaved))}. "
        "Save to check them.</i></p>"
        if unsaved
        else ""
    )
    return (
        f"<p><b>{html.escape(report.summary())}</b> ({html.escape(report.solver)})</p>"
        + note
        + (f'<table cellspacing="6">{"".join(rows)}</table>' if rows else "")
        + (f'<h4>The run</h4><table cellspacing="6">{facts}</table>' if facts else "")
    )


class InputCheckDialog(QDialog):
    """The findings of an input check, errors first, and what the run will cost. A
    finding in a line of an input file is a link to it (``lineChosen``)."""

    lineChosen = Signal(str, int)

    COLOURS = FINDING_COLOURS

    def __init__(self, report, unsaved: list[str], parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Input check")
        self.resize(640, 420)
        self.report = report
        view = QTextBrowser()
        view.setOpenLinks(False)
        view.anchorClicked.connect(self._chosen)
        self.view = view
        view.setHtml(report_html(report, unsaved))
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        if any(":" in f.where for f in report.problems):
            hint = QLabel("Click a file's line to go to it.")
            hint.setEnabled(False)
        else:
            hint = QLabel("")
        buttons = QHBoxLayout()
        buttons.addWidget(hint)
        buttons.addStretch(1)
        buttons.addWidget(close)
        layout = QVBoxLayout(self)
        layout.addWidget(view)
        layout.addLayout(buttons)

    def _chosen(self, url) -> None:
        text = url.toString()
        if text.startswith("line:"):
            _, file, number = text.split(":", 2)
            if number.isdigit():
                self.lineChosen.emit(file, int(number))
