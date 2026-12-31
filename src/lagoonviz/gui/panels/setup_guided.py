# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The Guided tab of the set-up: the input files by task, not by key.

On the left the task tree of ``lagoonviz.core.data.gui_schema`` (Model, Domain and
grid, Bed and terrain, ... Numerics), on the right the selected node's commands as a
form: a title in words, its values with their names and defaults, a choice from its
list, a table for what may be given several times (gauges, solids). Above the tree:
*Level* (Basic: what a first run needs; Standard; Expert: the numerical details) and
a search for any command by words or by its key. The solver of the case (A 10)
leaves out what it does not use; a module that is off (floating bodies without
X 10) shows only its switch. A command already in a file is always there.

The set-up's tools sit in their nodes: *Map* in Bed and terrain › Bathymetry,
*River*, *Blocks*, *Porous*, *Solids*, *Build a solid*, the hydraulic structures, plants, water
quality and the subgrid in theirs, *Sea* in Waves, *CORAL* (a
turbine on a monopile as coral.txt) in Modules › CORAL structure. Each node page
ends with the lines it writes, so the keys stay in sight; ctrl.txt and control.txt
are what REEF3D and DIVEMesh read, and their own tabs edit them line by line. Every
change is a command of the session (undo, script), saved with *Save*.
"""

from __future__ import annotations

import html
import logging

from PySide6.QtCore import QSettings, QSize, QStringListModel, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFont, QFontDatabase
from PySide6.QtWidgets import (
    QComboBox,
    QCompleter,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.data.controlfile import CONTROL, CTRL, CommandInfo, catalog_for, format_value
from lagoonviz.core.data.gui_schema import LEVELS, UNSORTED, Entry, Given, GuiSchema
from lagoonviz.core.data.plain import counts, find, plain, value_counts, why_not
from lagoonviz.gui.theme import COLORS

log = logging.getLogger(__name__)

NODE_ROLE = Qt.UserRole
LEVEL_KEY = "setup/level"
#: nodes of the GUI only (a tool, no commands of their own): (id, title, parent, after)
EXTRA_NODES = [
    ("structures.builder", "Build a solid", "structures", "structures.solids"),
    ("waves.sea", "Sea from hindcasts", "waves", "waves.generation"),
    ("modules.coral", "CORAL structure (coral.txt)", "modules", "modules.fsi"),
    ("ready", "12 Ready to run?", "", "numerics"),
]
#: the set-up's tools by the node they sit in (attribute names of the SetupPanel)
TOOLS = {
    "bed.bathymetry": "map_tab",
    "bed.river": "river_tab",
    "grid.refinement": "refinement_tab",
    "grid.multiblock": "blocks_tab",
    "structures.porous": "porous_tab",
    "structures.solids": "solids_tab",
    "structures.builder": "builder_tab",
    "structures.hydraulic": "hydraulic_tab",
    "structures.vegetation": "plants_tab",
    "bed.subgrid": "subgrid_tab",
    "modules.transport": "transport_tab",
    "waves.sea": "sea_tab",
    "modules.coral": "coral_tab",
    "ready": "ready_tab",
}
ERROR, WARNING = "#e5484d", "#d9822b"
#: wider than this the tree is beside the page, narrower above it (the wide set-up,
#: half a laptop's window, is wider)
WIDE = 720
#: how wide a setting's name is beside its values
LABEL_WIDTH = 230


def switch_text(switch: str) -> str:
    """ "control:G 10" as "G 10 (control.txt)"."""
    if ":" in switch:
        prefix, code = switch.split(":", 1)
        return f"{code.strip()} ({'control.txt' if prefix.startswith('control') else 'ctrl.txt'})"
    return switch


def _value_problem(value: str, kind: str) -> str:
    # the set-up editor's check: one rule for what a value may be
    from lagoonviz.gui.panels.setup_editor import _value_problem as problem

    return problem(value, kind)


class KeyRow(QWidget):
    """The values of a command given once: fields (or a list to choose from), its
    key, and a button that takes it out of the file (back to the default)."""

    def __init__(self, page: GuidedSetup, entry: Entry, info: CommandInfo | None):
        super().__init__()
        self.page = page
        self.entry = entry
        self.info = info
        self.fields: list[QWidget] = []
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        count = self._count()
        names = info.names() if info else []
        default = list(info.default) if info else []
        words = plain(entry.file, entry.code)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(4)
        columns = 1 if count == 1 else 2
        for index in range(count):
            name = names[index] if index < len(names) else f"value {index + 1}"
            if words is not None:
                name = words.name(index, name)
            field = self._field(index, name, default[index] if index < len(default) else "")
            self.fields.append(field)
            unit = words.unit(index) if words is not None else ""
            grid.addWidget(_with_unit(field, unit), index // columns, index % columns)
        layout.addLayout(grid, 1)
        self.tag = QLabel(entry.code)
        self.tag.setObjectName("keyTag")
        self.tag.setToolTip(f"{entry.file}: {entry.code}")
        self.tag.setStyleSheet(f"color: {COLORS['dim']}; font-size: 10px;")
        layout.addWidget(self.tag)
        self.reset = QToolButton()
        self.reset.setText("×")
        self.reset.setToolTip(f"Take {entry.code} out of {entry.file}: its default applies")
        self.reset.clicked.connect(self._remove)
        layout.addWidget(self.reset)
        self.update_values()

    def _count(self) -> int:
        info = self.info
        if info is None:
            return max(1, len(self.page.values_of(self.entry)))
        if info.count:
            return info.count
        return max(len(info.names()), len(self.page.values_of(self.entry)), 1)

    def _field(self, index: int, name: str, default: str) -> QWidget:
        info = self.info
        if info is not None and info.options and self._count() == 1:
            box = QComboBox()
            box.setEditable(True)  # a value the guide does not list can still be typed
            box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            box.setMinimumContentsLength(8)
            box.setInsertPolicy(QComboBox.NoInsert)
            for key, label in info.options.items():
                box.addItem((label or key).rstrip(" *"), key)  # (the guide's footnote mark)
                box.setItemData(box.count() - 1, f"{info.code} {key}", Qt.ToolTipRole)
            box.lineEdit().setPlaceholderText(info.options.get(default, default))
            box.activated.connect(lambda _i: self.commit())
            box.lineEdit().editingFinished.connect(self.commit)
            return box
        edit = QLineEdit()
        edit.setPlaceholderText(
            f"{name} = {default}" if default and name != "value" else default or name
        )
        kind = info.kinds(self._count())[index] if info else "double"
        edit.setToolTip(
            f"{name}: {'an integer' if kind == 'int' else 'a number'}"
            + (f" (default {default})" if default else "")
        )
        edit.editingFinished.connect(self.commit)
        return edit

    def update_values(self) -> None:
        """The fields from the file (the one being typed in left alone)."""
        values = self.page.values_of(self.entry)
        given = self.page.is_given(self.entry)
        words = plain(self.entry.file, self.entry.code)
        self.reset.setVisible(given)
        for index, field in enumerate(self.fields):
            if words is not None and index in words.value_when:  # (a solitary wave's period)
                used = value_counts(
                    self.entry.file, self.entry.code, index, self.page.files(), self.page.solver()
                )
                holder = field.parentWidget()
                (field if holder is self else holder).setVisible(used)
            if field.hasFocus() or (isinstance(field, QComboBox) and field.lineEdit().hasFocus()):
                continue
            value = values[index] if index < len(values) else ""
            field.blockSignals(True)
            if isinstance(field, QComboBox):
                field.lineEdit().blockSignals(True)
                found = field.findData(value)
                if found >= 0:
                    field.setCurrentIndex(found)
                else:
                    field.setCurrentIndex(-1)
                    field.setEditText(value)
                field.lineEdit().blockSignals(False)
            else:
                field.setText(value)
            field.blockSignals(False)
        self._mark(None)

    def typed(self) -> list[str]:
        """The values in the fields: a choice's key, or the text typed."""
        out = []
        for field in self.fields:
            if isinstance(field, QComboBox):
                text = field.currentText().strip()
                found = field.findText(text)
                out.append(str(field.itemData(found)) if found >= 0 and text else text)
            else:
                out.append(field.text().strip())
        return out

    def commit(self) -> None:
        """The fields into the file (a command of the session); empty fields of a
        command not given yet take their defaults."""
        values = self.typed()
        default = list(self.info.default) if self.info else []
        if not any(values):
            return  # nothing typed: the file stays as it is (× takes a command out)
        values = [v or (default[i] if i < len(default) else "") for i, v in enumerate(values)]
        while values and not values[-1]:
            values.pop()
        kinds = self.info.kinds(len(values)) if self.info else ["double"] * len(values)
        numbers = []
        for index, (value, kind) in enumerate(zip(values, kinds, strict=False)):
            problem = _value_problem(value, kind)
            if problem:
                self._mark(index, problem)
                self.page.status(f"{self.entry.code}: {problem}", error=True)
                return
            numbers.append(float(value))
        self._mark(None)
        current = self.page.numbers_of(self.entry)
        if current == numbers:
            return
        texts = [format_value(n, k) for n, k in zip(numbers, kinds, strict=False)]
        self.page.write(self.entry, texts)

    def _remove(self) -> None:
        self.page.remove(self.entry)

    def _mark(self, index: int | None, problem: str = "") -> None:
        for number, field in enumerate(self.fields):
            bad = number == index
            if field.property("tip") is None:
                field.setProperty("tip", field.toolTip())
            field.setStyleSheet(f"border: 1px solid {ERROR};" if bad else "")
            field.setToolTip(problem if bad else str(field.property("tip")))


class KeyTable(QWidget):
    """A command that may be given several times (gauges, solids): a table, one
    row per line of the file."""

    def __init__(self, page: GuidedSetup, entry: Entry, info: CommandInfo | None):
        super().__init__()
        self.page = page
        self.entry = entry
        self.info = info
        names = info.names() if info else ["value"]
        self.count = info.count or len(names) if info else 1
        names = (names + [f"value {i + 1}" for i in range(len(names), self.count)])[: self.count]
        words = plain(entry.file, entry.code)
        if words is not None:
            names = [words.name(i, name) for i, name in enumerate(names)]
            units = [words.unit(i) for i in range(len(names))]
            names = [f"{n} [{u}]" if u else n for n, u in zip(names, units, strict=True)]
        self.table = QTableWidget(0, self.count)
        self.table.setObjectName(f"table_{entry.code.replace(' ', '')}")
        self.table.setHorizontalHeaderLabels([n or "value" for n in names])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.itemChanged.connect(self._changed)
        self.add_button = QPushButton("Add")
        self.add_button.setToolTip(f"One more line of {entry.code}")
        self.add_button.clicked.connect(self._add)
        self.remove_button = QPushButton("Remove")
        self.remove_button.setToolTip(f"Remove the selected line of {entry.code}")
        self.remove_button.clicked.connect(self._remove)
        tag = QLabel(entry.code)
        tag.setStyleSheet(f"color: {COLORS['dim']}; font-size: 10px;")
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.addWidget(self.add_button)
        buttons.addWidget(self.remove_button)
        buttons.addStretch(1)
        buttons.addWidget(tag)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.table)
        layout.addLayout(buttons)
        self.update_values()

    def update_values(self) -> None:
        rows = self.page.all_values_of(self.entry)
        self.table.blockSignals(True)
        self.table.setRowCount(len(rows))
        for r, values in enumerate(rows):
            for c in range(self.count):
                text = values[c] if c < len(values) else ""
                item = self.table.item(r, c)
                if item is None:
                    self.table.setItem(r, c, QTableWidgetItem(text))
                elif item.text() != text:
                    item.setText(text)
        self.table.blockSignals(False)
        header = self.table.horizontalHeader().sizeHint().height()
        rows_shown = min(max(len(rows), 1), 8)
        height = header + 22 * rows_shown + 2 * self.table.frameWidth() + 2
        self.table.setFixedHeight(height)
        self.remove_button.setEnabled(bool(rows))

    def _changed(self, item: QTableWidgetItem) -> None:
        row = item.row()
        values = []
        for c in range(self.count):
            cell = self.table.item(row, c)
            values.append(cell.text().strip() if cell is not None else "")
        while values and not values[-1]:
            values.pop()
        kinds = self.info.kinds(len(values)) if self.info else ["double"] * len(values)
        numbers = []
        for value, kind in zip(values, kinds, strict=False):
            problem = _value_problem(value, kind)
            if problem:
                item.setForeground(QBrush(QColor(ERROR)))
                item.setToolTip(problem)
                self.page.status(f"{self.entry.code}, line {row + 1}: {problem}", error=True)
                return
            numbers.append(float(value))
        texts = [format_value(n, k) for n, k in zip(numbers, kinds, strict=False)]
        self.page.write(self.entry, texts, occurrence=row)

    def _add(self) -> None:
        values = list(self.info.default) if self.info and self.info.default else ["0"] * self.count
        self.page.add(self.entry, values)

    def _remove(self) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        if not rows and self.table.rowCount():
            rows = [self.table.rowCount() - 1]
        for row in rows:
            self.page.remove(self.entry, occurrence=row)


class ToolStack(QStackedWidget):
    """The tools' pages, as large as the one shown needs: a stack takes the size of its
    largest page otherwise, and one wide tool cuts off all the others."""

    def __init__(self) -> None:
        super().__init__()
        self.currentChanged.connect(lambda _i: self.updateGeometry())

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt naming)
        page = self.currentWidget()
        return page.sizeHint() if page is not None else super().sizeHint()

    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt naming)
        page = self.currentWidget()
        if page is None:
            return super().minimumSizeHint()
        return page.minimumSizeHint().expandedTo(page.minimumSize())


class GuidedSetup(QWidget):
    """The Guided tab (module doc). ``panel`` is the SetupPanel."""

    def __init__(self, panel, schema: GuiSchema | None = None) -> None:
        super().__init__(panel)
        self.setObjectName("guidedSetup")
        self.panel = panel
        self.session = panel.session
        self.schema = schema or GuiSchema.load()
        self.settings: QSettings = panel.settings
        self.catalogs = {CTRL: catalog_for(CTRL), CONTROL: catalog_for(CONTROL)}
        self._node = ""
        self._rows: dict[tuple[str, str], QWidget] = {}
        self._shown_keys: list[tuple[str, str]] = []
        self._problems: dict[tuple[str, str], list] = {}
        self._dirty = False
        self._seen = False
        #: nodes whose settings that do not count are shown all the same
        self._all_shown: set[str] = set()

        # ---- level, solver, search
        self.level_box = QComboBox()
        self.level_box.setObjectName("guidedLevel")
        for level, tip in zip(
            LEVELS,
            (
                "What a first run needs",
                "The physics and the options most cases change",
                "Everything, the numerical details too",
            ),
            strict=True,
        ):
            self.level_box.addItem(level, level)
            self.level_box.setItemData(self.level_box.count() - 1, tip, Qt.ToolTipRole)
        level = str(self.settings.value(LEVEL_KEY, "Basic"))
        self.level_box.setCurrentIndex(max(0, self.level_box.findData(level)))
        self.level_box.setToolTip("How much of the set-up to show")
        self.level_box.currentIndexChanged.connect(self._level_changed)
        self.solver_label = QLabel()
        self.solver_label.setToolTip(
            "The solver of the case (A 10, in Model › Solver): what it does not use is left out"
        )
        self.find = QLineEdit()
        self.find.setObjectName("guidedFind")
        self.find.setPlaceholderText("Find a setting: words or its key (wave height, P 51)")
        self.find.setClearButtonEnabled(True)
        self.completer = QCompleter(QStringListModel(self._search_entries(), self), self)
        self.completer.setCaseSensitivity(Qt.CaseInsensitive)
        self.completer.setFilterMode(Qt.MatchContains)
        self.completer.setMaxVisibleItems(16)
        self.find.setCompleter(self.completer)
        self.completer.activated.connect(self.go_to_text)
        self.find.returnPressed.connect(lambda: self.go_to_text(self.find.text()))
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(QLabel("Level"))
        top.addWidget(self.level_box)
        top.addWidget(self.solver_label)
        top.addStretch(1)

        # ---- the tree
        self.tree = QTreeWidget()
        self.tree.setObjectName("guidedTree")
        self.tree.setHeaderHidden(True)
        self.tree.setColumnCount(2)
        self.tree.setRootIsDecorated(True)
        self.tree.setUniformRowHeights(True)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tree.itemSelectionChanged.connect(self._on_select)
        self._items: dict[str, QTreeWidgetItem] = {}

        # ---- the page: the node's tool above its commands
        self.heading = QLabel()
        self.heading.setWordWrap(True)
        self.tools = ToolStack()
        self.tools.addWidget(QWidget())  # no tool
        self._tool_pages: dict[str, QWidget] = {}
        self.form_area = QScrollArea()
        self.form_area.setWidgetResizable(True)
        self.unused = QLabel()
        self.unused.setObjectName("guidedUnused")
        self.unused.setWordWrap(True)
        self.unused.setStyleSheet(f"color: {COLORS['dim']}; font-size: small;")
        self.unused.linkActivated.connect(self._toggle_unused)
        self.writes = QLabel()
        self.writes.setObjectName("guidedWrites")
        self.writes.setWordWrap(True)
        self.writes.setTextInteractionFlags(Qt.TextSelectableByMouse)
        mono = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        mono.setPointSizeF(max(mono.pointSizeF() - 1, 8))
        self.writes.setFont(mono)
        self.writes.setStyleSheet(f"color: {COLORS['dim']};")
        self.page_split = QSplitter(Qt.Vertical)
        self.page_split.addWidget(self.tools)
        self.page_split.addWidget(self.form_area)
        self.page_split.setStretchFactor(0, 3)
        self.page_split.setStretchFactor(1, 2)
        self.page_split.setChildrenCollapsible(False)
        self.form_area.setMinimumHeight(90)
        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(4, 0, 0, 0)
        page_layout.addWidget(self.heading)
        page_layout.addWidget(self.page_split, 1)
        page_layout.addWidget(self.unused)
        page_layout.addWidget(self.writes)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(self.find)
        left_layout.addWidget(self.tree, 1)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(page)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 5)
        split.setSizes([190, 480])
        split.setChildrenCollapsible(False)
        self.tree.setMinimumHeight(120)
        self.tree.setMinimumWidth(150)
        self.split = split
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(top)
        layout.addWidget(split, 1)
        self._build_tree()

    # -------------------------------------------------------------- the tools
    def add_tool(self, node_id: str, widget: QWidget) -> None:
        """A tool of the set-up shown at the top of a node's page."""
        self.tools.addWidget(widget)
        self._tool_pages[node_id] = widget

    def node_of_tool(self, widget: QWidget) -> str:
        return next((n for n, w in self._tool_pages.items() if w is widget), "")

    # -------------------------------------------------------------- the files
    def files(self) -> dict:
        out = {}
        for name in (CTRL, CONTROL):
            out[name] = self._file(name)
        return out

    def _file(self, name: str):
        case = self.panel.case_id
        if not case or case not in self.session.scene:
            return None
        try:
            return self.session.input_file(name, case)
        except (OSError, ValueError):
            return None

    def is_given(self, entry: Entry) -> bool:
        file = self._file(entry.file)
        return file is not None and entry.code in file

    def values_of(self, entry: Entry, occurrence: int = 0) -> list[str]:
        file = self._file(entry.file)
        lines = file.entries(entry.code) if file is not None else []
        return list(lines[occurrence].values) if occurrence < len(lines) else []

    def all_values_of(self, entry: Entry) -> list[list[str]]:
        file = self._file(entry.file)
        return [list(line.values) for line in file.entries(entry.code)] if file is not None else []

    def numbers_of(self, entry: Entry, occurrence: int = 0):
        file = self._file(entry.file)
        lines = file.entries(entry.code) if file is not None else []
        return lines[occurrence].numbers() if occurrence < len(lines) else None

    def write(self, entry: Entry, texts: list[str], occurrence: int = 0) -> None:
        if self._file(entry.file) is None:
            self.status("Open a case first: its input files are edited here", error=True)
            return
        self.session.set_input(entry.file, entry.code, texts, occurrence, case=self.panel.case_id)

    def add(self, entry: Entry, values) -> None:
        if self._file(entry.file) is None:
            return
        self.session.add_input(entry.file, entry.code, list(values), case=self.panel.case_id)

    def remove(self, entry: Entry, occurrence: int | None = None) -> None:
        if not self.is_given(entry):
            return
        self.session.remove_input(entry.file, entry.code, occurrence, case=self.panel.case_id)

    def status(self, text: str, error: bool = False) -> None:
        self.panel.status(text, error)

    def solver(self) -> str:
        return self.panel.solver() if self._file(CTRL) is not None else ""

    # -------------------------------------------------------------- what counts
    def _used(self, entries: list[Entry], files: Given, solver: str) -> list[Entry]:
        """The entries that count with the others as they are, and those in the files."""
        return [
            e
            for e in entries
            if files.has(e.file, e.code) or counts(e.file, e.code, files.files, solver)
        ]

    def _toggle_unused(self, _link: str = "") -> None:
        self._all_shown ^= {self._node}
        self.refresh()

    def _show_unused(self, node_id: str, left: list[Entry], files: Given, solver: str) -> None:
        """Below the form: how many settings do not count here, to show or to hide."""
        self.unused.setVisible(bool(left))
        if not left:
            return
        shown = node_id in self._all_shown
        count = len(left)
        waits = [
            f"{_title(self.catalogs[e.file].get(e.code), e)} ({e.code}): with "
            + why_not(e.file, e.code, files.files, solver)
            for e in left
        ]
        what = f"{count} setting{'s' if count != 1 else ''}"
        verb = "does" if count == 1 else "do"
        self.unused.setText(
            f"{what} that {verb} not count here "
            + ("shown · <a href='#'>hide</a>" if shown else "left out · <a href='#'>show</a>")
        )
        self.unused.setToolTip("\n".join(waits[:30]))

    # -------------------------------------------------------------- the view
    def level(self) -> str:
        return str(self.level_box.currentData() or "Basic")

    def set_level(self, level: str) -> None:
        index = self.level_box.findData(level)
        if index >= 0:
            self.level_box.setCurrentIndex(index)

    def _level_changed(self, _index: int) -> None:
        self.settings.setValue(LEVEL_KEY, self.level())
        self.refresh()

    def _build_tree(self) -> None:
        self.tree.blockSignals(True)
        self.tree.clear()
        self._items = {}
        extra_after = {after: (n, t, p) for n, t, p, after in EXTRA_NODES}
        for node in self.schema.walk():
            parent = self._items.get(node.parent)
            item = QTreeWidgetItem([node.title, ""])
            item.setData(0, NODE_ROLE, node.id)
            if node.depth == 0:
                font = QFont(item.font(0))
                font.setBold(True)
                item.setFont(0, font)
            if parent is None:
                self.tree.addTopLevelItem(item)
            else:
                parent.addChild(item)
            self._items[node.id] = item
            if node.id in extra_after:
                extra, title, extra_parent = extra_after[node.id]
                tool = QTreeWidgetItem([title, ""])
                tool.setData(0, NODE_ROLE, extra)
                holder = self._items.get(extra_parent)
                (holder.addChild(tool) if holder is not None else self.tree.addTopLevelItem(tool))
                self._items[extra] = tool
        self.tree.blockSignals(False)

    def node_ids(self) -> list[str]:
        """The nodes the tree shows now, top to bottom."""
        out = []

        def visit(item: QTreeWidgetItem) -> None:
            if not item.isHidden():
                out.append(str(item.data(0, NODE_ROLE)))
                for n in range(item.childCount()):
                    visit(item.child(n))

        for top in range(self.tree.topLevelItemCount()):
            visit(self.tree.topLevelItem(top))
        return out

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt's name
        super().resizeEvent(event)
        wide = self.width() >= WIDE
        orientation = Qt.Horizontal if wide else Qt.Vertical
        if self.split.orientation() != orientation:
            self.split.setOrientation(orientation)
            self.split.setSizes(
                [260, self.width() - 260] if wide else [190, max(self.height() - 190, 200)]
            )
            if self._node and self._shown_keys:
                self._rebuild_soon()

    def _rebuild_soon(self) -> None:
        QTimer.singleShot(0, self._rebuild)

    def _rebuild(self) -> None:
        if self._node:
            files = Given(self.files())
            solver = self.panel.solver() if files.files.get(CTRL) is not None else ""
            self._show(self._node, files, solver, self.level(), rebuild=True)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt's name
        super().showEvent(event)
        if self._dirty:
            self.refresh()

    def refresh(self) -> None:
        """Tree and page again from the files (the page in place where it can);
        hidden: when it shows again."""
        if not self.isVisible() and self.tree.topLevelItemCount() and self._seen:
            self._dirty = True
            return
        self._dirty = False
        self._seen = True
        files = self.files()
        solver = self.panel.solver() if files.get(CTRL) is not None else ""
        self.solver_label.setText(f"for {solver}" if solver else "")
        self._problems = self._find_problems(files, solver)
        level = self.level()
        given_files = Given(files)
        walked = self.schema.walk()
        counts: dict[str, int] = {}
        lines: dict[str, int] = {}
        problems: dict[str, list] = {}
        for node in reversed(walked):  # children first: the sums go up
            own = len(self.schema.shown(node.id, given_files, solver, level))
            counts[node.id] = own + sum(counts.get(c, 0) for c in node.children)
            lines[node.id] = len(self.schema.given(node.id, given_files)) + sum(
                lines.get(c, 0) for c in node.children
            )
            problems[node.id] = self._node_problems(node.id) + [
                p for c in node.children for p in problems.get(c, [])
            ]
        tool_nodes = set(self._tool_pages) | {p for _, _, p, _ in EXTRA_NODES}
        for node in walked:
            item = self._items[node.id]
            has_tool = any(t == node.id or t.startswith(node.id + ".") for t in tool_nodes)
            item.setHidden(counts[node.id] == 0 and not has_tool)
            given = lines[node.id]
            item.setText(1, str(given) if given else "")
            item.setToolTip(
                1, f"{given} command{'s' if given != 1 else ''} in the files" if given else ""
            )
            off = node.switch and not self.schema.switched_on(node.id, given_files)
            # a node with a tool (Map, River, ...) is not greyed: its tool works with
            # the switch off too (the Map places the case before G 10 is on)
            dim = off and node.id not in self._tool_pages
            found = problems[node.id]
            if found:
                colour = ERROR if any(p.level == "error" for p in found) else WARNING
                item.setForeground(0, QBrush(QColor(colour)))
                item.setToolTip(0, "\n".join(sorted({p.message for p in found}))[:600])
            elif dim:
                item.setForeground(0, QBrush(QColor(COLORS["dim"])))
                item.setToolTip(0, f"Off: {switch_text(node.switch)} switches it on")
            else:
                item.setForeground(0, QBrush())
                item.setToolTip(0, self.schema.title_path(node.id))
        for extra, _title, _parent, _after in EXTRA_NODES:
            self._items[extra].setHidden(extra not in self._tool_pages)
        if (
            not self._node
            or self._items.get(self._node) is None
            or self._items[self._node].isHidden()
        ):
            first = next((n for n in self.node_ids() if "." in n), "")
            self._node = first
        self.tree.blockSignals(True)
        if self._node in self._items:
            self.tree.setCurrentItem(self._items[self._node])
        self.tree.blockSignals(False)
        if not self.tree.property("expanded"):
            self.tree.expandToDepth(0)
            self.tree.setProperty("expanded", True)
        self._show(self._node, given_files, solver, level)

    def _subtree(self, node_id: str):
        node = self.schema.node(node_id)
        if node is None:
            return []
        out = [node]
        for child in node.children:
            out += self._subtree(child)
        return out

    def _find_problems(self, files: dict, solver: str) -> dict:
        out: dict[tuple[str, str], list] = {}
        for name, file in files.items():
            if file is None:
                continue
            try:
                found = self.catalogs[name].check(file, solver)
            except Exception:  # noqa: BLE001 - a check that fails shows nothing
                log.exception("%s: its check failed", name)
                continue
            for problem in found:
                if problem.code:
                    out.setdefault((name, problem.code), []).append(problem)
        return out

    def _node_problems(self, node_id: str) -> list:
        return [p for e in self.schema.in_node(node_id) for p in self._problems.get(e.key, [])]

    # -------------------------------------------------------------- selection
    def select(self, node_id: str) -> None:
        item = self._items.get(node_id)
        if item is None:
            return
        item.setHidden(False)
        parent = item.parent()
        while parent is not None:
            parent.setHidden(False)
            parent.setExpanded(True)
            parent = parent.parent()
        self.tree.setCurrentItem(item)

    def current_node(self) -> str:
        return self._node

    def _on_select(self) -> None:
        items = self.tree.selectedItems()
        if not items:
            return
        self._node = str(items[0].data(0, NODE_ROLE))
        files = self.files()
        solver = self.panel.solver() if files.get(CTRL) is not None else ""
        self._show(self._node, Given(files), solver, self.level(), rebuild=True)
        tool = self._tool_pages.get(self._node)
        if tool is not None:
            self.panel.tool_shown(tool)
        elif self.panel.case_id:
            self.session.data.set_highlight(self.panel.case_id, "", "")

    def _show(self, node_id: str, files: Given, solver: str, level: str, rebuild=False) -> None:
        """The page of a node: its tool, its commands, the lines it writes."""
        node = self.schema.node(node_id)
        title = (
            node.title
            if node is not None
            else dict((n, t) for n, t, _, _ in EXTRA_NODES).get(node_id, "")
        )
        tool = self._tool_pages.get(node_id)
        self.tools.setCurrentWidget(tool if tool is not None else self.tools.widget(0))
        self.tools.setVisible(tool is not None)
        self._fit_tool(tool)
        path = self.schema.title_path(node_id) if node is not None else title
        if node is None or node.depth == 0:
            entries: list[Entry] = []
        else:
            entries = self.schema.shown(node_id, files, solver, level)
        used = self._used(entries, files, solver)
        self._show_unused(node_id, [e for e in entries if e not in used], files, solver)
        if node_id not in self._all_shown:
            entries = used
        if node is not None and node.depth == 0:
            # a group: what is in it
            children = [self.schema.node(c) for c in node.children]
            lines = [f"<b>{html.escape(path)}</b>"]
            for child in children:
                item = self._items.get(child.id)
                if item is not None and not item.isHidden():
                    lines.append(f"&nbsp;&nbsp;· {html.escape(child.title)}")
            self.heading.setText("<br>".join(lines))
        else:
            off = node is not None and node.switch and not self.schema.switched_on(node_id, files)
            note = (
                f" <span style='color:{COLORS['dim']}'>(off: {switch_text(node.switch)} "
                "switches it on)</span>"
                if off
                else ""
            )
            self.heading.setText(f"<b>{html.escape(path)}</b>{note}")
        keys = [e.key for e in entries]
        if rebuild or keys != self._shown_keys or not self._rows and keys:
            self._build_form(entries, solver)
        else:
            for row in self._rows.values():
                row.update_values()
            self._mark_rows(solver)
        self.form_area.setVisible(bool(entries) or tool is None)
        self._show_writes(node_id, files)

    def _fit_tool(self, tool: QWidget | None) -> None:
        """A tool that says so (``compact``) takes the height it needs, the settings
        below it the rest; the others share the page with them."""
        height = 16777215  # Qt's "no limit"
        if tool is not None and getattr(tool, "compact", False):
            width = max(self.tools.width(), 1)
            height = max(tool.sizeHint().height(), tool.layout().heightForWidth(width))
        if self.tools.maximumHeight() != height:
            self.tools.setMaximumHeight(height)

    def _build_form(self, entries: list[Entry], solver: str) -> None:
        body = QWidget()
        outer = QVBoxLayout(body)
        form = QFormLayout()
        outer.addLayout(form)
        outer.addStretch(1)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        # narrow: the title above its values
        form.setRowWrapPolicy(
            QFormLayout.WrapAllRows if self.width() < WIDE else QFormLayout.WrapLongRows
        )
        self._rows = {}
        self._labels: dict[tuple[str, str], QLabel] = {}
        self._shown_keys = [e.key for e in entries]
        if not entries and self._node and "." in self._node:
            hint = QLabel(
                "Nothing at this level for this solver. Level: Standard or Expert shows more."
                if self._node not in self._tool_pages
                else ""
            )
            hint.setWordWrap(True)
            hint.setEnabled(False)
            form.addRow(hint)
        last_file = None
        for entry in entries:
            if entry.file != last_file and len({e.file for e in entries}) > 1:
                head = QLabel(
                    "<i>"
                    + ("DIVEMesh · control.txt" if entry.file == CONTROL else "REEF3D · ctrl.txt")
                    + "</i>"
                )
                head.setStyleSheet(f"color: {COLORS['dim']};")
                form.addRow(head)
            last_file = entry.file
            info = self.catalogs[entry.file].get(entry.code)
            label = QLabel(_title(info, entry))
            label.setWordWrap(True)
            label.setToolTip(_tip(info, entry))
            if self.width() >= WIDE:  # beside its values, as high as its lines need
                label.setFixedWidth(LABEL_WIDTH)
                label.setMinimumHeight(label.heightForWidth(LABEL_WIDTH))
            if info is not None and info.repeat:
                row: QWidget = KeyTable(self, entry, info)
                form.addRow(label)
                form.addRow(row)
            else:
                row = KeyRow(self, entry, info)
                form.addRow(label, row)
            words = plain(entry.file, entry.code)
            if words is not None and words.help:
                # its line of help below it, across the page (read, not hovered for)
                help_label = QLabel(words.help)
                help_label.setObjectName("guidedHelp")
                help_label.setWordWrap(True)
                help_label.setStyleSheet(f"color: {COLORS['dim']}; font-size: small;")
                form.addRow(help_label)
            self._rows[entry.key] = row
            self._labels[entry.key] = label
        # the old form goes later: a field of it may be the one whose signal led here
        old = self.form_area.takeWidget()
        if old is not None:
            old.hide()
            old.deleteLater()
        self.form_area.setWidget(body)
        self._mark_rows(solver)

    def _mark_rows(self, solver: str) -> None:
        files = self.files()
        for key, label in getattr(self, "_labels", {}).items():
            entry = self.schema.entry(*key)
            problems = self._problems.get(key, [])
            if problems:
                colour = ERROR if any(p.level == "error" for p in problems) else WARNING
                label.setStyleSheet(f"color: {colour};")
                info = self.catalogs[key[0]].get(key[1])
                label.setToolTip(
                    "\n".join(p.message for p in problems) + "\n\n" + _tip(info, entry)
                )
            elif entry is not None and not entry.for_solver(solver):
                label.setStyleSheet(f"color: {WARNING};")
            elif not counts(*key, files, solver):  # in the file, or shown on demand
                label.setStyleSheet(f"color: {COLORS['dim']};")
                info = self.catalogs[key[0]].get(key[1])
                label.setToolTip(
                    f"Does not count here: with {why_not(*key, files, solver)}\n\n"
                    + _tip(info, entry)
                )
            else:
                label.setStyleSheet("")

    def _show_writes(self, node_id: str, files: Given) -> None:
        parts = {CONTROL: [], CTRL: []}
        for node in self._subtree(node_id) if self.schema.node(node_id) else []:
            for entry in self.schema.given(node.id, files):
                file = files.files.get(entry.file)
                for line in file.entries(entry.code):
                    parts[entry.file].append(" ".join([line.code, *line.values]))
        text = []
        for name in (CONTROL, CTRL):
            if parts[name]:
                shown = parts[name][:24]
                more = len(parts[name]) - len(shown)
                text.append(f"{name}: " + " · ".join(shown) + (f" · … {more} more" if more else ""))
        self.writes.setText("\n".join(text) if text else "Writes nothing yet: defaults apply.")
        # (a page of the GUI only, as Ready to run?, writes nothing of its own)
        self.writes.setVisible(self.panel.case_id != "" and self.schema.node(node_id) is not None)

    # -------------------------------------------------------------- search
    def _search_entries(self) -> list[str]:
        out = []
        for (file, code), _entry in self.schema.entries.items():
            info = self.catalogs[file].get(code)
            words = plain(file, code)
            title = words.label if words else info.title if info and info.title else ""
            out.append(
                f"{title} · {code}" + (" (control.txt)" if file == CONTROL else "")
                if title
                else f"{code}" + (" (control.txt)" if file == CONTROL else "")
            )
        return sorted(out, key=str.lower)

    def go_to_text(self, text: str) -> bool:
        """The node of a command typed or chosen in the search ("Wave gauge · P 51",
        "P 51", "wave height"), its row in sight."""
        text = str(text).strip()
        if not text:
            return False
        file = CONTROL if text.endswith("(control.txt)") else None
        text = text.replace("(control.txt)", "").strip()
        code = text.rsplit("·", 1)[-1].strip().upper()
        entry = None
        for name in [file] if file else [CTRL, CONTROL]:
            entry = self.schema.entry(name, code) or self.schema.entry(
                name, code.replace("  ", " ")
            )
            if entry is not None:
                break
        if entry is None:  # words: LAGOON's own first, then the guide's
            solver = self.panel.solver()
            found_here = [self.schema.entry(*key) for key in find(text)]
            entry = next((e for e in found_here if e is not None and e.for_solver(solver)), None)
        if entry is None:
            for name in (CTRL, CONTROL):
                found = self.catalogs[name].search(text, solver if name == CTRL else "")
                if found:
                    entry = self.schema.entry(name, found[0].code)
                    break
        if entry is None:
            self.status(f"No setting matches {text!r}", error=True)
            return False
        return self.go_to(entry.file, entry.code)

    def go_to(self, file: str, code: str) -> bool:
        entry = self.schema.entry(file, code)
        if entry is None:
            return False
        if entry.level in LEVELS and LEVELS.index(entry.level) > LEVELS.index(self.level()):
            self.set_level(entry.level)
        given = Given(self.files())
        if not self._used([entry], given, self.solver()):
            self._all_shown.add(entry.node)  # it does not count here: shown all the same
            if self._node == entry.node:
                self.refresh()
        self.select(entry.node)
        row = self._rows.get(entry.key)
        if row is None:
            files = self.files()
            if not self.schema.switched_on(entry.node, files):
                self.status(
                    f"{code} is in {self.schema.title_path(entry.node)}, which is off: "
                    f"{switch_text(self.schema.node(entry.node).switch)} switches it on"
                )
            else:
                self.status(f"{code} is not used by {self.panel.solver() or 'this solver'}")
            return False
        QTimer.singleShot(0, lambda: self.form_area.ensureWidgetVisible(row))
        target = row.fields[0] if isinstance(row, KeyRow) and row.fields else row
        target.setFocus()
        self.find.clear()
        return True


def _title(info: CommandInfo | None, entry: Entry) -> str:
    words = plain(entry.file, entry.code)
    if words is not None:
        return words.label
    title = info.title if info is not None and info.title else entry.code
    return title[:1].upper() + title[1:]


def _tip(info: CommandInfo | None, entry: Entry) -> str:
    words = plain(entry.file, entry.code)
    parts = [words.help] if words is not None and words.help else []
    head = f"{entry.file}: {entry.code}"
    if words is not None and info is not None and info.title:
        head += f" ({info.title})"  # the user guide's name
    parts.append(head)
    if entry.conditions:
        parts.append("Applies with " + ", ".join(entry.conditions))
    if info is not None and info.text:
        parts.append(info.text)
    return "\n\n".join(parts)


def _with_unit(field: QWidget, unit: str) -> QWidget:
    """A value's field with its unit after it (m, s, m³/s)."""
    if not unit:
        return field
    holder = QWidget()
    row = QHBoxLayout(holder)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(3)
    row.addWidget(field, 1)
    label = QLabel(unit)
    label.setObjectName("guidedUnit")
    label.setStyleSheet(f"color: {COLORS['dim']};")
    row.addWidget(label)
    return holder


__all__ = ["GuidedSetup", "KeyRow", "KeyTable", "TOOLS", "UNSORTED"]
