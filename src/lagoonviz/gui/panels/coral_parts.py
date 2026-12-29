# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The parts of a CORAL model (``lagoonviz.core.coral.parts``): any coral.txt as a
tree of its items by category (run and waves, bodies and joints, beams and soil,
hydro and moorings, wind and rotor, other lines), and a form for the item chosen.

- *Add*: a new item of any keyword from its template (after the last of its
  category); *Duplicate* (under a free name), *Remove*, *Up* / *Down*.
- The form: the name (renaming changes every reference to it), the variant
  (``waves regular`` or ``jonswap``, ...), the words at fixed places, every option
  of the catalog (references to bodies, sections, members, ... as lists of the
  model's names; an empty field removes the option), the words the catalog does
  not know (*More*), the whole line as text, and REEF3D's description of the
  keyword.
- The item chosen lights up in the 3D view.

Each change is a new model (``changed``), which the CORAL tab writes as one undo
step.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.coral.keyword_help import HELP
from lagoonviz.core.coral.keywords import CATEGORIES, KEYWORDS, OBJECTS, REFERENCES, by_category
from lagoonviz.core.coral.parts import Parts

OTHER = "Other lines"
ERROR_COLOUR = "#c0392b"
ABSENT = ""


def _label(opt) -> str:
    unit = f" ({opt.unit})" if opt.unit else ""
    return f"{opt.label}{unit}{' *' if getattr(opt, 'required', False) else ''}"


class PartsEditor(QWidget):
    """The tree of a model's parts and the form of the one chosen (module doc)."""

    #: a new model: (parts, what was done, the item to choose afterwards)
    changed = Signal(object, str, int)
    #: an input that was not taken: (message)
    refused = Signal(str)
    #: the item chosen (its index; -1: none)
    chosen = Signal(int)
    #: CORAL should read the model now
    read_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.parts: Parts | None = None
        self.coral = None  # CORAL's read of these parts (run.CoralRead)
        self.current = -1
        self._filling = False
        self._editors: dict[str, QWidget] = {}
        self._opened: set[tuple[str, str]] = set()
        self._closed: set[tuple[str, str]] = set()

        self.add_button = QPushButton("Add")
        self.add_button.setToolTip("A new part of any of CORAL's keywords, by category")
        menu = QMenu(self.add_button)
        for category, keywords in by_category().items():
            sub = menu.addMenu(category)
            for kw in keywords:
                action = sub.addAction(f"{kw.title} ({kw.name})")
                action.triggered.connect(lambda _c=False, k=kw.name: self.add(k))
        self.add_button.setMenu(menu)
        self.duplicate_button = QPushButton("Duplicate")
        self.duplicate_button.setToolTip("A copy of the part under a free name")
        self.duplicate_button.clicked.connect(self.duplicate)
        self.remove_button = QPushButton("Remove")
        self.remove_button.setToolTip("Remove the part from coral.txt")
        self.remove_button.clicked.connect(self.remove)
        self.up_button = QPushButton("Up")
        self.down_button = QPushButton("Down")
        self.up_button.setToolTip("One line earlier (CORAL reads the file in order)")
        self.down_button.setToolTip("One line later")
        self.up_button.clicked.connect(lambda: self.move(-1))
        self.down_button.clicked.connect(lambda: self.move(1))
        self.read_button = QPushButton("CORAL reads it")
        self.read_button.setToolTip(
            "CORAL reads coral.txt without running it (CORAL coral.txt check) and says the "
            "first part it does not take; done after each change while it is quick"
        )
        self.read_button.clicked.connect(self.read_requested.emit)
        self.coral_label = QLabel()
        self.coral_label.setObjectName("coralRead")
        self.coral_label.setWordWrap(True)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        for b in (
            self.add_button,
            self.duplicate_button,
            self.remove_button,
            self.up_button,
            self.down_button,
        ):
            row.addWidget(b)
        row.addStretch(1)
        row.addWidget(self.read_button)

        self.tree = QTreeWidget()
        self.tree.setObjectName("coralParts")
        self.tree.setHeaderLabels(["Part", "What it is"])
        self.tree.setMinimumHeight(220)
        self.tree.itemSelectionChanged.connect(self._selected)

        self.title = QLabel()
        self.title.setWordWrap(True)
        self.form = QFormLayout()
        self.problems = QLabel()
        self.problems.setWordWrap(True)
        self.help = QLabel()
        self.help.setObjectName("coralPartHelp")
        self.help.setWordWrap(True)
        self.help.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.help.setStyleSheet("font-family: monospace; font-size: 10px; color: palette(mid)")
        self.help_button = QPushButton("Description")
        self.help_button.setCheckable(True)
        self.help_button.setToolTip("REEF3D's description of the keyword (coral_input.h)")
        self.help_button.toggled.connect(self.help.setVisible)
        self.help.setVisible(False)

        holder = QWidget()
        holder.setLayout(self.form)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(row)
        layout.addWidget(self.coral_label)
        layout.addWidget(self.tree, 1)
        layout.addWidget(self.title)
        layout.addWidget(self.problems)
        layout.addWidget(holder)
        layout.addWidget(self.help_button)
        layout.addWidget(self.help)

    # ------------------------------------------------------------ filling
    def fill(self, parts: Parts, choose: int | None = None) -> None:
        """Show a model; ``choose``: the item to choose (default: the one chosen)."""
        self.parts = parts
        if choose is not None:
            self.current = choose
        items = parts.items()
        problems: dict[int, list[str]] = {}
        lines = {it.line: i for i, it in enumerate(items) if it.line}
        for f in parts.check():
            if f.level == "note":
                continue
            if f.where.startswith("line "):
                index = lines.get(int(f.where.split()[1]))
                if index is not None:
                    problems.setdefault(index, []).append(f.message)
        coral = self.coral
        if coral is not None and not coral.ok and coral.item >= 0:
            problems.setdefault(coral.item, []).insert(0, f"CORAL: {coral.message}")
        self._show_coral()
        self._problems = problems
        self._filling = True
        self.tree.clear()
        groups = {}
        for category in (*CATEGORIES, OTHER):
            node = QTreeWidgetItem([category, ""])
            node.setFlags(node.flags() & ~Qt.ItemIsSelectable)
            groups[category] = node
        chosen_node = None
        for i, item in enumerate(items):
            if not item.words:
                continue
            spec = item.spec
            category = spec.category if spec else OTHER
            name = item.name if spec is not None and (spec.defines or spec.first_key == 2) else ""
            label = f"{item.keyword} {name}".strip()
            what = spec.title if spec else "kept as it is"
            if spec is not None and spec.variants and item.variant:
                what += f": {item.variant}"
            node = QTreeWidgetItem([label, what])
            node.setData(0, Qt.UserRole, i)
            if i in problems:
                for column in (0, 1):
                    node.setForeground(column, QBrush(QColor(ERROR_COLOUR)))
                node.setToolTip(0, "\n".join(problems[i]))
            groups[category].addChild(node)
            if i == self.current:
                chosen_node = node
        for node in groups.values():
            if node.childCount():
                self.tree.addTopLevelItem(node)
                node.setExpanded(True)
        self.tree.resizeColumnToContents(0)
        if chosen_node is None:
            self.current = -1
        else:
            self.tree.setCurrentItem(chosen_node)
        self._filling = False
        self._fill_form()

    def choose(self, index: int) -> None:
        """Choose a part (as a click on it in the list)."""
        if self.parts is not None:
            self.fill(self.parts, index)
            self.chosen.emit(self.current)

    def set_coral(self, read) -> None:
        """What CORAL said reading these parts (None: not read)."""
        self.coral = read
        if self.parts is not None:
            self.fill(self.parts)

    def _show_coral(self) -> None:
        c = self.coral
        if c is None:
            self.coral_label.setText("")
        elif c.ok:
            self.coral_label.setText(
                f"<span style='color:palette(mid)'>CORAL reads it: {c.summary}</span>"
            )
        else:
            where = ""
            if c.item >= 0 and self.parts is not None:
                items = self.parts.items()
                if c.item < len(items):
                    it = items[c.item]
                    where = f" ({it.keyword} {it.name})".rstrip()
            self.coral_label.setText(
                f"<span style='color:{ERROR_COLOUR}'>CORAL{where}: {c.message}</span>"
            )

    def _selected(self) -> None:
        if self._filling:
            return
        nodes = self.tree.selectedItems()
        index = nodes[0].data(0, Qt.UserRole) if nodes else None
        self.current = -1 if index is None else int(index)
        self._fill_form()
        self.chosen.emit(self.current)

    def _clear_form(self) -> None:
        while self.form.rowCount():
            self.form.removeRow(0)
        self._editors = {}

    def _fill_form(self) -> None:
        self._clear_form()
        has = self.parts is not None and self.current >= 0
        for b in (self.duplicate_button, self.remove_button, self.up_button, self.down_button):
            b.setEnabled(has)
        self.help_button.setVisible(has)
        if not has:
            self.title.setText("Choose a part, or Add one.")
            self.problems.setVisible(False)
            self.help.setText("")
            return
        items = self.parts.items()
        if self.current >= len(items):
            self.current = -1
            self._fill_form()
            return
        item = items[self.current]
        spec = item.spec
        self.title.setText(
            f"<b>{item.keyword}</b>: {spec.title}"
            if spec
            else f"<b>{item.keyword}</b>: not in the catalog, kept as it is (edit it as text)"
        )
        found = self._problems.get(self.current, [])
        self.problems.setText(
            "<br>".join(f"<span style='color:{ERROR_COLOUR}'>{m}</span>" for m in found)
        )
        self.problems.setVisible(bool(found))
        self.help.setText(HELP.get(item.keyword, ""))
        self._filling = True
        if spec is not None:
            if spec.defines is not None:
                name = QLineEdit(item.name)
                name.setObjectName("coralPartName")
                name.setToolTip(
                    f"The {OBJECTS.get(spec.defines, spec.defines)}'s name; renaming it changes "
                    "every reference to it"
                )
                name.editingFinished.connect(lambda w=name: self._rename(w.text()))
                self.form.addRow("Name", name)
                self._editors["name"] = name
            elif spec.first_key == 2 and spec.positions and spec.positions[0].index == 1:
                pass  # the reference at word 1 is a place below
            if spec.variants:
                box = QComboBox()
                box.setObjectName("coralPartVariant")
                for v in spec.variants:
                    box.addItem(v or "(none of them)", v)
                box.setCurrentIndex(max(0, box.findData(item.variant)))
                box.currentIndexChanged.connect(lambda _i, b=box: self._variant(b.currentData()))
                self.form.addRow("Variant", box)
            for p in spec.places(item.variant):
                editor = self._editor(p.kind, p.choices, [item.position(p.index)], p.required)
                self._connect(editor, lambda values, i=p.index: self._place(i, values))
                self.form.addRow(p.label, editor)
                self._editors[f"@{p.index}"] = editor
            groups: dict[str, QFormLayout] = {}
            for o in item.options():
                values = item.option(o.key)
                editor = self._editor(o.kind, o.choices, values, o.required)
                editor.setToolTip(o.tip or o.key)
                self._connect(editor, lambda values, k=o.key: self._option(k, values))
                self._editors[o.key] = editor
                if not o.group:
                    self.form.addRow(_label(o), editor)
                    continue
                if o.group not in groups:
                    used = [p for p in item.options() if p.group == o.group]
                    shown = sum(1 for p in used if item.option(p.key) is not None)
                    groups[o.group] = self._group(item.keyword, o.group, shown)
                groups[o.group].addRow(_label(o), editor)
            more = QLineEdit(" ".join(item.more()))
            more.setObjectName("coralPartMore")
            more.setToolTip("The words the form does not know, kept in the line as they are")
            more.editingFinished.connect(lambda w=more: self._more(w.text()))
            self.form.addRow("More", more)
            self._editors["more"] = more
        line = QLineEdit(" ".join(item.words))
        line.setObjectName("coralPartLine")
        line.setToolTip("The whole line as text (empty removes it)")
        line.editingFinished.connect(lambda w=line: self._line(w.text()))
        self.form.addRow("As text", line)
        self._editors["line"] = line
        self._filling = False

    def _group(self, keyword: str, title: str, shown: int) -> QFormLayout:
        """A part of the form that opens and closes (open when some of its options
        are in the line, or opened before)."""
        key = (keyword, title)
        button = QToolButton()
        button.setObjectName(f"coralGroup_{title}")
        button.setText(f"{title}" + (f" ({shown})" if shown else ""))
        button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        button.setCheckable(True)
        button.setStyleSheet("QToolButton { border: none; font-weight: bold }")
        holder = QWidget()
        form = QFormLayout(holder)
        form.setContentsMargins(12, 0, 0, 0)
        opened = key in self._opened if key in self._opened or key in self._closed else shown > 0
        opened = opened and key not in self._closed

        def show(on: bool) -> None:
            button.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
            holder.setVisible(on)
            (self._opened.add if on else self._opened.discard)(key)
            (self._closed.discard if on else self._closed.add)(key)

        button.toggled.connect(show)
        button.setChecked(opened)
        show(opened)
        self.form.addRow(button)
        self.form.addRow(holder)
        return form

    # ------------------------------------------------------------ editors
    def _editor(self, kind: str, choices, values, required: bool) -> QWidget:
        if kind == "flag":
            box = QCheckBox()
            box.setChecked(values is not None)
            return box
        names: list[str] = []
        if kind in REFERENCES and kind not in ("bodies", "members", "end"):
            names = self.parts.names(kind)
        if kind == "choice" or names:
            box = QComboBox()
            box.setEditable(kind != "choice")
            if not required or not values:
                box.addItem(ABSENT)
            for c in choices or names:
                box.addItem(c)
            current = values[0] if values else ABSENT
            if box.findText(current) < 0:
                box.addItem(current)
            box.setCurrentText(current)
            return box
        field = QLineEdit(" ".join(values) if values else "")
        if kind in ("end",):
            field.setPlaceholderText("a body and x y z, or a mooring point")
        return field

    def _connect(self, editor: QWidget, commit) -> None:
        if isinstance(editor, QCheckBox):
            editor.toggled.connect(lambda on: commit([] if on else None))
        elif isinstance(editor, QComboBox):
            if editor.isEditable():
                editor.lineEdit().editingFinished.connect(
                    lambda e=editor: commit(e.currentText().split() or None)
                )
                editor.activated.connect(
                    lambda _i, e=editor: commit(e.currentText().split() or None)
                )
            else:
                editor.currentIndexChanged.connect(
                    lambda _i, e=editor: commit(e.currentText().split() or None)
                )
        else:
            editor.editingFinished.connect(lambda e=editor: commit(e.text().split() or None))

    # ------------------------------------------------------------ changes
    def _emit(self, parts: Parts, done: str, choose: int | None = None) -> None:
        if self._filling or self.parts is None:
            return
        if parts.lines == self.parts.lines:
            return
        self.changed.emit(parts, done, self.current if choose is None else choose)

    def _option(self, key: str, values) -> None:
        if self._filling or self.current < 0:
            return
        item = self.parts.items()[self.current]
        if item.option(key) == values:
            return
        self._emit(self.parts.with_option(self.current, key, values), f"{item.keyword}: {key}")

    def _place(self, index: int, values) -> None:
        if self._filling or self.current < 0 or not values:
            return
        self._emit(self.parts.with_position(self.current, index, values[0]), "coral.txt")

    def _variant(self, variant: str) -> None:
        if self._filling or self.current < 0:
            return
        self._emit(self.parts.with_variant(self.current, variant), f"variant {variant}")

    def _more(self, text: str) -> None:
        if self._filling or self.current < 0:
            return
        try:
            parts = self.parts.with_more(self.current, text.split())
        except ValueError as error:
            self.refused.emit(str(error))
            self._fill_form()
            return
        self._emit(parts, "coral.txt")

    def _line(self, text: str) -> None:
        if self._filling or self.current < 0:
            return
        words = text.split("#", 1)[0].split()
        choose = self.current if words else -1
        self._emit(self.parts.with_words(self.current, words), "coral.txt", choose)

    def _rename(self, name: str) -> None:
        if self._filling or self.current < 0:
            return
        try:
            parts = self.parts.renamed(self.current, name.strip())
        except ValueError as error:
            self.refused.emit(str(error))
            self._fill_form()
            return
        self._emit(parts, f"renamed {name.strip()}")

    def add(self, keyword: str) -> None:
        if self.parts is None:
            return
        after = self.current if self.current >= 0 else None
        if after is not None:
            items = self.parts.items()
            spec = KEYWORDS[keyword]
            if items[after].spec is None or items[after].spec.category != spec.category:
                after = None
        parts, index = self.parts.added(keyword, after)
        self._emit(parts, f"{keyword} added", index)

    def duplicate(self) -> None:
        if self.parts is None or self.current < 0:
            return
        parts, index = self.parts.duplicated(self.current)
        self._emit(parts, "duplicated", index)

    def remove(self) -> None:
        if self.parts is None or self.current < 0:
            return
        self._emit(self.parts.removed(self.current), "removed", -1)

    def move(self, by: int) -> None:
        if self.parts is None or self.current < 0:
            return
        parts, index = self.parts.moved(self.current, by)
        self._emit(parts, "moved", index)
