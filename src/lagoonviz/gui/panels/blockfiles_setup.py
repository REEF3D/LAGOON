# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The set-up's tools for REEF3D's block files (``core.block_files``) and the subgrid.

- *Hydraulic structures* (``structures.dat``, A 238, SFLOW semi-implicit): weirs, dams
  and their breaches, gates, bridges, culverts, pumps.
- *Plants* (``vegetation.dat``, A 239): patches with height, diameter and density.
- *Water quality and mud* (``transport.dat``, A 245): substances, temperature, oxygen,
  bacteria, mud and the mud of the bed.
- *Subgrid bathymetry* (``subgrid-topo.asc``, A 237): the bed inside the cells, made
  from geo.dat.

*Add* puts a block in the middle of the domain, *Draw* traces it in the 2D top view of
the 3D view: a line across the flow, the two ends of a culvert or a pump, the area of
plants. The selected one lights up; the form below shows its lines with their names and
units, *Add a line* the others it may have. The files are written at once, each change
is an undo step, and the command of ctrl.txt that switches the file on goes with it.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core import block_files as bf
from lagoonviz.core import subgrid

INDEX_ROLE = Qt.UserRole
#: what is drawn in the 2D view, by file (the viewport closes the plants' outline)
PURPOSES = {
    bf.STRUCTURES: "hydraulic structure",
    bf.VEGETATION: "plant patch",
    bf.TRANSPORT: "",
}
NOTES = {
    bf.STRUCTURES: "Weirs, dams that breach, gates, bridges, culverts and pumps of "
    "REEF3D::SFLOW (structures.dat, A 238), in its semi-implicit step (A 210 11).",
    bf.VEGETATION: "Plants that slow the water (vegetation.dat, A 239), for "
    "REEF3D::SFLOW and NHFLOW.",
    bf.TRANSPORT: "Substances the water carries (transport.dat, A 245): tracers and "
    "nutrients, temperature, oxygen, bacteria and mud, for REEF3D::SFLOW.",
}
WARNING, ERROR = "#d9822b", "#e5484d"


def _narrow(box: QComboBox) -> QComboBox:
    """A list that does not make the panel as wide as its longest entry."""
    box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    box.setMinimumContentsLength(8)
    return box


class BlockFileTab(QWidget):
    """The blocks of one file: a list, a form for the one chosen (module doc)."""

    #: trace a line in the 2D top view: (case id, purpose, points)
    drawLine = Signal(str, str, object)
    #: a message for the panel's status line: (text, error)
    message = Signal(str, bool)

    def __init__(self, panel, file: str, parent=None) -> None:
        super().__init__(parent)
        self.panel = panel
        self.session = panel.session
        self.file = file
        self.purpose = PURPOSES[file]
        #: the index of the block chosen
        self._chosen: int | None = None
        self._drawing_kind = ""
        self._redraw = False
        self._shown: tuple | None = None
        #: (statement, its occurrence, its fields) of the form
        self.rows: list[tuple[bf.Statement, int, list[QLineEdit]]] = []

        self.note = QLabel(NOTES[file])
        self.note.setWordWrap(True)
        self.kind_box = _narrow(QComboBox())
        for kind in bf.KINDS[file]:
            self.kind_box.addItem(kind.title, kind.word)
            self.kind_box.setItemData(self.kind_box.count() - 1, kind.tip, Qt.ToolTipRole)
        self.kind_box.currentIndexChanged.connect(lambda _i: self._buttons())
        self.add_button = QPushButton("Add")
        self.add_button.setToolTip("Add one with usual values; change it below")
        self.add_button.clicked.connect(lambda: self.add())
        self.draw_button = QPushButton("Draw")
        self.draw_button.setToolTip(
            "Click its points in the 2D top view of the 3D view: a line across the flow, "
            "the two ends of a culvert or a pump, the outline of plants; Enter or a double "
            "click ends it, Esc stops"
        )
        self.draw_button.clicked.connect(self.draw)
        self.draw_button.setVisible(bool(self.purpose))
        self.remove_button = QPushButton("Remove")
        self.remove_button.clicked.connect(self.remove_selected)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.kind_box, 1)
        for button in (self.add_button, self.draw_button, self.remove_button):
            row.addWidget(button)

        self.tree = QTreeWidget()
        self.tree.setObjectName(file.split(".")[0] + "Blocks")
        self.tree.setHeaderLabels(["Name", "What"])
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.setMinimumHeight(100)
        self.tree.itemSelectionChanged.connect(self._on_select)
        self.problems = QLabel()
        self.problems.setWordWrap(True)
        self.problems.setTextFormat(Qt.PlainText)
        self.problems.setVisible(False)

        self.box = QGroupBox()
        self.form = QFormLayout(self.box)
        self.form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.name_field = QLineEdit()
        self.name_field.editingFinished.connect(self._rename)
        self.more_box = _narrow(QComboBox())
        self.more_box.setToolTip("Another line of this block, with usual values")
        self.more_box.activated.connect(self._add_line)
        self.redraw_button = QPushButton("Draw again")
        self.redraw_button.setToolTip("Lay it anew in the 2D top view; its values stay")
        self.redraw_button.clicked.connect(self.draw_again)
        body = QWidget()
        column = QVBoxLayout(body)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.box)
        foot = QHBoxLayout()
        foot.addWidget(self.more_box, 1)
        foot.addWidget(self.redraw_button)
        column.addLayout(foot)
        column.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.note)
        layout.addLayout(row)
        layout.addWidget(self.tree, 2)
        layout.addWidget(self.problems)
        layout.addWidget(scroll, 3)

    # ------------------------------------------------------------- the case
    def content(self) -> bf.BlockFile | None:
        """The case's file as it is, read anew (None: no file, no case)."""
        case = self.panel.case_id
        if not case or case not in self.session.scene:
            return None
        return self.session.block_file(self.file, case)

    def _setup(self):
        case = self.panel.case_id
        return self.session.data.case_setup(case, create=True) if case else None

    def usable(self) -> str:
        """Why the case cannot use the file ("" when it can)."""
        case = self.panel.case_id
        if not case or case not in self.session.scene:
            return "Open a case first."
        solver = self.panel.solver()
        if solver not in bf.SOLVERS[self.file]:
            return f"This is for {' and '.join(bf.SOLVERS[self.file])} (A 10 in ctrl.txt)."
        return ""

    def refresh(self) -> None:
        """The blocks of the case again from its file, the selection kept."""
        why = self.usable()
        self.note.setText(NOTES[self.file] + (f"\n{why}" if why else ""))
        content = self.content()
        blocks = content.blocks if content is not None else []
        if self._chosen is not None and self._chosen >= len(blocks):
            self._chosen = None
        self.tree.blockSignals(True)
        self.tree.clear()
        for index, block in enumerate(blocks):
            item = QTreeWidgetItem([block.name or block.title, block.describe()])
            item.setData(0, INDEX_ROLE, index)
            item.setToolTip(0, block.title)
            item.setToolTip(1, block.text())
            self.tree.addTopLevelItem(item)
            if index == self._chosen:
                self.tree.setCurrentItem(item)
        self.tree.resizeColumnToContents(0)
        self.tree.blockSignals(False)
        self._problems(content)
        self._show(content)
        self._buttons()

    def _problems(self, content) -> None:
        found = []
        if content is not None:
            setup = self._setup()
            domain = setup.domain if setup is not None else None
            folder = self.session.data.case_folder(self.panel.case_id)
            found = content.problems(domain, folder)
        self.problems.setText("\n".join(text for _block, _level, text in found))
        self.problems.setVisible(bool(found))
        colour = ERROR if any(level == "error" for _b, level, _t in found) else WARNING
        self.problems.setStyleSheet(f"color: {colour}")

    def _buttons(self) -> None:
        can = not self.usable()
        kind = bf.kind_of(self.file, self.kind_box.currentData() or "")
        self.kind_box.setEnabled(can)
        self.add_button.setEnabled(can)
        self.draw_button.setEnabled(can and kind is not None and bool(kind.shape))
        block = self.selected()
        self.remove_button.setEnabled(block is not None)
        shape = block.kind.shape if block is not None else ""
        self.redraw_button.setVisible(bool(self.purpose and shape))
        self.more_box.setVisible(block is not None)

    def selected(self, content=None) -> bf.Block | None:
        content = content if content is not None else self.content()
        if content is None or self._chosen is None or self._chosen >= len(content.blocks):
            return None
        return content.blocks[self._chosen]

    # ------------------------------------------------------------- the form
    def _show(self, content) -> None:
        """The lines of the block chosen: built anew when they are others, else only
        their values, so a field being edited keeps the cursor."""
        block = self.selected(content)
        lines = [line for line in block.lines if line.word] if block is not None else []
        counts: dict[str, int] = {}
        entries = []
        for line in lines:
            occurrence = counts.get(line.word, 0)
            counts[line.word] = occurrence + 1
            statement = block.kind.statement(line.word)
            if statement is not None:
                entries.append((statement, occurrence, line.words))
        state = (
            (self._chosen, block.word, tuple((s.word, n) for s, n, _w in entries))
            if block is not None
            else None
        )
        if state != self._shown:
            self._shown = state
            self._build(block, entries)
        if block is None:
            return
        if not self.name_field.hasFocus():
            self.name_field.setText(block.name)
        for (statement, _n, fields), (_s, _o, words) in zip(self.rows, entries, strict=True):
            texts = [" ".join(words)] if self._as_text(statement) else words
            for index, edit in enumerate(fields):
                if not edit.hasFocus():
                    edit.setText(texts[index] if index < len(texts) else "")

    @staticmethod
    def _as_text(statement: bf.Statement) -> bool:
        """A statement with any number of values, or a box behind it: one field."""
        return statement.more or any(v.name == "in" for v in statement.values)

    def _build(self, block, entries) -> None:
        # the name's field stays: only its row goes
        if self.form.indexOf(self.name_field) >= 0:
            taken = self.form.takeRow(self.name_field)
            if taken.labelItem is not None and taken.labelItem.widget() is not None:
                taken.labelItem.widget().deleteLater()
        self.name_field.setParent(self)
        self.name_field.hide()
        while self.form.rowCount():
            self.form.removeRow(0)
        self.rows = []
        self.box.setVisible(block is not None)
        self.more_box.clear()
        if block is None:
            return
        kind = block.kind
        self.box.setTitle(kind.title)
        if kind.named:
            self.form.addRow("Name", self.name_field)
            self.name_field.show()
        for number, (statement, occurrence, _words) in enumerate(entries):
            holder = QWidget()
            row = QHBoxLayout(holder)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(4)
            fields = []
            if self._as_text(statement):
                names = " ".join(v.name.replace(" ", "_") for v in statement.values)
                self._field(fields, row, number, names + (" …" if statement.more else ""), "")
            else:
                for value in statement.values:
                    self._field(fields, row, number, value.label, value.label)
            if not fields:
                row.addWidget(QLabel("yes"))
                row.addStretch(1)
            out = QToolButton()
            out.setText("×")
            out.setToolTip("Take this line out")
            out.clicked.connect(lambda _c=False, n=number: self._remove_line(n))
            row.addWidget(out)
            label = QLabel(statement.title)
            label.setToolTip(statement.tip or statement.word)
            holder.setToolTip(statement.tip)
            self.form.addRow(label, holder)
            self.rows.append((statement, occurrence, fields))
        self.more_box.addItem("Add a line …", "")
        given = {statement.word for statement, _n, _w in entries}
        for statement in kind.statements:
            if statement.repeat or statement.word not in given:
                self.more_box.addItem(statement.title, statement.word)
                self.more_box.setItemData(self.more_box.count() - 1, statement.tip, Qt.ToolTipRole)

    def _field(self, fields, row, number: int, placeholder: str, tip: str) -> None:
        edit = QLineEdit()
        edit.setPlaceholderText(placeholder)
        edit.setToolTip(tip or placeholder)
        edit.setMinimumWidth(36)
        edit.editingFinished.connect(lambda n=number: self._commit(n))
        row.addWidget(edit, 1)
        fields.append(edit)

    # ------------------------------------------------------------- edits
    def _write(self, content, label: str) -> bool:
        try:
            done = self.session.set_block_file(
                self.file, content, case=self.panel.case_id, label=label
            )
        except (OSError, ValueError) as error:
            self.message.emit(str(error), True)
            self._shown = None
            self.refresh()
            return False
        if done:
            self.message.emit(f"Set in ctrl.txt too: {', '.join(done)}", False)
        self.refresh()
        self.highlight()
        return True

    def _commit(self, number: int) -> None:
        content = self.content()
        block = self.selected(content)
        if block is None or number >= len(self.rows):
            return
        statement, occurrence, fields = self.rows[number]
        words = " ".join(f.text() for f in fields).split()
        found = block.all(statement.word)
        if occurrence < len(found) and found[occurrence] != words:
            block.set(statement.word, words, occurrence)
            self._write(content, f"Change {block.label}: {statement.word}")

    def _rename(self) -> None:
        content = self.content()
        block = self.selected(content)
        name = "_".join(self.name_field.text().split())
        if block is None or name == block.name:
            return
        if not name or any(b.name == name for b in content.blocks if b is not block):
            self.message.emit(f"The name {name} is taken" if name else "It needs a name", True)
            self.name_field.setText(block.name)
            return
        old, block.name = block.name, name
        for other in content.blocks:  # what it decays to, what takes its oxygen
            for word in ("product", "oxidation", "salinity"):
                for n, words in enumerate(other.all(word)):
                    if words[:1] == [old]:
                        other.set(word, [name, *words[1:]], n)
        self._write(content, f"Rename {old} to {name}")

    def _add_line(self, index: int) -> None:
        word = self.more_box.itemData(index)
        content = self.content()
        block = self.selected(content)
        if not word or block is None:
            return
        statement = block.kind.statement(word)
        block.append(word, self._usual(statement, block, content))
        self._write(content, f"Add {word} to {block.label}")
        self.more_box.setCurrentIndex(0)

    def _usual(self, statement: bf.Statement, block: bf.Block, content) -> list[str]:
        """Values for a new line: the usual ones, a breach on its weir's middle and
        down to the bed, a substance there is."""
        points = block.points()
        if statement.word in ("breach", "control") and len(points) > 1:
            x, y = (round(0.5 * (a + b), 3) for a, b in zip(points[0], points[-1], strict=True))
            head = [bf.number_text(x), bf.number_text(y)]
        else:
            x = y = None
            head = []
        crest = block.number("crest")
        if statement.word in ("bottom", "level", "top") and block.word in ("weir", "gate"):
            middle = [0.5 * (a + b) for a, b in zip(points[0], points[-1], strict=True)]
            level = self._bed(*middle) if statement.word == "bottom" else None
            if level is None:
                level = crest if crest is not None else (block.number("sill") or 0.0) + 1.0
            return [bf.number_text(round(level, 3))]
        others = [b.name or b.word for b in content.blocks if b is not block]
        substances = [n for n in others if n not in (bf.GENERAL, "bed")]
        out = list(head)
        for value in statement.values[len(head) :]:
            if value.optional:
                break
            if value.name == "substance":
                out.append(substances[0] if substances else "?")
            else:
                out.append(value.usual or "0")
        return out

    def _bed(self, x: float, y: float) -> float | None:
        from lagoonviz.core.sea import bed_at

        try:
            return float(bed_at(self.session, self.panel.case_id, [x], [y])[0][0])
        except (OSError, ValueError, IndexError):
            return None

    def _remove_line(self, number: int) -> None:
        content = self.content()
        block = self.selected(content)
        if block is None or number >= len(self.rows):
            return
        statement, occurrence, _fields = self.rows[number]
        block.remove(statement.word, occurrence)
        self._write(content, f"Take {statement.word} out of {block.label}")

    def add(self, word: str = "", points=None) -> bf.Block | None:
        """A block of the kind chosen (or ``word``) at ``points``, else in the middle
        of the domain; chosen."""
        word = word or self.kind_box.currentData() or ""
        kind = bf.kind_of(self.file, word)
        why = self.usable()
        if kind is None or why:
            if why:
                self.message.emit(why, True)
            return None
        content = self.content() or bf.BlockFile(self.file)
        setup = self._setup()
        if points is None and kind.shape:
            if setup is None or setup.domain is None:
                self.message.emit("The case has no domain yet (B 10)", True)
                return None
            points = bf.middle_points(kind, setup.domain)
        water = setup.water_level if setup is not None else None
        try:
            block = bf.new_block(content, word, points, bed=self._bed, water=water)
        except ValueError as error:
            self.message.emit(str(error), True)
            return None
        if word == "oxygen" and content.of("oxygen") is block:
            block.set("inflow", [9])
        self._chosen = next(n for n, b in enumerate(content.blocks) if b is block)
        self._write(content, f"Add {block.label}")
        return block

    def draw(self) -> None:
        kind = bf.kind_of(self.file, self.kind_box.currentData() or "")
        if kind is None or not kind.shape or not self.panel.case_id:
            return
        self._drawing_kind, self._redraw = kind.word, False
        self.drawLine.emit(self.panel.case_id, self.purpose, None)

    def draw_again(self) -> None:
        block = self.selected()
        if block is not None and block.kind.shape:
            self._drawing_kind, self._redraw = block.word, True
            self.drawLine.emit(self.panel.case_id, self.purpose, None)

    def line_drawn(self, purpose: str, points) -> None:
        """The points clicked in the 2D view (None: stopped)."""
        if not self.purpose or purpose != self.purpose:
            return
        word, self._drawing_kind = self._drawing_kind, ""
        again, self._redraw = self._redraw, False
        if points is None or not word:
            return
        points = [(round(float(x), 3), round(float(y), 3)) for x, y in points]
        kind = bf.kind_of(self.file, word)
        if len(points) < (3 if kind.shape == "area" else 2):
            self.message.emit("Too few points", True)
        elif again:
            content = self.content()
            block = self.selected(content)
            if block is not None and block.word == word:
                block.set_points(points)
                self._write(content, f"Lay {block.label} anew")
        else:
            self.add(word, points)

    def remove_selected(self) -> None:
        content = self.content()
        block = self.selected(content)
        if block is None:
            return
        label = block.label
        content.remove(block)
        self._chosen = None
        self._write(content, f"Remove {label}")

    # ------------------------------------------------------------- selection
    def _on_select(self) -> None:
        items = self.tree.selectedItems()
        self._chosen = int(items[0].data(0, INDEX_ROLE)) if items else None
        self._show(self.content())
        self._buttons()
        self.highlight()

    def select(self, index: int) -> None:
        self._chosen = index
        self.refresh()
        self.highlight()

    def highlight(self) -> None:
        """The block chosen lit up in the 3D view."""
        if self.panel.case_id:
            block = self.selected()
            self.session.data.set_highlight(
                self.panel.case_id,
                self.file,
                block.word if block is not None else "",
                self._chosen or 0,
            )


class SubgridTab(QWidget):
    """The subgrid bathymetry: what the case has, and its raster made from geo.dat."""

    message = Signal(str, bool)
    compact = True

    def __init__(self, panel, parent=None) -> None:
        super().__init__(parent)
        self.panel = panel
        self.session = panel.session
        self.note = QLabel(
            "REEF3D::SFLOW's semi-implicit step with the bed inside its cells (A 237): "
            "volumes and flow areas come from a raster finer than the grid, so narrow "
            "channels and dikes count on a coarse grid."
        )
        self.note.setWordWrap(True)
        self.facts = QLabel()
        self.facts.setWordWrap(True)
        self.cell = QDoubleSpinBox()
        self.cell.setMinimumWidth(90)
        self.cell.setRange(0.0, 1.0e6)
        self.cell.setDecimals(3)
        self.cell.setSuffix(" m")
        self.cell.setSpecialValueText("as geo.dat")
        self.cell.setToolTip("Cells of the raster; 0: the spacing of geo.dat's points")
        self.button = QPushButton(f"Make {subgrid.FILE}")
        self.button.setToolTip(
            "Interpolate geo.dat onto the raster, and set A 237 1 with the semi-implicit "
            "step (A 210 11)"
        )
        self.button.clicked.connect(self.make)
        row = QHBoxLayout()
        row.addWidget(QLabel("Cells"))
        row.addWidget(self.cell, 1)
        row.addWidget(self.button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.note)
        layout.addWidget(self.facts)
        layout.addLayout(row)

    def usable(self) -> str:
        case = self.panel.case_id
        if not case or case not in self.session.scene:
            return "Open a case first."
        if self.panel.solver() != "SFLOW":
            return "This is for SFLOW (A 10 2 in ctrl.txt)."
        return ""

    def refresh(self) -> None:
        why = self.usable()
        self.button.setEnabled(not why)
        if why:
            self.facts.setText(why)
        elif self.isVisible():
            self._facts()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self.usable():
            self._facts()

    def _facts(self) -> None:
        setup = self.session.data.case_setup(self.panel.case_id, create=True)
        found = subgrid.facts(setup) if setup is not None else []
        self.facts.setText("\n".join(f"{name}: {text}" for name, text, _bad in found))
        bad = any(bad for _n, _t, bad in found)
        self.facts.setStyleSheet(f"color: {WARNING}" if bad else "")

    def make(self) -> None:
        try:
            raster, done = self.session.make_subgrid(
                self.cell.value() or None, case=self.panel.case_id
            )
        except (OSError, ValueError) as error:
            self.message.emit(str(error), True)
            return
        ny, nx = raster.z.shape
        text = f"{subgrid.FILE}: {nx} × {ny} cells of {raster.cell:g} m"
        if done:
            text += f"; set in ctrl.txt too: {', '.join(done)}"
        self.message.emit(text, False)
        self.refresh()
