# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The Solid builder of the set-up: a solid put together from parts
(``core.solid_builder``), for the shapes the *Solids* tool does not have.

Boxes, cylinders, cones, pipes, spheres, wedges, an outline pulled up, a profile along a
line, STL files, and whole structures with their own numbers (an ogee weir with piers, a
lock chamber, ...): each is added to what is there, cut out of it, or cut with it, in the
order of the list. The result is one closed surface without overlaps, written at once as
the STL file DIVEMesh or REEF3D reads, with the command that reads it. *Add* puts a part
in the middle of the domain, *Draw* lays its plan in the 2D top view of the 3D view. The
part chosen lights up there. A change that makes no solid is refused and said; every
other one is an undo step.
"""

from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core import solid_builder as sb
from lagoonviz.core import solid_templates

INDEX_ROLE = Qt.UserRole
AREA, OUTLINE, LINE = "solid part", "solid's outline", "solid's line"
SIGNS = {"add": "+", "subtract": "−", "intersect": "∩"}
OPERATIONS = {
    "add": ("Add", "Joined with what is there"),
    "subtract": ("Subtract", "Cut out of what is there: a hole, a recess"),
    "intersect": ("Intersect", "Only what is in both stays"),
}
NOTE = (
    "A solid from parts, joined to one closed surface: what overlaps is counted once. "
    "Written at once as the STL file named below."
)


def _narrow(box: QComboBox) -> QComboBox:
    """A list that does not make the panel as wide as its longest entry."""
    box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    box.setMinimumContentsLength(8)
    return box


class SolidBuilderTab(QWidget):
    """The parts of one solid: a list, a form for the one chosen (module doc)."""

    #: drag an area, trace a line in the 2D top view: (case id, purpose[, points])
    drawArea = Signal(str, str)
    drawLine = Signal(str, str, object)
    #: a message for the panel's status line: (text, error)
    message = Signal(str, bool)

    def __init__(self, panel, parent=None) -> None:
        super().__init__(parent)
        self.panel = panel
        self.session = panel.session
        #: the file built, and the index of the part chosen
        self.file = sb.SOLID
        self._chosen: int | None = None
        #: (shape, part to lay anew or None) of what is being drawn
        self._drawing: tuple[str, int | None] | None = None
        self._shown: str | None = None
        self.fields: dict[str, QLineEdit | QComboBox] = {}

        self.note = QLabel(NOTE)
        self.note.setWordWrap(True)
        self.file_box = _narrow(QComboBox())
        self.file_box.setToolTip(
            "The solid: the case's structures (solid.stl) or the hull of a floating body "
            "(floating.stl; the next bodies floating-1.stl, ...)"
        )
        self.file_box.activated.connect(self._file_chosen)
        self.reader_box = _narrow(QComboBox())
        self.reader_box.setToolTip("What reads solid.stl")
        self.reader_box.activated.connect(self._reader_chosen)
        files = QHBoxLayout()
        files.setContentsMargins(0, 0, 0, 0)
        files.addWidget(QLabel("Solid"))
        files.addWidget(self.file_box, 1)
        self.reader_label = QLabel("read by")
        files.addWidget(self.reader_label)
        files.addWidget(self.reader_box, 1)

        self.start_button = QPushButton("Start from the file that is there")
        self.start_button.setToolTip(
            "The case has this STL already, made elsewhere: it becomes the first part, its "
            "overlaps joined. The file itself is kept as a part's file"
        )
        self.start_button.clicked.connect(self.start_from_file)

        self.kind_box = _narrow(QComboBox())
        for shape in sb.SHAPES:
            if shape.word != "stl":
                self.kind_box.addItem(shape.title, shape.word)
                self.kind_box.setItemData(self.kind_box.count() - 1, shape.tip, Qt.ToolTipRole)
        self.kind_box.insertSeparator(self.kind_box.count())
        for shape in sb.TEMPLATES:
            self.kind_box.addItem(shape.title, shape.word)
            self.kind_box.setItemData(self.kind_box.count() - 1, shape.tip, Qt.ToolTipRole)
        self.kind_box.setMaxVisibleItems(self.kind_box.count())
        self.kind_box.setToolTip("A shape, or a whole structure with its own numbers")
        self.kind_box.currentIndexChanged.connect(lambda _i: self._buttons())
        self.add_button = QPushButton("Add")
        self.add_button.setToolTip("Add one in the middle of the domain; change it below")
        self.add_button.clicked.connect(lambda: self.add())
        self.draw_button = QPushButton("Draw")
        self.draw_button.setToolTip(
            "Lay it in the 2D top view of the 3D view: drag its area; for an outline or a "
            "profile's line click its points, Enter or a double click ends it. Esc stops"
        )
        self.draw_button.clicked.connect(self.draw)
        self.import_button = QPushButton("Import STL…")
        self.import_button.setToolTip(
            "A closed surface from another program, ASCII or binary: copied into the case "
            "folder as a part"
        )
        self.import_button.clicked.connect(self._ask_import)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.kind_box, 1)
        for button in (self.add_button, self.draw_button, self.import_button):
            row.addWidget(button)

        self.tree = QTreeWidget()
        self.tree.setObjectName("solidParts")
        self.tree.setHeaderLabels(["Part", "Where"])
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.setMinimumHeight(110)
        self.tree.itemSelectionChanged.connect(self._on_select)

        self.up_button = self._tool("↑", "Earlier: the parts are put together in this order")
        self.up_button.clicked.connect(lambda: self.shift(-1))
        self.down_button = self._tool("↓", "Later: the parts are put together in this order")
        self.down_button.clicked.connect(lambda: self.shift(1))
        self.double_button = QPushButton("Duplicate")
        self.double_button.setToolTip("One more like it, at the end of the list")
        self.double_button.clicked.connect(self.duplicate)
        self.redraw_button = QPushButton("Draw again")
        self.redraw_button.setToolTip("Lay its outline or line anew in the 2D top view")
        self.redraw_button.clicked.connect(self.draw_again)
        self.apart_button = QPushButton("Take apart")
        self.apart_button.setToolTip(
            "Its pieces as ordinary parts, to change each by itself; the solid stays as it is"
        )
        self.apart_button.clicked.connect(self.take_apart)
        self.remove_button = QPushButton("Remove")
        self.remove_button.clicked.connect(self.remove_selected)
        tools = QHBoxLayout()
        tools.setContentsMargins(0, 0, 0, 0)
        for button in (
            self.up_button,
            self.down_button,
            self.double_button,
            self.redraw_button,
            self.apart_button,
            self.remove_button,
        ):
            tools.addWidget(button)
        tools.addStretch(1)

        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setTextFormat(Qt.PlainText)

        self.box = QGroupBox()
        self.form = QFormLayout(self.box)
        self.form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.name_field = QLineEdit()
        self.name_field.editingFinished.connect(self._rename)
        self.operation_box = _narrow(QComboBox())
        for word, (title, tip) in OPERATIONS.items():
            self.operation_box.addItem(title, word)
            self.operation_box.setItemData(self.operation_box.count() - 1, tip, Qt.ToolTipRole)
        self.operation_box.activated.connect(
            lambda _i: self._change(operation=self.operation_box.currentData())
        )
        self.place = QGroupBox("Turn, move, copy")
        place = QFormLayout(self.place)
        place.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.triples: dict[str, list[QLineEdit]] = {}
        for key, name, tip in (
            ("turn", "turn about x, y, z [°]", "About its own middle: first x, then y, then z"),
            ("move", "move by x, y, z [m]", "Added to where its values put it"),
        ):
            place.addRow(name, self._triple(key, tip))
        self.copies_box = QSpinBox()
        self.copies_box.setRange(1, sb.MOST_COPIES)
        self.copies_box.setToolTip("How many there are in a row, itself too")
        self.copies_box.editingFinished.connect(self._commit_copies)
        place.addRow("how many", self.copies_box)
        place.addRow("step x, y, z [m]", self._triple("step", "From one of them to the next"))

        body = QWidget()
        column = QVBoxLayout(body)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.box)
        column.addWidget(self.place)
        column.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.note)
        layout.addLayout(files)
        layout.addWidget(self.start_button)
        layout.addLayout(row)
        layout.addWidget(self.tree, 2)
        layout.addLayout(tools)
        layout.addWidget(self.result)
        layout.addWidget(scroll, 3)

    @staticmethod
    def _tool(text: str, tip: str) -> QToolButton:
        button = QToolButton()
        button.setText(text)
        button.setToolTip(tip)
        return button

    def _triple(self, key: str, tip: str) -> QWidget:
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self.triples[key] = []
        for axis in "xyz":
            field = QLineEdit()
            field.setMinimumWidth(36)
            field.setPlaceholderText(axis)
            field.setToolTip(tip)
            field.editingFinished.connect(lambda k=key: self._commit_triple(k))
            self.triples[key].append(field)
            row.addWidget(field, 1)
        return holder

    # ------------------------------------------------------------- the case
    def solids(self) -> sb.Solids | None:
        """The case's solids, read anew (None: none, no case, not readable)."""
        case = self.panel.case_id
        if not case or case not in self.session.scene:
            return None
        try:
            return self.session.solids(case)
        except (OSError, ValueError) as error:
            self.result.setText(str(error))
            return None

    def recipe(self) -> sb.Recipe | None:
        solids = self.solids()
        return solids.recipes.get(self.file) if solids is not None else None

    def selected(self) -> sb.Part | None:
        recipe = self.recipe()
        if recipe is None or self._chosen is None or self._chosen >= len(recipe.parts):
            return None
        return recipe.parts[self._chosen]

    def _folder(self):
        case = self.panel.case_id
        if not case or case not in self.session.scene:
            return None
        return self.session.data.case_folder(case)

    def refresh(self) -> None:
        """The parts of the solid again from solids.json, the one chosen kept."""
        folder = self._folder()
        self.result.setText("")
        solids = self.solids()
        recipes = solids.recipes if solids is not None else {}
        self._fill_files(folder, recipes)
        recipe = recipes.get(self.file)
        parts = recipe.parts if recipe is not None else []
        if self._chosen is not None and self._chosen >= len(parts):
            self._chosen = None
        self.tree.blockSignals(True)
        self.tree.clear()
        for index, part in enumerate(parts):
            item = QTreeWidgetItem([f"{SIGNS[part.operation]} {part.title}", part.describe()])
            item.setData(0, INDEX_ROLE, index)
            item.setToolTip(0, f"{OPERATIONS[part.operation][0]}: {sb.BY_WORD[part.shape].title}")
            item.setToolTip(1, part.describe())
            self.tree.addTopLevelItem(item)
            if index == self._chosen:
                self.tree.setCurrentItem(item)
        self.tree.resizeColumnToContents(0)
        self.tree.blockSignals(False)
        foreign = (
            folder is not None
            and not parts
            and (folder / self.file).is_file()
            and not sb.made_here(folder / self.file)
        )
        self.start_button.setVisible(foreign)
        if parts:
            try:
                self.result.setText(f"{self.file}: {sb.built(recipe, folder).describe()}")
            except ValueError as error:
                self.result.setText(f"{self.file} cannot be built: {error}")
        elif foreign:
            self.result.setText(f"{self.file} is there, made elsewhere.")
        elif not self.result.text():
            self.result.setText("Open a case first." if folder is None else "")
        self.result.setVisible(bool(self.result.text()))
        self._show()
        self._buttons(foreign)

    def _fill_files(self, folder, recipes) -> None:
        hulls = {n for n in recipes if n != sb.SOLID} | {sb.FLOATING}
        if folder is not None:
            hulls |= {p.name for p in folder.glob("floating*.stl") if sb.is_target(p.name)}

        def number(name):
            digits = name.removeprefix("floating").removesuffix(".stl").strip("-")
            return int(digits or 0)

        names = [sb.SOLID, *sorted(hulls, key=number)]
        names.append(f"floating-{number(names[-1]) + 1}.stl")
        if self.file not in names:
            self.file, self._chosen = sb.SOLID, None
        self.file_box.clear()
        for name in names:
            text = f"{name} ({len(recipes[name].parts)})" if name in recipes else name
            self.file_box.addItem(text, name)
        self.file_box.setCurrentIndex(names.index(self.file))
        self.reader_box.clear()
        solver = self.panel.solver() if folder is not None else ""
        now = recipes[sb.SOLID].reader if sb.SOLID in recipes else "S 1"
        for code, (_file, modules, words) in sb.READERS.items():
            if not modules or solver in modules or code == now:
                self.reader_box.addItem(f"{words} ({code})", code)
        self.reader_box.setCurrentIndex(max(self.reader_box.findData(now), 0))
        for widget in (self.reader_label, self.reader_box):
            widget.setVisible(self.file == sb.SOLID)
        self.reader_box.setEnabled(sb.SOLID in recipes)

    def _buttons(self, foreign: bool | None = None) -> None:
        if foreign is None:
            foreign = not self.start_button.isHidden()
        can = self._folder() is not None and not foreign
        shape = sb.BY_WORD.get(self.kind_box.currentData() or "")
        for widget in (self.kind_box, self.add_button, self.import_button):
            widget.setEnabled(can)
        self.draw_button.setEnabled(can and shape is not None and bool(shape.drawn))
        part = self.selected()
        for button in (self.double_button, self.remove_button):
            button.setEnabled(part is not None)
        self.redraw_button.setVisible(
            part is not None and sb.BY_WORD[part.shape].drawn in ("outline", "line")
        )
        self.apart_button.setVisible(
            part is not None and solid_templates.can_be_taken_apart(part.shape)
        )
        self.up_button.setEnabled(part is not None and self._chosen > 0)
        self.down_button.setEnabled(
            part is not None and self._chosen < self.tree.topLevelItemCount() - 1
        )

    # ------------------------------------------------------------- the form
    def _show(self) -> None:
        """The part chosen in the form: built anew for another shape, else only its
        values, so a field being edited keeps the cursor."""
        part = self.selected()
        self.box.setVisible(part is not None)
        self.place.setVisible(part is not None)
        word = part.shape if part is not None else None
        if word != self._shown:
            self._shown = word
            self._build(word)
        if part is None:
            return
        self.box.setTitle(sb.BY_WORD[part.shape].title)
        self._fill(self.name_field, part.name)
        self.name_field.setPlaceholderText(sb.BY_WORD[part.shape].title)
        self.operation_box.setCurrentIndex(self.operation_box.findData(part.operation))
        for value in sb.BY_WORD[part.shape].values:
            given = part.values[value.key]
            if value.kind == "choice":
                box = self.fields[value.key]
                box.setCurrentIndex(box.findData(given))
                continue
            if value.kind == "points":
                text = sb.points_text(given)
            else:
                text = given if value.kind == "file" else f"{given:.10g}"
            self._fill(self.fields[value.key], text)
        for key, fields in self.triples.items():
            for field, number in zip(fields, getattr(part, key), strict=True):
                self._fill(field, f"{number:.10g}")
                field.setEnabled(key != "step" or part.copies > 1)
        if not self.copies_box.hasFocus():
            self.copies_box.setValue(part.copies)

    @staticmethod
    def _fill(field: QLineEdit, text: str) -> None:
        if not field.hasFocus() and field.text() != text:
            field.setText(text)
            field.setCursorPosition(0)

    def _build(self, word: str | None) -> None:
        for kept in (self.name_field, self.operation_box):
            if self.form.indexOf(kept) >= 0:
                taken = self.form.takeRow(kept)
                if taken.labelItem is not None and taken.labelItem.widget() is not None:
                    taken.labelItem.widget().deleteLater()
            kept.setParent(self)
            kept.hide()
        while self.form.rowCount():
            self.form.removeRow(0)
        self.fields = {}
        if word is None:
            return
        for name, kept in (("name", self.name_field), ("does", self.operation_box)):
            self.form.addRow(name, kept)
            kept.show()
        for value in sb.BY_WORD[word].values:
            if value.kind == "choice":
                box = self.fields[value.key] = _narrow(QComboBox())
                box.setToolTip(value.tip or value.name)
                for choice, name in value.choices:
                    box.addItem(name, choice)
                box.activated.connect(
                    lambda _i, k=value.key, b=box: self._change(values={k: b.currentData()})
                )
                self.form.addRow(value.name, box)
                continue
            field = QLineEdit()
            field.setToolTip(value.tip or value.name)
            field.setReadOnly(value.kind == "file")
            field.editingFinished.connect(lambda k=value.key: self._commit(k))
            self.fields[value.key] = field
            self.form.addRow(value.name, field)

    # ------------------------------------------------------------- edits
    def _try(self, change) -> bool:
        """Do a change of the session; one that makes no solid is said, and undone in
        the form."""
        try:
            done = change()
        except (OSError, ValueError) as error:
            self.message.emit(str(error), True)
            self.refresh()
            return False
        if isinstance(done, list) and done:
            self.message.emit("Set in the input files too: " + ", ".join(done), False)
        self.refresh()
        self.highlight()
        return True

    def _change(self, **changes) -> bool:
        if self.selected() is None:
            return False
        return self._try(
            lambda: self.session.change_solid_part(
                self._chosen, file=self.file, case=self.panel.case_id, **changes
            )
        )

    def _typed(self, text: str, value: sb.Value):
        if value.kind == "points":
            return sb.parse_points(text)
        number = float(text)
        if not math.isfinite(number):
            raise ValueError(text)
        return int(number) if value.kind == "count" and number.is_integer() else number

    def _commit(self, key: str) -> None:
        part, field = self.selected(), self.fields.get(key)
        if part is None or not isinstance(field, QLineEdit) or field.isReadOnly():
            return
        value = next(v for v in sb.BY_WORD[part.shape].values if v.key == key)
        old = part.values[key]
        if field.text() == (sb.points_text(old) if value.kind == "points" else f"{old:.10g}"):
            return  # (as shown: not rounded by a look at it)
        try:
            new = self._typed(field.text(), value)
        except ValueError as error:
            text = str(error) if value.kind == "points" else "it must be a number"
            self.message.emit(f"{value.name}: {text}", True)
            return
        if new != old:
            self._change(values={key: new})

    def _commit_triple(self, key: str) -> None:
        part = self.selected()
        if part is None:
            return
        fields = self.triples[key]
        if [f.text() for f in fields] == [f"{v:.10g}" for v in getattr(part, key)]:
            return
        try:
            new = tuple(float(f.text() or 0) for f in fields)
        except ValueError:
            self.message.emit(f"{key}: three numbers", True)
            return
        if new != getattr(part, key):
            self._change(**{key: new})

    def _commit_copies(self) -> None:
        part, count = self.selected(), self.copies_box.value()
        if part is None or count == part.copies:
            return
        changes = {"copies": count}
        if count > 1 and not any(part.step):  # side by side along x, half its size apart
            corners = sb.built(self.recipe(), self._folder()).parts[self._chosen]
            wide = float(corners[:, :, 0].max() - corners[:, :, 0].min())
            changes["step"] = (float(f"{1.5 * wide:.4g}"), 0.0, 0.0)
        self._change(**changes)

    def _rename(self) -> None:
        part = self.selected()
        name = " ".join(self.name_field.text().split())
        if part is not None and name != part.name:
            self._change(name=name)

    def _put(self, part: sb.Part) -> bool:
        """One more part at the end of the list, chosen."""
        recipe = self.recipe()
        before, self._chosen = self._chosen, len(recipe.parts) if recipe is not None else 0
        values = part.to_dict()["values"]
        options = {k: getattr(part, k) for k in ("name", "turn", "move") if any(getattr(part, k))}
        if part.copies > 1:
            options |= {"copies": part.copies, "step": part.step}
        done = self._try(
            lambda: self.session.add_solid_part(
                part.shape,
                values,
                part.operation,
                file=self.file,
                case=self.panel.case_id,
                **options,
            )
        )
        if not done:
            self._chosen = before
            self.refresh()
        return done

    def add(self, shape: str = "", area=None, values=None) -> bool:
        """A part of the shape chosen (or ``shape``) in the middle of the domain or over
        ``area``, with ``values`` in place of its usual ones; chosen."""
        shape = shape or self.kind_box.currentData() or ""
        if not shape or self._folder() is None:
            return False
        try:
            part = self.session.solid_part_default(shape, self.panel.case_id, area)
            if values:
                part = part.changed(values=values)
        except ValueError as error:
            self.message.emit(str(error), True)
            return False
        done = self._put(part)
        if done:
            self.message.emit(f"Added: {part.title}. Change it below", False)
        return done

    def duplicate(self) -> None:
        part = self.selected()
        if part is not None:
            self._put(part.changed(name=f"{part.name} copy" if part.name else ""))

    def take_apart(self) -> None:
        """The template chosen as the parts it is put together from; the first is chosen."""
        if self.selected() is not None:
            self._try(
                lambda: self.session.take_solid_part_apart(
                    self._chosen, file=self.file, case=self.panel.case_id
                )
            )

    def shift(self, by: int) -> None:
        """The part chosen earlier or later in the list."""
        if self.selected() is None:
            return
        old, new = self._chosen, self._chosen + by
        if not 0 <= new < self.tree.topLevelItemCount():
            return
        self._chosen = new
        if not self._try(
            lambda: self.session.move_solid_part(old, new, file=self.file, case=self.panel.case_id)
        ):
            self._chosen = old
            self.refresh()

    def remove_selected(self) -> None:
        index = self._chosen
        if self.selected() is None:
            return
        self._chosen = None
        if not self._try(
            lambda: self.session.remove_solid_part(index, file=self.file, case=self.panel.case_id)
        ):
            self._chosen = index
            self.refresh()

    # ------------------------------------------------------------- files
    def _file_chosen(self, index: int) -> None:
        name = self.file_box.itemData(index)
        if name and name != self.file:
            self.file, self._chosen = name, None
            self.refresh()
            self.highlight()

    def _reader_chosen(self, index: int) -> None:
        reader = self.reader_box.itemData(index)
        recipe = self.recipe()
        if reader and recipe is not None and reader != recipe.reader:
            self._try(lambda: self.session.set_solid_reader(reader, case=self.panel.case_id))

    def start_from_file(self) -> None:
        self._chosen = 0
        self._try(lambda: self.session.start_solid_from_file(self.file, case=self.panel.case_id))

    def _ask_import(self) -> None:
        folder = self._folder()
        path, _ = QFileDialog.getOpenFileName(
            self, "Import an STL surface", str(folder or ""), "STL surfaces (*.stl *.STL)"
        )
        if path:
            self.import_stl(path)

    def import_stl(self, path) -> bool:
        """An STL file as one more part, chosen."""
        recipe = self.recipe()
        before, self._chosen = self._chosen, len(recipe.parts) if recipe is not None else 0
        done = self._try(
            lambda: self.session.import_solid_part(path, file=self.file, case=self.panel.case_id)
        )
        if not done:
            self._chosen = before
            self.refresh()
        return done

    # ------------------------------------------------------------- drawing
    def draw(self) -> None:
        shape = sb.BY_WORD.get(self.kind_box.currentData() or "")
        if shape is None or not shape.drawn or not self.panel.case_id:
            return
        self._drawing = (shape.word, None)
        self._start_drawing(shape)

    def draw_again(self) -> None:
        part = self.selected()
        if part is None:
            return
        shape = sb.BY_WORD[part.shape]
        self._drawing = (shape.word, self._chosen)
        self._start_drawing(shape)

    def _start_drawing(self, shape: sb.Shape) -> None:
        case = self.panel.case_id
        if shape.drawn == "area":
            self.drawArea.emit(case, AREA)
        else:
            self.drawLine.emit(case, OUTLINE if shape.drawn == "outline" else LINE, None)

    def area_drawn(self, purpose: str, area) -> None:
        """The plan dragged in the 2D view: the part over it."""
        if purpose != AREA or self._drawing is None:
            return
        (shape, _again), self._drawing = self._drawing, None
        x0, x1, y0, y1 = (round(float(v), 3) for v in area)
        if x1 <= x0 or y1 <= y0:
            self.message.emit("The area drawn is too small", True)
            return
        self.add(shape, (x0, x1, y0, y1))

    def line_drawn(self, purpose: str, points) -> None:
        """The points clicked in the 2D view (None: stopped)."""
        if purpose not in (OUTLINE, LINE) or self._drawing is None:
            return
        (shape, again), self._drawing = self._drawing, None
        if points is None:
            return
        points = [[round(float(x), 3), round(float(y), 3)] for x, y in points]
        values = {"points" if shape == "outline" else "line": points}
        if again is None:
            self.add(shape, values=values)
        else:
            self._chosen = again
            self._change(values=values)

    # ------------------------------------------------------------- selection
    def _on_select(self) -> None:
        items = self.tree.selectedItems()
        self._chosen = int(items[0].data(0, INDEX_ROLE)) if items else None
        self._show()
        self._buttons()
        self.highlight()

    def select(self, index: int) -> None:
        self._chosen = index
        self.refresh()
        self.highlight()

    def highlight(self) -> None:
        """The part chosen lit up in the 3D view."""
        if self.panel.case_id:
            chosen = self.selected() is not None
            self.session.data.set_highlight(
                self.panel.case_id, sb.FILE, self.file if chosen else "", self._chosen or 0
            )
