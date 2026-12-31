# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""*Build a solid* of the set-up: a structure or a floating body put together from parts
(``core.solid_builder``), for the shapes the *Solids* tool does not have.

The page goes from top to bottom as one works: what is built (the case's structures, or a
floating body), *Add a part* (pictures of the shapes and whole structures,
``solid_gallery``), the parts in their order, the numbers of the one chosen, and what
comes next (*Run DIVEMesh*). A part is added to what is there, cut out of it, or keeps only
what both have in common. The result is one closed surface without overlaps, written at once
as the STL file DIVEMesh or REEF3D reads, with the command that reads it. A new part
stands beside the others, one that is cut out goes through the part chosen; or it is
drawn in the 2D top view. The part chosen lights up in the 3D view. A change that makes no
solid is refused and said on the page; every other one is an undo step.
"""

from __future__ import annotations

import math
import re

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core import packages, solid_templates
from lagoonviz.core import solid_builder as sb
from lagoonviz.gui.jobs import run_job
from lagoonviz.gui.panels.solid_gallery import SolidGallery, picture
from lagoonviz.gui.theme import COLORS

INDEX_ROLE = Qt.UserRole
AREA, OUTLINE, LINE = "solid part", "solid's outline", "solid's line"
#: what a part does: in the list, in the form, a line on it
OPERATIONS = {
    "add": ("added", "is added", "Joined with what is there"),
    "subtract": ("cut out", "is cut out", "A hole, a recess, a culvert"),
    "intersect": ("in common", "keeps what both have", "Only what is in both stays"),
}
#: how solid.stl is used, by what reads it
USES = {
    "S 1": "as walls in the grid (DIVEMesh)",
    "A 590": "immersed, without DIVEMesh (NHFLOW)",
    "B 230": "as porous rock (NHFLOW)",
}
NEEDS = ("manifold3d>=4.0", "manifold3d")
ROWS = 7  #: of the list before it scrolls
WRONG = "#e5484d"


def _narrow(box: QComboBox) -> QComboBox:
    """A list that does not make the panel as wide as its longest entry."""
    box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    box.setMinimumContentsLength(8)
    return box


def _number(text: str) -> float:
    """A number as typed, 0,5 as well as 0.5."""
    text = text.strip()
    if text.count(",") == 1 and "." not in text:
        text = text.replace(",", ".")
    number = float(text)
    if not math.isfinite(number):
        raise ValueError(text)
    return number


def form_rows(values) -> list[tuple[str, list[sb.Value], str]]:
    """The values of a shape as rows of the form, (label, values, the word between them):
    a start and its end, and the coordinates of a point, share one."""
    rows: list[tuple[str, list[sb.Value], str]] = []
    left = list(values)

    def split(value) -> tuple[str, str]:
        found = re.fullmatch(r"(.*?)( \[[^\]]*\])?", value.name)
        return found[1], found[2] or ""

    while left:
        name, unit = split(left[0])
        for begin, end in ((" start", " end"), (" from", " to")):
            if (
                name.endswith(begin)
                and len(left) > 1
                and split(left[1])[0] == name.removesuffix(begin) + end
            ):
                rows.append((name.removesuffix(begin) + unit, left[:2], "to"))
                left = left[2:]
                break
        else:
            point = re.fullmatch(r"x (centre|from|to|of its centre)", name)
            count = 1
            for axis in "yz" if point else "":
                if count >= len(left) or split(left[count])[0] != f"{axis} {point[1]}":
                    break
                count += 1
            if count > 1:
                words = "centre" if "centre" in point[1] else point[1]
                rows.append((f"{words} {', '.join('xyz'[:count])}{unit}", left[:count], ""))
            else:
                rows.append((left[0].name, left[:1], ""))
            left = left[count:]
    return rows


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
        #: (shape, operation, part to lay anew or None) of what is being drawn
        self._drawing: tuple[str, str, int | None] | None = None
        self._shown: str | None = None
        self._case = ""
        self.fields: dict[str, QLineEdit | QComboBox] = {}

        # ---- the package it needs, when this installation lacks it
        self.missing = QWidget()
        lacking = QVBoxLayout(self.missing)
        lacking.setContentsMargins(0, 0, 0, 0)
        self.missing_text = QLabel()
        self.missing_text.setWordWrap(True)
        self.install_button = QPushButton("Install it now")
        self.install_button.clicked.connect(self.install)
        lacking.addWidget(self.missing_text)
        lacking.addWidget(self.install_button, 0, Qt.AlignLeft)
        lacking.addStretch(1)

        # ---- 1. what is built
        self.file_box = _narrow(QComboBox())
        self.file_box.activated.connect(self._file_chosen)
        self.reader_box = _narrow(QComboBox())
        self.reader_box.setToolTip("How REEF3D::NHFLOW uses the structures")
        self.reader_box.activated.connect(self._reader_chosen)
        files = QHBoxLayout()
        files.addWidget(QLabel("Build"))
        files.addWidget(self.file_box, 1)
        files.addWidget(self.reader_box, 1)

        self.start_text = QLabel()
        self.start_text.setWordWrap(True)
        self.start_button = QPushButton("Go on from this file")
        self.start_button.setToolTip(
            "It becomes the first part, its overlaps joined; the file itself is kept as that "
            "part's own"
        )
        self.start_button.clicked.connect(self.start_from_file)

        # ---- 2. the parts
        self.add_button = QPushButton("+ Add a part…")
        self.add_button.setToolTip("Boxes, cylinders, whole weirs, breakwaters, hulls, ...")
        self.add_button.clicked.connect(self.ask_part)
        self.import_button = QPushButton("Import STL…")
        self.import_button.setToolTip(
            "A closed surface from another program, ASCII or binary: copied into the case "
            "folder as a part"
        )
        self.import_button.clicked.connect(self._ask_import)
        adding = QHBoxLayout()
        adding.addWidget(self.add_button)
        adding.addWidget(self.import_button)
        adding.addStretch(1)

        self.empty = QLabel(
            "Nothing here yet. <b>Add a part</b>: a box or a cylinder, or a whole weir, breakwater "
            "or hull with its own numbers. Add more, or cut holes out of it; LAGOON joins all of "
            "it to one solid."
        )
        self.empty.setWordWrap(True)
        self.empty.setStyleSheet(f"color: {COLORS['dim']};")
        self.tree = QTreeWidget()
        self.tree.setObjectName("solidParts")
        self.tree.setHeaderLabels(["Part", "", "Where"])
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.setIconSize(QSize(34, 24))
        self.tree.itemSelectionChanged.connect(self._on_select)

        self.up_button = self._tool("↑", "Earlier: the parts are put together in this order")
        self.up_button.clicked.connect(lambda: self.shift(-1))
        self.down_button = self._tool("↓", "Later: the parts are put together in this order")
        self.down_button.clicked.connect(lambda: self.shift(1))
        self.double_button = self._tool("Duplicate", "One more like it, beside it")
        self.double_button.clicked.connect(self.duplicate)
        self.redraw_button = self._tool("Draw again", "Its outline or line anew in the view")
        self.redraw_button.clicked.connect(self.draw_again)
        self.apart_button = self._tool(
            "Take apart",
            "Its pieces as ordinary parts, to change each by itself; the solid stays as it is",
        )
        self.apart_button.clicked.connect(self.take_apart)
        self.remove_button = self._tool("Remove", "Take this part out")
        self.remove_button.clicked.connect(self.remove_selected)
        self.tool_row = QWidget()
        tools = QHBoxLayout(self.tool_row)
        tools.setContentsMargins(0, 0, 0, 0)
        for button in (self.up_button, self.down_button, self.double_button, self.redraw_button):
            tools.addWidget(button)
        tools.addWidget(self.apart_button)
        tools.addStretch(1)
        tools.addWidget(self.remove_button)

        #: what went wrong, or what was done
        self.said = QLabel()
        self.said.setObjectName("solidSaid")
        self.said.setWordWrap(True)

        # ---- 3. the numbers of the part chosen
        self.box = QWidget()
        self.form = QFormLayout(self.box)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        self.name_field = QLineEdit()
        self.name_field.setToolTip("A name of your own for the list")
        self.name_field.editingFinished.connect(self._rename)
        self.operation_box = _narrow(QComboBox())
        self.operation_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        for word, (_short, title, tip) in OPERATIONS.items():
            self.operation_box.addItem(title, word)
            self.operation_box.setItemData(self.operation_box.count() - 1, tip, Qt.ToolTipRole)
        self.operation_box.activated.connect(
            lambda _i: self._change(operation=self.operation_box.currentData())
        )
        self.more_box = QCheckBox("Turn, move or repeat it")
        self.more_box.toggled.connect(lambda on: self.place.setVisible(on))
        self.place = QWidget()
        place = QFormLayout(self.place)
        place.setContentsMargins(16, 0, 0, 0)
        self.triples: dict[str, list[QLineEdit]] = {}
        for key, name, tip in (
            ("turn", "turn about x, y, z [°]", "About its own middle: first x, then y, then z"),
            ("move", "move by x, y, z [m]", "Added to where its numbers put it"),
        ):
            place.addRow(name, self._triple(key, tip))
        self.copies_box = QSpinBox()
        self.copies_box.setRange(1, sb.MOST_COPIES)
        self.copies_box.setToolTip("How many there are in a row, itself too")
        self.copies_box.editingFinished.connect(self._commit_copies)
        place.addRow("how many in a row", self.copies_box)
        place.addRow("from one to the next [m]", self._triple("step", "Along x, y and z"))
        self.place.hide()
        body = QWidget()
        column = QVBoxLayout(body)
        column.setContentsMargins(0, 4, 6, 0)
        column.addWidget(self.box)
        column.addWidget(self.more_box)
        column.addWidget(self.place)
        column.addStretch(1)
        self.numbers = QScrollArea()
        self.numbers.setFrameShape(QScrollArea.NoFrame)
        self.numbers.setWidgetResizable(True)
        self.numbers.setWidget(body)
        self.numbers.setMinimumHeight(120)

        # ---- 4. what it became, what comes next
        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setTextFormat(Qt.PlainText)
        self.result.setStyleSheet(f"color: {COLORS['dim']};")
        self.next_button = QPushButton()
        self.next_button.clicked.connect(self._go_on)
        self._next = ""
        ending = QHBoxLayout()
        ending.addWidget(self.result, 1)
        ending.addWidget(self.next_button)

        self.work = QWidget()
        layout = QVBoxLayout(self.work)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(files)
        layout.addWidget(self.start_text)
        layout.addWidget(self.start_button, 0, Qt.AlignLeft)
        layout.addLayout(adding)
        layout.addWidget(self.empty)
        layout.addWidget(self.tree)
        layout.addWidget(self.tool_row)
        layout.addWidget(self.said)
        layout.addWidget(self.numbers, 1)
        layout.addStretch(0)
        layout.addLayout(ending)
        whole = QVBoxLayout(self)
        whole.setContentsMargins(4, 4, 4, 4)
        whole.addWidget(self.missing)
        whole.addWidget(self.work, 1)
        self._can_build = packages.there(NEEDS[1])
        self._say("")

    @staticmethod
    def _tool(text: str, tip: str) -> QPushButton:
        button = QPushButton(text)
        button.setToolTip(tip)
        if len(text) == 1:
            button.setFixedWidth(34)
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

    def _say(self, text: str, error: bool = False) -> None:
        """A line on the page itself, and in the panel's status line."""
        self.said.setText(text)
        self.said.setStyleSheet(f"color: {WRONG if error else COLORS['dim']};")
        self.said.setVisible(bool(text))
        if text:
            self.message.emit(text, error)

    # ------------------------------------------------------------- the package
    def install(self) -> None:
        """Manifold into LAGOON's own Python, by the user's click."""
        self.install_button.setEnabled(False)

        def done(_result) -> None:
            self.install_button.setEnabled(True)
            self._can_build = packages.there(NEEDS[1])
            self.refresh()

        def failed(text: str) -> None:
            self.install_button.setEnabled(True)
            self._lacking(f"It could not be installed: {text}")

        run_job(self, "Install manifold3d", lambda _p: packages.install(*NEEDS), done, failed)

    def _lacking(self, more: str = "") -> None:
        command = packages.install_command(NEEDS[0])
        text = (
            "Building solids needs a small package, <b>manifold3d</b>, that this installation of "
            "LAGOON does not have yet."
        )
        if command is None:
            text += " Please install LAGOON again (on a Mac: <i>setup_lagoon.command</i>)."
        if more:
            text += f"<br><span style='color:{WRONG}'>{more}</span>"
        self.missing_text.setText(text)
        self.install_button.setVisible(command is not None)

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
        self.missing.setVisible(not self._can_build)
        self.work.setVisible(self._can_build)
        if not self._can_build:
            self._lacking()
            return
        folder = self._folder()
        if self.panel.case_id != self._case:
            self._case, self._chosen = self.panel.case_id, None
            self._say("")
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
            does = OPERATIONS[part.operation]
            item = QTreeWidgetItem([part.title, does[0], part.describe()])
            item.setData(0, INDEX_ROLE, index)
            item.setIcon(0, QIcon(picture(part.shape)))
            item.setToolTip(0, f"{sb.BY_WORD[part.shape].title}: {does[1]}")
            item.setToolTip(2, part.describe())
            self.tree.addTopLevelItem(item)
            if index == self._chosen:
                self.tree.setCurrentItem(item)
        for column in (0, 1):
            self.tree.resizeColumnToContents(column)
        self.tree.blockSignals(False)
        self._fit_list(len(parts))
        foreign = (
            folder is not None
            and not parts
            and (folder / self.file).is_file()
            and not sb.made_here(folder / self.file)
        )
        self.start_text.setText(
            f"The case has a {self.file} already, made elsewhere. Go on from it, and it becomes "
            "the first part."
            if foreign
            else ""
        )
        for widget in (self.start_text, self.start_button):
            widget.setVisible(foreign)
        for widget in (self.tree, self.tool_row):
            widget.setVisible(bool(parts))
        self.empty.setVisible(not parts and not foreign and folder is not None)
        if parts:
            try:
                whole = sb.built(recipe, folder)
                x0, y0, z0, x1, y1, z1 = whole.box
                self.result.setText(
                    f"Together: {x1 - x0:.4g} × {y1 - y0:.4g} × {z1 - z0:.4g} m, "
                    f"{whole.volume:.4g} m³"
                    + (f", in {whole.bodies} separate pieces" if whole.bodies > 1 else "")
                )
                self.result.setToolTip(f"{self.file}: {whole.describe()}")
            except ValueError as error:
                self.result.setText(f"{self.file} cannot be built: {error}")
        elif folder is None and not self.result.text():
            self.result.setText("Open or start a case first.")
        self._tell_next(folder, recipe)
        self._show()
        self._buttons(foreign)

    def _fit_list(self, count: int) -> None:
        """The list as high as its parts, up to ROWS: the numbers below stay in sight."""
        row = max(self.tree.sizeHintForRow(0), 24) if count else 24
        head = self.tree.header().sizeHint().height()
        self.tree.setFixedHeight(head + row * min(max(count, 1), ROWS) + 6)

    def _tell_next(self, folder, recipe) -> None:
        """What is left to do until a run has the solid: DIVEMesh, or the body's switch."""
        text, self._next = "", ""
        if recipe is not None and recipe.parts and folder is not None:
            if recipe.reader == "S 1":
                made = [f.stat().st_mtime for f in (folder / "DIVEMesh_Grid").glob("*")]
                stl = folder / self.file
                if not made or stl.is_file() and stl.stat().st_mtime > max(made):
                    text, self._next = "Put it in the grid", "grid"
                    self.next_button.setToolTip(
                        "Run DIVEMesh: the grid does not have the solid as it is now"
                    )
            elif recipe.reader == sb.HULL_READER:
                ctrl = self.session.input_file("ctrl.txt", self.panel.case_id)
                if ctrl is None or not ctrl.value("X 10"):
                    text, self._next = "Let it float…", "body"
                    self.next_button.setToolTip(
                        "The floating body is not switched on yet (X 10): to its settings"
                    )
        self.next_button.setText(text)
        self.next_button.setVisible(bool(text))

    def _go_on(self) -> None:
        if self._next == "grid":
            self.panel.run_divemesh()
        elif self._next == "body":
            self.panel.guided.select("modules.floating.body")

    def _fill_files(self, folder, recipes) -> None:
        hulls = {n for n in recipes if n != sb.SOLID}
        if folder is not None:
            hulls |= {p.name for p in folder.glob("floating*.stl") if sb.is_target(p.name)}

        def number(name):
            digits = name.removeprefix("floating").removesuffix(".stl").strip("-")
            return int(digits or 0)

        names = [sb.SOLID, *sorted(hulls, key=number)]
        # (one more body than there are)
        names.append(sb.FLOATING if len(names) == 1 else f"floating-{number(names[-1]) + 1}.stl")
        if self.file not in names:
            self.file, self._chosen = sb.SOLID, None
        self.file_box.clear()
        for name in names:
            if name == sb.SOLID:
                text = "Structures that stand still"
            elif len(names) == 2:
                text = "A floating body"
            else:
                text = f"Floating body {number(name) + 1}"
                text += "" if name in hulls else " (new)"
            self.file_box.addItem(text, name)
            self.file_box.setItemData(self.file_box.count() - 1, name, Qt.ToolTipRole)
        self.file_box.setCurrentIndex(names.index(self.file))
        self.file_box.setToolTip(f"Written as {self.file} in the case folder")
        self.reader_box.clear()
        solver = self.panel.solver() if folder is not None else ""
        now = recipes[sb.SOLID].reader if sb.SOLID in recipes else "S 1"
        for code, (_file, modules, _words) in sb.READERS.items():
            if not modules or solver in modules or code == now:
                self.reader_box.addItem(USES[code], code)
                self.reader_box.setItemData(
                    self.reader_box.count() - 1, f"solid.stl is read by {code}", Qt.ToolTipRole
                )
        self.reader_box.setCurrentIndex(max(self.reader_box.findData(now), 0))
        # (one way only, as in CFD: nothing to ask)
        self.reader_box.setVisible(self.file == sb.SOLID and self.reader_box.count() > 1)
        self.reader_box.setEnabled(sb.SOLID in recipes)

    def _buttons(self, foreign: bool | None = None) -> None:
        if foreign is None:
            foreign = not self.start_button.isHidden()
        can = self._folder() is not None and not foreign
        for widget in (self.add_button, self.import_button):
            widget.setEnabled(can)
        recipe, part = self.recipe(), self.selected()
        parts = recipe.parts if recipe is not None else []
        n = self._chosen if part is not None else 0
        self.double_button.setEnabled(part is not None)
        self.remove_button.setEnabled(part is not None)
        self.redraw_button.setVisible(
            part is not None and sb.BY_WORD[part.shape].drawn in ("outline", "line")
        )
        self.apart_button.setVisible(
            part is not None and solid_templates.can_be_taken_apart(part.shape)
        )
        # the first part has to be an added one: there is nothing to cut it out of
        self.up_button.setEnabled(part is not None and n > 0 and (n > 1 or part.operation == "add"))
        self.down_button.setEnabled(
            part is not None and n < len(parts) - 1 and (n > 0 or parts[1].operation == "add")
        )
        self.operation_box.setEnabled(part is not None and n > 0)
        for button in (self.up_button, self.down_button):
            button.setVisible(len(parts) > 1)

    # ------------------------------------------------------------- the form
    def _show(self) -> None:
        """The part chosen in the form: built anew for another shape, else only its
        values, so a field being edited keeps the cursor."""
        part = self.selected()
        self.numbers.setVisible(part is not None)
        word = part.shape if part is not None else None
        if word != self._shown:
            self._shown = word
            self._build(word)
        if part is None:
            return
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
        if any(part.turn) or any(part.move) or part.copies > 1:
            self.more_box.setChecked(True)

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
                    taken.labelItem.widget().hide()
                    taken.labelItem.widget().deleteLater()
            kept.setParent(self)
            kept.hide()
        while self.form.rowCount():
            self.form.removeRow(0)
        self.fields = {}
        if word is None:
            return
        for name, kept in (("This part", self.operation_box), ("Name", self.name_field)):
            self.form.addRow(name, kept)
            kept.show()
        for label, values, between in form_rows(sb.BY_WORD[word].values):
            made = [self._field_of(value) for value in values]
            if len(made) == 1:
                self.form.addRow(label, made[0])
                continue
            holder = QWidget()
            row = QHBoxLayout(holder)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(4)
            for n, field in enumerate(made):
                if n and between:
                    row.addWidget(QLabel(between))
                row.addWidget(field, 1)
            self.form.addRow(label, holder)

    def _field_of(self, value: sb.Value) -> QWidget:
        if value.kind == "choice":
            box = self.fields[value.key] = _narrow(QComboBox())
            box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            box.setToolTip(value.tip or value.name)
            for choice, name in value.choices:
                box.addItem(name, choice)
            box.activated.connect(
                lambda _i, k=value.key, b=box: self._change(values={k: b.currentData()})
            )
            return box
        field = QLineEdit()
        field.setMinimumWidth(36)
        field.setToolTip(value.tip or value.name)
        field.setReadOnly(value.kind == "file")
        field.editingFinished.connect(lambda k=value.key: self._commit(k))
        self.fields[value.key] = field
        return field

    # ------------------------------------------------------------- edits
    def _try(self, change, done_text: str = "") -> bool:
        """Do a change of the session; one that makes no solid is said, and undone in
        the form."""
        try:
            done = change()
        except (OSError, ValueError) as error:
            self._say(str(error), True)
            self.refresh()
            return False
        if isinstance(done, list) and done:
            done_text = "Set in the input files too: " + ", ".join(done)
        self._say(done_text)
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
        number = _number(text)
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
            self._say(f"{value.name}: {text}", True)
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
            new = tuple(_number(f.text() or "0") for f in fields)
        except ValueError:
            self._say(f"{key}: three numbers", True)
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

    def _put(self, part: sb.Part, said: str = "") -> bool:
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
            ),
            said,
        )
        if not done:
            self._chosen = before
            self.refresh()
        return done

    def gallery(self) -> SolidGallery:
        """The window that asks which part, and what it does."""
        recipe, part = self.recipe(), self.selected()
        first = recipe is None or not recipe.parts
        return SolidGallery(part.title if part is not None else "", first, self)

    def ask_part(self) -> None:
        """*Add a part…*: placed by LAGOON, or drawn in the view."""
        dialog = self.gallery()
        self._gallery = dialog  # (for tests and scripts while it is open)
        if not dialog.exec() or not dialog.word:
            return
        if dialog.drawn:
            self.draw(dialog.word, dialog.operation)
        else:
            self.add(dialog.word, operation=dialog.operation)

    def add(self, shape: str, area=None, values=None, operation: str = "add") -> bool:
        """A part where there is room for it, or over ``area``, or with ``values`` in place
        of its usual ones; chosen."""
        if not shape or self._folder() is None:
            return False
        said = ""
        try:
            if area is None and values is None:
                part, free = self.session.solid_part_placed(
                    shape, operation, self.file, self.panel.case_id, self._chosen
                )
                where = " in the middle" if operation == "subtract" else ""
                said = f"{part.title}: {'cut out' if operation == 'subtract' else 'added'}{where}"
                if not free:
                    said += " in the middle of the domain. There is no room beside the others"
                said += ". Change its numbers below."
            else:
                part = self.session.solid_part_default(shape, self.panel.case_id, area)
                part = part.changed(operation=operation, **({"values": values} if values else {}))
        except ValueError as error:
            self._say(str(error), True)
            return False
        return self._put(part, said)

    def duplicate(self) -> None:
        """One more like the part chosen, beside it."""
        part = self.selected()
        if part is None:
            return
        corners = sb.built(self.recipe(), self._folder()).parts[self._chosen]
        wide = float(corners[:, :, 0].max() - corners[:, :, 0].min())
        by = float(f"{1.1 * wide:.4g}")
        named = part.changed(name=f"{part.name} copy" if part.name else "")
        if part.shape == "stl":
            named = named.changed(move=(part.move[0] + by, *part.move[1:]))
        else:
            named = sb.shifted(named, by)
        self._put(named, f"One more {part.title}, beside it along x.")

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
    def draw(self, word: str, operation: str = "add") -> None:
        """Lay a part in the 2D top view."""
        shape = sb.BY_WORD.get(word)
        if shape is None or not shape.drawn or not self.panel.case_id:
            return
        self._drawing = (shape.word, operation, None)
        self._start_drawing(shape)

    def draw_again(self) -> None:
        part = self.selected()
        if part is None:
            return
        shape = sb.BY_WORD[part.shape]
        self._drawing = (shape.word, part.operation, self._chosen)
        self._start_drawing(shape)

    def _start_drawing(self, shape: sb.Shape) -> None:
        case = self.panel.case_id
        self._say(
            "In the view, seen from above: "
            + (
                "drag its area. Esc stops"
                if shape.drawn == "area"
                else "click its points, a double click or Enter ends it. Esc stops"
            )
        )
        if shape.drawn == "area":
            self.drawArea.emit(case, AREA)
        else:
            self.drawLine.emit(case, OUTLINE if shape.drawn == "outline" else LINE, None)

    def area_drawn(self, purpose: str, area) -> None:
        """The plan dragged in the 2D view: the part over it."""
        if purpose != AREA or self._drawing is None:
            return
        (shape, operation, _again), self._drawing = self._drawing, None
        x0, x1, y0, y1 = (round(float(v), 3) for v in area)
        if x1 <= x0 or y1 <= y0:
            self._say("The area drawn is too small", True)
            return
        self.add(shape, (x0, x1, y0, y1), operation=operation)

    def line_drawn(self, purpose: str, points) -> None:
        """The points clicked in the 2D view (None: stopped)."""
        if purpose not in (OUTLINE, LINE) or self._drawing is None:
            return
        (shape, operation, again), self._drawing = self._drawing, None
        self._say("")
        if points is None:
            return
        points = [[round(float(x), 3), round(float(y), 3)] for x, y in points]
        values = {"points" if shape == "outline" else "line": points}
        if again is None:
            self.add(shape, values=values, operation=operation)
        else:
            self._chosen = again
            self._change(values=values)

    # ------------------------------------------------------------- selection
    def _on_select(self) -> None:
        self._say("")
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
