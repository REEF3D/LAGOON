# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""*Add a part* of *Build a solid*: the shapes and whole structures as pictures, whether the
one chosen is added or cut out, and whether LAGOON places it or it is drawn in the view.

The pictures are made by ``tools/solid_pictures.py`` from the shapes themselves."""

from __future__ import annotations

from importlib.resources import files

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.solid_forms import BY_WORD, SHAPES, TEMPLATES
from lagoonviz.gui.theme import COLORS

#: the gallery's pages: a heading and the shapes on it
GROUPS: dict[str, tuple[str, ...]] = {
    "Basic shapes": (
        "box", "cylinder", "cone", "sphere", "pipe", "wedge_x", "wedge_y", "outline", "profile",
    ),
    "Weirs and spillways": ("broadcrest", "ogee", "stepped", "pianokey"),
    "Rivers and roads": ("bridge", "culvert", "lock", "fishpass"),
    "Coast and harbour": ("rubble", "caisson", "tetrapods"),
    "Offshore and ships": ("monopile", "jacket", "semisub", "hull"),
}  # fmt: skip
PICTURE = QSize(120, 85)


def picture(word: str) -> QPixmap:
    """A shape's picture (empty for one that has none yet)."""
    pixmap = QPixmap()
    path = files("lagoonviz.gui.resources") / "solids" / f"{word}.png"
    if path.is_file():
        pixmap.loadFromData(path.read_bytes())
        pixmap.setDevicePixelRatio(2.0)
    return pixmap


def groups() -> dict[str, tuple[str, ...]]:
    """:data:`GROUPS`, and a page for shapes that are on none of them."""
    known = {word for words in GROUPS.values() for word in words}
    more = tuple(s.word for s in (*SHAPES, *TEMPLATES) if s.word not in known and s.word != "stl")
    return {**GROUPS, "More": more} if more else dict(GROUPS)


class SolidGallery(QDialog):
    """Choose a shape (module doc): :attr:`word`, :attr:`operation`, :attr:`drawn`."""

    def __init__(self, target: str = "", first: bool = True, parent: QWidget | None = None):
        """``target``: the part a cut would go into, in words; ``first``: there is none yet, so
        nothing can be cut out."""
        super().__init__(parent)
        self.setObjectName("solidGallery")
        self.setWindowTitle("Add a part")
        self.resize(760, 560)
        self.drawn = False
        self.pages = QListWidget()
        self.pages.setObjectName("solidGroups")
        self.pages.setMaximumWidth(180)
        self.shapes = QListWidget()
        self.shapes.setObjectName("solidShapes")
        self.shapes.setViewMode(QListWidget.IconMode)
        self.shapes.setIconSize(PICTURE)
        self.shapes.setGridSize(QSize(PICTURE.width() + 26, PICTURE.height() + 46))
        self.shapes.setResizeMode(QListWidget.Adjust)
        self.shapes.setMovement(QListWidget.Static)
        self.shapes.setWordWrap(True)
        self.about = QLabel()
        self.about.setWordWrap(True)
        self.about.setMinimumHeight(56)
        self.about.setAlignment(Qt.AlignTop | Qt.AlignLeft)

        self.adds = QRadioButton("Add it to the solid")
        self.cuts = QRadioButton(f"Cut it out of {target}" if target else "Cut it out")
        self.adds.setChecked(True)
        self.kind = QButtonGroup(self)
        how = QHBoxLayout()
        for button in (self.adds, self.cuts):
            self.kind.addButton(button)
            how.addWidget(button)
            button.setVisible(not first)
        how.addStretch(1)

        self.place_button = QPushButton("Place it")
        self.place_button.setDefault(True)
        self.place_button.setToolTip("LAGOON puts it in the domain; its numbers can be changed")
        self.place_button.clicked.connect(self.accept)
        self.draw_button = QPushButton("Draw it in the view")
        self.draw_button.setToolTip(
            "Seen from above: drag its area; for an outline or a line click its points, a double "
            "click or Enter ends it, Esc stops"
        )
        self.draw_button.clicked.connect(self._draw)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        bottom = QHBoxLayout()
        bottom.addWidget(cancel)
        bottom.addStretch(1)
        bottom.addWidget(self.draw_button)
        bottom.addWidget(self.place_button)

        middle = QHBoxLayout()
        middle.addWidget(self.pages)
        middle.addWidget(self.shapes, 1)
        layout = QVBoxLayout(self)
        layout.addLayout(middle, 1)
        layout.addWidget(self.about)
        layout.addLayout(how)
        layout.addLayout(bottom)

        self._groups = groups()
        self.pages.addItems(list(self._groups))
        self.pages.currentRowChanged.connect(self._page)
        self.shapes.currentItemChanged.connect(lambda *_: self._tell())
        self.shapes.itemDoubleClicked.connect(lambda _i: self.accept())
        self.pages.setCurrentRow(0)

    @property
    def word(self) -> str:
        item = self.shapes.currentItem()
        return str(item.data(Qt.UserRole)) if item is not None else ""

    @property
    def operation(self) -> str:
        return "subtract" if self.cuts.isChecked() else "add"

    def choose(self, word: str) -> None:
        """Select a shape by its word, on its page."""
        for row, words in enumerate(self._groups.values()):
            if word in words:
                self.pages.setCurrentRow(row)
                self.shapes.setCurrentRow(words.index(word))

    def _page(self, row: int) -> None:
        self.shapes.clear()
        for word in list(self._groups.values())[max(row, 0)]:
            item = QListWidgetItem(QIcon(picture(word)), BY_WORD[word].title)
            item.setData(Qt.UserRole, word)
            item.setToolTip(BY_WORD[word].tip)
            item.setTextAlignment(Qt.AlignHCenter | Qt.AlignTop)
            self.shapes.addItem(item)
        self.shapes.setCurrentRow(0)

    def _tell(self) -> None:
        shape = BY_WORD.get(self.word)
        self.place_button.setEnabled(shape is not None)
        self.draw_button.setEnabled(shape is not None and bool(shape.drawn))
        if shape is not None:
            self.about.setText(
                f"<b>{shape.title}</b><br><span style='color:{COLORS['dim']}'>{shape.tip}</span>"
            )

    def _draw(self) -> None:
        self.drawn = True
        self.accept()


__all__ = ["GROUPS", "SolidGallery", "groups", "picture"]
