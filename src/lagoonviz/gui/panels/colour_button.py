# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A solid colour chosen from swatches: the Properties panel's *Colour* row.

The button shows the colour (a swatch and its hex code, or "automatic"); its menu
offers *Automatic* (the material's or the kind's own colour), the paper palette (a
set-up figure's colours: stone blue, rock grey, mole brown, sand, ...), the
materials' colours, the colours chosen lately and *More…* (any colour, the system's
colour picker with a hex field), and *Use for every <kind>*.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QColorDialog,
    QGridLayout,
    QLabel,
    QMenu,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from lagoonviz.core.colormaps import MATERIAL_COLORS, PAPER_PALETTE

#: colours chosen lately (newest first), for this run of LAGOON
RECENT: list[str] = []
#: how many recent colours are offered
RECENT_COUNT = 8
#: swatches per row in the menu
COLUMNS = 8


def swatch_icon(colour: str, size: int = 16) -> QIcon:
    """A square of a colour with a thin grey border (white shows on white)."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setPen(QColor("#8a8f96"))
    painter.setBrush(QColor(colour))
    painter.drawRoundedRect(0, 0, size - 1, size - 1, 3, 3)
    painter.end()
    return QIcon(pixmap)


def remember(colour: str) -> None:
    """Put a colour first among the recent ones."""
    if not colour:
        return
    if colour in RECENT:
        RECENT.remove(colour)
    RECENT.insert(0, colour)
    del RECENT[RECENT_COUNT:]


class _Swatches(QWidget):
    """A titled grid of colour swatches; a click chooses one."""

    chosen = Signal(str)

    def __init__(self, title: str, colours: list[tuple[str, str]], current: str) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 4, 10, 4)
        layout.setSpacing(3)
        heading = QLabel(title)
        heading.setEnabled(False)
        layout.addWidget(heading)
        grid = QGridLayout()
        grid.setSpacing(4)
        layout.addLayout(grid)
        self.buttons: dict[str, QToolButton] = {}
        for k, (name, colour) in enumerate(colours):
            button = QToolButton()
            button.setAutoRaise(True)
            button.setIcon(swatch_icon(colour, 20))
            button.setIconSize(QSize(20, 20))
            button.setToolTip(f"{name} {colour}" if name else colour)
            button.setCheckable(True)
            button.setChecked(colour == current)
            button.clicked.connect(lambda _=False, c=colour: self.chosen.emit(c))
            grid.addWidget(button, k // COLUMNS, k % COLUMNS)
            self.buttons[colour] = button


class ColourButton(QToolButton):
    """Shows a solid colour ("" automatic) and chooses another from its menu."""

    #: a colour was chosen ("" automatic)
    colourChosen = Signal(str)
    #: the colour shown is wanted for every item of the kind
    everyKind = Signal()

    def __init__(
        self,
        automatic: Callable[[], str],
        kind_label: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.automatic = automatic
        self.kind_label = kind_label
        self.colour = ""
        self.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.setPopupMode(QToolButton.InstantPopup)
        self.setIconSize(QSize(18, 18))
        self.setMenu(QMenu(self))
        self.menu().aboutToShow.connect(self._build_menu)
        self.set_colour("")

    # ------------------------------------------------------------- showing
    def set_colour(self, colour: str) -> None:
        self.colour = str(colour or "")
        shown = self.colour or self._automatic()
        self.setIcon(swatch_icon(shown, 18))
        self.setText(self.colour if self.colour else f"automatic ({shown})")

    def _automatic(self) -> str:
        try:
            return self.automatic() or "#cccccc"
        except Exception:  # noqa: BLE001 (an item removed meanwhile: a neutral grey)
            return "#cccccc"

    # ------------------------------------------------------------- the menu
    def _build_menu(self) -> None:
        menu = self.menu()
        menu.clear()
        auto = menu.addAction(swatch_icon(self._automatic()), "Automatic")
        auto.setToolTip("The material's or the kind's own colour")
        auto.setCheckable(True)
        auto.setChecked(not self.colour)
        auto.triggered.connect(lambda: self._choose(""))
        groups = [("Paper", PAPER_PALETTE)]
        groups.append(("Materials", [(name, c) for name, c in MATERIAL_COLORS.items()]))
        if RECENT:
            groups.append(("Recent", [("", c) for c in RECENT]))
        for title, colours in groups:
            swatches = _Swatches(title, colours, self.colour)
            swatches.chosen.connect(self._choose)
            action = QWidgetAction(menu)
            action.setDefaultWidget(swatches)
            menu.addAction(action)
        menu.addSeparator()
        more = menu.addAction("More…")
        more.setToolTip("Any colour (the colour picker, with a hex field)")
        more.triggered.connect(self._more)
        if self.kind_label:
            menu.addSeparator()
            every = menu.addAction(f"Use for every {self.kind_label}")
            every.setToolTip(
                f"Give every {self.kind_label} item this colour (Colour by: Solid colour)"
            )
            every.triggered.connect(self.everyKind.emit)

    def _choose(self, colour: str) -> None:
        self.menu().close()
        remember(colour)
        self.set_colour(colour)
        self.colourChosen.emit(colour)

    def _more(self) -> None:
        start = QColor(self.colour or self._automatic())
        picked = QColorDialog.getColor(start, self, "Solid colour")
        if picked.isValid():
            self._choose(picked.name())
