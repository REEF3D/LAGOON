# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The set-up with no case open: the ways to start one, and to open one that is there."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QFrame, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from lagoonviz.gui.theme import COLORS

#: the ways, in order: key, the button's words, a line on it; "": a heading
WAYS = (
    ("", "Start a new case", ""),
    (
        "empty",
        "Empty case…",
        "A tank of still water: choose the solver, the domain, the water depth and the cells, then "
        "add waves, a flow, structures or bodies step by step.",
    ),
    (
        "scenario",
        "From a scenario…",
        "Waves in a flume or on a beach, a channel, a weir, a dam break, a floating box and more: "
        "ready to run, and to change.",
    ),
    (
        "map",
        "On the map…",
        "A real place: find it, draw the domain, take the bathymetry for it.",
    ),
    (
        "coupled",
        "CFD in the waves of FNPF…",
        "Two cases that run together: a CFD box in a large, fast wave model.",
    ),
    ("", "Go on with one", ""),
    ("open", "Open a case…", "A folder with control.txt and ctrl.txt, or with results."),
    ("", "New to LAGOON", ""),
    (
        "first run",
        "Guided first run…",
        "From nothing to a figure in about five minutes.",
    ),
)


class SetupStart(QScrollArea):
    """A page of buttons, each a window's action (:meth:`offer`)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("setupStart")
        self.setFrameShape(QFrame.NoFrame)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        page = QWidget()
        self.column = QVBoxLayout(page)
        self.column.setContentsMargins(18, 12, 18, 18)
        self.column.setSpacing(4)
        self.buttons: dict[str, QPushButton] = {}
        for key, words, about in WAYS:
            if not key:
                head = QLabel(f"<b>{words}</b>")
                head.setStyleSheet("font-size: 15px; margin-top: 10px;")
                self.column.addWidget(head)
                continue
            button = QPushButton(words)
            button.setObjectName(f"start_{key.replace(' ', '_')}")
            button.setMinimumWidth(230)
            button.setEnabled(False)
            text = QLabel(about)
            text.setWordWrap(True)
            text.setStyleSheet(f"color: {COLORS['dim']}; margin-bottom: 8px;")
            self.column.addWidget(button, 0, Qt.AlignLeft)
            self.column.addWidget(text)
            self.buttons[key] = button
        self.column.addStretch(1)
        self.setWidget(page)

    def offer(self, actions: dict[str, QAction]) -> None:
        """The buttons' actions, by the keys of :data:`WAYS`."""
        for key, action in actions.items():
            button = self.buttons[key]
            button.setEnabled(True)
            button.clicked.connect(lambda _c=False, a=action: a.trigger())


__all__ = ["WAYS", "SetupStart"]
