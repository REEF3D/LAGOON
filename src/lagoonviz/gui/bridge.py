# SPDX-License-Identifier: GPL-3.0-or-later
"""Bridge between the Qt-free core and Qt: core callbacks become Qt signals."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from lagoonviz.core import Session
from lagoonviz.core.commands import Command


class SessionBridge(QObject):
    """Wraps a :class:`Session` and re-emits its events as Qt signals."""

    #: (event, item_id) with event "added", "removed", "changed", "reset"; item_id "" if none
    sceneChanged = Signal(str, str)
    #: current time in seconds
    timeChanged = Signal(float)
    #: undo/redo availability or labels changed
    historyChanged = Signal()
    #: one line for the console log
    logLine = Signal(str)

    def __init__(self, session: Session, parent: QObject | None = None):
        super().__init__(parent)
        self.session = session
        #: more of what belongs together follows (a case's items, while it opens): panels
        #: that show all of the scene need only do so after the last
        self.more_coming = False
        self._kept: list[tuple[str, str]] = []
        session.scene.subscribe(self._on_scene)
        session.scene.gathered.append(self._tell)
        session.stack.subscribe(self._on_stack)
        session.subscribe_log(self.logLine.emit)

    def _on_scene(self, event: str, item_id: str | None) -> None:
        if event == "time":
            self.timeChanged.emit(self.session.scene.time)
        elif self.session.scene.gathering:
            self._kept.append((event, item_id or ""))
        else:
            self.sceneChanged.emit(event, item_id or "")

    def _tell(self) -> None:
        """What was changed together, one after the other (not twice the same), the last
        with :attr:`more_coming` off."""
        kept, self._kept = list(dict.fromkeys(self._kept)), []
        scene = self.session.scene
        # (what came and went meanwhile was never there for the window)
        gone = {i for e, i in kept if e == "added" and i not in scene}
        kept = [
            (e, i)
            for e, i in kept
            if i not in gone and not (e in ("added", "changed") and i and i not in scene)
        ]
        try:
            for k, (event, item_id) in enumerate(kept):
                self.more_coming = k < len(kept) - 1
                self.sceneChanged.emit(event, item_id)
        finally:
            self.more_coming = False

    def _on_stack(self, kind: str, command: Command | None) -> None:
        self.historyChanged.emit()
