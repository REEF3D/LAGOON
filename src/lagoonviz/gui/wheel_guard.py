"""The mouse wheel scrolls the panels, not the fields in them.

Over a number box, a choice list or a slider in a scrolled panel (the Properties
and Set-up panels on the right), the wheel scrolls the panel unless that field has
the focus (clicked into first): scrolling down a panel no longer turns a value or
an option by accident. Fields outside scrolled panels (the time slider) keep the
wheel.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import (
    QAbstractScrollArea,
    QAbstractSlider,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QScrollBar,
)

#: the fields the wheel leaves alone without focus
GUARDED = (QAbstractSpinBox, QComboBox, QAbstractSlider)


#: when a field learns that the wheel gives it no focus: before the first wheel over it
_SHOWN = (QEvent.Polish, QEvent.Show, QEvent.Enter)


def _in_panel(widget: QObject) -> bool:
    """A number box, choice list or slider (not a scroll bar) inside a scrolled panel."""
    if not isinstance(widget, GUARDED) or isinstance(widget, QScrollBar):
        return False
    parent = widget.parentWidget()
    while parent is not None:
        if isinstance(parent, QAbstractScrollArea):
            return True
        parent = parent.parentWidget()
    return False


def guarded(widget: QObject) -> bool:
    """Whether the wheel over this widget goes to the panel around it: a number box,
    choice list or slider (not a scroll bar) inside a scrolled panel, not focused."""
    return _in_panel(widget) and not widget.hasFocus()


class WheelGuard(QObject):
    """An application event filter: the wheel over a guarded field is ignored there,
    so Qt hands it on to the panel around it, which scrolls. Qt gives a field the wheel
    turns over the focus before any filter sees the event, and it would count as
    clicked into: that is switched off as soon as the field is shown."""

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 (Qt)
        kind = event.type()
        if kind in _SHOWN and isinstance(watched, GUARDED):
            if watched.focusPolicy() == Qt.WheelFocus and _in_panel(watched):
                watched.setFocusPolicy(Qt.StrongFocus)
        elif kind == QEvent.Wheel and guarded(watched):
            event.ignore()
            return True  # not for the field; ignored, it goes on to its parents
        return False


def install(app: QApplication | None = None) -> WheelGuard | None:
    """Install the guard once on the application (MainWindow does)."""
    app = app or QApplication.instance()
    if app is None:
        return None
    guard = getattr(app, "_lagoon_wheel_guard", None)
    if guard is None:
        guard = WheelGuard(app)
        app.installEventFilter(guard)
        app._lagoon_wheel_guard = guard
    return guard
