# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""One way for the Set-up tabs to carry out what a click asks (River, Blocks, Map):
a wait cursor while it works; what went wrong said in the panel's line (not raised
into Qt, which only prints it), the tab's controls shown from the case again (a
value refused: the one in force, not the one typed); an error nobody foresaw logged
with its trace and said too."""

from __future__ import annotations

import logging
from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

log = logging.getLogger(__name__)

#: what a refused edit raises: said as it is
EXPECTED = (ValueError, KeyError, IndexError, OSError)


def run_action(tab, action: Callable[[], object], done: str = "", expected=EXPECTED) -> bool:
    """``action()`` for ``tab`` (with ``message(text, error)`` and ``refresh()``):
    True when it went through, its ``done`` said."""
    QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
        action()
    except expected as error:
        _failed(tab, str(error).strip("'\"") or type(error).__name__)
        return False
    except MemoryError:
        _failed(tab, "not enough memory for it: a smaller grid, fewer cells")
        return False
    except Exception as error:  # noqa: BLE001 - said, logged, the window goes on
        log.exception("set-up: %s failed", getattr(action, "__name__", "an action"))
        _failed(tab, f"failed ({type(error).__name__}: {error}); the log has the details")
        return False
    finally:
        QApplication.restoreOverrideCursor()
    if done:
        tab.message.emit(done, False)
    return True


def _failed(tab, text: str) -> None:
    tab.message.emit(text, True)
    try:
        tab.refresh()  # the controls as the case has them, not as typed
    except Exception:  # noqa: BLE001 - the message stands
        log.exception("set-up: the tab not shown again")
