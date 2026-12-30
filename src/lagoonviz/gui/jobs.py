# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A long job of the window (reading a whole run for a statistics map): a worker
thread with a progress dialog that can cancel it, the result handed back to the
window's thread."""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import QProgressDialog, QWidget
from shiboken6 import isValid

log = logging.getLogger(__name__)


class Cancelled(Exception):
    """The job was cancelled from its dialog."""


class _Runner(QObject):
    progressed = Signal(int, str)
    done = Signal(object)


#: jobs running, kept until they end
_RUNNING: set = set()


def hold(thread: threading.Thread, *held) -> None:
    """Keep ``held`` (the Qt objects and functions a job's thread uses) until the thread
    is gone, then let them go in the window's thread. Were the job's thread the last to
    hold one, it would tell Qt to disconnect it just when the window works on it: each
    waiting for the other, for good."""
    key = object()
    _HELD[key] = held

    def look() -> None:
        if thread.is_alive():
            QTimer.singleShot(20, look)
        else:
            _HELD.pop(key, None)

    QTimer.singleShot(20, look)


_HELD: dict = {}


#: milliseconds until the dialog of a job is shown: a short one shows none
SHOWN_AFTER = 300
#: the progress dialogs that are due, and the questions to the user that are open
_DUE: list[QProgressDialog] = []
_QUESTIONS: list = []


@contextmanager
def make_way():
    """While a job asks the user something (a password, when it connects to another
    computer), the progress dialogs are hidden: they came over the question, and as they
    are modal it could not be answered."""
    question = object()
    _QUESTIONS.append(question)
    for dialog in _DUE:
        if isValid(dialog):
            dialog.hide()
    try:
        yield
    finally:
        _QUESTIONS.remove(question)
        if not _QUESTIONS:
            for dialog in _DUE:
                if isValid(dialog):
                    dialog.show()


def run_job(parent: QWidget, title: str, work, finish, failed=None, quiet: bool = False) -> None:
    """``work(progress)`` in a thread (``progress(fraction, text)``; it raises
    :class:`Cancelled` once cancelled), then ``finish(result)`` in the window's
    thread; ``failed(message)`` there when it raised (default: logged). ``quiet``: the
    dialog is not shown (nobody waits for it)."""
    dialog = QProgressDialog(title + "…", "Cancel", 0, 1000, parent)
    dialog.setWindowTitle(title)
    dialog.setWindowModality(Qt.WindowModal)
    dialog.setMinimumDuration(1 << 30)  # (shown from here: see make_way)
    dialog.setAutoClose(False)
    dialog.setAutoReset(False)
    dialog.setValue(0)
    stop = threading.Event()
    runner = _Runner()

    def show(value: int, text: str) -> None:
        if isValid(dialog):  # (the window may be closed meanwhile)
            dialog.setValue(value)
            dialog.setLabelText(text)

    runner.progressed.connect(show)
    # (not connected to stop.set itself: Qt would be told to disconnect the dialog when
    # ``stop`` goes, by the job's thread, which holds it last, just when the window
    # closes the dialog - each waiting for the other, for good)
    dialog.canceled.connect(lambda: stop.set())
    box: dict = {}

    def due() -> None:
        if runner in _RUNNING and not stop.is_set() and isValid(dialog):
            _DUE.append(dialog)
            if not _QUESTIONS:
                dialog.show()

    def let_go() -> None:
        # once the thread is gone: the last to hold a Qt object is this thread, not it
        if thread.is_alive():
            QTimer.singleShot(20, let_go)
        else:
            _RUNNING.discard(runner)

    def ended(error) -> None:
        let_go()
        stop.set()  # (not shown any more)
        if dialog in _DUE:
            _DUE.remove(dialog)
        if not isValid(dialog):
            return  # the window it was for is gone
        dialog.close()
        if getattr(parent.window(), "closed", False):
            return  # closed meanwhile: nothing to show, and nobody to tell
        if isinstance(error, Cancelled):
            return
        if error is not None:
            message = str(error) or type(error).__name__
            log.warning("%s: %s", title, message)
            if failed is not None:
                failed(message)
            return
        try:
            finish(box["result"])
        except (ValueError, OSError) as problem:
            if failed is not None:
                failed(str(problem))

    runner.done.connect(ended)

    def progress(fraction: float, text: str) -> None:
        if stop.is_set():
            raise Cancelled()
        runner.progressed.emit(int(round(1000 * min(max(fraction, 0.0), 1.0))), text)

    def run() -> None:
        try:
            box["result"] = work(progress)
        except BaseException as error:  # noqa: BLE001 (reported in the window)
            runner.done.emit(error)
            return
        runner.done.emit(None)

    _RUNNING.add(runner)
    if not quiet:
        QTimer.singleShot(SHOWN_AFTER, due)
    thread = threading.Thread(target=run, name="lagoon-job", daemon=True)
    thread.start()
