# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""When the Run mode's queue starts runs: *Schedule…* (all of them) and *Not before…* (one
run)."""

from __future__ import annotations

import time

from PySide6.QtCore import QDateTime, QTime
from PySide6.QtWidgets import (
    QCheckBox,
    QDateTimeEdit,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QRadioButton,
    QTimeEdit,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.gui.theme import COLORS


def when_words(when: float, now: float | None = None) -> str:
    """ "at 22:00", "tomorrow at 06:30", "on Fri 25 Dec at 22:00"."""
    now = time.time() if now is None else now
    there, here = time.localtime(when), time.localtime(now)
    clock = time.strftime("%H:%M", there)
    if there[:3] == here[:3]:
        return f"at {clock}"
    if there[:3] == time.localtime(now + 86400)[:3]:
        return f"tomorrow at {clock}"
    return (
        f"on {time.strftime('%a', there)} {there.tm_mday} {time.strftime('%b', there)} at {clock}"
    )


def _evening() -> QDateTime:
    """Tonight at 22:00, or tomorrow's when that is over."""
    at = QDateTime.currentDateTime()
    evening = QDateTime(at.date(), QTime(22, 0))
    return evening if evening > at else evening.addDays(1)


class _When(QWidget):
    """At once, or at a day and time."""

    def __init__(self, first: str, when: float) -> None:
        super().__init__()
        self.at_once = QRadioButton(first)
        self.later = QRadioButton("At")
        self.later.setObjectName("startLater")
        self.time = QDateTimeEdit(
            QDateTime.fromSecsSinceEpoch(int(when)) if when > time.time() else _evening()
        )
        self.time.setObjectName("startTime")
        self.time.setCalendarPopup(True)
        self.time.setDisplayFormat("ddd d MMM yyyy  HH:mm")
        self.later.toggled.connect(self.time.setEnabled)
        (self.later if when > time.time() else self.at_once).setChecked(True)
        self.time.setEnabled(self.later.isChecked())
        row = QHBoxLayout()
        row.addWidget(self.later)
        row.addWidget(self.time, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.at_once)
        layout.addLayout(row)

    def when(self) -> float:
        return float(self.time.dateTime().toSecsSinceEpoch()) if self.later.isChecked() else 0.0


class WhenDialog(QDialog):
    """*Not before…*: when one run may start."""

    def __init__(self, name: str, when: float = 0.0, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("whenDialog")
        self.setWindowTitle(f"Start {name}")
        self.choice = _When("When its turn comes", when)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.choice)
        layout.addWidget(buttons)

    def when(self) -> float:
        return self.choice.when()


class ScheduleDialog(QDialog):
    """*Schedule…*: when the queue starts runs, and whether they can go on later."""

    def __init__(self, queue, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("scheduleDialog")
        self.setWindowTitle("Schedule")
        self.setMinimumWidth(460)
        self.choice = _When("Start runs as soon as there are free cores", queue.not_before)
        self.nightly = QCheckBox("Only between")
        self.nightly.setObjectName("startBetween")
        first, last = queue.hours or (20 * 60, 7 * 60)
        self.first = QTimeEdit(QTime(first // 60, first % 60))
        self.last = QTimeEdit(QTime(last // 60, last % 60))
        for edit in (self.first, self.last):
            edit.setDisplayFormat("HH:mm")
        self.nightly.setChecked(bool(queue.hours))
        for edit in (self.first, self.last):
            edit.setEnabled(self.nightly.isChecked())
            self.nightly.toggled.connect(edit.setEnabled)
        hours = QHBoxLayout()
        hours.addWidget(self.nightly)
        hours.addWidget(self.first)
        hours.addWidget(QLabel("and"))
        hours.addWidget(self.last)
        hours.addStretch(1)
        self.keep = QCheckBox("Runs can go on later (a checkpoint at their end)")
        self.keep.setObjectName("keepCheckpoints")
        self.keep.setChecked(queue.keep_checkpoints)
        self.keep.setToolTip(
            "Adds P 48 to ctrl.txt when it has none: REEF3D then saves the whole state at the "
            "end, and when it is stopped. Not for the runs of campaigns"
        )
        note = QLabel(
            "LAGOON has to stay open. It keeps the Mac awake while runs wait for their time; leave "
            "a laptop's lid open. Runs that have started go on at any time."
        )
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {COLORS['dim']};")
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.choice)
        layout.addLayout(hours)
        layout.addWidget(self.keep)
        layout.addWidget(note)
        layout.addWidget(buttons)

    def values(self) -> tuple[float, tuple[int, int] | tuple[()], bool]:
        """(start time, the hours it starts runs in, whether they keep a checkpoint)."""
        hours: tuple = ()
        if self.nightly.isChecked():
            hours = tuple(
                60 * edit.time().hour() + edit.time().minute() for edit in (self.first, self.last)
            )
        return self.choice.when(), hours, self.keep.isChecked()


__all__ = ["ScheduleDialog", "WhenDialog", "when_words"]
