# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""File → Open case on another computer: a case that stays there (an HPC cluster),
read by a LAGOON next to it (:mod:`lagoonviz.core.remote`).

The dialog asks for the computer, as ``ssh`` knows it, and the folder. Connecting and
opening the case happen in a thread with a progress dialog: signing in takes seconds,
and the window goes on being drawn."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QVBoxLayout,
)

from lagoonviz.core.remote import Address, parse
from lagoonviz.gui.jobs import run_job

#: addresses offered again
KEPT = 12
SETTING = "remote/addresses"


class RemoteDialog(QDialog):
    """The address of a case on another computer."""

    def __init__(self, earlier: list[str], parent=None):
        super().__init__(parent)
        self.setObjectName("open_remote")
        self.setWindowTitle("Open case on another computer")
        self.address = QComboBox()
        self.address.setObjectName("remote_address")
        self.address.setEditable(True)
        self.address.setMinimumWidth(460)
        self.address.addItems(earlier)
        edit = self.address.lineEdit()
        edit.setPlaceholderText("user@host:/folder/of/the/case")
        about = QLabel(
            "The case stays where it is. LAGOON is started there through your own SSH "
            "(your keys and ~/.ssh/config) and sends what the 3D view shows; it ends with "
            "this session. The same LAGOON version must be installed on that computer:\n"
            "uv tool install lagoon-viz"
        )
        about.setWordWrap(True)
        about.setObjectName("remote_about")
        self.said = QLabel("")
        self.said.setObjectName("remote_said")
        self.said.setWordWrap(True)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Open | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        form = QFormLayout()
        form.addRow("Computer and folder:", self.address)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(about)
        layout.addWidget(self.said)
        layout.addWidget(self.buttons)
        self.address.editTextChanged.connect(lambda _text: self._check())
        self._check()

    def _check(self) -> None:
        text = self.address.currentText().strip()
        problem = ""
        try:
            parse(text)
        except ValueError as error:
            problem = str(error)
        self.said.setText(problem if text else "")
        self.buttons.button(QDialogButtonBox.Open).setEnabled(not problem)

    def chosen(self) -> Address:
        return parse(self.address.currentText())


def earlier_addresses(settings) -> list[str]:
    found = settings.value(SETTING, [])
    if isinstance(found, str):  # (one entry comes back from an ini file as text)
        found = [found] if found else []
    return [str(a) for a in found or []]


def remember(settings, address: str) -> None:
    kept = [address] + [a for a in earlier_addresses(settings) if a != address]
    settings.setValue(SETTING, kept[:KEPT])


def open_remote(window, address: Address, opened=None, failed=None) -> None:
    """Connect and open the case in a thread, then show it in the window."""
    from lagoonviz.core.remote.case import prepare

    def work(progress):
        progress(0.1, f"Connecting to {address.host}…")
        text = prepare(address)
        progress(0.9, f"Opening {address.name}…")
        return text

    def finish(text: str) -> None:
        case_id = window.open_case(text)
        if case_id is not None:
            remember(window.settings, text)
            if opened is not None:
                opened(case_id)

    run_job(window, f"Open {address.name} on {address.host}", work, finish, failed)
