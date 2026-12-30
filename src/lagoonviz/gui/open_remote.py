# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""File → Open case on another computer: a case that stays there (an HPC cluster),
read by a LAGOON next to it (:mod:`lagoonviz.core.remote`).

The dialog asks for the computer, as ``ssh`` knows it, and the folder. Connecting and
opening the case happen in a thread with a progress dialog: signing in takes seconds,
and the window goes on being drawn.

:class:`RemoteNews` brings what the connection's threads have to say into the window's:
a password ssh asks for, a connection lost or made again, a case that is there now."""

from __future__ import annotations

import threading

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QVBoxLayout,
)

from lagoonviz.core.remote import Address, askpass, client, is_remote, parse
from lagoonviz.gui.jobs import make_way, run_job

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
            "this session. The same LAGOON must be installed on that computer: if it is "
            "not, LAGOON says how."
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
        text = f"Connecting to {address.host}…"
        progress(0.1, text)
        return prepare(address, lambda: progress(0.1, text))

    def finish(text: str) -> None:
        case_id = window.open_case(text)
        if case_id is not None:
            remember(window.settings, text)
            if opened is not None:
                opened(case_id)

    run_job(window, f"Open {address.name} on {address.host}", work, finish, failed)


def show_problem(window, title: str, message: str) -> None:
    """Why it did not work; commands to type there can be copied."""
    said, on, commands = message.partition("\nOn ")
    if not on:
        QMessageBox.warning(window, title, message)
        return
    name, _, commands = commands.partition(":\n")
    box = QMessageBox(QMessageBox.Warning, title, said, QMessageBox.Close, window)
    box.setObjectName("remote_install")
    box.setInformativeText(f"To install it, type these commands on {name}:")
    copy = box.addButton("Copy commands", QMessageBox.ActionRole)
    box.setDetailedText(commands)
    box.exec()
    if box.clickedButton() is copy:
        QApplication.clipboard().setText(commands)


# ------------------------------------------------------------------ signing in
class SignInDialog(QDialog):
    """A question of ssh's: a password, a code, or whether to trust a computer."""

    def __init__(self, computer: str, question: str, kind: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("remote_sign_in")
        self.setWindowTitle(f"Sign in to {computer}")
        #: yes or no, not something to type
        self.confirm = kind == "confirm" or "(yes/no" in question
        layout = QVBoxLayout(self)
        said = QLabel(question.strip() or f"Password for {computer}:")
        said.setTextFormat(Qt.PlainText)  # (the other computer's words)
        said.setWordWrap(True)
        said.setMinimumWidth(420)
        said.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(said)
        self.answer = QLineEdit()
        self.answer.setObjectName("remote_answer")
        self.answer.setEchoMode(QLineEdit.Password)
        self.show_it = QCheckBox("Show what I type")
        self.show_it.toggled.connect(
            lambda on: self.answer.setEchoMode(QLineEdit.Normal if on else QLineEdit.Password)
        )
        note = QLabel("ssh asks for this. LAGOON passes it on and does not keep it.")
        note.setObjectName("remote_about")
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        if self.confirm:
            self.buttons.button(QDialogButtonBox.Ok).setText("Yes, connect")
        else:
            for widget in (self.answer, self.show_it, note):
                layout.addWidget(widget)
        layout.addWidget(self.buttons)
        if self.confirm:  # (Enter does not trust a computer; the button with the focus
            # is the one Enter presses)
            cancel = self.buttons.button(QDialogButtonBox.Cancel)
            cancel.setDefault(True)
            cancel.setFocus()
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

    def said(self) -> str:
        return "yes" if self.confirm else self.answer.text()


class _Question:
    def __init__(self, computer: str, question: str, kind: str):
        self.computer, self.question, self.kind = computer, question, kind
        self.answer: str | None = None
        self.done = threading.Event()


class RemoteNews(QObject):
    """What the connections' threads tell, handled in the window's thread."""

    _told = Signal(str)
    _came = Signal()
    _opened = Signal(str)
    _asked = Signal(object)

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self._told.connect(lambda text: window.statusBar().showMessage(text, 10000))
        self._opened.connect(window.remote_case_opened)
        self._asked.connect(self._answer)
        # (many answers one after another: drawn again once)
        self._soon = QTimer(self)
        self._soon.setSingleShot(True)
        self._soon.setInterval(300)
        self._soon.timeout.connect(lambda: window.session.scene.data_changed())
        self._came.connect(self._soon.start)
        client.window_is_here()
        self._hooks = (self.tell, self.came, self.opened, self.ask)
        client.tell, client.arrived, client.opened, askpass.ask = self._hooks

    def leave(self) -> None:
        """The window closes."""
        self._soon.stop()
        if client.tell is self._hooks[0]:  # (another window has not taken over)
            client.tell = client.arrived = client.opened = askpass.ask = None
            client.window_is_here(False)

    # called from any thread
    def tell(self, text: str) -> None:
        self._emit(self._told, text)

    def came(self) -> None:
        self._emit(self._came)

    def opened(self, address: str) -> None:
        self._emit(self._opened, address)

    def ask(self, computer: str, question: str, kind: str) -> str | None:
        asked = _Question(computer, question, kind)
        if not self._emit(self._asked, asked):
            return None
        while not asked.done.wait(0.5):
            if client.tell is not self._hooks[0]:  # the window closed meanwhile
                return None
        return asked.answer

    def _emit(self, signal, *what) -> bool:
        try:
            signal.emit(*what)
            return True
        except RuntimeError:  # the window is gone
            return False

    def _answer(self, asked: _Question) -> None:
        try:
            if asked.kind == "none":  # (touch the security key)
                self.window.statusBar().showMessage(asked.question, 30000)
                asked.answer = ""
                return
            with make_way():  # ("Connecting…" is hidden)
                parent = QApplication.activeModalWidget() or self.window
                dialog = SignInDialog(asked.computer, asked.question, asked.kind, parent)
                if dialog.exec() == QDialog.Accepted:
                    asked.answer = dialog.said()
            dialog.answer.clear()
            dialog.deleteLater()
        finally:
            asked.done.set()


# ------------------------------------------------------------------ read again
def remote_cases(session) -> dict[str, str]:
    """The cases on other computers: their items and addresses."""
    found = {i.id: str(i.properties.get("path", "")) for i in session.scene if i.kind == "case"}
    return {item: str(parse(path)) for item, path in found.items() if is_remote(path)}


def read_again(window, addresses: list[str], done, failed, quiet: bool) -> None:
    """Open cases there anew in a thread, then ``done()`` in the window's; what is
    shown stays until then. ``quiet``: no dialog (a run that is followed)."""
    from lagoonviz.core.remote.case import prepare

    def work(progress):
        for n, address in enumerate(addresses):
            text = f"Reading {parse(address).name} on {parse(address).host} again…"
            at = (n + 0.1) / len(addresses)
            progress(at, text)
            prepare(address, lambda at=at, text=text: progress(at, text), alone=quiet)

    run_job(window, "Reload case", work, lambda _r: done(), failed, quiet=quiet)
