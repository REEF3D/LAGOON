# Architect: Hans Bihs
"""File → Open case on another computer: the address asked for, the case opened in a
thread while the window goes on, and what cannot be done with it said."""

import os
import threading
import time

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QApplication,
    QDialogButtonBox,
    QLineEdit,
    QMessageBox,
    QProgressDialog,
)
from reef3d_fixtures import make_run
from remote_fixtures import files_of, over_pipes

from lagoonviz.core import Session
from lagoonviz.core.remote import RemoteError, askpass, client
from lagoonviz.gui.open_remote import (
    RemoteDialog,
    SignInDialog,
    earlier_addresses,
    show_problem,
)


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings

    from lagoonviz.gui.main_window import MainWindow

    client.close_all()
    monkeypatch.setattr(client, "start", over_pipes)
    monkeypatch.setenv("LAGOON_NO_GPU", "1")
    made = MainWindow(Session(), settings=QSettings(str(tmp_path / "w.ini"), QSettings.IniFormat))
    made.ask_before_discard = False
    qtbot.addWidget(made)
    yield made
    made.close()
    client.close_all()


def test_the_address_is_checked_as_it_is_typed(qtbot):
    dialog = RemoteDialog(["ssh://idun/work/earlier"])
    qtbot.addWidget(dialog)
    button = dialog.buttons.button(QDialogButtonBox.Open)
    assert button.isEnabled() and dialog.chosen().path == "/work/earlier"
    dialog.address.setEditText("hans@idun")
    assert not button.isEnabled() and "ssh://" in dialog.said.text()
    dialog.address.setEditText("hans@idun:/work/flume")
    assert button.isEnabled() and not dialog.said.text()
    assert str(dialog.chosen()) == "ssh://hans@idun/work/flume"
    dialog.address.setEditText("")
    assert not button.isEnabled() and not dialog.said.text()


def test_a_case_there_in_the_window(qtbot, window, tmp_path, monkeypatch):
    folder = make_run(tmp_path / "flume", print_interval=0.5, series=True)
    before = files_of(folder)
    opened = []
    window.open_remote(f"hans@idun:{folder}", opened.append)
    qtbot.waitUntil(lambda: bool(opened), timeout=10000)
    case = window.session.data.case(opened[0])
    assert window.session.scene.get(opened[0]).name == "flume"
    assert len(case.by_role("free_surface")) == 3
    assert window.timeline.n_frames == 3
    assert earlier_addresses(window.settings) == [f"ssh://hans@idun{folder}"]
    said = []
    monkeypatch.setattr(QMessageBox, "information", lambda _w, _t, text, *a: said.append(text))
    assert window.convert_case() is None and window.clean_up_case() is None
    assert len(said) == 2 and all("idun" in text for text in said)
    window.reload_cases()
    assert files_of(folder) == before


def test_why_it_could_not_be_opened(qtbot, window, tmp_path, monkeypatch):
    said = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _w, _t, text, *a: said.append(text))
    window.open_remote(f"idun:{tmp_path}/none")
    qtbot.waitUntil(lambda: bool(said), timeout=10000)
    assert "none" in said[0]

    def down(address, alone=False):
        raise RemoteError("no connection to LAGOON on saga: ssh: Could not resolve hostname saga")

    monkeypatch.setattr(client, "start", down)
    window.open_remote("saga:/work/flume")
    qtbot.waitUntil(lambda: len(said) > 1, timeout=10000)
    assert "resolve" in said[1] and not list(window.session.scene)
    assert not earlier_addresses(window.settings)


def opened_there(qtbot, window, folder):
    opened = []
    window.open_remote(f"idun:{folder}", opened.append)
    qtbot.waitUntil(lambda: bool(opened), timeout=10000)
    return opened[0]


def lose(qtbot, connection):
    connection.its_server.writer.close()
    qtbot.waitUntil(lambda: connection.lost, timeout=5000)


def test_a_run_followed_there(qtbot, window, tmp_path, monkeypatch):
    """New outputs come without the window waiting; with the computer away, what is
    shown stays, and following goes on once it is back."""
    folder = make_run(tmp_path / "flume", frames=2, print_interval=0.5)
    opened_there(qtbot, window, folder)
    window.timeline.go_to_frame(1)
    window.set_follow(True)
    window._follow_timer.setInterval(100)
    qtbot.wait(300)
    held = []
    real = client.Connection.call

    def call(self, what, timeout=None, **more):
        if threading.current_thread() is threading.main_thread() and what in ("open", "signature"):
            held.append(what)
        return real(self, what, timeout, **more)

    monkeypatch.setattr(client.Connection, "call", call)
    make_run(folder, frames=4, print_interval=0.5)
    os.utime(folder / "REEF3D_NHFLOW_VTP_FSF", (time.time() + 5,) * 2)
    qtbot.waitUntil(lambda: window.timeline.n_frames == 4, timeout=10000)
    assert window.session.scene.time == 1.5  # at the end before, at the end now

    def down(address, alone=False):
        raise RemoteError("ssh: connect to host idun: timed out")

    monkeypatch.setattr(client, "start", down)
    monkeypatch.setattr(client, "RETRY_SECONDS", (0.1, 0.1))
    lose(qtbot, client._CONNECTIONS[next(iter(client._CONNECTIONS))])
    make_run(folder, frames=6, print_interval=0.5)
    os.utime(folder / "REEF3D_NHFLOW_VTP_FSF", (time.time() + 9,) * 2)
    qtbot.wait(600)
    assert window.timeline.n_frames == 4 and window.session.data.case("case-1") is not None
    monkeypatch.setattr(client, "start", over_pipes)
    qtbot.waitUntil(lambda: window.timeline.n_frames == 6, timeout=10000)
    assert not held
    window.set_follow(False)


def test_reload_while_it_is_away(qtbot, window, tmp_path, monkeypatch):
    said = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _w, _t, text, *a: said.append(text))
    folder = make_run(tmp_path / "flume", frames=2, print_interval=0.5)
    case_id = opened_there(qtbot, window, folder)
    case = window.session.data.case(case_id)

    def down(address, alone=False):
        raise RemoteError("ssh: connect to host idun: timed out")

    monkeypatch.setattr(client, "start", down)
    lose(qtbot, case.link.connection)
    window.session.set_time(0.5)
    window.scene_tree.select("free_surface-1")
    window.act_fit_range.trigger()  # said in the status bar
    window.reload_cases()
    qtbot.waitUntil(lambda: bool(said), timeout=10000)
    assert "timed out" in said[0]
    assert window.session.data.case(case_id) is case  # shown as before
    monkeypatch.setattr(client, "start", over_pipes)
    window.reload_cases()
    qtbot.waitUntil(lambda: window.session.data.case(case_id) is not case, timeout=10000)
    assert window.session.data.load("free_surface-1") is not None


def test_closed_while_it_reloads(qtbot, window, tmp_path, monkeypatch):
    """Nothing is shown over a window that is closed (Qt ends the program for that)."""
    said = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _w, _t, text, *a: said.append(text))
    opened_there(qtbot, window, make_run(tmp_path / "flume", frames=2, print_interval=0.5))
    slow, tried = threading.Event(), threading.Event()

    def down(address, alone=False):
        tried.set()
        slow.wait(5)
        raise RemoteError("ssh: connect to host idun: timed out")

    monkeypatch.setattr(client, "start", down)
    lose(qtbot, client._CONNECTIONS[next(iter(client._CONNECTIONS))])
    window.reload_cases()
    assert tried.wait(5)
    window.close()
    slow.set()
    qtbot.wait(500)
    assert not said


def test_a_session_with_a_case_there(qtbot, window, tmp_path, monkeypatch):
    """Its window is there at once; the case comes when it is read."""
    folder = make_run(tmp_path / "flume", frames=3, print_interval=0.5)
    opened_there(qtbot, window, folder)
    window.session.save(tmp_path / "s.lagoon-session")
    window.session.reset()
    client.close_all()

    def slowly(address, alone=False):
        time.sleep(0.8)
        return over_pipes(address)

    monkeypatch.setattr(client, "start", slowly)
    start = time.monotonic()
    window.open_session(tmp_path / "s.lagoon-session")
    assert time.monotonic() - start < 0.7
    qtbot.waitUntil(lambda: window.timeline.n_frames == 3, timeout=10000)
    assert window.session.data.load("free_surface-1") is not None


def test_ssh_asks_in_a_dialog(qtbot, window):
    """Asked by ssh's thread, answered in the window; Cancel is no answer."""
    answers, wrong = [], []

    def asks(*question):
        answers.append(askpass.ask(*question))

    def answer(act):
        dialogs = []

        def find():
            dialogs[:] = [
                w for w in QApplication.topLevelWidgets()
                if isinstance(w, SignInDialog) and w.isVisible()
            ]  # fmt: skip
            if dialogs:
                try:
                    act(dialogs[0])
                except AssertionError as error:  # (else the dialog stays, and the test)
                    wrong.append(error)
                    dialogs[0].reject()
            else:
                QTimer.singleShot(50, find)

        QTimer.singleShot(50, find)

    def ask(act, *question):
        before = len(answers)
        answer(act)
        threading.Thread(target=asks, args=question, daemon=True).start()
        qtbot.waitUntil(lambda: len(answers) > before, timeout=5000)
        assert not wrong, wrong
        return answers[-1]

    def types(dialog):
        assert dialog.answer.echoMode() == QLineEdit.Password
        dialog.answer.setText("sesam")
        dialog.accept()

    assert ask(types, "idun", "hans@idun's password: ", "") == "sesam"
    assert ask(lambda d: d.reject(), "idun", "Verification code: ", "") is None

    def trusts(dialog):
        assert dialog.confirm and not dialog.answer.isVisible()
        assert dialog.buttons.button(QDialogButtonBox.Cancel).isDefault()
        dialog.accept()

    question = "The authenticity of host 'idun' ... (yes/no/[fingerprint])? "
    assert ask(trusts, "idun", question, "confirm") == "yes"


def test_connecting_makes_way_for_the_question(qtbot, window, tmp_path, monkeypatch):
    """The progress dialog came over the password, and as it is modal nothing could be
    typed: neither one shown before the question nor one due while it is open."""
    folder = make_run(tmp_path / "flume", frames=2, print_interval=0.5)
    window.show()
    seen = []

    def progress():
        return [d for d in window.findChildren(QProgressDialog) if d.isVisible()]

    for wait in (0.0, 0.8):  # asked at once; asked after "Connecting…" is shown

        def asks(address, alone=False, wait=wait):
            time.sleep(wait)
            seen.append(askpass.ask("idun", "Password: ", ""))
            time.sleep(0.6)
            return over_pipes(address)

        def look():
            dialog = QApplication.activeModalWidget()
            seen.append((type(dialog).__name__, len(progress())))
            if isinstance(dialog, SignInDialog):
                dialog.answer.setText("sesam")
                dialog.accept()
                QTimer.singleShot(200, lambda: seen.append(len(progress())))

        monkeypatch.setattr(client, "start", asks)
        client.close_all()
        opened = []
        window.open_remote(f"idun:{folder}", opened.append)
        QTimer.singleShot(int(1000 * wait) + 600, look)
        qtbot.waitUntil(lambda opened=opened: bool(opened), timeout=10000)
        assert seen == [("SignInDialog", 0), "sesam", 1], wait
        assert not progress()
        seen.clear()


def test_how_to_install_can_be_copied(qtbot, window, monkeypatch):
    seen = []

    def shown(box):
        seen.append((box.text(), box.detailedText()))
        copy = next(b for b in box.buttons() if b.text() == "Copy commands")
        copy.click()

    monkeypatch.setattr(QMessageBox, "exec", shown)
    show_problem(window, "Could not open case", f"not there.\n{client.how_to_install('idun')}")
    assert seen[0][0] == "not there." and seen[0][1].startswith("uv venv")
    assert QApplication.clipboard().text() == seen[0][1]


def test_a_case_there_does_not_run_here(qtbot, window, tmp_path, monkeypatch):
    """The Run mode's queue: its folder here is only a copy of the input files."""
    folder = make_run(tmp_path / "flume", print_interval=0.5)
    opened, said = [], []
    window.open_remote(f"idun:{folder}", opened.append)
    qtbot.waitUntil(lambda: bool(opened), timeout=10000)
    monkeypatch.setattr(QMessageBox, "warning", lambda _w, _t, text, *a: said.append(text))
    copy = window.session.data.case_folder(opened[0])
    assert window.run_page.add(copy) is None and "idun" in said[0]
    assert window._open_case_folders() == [] and window.run_page.add_open() == []
    assert not (folder / "LAGOON_Run").exists()
