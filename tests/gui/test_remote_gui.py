# Architect: Hans Bihs
"""File → Open case on another computer: the address asked for, the case opened in a
thread while the window goes on, and what cannot be done with it said."""

import pytest
from PySide6.QtWidgets import QDialogButtonBox, QMessageBox
from reef3d_fixtures import make_run
from remote_fixtures import files_of, over_pipes

from lagoonviz.core import Session
from lagoonviz.core.remote import RemoteError, client
from lagoonviz.gui.open_remote import RemoteDialog, earlier_addresses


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

    def down(address):
        raise RemoteError("no connection to LAGOON on saga: ssh: Could not resolve hostname saga")

    monkeypatch.setattr(client, "start", down)
    window.open_remote("saga:/work/flume")
    qtbot.waitUntil(lambda: len(said) > 1, timeout=10000)
    assert "resolve" in said[1] and not list(window.session.scene)
    assert not earlier_addresses(window.settings)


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
