# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The view of a run for another run, in the window."""

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox
from reef3d_fixtures import make_run

from lagoonviz.core import Session
from lagoonviz.gui.main_window import MainWindow
from lagoonviz.gui.same_view_dialog import SameViewDialog


@pytest.fixture
def window(qtbot, tmp_path):
    for name in ("run_1", "run_2", "run_10"):
        make_run(tmp_path / "runs" / name, frames=4, print_interval=0.5, volume=name != "run_10")
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    win = MainWindow(Session(), settings=settings)
    win.ask_before_discard = False
    qtbot.addWidget(win)
    win.show()
    win.open_case(str(tmp_path / "runs" / "run_1"))
    win.session.set_property("free_surface-1", "colormap", "viridis")
    return win


def names(window):
    return [i.name for i in window.session.scene if i.kind == "case"]


def answer(monkeypatch, fill):
    def run(dialog):
        fill(dialog)
        dialog.accept()
        return QDialog.Accepted

    monkeypatch.setattr(SameViewDialog, "exec", run)


def test_the_next_run_from_the_list(window, monkeypatch):
    listed = []

    def fill(dialog):
        listed.extend(dialog.runs.item(k).text() for k in range(dialog.runs.count()))
        assert dialog.runs.currentRow() == 0 and dialog.instead.isChecked()

    answer(monkeypatch, fill)
    window.act_same_view.trigger()
    assert listed == ["run_2", "run_10"] and names(window) == ["run_2"]
    item = window.session.scene.get(window.scene_tree.selected_id())
    assert item.kind == "free_surface" and item.properties["colormap"] == "viridis"
    assert window.act_same_view in window.scene_tree.tree.actions()
    assert window.act_undo.text() == "&Undo Another run"
    window.act_undo.trigger()
    assert names(window) == ["run_1"]


def test_beside_it_and_what_does_not_fit(window, monkeypatch):
    window.session.add_slice("y")

    def fill(dialog):
        dialog.runs.setCurrentRow(1)
        dialog.beside.setChecked(True)
        dialog.same.setChecked(False)

    answer(monkeypatch, fill)
    window.same_view_dialog()
    assert names(window) == ["run_1", "run_10"] and window.act_compare.isChecked()
    assert window.viewport.case_filter == "case-1" and window.viewport2.case_filter == "case-2"
    assert window._view_notes.isVisible() and not window._view_notes.isModal()
    assert "Slice: this run has no 3D output" in window._view_notes.informativeText()
    # remembered for the next time; the open run is offered first and is only given the view
    dialog = SameViewDialog(window.session, window.settings, "case-1", "", window)
    assert dialog.beside.isChecked() and dialog.colours() == "own"
    assert dialog.runs.item(0).text() == "run_10  (open)" and dialog.target() == "case-2"
    assert not dialog.beside.isEnabled()
    # the run in the place of one that is compared is seen where that was
    monkeypatch.setattr(dialog, "exec", lambda: None)
    folder = window.session.data.case_folder("case-1").parent / "run_2"
    window.show_same_view(folder, "case-2")
    assert names(window) == ["run_1", "run_2"]
    assert window.viewport2.case_filter == "case-3"


def test_statistics_are_read_in_a_thread(window, qtbot):
    window.session.add_statistics()
    folder = window.session.data.case_folder("case-1").parent / "run_2"
    window.show_same_view(folder, "case-1")
    said = window.statusBar().currentMessage
    qtbot.waitUntil(lambda: "shown as run_1" in said(), timeout=20000)
    (chart,) = (i for i in window.session.scene if i.kind == "statistics")
    assert window.session.data.load(chart.id) is not None
    window.session.undo()
    assert names(window) == ["run_1"] and "statistics-1" in window.session.scene


def test_from_the_set_up_the_results_are_meant(window, monkeypatch):
    window.set_mode("setup")
    answer(monkeypatch, lambda dialog: None)
    window.act_same_view.trigger()
    assert window.session.mode == "results" and names(window) == ["run_2"]
    assert all(i.visible for i in window.session.scene if i.kind == "free_surface")


def test_kept_as_a_file(window, tmp_path, monkeypatch):
    window.set_viewport_look("ocean")
    asked = str(tmp_path / "blue.lagoonview")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a: (asked, ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a: (asked, ""))
    window.act_save_view.trigger()
    window.set_viewport_look("studio")
    window.session.set_property("free_surface-1", "colormap", "sand")
    window.act_use_view.trigger()
    assert window.session.scene.get("free_surface-1").properties["colormap"] == "viridis"
    assert window.settings.value("view/look") == "ocean"
    told = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: told.append(a[-1]))
    (tmp_path / "blue.lagoonview").write_text("[]")
    window.act_use_view.trigger()
    assert "not a saved view" in told[0]


def test_nothing_open(qtbot, tmp_path):
    win = MainWindow(Session(), settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
    win.ask_before_discard = False
    qtbot.addWidget(win)
    for action in (win.act_same_view, win.act_save_view, win.act_use_view):
        action.trigger()
    assert "Open a case with results first" in win.statusBar().currentMessage()
