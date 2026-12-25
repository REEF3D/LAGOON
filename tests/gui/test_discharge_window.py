# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Discharge through a line and the water balance in the window: drawn, read, plotted."""

import pytest
from PySide6.QtCore import QSettings
from reef3d_fixtures import make_run

from lagoonviz.core import Session
from lagoonviz.gui.main_window import MainWindow


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    win = MainWindow(Session(), settings=settings)
    win.ask_before_discard = False
    qtbot.addWidget(win)
    win.show()
    win.session.open_case(str(make_run(tmp_path / "run", frames=5, print_interval=0.5)))
    win.asked = []
    monkeypatch.setattr(
        win.viewport, "start_line_drawing", lambda *asked, **_more: win.asked.append(asked)
    )
    return win


def flows(window):
    session = window.session
    return [i for i in session.data.series_items() if session.sampling_file(i)]


def test_a_line_drawn_and_turned(window, qtbot):
    window.act_discharge.trigger()
    assert window.asked[-1][1:] == ("discharge", None)
    window.viewport.lineDrawn.emit("discharge", [(3.0, 2.0), (3.0, 0.0)])
    dialog = window.sampling_dialog
    assert (
        dialog.windowTitle() == "Discharge through a line" and not dialog.boxes["velocity"].parent()
    )
    assert "5 outputs, one every 0.5 s" in dialog.note.text()
    dialog.accept()
    qtbot.waitUntil(lambda: bool(flows(window)))
    (item,) = flows(window)
    first = window.session.data.series(item).columns["Q"].copy()
    assert "highest discharge" in window.statusBar().currentMessage()
    window.edit_sampling(item)
    dialog = window.sampling_dialog
    assert not dialog.recipe().turned
    dialog.positive.setCurrentIndex(1)
    dialog.accept()
    qtbot.waitUntil(lambda: window.session.sampling_recipe(item).turned)
    qtbot.waitUntil(lambda: window.session.data.series(item).columns["Q"][1] == -first[1])
    assert flows(window) == [item]


def test_the_balance_of_the_domain_and_of_an_area(window, qtbot):
    window.act_balance.trigger()
    dialog = window.sampling_dialog
    read = dialog.buttons.button(dialog.buttons.StandardButton.Ok)
    assert read.isEnabled() and "the whole domain" in dialog.note.text()
    dialog._add_row((1.0, 0.5))
    assert not read.isEnabled()  # one corner is neither
    dialog._pick()
    assert window.asked[-1][1] == "balance"
    window.viewport.lineDrawn.emit("balance", [(1.0, 0.5), (4.0, 0.5), (4.0, 2.0)])
    window.sampling_dialog.accept()
    qtbot.waitUntil(lambda: bool(flows(window)))
    (item,) = flows(window)
    assert window.session.scene.get(item).name == "Water balance 1"
    assert "side 3" in window.session.data.series(item).names


def test_nothing_to_read_it_from(qtbot, tmp_path):
    win = MainWindow(Session(), settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
    qtbot.addWidget(win)
    win.act_discharge.trigger()
    assert "open a case" in win.statusBar().currentMessage()
