# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Guided › Mesh refinement: the levels, a box added and drawn, what is wrong with it."""

import pytest
from PySide6.QtCore import QSettings

from lagoonviz.core import Session
from lagoonviz.core.scenarios import WaveFlume
from lagoonviz.gui.main_window import MainWindow


@pytest.fixture
def window(qtbot, tmp_path):
    win = MainWindow(
        Session(), settings=QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    )
    win.ask_before_discard = False
    qtbot.addWidget(win)
    win.resize(1500, 900)
    win.show()
    return win


@pytest.mark.parametrize("solver,code", [("CFD", "G 15"), ("NHFLOW", "G 10")])
def test_a_box_and_its_levels(window, qtbot, tmp_path, solver, code):
    flume = WaveFlume(solver=solver, depth=0.5, height=0.05, period=1.5)
    window.create_scenario_case(flume, tmp_path / "flume")
    panel, session = window.setup_panel, window.session
    panel.guided.set_level("Standard")
    tab = panel.refinement_tab
    panel.show_tool(tab)
    qtbot.wait(20)
    assert panel.current_tool() is tab and tab.table.isHidden()
    tab.add_button.click()
    qtbot.wait(20)
    ctrl = session.input_file("ctrl.txt")
    assert ctrl.int("G 1", 0) == 1 and len(ctrl.all(code)) == 1
    assert tab.levels_box.value() == 1 and tab.table.topLevelItemCount() == 2
    first = tab.table.topLevelItem(1).text(2)
    assert "times as many" in tab.summary.text() and tab.warnings.isHidden()
    assert f"ctrl.txt:{code}" in {":".join(k) for k in panel.guided._rows}  # its values below
    tab.levels_box.setValue(2)
    qtbot.wait(20)
    assert ctrl.int("G 1", 0) == 2 or session.input_file("ctrl.txt").int("G 1", 0) == 2
    assert tab.table.topLevelItemCount() == 3
    window.viewport.areaDrawn.emit("refinement box", (4.0, 6.0, 0.0, 0.1))
    qtbot.wait(20)
    assert len(session.input_file("ctrl.txt").all(code)) == 2
    assert tab.table.topLevelItem(1).text(2) != first
    session.set_input(
        "ctrl.txt", code, [900.0, 901.0, 0.0, 0.1, 0.0, 0.1][: 4 + 2 * (code == "G 15")]
    )
    qtbot.wait(20)
    assert "outside" in tab.warnings.text() and not tab.warnings.isHidden()
    tab.levels_box.setValue(0)
    qtbot.wait(20)
    assert "G 1" not in session.input_file("ctrl.txt") and tab.table.isHidden()
