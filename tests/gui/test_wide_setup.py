# Architect: Hans Bihs
"""View → Wide set-up: in the set-up the Set-up panel takes the left half of the
window (the tasks beside their page), the 3D view the right; the panels come back
as they were with the results or when it is turned off; remembered."""

import pytest
from PySide6.QtCore import QSettings, Qt

from lagoonviz.core import Session
from lagoonviz.core.scenarios import WaveFlume
from lagoonviz.gui.main_window import MainWindow


@pytest.fixture
def window(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    win = MainWindow(Session(), settings=settings)
    win.ask_before_discard = False
    qtbot.addWidget(win)
    win.resize(1500, 900)
    win.show()
    return win


def test_the_wide_set_up(window, qtbot, tmp_path):
    assert window.act_wide_setup.isChecked()  # on by default
    window.create_scenario_case(WaveFlume(), tmp_path / "flume")
    qtbot.wait(50)
    setup = window.docks["setup"]
    assert window.wide_setup
    assert window.dockWidgetArea(setup) == Qt.LeftDockWidgetArea
    assert setup.width() > 0.45 * window.width()
    assert window.docks["properties"].isHidden() and window.docks["scene"].isHidden()
    guided = window.setup_panel.guided
    assert guided.split.orientation() == Qt.Horizontal  # the tasks beside the page
    assert window.wide_button.isChecked()
    # the results: the panels as they were
    window.set_mode("results")
    assert not window.wide_setup
    assert setup.isHidden() and not window.docks["properties"].isHidden()
    assert not window.docks["scene"].isHidden()
    assert window.dockWidgetArea(setup) == Qt.RightDockWidgetArea
    # back, then off: a side panel on the right, no tab of it left with the Scene
    window.set_mode("setup")
    assert window.wide_setup
    window.wide_button.click()
    assert not window.wide_setup and not window.act_wide_setup.isChecked()
    assert window.dockWidgetArea(setup) == Qt.RightDockWidgetArea
    assert not setup.isHidden()
    assert window.tabifiedDockWidgets(window.docks["scene"]) == []
    assert window.settings.value("setup/wide") in (False, "false")
    window.set_wide_setup(True)
    assert window.wide_setup


def test_closed_while_wide_keeps_the_side_panels(window, tmp_path):
    window.create_scenario_case(WaveFlume(), tmp_path / "flume")
    assert window.wide_setup
    narrow = window._before_wide
    window.close()
    assert window.settings.value("window/state") == narrow


def test_the_map_is_easy_to_find(window, tmp_path):
    """The Map button goes to the Map tool; its node says Map and is not greyed while
    G 10 is off (the Map works before the bathymetry is on)."""
    from lagoonviz.gui.theme import COLORS

    window.create_scenario_case(WaveFlume(), tmp_path / "flume")
    panel = window.setup_panel
    guided = panel.guided
    item = guided._items["bed.bathymetry"]
    assert item.text(0) == "Map and bathymetry"
    assert item.foreground(0).color().name() != COLORS["dim"].lower()
    guided.select("ready")
    panel.map_button.click()
    assert guided.current_node() == "bed.bathymetry"
    assert panel.map_tab.isVisible()
