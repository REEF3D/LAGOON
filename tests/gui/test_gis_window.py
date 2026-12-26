# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""GIS maps of the run in the window: chosen, said, written."""

import pytest
from PySide6.QtCore import QSettings
from reef3d_fixtures import make_run

from lagoonviz.core import Session
from lagoonviz.gui.main_window import MainWindow


@pytest.fixture
def window(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    win = MainWindow(Session(), settings=settings)
    win.ask_before_discard = False
    qtbot.addWidget(win)
    win.show()
    win.session.open_case(str(make_run(tmp_path / "run", frames=5, print_interval=0.5)))
    return win


def test_the_highest_water_of_a_run_written(window, qtbot, tmp_path):
    window.session.set_georef("EPSG:25832", origin=[569000, 7034000])
    window.act_export_map.trigger()
    dialog = window.gis_dialog
    assert dialog.when.currentIndex() == 1  # (the run, as the tab says)
    dialog.when.setCurrentIndex(0)
    assert dialog.boxes["level"].isChecked() and dialog.system() == "EPSG:25832"
    dialog.when.setCurrentIndex(1)
    assert "max_level" in dialog.boxes and "level" not in dialog.boxes
    assert "5 outputs, 0 to 2 s" in dialog.note.text()
    dialog.depths.setText("0,5; 1")
    assert dialog.options()["depths"] == [0.5, 1.0]
    dialog.accept()
    folder = tmp_path / "run" / "LAGOON_GIS"
    qtbot.waitUntil(lambda: (folder / "run.gpkg").exists())
    qtbot.waitUntil(lambda: "pixels of" in window.statusBar().currentMessage())
    assert (folder / "run_max_level.tif").exists() and not list(folder.glob("*.part"))


def test_what_is_wrong_is_said_before(window):
    window.act_export_map.trigger()
    dialog = window.gis_dialog
    ok = dialog.buttons.button(dialog.buttons.StandardButton.Ok)
    assert ok.isEnabled() and "without a coordinate system" in dialog.note.text()
    dialog.crs.setEditText("somewhere")
    assert not ok.isEnabled() and "no coordinate system" in dialog.note.text()
    dialog.crs.setEditText("25833")
    assert ok.isEnabled() and dialog.system() == "EPSG:25833"
    dialog.depths.setText("deep")
    assert not ok.isEnabled() and "numbers" in dialog.note.text()
    dialog.depths.setText("")
    dialog.when.setCurrentIndex(2)
    dialog.every.setValue(2)
    assert "3 outputs" in dialog.note.text()
    dialog.folder.setText(" ")
    assert not ok.isEnabled()
    dialog.reject()


def test_both_exports_in_one_window(window):
    window.act_export_map.trigger()
    tabs = window.map_window.tabs
    assert [tabs.tabText(k) for k in range(tabs.count())] == ["One item", "Maps of the whole run"]
    assert window.map_dialog.isVisible() and not window.gis_dialog.isVisible()
    tabs.setCurrentIndex(1)
    assert window.gis_dialog.isVisible()
    window.gis_dialog.reject()
    assert not window.map_window.isVisible()
