# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""File → Export to map in the window: what is offered, what comes out."""

import json

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QMessageBox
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
    return win


def choose(box, text):
    box.setCurrentIndex(next(k for k in range(box.count()) if text in box.itemText(k)))


def test_nothing_open(window, monkeypatch):
    said = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a: said.append(a[2]))
    window.act_export_map.trigger()
    assert "Open a case" in said[0]


def test_a_case_without_a_place_leads_to_the_map(window, tmp_path):
    window.session.open_case(str(make_run(tmp_path / "run", frames=3, print_interval=0.5)))
    window.act_export_map.trigger()
    dialog = window.map_dialog
    export = dialog.buttons.button(dialog.buttons.StandardButton.Save)
    assert "no place on the Earth" in dialog.note.text() and not export.isEnabled()
    assert dialog.place.isVisible()
    dialog.place.click()
    assert window.session.mode == "setup"
    assert window.setup_panel.current_tool() is window.setup_panel.map_tab


def test_exported_from_the_dialog(window, qtbot, tmp_path):
    root = make_run(tmp_path / "run", frames=5, print_interval=0.5)
    window.session.open_case(str(root))
    window.session.set_georef("EPSG:25832", (570_000.0, 7_034_000.0), 25.0)
    window.act_export_map.trigger()
    dialog = window.map_dialog
    export = dialog.buttons.button(dialog.buttons.StandardButton.Save)
    assert export.isEnabled() and not dialog.place.isVisible()
    assert dialog.path.text() == str(root / "run_eta.kmz")
    assert not dialog.crs.isVisible() and not dialog.levels.isVisible()
    choose(dialog.when, "over the run")
    assert dialog.start.isVisible() and "5 pictures" in dialog.note.text()
    dialog.every.setValue(2)
    assert "3 pictures" in dialog.note.text()
    choose(dialog.kind, "GeoTIFF")
    assert dialog.path.text().endswith("run_eta.tif") and dialog.crs.isVisible()
    dialog.crs.setText("nowhere")
    assert not export.isEnabled() and "CRS" in dialog.note.text()
    dialog.crs.setText("25833")
    assert export.isEnabled()
    choose(dialog.kind, "Areas")
    dialog.levels.setText("a, b")
    assert not export.isEnabled() and "Limits" in dialog.note.text()
    dialog.levels.setText("0, 0.05")
    assert export.isEnabled() and dialog.options()["levels"] == [0.0, 0.05]
    dialog.accept()
    made = root / "run_eta.geojson"
    qtbot.waitUntil(
        lambda: "Exported run_eta" in window.statusBar().currentMessage(), timeout=10000
    )
    found = json.loads(made.read_text())["features"]
    assert {f["properties"]["time"] for f in found} == {0.0, 1.0, 2.0}
    assert "session.export_map(" in window.session.to_script()
