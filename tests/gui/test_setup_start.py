# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Starting a case from the set-up: the page with no case open, the New button."""

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QDialog
from reef3d_fixtures import make_run

from lagoonviz.core import Session
from lagoonviz.gui.main_window import MainWindow
from lagoonviz.gui.panels import scenario_dialog


@pytest.fixture
def window(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    win = MainWindow(Session(), settings=settings)
    win.ask_before_discard = False
    qtbot.addWidget(win)
    win.show()
    win.set_mode("setup")
    return win


def test_an_empty_case_from_the_start_page(window, tmp_path, monkeypatch):
    panel = window.setup_panel
    page = panel.start_page
    assert page.isVisible() and not panel.tabs.isVisible()
    assert all(button.isEnabled() for button in page.buttons.values())
    folder = tmp_path / "mine"

    def filled_in(dialog):
        assert dialog.name == "empty_tank" and dialog.target().name.startswith("new_case")
        dialog.widgets["solver"].setCurrentIndex(dialog.widgets["solver"].findData("CFD"))
        assert not dialog.widgets["air"].isHidden() and dialog.widgets["layers"].isHidden()
        dialog.widgets["length"].setValue(4.0)
        dialog.folder.setText(str(folder))
        return QDialog.Accepted

    monkeypatch.setattr(scenario_dialog.ScenarioDialog, "exec", filled_in)
    page.buttons["empty"].click()
    assert (folder / "control.txt").is_file() and (folder / "ctrl.txt").is_file()
    assert panel.tabs.isVisible() and not page.isVisible()
    assert panel.case_box.currentText() == "mine" and panel.solver() == "CFD"
    assert (
        panel.tabs.currentWidget() is panel.guided and panel.guided.current_node() == "grid.domain"
    )
    assert window.session.scene.mode == "setup"


def test_the_page_goes_and_comes_with_the_cases(window, tmp_path):
    panel = window.setup_panel
    case = window.session.open_case(str(make_run(tmp_path / "run")))
    window.set_mode("setup")
    assert panel.tabs.isVisible() and not panel.start_page.isVisible()
    words = [a.text() for a in panel.new_button.menu().actions()]
    assert words[0].startswith("Empty case") and len(words) == 4
    window.session.remove_item(case)
    assert panel.start_page.isVisible() and "start a new one" in panel.message.text()
    panel.map_button.click()  # (the map helps to start a case)
    panel.refresh()
    assert panel.current_tool() is panel.map_tab and panel.tabs.isVisible()
