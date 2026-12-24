# Architect: Hans Bihs
"""File › New case from a scenario: the dialog works out the case as the values are
typed, writes it, and the set-up opens at Ready to run?, its pages in plain words."""

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QDialogButtonBox, QDoubleSpinBox, QLabel

from lagoonviz.core import Session
from lagoonviz.gui.main_window import MainWindow
from lagoonviz.gui.panels.scenario_dialog import ScenarioDialog


@pytest.fixture
def window(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    win = MainWindow(Session(), settings=settings)
    win.ask_before_discard = False
    qtbot.addWidget(win)
    win.show()
    return win


def test_the_dialog_works_it_out(qtbot, tmp_path):
    dialog = ScenarioDialog(tmp_path)
    qtbot.addWidget(dialog)
    assert dialog.name == "wave_flume"
    assert dialog.target() == tmp_path / "wave_flume"
    assert "Wavelength" in dialog.view.toPlainText()
    create = dialog.buttons.button(QDialogButtonBox.Ok)
    assert create.isEnabled()
    # CFD: the layers are not asked, the cells over the wave height are shown
    dialog.widgets["solver"].setCurrentIndex(dialog.widgets["solver"].findData("CFD"))
    assert dialog.widgets["layers"].isHidden() and dialog.labels["layers"].isHidden()
    assert "Cells over the wave height" in dialog.view.toPlainText()
    # a wave that breaks: an error, no case
    dialog.widgets["height"].setValue(2.0)
    assert "the wave breaks" in dialog.view.toPlainText() and not create.isEnabled()
    # the open channel
    dialog.choose("open_channel")
    assert dialog.name == "open_channel"
    assert dialog.target() == tmp_path / "open_channel"
    assert "Froude number" in dialog.view.toPlainText()
    assert dialog.scenario().title == "Open channel"
    # only its own fields (the flume's are gone)
    from lagoonviz.gui.panels.scenario_dialog import FIELDS

    shown = dialog.form_holder.findChildren(QDoubleSpinBox)
    floats = [f for f in FIELDS["open_channel"] if f.kind == "float"]
    assert len(shown) == len(floats)


def test_every_scenario_in_the_dialog(qtbot, tmp_path):
    from lagoonviz.core.scenarios import SCENARIOS

    dialog = ScenarioDialog(tmp_path)
    qtbot.addWidget(dialog)
    create = dialog.buttons.button(QDialogButtonBox.Ok)
    for name, kind in SCENARIOS.items():
        dialog.choose(name)
        assert dialog.name == name and kind.title in dialog.about.text()
        for solver in kind.solvers:
            dialog.widgets["solver"].setCurrentIndex(dialog.widgets["solver"].findData(solver))
            assert dialog.scenario() == kind(solver=solver) and create.isEnabled(), (name, solver)
            assert "Time step" in dialog.view.toPlainText()
    # a choice in words, and what only counts with one of them
    dialog.choose("irregular_waves")
    assert not dialog.widgets["gamma"].isHidden()
    dialog.widgets["spectrum"].setCurrentIndex(1)
    assert dialog.scenario().spectrum == "PM" and dialog.widgets["gamma"].isHidden()
    # the headings of the list are not to be chosen
    dialog.list.setCurrentRow(0)
    assert dialog.name in SCENARIOS


def test_a_new_flume_ready_to_run(window, tmp_path):
    dialog = ScenarioDialog(tmp_path, window)
    case = window.create_scenario_case(dialog.scenario(), tmp_path / "flume")
    assert case
    assert (tmp_path / "flume" / "ctrl.txt").is_file()
    panel = window.setup_panel
    guided = panel.guided
    assert panel.case_id == case and guided.current_node() == "ready"
    ready = panel.ready_tab
    ready.refresh()
    text = ready.view.toPlainText()
    assert "Before the run" in text and "Run DIVEMesh" in text
    assert "no grid: run DIVEMesh first" in text and "Cells per wavelength" in text
    assert "REEF3D" in ready.command.text()
    # the waves in plain words, with their units
    guided.select("waves.generation")
    labels = [w.text() for w in guided.form_area.widget().findChildren(QLabel)]
    assert any(t.startswith("Wave height and period") for t in labels)
    assert "s" in labels and "m" in labels  # the units after the fields
    assert not any("ioWave" in t for t in labels)
    guided.select("boundaries.sides")
    labels = [w.text() for w in guided.form_area.widget().findChildren(QLabel)]
    assert any(t.startswith("Side at x start") for t in labels)
    assert not any("Surfside" in t for t in labels)
