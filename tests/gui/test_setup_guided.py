"""The Guided tab of the set-up: the input files by task (Model, Domain and grid,
... Numerics) at a level, for the case's solver; forms that write the lines; the
set-up's tools in their nodes; a search for any setting."""

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QComboBox, QLabel

from lagoonviz.core import Session
from lagoonviz.gui.main_window import MainWindow
from lagoonviz.gui.panels.setup_guided import KeyRow, KeyTable

CONTROL = "C 11 6\nC 14 7\nB 1 0.5\nB 10 0.0 10.0 0.0 2.0 0.0 1.0\nM 10 1\n"
CTRL = "A 10 5\nF 60 0.6\nP 51 2.0 1.0\nP 51 6.0 1.0\n"


@pytest.fixture
def window(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    win = MainWindow(Session(), settings=settings)
    win.ask_before_discard = False
    qtbot.addWidget(win)
    win.show()
    return win


@pytest.fixture
def guided(window, tmp_path):
    case = tmp_path / "flume"
    case.mkdir()
    (case / "control.txt").write_text(CONTROL)
    (case / "ctrl.txt").write_text(CTRL)
    window.open_case(case)
    panel = window.setup_panel
    panel.tabs.setCurrentWidget(panel.guided)
    panel.guided.set_level("Basic")
    return panel.guided


def _ctrl(guided):
    return guided.session.input_file("ctrl.txt", guided.panel.case_id)


def test_the_guided_tab_comes_first_and_shows_the_case_by_task(window, guided):
    panel = window.setup_panel
    assert panel.tabs.widget(0) is guided and panel.tabs.tabText(0) == "Guided"
    assert [panel.tabs.tabText(i) for i in range(1, 4)] == [
        "control.txt · DIVEMesh",
        "ctrl.txt · REEF3D",
        "DIVEMesh",
    ]
    assert guided.solver_label.text() == "for NHFLOW"
    nodes = guided.node_ids()
    assert nodes[:2] == ["model", "model.solver"]
    assert "waves.generation" in nodes and "output.waves" in nodes
    # numerics are Expert: not at Basic, unless a file has them
    assert "numerics.discretization" not in nodes
    guided.set_level("Expert")
    assert "numerics.discretization" in guided.node_ids()
    assert panel.settings.value("setup/level") == "Expert"


def test_a_setting_is_written_from_its_form_and_undone(guided):
    guided.select("model.time")
    row = guided._rows[("ctrl.txt", "N 41")]
    assert isinstance(row, KeyRow) and row.reset.isHidden()  # not in the file
    row.fields[0].setText("30")
    row.fields[0].editingFinished.emit()
    assert _ctrl(guided).value("N 41") == 30.0
    row = guided._rows[("ctrl.txt", "N 41")]
    assert not row.reset.isHidden() and row.fields[0].text() == "30.0"
    assert "ctrl.txt: N 41 30.0" in guided.writes.text()
    guided.session.undo()
    assert "N 41" not in _ctrl(guided)
    # a value that is no number is marked, not written
    row = guided._rows[("ctrl.txt", "N 41")]
    row.fields[0].setText("abc")
    row.fields[0].editingFinished.emit()
    assert "N 41" not in _ctrl(guided) and "border" in row.fields[0].styleSheet()


def test_a_module_shows_its_switch_then_its_settings(guided):
    guided.select("waves.generation")
    assert list(guided._rows) == [("ctrl.txt", "B 90")]
    assert "off" in guided.heading.text()
    box = guided._rows[("ctrl.txt", "B 90")].fields[0]
    assert isinstance(box, QComboBox) and box.itemText(1) == "ON"
    box.setCurrentIndex(1)
    box.activated.emit(1)
    assert _ctrl(guided).value("B 90") == 1.0
    shown = {code for _, code in guided._rows}
    assert {"B 92", "B 93", "B 96", "B 98"} <= shown
    # a choice from its list, two values of one line
    wave = guided._rows[("ctrl.txt", "B 92")].fields[0]
    wave.setCurrentIndex(wave.findData("5"))
    wave.activated.emit(wave.currentIndex())
    height, period = guided._rows[("ctrl.txt", "B 93")].fields
    height.setText("0.12")
    height.editingFinished.emit()
    assert _ctrl(guided).value("B 92") == 5.0
    assert _ctrl(guided).values("B 93") == [0.12, 0.0]  # the period: its default
    period.setText("1.8")
    period.editingFinished.emit()
    assert _ctrl(guided).values("B 93") == [0.12, 1.8]
    # × takes it out again
    guided._rows[("ctrl.txt", "B 93")].reset.click()
    assert "B 93" not in _ctrl(guided)


def test_what_is_given_several_times_is_a_table(guided):
    guided.select("output.waves")
    table = guided._rows[("ctrl.txt", "P 51")]
    assert isinstance(table, KeyTable) and table.table.rowCount() == 2
    assert table.table.item(1, 0).text() == "6.0"
    table.table.item(1, 0).setText("7.5")
    assert _ctrl(guided).all("P 51") == [[2.0, 1.0], [7.5, 1.0]]
    table = guided._rows[("ctrl.txt", "P 51")]
    table.add_button.click()
    assert len(_ctrl(guided).all("P 51")) == 3
    table = guided._rows[("ctrl.txt", "P 51")]
    table.table.selectRow(0)
    table.remove_button.click()
    assert _ctrl(guided).all("P 51")[0] == [7.5, 1.0]


def test_a_line_for_another_solver_is_shown_and_marked(guided):
    guided.session.set_input("ctrl.txt", "T 10", [1], case=guided.panel.case_id)
    guided.select("physics.turbulence")
    label = guided._labels[("ctrl.txt", "T 10")]
    assert isinstance(label, QLabel) and "#d9822b" in label.styleSheet()
    assert "no effect in NHFLOW" in label.toolTip()
    item = guided._items["physics.turbulence"]
    assert item.text(1) == "1"


def test_the_search_finds_a_setting_and_raises_the_level(guided):
    assert guided.go_to_text("Wave gauge · P 51")
    assert guided.current_node() == "output.waves"
    assert guided.go_to_text("A 511")  # Expert: the level goes up to show it
    assert guided.level() == "Expert" and guided.current_node() == "numerics.nhflow"
    assert not guided.go_to_text("D 10")  # CFD's: not for NHFLOW, said
    assert "not used by NHFLOW" in guided.panel.message.text()
    guided.set_level("Basic")
    assert guided.go_to_text("still water level")
    assert guided.current_node() == "initial.free_surface"
    assert not guided.go_to_text("no such thing at all")


def test_the_tools_sit_in_their_nodes(window, guided):
    panel = window.setup_panel
    for tool, node in (
        (panel.map_tab, "bed.bathymetry"),
        (panel.river_tab, "bed.river"),
        (panel.blocks_tab, "grid.multiblock"),
        (panel.porous_tab, "structures.porous"),
        (panel.solids_tab, "structures.solids"),
        (panel.sea_tab, "waves.sea"),
        (panel.coral_tab, "modules.coral"),
    ):
        assert panel.tabs.indexOf(tool) < 0  # no tab of its own
        panel.show_tool(tool)
        assert guided.current_node() == node and guided.tools.currentWidget() is tool
        assert panel.current_tool() is tool and tool.isVisible()
    # a page without a tool: the tool area goes
    guided.select("model.solver")
    assert not guided.tools.isVisible() and panel.current_tool() is None


def test_what_does_not_count_is_left_out(qtbot, tmp_path):
    from lagoonviz.core import Session
    from lagoonviz.core.scenarios import IrregularWaves

    settings = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    window = MainWindow(Session(), settings=settings)
    window.ask_before_discard = False
    qtbot.addWidget(window)
    window.resize(1500, 900)
    window.show()
    window.create_scenario_case(IrregularWaves(), tmp_path / "sea")
    guided = window.setup_panel.guided
    guided.set_level("Standard")
    guided.select("waves.irregular")
    qtbot.wait(20)
    session = window.session

    def shown():
        return {code for _, code in guided._rows}

    assert {"B 85", "B 88", "B 130"} <= shown() and "B 131" not in shown()
    assert "left out" in guided.unused.text() and "B 130" in guided.unused.toolTip()
    # with spreading its settings come; without a peaked spectrum γ goes (once out of the file)
    session.set_input("ctrl.txt", "B 130", [1])
    qtbot.wait(20)
    assert "B 131" in shown()
    session.set_input("ctrl.txt", "B 85", [1])
    qtbot.wait(20)
    assert "B 88" in shown()  # in the file: shown, dimmed, with why
    assert "Does not count here" in guided._labels[("ctrl.txt", "B 88")].toolTip()
    session.remove_input("ctrl.txt", "B 88")
    qtbot.wait(20)
    assert "B 88" not in shown()
    # all of them on demand; the search finds one that does not count too
    guided._toggle_unused()
    assert "B 88" in shown() and "hide" in guided.unused.text()
    guided._toggle_unused()
    assert "B 88" not in shown()
    assert guided.go_to_text("Peak enhancement γ · B 88") and "B 88" in shown()
    assert guided.go_to_text("wave gauges") and "P 51" in shown()
    # a table's columns in words with their units
    table = guided._rows[("ctrl.txt", "P 51")].table
    assert [table.horizontalHeaderItem(i).text() for i in range(2)] == ["x [m]", "y [m]"]
