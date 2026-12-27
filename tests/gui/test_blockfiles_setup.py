# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Hydraulic structures, plants, water quality and the subgrid in the Guided tab."""

import numpy as np
import pytest
from PySide6.QtCore import QSettings

from lagoonviz.core import Session
from lagoonviz.core import block_files as bf
from lagoonviz.gui.main_window import MainWindow


@pytest.fixture
def window(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    win = MainWindow(Session(), settings=settings)
    win.ask_before_discard = False
    qtbot.addWidget(win)
    win.show()
    return win


@pytest.fixture
def river(tmp_path):
    case = tmp_path / "river"
    case.mkdir()
    (case / "control.txt").write_text("B 1 10.0\nB 10 0.0 200.0 0.0 100.0 0.0 1.0\nM 10 1\n")
    (case / "ctrl.txt").write_text("A 10 2\nA 210 3\nF 60 2.0\nN 41 10.0\nM 10 1\n")
    x, y = np.meshgrid(np.arange(0, 201, 5.0), np.arange(0, 101, 5.0))
    np.savetxt(case / "geo.dat", np.c_[x.ravel(), y.ravel(), 0.01 * x.ravel()], fmt="%.3f")
    return case


def _row(tab, word):
    return next(fields for statement, _n, fields in tab.rows if statement.word == word)


def _type(field, text):
    field.setText(text)
    field.editingFinished.emit()


def test_a_dam_that_breaches(window, river):
    window.open_case(river)
    panel = window.setup_panel
    tab = panel.hydraulic_tab
    panel.show_tool(tab)
    assert panel.current_tool() is tab
    tab.line_drawn(tab.purpose, [(0, 0), (1, 1)])  # nothing asked for
    assert tab.content() is None

    asked = []
    tab.drawLine.disconnect(window.viewport.start_line_drawing)
    tab.drawLine.connect(lambda *a: asked.append(a))
    tab.draw()
    assert asked == [(panel.case_id, "hydraulic structure", None)]
    tab.line_drawn("river", [(0, 0), (1, 1)])  # another tool's line
    tab.line_drawn(tab.purpose, [(100, 0), (100, 100)])
    assert (river / "structures.dat").read_text() == (
        "weir weir1\n    line 100 0 100 100\n    crest 2\nend\n"
    )
    assert window.session.input_file("ctrl.txt").value("A 238") == 1
    assert window.session.data.highlight[1:] == ("structures.dat", "weir", 0)

    _type(_row(tab, "crest")[0], "3.5")
    for word in ("breach", "level", "bottom", "prescribed"):
        tab.more_box.setCurrentIndex(tab.more_box.findData(word))
        tab.more_box.activated.emit(tab.more_box.currentIndex())
    assert [f.text() for f in _row(tab, "breach")] == ["100", "50"]
    assert _row(tab, "bottom")[0].text() == "1"  # the bed there
    assert "missing" not in tab.problems.text()
    _type(_row(tab, "prescribed")[0], "30")
    _type(_row(tab, "prescribed")[1], "600")
    _type(tab.name_field, "main dam")
    block = tab.content().blocks[0]
    assert (block.name, block.number("crest")) == ("main_dam", 3.5)
    assert tab.content().problems() == [] and not tab.problems.isVisible()

    tab.redraw_button.click()
    tab.line_drawn(tab.purpose, [(120, 0), (120, 50), (130, 100)])
    assert tab.content().blocks[0].points()[-1] == (130, 100)
    assert len(tab.content().blocks) == 1
    window.session.undo()
    assert tab.content().blocks[0].points()[-1] == (100, 100)
    tab.remove_button.click()
    assert tab.content() is None and "A 238" not in window.session.input_file("ctrl.txt")


def test_plants_and_substances(window, river):
    window.open_case(river)
    panel = window.setup_panel
    plants, water = panel.plants_tab, panel.transport_tab
    plants.draw()
    plants._drawing_kind = "patch"  # (no 3D view here: drawing stopped at once)
    plants.line_drawn(plants.purpose, [(10, 10), (60, 10), (30, 50)])
    assert plants.content().blocks[0].get("polygon") == ["10", "10", "60", "10", "30", "50"]
    water.add("substance")
    _type(water.name_field, "BOD")
    water.add("oxygen")
    water.more_box.setCurrentIndex(water.more_box.findData("oxidation"))
    water.more_box.activated.emit(water.more_box.currentIndex())
    assert water.content().of("oxygen").get("oxidation") == ["BOD", "0.2"]
    water.select(0)
    _type(water.name_field, "waste")
    assert water.content().of("oxygen").get("oxidation") == ["waste", "0.2"]
    assert water.content().problems() == []
    assert window.session.input_file("ctrl.txt").value("A 245") == 1
    # what does not fit the module says so
    window.session.set_input("ctrl.txt", "A 10", [6])
    assert not water.add_button.isEnabled() and "SFLOW" in water.note.text()


def test_the_subgrid_from_the_bathymetry(window, river):
    window.open_case(river)
    tab = window.setup_panel.subgrid_tab
    window.setup_panel.show_tool(tab)
    assert "a point every 5 m" in tab.facts.text()
    tab.cell.setValue(2.5)
    tab.button.click()
    assert (river / "subgrid-topo.asc").is_file()
    assert "80 × 40 cells of 2.5 m, 16 per cell" in tab.facts.text()
    assert window.session.input_file("ctrl.txt").value("A 237") == 1


def test_a_file_changed_elsewhere_is_read_anew(window, river):
    window.open_case(river)
    tab = window.setup_panel.hydraulic_tab
    (river / "structures.dat").write_text("gate g\n line 50 0 50 100\n sill 0\n opening 1\nend\n")
    tab.refresh()
    assert tab.tree.topLevelItem(0).text(0) == "g"
    assert tab.content().text() == bf.BlockFile.read(river, bf.STRUCTURES).text()
