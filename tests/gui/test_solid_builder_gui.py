# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Build a solid in the Guided tab: parts added, drawn, changed, put in order."""

import numpy as np
import pytest
from PySide6.QtCore import QSettings

from lagoonviz.core import Session, packages
from lagoonviz.core import solid_builder as sb
from lagoonviz.gui.main_window import MainWindow
from lagoonviz.gui.panels import solid_builder as builder
from lagoonviz.gui.panels.solid_builder import form_rows
from lagoonviz.gui.panels.solid_gallery import SolidGallery, groups, picture


@pytest.fixture
def window(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    win = MainWindow(Session(), settings=settings)
    win.ask_before_discard = False
    qtbot.addWidget(win)
    win.show()
    return win


@pytest.fixture
def case(tmp_path):
    folder = tmp_path / "pier"
    folder.mkdir()
    (folder / "control.txt").write_text("B 1 0.1\nB 10 0.0 10.0 0.0 8.0 0.0 4.0\nM 10 1\n")
    (folder / "ctrl.txt").write_text("A 10 6\nF 60 2.0\nN 41 10.0\nM 10 1\n")
    return folder


def _type(field, text):
    field.setText(text)
    field.editingFinished.emit()


def _choose(box, data):
    box.setCurrentIndex(box.findData(data))
    box.activated.emit(box.currentIndex())


def test_a_pier_from_parts(window, case):
    window.open_case(case)
    panel = window.setup_panel
    tab = panel.builder_tab
    panel.show_tool(tab)
    assert panel.current_tool() is tab
    said = []
    tab.message.connect(lambda text, error: said.append((text, error)))

    # an outline clicked in the 2D view
    asked = []
    tab.drawLine.disconnect(window.viewport.start_line_drawing)
    tab.drawLine.connect(lambda *a: asked.append(a))
    tab.draw("outline")
    assert asked == [(panel.case_id, "solid's outline", None)]
    tab.line_drawn("plant patch", [(0, 0), (1, 0), (1, 1)])  # another tool's
    assert tab.recipe() is None
    tab.line_drawn("solid's outline", [(4, 3), (6, 3), (6, 5), (4, 5)])
    assert [p.shape for p in tab.recipe().parts] == ["outline"]
    assert window.session.input_file("control.txt").value("S 1") == 1
    assert window.session.data.highlight[1:] == ("solids.json", "solid.stl", 0)
    _type(tab.fields["z2"], "1")
    assert "4 m³" in tab.result.text() and "closed" in tab.result.toolTip()

    # a cylinder over an area, its values typed
    tab.drawArea.disconnect(window.viewport.start_domain_drawing)
    tab.drawArea.connect(lambda *a: asked.append(a))
    tab.draw("cylinder", "subtract")
    assert asked[-1] == (panel.case_id, "solid part")
    tab.area_drawn("solid part", (4.5, 5.5, 3.5, 4.5))
    part = tab.selected()
    assert (part.shape, part.values["r"], tab._chosen) == ("cylinder", 0.5, 1)
    assert part.operation == "subtract"
    assert tab.tree.topLevelItem(1).text(1) == "cut out"
    _choose(tab.operation_box, "add")
    assert tab.selected().operation == "add"
    _choose(tab.operation_box, "subtract")
    _type(tab.name_field, "drain  hole")
    assert tab.selected().name == "drain hole"

    # what makes no solid is said, and the form shows what holds
    before = (case / "solid.stl").read_text()
    said.clear()
    _type(tab.fields["r"], "-1")
    assert said[-1][1] and "radius" in said[-1][0]
    assert tab.fields["r"].text() == "0.5" and (case / "solid.stl").read_text() == before
    _type(tab.fields["r"], "wide")
    assert said[-1] == ("radius [m]: it must be a number", True)
    assert tab.said.isVisible() and "it must be a number" in tab.said.text()  # (on the page)
    _type(tab.fields["r"], "0,4")  # a comma as in 0.4
    assert tab.selected().values["r"] == 0.4 and tab.said.isHidden()

    assert not tab.up_button.isEnabled()  # (the first part has to be an added one)
    tab.shift(-1)  # nothing to cut it out of yet
    assert said[-1][1] and "first part is added" in said[-1][0] and tab._chosen == 1

    # turned, copied in a row
    tab.select(0)
    _type(tab.triples["turn"][2], "45")
    assert tab.selected().turn == (0, 0, 45)
    tab.copies_box.setValue(3)
    tab.copies_box.editingFinished.emit()
    part = tab.selected()
    assert part.copies == 3 and part.step[0] == pytest.approx(1.5 * 2 * 2**0.5, rel=1e-3)
    assert "3 separate pieces" in tab.result.text()

    count = len(tab.recipe().parts)
    tab.duplicate()
    assert len(tab.recipe().parts) == count + 1 and tab._chosen == count
    tab.remove_selected()
    window.session.undo()
    window.session.undo()
    assert len(tab.recipe().parts) == count and tab.tree.topLevelItemCount() == count


def test_a_hull_and_what_reads_the_solid(window, case):
    window.open_case(case)
    tab = window.setup_panel.builder_tab
    window.setup_panel.show_tool(tab)
    assert tab.reader_box.count() == 1 and tab.reader_box.isHidden()  # CFD: DIVEMesh only
    _choose(tab.file_box, "floating.stl")
    assert tab.reader_box.isHidden()
    tab.add("box")
    assert (case / "floating.stl").is_file()
    assert window.session.input_file("ctrl.txt").value("X 180") == 1
    assert tab.file_box.findData("floating-1.stl") >= 0
    assert tab.next_button.text() == "Let it float…"  # (X 10 is not on)
    tab.next_button.click()
    assert window.setup_panel.guided.current_node() == "modules.floating.body"

    window.session.set_input("ctrl.txt", "A 10", [5])
    _choose(tab.file_box, "solid.stl")
    tab.add("sphere")
    _choose(tab.reader_box, "A 590")
    assert window.session.input_file("ctrl.txt").value("A 590") == 1
    assert "S 1" not in window.session.input_file("control.txt")


def test_an_stl_from_elsewhere(window, case, tmp_path):
    box = {"x1": 4, "x2": 6, "y1": 3, "y2": 5, "z1": 0, "z2": 1}
    two = [
        sb.Recipe([sb.Part("box", {**box, "z1": z, "z2": z + 1})]).build().corners for z in (0, 0.5)
    ]
    text = sb.stl_text(np.concatenate(two)).replace("LAGOON", "cad")
    (case / "solid.stl").write_text(text)
    source = tmp_path / "cap.stl"
    source.write_text(text)
    window.open_case(case)
    tab = window.setup_panel.builder_tab
    window.setup_panel.show_tool(tab)
    assert not tab.start_button.isHidden() and not tab.add_button.isEnabled()
    tab.start_button.click()
    assert tab.start_button.isHidden() and tab.add_button.isEnabled()
    assert "6 m³" in tab.result.text()
    assert tab.import_stl(source)
    assert tab.selected().values["file"] == "cap.stl" and tab.fields["file"].isReadOnly()
    source.write_text("solid nothing\nendsolid\n")
    assert not tab.import_stl(source) and tab._chosen == 1


def test_a_whole_structure(window, case):
    window.open_case(case)
    tab = window.setup_panel.builder_tab
    window.setup_panel.show_tool(tab)
    assert tab.add("ogee")
    part = tab.selected()
    assert part.shape == "ogee" and part.values["piers"] == 2
    assert "2 piers" in tab.tree.topLevelItem(0).text(2)

    said = []
    tab.message.connect(lambda text, error: said.append((text, error)))
    _type(tab.fields["piers"], "3")
    assert tab.selected().values["piers"] == 3
    _type(tab.fields["piers"], "2.5")
    assert said[-1][1] and "whole number" in said[-1][0] and tab.fields["piers"].text() == "3"
    _type(tab.fields["thick"], "4")
    assert said[-1][1] and "no opening" in said[-1][0]
    _choose(tab.fields["nose"], "pointed")
    assert tab.selected().values["nose"] == "pointed"
    window.session.undo()
    assert tab.fields["nose"].currentData() == "round"

    before = tab.result.text()
    assert not tab.apart_button.isHidden()
    tab.apart_button.click()
    assert [p.name for p in tab.recipe().parts] == ["weir", "pier"]
    assert tab.apart_button.isHidden() and tab.result.text() == before
    window.session.undo()

    # another one drawn over an area, its form in place of the first one's
    tab._drawing = ("monopile", "add", None)
    tab.area_drawn("solid part", (1, 3, 1, 3))
    assert tab.selected().shape == "monopile" and "nose" not in tab.fields
    assert tab.tree.topLevelItemCount() == 2


def test_a_hull_is_one_piece(window, case):
    window.open_case(case)
    tab = window.setup_panel.builder_tab
    window.setup_panel.show_tool(tab)
    _choose(tab.file_box, "floating.stl")
    assert tab.add("hull")
    assert tab.apart_button.isHidden() and (case / "floating.stl").is_file()


def test_a_part_from_the_gallery(window, case, monkeypatch):
    window.open_case(case)
    tab = window.setup_panel.builder_tab
    window.setup_panel.show_tool(tab)
    assert tab.empty.isVisible() and not tab.tree.isVisible() and not tab.numbers.isVisible()

    def pick(word, cut=False):
        def chosen(dialog):
            dialog.choose(word)
            assert dialog.word == word and dialog.about.text()
            assert dialog.cuts.isHidden() == (tab.recipe() is None)
            dialog.cuts.setChecked(cut)
            return 1

        monkeypatch.setattr(SolidGallery, "exec", chosen)
        tab.add_button.click()
        return tab.selected()

    box = pick("box")
    assert not tab.empty.isVisible() and tab.numbers.isVisible()
    assert tab.next_button.text() == "Put it in the grid"  # (DIVEMesh has not run)
    # one more stands beside it, a hole goes through the one chosen
    pile = pick("cylinder")
    assert pile.values["x"] - pile.values["r"] >= box.values["x2"]
    tab.select(0)
    hole = pick("pipe", cut=True)
    assert hole.operation == "subtract"
    assert hole.values["x1"] < box.values["x1"] and hole.values["x2"] > box.values["x2"]
    assert [tab.tree.topLevelItem(n).text(1) for n in range(3)] == ["added", "added", "cut out"]
    tab.select(1)
    tab.duplicate()
    copy = tab.selected()
    assert copy.values["x"] >= pile.values["x"] + 2 * pile.values["r"] and not any(copy.move)


def test_every_shape_has_a_picture_and_a_page():
    words = [w for page in groups().values() for w in page]
    assert sorted(words) == sorted(w for w in sb.BY_WORD if w != "stl") and "More" not in groups()
    for word in words:
        assert not picture(word).isNull(), word
        rows = form_rows(sb.BY_WORD[word].values)
        assert [v for _l, values, _b in rows for v in values] == list(sb.BY_WORD[word].values)
    assert [r[0] for r in form_rows(sb.BY_WORD["cylinder"].values)] == [
        "centre x, y [m]", "z [m]", "radius [m]",
    ]  # fmt: skip


def test_the_numbers_stay_in_sight(window, case, qtbot):
    window.open_case(case)
    window.set_mode("setup")
    window.resize(1280, 800)
    panel = window.setup_panel
    panel.show_tool(panel.builder_tab)
    tab = panel.builder_tab
    for shape in ("box", "ogee", "cylinder"):
        assert tab.add(shape)
    qtbot.wait(50)
    for widget in (tab.numbers, tab.result, tab.next_button, tab.remove_button):
        corner = widget.mapTo(panel, widget.rect().bottomRight())
        assert widget.isVisible() and panel.rect().contains(corner), widget
    # a tool is as wide as it needs, not as the widest of all
    assert panel.guided.tools.minimumSizeHint().width() < panel.coral_tab.minimumSizeHint().width()


def test_without_the_package(window, case, monkeypatch):
    window.open_case(case)
    tab = window.setup_panel.builder_tab
    window.setup_panel.show_tool(tab)
    tab._can_build = False
    tab.refresh()
    assert tab.missing.isVisible() and not tab.work.isVisible()
    assert "manifold3d" in tab.missing_text.text()
    asked = []
    monkeypatch.setattr(packages, "install", lambda *a: asked.append(a))
    monkeypatch.setattr(builder, "run_job", lambda _w, _t, work, done, _f: done(work(None)))
    tab.install()
    assert asked == [("manifold3d>=4.0", "manifold3d")] and tab.work.isVisible()
