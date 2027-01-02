# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Slices along a line and at an angle, in the window."""

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QToolButton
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
    win.session.open_case(str(make_run(tmp_path / "run")))
    win.asked = []  # (no 3D view here: what it is asked to draw)
    monkeypatch.setattr(
        win.viewport, "start_line_drawing", lambda *asked, **_more: win.asked.append(asked)
    )
    return win


def rows(panel) -> set[str]:
    """The rows of a slice's place that are seen."""
    names = ("position", "direction", "lean", "through_x", "through_y", "through_z", "line")
    return {n for n in names if panel._form.isRowVisible(panel._rows[n])}


def test_drawn_then_drawn_again(window):
    window.act_slice_line.trigger()
    assert window.asked == [("case-1", "slice", None)]
    window.viewport.lineDrawn.emit("section", [(0, 0), (1, 1)])  # another tool's: not ours
    assert not [i for i in window.session.scene if i.kind == "slice"]
    window.viewport.lineDrawn.emit("slice", [(1.0000001, 1.0), (6.0, 3.0)])
    item = window.scene_tree.selected_id()
    assert window.session.scene.get(item).properties["line"] == "1 1; 6 3"
    panel = window.properties
    assert panel.item_id == item and rows(panel) == {"line"}
    (draw,) = (b for b in panel._rows["line"].findChildren(QToolButton))
    draw.click()
    assert window.asked[-1] == ("case-1", "slice", [(1.0, 1.0), (6.0, 3.0)])
    window.viewport.lineDrawn.emit("slice", None)  # Esc: as it was
    assert window.session.scene.get(item).properties["line"] == "1 1; 6 3"
    draw.click()
    window.viewport.lineDrawn.emit("slice", [(1, 1), (6, 3), (7, 1)])
    assert window.session.scene.get(item).properties["line"] == "1 1; 6 3; 7 1"
    assert window.session.data.load(item).n_triangles


def test_turned_in_the_properties(window):
    window.act_slice_angle.trigger()
    item, panel = window.scene_tree.selected_id(), window.properties
    assert rows(panel) == {
        "position", "direction", "lean", "through_x", "through_y", "through_z",
    }  # fmt: skip
    turn = panel.editors["direction"]
    assert turn.slider.minimum() == 0 and turn.slider.maximum() == 360 and turn.value() == 45.0
    done = len(window.session.stack.done)
    for degrees in (50, 60, 90):  # dragged: one undo step
        turn.slider.setValue(180 + degrees)
    turn.released.emit()
    assert window.session.scene.get(item).properties["direction"] == 90.0
    assert len(window.session.stack.done) == done + 1
    window.session.set_property(item, "normal", "x")
    assert rows(panel) == {"position"}
    assert "velocity across" not in window.session.data.variable_choices(item)
    window.session.set_property(item, "normal", "along a line")
    assert rows(panel) == {"line"} and window.session.data.load(item).n_triangles


def test_nothing_to_cut(window, tmp_path):
    window.session.remove_item("case-1")
    window.session.open_case(str(make_run(tmp_path / "flat", volume=False)))
    window.act_slice_line.trigger()
    assert not window.asked and "No 3D output" in window.statusBar().currentMessage()
    window.act_slice_angle.trigger()
    assert not [i for i in window.session.scene if i.kind == "slice"]


def test_streamlines_from_a_free_slice(window):
    window.act_slice_angle.trigger()
    assert window.add_item("streamlines")  # (a seed plane is square to an axis)
