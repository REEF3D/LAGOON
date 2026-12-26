# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""What the window does while it opens a case, by counting: its panels are made once, not
once for each item of the case, and nothing large is read while it waits."""

import pytest
from PySide6.QtCore import QSettings
from reef3d_fixtures import make_run

from lagoonviz.core import Session
from lagoonviz.core.data import manager
from lagoonviz.gui.main_window import MainWindow


@pytest.fixture
def window(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    win = MainWindow(Session(), settings=settings)
    win.ask_before_discard = False
    qtbot.addWidget(win)
    win.show()
    return win


def count(monkeypatch, thing, name):
    calls = []
    real = getattr(thing, name)
    monkeypatch.setattr(thing, name, lambda *a, **k: (calls.append(a), real(*a, **k))[1])
    return calls


def test_opening_a_case_makes_the_panels_once(window, tmp_path, monkeypatch):
    root = make_run(tmp_path / "run", frames=4, series=True, profiles=True, print_interval=0.5)
    panels = [
        count(monkeypatch, window.setup_panel, "refresh"),
        count(monkeypatch, window.scene_tree, "rebuild"),
        count(monkeypatch, type(window.properties), "show_item"),
    ]
    case = window.session.open_case(str(root))
    items = [i.id for i in window.session.scene]
    assert len(items) > 5 and [len(p) for p in panels] == [1, 1, 1]
    # and all is there: every item in the tree, the newest one selected
    shown = [e.data(0, 0x0100) for e in window.scene_tree.entries()]
    assert shown == items and window.scene_tree.selected_id() == items[-1]
    assert window.setup_panel.case_id == case and window.timeline.n_frames == 4
    window.session.undo()
    assert not window.scene_tree.entries() and not window.setup_panel.case_id
    window.session.redo()
    assert [e.data(0, 0x0100) for e in window.scene_tree.entries()] == items


def test_several_changes_in_one_step(window, tmp_path):
    from lagoonviz.core.commands import AddItem, Batch, SetVisible

    session = window.session
    session.open_case(str(make_run(tmp_path / "run", frames=2)))
    water = next(i.id for i in session.scene if i.kind == "free_surface")
    add = AddItem("slice", None, {})
    session.stack.execute(Batch([add, SetVisible(session.scene, water, False)], "", "Both"))
    entries = {e.data(0, 0x0100): e for e in window.scene_tree.entries()}
    assert add.item_id in entries and entries[water].checkState(0).value == 0
    assert window.scene_tree.selected_id() == add.item_id
    session.undo()
    entries = {e.data(0, 0x0100): e for e in window.scene_tree.entries()}
    assert add.item_id not in entries and entries[water].checkState(0).value == 2


def test_a_large_frame_is_not_waited_for(window, tmp_path, monkeypatch):
    session = window.session
    monkeypatch.setattr(manager, "QUICK_BYTES", 10)
    monkeypatch.setattr(manager, "QUICK_POINTS", 10)
    session.open_case(str(make_run(tmp_path / "run", frames=2)))
    water = next(i.id for i in session.scene if i.kind == "free_surface")
    read = count(monkeypatch, session.data, "load_key")
    window.properties.show_item(water)
    assert not read
    session.data.load(water)
    window.properties.frame_shown(water)  # the 3D view has it: its range is shown
    low, high = session.data.automatic_range(water)
    assert window.properties.editors["vmax"].value() == pytest.approx(high, rel=1e-3)
    assert window.properties.editors["vmin"].value() == pytest.approx(low, rel=1e-3)
