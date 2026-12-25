# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Gauges and sections placed after the run, in the window: picked, typed, read, shown."""

import numpy as np
import pytest
from PySide6.QtCore import QPointF, QSettings, Qt
from PySide6.QtWidgets import QMessageBox, QPushButton
from reef3d_fixtures import make_run

from lagoonviz.core import Session, sampling
from lagoonviz.core.data.manager import Probe
from lagoonviz.gui.main_window import MainWindow
from lagoonviz.gui.panels.probe_box import ProbeBox
from lagoonviz.gui.panels.profiles import ProfilesPanel


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    win = MainWindow(Session(), settings=settings)
    win.ask_before_discard = False
    qtbot.addWidget(win)
    win.show()
    win.session.open_case(str(make_run(tmp_path / "run", frames=5, print_interval=0.5)))
    win.asked = []  # (no 3D view here: what it is asked to draw)
    monkeypatch.setattr(
        win.viewport, "start_line_drawing", lambda *asked, **_more: win.asked.append(asked)
    )
    return win


def placed(window, kind):
    session = window.session
    return [i.id for i in session.scene if i.kind == kind and session.sampling_file(i.id)]


def test_gauges_clicked_read_and_plotted(window, qtbot):
    window.viewport.samplingWanted.emit("gauges")  # the button beside Probe
    assert window.asked[-1][1:] == ("gauges", None)
    window.viewport.lineDrawn.emit("river", [(0, 0), (1, 1)])  # another tool's: not ours
    assert not hasattr(window, "sampling_dialog")
    window.viewport.lineDrawn.emit("gauges", [(2.0, 1.0), (99.0, 1.0)])
    dialog = window.sampling_dialog
    x_end = sampling.extent(dialog.dataset())[1]
    assert dialog.points() == [(2, 1), (x_end, 1)]  # beside the run: on its rim
    assert "5 outputs, one every 0.5 s" in dialog.note.text()
    dialog.table.item(1, 0).setText("3,5")  # typed, with a decimal comma
    assert dialog.boxes["velocity"].isChecked()
    dialog.boxes["velocity"].setChecked(False)
    dialog.accept()
    qtbot.waitUntil(lambda: bool(placed(window, "series")))
    item = placed(window, "series")[0]
    table = window.session.data.series(item)
    assert table.locations == {"P1": (2, 1), "P2": (3.5, 1)}
    assert not [n for n in table.names if "speed" in n]
    assert not window.docks["plots"].isHidden() and window.scene_tree.selected_id() == item


def test_stopped_and_typed_wrong(window):
    window.act_gauges.trigger()
    window.viewport.lineDrawn.emit("gauges", None)  # Esc
    assert window._sampling is None and not hasattr(window, "sampling_dialog")
    window.act_gauges.trigger()
    window.viewport.lineDrawn.emit("gauges", [(2.0, 1.0)])
    dialog = window.sampling_dialog
    read = dialog.buttons.button(dialog.buttons.StandardButton.Ok)
    dialog.table.item(0, 1).setText("one")
    assert not read.isEnabled() and "Row 1" in dialog.note.text()
    dialog.table.item(0, 1).setText("1")
    assert read.isEnabled()
    dialog.table.setRowCount(0)
    dialog.paste("x\ty\n1,5\t0,5\n2;1\n3 1 0.5\n")
    assert dialog.points() == [(1.5, 0.5), (2, 1), (3, 1)]
    dialog.reject()
    assert window._sampling is None and not placed(window, "series")


def test_no_case_no_gauges(qtbot, tmp_path):
    win = MainWindow(Session(), settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
    qtbot.addWidget(win)
    win.act_section.trigger()
    assert "open a case" in win.statusBar().currentMessage()


def test_picked_again_from_the_dialog(window):
    window.act_gauges.trigger()
    window.viewport.lineDrawn.emit("gauges", [(2.0, 1.0)])
    dialog = window.sampling_dialog
    dialog.where.setCurrentIndex(1)  # in the water, at a height
    dialog.table.item(0, 2).setText("0.4")
    dialog.findChild(QPushButton, "samplingPick").click()
    assert window.asked[-1][2] == [(2, 1)]  # taken up again
    window.viewport.lineDrawn.emit("gauges", [(2.0, 1.0), (3.0, 1.0)])
    again = window.sampling_dialog
    assert again is not dialog and again.points() == [(2, 1, 0.4), (3, 1, 0.4)]
    again.reject()


def test_a_section_edited_from_the_properties(window, qtbot):
    window.act_section.trigger()
    window.viewport.lineDrawn.emit("section", [(1.0, 0.5), (4.0, 2.0)])
    window.sampling_dialog.accept()
    qtbot.waitUntil(lambda: bool(placed(window, "profile")))
    item = placed(window, "profile")[0]
    assert not window.docks["profiles"].isHidden()
    panel = window.properties
    assert {"shows", "plot", "band"} <= set(panel.editors) and "theory" not in panel.editors
    panel.findChild(QPushButton, "sampling_edit").click()
    dialog = window.sampling_dialog
    assert dialog.points() == [(1, 0.5), (4, 2)] and dialog.name.text() == "Section 1"
    dialog.name.setText("Channel")
    dialog.spacing.setValue(0.5)
    dialog.accept()
    qtbot.waitUntil(lambda: window.session.scene.get(item).name == "Channel")
    assert placed(window, "profile") == [item]
    assert np.diff(window.session.data.profile_set(item).s).max() < 0.6


def test_deleted_after_asking(window, qtbot, monkeypatch, tmp_path):
    item = window.session.add_gauges([(2, 1)])
    file = window.session.sampling_file(item)
    window.scene_tree.select(item)
    monkeypatch.setattr(QMessageBox, "question", lambda *_a: QMessageBox.No)
    window.delete_sampling(item)
    assert file.exists()
    window.save_sampling(item, str(tmp_path / "table.csv"))
    assert (tmp_path / "table.csv").read_text().startswith("time [s]")
    monkeypatch.setattr(QMessageBox, "question", lambda *_a: QMessageBox.Yes)
    window.properties.findChild(QPushButton, "sampling_delete").click()
    assert not file.exists() and item not in window.session.scene


def test_the_probed_point_over_time(window, qtbot):
    box = ProbeBox()
    qtbot.addWidget(box)
    wanted = []
    box.overTime.connect(lambda *what: wanted.append(what))
    assert not box.over_time_button.isEnabled()
    surface = next(i.id for i in window.session.scene if i.kind == "free_surface")
    box.set_probe(Probe(surface, "Free surface", "", (2.0, 1.0, 2.1), {"eta": 0.1}))
    box.over_time_button.click()
    assert wanted == [(surface, (2.0, 1.0, 2.1))]
    window.viewport.probeOverTime.emit(*wanted[0])
    qtbot.waitUntil(lambda: len(placed(window, "series")) == 1)
    cut = window.session.add_slice("y")
    window.viewport.probeOverTime.emit(cut, (2.0, 1.0, 0.5))
    qtbot.waitUntil(lambda: len(placed(window, "series")) == 2)
    recipe = window.session.sampling_recipe(placed(window, "series")[1])
    assert recipe.points == [(2, 1, 0.5)]  # in the water, not on the surface over it


def test_waves_over_place_and_time(window, qtbot):
    session = window.session
    item = session.add_section([(0, 1), (5, 1)])
    panel = ProfilesPanel(window.bridge)
    qtbot.addWidget(panel)
    panel.resize(600, 260)
    now = panel.grab().toImage()
    session.set_property(item, "band", True)
    assert panel.grab().toImage() != now
    session.set_property(item, "plot", "over time")
    panel.grab()
    rect, first, last = panel._over_time[item]
    assert (first, last) == (0, 2)
    x, times, values, low, high, _key = panel._table(item, 1)
    assert low == -high and values.shape == (len(times), len(x))
    # the picture: the first time at the bottom, places from left to right
    picture = panel._picture(item, 1, 60, 50, float(x[0]), float(x[-1]))
    crest = np.argmax(values[0])
    at = picture.pixelColor(round(59 * (x[crest] - x[0]) / (x[-1] - x[0])), 49)
    trough = picture.pixelColor(round(59 * np.argmin(values[0]) / (len(x) - 1)), 49)
    assert at.red() > at.blue() and trough.blue() > trough.red()
    # a click there is a time
    middle = QPointF(rect.center().x(), rect.top() + 0.25 * rect.height())
    qtbot.mousePress(panel, Qt.LeftButton, pos=middle.toPoint())
    assert session.scene.time == pytest.approx(1.5, abs=0.05)
    for shown in session.data.profile_set(item).shows():
        session.set_property(item, "shows", shown)
        panel.grab()


def test_reef3ds_lines_over_time(window, qtbot, tmp_path):
    session = Session()
    session.open_case(str(make_run(tmp_path / "lines", print_interval=0.5, profiles=True)))
    from lagoonviz.gui.bridge import SessionBridge

    item = next(i.id for i in session.scene if i.kind == "profile")
    session.set_visible(item, True)
    session.set_property(item, "plot", "over time")
    panel = ProfilesPanel(SessionBridge(session))
    qtbot.addWidget(panel)
    panel.resize(500, 200)
    panel.grab()
    assert item in panel._over_time


def test_gauges_are_places_not_a_line():
    from lagoonviz.core.line_trace import LineTrace

    trace = LineTrace([(0, 0), (10, 0)], 1, joined=False)
    assert not trace.click((5, 0), 0.5) and trace.points[-1] == (5, 0)  # added, not put in
    assert trace.sketch((3, 3))[0] is None and len(trace.sketch()[1]) == 3
    assert LineTrace([(0, 0)], 1).done
