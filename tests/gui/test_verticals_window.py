# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Vertical profiles in the window: clicked, read, drawn, changed, saved as a figure."""

import numpy as np
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QPushButton
from verticals_fixtures import river

from lagoonviz.core import Session
from lagoonviz.gui.export_figure import ExportFigureDialog, available_contents, make_figure
from lagoonviz.gui.main_window import MainWindow


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    win = MainWindow(Session(), settings=settings)
    win.ask_before_discard = False
    qtbot.addWidget(win)
    win.resize(1200, 800)
    win.show()
    win.session.open_case(str(river(tmp_path / "river")))
    win.asked = []
    monkeypatch.setattr(
        win.viewport, "start_line_drawing", lambda *asked, **_more: win.asked.append(asked)
    )
    return win


def made(window):
    return [i.id for i in window.session.scene if i.kind == "vertical"]


def test_clicked_read_and_drawn(window, qtbot):
    window.viewport.samplingWanted.emit("verticals")  # the button beside Section
    assert window.asked[-1][1:] == ("verticals", None)
    window.viewport.lineDrawn.emit("verticals", [(2.0, 1.0), (7.0, 3.0)])
    dialog = window.sampling_dialog
    assert dialog.points() == [(2, 1), (7, 3)] and "grid's own levels" in dialog.note.text()
    read = dialog.buttons.button(dialog.buttons.StandardButton.Ok)
    for box in dialog.boxes.values():
        box.setChecked(False)
    assert not read.isEnabled()  # nothing to read
    dialog.boxes["velocity"].setChecked(True)
    assert read.isEnabled()
    dialog.accept()
    qtbot.waitUntil(lambda: bool(made(window)))
    (item,) = made(window)
    panel = window.verticals
    assert window.scene_tree.selected_id() == item and not window.docks["verticals"].isHidden()
    panel.resize(900, 260)
    panel.grab()
    assert [(i, n) for i, n, _rect in panel.boxes] == [(item, [1]), (item, [2])]
    window.session.set_property(item, "together", True)
    panel.grab()
    assert [n for _i, n, _rect in panel.boxes] == [[1, 2]]
    for name, value in (("band", True), ("log_law", True), ("when", "mean over time")):
        window.session.set_property(item, name, value)
    panel.grab()
    assert "u* = " in window.properties.info.text()
    window.session.set_property(item, "measured", "gone.txt")
    assert "gone.txt" in window.properties.info.text()
    window.session.set_visible(item, False)
    panel.grab()
    assert panel.boxes == [] and panel.row_ids == []


def test_the_rows_that_go_with_what_is_chosen(window):
    item = window.session.add_vertical_profiles([(2.0, 1.0)])
    window.scene_tree.select(item)
    props = window.properties

    def there(key):
        return props._form.isRowVisible(props._rows[key])

    assert not there("start") and not there("fit_to") and there("size")
    window.session.set_property(item, "band", True)
    window.session.set_property(item, "log_law", True)
    window.session.set_property(item, "profile_3d", False)
    assert there("start") and there("end") and there("fit_to") and not there("size")
    texts = {b.text() for b in props.findChildren(QPushButton)}
    assert {"Edit…", "Update", "Save table…", "Delete…"} <= texts


def test_edited_and_deleted(window, qtbot, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    item = window.session.add_vertical_profiles([(2.0, 1.0)])
    window.edit_sampling(item)
    dialog = window.sampling_dialog
    assert "pressure" in dialog.boxes and dialog.boxes["pressure"].isChecked()
    dialog.table.item(0, 0).setText("4")
    dialog.accept()
    found = window.session.data.vertical_set
    qtbot.waitUntil(lambda: found(item).points[0][0] == 4)
    file = window.session.sampling_file(item)
    monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_k: QMessageBox.Yes)
    window.delete_sampling(item)
    assert not file.exists() and not made(window)


def test_as_a_figure(window):
    assert "verticals" not in dict(available_contents(window.session, False))
    places = [(2.0, 1.0), (7.0, 3.0), (9.0, 2.0)]
    item = window.session.add_vertical_profiles(places, log_law=True, band=True)
    assert "verticals" in dict(available_contents(window.session, False))
    offered = available_contents(window.session, False)
    dialog = ExportFigureDialog(window, offered, "")
    settings = dialog.settings() | {"content": "verticals"}
    figure, _spec = make_figure(window, settings)
    axes = [ax for part in figure.subfigs for ax in part.axes]
    assert len(axes) == 3 and "P2" in axes[1].get_title(loc="left")
    heights = axes[0].lines[0].get_ydata()
    assert np.ptp(heights) == pytest.approx(1.2, abs=0.01)
    window.session.set_property(item, "together", True)
    figure, _spec = make_figure(window, settings)
    assert len(figure.subfigs[0].axes) == 1


def test_no_volume_no_profiles(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    win = MainWindow(Session(), settings=settings)
    win.ask_before_discard = False
    qtbot.addWidget(win)
    win.act_verticals.trigger()
    assert "No outputs of" in win.statusBar().currentMessage()
    assert win.verticals.grab()
