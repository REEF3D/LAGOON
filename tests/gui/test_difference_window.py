# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The difference of two runs in the window: chosen, shown, worked out, said in numbers."""

import numpy as np
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QFileDialog, QPushButton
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
    for name in ("before", "after"):
        win.session.open_case(str(make_run(tmp_path / name, frames=5, print_interval=0.5)))
    return win


def differences(window):
    return [i.id for i in window.session.scene if i.kind == "difference"]


def test_chosen_in_the_dialog_and_shown(window):
    window.add_actions["difference"].trigger()
    dialog = window.difference_dialog
    assert [box.currentText() for box in dialog.cases] == ["after", "before"]
    assert "5 outputs, 0–2 s" in dialog.note.text()
    dialog.findChild(QPushButton, "differenceSwap").click()
    assert [box.currentText() for box in dialog.cases] == ["before", "after"]
    dialog.cases[0].setCurrentIndex(dialog.cases[0].findText("after"))  # the same twice
    ok = dialog.buttons.button(dialog.buttons.StandardButton.Ok)
    assert not ok.isEnabled() and "same case" in dialog.note.text()
    dialog.cases[1].setCurrentIndex(dialog.cases[1].findText("before"))
    dialog.accept()
    (item,) = differences(window)
    assert window.scene_tree.selected_id() == item
    text = window.properties.info.text()
    assert "after minus before" in text and "level_diff: mean 0, rms 0" in text


def test_another_case_opened_from_the_dialog(window, tmp_path, monkeypatch):
    third = make_run(tmp_path / "third", frames=3, print_interval=0.5)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a, **_k: str(third))
    window.add_actions["difference"].trigger()
    dialog = window.difference_dialog
    dialog.cases[1].setCurrentIndex(dialog.cases[1].count() - 1)
    assert dialog.cases[1].currentText() == "third" and dialog.cases[0].currentText() == "after"
    dialog.reject()
    assert not differences(window)


def test_over_the_whole_run_in_a_thread(window, qtbot, tmp_path):
    window.add_actions["difference"].trigger()
    dialog = window.difference_dialog
    dialog.over.setCurrentIndex(1)
    assert dialog.form.isRowVisible(4)
    dialog.accept()
    qtbot.waitUntil(lambda: window.session.data.dataset(differences(window)[0]) is not None)
    (item,) = differences(window)
    data = window.session.data.dataset(item)
    qtbot.waitUntil(
        lambda: window.session.scene.get(item).properties["variable"] in data.components
    )
    panel = window.properties
    assert "Statistics of" in panel.info.text()
    window.session.set_property(item, "end", 1.0)  # other settings: to be worked out
    assert "Not worked out" in panel.info.text()
    panel.findChild(QPushButton, "sampling_compute").click()
    qtbot.waitUntil(lambda: window.session.data.dataset(item) is not None)
    window.save_difference(item, str(tmp_path / "numbers.csv"))
    qtbot.waitUntil(lambda: (tmp_path / "numbers.csv").exists())
    assert (tmp_path / "numbers.csv").read_text().startswith("time [s],mean")


def test_the_numbers_follow_the_time(window, qtbot):
    item = window.show_difference(reference_shift=0.5)
    first = window.properties.info.text()
    window.session.set_time(1.5)
    qtbot.waitUntil(lambda: window.properties.info.text() != first, timeout=3000)
    assert item in differences(window)


def test_gauges_in_both_runs(window, qtbot):
    session = window.session
    item = window.show_difference()
    window.viewport.probeOverTime.emit(item, (2.0, 1.0, 0.0))

    def placed():
        return [i.id for i in session.scene if i.kind == "series" and session.sampling_file(i.id)]

    qtbot.waitUntil(lambda: bool(placed()))
    gauges = placed()[0]
    assert session.data.compared_with(gauges) == "before"
    dashed = session.data.measured_traces(gauges)[0]
    assert dashed.values == pytest.approx(session.data.traces(gauges)[0].values)
    # in the dialog: the other run chosen before, and none any more
    window.edit_sampling(gauges)
    dialog = window.sampling_dialog
    assert dialog.other.currentText() == "before"
    dialog.other.setCurrentIndex(0)
    dialog.accept()
    qtbot.waitUntil(lambda: session.sampling_other(gauges) == "")
    assert not session.data.measured_traces(gauges)


def test_two_sections_in_one_panel(window, qtbot):
    from lagoonviz.gui.panels.profiles import ProfilesPanel

    session = window.session
    before, after = (i.id for i in session.scene if i.kind == "case")
    item = session.add_section([(0, 1), (5, 1)], case=after, also=before)
    panel = ProfilesPanel(window.bridge)
    qtbot.addWidget(panel)
    panel.resize(700, 200)
    with_both = panel.grab().toImage()
    window.scene_tree.select(item)
    box = window.properties.editors["against"]
    assert [box.itemText(k) for k in range(box.count())] == ["nothing", "before: Section 1"]
    box.setCurrentIndex(0)
    assert session.data.profile_lines(item)[0].theory is None
    assert panel.grab().toImage() != with_both
    assert np.isfinite(session.data.profile_lines(item)[0].eta).all()
