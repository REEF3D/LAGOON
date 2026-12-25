# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Help › First run: from nothing to a figure with the strip's own button, and by hand; what
it says when REEF3D is missing or the run fails."""

import sys

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QToolButton
from reef3d_fixtures import make_run

from lagoonviz.core import Session
from lagoonviz.core.first_run import CHOICES, folder_for, missing_text
from lagoonviz.gui import first_run
from lagoonviz.gui.main_window import MainWindow

pytestmark = pytest.mark.skipif(sys.platform.startswith("win"), reason="shell scripts")


def _program(path, body):
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return str(path)


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("LAGOON_RUNS", str(tmp_path / "runs.json"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    made = make_run(tmp_path / "made", frames=4, series=True, print_interval=0.5)
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    grid = "mkdir -p DIVEMesh_Grid; touch DIVEMesh_Grid/grid-000001.dat\n"
    run = f"[ -f fail ] && exit 3\ncp -R {made}/REEF3D_* .\necho 'simtime: 1'; sleep 0.2\n"
    settings.setValue("divemesh/program", _program(tmp_path / "DiveMESH", grid))
    settings.setValue("run/reef3d", _program(tmp_path / "REEF3D", run))
    # (its own mpirun too: the computer's may refuse, e.g. as root)
    mpirun = 'while [ "$1" != -np ]; do [ $# = 0 ] && exit; shift; done; shift 2\nexec "$@"\n'
    settings.setValue("run/mpirun", _program(tmp_path / "mpirun", mpirun))
    win = MainWindow(Session(), settings=settings)
    win.ask_before_discard = False
    qtbot.addWidget(win)
    win.resize(1400, 900)
    win.show()
    return win


def until(qtbot, window, done, timeout=20000):
    def look():
        window.run_page.step()
        window.run_page.wait()
        window.run_page._stepped()
        if window.first_run is not None:
            window.first_run.look()
        return done()

    qtbot.waitUntil(look, timeout=timeout)


def kinds(window):
    return [i.kind for i in window.session.scene]


@pytest.mark.parametrize("which", range(len(CHOICES)))
def test_from_nothing_to_a_figure(window, qtbot, tmp_path, monkeypatch, which):
    window.act_first_run.trigger()
    strip = window.first_run
    strip.choices.setCurrentIndex(which)
    key = CHOICES[which].key
    assert strip.folder == tmp_path / "home" / "LAGOON" / key and not strip.folder.exists()
    strip.button.click()
    assert strip.step == first_run.SETUP and window.session.mode == "setup"
    assert (strip.folder / "ctrl.txt").is_file()
    strip.button.click()
    assert strip.step == first_run.RUN and window.run_mode and strip.isVisible()
    until(qtbot, window, lambda: strip.button.isEnabled())
    assert "is done" in strip.text.text()
    strip.button.click()
    assert strip.step == first_run.RESULTS and window.session.mode == "results"
    assert not window.run_mode and "free_surface" in kinds(window)
    water = next(i for i in window.session.scene if i.kind == "free_surface")
    assert water.properties["variable"] == CHOICES[which].colours
    strip.second.click()
    assert window.timeline.play_button.isChecked()
    strip.button.click()
    assert strip.step == first_run.FIGURE and not window.timeline.play_button.isChecked()
    assert not window.docks["plots"].isHidden() and window.plots.shown_rows()
    monkeypatch.setattr(window, "export_figure", lambda: None)
    strip.button.click()
    assert strip.step == first_run.FIGURE  # (cancelled)
    monkeypatch.setattr(window, "export_figure", lambda: str(strip.folder / "figure.pdf"))
    strip.button.click()
    assert strip.step == first_run.DONE and f"~/LAGOON/{key}/figure.pdf" in strip.text.text()
    strip.button.click()
    assert window.first_run is None and "free_surface" in kinds(window)


def test_without_reef3d_it_says_what_is_needed(window, monkeypatch):
    window.run_page.queue.programs.reef3d = None
    window.act_first_run.trigger()
    strip = window.first_run
    strip.button.click()
    assert "REEF3D was not found" in strip.text.text() and strip.button.text() == "Say where…"
    asked = []
    monkeypatch.setattr(window.run_page, "programs_dialog", lambda: asked.append(1))
    strip.button.click()
    assert asked and strip.step == first_run.SETUP
    assert "REEF3D and DIVEMesh were not found" in missing_text(["REEF3D", "DIVEMesh"])


def test_a_run_that_fails_and_is_run_again(window, qtbot):
    window.act_first_run.trigger()
    strip = window.first_run
    strip.button.click()
    (strip.folder / "fail").touch()
    strip.button.click()
    until(qtbot, window, lambda: strip.button.text() == "Run again")
    assert "did not get through" in strip.text.text()
    (strip.folder / "fail").unlink()
    strip.button.click()
    until(qtbot, window, lambda: "is done" in strip.text.text())


def test_done_by_hand_it_follows(window, qtbot):
    window.act_first_run.trigger()
    strip = window.first_run
    strip.button.click()
    window.run_case(strip.folder)  # Ready to run? › Run REEF3D
    strip.look()
    assert strip.step == first_run.RUN
    until(qtbot, window, lambda: strip.button.isEnabled())
    window.new_session()
    strip.look()
    assert strip.step == first_run.CHOOSE


def test_offered_once_and_closed(window, qtbot, tmp_path):
    assert window.offer_first_run()
    assert window.first_run is not None and window.start_first_run() is window.first_run
    window.toggle_full_screen(True)
    assert not window.first_run.isVisible()
    window.toggle_full_screen(False)
    assert window.first_run.isVisible()
    window.first_run.findChild(QToolButton, "firstRunClose").click()
    assert window.first_run is None and not window.offer_first_run()


def test_a_folder_that_is_free(tmp_path):
    assert folder_for("dam_break", tmp_path).name == "dam_break"
    (tmp_path / "dam_break").mkdir()
    assert folder_for("dam_break", tmp_path).name == "dam_break_2"
