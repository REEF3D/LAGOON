# Architect: Hans Bihs
"""The Run mode: the queue of runs on this Mac as a page; a case added from Ready to
run?, its card through the columns, the selected run's progress and output, Stop;
the panels back as they were when the mode is left."""

import sys
import time

import pytest
from PySide6.QtCore import QSettings

from lagoonviz.core import Session
from lagoonviz.core.scenarios import WaveFlume
from lagoonviz.gui.main_window import MainWindow

pytestmark = pytest.mark.skipif(sys.platform.startswith("win"), reason="shell scripts")


def _program(path, body):
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return path


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("LAGOON_RUNS", str(tmp_path / "runs.json"))
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    settings.setValue(
        "divemesh/program",
        str(
            _program(
                bin_ / "DiveMESH", "mkdir -p DIVEMesh_Grid; touch DIVEMesh_Grid/grid-000001.dat\n"
            )
        ),
    )
    settings.setValue(
        "run/reef3d",
        str(
            _program(
                bin_ / "REEF3D",
                "i=1; while [ $i -le ${STEPS:-3} ]; do echo '------'; echo $i; "
                'echo "simtime: $i"; sleep ${PAUSE:-0.05}; i=$((i+1)); done\n',
            )
        ),
    )
    settings.setValue("run/mpirun", str(_program(bin_ / "mpirun", 'shift 2\nexec "$@"\n')))
    win = MainWindow(Session(), settings=settings)
    win.ask_before_discard = False
    qtbot.addWidget(win)
    win.resize(1400, 900)
    win.show()
    return win


def _wait(qtbot, page, done, timeout=15.0):
    start = time.time()
    while time.time() - start < timeout and not done():
        page.step()
        qtbot.wait(50)
    return done()


def test_run_from_ready_to_run(window, qtbot, tmp_path):
    case = window.create_scenario_case(WaveFlume(), tmp_path / "flume")
    assert case
    ready = window.setup_panel.ready_tab
    ready.refresh()
    assert ready.run_button.isEnabled()
    ready.run_button.click()
    page = window.run_page
    assert window.run_mode and window.act_mode_run.isChecked()
    assert all(dock.isHidden() for dock in window.docks.values())
    job = page.queue.jobs[0]
    assert page.selected == job.id and job.name == "flume"
    assert _wait(qtbot, page, lambda: job.state == "done"), job.message
    card = page._cards[job.id]
    assert card.parent() is page.lanes["Done"].holder
    assert page.lanes["Done"].heading.text().endswith("· 1")
    assert "Finished" in page.detail_progress.text()
    assert "simtime: 3" in page.log.toPlainText()
    # back to the set-up: the panels as they were
    window.set_mode("setup")
    assert not window.run_mode and not window.docks["setup"].isHidden()


def test_stop_and_open(window, qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("STEPS", "500")
    folder = WaveFlume().write(tmp_path / "long")
    window.set_mode("run")
    page = window.run_page
    job = page.add(folder)
    assert job is not None and job.state == "running"
    assert page.add(folder) is job  # not twice
    assert _wait(qtbot, page, lambda: "t 1" in page._cards[job.id].note.text())
    assert page._cards[job.id].parent() is page.lanes["Running"].holder
    assert page.stop_button.isEnabled()
    page.stop_button.click()
    assert job.state == "stopped"
    page.refresh()
    assert page._cards[job.id].parent() is page.lanes["Needs a look"].holder
    page.open_button.click()  # the case opened (here in the set-up: the stand-in
    assert not window.run_mode  # REEF3D writes no results)
    assert any(i.kind == "case" for i in window.session.scene)
    window.set_mode("run")
    page.remove_button.click()
    assert page.queue.jobs == [] and not page._cards
