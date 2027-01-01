# Architect: Hans Bihs
"""The Run mode: the queue of runs on this Mac as a page; a case added from Ready to
run?, its card through the columns, the selected run's progress and output, Stop;
the panels back as they were when the mode is left."""

import sys
import time

import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QLabel, QTabBar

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
    settings.setValue(
        "run/mpirun",
        str(
            _program(
                bin_ / "mpirun",
                'while [ "$1" != -np ]; do [ $# = 0 ] && exit; shift; done; shift 2\nexec "$@"\n',
            )
        ),
    )
    win = MainWindow(Session(), settings=settings)
    win.ask_before_discard = False
    qtbot.addWidget(win)
    win.resize(1400, 900)
    win.show()
    return win


def _wait(qtbot, page, done, timeout=15.0):
    start = time.time()
    seen = done()
    while not seen and time.time() - start < timeout:
        page.step()
        page.wait()
        qtbot.wait(50)
        seen = done()
    page.refresh()  # (the state changes in the queue's thread, the card follows)
    return seen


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
    page.wait()
    assert job is not None and job.state == "running"
    assert page.add(folder) is job  # not twice
    assert _wait(qtbot, page, lambda: "t 1" in page._cards[job.id].note.text())
    assert page._cards[job.id].parent() is page.lanes["Running"].holder
    assert page.stop_button.isEnabled()
    assert not page.remove_button.isEnabled()  # stopped first
    page.stop_button.click()
    assert _wait(qtbot, page, lambda: job.state == "stopped")
    page.refresh()
    assert page._cards[job.id].parent() is page.lanes["Needs a look"].holder
    page.open_button.click()  # the case opened (here in the set-up: the stand-in
    assert not window.run_mode  # REEF3D writes no results)
    assert any(i.kind == "case" for i in window.session.scene)
    window.set_mode("run")
    page.remove_button.click()
    assert page.queue.jobs == [] and not page._cards


def test_order_limits_and_questions(window, qtbot, tmp_path):
    window.set_mode("run")
    page = window.run_page
    page.pause_button.click()
    jobs = [page.add(WaveFlume().write(tmp_path / n)) for n in "abc"]
    page.wait()
    lane = page.lanes["Waiting"]
    order = lambda: [j.name for j in page.queue.in_column("Waiting")]  # noqa: E731
    assert order() == ["a", "b", "c"] and page.queue.paused
    # c dragged above a; from its menu down again
    assert lane.place_at(0) == 0 and lane.place_at(10_000) == 3
    lane.dropped.emit(jobs[2].id, 0)
    assert order() == ["c", "a", "b"]
    lane.dropped.emit(jobs[2].id, 2)  # between a and b
    assert order() == ["a", "c", "b"]
    menu = {a.text(): a for a in page.card_menu(jobs[1].id).actions()}
    assert menu["Run next"].isEnabled() and not menu["Move down"].isEnabled()
    menu["Run next"].trigger()
    assert order() == ["b", "a", "c"]
    # the cores the runs may take
    page.machine_card.limit.setValue(1)
    page.wait()
    assert page.queue.cores == 1
    # a program that is not there: said, the runs wait
    programs = page.queue.programs
    page.queue.programs = type(programs)()
    page.pause_button.click()
    page.wait()
    assert "REEF3D" in page.notice.text() and not page.notice.isHidden()
    page.queue.programs = programs
    assert _wait(qtbot, page, lambda: len(page.queue.in_column("Done")) == 3)
    assert page.notice.isHidden()
    # running again writes over the results: asked first
    asked = []
    page.ask = lambda text, button: asked.append(text) or False
    page.select(jobs[0].id)
    page.retry_button.click()
    assert asked and jobs[0].state == "done"
    page.clear_button.click()
    page.wait()
    assert page.queue.jobs == [] and not page._cards


def test_the_output_keeps_its_place(window, qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("STEPS", "2000")
    monkeypatch.setenv("PAUSE", "0.01")
    window.set_mode("run")
    page = window.run_page
    job = page.add(WaveFlume().write(tmp_path / "long"))
    bar = page.log.verticalScrollBar()
    assert _wait(qtbot, page, lambda: bar.maximum() > 20)
    assert bar.value() == bar.maximum()
    bar.setValue(3)
    before = page.log.toPlainText()
    qtbot.wait(300)
    page.refresh()
    assert bar.value() == 3 and page.log.toPlainText() == before
    bar.setValue(bar.maximum())
    page.refresh()
    assert page.log.toPlainText() != before
    page._act("stop")
    assert _wait(qtbot, page, lambda: job.state == "stopped")


def test_no_tabs_of_hidden_panels(window, qtbot):
    """The tabs of the hidden bottom panels do not lie across the Run mode's page, and
    are back with the panels."""

    def tabs():
        qtbot.wait(50)
        bars = window.findChildren(QTabBar, options=Qt.FindDirectChildrenOnly)
        return [b.tabText(i) for b in bars if b.isVisible() for i in range(b.count())]

    window.set_mode("run")
    assert tabs() == []
    window.set_mode("results")
    assert "Plots" not in tabs()
    window.docks["plots"].show()
    window.docks["profiles"].show()
    assert {"Plots", "Free surface lines"} <= set(tabs())
    window.set_mode("run")
    assert tabs() == []
    window.set_mode("results")
    assert {"Plots", "Free surface lines"} <= set(tabs())


def test_post_processing_and_the_results(window, qtbot, tmp_path, monkeypatch):
    """Results of runs made elsewhere added by their folder, post-processed, their
    numbers in the table and beside the run; the table saved."""
    from nwt_fixtures import regular_tank
    from PySide6.QtWidgets import QDialog

    from lagoonviz.gui.post_dialog import PostDialog

    window.set_mode("run")
    page = window.run_page
    assert page.tanks_button.isHidden()

    def fill(dialog):
        dialog.after.setChecked(True)
        dialog.pictures.setChecked(False)
        dialog.gauges.setText("P1, P2, P3, P4")
        return QDialog.Accepted

    monkeypatch.setattr(PostDialog, "exec", fill)
    assert page.post_dialog()
    assert page.queue.post_after and page.queue.recipe.times == []
    regular_tank(tmp_path / "campaign" / "a", kr=0.1)
    regular_tank(tmp_path / "campaign" / "b", kr=0.3)
    jobs = page.add_results(tmp_path / "campaign")
    assert [j.name for j in jobs] == ["a", "b"] and all(j.state == "done" for j in jobs)
    assert _wait(qtbot, page, lambda: all(j.post == "done" for j in jobs), 60.0)
    page.wait()
    table = page.tanks.table
    assert not page.tanks_button.isHidden() and table.rowCount() == 2
    page.tanks_button.click()
    assert page.tanks_shown and page.tanks_button.isChecked()
    headers = [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())]
    kr = [float(table.item(r, headers.index("Kr")).text()) for r in range(2)]
    assert kr == [pytest.approx(0.1, abs=0.01), pytest.approx(0.3, abs=0.01)]
    table.cellClicked.emit(1, 0)
    assert page.selected == jobs[1].id
    assert "Kr 0." in page.detail_post.text() and page.show_post_button.isEnabled()
    page.select(jobs[0].id)
    assert [i.row() for i in table.selectionModel().selectedRows()] == [0]
    page.select(jobs[1].id)
    menu = page.card_menu(jobs[1].id)
    assert {"Post-process", "Show figures"} <= {a.text() for a in menu.actions()}
    path = page.tanks.save(str(tmp_path / "nwt.csv"))
    assert len(open(path).read().splitlines()) == 3
    assert page.add_results(tmp_path / "campaign") == jobs  # not twice
    assert len(page.queue.jobs) == 2
    page.wait()
    page.remove_button.click()
    page.wait()
    assert table.rowCount() == 1 and page.tanks_shown
    page.queue.remove(page.queue.jobs[0])
    page.refresh()
    assert not page.tanks_shown and page.tanks_button.isHidden()
    # a folder without results
    (tmp_path / "new").mkdir()
    (tmp_path / "new" / "ctrl.txt").write_text("B 90 1\n")
    assert page.add_results(tmp_path / "new") == []


def test_the_post_processing_settings(qtbot, tmp_path):
    from lagoonviz.core.nwt import Recipe
    from lagoonviz.gui.post_dialog import PostDialog

    recipe = Recipe(times=[20, "10:12:1"], start=5.0, depth=0.6, view="2d-right", period=1.8)
    dialog = PostDialog(recipe, False)
    qtbot.addWidget(dialog)
    same = dialog.recipe()
    assert same.to_dict() == {**recipe.to_dict(), "times": ["20", "10:12:1"]}
    for field, text, said in (
        (dialog.times, "soon", "no number"),
        (dialog.times, "", "give a time"),
        (dialog.end, "2", "before its start"),
    ):
        before = field.text()
        field.setText(text)
        dialog._keep()
        assert said in dialog.error.text() and dialog.result() == 0
        field.setText(before)
    dialog._keep()
    assert dialog.result() == 1


def test_discharge_and_flood_of_a_series(window, qtbot, tmp_path, monkeypatch):
    """The lines of one run chosen for all in the settings; their table."""
    from flood_fixtures import rising
    from PySide6.QtWidgets import QDialog

    from lagoonviz.core import Session
    from lagoonviz.gui.post_dialog import PostDialog

    for name, top in (("a", 1.2), ("b", 1.4)):
        rising(tmp_path / "floods" / name, top, solver="SFLOW")
    session = Session()
    session.open_case(str(tmp_path / "floods" / "a"))
    session.add_discharge([(2, 2), (2, 0)], name="Weir")
    window.set_mode("run")
    page = window.run_page
    jobs = page.add_results(tmp_path / "floods")

    def fill(dialog):
        dialog.pictures.setChecked(False)
        texts = [dialog.lines_of.itemText(k) for k in range(dialog.lines_of.count())]
        assert texts[1] == "The 1 of a, for all" and len(texts) == 3  # (b has none)
        dialog.lines_of.setCurrentIndex(1)
        dialog.balance.setChecked(True)
        return QDialog.Accepted

    monkeypatch.setattr(PostDialog, "exec", fill)
    assert page.floods_button.isHidden() and page.post_dialog()
    assert [f["name"] for f in page.queue.recipe.flows] == ["Weir"]
    page._change(lambda: page.queue.post_process(*jobs))
    assert _wait(qtbot, page, lambda: all(j.post == "done" for j in jobs), 60.0)
    page.wait()
    assert not page.floods_button.isHidden() and page.tanks_button.isHidden()
    page.floods_button.click()
    table = page.floods.table
    assert page.floods_shown and table.rowCount() == 2
    heads = [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())]
    assert "Weir\nhighest discharge [m³/s]" in heads and "Domain\nunaccounted [m³]" in heads
    land = [float(table.item(r, heads.index("Flooded land [m²]")).text()) for r in range(2)]
    assert land == [pytest.approx(2.0, rel=0.08), pytest.approx(4.0, rel=0.05)]
    page.select(jobs[1].id)
    assert "m² of land flooded" in page.detail_post.text()
    path = page.floods.save(str(tmp_path / "floods.xlsx"))
    assert path and open(path, "rb").read(2) == b"PK"


def test_the_lines_of_another_case(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    from lagoonviz.core.nwt import Recipe
    from lagoonviz.gui.post_dialog import OTHER, PostDialog

    weir = {"kind": "discharge", "name": "Weir", "points": [[4.0, 4.0], [4.0, 0.0]]}
    recipe = Recipe(flows=[weir], gis=True, crs="EPSG:25832", cell=2.0, depths=[0.5, 1.0])
    dialog = PostDialog(recipe, False)
    qtbot.addWidget(dialog)
    assert dialog.recipe().to_dict() == {**recipe.to_dict(), "times": ["end"]}
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a, **_k: str(tmp_path))
    dialog.lines_of.setCurrentIndex(dialog.lines_of.findData(OTHER))
    dialog.lines_of.activated.emit(dialog.lines_of.currentIndex())
    assert "no discharge lines" in dialog.error.text() and dialog.recipe().flows == []
    dialog.crs.setText("UTM 32")
    dialog._keep()
    assert "EPSG:25832" in dialog.error.text() and dialog.result() == 0


def test_the_clock_and_going_on(window, qtbot, tmp_path, monkeypatch):
    """Schedule…, Not before…, End it once it has settled, Go on… (core: test_run_clock)."""
    from PySide6.QtCore import QTime
    from PySide6.QtWidgets import QDialog, QInputDialog

    from lagoonviz.gui.schedule_dialog import ScheduleDialog, WhenDialog, when_words

    window.set_mode("run")
    page = window.run_page
    page.queue.paused = True
    job = page.add(WaveFlume().write(tmp_path / "flume"))
    page.wait()

    def tonight(dialog):
        dialog.choice.later.setChecked(True)
        dialog.nightly.setChecked(True)
        dialog.first.setTime(QTime(21, 30))
        assert dialog.keep.isChecked()
        return QDialog.Accepted

    monkeypatch.setattr(ScheduleDialog, "exec", tonight)
    page.schedule_button.click()
    page.wait()
    assert page.queue.not_before > time.time() and page.queue.hours == [1290, 420]
    page.refresh()
    assert when_words(page.queue.opens()) in page.summary.text()
    page.queue.start_at(0)
    page.queue.only_between()
    actions = {a.text(): a for a in page.card_menu(job.id).actions()}
    actions["End it once it has settled"].trigger()
    page.wait()
    assert job.steady == 2.0
    monkeypatch.setattr(WhenDialog, "exec", lambda d: d.choice.later.setChecked(True) or 1)
    actions["Not before…"].trigger()
    page.wait()
    page.refresh()
    assert job.not_before > time.time() and "not before" in page._cards[job.id].note.text()
    # a run that has ended, with a checkpoint
    page.queue.postpone(job, 0)
    page.queue.pause(False)
    assert _wait(qtbot, page, lambda: job.state == "done")
    page.select(job.id)
    assert not page.go_on_button.isEnabled()
    (job.folder / "REEF3D_Checkpoint").mkdir()
    (job.folder / "REEF3D_Checkpoint" / "latest").write_text("3\n")
    page.refresh()
    assert page.go_on_button.isEnabled()
    monkeypatch.setattr(QInputDialog, "getDouble", lambda *a: (77.0, True))
    page.queue.pause(True)
    page.go_on_button.click()
    page.wait()
    assert job.state == "waiting" and "N 41 77" in (job.folder / "ctrl.txt").read_text()


def test_nothing_is_cut_off_on_a_laptop(window, qtbot):
    window.set_mode("run")
    window.resize(1280, 800)
    qtbot.wait(50)
    page = window.run_page
    buttons = [
        page.open_button, page.report_button, page.folder_button, page.stop_button,
        page.go_on_button, page.retry_button, page.post_button, page.show_post_button,
        page.remove_button, page.programs_button, page.open_campaign_button,
    ]  # fmt: skip
    for button in buttons:
        assert button.width() >= button.minimumSizeHint().width(), button.text()
    card = page.machine_card
    for label in card.findChildren(QLabel):
        if not label.wordWrap() and label.isVisible():
            assert label.width() >= label.minimumSizeHint().width(), label.text()


def test_which_reef3d_the_runs_take(window, tmp_path, monkeypatch):
    from lagoonviz.core import builds
    from lagoonviz.gui.run_page import SETTINGS, ProgramsDialog

    window.set_mode("run")
    page = window.run_page
    assert page.machine_card.program.text().startswith("REEF3D of ")
    newer = builds.Age(page.queue.programs.reef3d, 1e9, 2e9)
    page.machine_card.show_program(newer)
    assert "build it again" in page.machine_card.program.text()
    # what is found is not kept as a choice: a newer build would not be found then
    settings = page.settings
    settings.setValue(SETTINGS["reef3d"], "")
    monkeypatch.setenv("LAGOON_REEF3D", str(tmp_path / "bin" / "REEF3D"))
    dialog = ProgramsDialog(settings)
    assert dialog.edits["reef3d"].text() == str(tmp_path / "bin" / "REEF3D")
    dialog._keep()
    assert not settings.value(SETTINGS["reef3d"])
    dialog = ProgramsDialog(settings)
    dialog.edits["reef3d"].setText(str(tmp_path / "bin" / "DiveMESH"))
    dialog._keep()
    assert settings.value(SETTINGS["reef3d"]) == str(tmp_path / "bin" / "DiveMESH")


def test_a_set_another_program_made(window, tmp_path, monkeypatch, qtbot):
    """As the guide says it: a folder with campaign.json; the box is there only with a set."""
    import json

    window.set_mode("run")
    page = window.run_page
    page.queue.pause(True)
    assert page.sets_box.isHidden() and page.open_campaign_button.isVisible()
    folder = tmp_path / "set"
    for name in ("001", "002"):
        (folder / name).mkdir(parents=True)
        (folder / name / "ctrl.txt").write_text("A 10 5\nM 10 1\n")
    said = []
    monkeypatch.setattr("lagoonviz.gui.run_page.QMessageBox.warning", lambda *a: said.append(a[-1]))
    page.open_campaign(folder)
    assert "no set of runs" in said[0] and page.sets_box.isHidden()
    runs = [{"folder": "001", "values": []}, {"folder": "002", "values": []}]
    (folder / "campaign.json").write_text(json.dumps({"parameters": [], "runs": runs}))
    page.open_campaign(folder)
    assert [j.state for j in page.queue.jobs] == ["waiting"] * 2
    assert not page.sets_box.isHidden() and page.campaign == str(folder.resolve())
    for job in list(page.queue.jobs):
        page._change(lambda job=job: page.queue.remove(job))
    assert page.sets_box.isHidden()
