# Architect: Hans Bihs
"""New campaign (gui.campaign_dialog) and the campaigns of the Run page: parameters
chosen and typed, combinations, pasting, the check of each run, the runs made and
queued, the page showing one campaign."""

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog
from test_run_page import _wait, window  # noqa: F401 - the window with stand-in programs

from lagoonviz.core.scenarios import WaveFlume
from lagoonviz.gui.campaign_dialog import CampaignDialog, CombineDialog, GridDialog


@pytest.fixture
def flume(tmp_path):
    return WaveFlume().write(tmp_path / "cases" / "flume")


@pytest.fixture
def dialog(qtbot, flume):
    dialog = CampaignDialog([flume], cores=4)
    dialog.confirm = lambda: True
    qtbot.addWidget(dialog)
    dialog.show()
    return dialog


def _check(dialog, row):
    return dialog.table.item(row, dialog.table.columnCount() - 1).text()


def test_from_parameters_to_runs(dialog, qtbot, flume):
    assert dialog.name.text() == "flume_campaign" and not dialog.ok.isEnabled()
    assert "Choose what varies" in dialog.said.text()
    # one chosen from the list, one typed
    index = next(
        i for i in range(dialog.choice.count()) if "Wave height" in dialog.choice.itemText(i)
    )
    dialog.choice.setCurrentIndex(index)
    dialog.add_button.click()
    qtbot.keyClicks(dialog.choice.lineEdit(), "N 47")
    qtbot.keyClick(dialog.choice.lineEdit(), Qt.Key_Return)
    assert dialog.isVisible()  # (Return adds the parameter, it does not close the dialog)
    assert [c.symbol for c in dialog.campaign.columns] == ["H", "N47_"]
    assert dialog.table.rowCount() == 1  # the case as it is
    combine = CombineDialog(dialog.campaign, dialog)
    height, courant = combine.edits.values()
    height.setText("0.05, 0.1, 0.9")
    courant.setText("0.3, x")
    assert "not a number" in combine.count.text()
    courant.setText("0.3 to 0.4 step 0.1")
    assert "3 × 2" in combine.count.text() and "6 runs" in combine.count.text()
    dialog.combine(combine.values())
    dialog.wait()
    assert dialog.table.item(0, 0).text() == "001_H0.05_N47_0.3"
    assert "2,800 cells" in _check(dialog, 0) and "good" in _check(dialog, 0)
    assert "good" not in _check(dialog, 4)  # 0.9 m in 1 m of water
    # a cell typed wrong, and right again
    dialog.table.item(0, 1).setText("high")
    assert "not a number" in _check(dialog, 0) and not dialog.ok.isEnabled()
    dialog.table.item(0, 1).setText("0.06")
    dialog.table.setCurrentCell(5, 1)
    dialog.delete_rows()
    dialog.table.setCurrentCell(4, 1)
    dialog.delete_rows()
    dialog.wait()
    assert len(dialog.campaign.rows) == 4 and dialog.ok.isEnabled()
    assert "4 runs" in dialog.said.text() and "on 4 cores" in dialog.said.text()
    dialog.remove_parameter(1)  # now two pairs are the same run
    assert "cannot run" in dialog.said.text() and not dialog.ok.isEnabled()


def test_a_table_from_excel(dialog):
    dialog.take_text("Wave height\tWave period\n0,05\t1,5\n0,1\t2\n")
    assert dialog.campaign.rows == [["0,05", "1,5"], ["0,1", "2"]]
    dialog.wait()
    assert dialog.ok.isEnabled()
    dialog.table.setCurrentCell(1, 2)  # over the cells from here on
    dialog.take_text("2.5\n3\n")
    assert [r[1] for r in dialog.campaign.rows] == ["1,5", "2.5", "3"]
    dialog.take_text("Wave height\tColour\n1\t2\n")
    assert "Colour" in dialog.said.text() and not dialog.ok.isEnabled()


def test_a_campaign_runs(window, qtbot, flume, monkeypatch):  # noqa: F811
    window.set_mode("run")
    page = window.run_page
    page.open_cases = lambda: [str(flume)]

    def fill(dialog):
        dialog.campaign.name = "heights"
        dialog.campaign.add_column("Wave height")
        dialog.combine({"H": "0.04, 0.06, 0.08"})
        dialog.wait()
        assert dialog.ok.isEnabled()
        return QDialog.Accepted

    monkeypatch.setattr(CampaignDialog, "exec", fill)
    single = page.add(flume)
    page.campaign_button.click()
    folder = str((flume.parent / "heights").resolve())
    qtbot.waitUntil(lambda: page.campaign == folder, timeout=10000)
    page.wait()
    assert not page.sets_box.isHidden() and "heights" in page.queue_title.text()
    # only the campaign's runs are shown
    qtbot.waitUntil(lambda: len(page._cards) == 4, timeout=5000)
    assert page._cards[single.id].isHidden()
    assert _wait(qtbot, page, lambda: all(j.state == "done" for j in page.queue.jobs))
    page.refresh()
    assert "3 of 3 done" in page._campaign_cards[folder].note.text()
    assert page.lanes["Done"].heading.text().endswith("· 3")
    page.all_button.click()
    assert page.lanes["Done"].heading.text().endswith("· 4")
    assert not page._cards[single.id].isHidden()
    page._campaign_clicked(folder)
    actions = {a.text(): a for a in page.campaign_menu(folder).actions()}
    assert not actions["Run again what needs a look"].isEnabled()
    actions["Take the campaign out of the queue"].trigger()
    page.wait()
    assert [j.id for j in page.queue.jobs] == [single.id]
    assert page.campaign == "" and not page._campaign_cards
    assert (flume.parent / "heights" / "001_H0.04" / "ctrl.txt").is_file()  # the files stay


def test_from_ready_to_run(window, qtbot, tmp_path, monkeypatch):  # noqa: F811
    """Campaign… in Ready to run?: this case first, its edits saved."""
    window.create_scenario_case(WaveFlume(), tmp_path / "mine")
    seen = []
    monkeypatch.setattr(
        CampaignDialog, "exec", lambda d: seen.append(str(d.campaign.case)) or QDialog.Rejected
    )
    ready = window.setup_panel.ready_tab
    ready.refresh()
    ready.campaign_button.click()
    assert window.run_mode and seen == [str((tmp_path / "mine").resolve())]


def test_the_table_is_not_lost_by_a_key(dialog, qtbot):
    dialog.campaign.add_column("Wave height")
    dialog.campaign.add_column("M 10")
    dialog.combine({"H": "0.05, 0.1", "M 10": "4, 5"})
    dialog.table.setCurrentCell(1, 1)
    qtbot.keyClick(dialog.table, Qt.Key_Backspace)  # the cell, not the run
    assert dialog.campaign.rows[1] == ["", "5"] and len(dialog.campaign.rows) == 4
    dialog.table.item(1, 1).setText("0.05")
    dialog.wait()
    assert "5 processes" in _check(dialog, 1) and not dialog.ok.isEnabled()  # of 4 cores
    asked = []
    dialog.confirm = lambda: asked.append(1) or False
    qtbot.keyClick(dialog, Qt.Key_Escape)
    assert asked and dialog.isVisible()


def test_elsewhere(dialog, tmp_path):
    (tmp_path / "big disk").mkdir()
    dialog.set_parent_folder(tmp_path / "big disk")
    assert "big disk" in dialog.where.text()
    assert dialog.campaign.folder == tmp_path / "big disk" / "flume_campaign"


def test_pause_add_and_open(window, qtbot, flume, monkeypatch):  # noqa: F811
    from lagoonviz.core.campaigns import Campaign

    window.set_mode("run")
    page = window.run_page
    page.ask = lambda text, button: True
    campaign = Campaign(flume, "heights")
    campaign.add_column("Wave height")
    campaign.combine({"H": "0.04, 0.06"})
    page.queue.pause(True)
    page.create_campaign(campaign)
    folder = str((flume.parent / "heights").resolve())
    qtbot.waitUntil(lambda: page.campaign == folder, timeout=10000)
    card = page._campaign_cards[folder]
    assert card.pause.text() == "Pause"
    card.pause.click()
    page.wait()
    assert (
        folder in page.queue.held and card.pause.text() == "Go on" and "paused" in card.note.text()
    )
    page.queue.pause(False)
    page.step()
    page.wait()
    assert not page.queue.busy_cores()

    def more(dialog):
        assert dialog.windowTitle() == "Add runs to heights" and not dialog.ok.isEnabled()
        assert not dialog.table.item(0, 1).flags() & Qt.ItemIsEditable
        dialog.table.setCurrentCell(0, 1)
        dialog.delete_rows()
        dialog.clear_cells()
        dialog.take_text("0.08\n0.09\n")
        dialog.wait()
        assert [r[0] for r in dialog.campaign.rows] == ["0.04", "0.06", "0.08", "0.09"]
        assert "2 new runs" in dialog.said.text() and dialog.ok.isEnabled()
        return QDialog.Accepted

    monkeypatch.setattr(CampaignDialog, "exec", more)
    {a.text(): a for a in page.campaign_menu(folder).actions()}["Add runs…"].trigger()
    qtbot.waitUntil(lambda: len(page.queue.jobs) == 4, timeout=10000)
    page.wait()
    card.pause.click()
    assert _wait(qtbot, page, lambda: all(j.state == "done" for j in page.queue.jobs))
    assert card.pause.isHidden() and "4 of 4 done" in card.note.text()
    actions = {a.text(): a for a in page.campaign_menu(folder).actions()}
    actions["Take the campaign out of the queue"].trigger()
    page.wait()
    assert not page.queue.jobs
    page.open_campaign(folder)
    page.wait()
    assert [j.state for j in page.queue.jobs] == ["done"] * 4 and page.campaign == folder


def test_a_grid_study(window, qtbot, flume, monkeypatch):  # noqa: F811
    """Ready to run? › Grid study…: three grids in the table; its results say the order."""
    seen = {}

    def look(dialog):
        seen["columns"] = [c.symbol for c in dialog.campaign.columns]
        seen["name"] = dialog.name.text()
        small = GridDialog(dialog.campaign, dialog)
        small.grids.setValue(4)
        seen["said"], values = small.said.text(), small.values()
        dialog.grid_study(*values)
        seen["rows"] = len(dialog.campaign.rows)
        return dialog.DialogCode.Accepted

    monkeypatch.setattr(CampaignDialog, "exec", look)
    window.new_grid_study(flume)
    assert seen["columns"] == ["dx"] and seen["name"].endswith("_grids") and seen["rows"] == 4
    assert "times the work" in seen["said"]
    page = window.run_page
    qtbot.waitUntil(lambda: bool(page.campaign), timeout=10000)
    page.wait()
    assert sum(bool(j.campaign) for j in page.queue.jobs) == 4
    page.results_button.click()
    view = page.results_view
    view.wait()
    view.results.formulas["y"] = "1 + dx ** 2"
    view.results.plot = {"x": "dx", "y": "y", "by": ""}
    view.fill()
    assert view.plot.groups[0].fit.order == pytest.approx(2.0, abs=0.01)
    assert not view.study.isHidden() and "observed order 2" in view.study.text()
    view.plot.repaint()
    view.save_figure(flume.parent / "grids.pdf")
    assert (flume.parent / "grids.pdf").stat().st_size > 1000


def test_a_goal_instead_of_a_table(window, qtbot, tmp_path, monkeypatch):  # noqa: F811
    """Goal…: the first runs in the table, the goal in the campaign's folder, said in its
    results; another table is no goal any more."""
    from lagoonviz.core.goal import GOAL, Goal
    from lagoonviz.core.scenarios import WavesOnBreakwater
    from lagoonviz.gui.goal_dialog import GoalDialog

    case = WavesOnBreakwater().write(tmp_path / "mound")

    def choose(dialog):
        dialog.parameter.setCurrentIndex(dialog.parameter.findText("Crest above the water [m]"))
        assert dialog.low.value() == pytest.approx(0.075)
        dialog.low.setValue(-0.05)
        dialog.target.setValue(0.1)
        assert dialog.buttons.button(dialog.buttons.StandardButton.Ok).isEnabled()
        assert "starts with 3 runs" in dialog.said.text()
        dialog.high.setValue(-1.0)
        assert not dialog.buttons.button(dialog.buttons.StandardButton.Ok).isEnabled()
        dialog.high.setValue(0.3)
        return QDialog.Accepted

    monkeypatch.setattr(GoalDialog, "exec", choose)
    seen = {}

    def fill(dialog):
        dialog.goal_button.click()
        assert dialog.goal is not None and len(dialog.campaign.rows) == 3
        rows = [list(r) for r in dialog.campaign.rows]
        dialog.add_row()
        assert dialog.goal is None  # a table of one's own
        dialog.goal_button.click()
        assert dialog.campaign.rows == rows
        seen["name"] = dialog.name.text()
        return QDialog.Accepted

    monkeypatch.setattr(CampaignDialog, "exec", fill)
    page = window.run_page
    window.set_mode("run")
    page.queue.paused = True
    page.new_campaign(case)
    qtbot.waitUntil(lambda: bool(page.campaign), timeout=10000)
    page.wait()
    folder = tmp_path / seen["name"]
    assert seen["name"] == "mound_goal" and (folder / GOAL).is_file()
    assert Goal.load(folder).symbol == "Kt"
    page.results_button.click()
    view = page.results_view
    view.wait()
    assert not view.goal.isHidden()
    assert view.goal.text().startswith("The lowest crest above the water between -0.05 and 0.3 m")
    assert "Looking, 3 runs so far" in view.goal.text()


def test_a_campaign_another_program_holds(window, qtbot, flume):  # noqa: F811
    """Its card says who holds it, and Go on is left to that program."""
    from lagoonviz.core.campaigns import Campaign

    window.set_mode("run")
    page = window.run_page
    campaign = Campaign(flume, "heights")
    campaign.add_column("Wave height")
    campaign.combine({"H": "0.04, 0.06"})
    folder = str(campaign.folder.resolve())
    with page.queue.together():
        page.queue.add_many(campaign.create(), folder)
        page.queue.hold_campaign(folder, "the set-up is not approved", by="Other")
    page.step()
    page.wait()
    card = page._campaign_cards[folder]
    assert "held by Other: the set-up is not approved" in card.note.text()
    assert card.pause.text() == "Go on" and not card.pause.isEnabled()
    assert "from there" in card.pause.toolTip()
    assert [j.state for j in page.queue.jobs] == ["waiting"] * 2
