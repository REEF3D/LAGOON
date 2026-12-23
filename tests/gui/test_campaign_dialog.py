# Architect: Hans Bihs
"""New campaign (gui.campaign_dialog) and the campaigns of the Run page: parameters
chosen and typed, combinations, pasting, the check of each run, the runs made and
queued, the page showing one campaign."""

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog
from test_run_page import _wait, window  # noqa: F401 - the window with stand-in programs

from lagoonviz.core.scenarios import WaveFlume
from lagoonviz.gui.campaign_dialog import CampaignDialog, CombineDialog


@pytest.fixture
def flume(tmp_path):
    return WaveFlume().write(tmp_path / "cases" / "flume")


@pytest.fixture
def dialog(qtbot, flume):
    dialog = CampaignDialog([flume], cores=4)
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
    assert not page.campaigns_title.isHidden() and "heights" in page.queue_title.text()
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
