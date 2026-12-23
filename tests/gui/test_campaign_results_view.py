# Architect: Hans Bihs
"""A campaign's Results on the Run page (gui.campaign_results): the table and the plot,
numbers and formulas added and removed, the run chosen in either, runs that finish."""

import math

import pytest
from campaign_fixtures import write_run
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QDialog
from test_run_page import window  # noqa: F401 - the window with stand-in programs

from lagoonviz.core.campaigns import Campaign
from lagoonviz.core.scenarios import WaveFlume
from lagoonviz.gui.campaign_results import FormulaDialog, NumberDialog, _axis


@pytest.fixture
def page(window, tmp_path, qtbot):  # noqa: F811
    campaign = Campaign(WaveFlume().write(tmp_path / "flume"), "waves")
    campaign.add_column("Wave height")
    campaign.add_column("Wave period")
    campaign.combine({"H": "0.05, 0.1", "T": "1.6, 2"})
    runs = campaign.create()
    for run, (height, period) in list(zip(runs, campaign.rows, strict=True))[:3]:
        write_run(run, float(height), float(period))
    window.set_mode("run")
    page = window.run_page
    page.open_campaign(campaign.folder)
    page.wait()
    assert not page.results_button.isHidden() and not page.results_shown
    page.results_button.click()
    page.results_view.wait()
    return page


def _shown(view, row, symbol):
    column = [c.symbol for c in view.columns].index(symbol) + 1
    return view.table.item(row, column).text()


def test_table_and_plot(page, qtbot):
    view = page.results_view
    assert page.results_shown and page.results_button.isChecked()
    assert view.table.rowCount() == 4 and "3 of 4 runs finished" in view.said.text()
    assert float(_shown(view, 2, "Fx_peak")) == pytest.approx(105, rel=0.01)
    assert _shown(view, 3, "Fx_peak") == "–"  # not finished
    # the plot: chosen from a column's menu, the run of a point
    column = [c.symbol for c in view.columns].index("Fx_peak") + 1
    {a.text(): a for a in view.header_menu(column).actions()}["Plot it (up)"].trigger()
    assert [g.label for g in view.plot.groups] == ["T = 1.6 s", "T = 2 s"]
    view.plot.repaint()
    at, row, _k, _n = next(p for p in view.plot._at if p[1] == 2)
    qtbot.mouseClick(view.plot, Qt.LeftButton, pos=QPointF(at).toPoint())
    assert row == 2 and page.queue.get(page.selected).name.startswith("003_")
    assert view.table.selectedItems()[0].text().startswith("003_")
    # sorted by a number: the row chosen is still the right run
    view.table.sortByColumn(column, Qt.DescendingOrder)
    view.table.selectRow(0)
    assert page.queue.get(page.selected).name.startswith("003_")
    view.copy()
    assert QGuiApplication.clipboard().text().splitlines()[0].startswith("run\tH [m]\tT [s]")


def test_numbers_and_formulas(page, qtbot, monkeypatch):
    view = page.results_view

    def choose(dialog):
        names = [dialog.source.itemData(k) for k in range(dialog.source.count())]
        assert {"Wave gauges", "Force box 1", "reflection", "run"} <= set(names)
        dialog.source.setCurrentIndex(names.index("reflection"))
        dialog.gauges.setText("P1, P2")
        return QDialog.Accepted

    monkeypatch.setattr(NumberDialog, "exec", choose)
    view.add_button.click()
    view.wait()
    assert float(_shown(view, 0, "Kr_P1P2")) == pytest.approx(0.25, abs=0.01)
    formula = FormulaDialog(view.results, parent=view)
    formula.name.setText("Cf")
    formula.text.setText("Fx_peak / nothing")
    formula.accept()
    assert "nothing" in formula.said.text() and formula.result() != QDialog.Accepted
    formula.text.setText("Fx_peak / H")
    formula.accept()
    assert formula.result() == QDialog.Accepted
    view.fill()
    assert float(_shown(view, 0, "Cf")) == pytest.approx(1100, rel=0.01)
    view.remove_column("Kr_P1P2")
    view.remove_column("Cf")
    assert not {"Kr_P1P2", "Cf"} & {c.symbol for c in view.columns}
    # over another part of the runs: worked out again
    view.window_box.setCurrentIndex(view.window_box.findData("last"))
    view.window_value.setValue(0.2)
    view.wait()
    assert view.window_value.suffix() == " s"
    assert math.isnan(next(c for c in view.columns if c.symbol == "H_P1").values[0])
    assert "H_P1" in view.said.text()  # and why


def test_a_run_that_finishes_comes_in(page, qtbot):
    view = page.results_view
    run = view.results.runs[3]
    page.queue.release_campaign(page.campaign)
    page.step()  # the stand-in REEF3D runs it, and writes nothing
    qtbot.waitUntil(lambda: view.results.states()[3] == "done", timeout=15000)
    write_run(run, 0.1, 2.0)
    qtbot.waitUntil(lambda: "4 of 4" in view.said.text(), timeout=15000)
    page.runs_button.click()
    assert not page.results_shown
    page.results_button.click()
    view.wait()
    assert float(_shown(view, 3, "Fx_peak")) == pytest.approx(105, rel=0.01)
    page.all_button.click()  # all runs: no one campaign's results
    assert not page.results_shown and page.results_button.isHidden()


@pytest.mark.parametrize(
    "low, high", [(0, 1), (0.99, 1.01), (5, 5), (0, 0), (-3e-9, 2e-9), (1e6, 1.0001e6)]
)
def test_round_axes(low, high):
    ticks, start, end = _axis(low, high)
    assert start < low <= high < end and 2 <= len(ticks) <= 7
    assert all(start <= t <= end for t in ticks)


def test_reflection_of_regular_waves_in_the_wave_analysis(page, qtbot):
    """View → Wave analysis: spectra of a few regular waves say why there is no Kr; at
    their period there is one."""
    from lagoonviz.gui.wave_analysis import WaveAnalysisDialog

    window = page.window()  # noqa: F811
    window.open_case(page.results_view.results.runs[0])
    dialog = WaveAnalysisDialog(window.session)
    qtbot.addWidget(dialog)
    dialog.tabs.setCurrentIndex(1)
    for k, name in enumerate(("P1", "P2", "P3")):
        box = dialog.gauge_boxes[k]
        box.setCurrentIndex(next(i for i in range(box.count()) if name in box.itemText(i)))
    for box, x in zip(dialog.position_boxes, (7.3, 15.6, 24.0), strict=True):
        box.setValue(x)
    dialog.depth.setValue(1.0)
    dialog.start.setValue(24.0)
    dialog.compute()
    assert "too short" in dialog.message.text() and not dialog.reflection_result.text()
    dialog.regular.setValue(1.6)
    dialog.compute()
    assert "= 0.25" in dialog.reflection_result.text() and not dialog.message.text()
