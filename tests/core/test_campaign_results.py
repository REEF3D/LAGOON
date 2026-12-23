# Architect: Hans Bihs
"""The results of a campaign (lagoonviz.core.campaign_results): numbers from known
series, the window, the reflection of regular waves, formulas, what is missing and why,
the plot's groups, the table out of LAGOON."""

import csv
import math

import numpy as np
import pytest
from campaign_fixtures import DEPTH, KR, surface, write_run

from lagoonviz.core.campaign_results import Number, Results, Window
from lagoonviz.core.campaigns import Campaign
from lagoonviz.core.scenarios import WaveFlume, wavelength
from lagoonviz.core.waves import reflection, regular_reflection


@pytest.fixture
def campaign(tmp_path):
    campaign = Campaign(WaveFlume().write(tmp_path / "flume"), "c")
    campaign.add_column("Wave height")
    campaign.add_column("Wave period")
    campaign.combine({"H": "0.05, 0.1", "T": "1.6, 2"})
    for run, (height, period) in zip(campaign.create(), campaign.rows, strict=True):
        write_run(run, float(height), float(period))
    return campaign


def _column(results, symbol):
    return next(c for c in results.columns() if c.symbol == symbol)


def test_the_numbers_of_known_waves(campaign):
    results = Results(campaign.folder)
    assert not results.chosen
    results.numbers = results.defaults()
    assert [n.symbol for n in results.numbers] == [
        *("H_P1", "H_P2", "H_P3", "Kr"),
        *("Fx_peak", "Fz_peak"),
    ]
    assert results.compute() == 4
    assert results.compute() == 0  # known already
    # (waves of linear theory's length, whatever their height: a real one is a bit longer)
    assert _column(results, "Kr").values == pytest.approx([KR] * 4, abs=0.01)
    fx = _column(results, "Fx_peak")
    assert fx.values == pytest.approx([55, 55, 105, 105], rel=0.01) and fx.unit == "N"
    # each gauge has the height of the incident and the reflected wave there
    k = 2 * math.pi / wavelength(2.0, DEPTH)
    expected = 0.1 * abs(1 + KR * np.exp(1j * (2 * k * 7.3 + 0.8)))
    assert _column(results, "H_P1").values[3] == pytest.approx(expected, rel=0.01)
    results.numbers = [
        Number("reflection", "", "incident"),
        Number("Wave gauges", "P2", "period"),
        Number("Wave gauges", "P2", "tp"),
        Number("Force box 1", "Fx", "mean"),
        Number("Force box 1", "Fx", "max"),
        Number("run", "", "simulated"),
        Number("run", "", "cells"),
    ]
    results.compute()
    values = [c.values[2] for c in results.columns()[2:]]
    assert values == pytest.approx([0.1, 1.6, 1.6, -5.0, 95.0, 39.98, 2800], rel=0.015)


def test_the_window(campaign):
    results = Results(campaign.folder)
    number = Number("Wave gauges", "P1", "max")
    results.numbers = [number]
    settled = results.compute() and _column(results, "P1_max").values[0]
    results.window = Window("all")
    results.compute()
    assert _column(results, "P1_max").values[0] == pytest.approx(settled, rel=0.01)
    results.window = Window("from", 1000.0)
    results.compute()
    column = _column(results, "P1_max")
    assert math.isnan(column.values[0]) and "before the window" in column.reasons[0]
    results.window = Window("last", 0.1)
    results.compute()
    assert min(_column(results, "P1_max").values[:2]) < 0.9 * settled


def test_a_window_changed_while_reading(campaign):
    """The numbers of the window before do not come in as the new one's."""
    results = Results(campaign.folder)
    results.numbers = [Number("Force box 1", "Fx", "mean")]
    results.window = Window("all")

    def change(_fraction, _run):
        results.window = Window("last", 0.4)

    results.compute(change)
    assert all(math.isnan(v) for v in _column(results, "Fx_mean").values)
    results.compute()
    assert abs(_column(results, "Fx_mean").values[0] + 5.0) > 1.0  # a part of a period
    results.window = Window("all")
    assert _column(results, "Fx_mean").values == pytest.approx([-5.0] * 4, abs=0.1)


def test_what_is_missing_and_why(campaign):
    results = Results(campaign.folder)
    first, second, third, _fourth = results.runs
    (first / "LAGOON_Run" / "exit").write_text("1 reef3d\n")  # failed
    (second / "LAGOON_Run" / "exit").unlink()  # going on
    (third / "REEF3D_NHFLOW_Force" / "REEF3D_NHFLOW_Force-1.dat").unlink()
    results.numbers = [Number("Force box 1", "Fx", "absmax"), Number("Force box 1", "Fq", "max")]
    results.compute()
    assert results.states() == ["failed", "", "done", "done"]
    force, wrong = results.columns()[2:]
    assert [math.isnan(v) for v in force.values] == [True, True, True, False]
    assert force.reasons == {0: "not finished", 1: "not finished", 2: "no force box 1 in this run"}
    assert "no Fq" in wrong.reasons[3]
    # the run is done again: its numbers are read again
    (second / "LAGOON_Run" / "exit").write_text("0 reef3d\n")
    results.compute()
    assert _column(results, "Fx_peak").values[1] == pytest.approx(55, rel=0.01)


def test_formulas(campaign):
    results = Results(campaign.folder)
    results.numbers = [Number("Force box 1", "Fx", "absmax")]
    results.compute()
    results.add_formula("steepness", "H / L")
    results.add_formula("Cf", "Fx_peak / (1000 * 9.81 * H * d)")
    assert _column(results, "steepness").values[0] == pytest.approx(0.05 / wavelength(1.6, 1.0))
    assert _column(results, "Cf").values[3] == pytest.approx(105 / 981, rel=0.01)
    assert {"swl", "d", "L", "H", "T"} <= set(results.formula_names())
    for name, text in (
        ("a", "H / nothing"),
        ("a", "H +"),
        ("a b", "H"),
        ("H", "T"),
        ("Fx_peak", "T"),
    ):
        with pytest.raises(ValueError):
            results.add_formula(name, text)
    assert list(results.formulas) == ["steepness", "Cf"]


def test_what_is_chosen_is_kept(campaign):
    results = Results(campaign.folder)
    results.numbers = [Number("Wave gauges", "P2", "height")]
    results.window = Window("periods", 5.0)
    results.plot = {"x": "T", "y": "H_P2", "by": "H"}
    results.add_formula("r", "H / T")
    results.keep()
    again = Results(campaign.folder)
    assert again.numbers == results.numbers and again.window == results.window
    assert again.formulas == results.formulas and again.plot == results.plot
    (campaign.folder / "results.json").write_text('{"numbers": [{"source": 1}, 3], "window": 5}')
    assert Results(campaign.folder).numbers == []  # a damaged one: as at first


def test_the_plots_groups(campaign):
    results = Results(campaign.folder)
    results.numbers = [Number("Force box 1", "Fx", "absmax")]
    results.compute()
    x, y, by = results.plot_choice()
    assert (x, y, by) == ("H", "Fx_peak", "T")
    one, two = results.groups(x, y, by)
    assert one.label == "T = 1.6 s" and one.x == [0.05, 0.1] and one.line and two.rows == [1, 3]
    (alone,) = results.groups(x, y)
    assert not alone.line and len(alone.x) == 4  # T differs too: points only
    (only,) = results.groups(x, y, only=("T", 2.0))
    assert only.rows == [1, 3]


def test_the_table_out_of_lagoon(campaign, tmp_path):
    from openpyxl import load_workbook

    results = Results(campaign.folder)
    (results.runs[3] / "LAGOON_Run" / "exit").unlink()
    results.numbers = [Number("Force box 1", "Fx", "absmax")]
    results.compute()
    with open(results.save_table(tmp_path / "t.csv"), encoding="utf-8-sig") as file:
        rows = list(csv.reader(file))
    assert rows[0] == ["run", "H [m]", "T [s]", "Fx_peak [N]"]
    assert float(rows[1][3]) == pytest.approx(55, rel=0.01) and rows[4][3] == ""
    book = load_workbook(results.save_table(tmp_path / "t.xlsx"))
    assert book["Results"]["A2"].value == results.runs[0].name
    assert book["Results"]["D5"].value is None
    assert "largest" in book["Columns"]["B4"].value


def test_a_figure(campaign, tmp_path):
    from lagoonviz.render.campaign_figure import campaign_figure
    from lagoonviz.render.figure import save_figure

    results = Results(campaign.folder)
    results.numbers = [Number("Force box 1", "Fx", "absmax")]
    results.compute()
    figure = campaign_figure(results.groups("H", "Fx_peak", "T"), ("H", "m"), ("Fx", "N"))
    assert save_figure(figure, tmp_path / "f.pdf").stat().st_size > 1000
    with pytest.raises(ValueError):
        campaign_figure([], ("H", "m"), ("Fx", "N"))


# ------------------------------------------------------------- regular waves
@pytest.mark.parametrize("kr", [0.0, 0.05, 0.3, 0.95])
@pytest.mark.parametrize("x", [(7.3, 15.65, 24.0), (7.3, 7.8, 8.6), (7.3, 8.1)])
def test_reflection_of_regular_waves(kr, x):
    t = np.arange(0.0, 40.0, 0.02)
    found = regular_reflection(t, [surface(t, one, 0.1, 2.0, kr) for one in x], x, DEPTH, 2.0, 23.0)
    assert found.kr == pytest.approx(kr, abs=2e-3) and found.misfit < 1e-3
    assert found.height == pytest.approx(0.1, rel=0.01)


def test_the_wavelength_is_the_gauges_own():
    """Steep waves are longer than linear theory's: no reflection is made of that."""
    t, x = np.arange(0.0, 40.0, 0.02), (7.3, 15.65, 24.0)
    k = 2 * math.pi / (1.012 * wavelength(2.0, DEPTH))
    waves = [0.05 * np.cos(math.pi * t - k * one) for one in x]
    found = regular_reflection(t, waves, x, DEPTH, 2.0, 23.0)
    assert found.kr < 0.003
    assert found.wavelength == pytest.approx(1.012 * wavelength(2.0, DEPTH), rel=1e-3)


def test_a_record_too_short_for_the_gauges_is_said():
    """The spectra of a few regular waves at gauges wavelengths apart: any Kr came out."""
    t, x = np.arange(0.0, 40.0, 0.02), (7.3, 15.65, 24.0)
    waves = [surface(t, one, 0.1, 2.0, 0.0) for one in x]
    with pytest.raises(ValueError, match="too short"):
        reflection(t, waves, list(x), DEPTH, 24.0, 40.0)


def test_the_wave_tank_s_numbers(campaign):
    """Spurious waves, the spread of Kr and the height lost: worked out once per run, and
    why there is none is said."""
    results = Results(campaign.folder)
    names = ("kr", "spread", "free2", "freelong", "decay")
    results.numbers = [results.number("reflection", "", one) for one in names]
    results.compute()
    assert _column(results, "dKr").values[0] < 0.05
    missing = _column(results, "freelong")
    assert math.isnan(missing.values[0]) and "second harmonic" in missing.reasons[0]
    assert "separate" in _column(results, "free2").reasons[0]  # three gauges close together
    results.numbers = [results.number("reflection", "P1 P9", "kr")]
    results.compute()
    assert "no gauge P9" in _column(results, "Kr_P1P9").reasons[0]
    results.window = Window("from", 1000.0)
    results.numbers = [results.number("reflection", "", "kr")]
    results.compute()
    assert "before the window" in _column(results, "Kr").reasons[0]
