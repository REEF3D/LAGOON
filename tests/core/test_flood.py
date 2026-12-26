# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Discharge, water balance and flooded land of many runs (core.flood): a basin whose flow is
known everywhere, and a beach where the water rises by a known height."""

import csv
import json

import numpy as np
import pytest
from flood_fixtures import rising
from openpyxl import load_workbook
from test_discharge import RISE, WIDE, basin, flow, opened

from lagoonviz.core import discharge, flood, sampling
from lagoonviz.core.nwt import Recipe, Result, is_current, write_result, write_table

ACROSS = [[4.0, WIDE], [4.0, 0.0]]
WEIR = {"kind": "discharge", "name": "Weir", "points": ACROSS}


def test_the_same_line_through_every_run(tmp_path):
    first, second = (basin(tmp_path / n, "SFLOW") for n in ("first", "second"))
    session, _case = opened(first)
    session.add_discharge(ACROSS, name="Weir")
    session.add_balance([(2, 1), (6, 1), (6, 3), (2, 3)], name="Pool")
    lines = flood.lines_of(first)
    assert [(line["name"], line["kind"]) for line in lines] == [
        ("Pool", "balance"),
        ("Weir", "discharge"),
    ]
    found = flood.work_out(second, Recipe(flows=lines, balance=True).check())
    pool, weir, whole = found.flows
    assert weir["highest"] == pytest.approx(flow(4.0), rel=1e-3)
    assert weir["volume"] == pytest.approx(1.5 * flow(4.0), rel=1e-3)
    assert pool["stored"] == pytest.approx(8.0 * RISE * 1.5, rel=1e-2)
    assert whole["name"] == flood.DOMAIN and abs(pool["unaccounted"]) < 0.01
    # kept in the case like lines drawn there, but the balance made for all is no line of it
    kept = {p.name for p in (second / sampling.GAUGES).iterdir()}
    assert kept == {"SFLOW-Weir.dat", "SFLOW-Pool.dat", "SFLOW-Domain.dat"}
    assert flood.lines_of(second) == lines
    # without lines given, each run's own; none are wanted
    again = flood.work_out(second, Recipe())
    assert [f["name"] for f in again.flows] == ["Pool", "Weir"]
    assert not flood.work_out(second, Recipe(lines=False, flood="no"))


def test_a_runs_own_line_of_the_same_name_stays(tmp_path):
    run = basin(tmp_path / "run", "SFLOW")
    session, _case = opened(run)
    session.add_discharge([(8, WIDE), (8, 0)], name="Weir")
    found = flood.work_out(run, Recipe(flows=[WEIR]))
    assert [f["name"] for f in found.flows] == ["Weir (series)"]
    own, _corners = discharge.line_of(run / sampling.GAUGES / "SFLOW-Weir.dat")
    assert own.points == [(8.0, WIDE), (8.0, 0.0)]
    # nothing is written when only looked at (a report)
    fresh = basin(tmp_path / "fresh", "SFLOW")
    assert flood.work_out(fresh, Recipe(flows=[WEIR]), keep=False).flows
    assert not (fresh / sampling.GAUGES).exists()


def test_one_bad_line_does_not_stop_the_others(tmp_path):
    outside = {"name": "Far", "points": [[50, 0], [50, 4]]}
    found = flood.work_out(basin(tmp_path / "run", "SFLOW"), Recipe(flows=[outside, WEIR]))
    assert [f["name"] for f in found.flows] == ["Weir"]
    assert "Far: the line lies outside the output" in found.notes


def test_several_lines_as_one_by_one(tmp_path):
    _session, case = opened(basin(tmp_path / "run"))
    dataset = discharge.sources(_session.data.case(case))[0]
    recipes = [
        sampling.Recipe("discharge", [(x, WIDE), (x, 0)], name=f"at {x}") for x in (2.0, 5.0)
    ]
    times = np.arange(4) * 0.5
    both = discharge.measure_all(dataset, times, recipes)
    for recipe, one in zip(recipes, both, strict=True):
        alone = discharge.measure(dataset, times, recipe)
        assert one.columns["Q"] == pytest.approx(alone.columns["Q"])
        assert one.unsure == alone.unsure


def test_the_land_that_was_flooded(tmp_path):
    found = flood.work_out(rising(tmp_path / "run", 1.4), Recipe())
    land = found.flood
    assert land["area"] == pytest.approx(2.0 * 2.0, rel=0.05)  # x from 5 to 7 m, 2 m wide
    assert land["depth"] == pytest.approx(0.4, abs=0.02)  # at its lower edge
    assert land["speed"] == pytest.approx(0.4, abs=0.02)  # (the current is the depth)
    assert land["water"] == pytest.approx(7.0 * 2.0, rel=0.03) and land["water_time"] == 4.0
    assert found.flooded.land[0] == 0 and (np.diff(found.flooded.land) >= 0).all()
    assert not found.files and not list(tmp_path.glob("*/*.tif"))
    # nothing rises: no land, but water
    still = flood.work_out(rising(tmp_path / "still", 1.0), Recipe()).flood
    assert still["area"] == 0 and still["depth"] == 0 and still["water"] > 9


def test_when_the_flooded_land_is_looked_at(tmp_path):
    run = rising(tmp_path / "run", 1.4)
    ctrl = run / "ctrl.txt"
    ctrl.write_text(ctrl.read_text() + "B 90 1\nB 92 2\nB 93 0.1 2.0\n")
    assert not flood.work_out(run, Recipe()).flood  # a run with waves
    assert flood.work_out(run, Recipe(flood="yes")).flood["area"] > 3
    assert not flood.work_out(rising(tmp_path / "calm", 1.4), Recipe(flood="no")).flood
    out = tmp_path / "maps"
    maps = flood.work_out(run, Recipe(gis=True, crs="EPSG:25832", depths=[0.2]), out)
    names = {p.name for p in maps.files}
    assert {"run_max_depth.tif", "run_max_depth.qml", "run.gpkg"} <= names
    assert names == {p.name for p in out.iterdir()}


def test_a_run_with_one_output_has_no_volumes(tmp_path):
    run = rising(tmp_path / "run", 1.4, frames=1)
    line = {"name": "Weir", "points": [[2, 2], [2, 0]]}
    found = flood.work_out(run, Recipe(flows=[line], balance=True, flood="yes"))
    weir, whole = found.flows
    assert abs(weir["highest"]) > 0.5 and np.isnan([weir["volume"], whole["unaccounted"]]).all()
    assert not found.flood and "the run has one output only" in found.notes


def test_outputs_at_an_interval_of_their_own(tmp_path):
    run = basin(tmp_path / "run", "SFLOW")
    (run / "ctrl.txt").write_text("P 30 10\nP 182 0.5\n")  # (the surface's is P 182)
    weir = flood.work_out(run, Recipe(flows=[WEIR])).flows[0]
    assert weir["volume"] == pytest.approx(1.5 * flow(4.0), rel=1e-3)
    (run / "ctrl.txt").write_text("N 41 1\n")  # no times at all: no volume made up
    weir = flood.work_out(run, Recipe(flows=[WEIR])).flows[0]
    assert np.isnan(weir["volume"]) and weir["highest"] == pytest.approx(flow(4.0), rel=1e-3)
    assert any("times of the outputs are not known" in n for n in weir["notes"])


@pytest.mark.parametrize(
    ("wrong", "said"),
    [
        ({"flood": "maybe"}, "flood"),
        ({"flows": [{"name": "A", "points": [[0, 0]]}]}, "2 points"),
        ({"flows": [{"kind": "river", "points": ACROSS}]}, "river"),
        ({"flows": [WEIR, WEIR]}, "two lines are called Weir"),
        ({"flows": ["Weir"]}, "a line is"),
        ({"depths": ["deep"]}, "not numbers"),
        ({"crs": "UTM"}, "EPSG:25832"),
        ({"cell": -1.0}, "cell"),
    ],
)
def test_settings_that_cannot_be(wrong, said):
    with pytest.raises(ValueError, match=said):
        Recipe.from_dict(wrong).check()


# ---------------------------------------------------------------- the table of a series
def runs_of_a_campaign(root):
    """Two runs of a campaign that varied the discharge, post-processed."""
    results = []
    for name, top in (("Q100", 1.2), ("Q200", 1.4)):
        run = rising(root / name, top)
        found = flood.work_out(run, Recipe(flows=[{"name": "Weir", "points": [[2, 2], [2, 0]]}]))
        result = Result(str(run), name, flows=found.flows, flood=found.flood, notes=["so"])
        write_result(result, run / "LAGOON_Post", Recipe())
        results.append(result)
    record = {
        "parameters": [{"key": "ctrl.txt:W 10:1", "label": "Discharge", "unit": "m3/s"}],
        "runs": [
            {"folder": "Q100", "values": ["100"]},
            {"folder": "Q200", "values": ["200"]},
        ],
    }
    (root / "campaign.json").write_text(json.dumps(record))
    return results


def test_a_row_per_run_with_what_the_campaign_varied(tmp_path):
    results = runs_of_a_campaign(tmp_path)
    path = write_table(results, tmp_path / "floods.csv")
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    assert [r["case"] for r in rows] == ["Q100", "Q200"]
    assert [float(r["Discharge [m3/s]"]) for r in rows] == [100, 200]
    area = [float(r["flooded land [m2]"]) for r in rows]
    assert area == [pytest.approx(2.0, rel=0.08), pytest.approx(4.0, rel=0.05)]
    assert float(rows[1]["Weir: highest discharge [m3/s]"]) > 0.5
    assert "Domain: unaccounted [m3]" not in rows[0]  # (none has it)
    # with wave tanks among them: beside the CSV, a sheet of its own in Excel
    tank = Result(str(tmp_path / "tank"), "tank", waves="regular, H 0.1 m, T 2 s", height=0.1)
    path = write_table([*results, tank], tmp_path / "all.csv")
    assert [r["case"] for r in csv.DictReader(path.open(encoding="utf-8-sig"))] == ["tank"]
    beside = tmp_path / "all-flood.csv"
    assert len(beside.read_text(encoding="utf-8-sig").splitlines()) == 3
    book = load_workbook(write_table([*results, tank], tmp_path / "all.xlsx"))
    assert book.sheetnames == ["Wave tanks", "Discharge and flood"]
    assert [c.value for c in book["Discharge and flood"]["A"]] == ["case", "Q100", "Q200"]
    assert load_workbook(write_table(results, tmp_path / "f.xlsx")).sheetnames == [
        "Discharge and flood"
    ]


def test_the_flooded_land_as_a_number_of_a_campaign(tmp_path):
    from lagoonviz.core.campaign_results import Results

    runs_of_a_campaign(tmp_path)
    for name in ("Q100", "Q200"):
        (tmp_path / name / "LAGOON_Run").mkdir()
        (tmp_path / name / "LAGOON_Run" / "exit").write_text("0")
    results = Results(tmp_path)
    results.numbers = results.defaults()
    assert [n.symbol for n in results.numbers] == ["A_flood", "Q_Weir", "volume_Weir"]
    results.compute()
    area = next(c for c in results.columns() if c.symbol == "A_flood")
    assert area.unit == "m2" and area.values[1] > 1.8 * area.values[0]
    (tmp_path / "Q100" / "LAGOON_Post" / "nwt.json").unlink()
    fresh = Results(tmp_path)
    fresh.numbers = [fresh.number("flood", "", "area")]
    fresh.compute()
    assert "not post-processed" in fresh.columns()[-1].reasons[0]


def test_a_line_drawn_since_makes_a_result_old(tmp_path):
    import os
    import time

    from lagoonviz.core.nwt import read_result

    runs_of_a_campaign(tmp_path)
    result = read_result(tmp_path / "Q100")
    assert is_current(result) and result.flood["area"] > 0
    later = time.time() + 60
    os.utime(tmp_path / "Q100" / sampling.GAUGES / "NHFLOW-Weir.dat", (later, later))
    assert not is_current(result)


def test_numbers_as_they_are_read():
    assert [flood.said(v) for v in (36774.2, 0.12345, 12.0, None, float("nan"), 5.7e10)] == [
        "36,770",
        "0.1235",
        "12",
        "–",
        "–",
        "5.7e+10",
    ]
