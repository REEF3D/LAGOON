# Architect: Hans Bihs
"""Campaigns (lagoonviz.core.campaigns): the parameters of a case, the values as they
are typed, combinations, pasted and read tables, the runs' files (the scenario set up
anew with what was changed by hand kept, or one value changed), the queue."""

import json
import re

import pytest

from lagoonviz.core.campaigns import (
    Campaign,
    case_scenario,
    find_parameter,
    hand_changes,
    parameters,
    parse_table,
    parse_values,
    read_table_file,
)
from lagoonviz.core.data.controlfile import ControlFile
from lagoonviz.core.runs import Machine, Programs, RunQueue
from lagoonviz.core.scenarios import OpenChannel, WaveFlume, wavelength


@pytest.fixture
def flume(tmp_path):
    return WaveFlume().write(tmp_path / "flume")


def _edit(case, old, new, name="ctrl.txt"):
    text = (case / name).read_text()
    assert old in text
    (case / name).write_text(text.replace(old, new, 1))


def _read(folder, name="ctrl.txt"):
    return ControlFile.read(folder / name)


@pytest.mark.parametrize(
    "text, values",
    [
        ("0.05, 0.1,0.15", ["0.05", "0.1", "0.15"]),
        ("0,05; 0,1", ["0.05", "0.1"]),
        ("1 2 3", ["1", "2", "3"]),
        ("1 to 3 step 0.5", ["1", "1.5", "2", "2.5", "3"]),
        ("3 to 1 step -1", ["3", "2", "1"]),
        ("0.1 to 0.3 step 0.1", ["0.1", "0.2", "0.3"]),
        ("5 values from 1 to 3, 7", ["1", "1.5", "2", "2.5", "3", "7"]),
        ("NHFLOW, CFD", ["NHFLOW", "CFD"]),
        ("", []),
    ],
)
def test_values_as_typed(text, values):
    assert parse_values(text) == values


@pytest.mark.parametrize("text", ["1 to 3", "1 to 3 step 0", "1 to 3 step -1", "0 to 1 step 1e-9"])
def test_values_that_are_none(text):
    with pytest.raises(ValueError):
        parse_values(text)


def test_the_parameters_of_a_case(flume):
    known = parameters(flume)
    assert [p.label for p in known[:4]] == ["Solver", "Water depth", "Wave height", "Wave period"]
    assert find_parameter(flume, "Wave height [m]").key == "scenario:height"
    assert find_parameter(flume, "T").key == "scenario:period"
    assert find_parameter(flume, "B 93:2").key == "ctrl.txt:B 93:2"
    assert find_parameter(flume, "M 10").key == "both:M 10:1"
    assert find_parameter(flume, "B 10").key == "control.txt:B 10:1"  # not in this ctrl.txt
    assert find_parameter(flume, "P 51#2:1").value == "15.65"
    assert find_parameter(flume, "N 61").key == "ctrl.txt:N 61:1"  # not in the file yet
    for wrong in ("Z 99", "colour", "B 93:7", "B 93:0"):
        with pytest.raises(ValueError):
            find_parameter(flume, wrong)


def test_the_scenario_is_set_up_anew(flume):
    """The zones, the gauges and the time follow the period."""
    campaign = Campaign(flume, "periods")
    campaign.add_column("Wave height")
    campaign.add_column("Wave period")
    assert campaign.combine({"H": "0.05, 0.1", "T": "1.5 to 2.5 step 0.5"}) == 6
    assert campaign.names()[:2] == ["001_H0.05_T1.5", "002_H0.05_T2"]
    assert not campaign.problems()
    folders = campaign.create()
    assert [f.name for f in folders] == campaign.names()
    assert folders[0].parent == flume.parent / "periods"
    for folder, row in zip(folders, campaign.rows, strict=True):
        ctrl = _read(folder)
        assert ctrl.values("B 93") == [float(row[0]), float(row[1])]
        length = wavelength(float(row[1]), 1.0)
        assert ctrl.value("B 96") == pytest.approx(length, rel=0.01)
        assert case_scenario(folder) == WaveFlume(height=float(row[0]), period=float(row[1]))
    text = (campaign.folder / "campaign.csv").read_text().splitlines()
    assert text[0] == "run,Wave height [m],Wave period [s]" and len(text) == 7
    record = json.loads((campaign.folder / "campaign.json").read_text())
    assert record["runs"][5] == {"folder": "006_H0.1_T2.5", "values": ["0.1", "2.5"]}
    with pytest.raises(FileExistsError):  # never over one that is there
        campaign.create()


def test_changes_by_hand_are_kept(flume):
    _edit(flume, "N 41 34", "N 41 100")
    _edit(flume, "// time", "N 61 50\n// time")
    assert hand_changes(flume) == [("ctrl.txt", "N 41"), ("ctrl.txt", "N 61")]
    campaign = Campaign(flume, "c")
    campaign.add_column("Wave period")
    campaign.combine({"T": "1.5, 3"})
    assert campaign.kept() == {"Wave period": ["N 41"]}  # it would follow the period
    for index in (0, 1):
        ctrl = campaign.files(index)["ctrl.txt"]
        assert ctrl.value("N 41") == 100 and ctrl.value("N 61") == 50
        assert ctrl.text().count("simulated time") == 1  # its comment too
    assert campaign.files(1)["ctrl.txt"].values("B 93") == [0.1, 3.0]


def test_a_wave_changed_in_the_file_varies_too(flume):
    """The height changed in ctrl.txt is the scenario's from then on: it does not stay
    in every run while the table says otherwise."""
    _edit(flume, "B 93 0.1 2", "B 93 0.08 2")
    assert hand_changes(flume) == [] and case_scenario(flume).height == 0.08
    campaign = Campaign(flume, "c")
    campaign.add_column("Wave height")
    campaign.combine({"H": "0.02, 0.04"})
    assert [campaign.files(k)["ctrl.txt"].value("B 93") for k in (0, 1)] == [0.02, 0.04]
    campaign = Campaign(flume, "d")
    campaign.add_column("Wave period")
    campaign.combine({"T": "1.5, 3"})
    assert campaign.files(1)["ctrl.txt"].values("B 93") == [0.08, 3.0]


def test_a_channels_discharge_changed_in_the_file(tmp_path):
    case = OpenChannel().write(tmp_path / "channel")
    share = _read(case).value("W 10")
    text = (case / "ctrl.txt").read_text()
    (case / "ctrl.txt").write_text(re.sub(r"W 10 \S+", f"W 10 {2 * share:g}", text))
    assert case_scenario(case).discharge == pytest.approx(2.0)


def test_one_value_changes_and_nothing_else(flume):
    (flume / "geo.dat").write_text("1 2 3\n")
    (flume / "REEF3D_NHFLOW_VTU").mkdir()
    (flume / "DIVEMesh_Grid").mkdir()
    (flume / "film.mp4").write_text("x")
    campaign = Campaign(flume, "c")
    campaign.add_column("N 47")
    campaign.add_column("M 10")
    campaign.add_column("control B 2:1")
    campaign.take_table([], [["0.3", "2", "100"], ["0,4", "4", "200"]])
    one, two = campaign.create()
    assert sorted(p.name for p in one.iterdir()) == ["control.txt", "ctrl.txt", "geo.dat"]
    ctrl, control = _read(two), _read(two, "control.txt")
    assert ctrl.value("N 47") == 0.4 and ctrl.int("M 10") == 4 and control.int("M 10") == 4
    assert control.values("B 2") == [200, 1, 10]
    changed = [
        (a, b)
        for a, b in zip(
            (flume / "ctrl.txt").read_text().splitlines(),
            (two / "ctrl.txt").read_text().splitlines(),
            strict=True,
        )
        if a != b
    ]
    assert len(changed) == 2
    assert two.name == "002_N47_0.4_M10_4_B2.1_200"


def test_what_is_wrong_with_the_table(flume):
    campaign = Campaign(flume, "c")
    campaign.add_column("Wave height")
    campaign.add_column("M 10")
    campaign.take_table([], [["0.1", "1"], ["x", "1"], ["", "1"], ["0.1", "1.5"], ["0.10", "1"]])
    wrong = campaign.problems()
    assert set(wrong) == {1, 2, 3, 4}
    assert "not a number" in wrong[1] and "no value" in wrong[2] and "whole" in wrong[3]
    assert wrong[4] == "the same as run 1"
    with pytest.raises(ValueError):
        campaign.create()
    assert not campaign.folder.exists()
    campaign.rows = [["0.1", "1"]]
    for name in ("", "..", "a/b"):
        campaign.name = name
        with pytest.raises(ValueError):
            campaign.create()
    with pytest.raises(ValueError):
        campaign.combine({"H": "0.001 to 1 step 0.001", "M 10": "1 to 100 step 1"})


def test_nothing_half_made_stays(flume, monkeypatch):
    campaign = Campaign(flume, "c")
    campaign.add_column("Wave height")
    campaign.combine({"H": "0.05, 0.1, 0.15"})

    def full(source, target):
        if target.parent.name.startswith("002"):
            raise OSError(28, "No space left on device")
        target.write_text("")

    (flume / "geo.dat").write_text("1 2 3\n")
    monkeypatch.setattr("lagoonviz.core.campaigns._copy", full)
    with pytest.raises(OSError):
        campaign.create()
    assert not campaign.folder.exists()


def test_tables_pasted_and_read(flume, tmp_path):
    assert parse_table("H\tT\n0,05\t1,5\n0,1\t2\n") == (["H", "T"], [["0,05", "1,5"], ["0,1", "2"]])
    assert parse_table("0.05;1.5\n0.1;2") == ([], [["0.05", "1.5"], ["0.1", "2"]])
    assert parse_table("a,b\n1,\n,2") == (["a", "b"], [["1", ""], ["", "2"]])  # empty cells stay
    from openpyxl import Workbook

    book = Workbook()
    for row in (["run", "Wave height [m]", "N 47"], ["a", 0.05, 0.3], ["b", 0.1, 0.4]):
        book.active.append(row)
    book.save(tmp_path / "t.xlsx")
    campaign = Campaign(flume, "c")
    assert campaign.take_table(*read_table_file(tmp_path / "t.xlsx")) == 2
    assert [c.key for c in campaign.columns] == ["scenario:height", "ctrl.txt:N 47:1"]
    assert campaign.rows == [["0.05", "0.3"], ["0.1", "0.4"]]
    # a campaign's own table comes in again
    campaign.create()
    again = Campaign(flume, "d")
    again.take_table(*read_table_file(campaign.folder / "campaign.csv"))
    assert again.rows == campaign.rows and [c.key for c in again.columns] == [
        c.key for c in campaign.columns
    ]


def test_the_check_of_a_run(flume):
    campaign = Campaign(flume, "c")
    campaign.add_column("Wave height")
    campaign.combine({"H": "0.1, 0.9"})
    good, breaks = campaign.check(0), campaign.check(1)
    assert not good.errors and not good.warnings and good.cells == 2800
    assert good.work > 0 and good.output > 0
    assert breaks.errors or breaks.warnings  # 0.9 m in 1 m of water
    # no scenario: the check, and no time
    text = (flume / "ctrl.txt").read_text().splitlines()
    (flume / "ctrl.txt").write_text("\n".join(t for t in text if "scenario:" not in t))
    plain = Campaign(flume, "p")
    assert not any(p.of_scenario for p in parameters(flume))
    plain.add_column("B 93:1")
    plain.combine({"B 93:1": "0.05, 0.1"})
    assert plain.check(0).work is None and plain.check(0).cells == 2800


def test_a_campaign_in_the_queue(flume, tmp_path):
    campaign = Campaign(flume, "c")
    campaign.add_column("Wave height")
    campaign.combine({"H": "0.05, 0.1"})
    queue = RunQueue(tmp_path / "runs.json", programs=Programs(), machine=Machine(cores=2))
    jobs = queue.add_many(campaign.create(), campaign.folder)
    assert [j.name for j in jobs] == ["001_H0.05", "002_H0.1"]
    assert queue.add_many([j.case for j in jobs], campaign.folder) == []  # not twice
    again = RunQueue.load(tmp_path / "runs.json", programs=Programs(), machine=Machine(cores=2))
    (folder, runs), *rest = again.campaigns().items()
    assert folder == str(campaign.folder) and len(runs) == 2 and not rest
    # finished runs are cleared once their campaign is through
    one, two = again.jobs
    one.state = "done"
    again.save()
    assert again.clear_done() == 0
    two.state = "done"
    again.save()
    assert again.clear_done("/another") == 0
    assert again.clear_done(folder) == 2
