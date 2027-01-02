# Architect: Hans Bihs
"""Campaigns (lagoonviz.core.campaigns): the parameters of a case, the values as they
are typed, combinations, pasted and read tables, the runs' files (the scenario set up
anew with what was changed by hand kept, or one value changed), the queue."""

import json
import re
import shutil
import sys
import time

import pytest

from lagoonviz.core.campaigns import (
    Campaign,
    campaign_runs,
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
    assert not list(flume.parent.glob(".*making*"))
    with pytest.raises(ValueError):  # made already
        campaign.create()
    other = Campaign(flume, "periods")
    other.add_column("Wave height")
    other.add_row()
    with pytest.raises(FileExistsError):  # never over one that is there
        other.create()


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
    monkeypatch.undo()

    def cancelled(fraction, _text):
        if fraction > 0.5:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        campaign.create(cancelled)
    # what a killed LAGOON left there (no process has this number)
    left = flume.parent / ".c.making-99999999"
    left.mkdir()
    assert sorted(p.name for p in flume.parent.iterdir()) == [left.name, "flume"]
    assert len(campaign.create()) == 3
    assert sorted(p.name for p in flume.parent.iterdir()) == ["c", "flume"]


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


def test_runs_are_added_later(flume):
    campaign = Campaign(flume, "c")
    campaign.add_column("Wave height")
    campaign.combine({"H": "0.05, 0.1"})
    first = campaign.create()
    (first[0] / "result").write_text("kept")
    shutil.rmtree(flume)  # the case has gone: the campaign has its own copy
    again = Campaign.open(campaign.folder)
    assert again.made == ["001_H0.05", "002_H0.1"] and not again.new
    with pytest.raises(ValueError):
        again.create()
    with pytest.raises(ValueError):
        again.remove_column(0)
    again.combine({"H": "0.05, 0.075, 0.1, 0.125"})  # what is there is not made twice
    assert [r[0] for r in again.rows] == ["0.05", "0.1", "0.075", "0.125"]
    again.take_table(["Wave period", "Wave height"], [["3", "0.05"]])  # one more parameter
    assert again.rows[-1] == ["0.05", "3"] and again.rows[0] == ["0.05", "2"]
    late = Campaign.open(campaign.folder)
    late.add_row(["0.2"])
    made = again.create()
    assert [f.name for f in made] == ["003_H0.075_T2", "004_H0.125_T2", "005_H0.05_T3"]
    assert (first[0] / "result").read_text() == "kept"
    assert _read(made[2]).values("B 93") == [0.05, 3.0]
    assert campaign_runs(campaign.folder) == [*first, *made]
    with pytest.raises(ValueError, match="open it again"):  # another window was first
        late.create()
    for folder in (flume.parent, first[0]):
        with pytest.raises(ValueError):
            Campaign.open(folder)


def test_a_campaign_of_a_run_is_beside_its_campaign(flume):
    campaign = Campaign(flume, "c")
    campaign.add_column("Wave height")
    campaign.add_row()
    run = campaign.create()[0]
    assert Campaign(run, "d").folder == flume.parent / "d"


def test_inputs_that_are_not_there_and_disks_that_are_full(flume, monkeypatch):
    campaign = Campaign(flume, "c")
    campaign.add_column("Wave height")
    campaign.add_row()
    (flume / "solid.stl").symlink_to(flume / "gone.stl")
    assert "solid.stl" in campaign.check(0).errors[0]
    with pytest.raises(ValueError):
        campaign.create()
    (flume / "solid.stl").unlink()
    (flume / "geo.dat").write_text("1 2 3\n")
    usage = shutil.disk_usage(flume)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: usage._replace(free=1000))
    with pytest.raises(OSError, match="free"):
        campaign.create()
    assert not campaign.folder.exists()


def test_tables_as_excel_writes_them(tmp_path):
    text = "My waves;\nWave height;Wave period\n0,05;1,5\n"
    for encoding in ("utf-8-sig", "utf-16", "cp1252"):
        (tmp_path / "t.csv").write_bytes(text.encode(encoding))
        assert read_table_file(tmp_path / "t.csv") == (
            ["Wave height", "Wave period"],
            [["0,05", "1,5"]],
        )


def _stand_ins(tmp_path, reef3d):
    folder = tmp_path / "bin"
    folder.mkdir(exist_ok=True)
    bodies = {
        "REEF3D": reef3d,
        "DiveMESH": "mkdir -p DIVEMesh_Grid; touch DIVEMesh_Grid/grid-000001.dat",
    }
    for name, body in bodies.items():
        (folder / name).write_text(f"#!/bin/sh\n{body}\n")
        (folder / name).chmod(0o755)
    return Programs(folder / "REEF3D", folder / "DiveMESH", None)


def _until(queue, done, timeout=30.0):
    start = time.time()
    while time.time() - start < timeout:
        queue.step()
        if done():
            return True
        time.sleep(0.03)
    return False


@pytest.mark.skipif(sys.platform.startswith("win"), reason="shell scripts")
def test_a_failing_campaign_is_held(flume, tmp_path):
    """After three failed runs in a row the others are not tried, until told to."""
    campaign = Campaign(flume, "c")
    campaign.add_column("Wave height")
    campaign.combine({"H": "0.05 to 0.14 step 0.01"})
    programs = _stand_ins(tmp_path, "echo nan values; exit 1")
    store = tmp_path / "runs.json"
    queue = RunQueue(store, programs=programs, machine=Machine(cores=1))
    jobs = queue.add_many(campaign.create(), campaign.folder)
    single = queue.add(WaveFlume().write(tmp_path / "single"))  # not of the campaign
    folder = str(campaign.folder)
    assert _until(queue, lambda: single.state == "failed")
    assert sum(j.state == "failed" for j in jobs) == 3
    assert "3 runs failed" in queue.held[folder] and "NaN" in queue.held[folder]
    again = RunQueue.load(store, programs=programs, machine=Machine(cores=1))
    assert again.held == queue.held
    # put right and let go on: the failures before no longer count
    _stand_ins(tmp_path, "exit 0")
    queue.release_campaign(folder)
    assert _until(queue, lambda: all(j.state in ("done", "failed") for j in jobs))
    assert sum(j.state == "done" for j in jobs) == 7 and not queue.held


@pytest.mark.skipif(sys.platform.startswith("win"), reason="shell scripts")
def test_a_campaign_is_opened_again(flume, tmp_path):
    campaign = Campaign(flume, "c")
    campaign.add_column("Wave height")
    campaign.combine({"H": "0.05, 0.1, 0.12"})
    programs = _stand_ins(tmp_path, "exit 0")
    queue = RunQueue(tmp_path / "a.json", programs=programs, machine=Machine(cores=1))
    jobs = queue.add_many(campaign.create(), campaign.folder)
    assert _until(queue, lambda: jobs[0].state == "done")
    queue.hold_campaign(str(campaign.folder))
    assert _until(queue, lambda: not queue.busy_cores())
    done = [j.name for j in jobs if j.state == "done"]
    other = RunQueue(tmp_path / "b.json", programs=programs, machine=Machine(cores=1))
    found = other.open_campaign(campaign.folder)
    assert [j.name for j in found if j.state == "done"] == done and len(found) == 3
    assert found[0].ended == pytest.approx(jobs[0].ended, abs=0.1)
    other.step()
    assert not other.busy_cores()  # nothing starts by itself
    assert other.open_campaign(campaign.folder) == []
    other.release_campaign(str(campaign.folder))
    assert _until(other, lambda: all(j.state == "done" for j in found))


def test_many_waiting_runs_are_followed_quickly(flume, tmp_path):
    campaign = Campaign(flume, "c")
    campaign.add_column("N 47")
    campaign.combine({"N 47": "0.1 to 0.3999 step 0.001"})
    queue = RunQueue(tmp_path / "runs.json", programs=Programs(), machine=Machine(cores=2))
    jobs = queue.add_many(campaign.create(), campaign.folder)
    assert len(jobs) == 300
    queue.step()
    start = time.time()
    queue.step()
    assert time.time() - start < 0.5  # (it was 1.3 s, every two seconds)
    assert all("Programs" in j.message for j in jobs)


def test_what_another_program_holds_it_alone_lets_go_on(tmp_path):
    """As one in which the runs wait for an approval."""
    import json

    store = tmp_path / "runs.json"
    campaign = Campaign(WaveFlume().write(tmp_path / "flume"), "heights")
    campaign.add_column("Wave height")
    campaign.combine({"H": "0.04, 0.06"})
    folder = str(campaign.folder.resolve())

    class Other(RunQueue):
        program = "Other"

    other = Other(store, Programs(None, None, None), Machine("", 4, 4, 1, ""))
    other.add_many(campaign.create(), folder)
    other.hold_campaign(folder, "not approved", by="Other")
    here = RunQueue.load(store, programs=Programs(None, None, None))
    assert here.held[folder] == "not approved" and here.kept_by(folder) == "Other"
    assert other.kept_by(folder) == ""
    here.hold_campaign(folder)  # a pause does not take its place
    with pytest.raises(ValueError, match="held by Other: not approved"):
        here.release_campaign(folder)
    # out of the queue and opened again: still held
    for job in list(here.jobs):
        here.remove(job)
    assert json.loads(store.read_text())["campaigns"][folder]["by"] == "Other"
    here.open_campaign(folder)
    assert here.held[folder] == "not approved" and here.kept_by(folder) == "Other"
    other = Other.load(store, programs=Programs(None, None, None))
    other.release_campaign(folder)
    again = RunQueue.load(store)
    assert folder not in again.held and again.kept_by(folder) == ""
    again.hold_campaign(folder)  # a pause is for everybody
    again.release_campaign(folder)
