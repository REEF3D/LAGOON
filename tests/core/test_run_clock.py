# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The Run mode's queue: runs at a set time or by night, ended once they have settled,
going on from REEF3D's checkpoint."""

import json
import math
import os
import time

import numpy as np
import pytest
from test_runs import _case, _program, _queue, _until, programs, pytestmark  # noqa: F401

from lagoonviz.core import runs
from lagoonviz.core.data.controlfile import ControlFile
from lagoonviz.core.input_check import check_case
from lagoonviz.core.runs import KEEP, RunQueue
from lagoonviz.core.scenarios import DecayTest, FloatingBox, IrregularWaves, OpenChannel, WaveFlume
from lagoonviz.core.steady import can_settle, settled


# ======================================================================== the clock
def _at(hour, minute=0, day=24):
    return time.mktime((2026, 12, day, hour, minute, 0, 0, 0, -1))


def test_when_the_clock_opens(tmp_path, programs):  # noqa: F811
    queue = _queue(tmp_path, programs)
    assert queue.opens(_at(12)) == 0
    queue.start_at(_at(22))
    assert queue.opens(_at(12)) == _at(22) and queue.opens(_at(22, 1)) == 0
    queue.start_at(0)
    queue.only_between(20 * 60, 7 * 60)  # over midnight
    assert queue.opens(_at(12)) == _at(20)
    assert queue.opens(_at(23)) == 0 and queue.opens(_at(6, 59)) == 0
    assert queue.opens(_at(7)) == _at(20)
    queue.only_between(9 * 60, 17 * 60)
    assert queue.opens(_at(12)) == 0 and queue.opens(_at(18)) == _at(9, day=25)
    assert queue.opens(_at(8)) == _at(9)
    # both: at the set time, or the first hours after it
    queue.start_at(_at(18))
    assert queue.opens(_at(12)) == _at(9, day=25)
    again = RunQueue.load(tmp_path / "runs.json", programs=programs)
    assert again.hours == [540, 1020] and again.not_before == _at(18)


def test_nothing_starts_before_its_time(tmp_path, programs):  # noqa: F811
    queue = _queue(tmp_path, programs)
    first, second = queue.add(_case(tmp_path, "a")), queue.add(_case(tmp_path, "b"))
    queue.start_at(time.time() + 3600)
    queue.step()
    assert (first.state, second.state) == ("waiting", "waiting")
    queue.start_at(0)
    queue.postpone(first, time.time() + 3600)
    assert _until(queue, lambda: second.state == "done")
    assert first.state == "waiting"  # the others go past it
    queue.postpone(first, time.time() - 1)
    assert _until(queue, lambda: first.state == "done")


def test_a_store_of_an_older_lagoon_reads(tmp_path, programs):  # noqa: F811
    queue = _queue(tmp_path, programs)
    queue.add(_case(tmp_path))
    data = json.loads(queue.store.read_text())
    del data["clock"], data["checkpoints"]
    for job in data["jobs"]:
        for name in ("not_before", "steady", "settled", "saving", "model", "model_solver"):
            del job[name]
    queue.store.write_text(json.dumps(data))
    old = RunQueue.load(queue.store, programs=programs)
    assert len(old.jobs) == 1 and old.keep_checkpoints and not old.opens()


# ======================================================================== going on
SAVES = """
start=1
if grep -q '^I 45 1' ctrl.txt; then start=$(($(cat REEF3D_Checkpoint/latest) + 1)); fi
end=$(grep '^N 41' ctrl.txt | awk '{print $3}')
save() { mkdir -p REEF3D_Checkpoint; echo $i > REEF3D_Checkpoint/latest; }
trap 'save; echo saved; exit 0' USR1
i=$start
while [ $i -le ${end%.*} ]; do echo ------; echo $i; echo "simtime: $i"; sleep ${PAUSE:-0.02}
i=$((i+1)); done
i=$((i-1)); grep -q '^P 48' ctrl.txt && save
exit 0
"""


def test_a_run_goes_on(tmp_path, programs):  # noqa: F811
    _program(programs.reef3d, SAVES)
    queue = _queue(tmp_path, programs)
    folder = _case(tmp_path, end=5)
    job = queue.add(folder)
    assert _until(queue, lambda: job.state == "done")
    ctrl = ControlFile.read(folder / "ctrl.txt")
    assert KEEP in ctrl.text() and job.can_go_on
    assert not [p for p in check_case(folder).errors if "P 48" in p.message]
    with pytest.raises(ValueError, match="at 5 s already"):
        queue.go_on(job, 4)
    with pytest.raises(ValueError, match="reached its end time"):
        queue.go_on(job)
    queue.go_on(job, 8)
    assert "I 45 1" in (folder / "ctrl.txt").read_text()
    assert _until(queue, lambda: job.state == "done")
    log = job.log.read_text()
    assert "simtime: 6" in log and "simtime: 5\n" not in log and "simtime: 8" in log
    text = (folder / "ctrl.txt").read_text()
    assert "I 45" not in text and "N 41 8" in text and text.count("P 48") == 1
    # run again: from the beginning, also when it was to go on
    queue.go_on(job, 9)
    queue.remove(job)
    again = queue.add(folder)
    again.state = "stopped"
    queue.retry(again)
    assert "I 45" not in (folder / "ctrl.txt").read_text()


def test_a_stop_saves_where_it_is(tmp_path, programs, monkeypatch):  # noqa: F811
    monkeypatch.setenv("PAUSE", "0.1")
    _program(programs.reef3d, SAVES)
    queue = _queue(tmp_path, programs)
    folder = _case(tmp_path, end=500)
    job = queue.add(folder)
    assert _until(queue, lambda: "simtime: 3" in queue.log_tail(job))
    assert queue.saves(job)
    queue.stop(job)
    assert job.saving and "saves" in job.message
    assert _until(queue, lambda: job.state == "stopped")
    assert "saved" in job.log.read_text() and job.can_go_on
    assert (job.run_folder / "exit").read_text().startswith("130")  # not taken for finished
    queue.go_on(job)
    assert _until(queue, lambda: "simtime:" in queue.log_tail(job))
    queue.stop(job)
    assert _until(queue, lambda: job.state == "stopped")


def test_a_second_stop_does_not_wait(tmp_path, programs):  # noqa: F811
    """In a step that takes long REEF3D does not come to saving."""
    _program(programs.reef3d, "trap '' USR1\necho busy\nwhile true; do sleep 0.1; done\n")
    queue = _queue(tmp_path, programs)
    job = queue.add(_case(tmp_path))
    assert _until(queue, lambda: "busy" in queue.log_tail(job))
    queue.stop(job)
    assert job.saving
    queue.step()
    assert job.state == "running"
    queue.stop(job)
    assert not job.saving
    assert _until(queue, lambda: job.state == "stopped")


def test_without_checkpoints_as_before(tmp_path, programs):  # noqa: F811
    queue = _queue(tmp_path, programs)
    queue.keep_checkpoints = False
    folder = _case(tmp_path)
    before = (folder / "ctrl.txt").read_text()
    job = queue.add(folder)
    assert _until(queue, lambda: job.state == "done")
    assert (folder / "ctrl.txt").read_text() == before and not job.can_go_on
    with pytest.raises(ValueError, match="no checkpoint"):
        queue.go_on(job, 99)
    queue.keep_checkpoints = True  # the runs of a campaign take no room for one
    (other,) = queue.add_many([_case(tmp_path, "b")], tmp_path)
    assert _until(queue, lambda: other.state == "done")
    assert "P 48" not in (other.folder / "ctrl.txt").read_text()


# ======================================================================== settled
def _write_gauges(folder, end, height=lambda t: 0.1, period=2.0, solver="NHFLOW"):
    x = [v[0] for v in ControlFile.read(folder / "ctrl.txt").all("P 51")]
    t = np.arange(0.0, end, 0.05)
    eta = 0.5 * height(t) * np.cos(2 * math.pi * t / period)
    head = f"number of gauges:  {len(x)}\n\nx_coord     y_coord\n"
    head += "".join(f"{k}\t {v}\t 0.05\n" for k, v in enumerate(x, 1))
    place = folder / f"REEF3D_{solver}_WSF"
    place.mkdir(exist_ok=True)
    names = "\t".join(f"P{k}" for k in range(1, len(x) + 1))
    np.savetxt(
        place / f"REEF3D-{solver}-WSF-HG.dat", np.column_stack([t, *[eta] * len(x)]),
        fmt="%.6g", delimiter="\t", header=f"{head}\n\ntime\t{names}\n", comments="",
    )  # fmt: skip


def test_when_waves_have_settled(tmp_path):
    folder = WaveFlume().write(tmp_path / "flume")
    _write_gauges(folder, 15.0)
    assert settled(folder) == (False, "the waves have not passed the last gauge long enough")
    _write_gauges(folder, 60.0)
    yes, why = settled(folder)
    assert yes and "3 gauges" in why
    _write_gauges(folder, 60.0, lambda t: 0.1 * t / 60)  # still growing
    yes, why = settled(folder)
    assert not yes and "still changes by" in why
    assert settled(folder, tolerance=30.0)[0]


def test_what_cannot_settle(tmp_path):
    for number, (scenario, words) in enumerate(
        (
            (IrregularWaves(), "irregular"),
            (DecayTest(), "comes to rest"),
            (FloatingBox(), ""),
            (OpenChannel(), ""),
        )
    ):
        said = can_settle(scenario.write(tmp_path / str(number)))
        assert words in said and bool(words) == bool(said)


def test_a_settled_run_is_ended_and_counts_as_finished(tmp_path, programs, monkeypatch):  # noqa: F811
    monkeypatch.setenv("PAUSE", "0.1")
    monkeypatch.setattr(runs, "LOOK_EVERY", 0.0)
    _program(programs.reef3d, SAVES)
    queue = _queue(tmp_path, programs)
    folder = _case(tmp_path, end=500)
    (job,) = queue.add_many([folder], tmp_path)
    queue.until_steady(job)
    assert _until(queue, lambda: "simtime: 3" in queue.log_tail(job))
    assert job.state == "running"  # no gauges yet: it goes on
    _write_gauges(folder, 60.0)
    os.utime(folder / "REEF3D_NHFLOW_WSF")
    assert _until(queue, lambda: job.state != "running")
    assert job.state == "done" and job.message.startswith("steady: its 3 gauges")
    assert (job.run_folder / "exit").read_text().split() == ["0", "steady"]
    assert not (folder / "REEF3D_Checkpoint").exists()  # (of a campaign: it takes room)
