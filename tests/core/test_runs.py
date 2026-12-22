# Architect: Hans Bihs
"""The Run mode's queue (lagoonviz.core.runs): runs started up to the cores, DIVEMesh
first where the grid is missing, detached (found again by a new queue), progress
from REEF3D's output, stop, failure in words. With stand-in programs: shell scripts
that act as DIVEMesh, REEF3D and mpirun."""

import json
import os
import sys
import time

import pytest

from lagoonviz.core.runs import Job, Machine, Programs, RunQueue, find_reef3d
from lagoonviz.core.scenarios import WaveFlume

pytestmark = pytest.mark.skipif(sys.platform.startswith("win"), reason="shell scripts")


def _program(path, body):
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return path


@pytest.fixture
def programs(tmp_path):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    divemesh = _program(
        bin_ / "DiveMESH",
        "mkdir -p DIVEMesh_Grid; touch DIVEMesh_Grid/grid-000001.dat; echo grid made\n",
    )
    # REEF3D: prints simtime lines up to N 41 (STEPS steps), exit code from FAIL
    reef3d = _program(
        bin_ / "REEF3D",
        "steps=${STEPS:-5}; i=1\n"
        'while [ $i -le $steps ]; do echo "------"; echo $i; '
        'echo "simtime: $(awk "BEGIN {print $i * 10 / $steps}")"; sleep ${PAUSE:-0.05}; '
        "i=$((i+1)); done\n"
        "exit ${FAIL:-0}\n",
    )
    mpirun = _program(bin_ / "mpirun", 'shift 2\nexec "$@"\n')
    return Programs(reef3d, divemesh, mpirun)


def _case(tmp_path, name="flume", end=10.0):
    folder = WaveFlume().write(tmp_path / name)
    text = (folder / "ctrl.txt").read_text()
    text = "\n".join(line for line in text.splitlines() if not line.startswith("N 41"))
    (folder / "ctrl.txt").write_text(text + f"\nN 41 {end}\n")
    return folder


def _until(queue, done, timeout=20.0):
    start = time.time()
    while time.time() - start < timeout:
        queue.step()
        if done():
            return True
        time.sleep(0.05)
    return False


def test_a_run_from_the_grid_to_the_end(tmp_path, programs):
    queue = RunQueue(tmp_path / "runs.json", programs=programs, machine=Machine(cores=4))
    case = _case(tmp_path)
    job = queue.add(case)
    assert job.state == "waiting" and job.solver == "NHFLOW" and job.cells == 2800
    queue.step()
    assert job.state == "running" and job.pid
    assert _until(queue, lambda: job.state != "running")
    assert job.state == "done", job.message
    assert (case / "DIVEMesh_Grid" / "grid-000001.dat").is_file()  # DIVEMesh ran first
    log = job.log.read_text()
    assert "grid made" in log and "LAGOON: ended with code 0" in log
    seen = queue.progress(job)
    assert seen.time == pytest.approx(10.0) and seen.fraction == 1.0
    # the queue is kept
    data = json.loads((tmp_path / "runs.json").read_text())
    assert data["jobs"][0]["state"] == "done"


def test_up_to_the_cores(tmp_path, programs, monkeypatch):
    monkeypatch.setenv("PAUSE", "0.2")
    queue = RunQueue(tmp_path / "runs.json", programs=programs, machine=Machine(cores=1))
    first, second = queue.add(_case(tmp_path, "a")), queue.add(_case(tmp_path, "b"))
    queue.step()
    assert first.state == "running" and second.state == "waiting"
    assert queue.busy_cores() == 1
    assert _until(queue, lambda: second.state == "running")
    assert first.state == "done"
    assert _until(queue, lambda: second.state == "done")


def test_stop_and_retry(tmp_path, programs, monkeypatch):
    monkeypatch.setenv("STEPS", "400")
    monkeypatch.setenv("PAUSE", "0.05")
    queue = RunQueue(tmp_path / "runs.json", programs=programs, machine=Machine(cores=2))
    job = queue.add(_case(tmp_path))
    queue.step()
    assert _until(queue, lambda: (queue.progress(job).time or 0) > 0)
    pid = job.pid
    queue.stop(job)
    assert job.state == "stopped" and job.column == "Needs a look"
    time.sleep(0.3)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    queue.retry(job)
    assert job.state == "waiting" and job.message == ""


def test_a_failed_run_says_why(tmp_path, programs, monkeypatch):
    monkeypatch.setenv("FAIL", "3")
    queue = RunQueue(tmp_path / "runs.json", programs=programs, machine=Machine(cores=2))
    job = queue.add(_case(tmp_path))
    assert _until(queue, lambda: job.state not in ("waiting", "running"))
    assert job.state == "failed" and job.exit_code == 3
    assert "REEF3D stopped (code 3)" in job.message


def test_a_run_goes_on_without_lagoon(tmp_path, programs, monkeypatch):
    """The queue is closed while a run goes on; a new queue finds it and follows it."""
    monkeypatch.setenv("PAUSE", "0.2")
    store = tmp_path / "runs.json"
    queue = RunQueue(store, programs=programs, machine=Machine(cores=2))
    job = queue.add(_case(tmp_path))
    queue.step()
    assert job.state == "running"
    del queue
    again = RunQueue.load(store, programs=programs, machine=Machine(cores=2))
    found = again.get(job.id)
    assert found.state == "running"
    assert _until(again, lambda: found.state != "running")
    assert found.state == "done"


def test_what_stops_a_run_before_it_starts(tmp_path, programs):
    queue = RunQueue(tmp_path / "runs.json", programs=Programs(), machine=Machine(cores=2))
    job = queue.add(_case(tmp_path))
    queue.step()
    assert job.state == "failed" and "REEF3D" in job.message and "Programs" in job.message
    # an error of the input files (M 10 differs between the files)
    queue = RunQueue(tmp_path / "runs2.json", programs=programs, machine=Machine(cores=2))
    case = _case(tmp_path, "bad")
    (case / "control.txt").write_text(
        (case / "control.txt").read_text().replace("M 10 1", "M 10 2")
    )
    job = queue.add(case)
    queue.step()
    assert job.state == "failed" and "M 10" in job.message


def test_the_programs_are_found(tmp_path, monkeypatch, programs):
    monkeypatch.setenv("LAGOON_REEF3D", str(programs.reef3d))
    assert find_reef3d() == programs.reef3d
    assert find_reef3d(programs.reef3d) == programs.reef3d
    assert Programs(programs.reef3d).missing(4) == ["mpirun"]
    assert Programs(programs.reef3d).missing(1, grid=True) == ["DIVEMesh"]


def test_a_job_keeps_its_fields():
    job = Job("/x/flume", name="flume", processes=4)
    assert job.column == "Waiting" and job.log.name == "run.log"
