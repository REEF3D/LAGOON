# Architect: Hans Bihs
"""The Run mode's queue (lagoonviz.core.runs): runs started up to the cores, DIVEMesh
first where the grid is missing, detached (found again by a new queue), progress
from REEF3D's output, stop, failure in words. With stand-in programs: shell scripts
that act as DIVEMesh, REEF3D and mpirun."""

import json
import os
import shutil
import subprocess
import sys
import threading
import time

import pytest

from lagoonviz.core.nwt import Recipe
from lagoonviz.core.runs import (
    Job,
    Machine,
    Programs,
    RunQueue,
    _commands,
    find_reef3d,
    has_results,
)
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
    mpirun = _program(
        bin_ / "mpirun",
        'if [ "$1" = --version ]; then echo "mpirun (Open MPI) 5.0"; exit; fi\n'
        'while [ "$1" != -np ]; do shift; done; shift 2\nexec "$@"\n',
    )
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
    assert job.stopping
    assert _until(queue, lambda: job.state != "running")
    assert job.state == "stopped" and job.column == "Needs a look"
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
    # no programs: it waits, and says what for
    assert job.state == "waiting" and "REEF3D" in job.message and "Programs" in job.message
    assert queue.blocked == job.message
    queue.programs = programs
    queue.step()
    assert job.state == "running" and queue.blocked == ""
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


# ------------------------------------------------------------- what must not happen
def _queue(tmp_path, programs, cores=2, name="runs.json"):
    return RunQueue(tmp_path / name, programs=programs, machine=Machine(cores=cores))


def _ranks(case, n):
    for name in ("ctrl.txt", "control.txt"):
        text = (case / name).read_text()
        (case / name).write_text(text.replace("M 10 1", f"M 10 {n}"))


def test_another_programs_process_is_left_alone(tmp_path, programs):
    """After a restart of the Mac the run's process number may be another program's."""
    other = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        queue = _queue(tmp_path, programs)
        job = queue.add(_case(tmp_path))
        job.state, job.pid, job.token = "running", other.pid, "lagoon-run-gone"
        job.started = time.time() - 1000
        queue.save()
        queue.stop(job)
        time.sleep(0.2)
        assert other.poll() is None
        job.stopping = 0.0
        queue.save()
        queue.step()
        assert job.state == "failed" and "interrupted" in job.message
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


def test_two_windows_share_the_queue(tmp_path, programs, monkeypatch):
    monkeypatch.setenv("PAUSE", "0.3")
    one, two = _queue(tmp_path, programs), _queue(tmp_path, programs)
    job = one.add(_case(tmp_path))
    threads = [threading.Thread(target=q.step) for q in (one, two)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    two.step()
    assert len(two.jobs) == 1 and two.jobs[0].pid == job.pid
    assert job.log.read_text().count("LAGOON: run") == 1
    # a change in one is seen in the other, and neither loses the other's
    second = two.add(_case(tmp_path, "b"))
    one.pause(True)
    assert [j.id for j in one.jobs] == [job.id, second.id]
    two.step()
    assert two.paused and second.state == "waiting"
    two.stop(two.jobs[0])
    assert _until(one, lambda: job.state == "stopped")


def test_a_damaged_queue_is_kept_aside(tmp_path, programs):
    queue = _queue(tmp_path, programs)
    queue.add(_case(tmp_path))
    queue.add(_case(tmp_path, "b"))  # (the file before this one is the .bak)
    store = tmp_path / "runs.json"
    store.write_text(store.read_text()[:100])
    again = RunQueue.load(store, programs=programs, machine=Machine(cores=2))
    assert [j.name for j in again.jobs] == ["flume"]
    again.save()
    assert len(list(tmp_path.glob("runs-damaged-*.json"))) == 1


def test_the_files_as_they_are_at_the_start(tmp_path, programs):
    queue = _queue(tmp_path, programs)
    queue.pause(True)
    case = _case(tmp_path)
    job = queue.add(case)
    assert job.processes == 1
    _ranks(case, 2)
    queue.pause(False)
    queue.step()
    assert job.processes == 2 and "-np 2 " in (case / "LAGOON_Run" / "run.sh").read_text()
    assert _until(queue, lambda: job.state != "running") and job.state == "done"
    # more than the Mac has: said, not tried
    big = _case(tmp_path, "big8")
    _ranks(big, 8)
    job = queue.add(big)
    queue.step()
    assert job.state == "failed" and "8 processes" in job.message and "2 cores" in job.message
    # a folder that is gone
    gone = queue.add(_case(tmp_path, "gone"))
    shutil.rmtree(gone.folder)
    queue.step()
    assert gone.state == "failed" and "is not there" in gone.message


def test_the_end_is_when_it_ended(tmp_path, programs):
    """A run that ended while LAGOON was closed: not when LAGOON opened again."""
    queue = _queue(tmp_path, programs)
    job = queue.add(_case(tmp_path))
    queue.step()
    exit_file = job.run_folder / "exit"
    start = time.time()
    while not exit_file.is_file() and time.time() - start < 20:
        time.sleep(0.05)
    ended = exit_file.stat().st_mtime
    time.sleep(1.0)
    again = _queue(tmp_path, programs)
    again.step()
    assert again.jobs[0].state == "done" and abs(again.jobs[0].ended - ended) < 0.1


@pytest.mark.parametrize(
    "said, words",
    [
        ("!!! EMERGENCY STOP  --  velocities exceeding critical value N 61  !!!", "N 61"),
        ("There are not enough slots available in the system", "fewer cores"),
        ("write: No space left on device", "disk is full"),
        ("mpirun noticed that process 0 exited on signal 11 (Segmentation fault)", "crashed"),
        # REEF3D's own messages, as it stops with them
        (
            "!!! 6DOF: X 180 1 reads the hull from floating.stl, the file cannot be opened !!!\n\n"
            "-----------------------\nPrimary job  terminated normally, but 1 process returned",
            "stopped (code 1): 6DOF: X 180 1 reads the hull from floating.stl",
        ),
        ("X 340: fish_forces.dat not found", "X 340: fish_forces.dat not found"),
        ("!!! a warning at the start !!!\nsimtime: 1.5", "see its output"),
    ],
)
def test_why_in_words(tmp_path, programs, said, words):
    programs.reef3d.write_text(f"#!/bin/sh\necho '{said}'\nexit 1\n")
    queue = _queue(tmp_path, programs)
    job = queue.add(_case(tmp_path))
    assert _until(queue, lambda: job.state not in ("waiting", "running"))
    assert job.state == "failed" and words in job.message


def test_a_run_that_does_not_heed_the_stop_is_killed(tmp_path, programs, monkeypatch):
    monkeypatch.setattr("lagoonviz.core.runs.STOP_GRACE", 0.5)
    programs.reef3d.write_text(
        "#!/bin/sh\ntrap '' TERM\necho deaf\nwhile true; do sleep 0.1; done\n"
    )
    queue = _queue(tmp_path, programs)
    job = queue.add(_case(tmp_path))
    queue.step()
    assert _until(queue, lambda: "deaf" in queue.log_tail(job))
    start = time.time()
    queue.stop(job)
    assert time.time() - start < 0.5  # it does not wait
    deaf = [pid for pid, _command in job.tree]
    assert deaf
    assert _until(queue, lambda: job.state == "stopped")
    assert _commands(deaf) == {os.getpid(): _commands(deaf)[os.getpid()]}  # all gone


def test_run_again_does_not_show_the_run_before(tmp_path, programs, monkeypatch):
    queue = _queue(tmp_path, programs)
    job = queue.add(_case(tmp_path))
    assert _until(queue, lambda: job.state == "done")
    programs.reef3d.write_text("#!/bin/sh\nsleep 0.6\n")
    queue.retry(job)
    queue.step()
    assert job.state == "running" and queue.progress(job).fraction is None
    assert _until(queue, lambda: job.state == "done")
    assert "simtime" in (job.run_folder / "run-before.log").read_text()


def test_order_limit_and_clearing(tmp_path, programs):
    queue = _queue(tmp_path, programs, cores=8)
    queue.pause(True)
    a, b, c = (queue.add(_case(tmp_path, n)) for n in "abc")
    assert queue.add(b.case) is b  # one card per folder
    queue.move(c, 0)
    assert [j.name for j in queue.jobs] == ["c", "a", "b"]
    queue.limit_cores(1)
    queue.pause(False)
    queue.step()
    assert [j.name for j in queue.in_column("Running")] == ["c"]
    with pytest.raises(ValueError):
        queue.remove(c)
    assert _until(queue, lambda: len(queue.in_column("Done")) == 3)
    assert queue.clear_done() == 3 and queue.jobs == [] and queue.idle
    fast = Machine(cores=12, fast_cores=8)
    assert RunQueue(tmp_path / "x.json", programs=programs, machine=fast).cores == 8


def test_a_gauge_of_this_run(tmp_path, programs):
    queue = _queue(tmp_path, programs)
    job = queue.add(_case(tmp_path))
    folder = job.folder / "REEF3D_NHFLOW_WSF"
    folder.mkdir()
    assert not has_results(job.folder)
    # as REEF3D writes it: the gauges' places, then a line per time step
    head = "number of gauges:  3\n\nx_coord     y_coord\n1\t 7.302\t 0.01\n2\t 15.65\t 0.01\n"
    head += "3\t 23.99\t 0.01\n\n\ntime\tP1\tP2\tP3\n\n"
    rows = "\n".join(f"{0.1 * i:.2f}\t0\t{0.01 * i:.3f}\t0\t" for i in range(20))
    (folder / "REEF3D-NHFLOW-WSF-HG.dat").write_text(head + rows + "\n2.0\t0")
    assert has_results(job.folder)
    job.started = time.time() - 5
    name, times, eta = queue.gauge(job)
    assert (
        name == "wave gauge 2 at x 15.65 m" and len(times) == 20 and eta[-1] == pytest.approx(0.19)
    )
    job.started = time.time() + 5  # an earlier run's file
    assert queue.gauge(job) is None


# ------------------------------------------------------------- post-processing
def _tank(folder, **how):
    from nwt_fixtures import regular_tank

    return regular_tank(folder, **how)


def test_post_processing_after_a_run(tmp_path, programs):
    """Every run done is analysed when the queue says so, one at a time; a run that ran
    elsewhere is added without running it; one with nothing to analyse says why."""
    store = tmp_path / "runs.json"
    queue = RunQueue(store, programs=programs, machine=Machine(cores=4))
    queue.set_post(Recipe(times=[], period=2.0), after=True)
    tank = queue.add_finished(_tank(tmp_path / "tank"))
    assert tank.state == "done" and tank.post == ""
    assert queue.post_process(tank) == 1 and not queue.idle
    assert not (tmp_path / "tank" / "LAGOON_Run" / "run.sh").exists()
    run = queue.add(_case(tmp_path))  # the stand-in REEF3D writes no gauges
    seen = []

    def ended():
        seen.extend(queue.posted)
        assert sum(j.post == "running" for j in queue.jobs) <= 1
        return tank.post == "done" and run.post == "failed"

    assert _until(queue, ended, timeout=90.0), (tank.post_message, run.post_message)
    assert run.state == "done"  # the run itself went well
    assert "no wave gauges" in run.post_message
    assert queue.result(tank).reflection["Kr"] == pytest.approx(0.2, abs=0.01)
    assert queue.result(run) is None
    assert {j.id for j in seen} == {tank.id, run.id} and queue.idle
    again = RunQueue.load(store, programs=programs, machine=Machine(cores=4))
    assert again.post_after and again.recipe.period == 2.0
    assert again.get(tank.id).post == "done"
    queue.retry(run)
    assert run.post == ""  # (it runs again: the numbers were the run before's)


def test_post_processing_goes_on_without_lagoon(tmp_path, programs):
    store = tmp_path / "runs.json"
    queue = RunQueue(store, programs=programs, machine=Machine(cores=2))
    queue.set_post(Recipe(times=[]))
    job = queue.add_finished(_tank(tmp_path / "tank"))
    queue.post_process(job)
    queue.step()
    assert job.post == "running" and queue.post_process(job) == 0
    # another window sees it run, and starts none beside it
    other = RunQueue.load(store, programs=programs, machine=Machine(cores=2))
    second = other.add_finished(_tank(tmp_path / "second"))
    other.post_process(second)
    other.step()
    assert other.get(job.id).post == "running" and second.post == "waiting"
    queue._posts.pop(job.id).wait(timeout=60)
    found = other.get(job.id)
    assert _until(other, lambda: found.post == "done" and second.post == "done", 60.0)


def test_a_post_processing_that_hangs_is_ended(tmp_path, programs, monkeypatch):
    from lagoonviz.core import runs

    monkeypatch.setattr(runs, "post_command", lambda: ["/bin/sh", "-c", "sleep 60; true", "x"])
    queue = RunQueue(tmp_path / "runs.json", programs=programs, machine=Machine(cores=2))
    jobs = [queue.add_finished(_tank(tmp_path / name)) for name in "abc"]
    assert queue.post_process(*jobs) == 3
    queue.step()
    pid = jobs[0].post_pid
    assert jobs[0].post_token in _commands({pid})[pid]
    monkeypatch.setattr(runs, "POST_LIMIT", 0.0)
    queue.step()
    assert jobs[0].post == "failed" and "without a result" in jobs[0].post_message
    assert jobs[0] in queue.posted and pid not in _commands({pid})
    monkeypatch.setattr(runs, "POST_LIMIT", 60.0)
    # taken out while it runs: ended with it
    assert jobs[1].post == "running"
    pid = jobs[1].post_pid
    assert queue.clear_done() == 1  # (those in line stay)
    queue.remove(jobs[1])
    assert pid not in _commands({pid})
    assert queue.stop_posts() == 1 and jobs[2].post == "" and queue.idle


def test_results_that_are_none(tmp_path, programs):
    queue = RunQueue(tmp_path / "runs.json", programs=programs, machine=Machine(cores=2))
    with pytest.raises(ValueError, match="no results"):
        queue.add_finished(_case(tmp_path))
    with pytest.raises(FileNotFoundError):
        queue.add_finished(tmp_path)
    assert queue.jobs == []
    # damaged settings do not take the queue with them
    job = queue.add(_case(tmp_path, "b"))
    data = json.loads((tmp_path / "runs.json").read_text())
    data["post"] = {"after": True, "recipe": {"times": ["soon"]}}
    (tmp_path / "runs.json").write_text(json.dumps(data))
    again = RunQueue.load(tmp_path / "runs.json", programs=programs, machine=Machine(cores=2))
    assert again.get(job.id) and again.recipe == Recipe() and again.post_after


def test_a_case_post_processed_before_counts(tmp_path, programs):
    from lagoonviz.render.post import post_process

    case = _tank(tmp_path / "tank")
    post_process(case, Recipe(times=[]))
    queue = RunQueue(tmp_path / "runs.json", programs=programs, machine=Machine(cores=2))
    job = queue.add_finished(case)
    assert job.post == "done" and queue.result(job).reflection["Kr"] > 0.15
    assert queue.add_finished(case) is job
