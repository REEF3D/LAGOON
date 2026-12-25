# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Coupled runs (core.coupling): found, checked, made, one job in the queue."""

import sys

import pytest

from lagoonviz.core import Session
from lagoonviz.core.coupling import (
    CouplingSpec,
    check_coupled,
    coupled_above,
    model_folders,
    read_coupled,
)
from lagoonviz.core.data.controlfile import ControlFile
from lagoonviz.core.input_check import check_case
from lagoonviz.core.runs import Machine, Programs, RunQueue
from lagoonviz.core.scenarios import SCENARIOS


@pytest.fixture
def flume(tmp_path):
    scenario = SCENARIOS["wave_flume"](
        solver="FNPF", depth=1.0, height=0.1, period=1.6, duration=12.0
    )
    return scenario.write(tmp_path / "flume")


def _levels(found):
    return [f.level for f in found]


def test_a_box_in_a_flume_fits_and_leaves_the_flume_alone(flume, tmp_path):
    before = (flume / "ctrl.txt").read_text()
    spec = CouplingSpec(flume)
    assert spec.findings() == []
    folder = spec.write(tmp_path / "coupled")
    assert (flume / "ctrl.txt").read_text() == before
    coupled = read_coupled(folder)
    assert [(m.name, m.solver, m.source) for m in coupled.models] == [
        ("fnpf", "FNPF", None),
        ("cfd", "CFD", 0),
    ]
    assert coupled.label == "FNPF + CFD" and coupled.processes == 2
    assert check_coupled(coupled) == []
    fnpf, cfd = coupled.models
    low, high = spec.free()
    assert low <= cfd.domain[0] < cfd.domain[1] <= high
    # FNPF outlives the box, and has gauges where the box has its
    assert fnpf.end > cfd.end
    places = {tuple(v)[0] for v in cfd.ctrl.all("P 51")}
    assert places and places <= {tuple(v)[0] for v in fnpf.ctrl.all("P 51")}
    assert coupled.command() == ("mpirun -np 1 -wdir fnpf REEF3D : -np 1 -wdir cfd REEF3D")
    # nothing the catalog of commands does not know
    for model in coupled.models:
        problems = [p for p in check_case(model.folder).problems if p.where != "DIVEMesh_Grid"]
        assert [p for p in problems if p.level == "error"] == []


def test_the_bed_and_the_structures_come_along(flume, tmp_path):
    control = ControlFile.read(flume / "control.txt")
    control.add("S 61", [9.0, 20.0, -1.0, 1.0, 0.0, 0.4])
    control.write()
    folder = CouplingSpec(flume).write(tmp_path / "coupled")
    assert ControlFile.read(folder / "cfd" / "control.txt").values("S 61")[:2] == [9.0, 20.0]


def test_a_hot_start_and_the_way_back(flume, tmp_path):
    spec = CouplingSpec(flume, start=8.0, duration=5.0, two_way=True, width=0.5, side_zones=0.1)
    assert spec.findings() == []
    folder = spec.write(tmp_path / "coupled")
    ctrl = ControlFile.read(folder / "cfd" / "ctrl.txt")
    assert ctrl.values("I 241") == [8.0] and ctrl.int("I 30") == 1
    box, (domain, cells) = ctrl.values("I 244"), spec.grid()
    s = spec.suggested()
    assert domain[0] + s.zone_in < box[0] < box[1] < domain[1] - s.zone_out
    assert cells[1] > 1 and len(ctrl.all("B 520")) == 3  # x end and both sides
    assert ControlFile.read(folder / "fnpf" / "ctrl.txt").value("N 41") > 13.0


def test_what_does_not_fit_is_said(flume, tmp_path):
    beyond = CouplingSpec(flume, x_start=20.0, x_end=60.0)
    assert "error" in _levels(beyond.findings())
    with pytest.raises(ValueError, match="reaches from x 20"):
        beyond.write(tmp_path / "beyond")
    assert not (tmp_path / "beyond").exists()
    early = CouplingSpec(flume, x_start=1.0, x_end=14.0)
    assert any("generation zone" in f.message for f in early.findings())
    folder = CouplingSpec(flume).write(tmp_path / "coupled")
    ctrl = ControlFile.read(folder / "cfd" / "ctrl.txt")
    ctrl.set("F 60", [0.9])
    ctrl.set("N 41", [99.0])
    ctrl.write()
    found = check_coupled(read_coupled(folder))
    assert [f.level for f in found if "still water" in f.message] == ["error"]
    assert [f.level for f in found if "last state is held" in f.message] == ["warning"]
    # the same in the check of the model itself
    assert any("still water" in p.message for p in check_case(folder / "cfd").errors)
    with pytest.raises(FileExistsError):
        CouplingSpec(flume).write(folder)


def test_only_an_fnpf_case_with_waves_will_do(tmp_path):
    cfd = SCENARIOS["wave_flume"](solver="CFD").write(tmp_path / "cfd_flume")
    with pytest.raises(ValueError, match="not for FNPF"):
        CouplingSpec(cfd)


def test_the_order_is_that_of_run_sh_and_chains_are_read(flume, tmp_path):
    folder = CouplingSpec(flume).write(tmp_path / "coupled")
    script = folder / "run.sh"
    script.write_text("mpirun -np 1 -wdir cfd REEF3D : -np 1 -wdir fnpf REEF3D\n")
    coupled = read_coupled(folder)
    assert [m.name for m in coupled.models] == ["cfd", "fnpf"]
    assert coupled.models[0].source == 1 and coupled.main.name == "cfd"
    ctrl = ControlFile.read(folder / "cfd" / "ctrl.txt")
    ctrl.add("I 246", [0])  # itself
    ctrl.write()
    assert "error" in _levels(check_coupled(read_coupled(folder)))


def test_a_model_alone_cannot_run(flume, tmp_path):
    folder = CouplingSpec(flume).write(tmp_path / "coupled")
    assert coupled_above(folder / "cfd") == folder and model_folders(flume) == []
    alone = tmp_path / "elsewhere" / "alone"
    alone.parent.mkdir()
    (folder / "cfd").rename(alone)
    assert coupled_above(alone) is None
    assert any("B 92" in p.where for p in check_case(alone).errors)
    # beside other cases that are no model of a coupled run: a folder of cases
    SCENARIOS["wave_flume"](solver="NHFLOW").write(alone.parent / "other")
    SCENARIOS["wave_flume"](solver="FNPF").write(alone.parent / "waves")
    assert coupled_above(alone) is None


def test_open_case_opens_all_models(flume, tmp_path):
    folder = CouplingSpec(flume).write(tmp_path / "coupled")
    session = Session()
    main = session.open_case(folder)
    folders = {session.data.case_folder(i.id).name for i in session.scene if i.kind == "case"}
    assert folders == {"fnpf", "cfd"}
    assert session.data.case_folder(main).name == "cfd"


@pytest.mark.skipif(sys.platform == "win32", reason="the Run mode is for macOS and Linux")
def test_a_coupled_run_is_one_job(flume, tmp_path):
    import time

    tools = tmp_path / "tools"
    tools.mkdir()

    def tool(name, text):
        path = tools / name
        path.write_text("#!/bin/sh\n" + text)
        path.chmod(0o755)
        return path

    grid = tool("DiveMESH", "mkdir -p DIVEMesh_Grid; touch DIVEMesh_Grid/grid-000001.dat\n")
    mpirun = tool(
        "mpirun", '[ "$1" = --version ] && exit 0\necho "called: $*"\nls */DIVEMesh_Grid\n'
    )
    reef3d = tool("REEF3D", "")
    folder = CouplingSpec(flume).write(tmp_path / "coupled")
    queue = RunQueue(
        tmp_path / "runs.json", Programs(reef3d, grid, mpirun), Machine("Test", cores=2)
    )
    job = queue.add(folder / "cfd")  # one of its models: the whole run
    assert job.folder == folder.resolve() and job.results.name == "cfd"
    assert (job.solver, job.processes, job.model_solver) == ("FNPF + CFD", 2, "CFD")
    assert queue.add(folder) is job
    for _ in range(100):
        queue.step()
        if job.state not in ("waiting", "running"):
            break
        time.sleep(0.05)
    assert (job.state, job.message) == ("done", "")
    log = job.log.read_text()
    assert f"called: -np 1 -wdir fnpf {reef3d} : -np 1 -wdir cfd {reef3d}" in log
    assert log.count("grid-000001.dat") == 2
    again = RunQueue.load(tmp_path / "runs.json")
    assert again.jobs[0].model == "cfd"


def test_no_campaign_of_a_model_of_a_coupled_run(flume, tmp_path):
    from lagoonviz.core.campaigns import Campaign

    folder = CouplingSpec(flume).write(tmp_path / "coupled")
    with pytest.raises(ValueError, match="coupled run"):
        Campaign(folder / "cfd")
