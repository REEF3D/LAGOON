# Architect: Hans Bihs
"""A runtime-coupled FNPF-CFD run on one clock: the CFD (ctrl.txt B 92 62) counts its
time from 0 where FNPF is at I 241; LAGOON shifts its outputs, time series and free
surface lines by I 241 (the case's *Clock*). Before it starts the CFD shows its
first output (the still water it starts from) and its geometry (DIVEMesh's solids,
porous structures) is there all along."""

import numpy as np
from reef3d_fixtures import make_run, write_run_log
from test_width_2d import _fnpf_2d, _surface

from lagoonviz.core import Session
from lagoonviz.core.data.manager import CLOCKS
from lagoonviz.core.data.reef3d import open_case, read_coupled_offset


def _coupled_cfd(root, start=6.0, frames=3, log=False):
    """The CFD of a coupled run: x 3 - 5, y 0 - 4, output every 0.5 s of its own
    clock, which starts at FNPF's ``start``."""
    run = make_run(root, solver="CFD", frames=frames, volume=False, series=True, profiles=True)
    (run / "control.txt").write_text("B 1 1.0\nB 2 2 4 4\nB 10 3.0 5.0 0.0 4.0 0.0 4.0\n")
    (run / "ctrl.txt").write_text(
        f"B 92 62\t\t// waves from FNPF\nI 241 {start}\t// at FNPF's t\nP 30 0.5\nP 10 1\n"
    )
    if log:
        outputs = [(k, 0.5 * k) for k in range(frames)]
        write_run_log(
            run,
            "CFD",
            [{"id": "r1", "started": "2026-12-17T10:00:00", "outputs": {"fsf": outputs}}],
        )
    return run


def test_the_start_of_a_coupled_run_from_ctrl(tmp_path):
    cfd = _coupled_cfd(tmp_path / "cfd")
    assert read_coupled_offset(cfd) == 6.0
    (cfd / "ctrl.txt").write_text("B 92 1\nI 241 6.0\n")  # waves of its own: its own clock
    assert read_coupled_offset(cfd) == 0.0
    (cfd / "ctrl.txt").write_text("B 92 61\n")  # from FNPF's files, I 241 not given: 0
    assert read_coupled_offset(cfd) == 0.0
    assert read_coupled_offset(tmp_path / "nothing") == 0.0


def test_the_cfd_on_fnpfs_clock(tmp_path):
    s = Session()
    fnpf = s.open_case(_fnpf_2d(tmp_path / "fnpf", frames=20))
    cfd = s.open_case(_coupled_cfd(tmp_path / "cfd"))
    data = s.data
    surface = _surface(s, cfd)
    assert data.time_offset(surface) == 6.0
    # before FNPF's 6 s its first output (the water it starts from); then its
    # outputs 0.5 s apart
    assert data.frame_index(surface, 0.0) == 0
    assert data.frame_index(surface, 5.0) == 0
    assert data.frame_index(surface, 6.0) == 0
    assert data.frame_index(surface, 6.5) == 1
    assert data.frame_index(surface, 7.2) == 2
    # FNPF itself is not moved
    assert data.time_offset(_surface(s, fnpf)) == 0.0
    assert data.frame_index(_surface(s, fnpf), 6.0) == 12
    # its time series and free surface lines move with it; their own times are kept
    case = data.case(cfd)
    gauges = next(f for f in case.series.values() if f.group == "wave gauges")
    assert gauges.read().time[0] == 6.0 and gauges.read_own().time[0] == 0.0
    lines = next(iter(case.profiles.values()))
    assert lines.times[0] == 6.0 and lines.own_times[0] == 0.0
    # own: the run's own clock; shifted: by Time shift
    s.set_property(cfd, "clock", CLOCKS[1])
    assert data.frame_index(surface, 0.0) == 0 and data.frame_index(surface, 6.0) == 2
    assert gauges.read().time[0] == 0.0 and lines.times[0] == 0.0
    s.set_property(cfd, "clock", CLOCKS[2])
    s.set_property(cfd, "time_shift", 2.0)
    assert data.frame_index(surface, 1.0) == 0 and data.frame_index(surface, 2.6) == 1
    assert gauges.read().time[0] == 2.0


def test_run_log_times_are_shifted_too(tmp_path):
    s = Session()
    s.open_case(_fnpf_2d(tmp_path / "fnpf", frames=20))
    cfd = s.open_case(_coupled_cfd(tmp_path / "cfd", log=True))
    data = s.data
    surface = _surface(s, cfd)
    dataset = data.dataset(surface)
    np.testing.assert_allclose(dataset.own_times, [0.0, 0.5, 1.0])
    np.testing.assert_allclose(dataset.times, [6.0, 6.5, 7.0])
    np.testing.assert_allclose(data.dataset_times(dataset), [6.0, 6.5, 7.0])
    assert data.frame_index(surface, 5.9) == 0  # (its first output until it starts)
    assert data.frame_index(surface, 6.6) == 1
    # a store made of the case keeps the run's own times
    from lagoonviz.core.convert import _frame_times

    plain = open_case(tmp_path / "cfd", stores=False)
    assert plain.time_offset == 0.0 and plain.coupled_offset == 6.0
    fsf = next(d for d in plain.datasets.values() if d.role == "free_surface")
    assert _frame_times(plain, fsf) == [0.0, 0.5, 1.0]


def test_the_cfd_is_there_from_the_start(tmp_path):
    """Before the CFD starts: its still water over its part of the flume (the FNPF
    left out there), and its geometry, here a porous structure from ctrl.txt."""
    s = Session()
    fnpf = s.open_case(_fnpf_2d(tmp_path / "fnpf", frames=20))
    run = _coupled_cfd(tmp_path / "cfd")
    with open(run / "ctrl.txt", "a") as ctrl:
        ctrl.write("A 10 5\nB 201 0.4 0.2 1000.0 1.1\nB 210 3.5 4.5 1.0 3.0 0.0 1.0\n")
    cfd = s.open_case(run)
    data = s.data
    assert data.case_widening(fnpf, 0.0) == (-0.025, 0.025, 0.0, 4.0, 3.0, 5.0)
    s.set_time(0.0)
    item = _surface(s, fnpf)
    middle = data.load(item).points[data.load(item).triangles.astype(int)][..., 0].mean(axis=1)
    assert not ((middle > 3.0) & (middle < 5.0)).any()
    assert data.load(_surface(s, cfd)).n_triangles
    porous = next(i.id for i in s.scene if i.kind == "structure" and i.properties["case"] == cfd)
    assert data.dataset(porous).time_offset == 0.0  # (the case's geometry: at any time)
    for time in (0.0, 3.0, 6.0, 7.0):
        assert data.frame_index(porous, time) == 0
        assert data.load(porous, time).n_triangles
