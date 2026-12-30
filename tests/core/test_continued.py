"""Runs that went on from a checkpoint (I 45, *Go on…*): REEF3D begins a new LAGOON store and
keeps the one before as ``*.lagoon-earlier``; LAGOON shows them as the one run they are."""

import json
import shutil

import numpy as np
import pytest
from lagoon_format.amr import AmrGrid
from lagoon_format.store import StoreWriter

from lagoonviz.core.data.continued import before
from lagoonviz.core.data.lagoon import store_blocks
from lagoonviz.core.data.reef3d import open_case
from lagoonviz.core.data.reef3d_outputs import run_log
from lagoonviz.core.housekeeping import inventory

X, Y = np.linspace(0.0, 10.0, 21), np.linspace(0.0, 4.0, 9)
SIGMA = np.linspace(0.0, 1.0, 5)
ONE = [((0, 0), (21, 9))]
TWO = [((0, 0), (11, 9)), ((10, 0), (11, 9))]  # two processes, a shared grid line
THREE = [((0, 0), (21, 5)), ((0, 4), (12, 5)), ((11, 4), (10, 5))]
CUBE = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
FACES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], np.int32)


def eta(t):
    return 0.1 * np.sin(X[None, :] - 2.0 * t) + 0.01 * Y[:, None]


def velocity(t):
    u = np.zeros((5, 9, 21, 3), np.float32)
    u[..., 0] = SIGMA[:, None, None] * (1.0 + t) + X[None, None, :]
    u[..., 2] = Y[None, :, None] - t
    return u


def name(number):
    return f"2026122{number}T100000Z-000{number}"


def write(case, number, times, blocks=ONE, went_on=False, last=True, extra=False, bodies=(0,),
          refined=False, x=X, body_times=None):  # fmt: skip
    """One run of a case: its store (kept aside when it is not the last), its records and the
    copy of its control file."""
    run = name(number)
    log = case / "REEF3D_Case"
    log.mkdir(exist_ok=True)
    (log / f"ctrl-{run}.txt").write_text("A 10 5\n" + ("I 45 1 // goes on\n" if went_on else ""))
    record = {
        "type": "run", "format": "reef3d-run", "version": 1, "run": run, "solver": "NHFLOW",
        "started": f"2026-12-2{number}T10:00:00Z",
        "ctrl": {"copy": f"REEF3D_Case/ctrl-{run}.txt"},
    }  # fmt: skip
    lines = [json.dumps(record)]
    lines += [
        json.dumps({"type": "output", "run": run, "step": round(t * 10), "time": t, "streams": []})
        for t in times
    ]
    with open(log / "REEF3D_NHFLOW_run.jsonl", "a") as out:
        out.write("\n".join(lines) + "\n")
    path = case / ("REEF3D_NHFLOW.lagoon" if last else f"REEF3D_NHFLOW-{run}.lagoon-earlier")
    writer = StoreWriter.create(path, solver="NHFLOW", run={"type": "run", "run": run})
    surface = writer.add_output(
        "free_surface", "surface", x, Y, {"eta": 1, **({"foam": 1} if extra else {})}, blocks
    )
    volume = writer.add_output("volume", "sigma", x, Y, {"velocity": 3}, blocks, sigma=SIGMA)
    hull = writer.body_writer(
        "nhflow_body",
        bodies={n: (CUBE * (n + 1), FACES, {}, True) for n in bodies},
    )
    lines_ = writer.particle_writer(
        "moorings", create={"point_fields": {"Tension": (1, "float32")}, "cells": "lines",
                            "attributes": {"role": "mooring"}},
    )  # fmt: skip
    if refined:
        grids = writer.amr_writer("blocks", create={"fields": {"phi": (1, "float32")}, "dims": 3})
    for t in times:
        step = round(10 * t)
        level, u = eta(t), velocity(t)
        cut = [(slice(j, j + n), slice(i, i + m)) for (i, j), (m, n) in blocks]
        more = {"foam": np.full((9, 21), t)} if extra else {}
        surface.append(
            t, step, [{"z": level[c], "eta": level[c], **{k: v[c] for k, v in more.items()}}
                      for c in cut],
        )  # fmt: skip
        volume.append(
            t, step,
            [{"z_bed": np.full_like(level[c], -1.0), "z_surface": level[c],
              "velocity": u[(slice(None), *c)]} for c in cut],
        )  # fmt: skip
        count = 2 + step % 3
        lines_.append(
            t, step, np.full((count, 3), t), {"Tension": np.full(count, 100.0 * t)},
            np.arange(count), np.array([count]),
        )  # fmt: skip
        side = np.linspace(t, t + 1.0, 3)
        if refined:
            grids.append(t, step, [AmrGrid(1, side, side, {"phi": np.full((2, 2, 2), t)}, z=side)])
    for t in times if body_times is None else body_times:
        moved = {n: (CUBE * (n + 1) + [t, 0.0, 0.0]).astype(np.float32) for n in bodies}
        hull.append(t, round(10 * t), {n: (v, {}) for n, v in moved.items()})
    writer.close()
    return path


@pytest.fixture
def case(tmp_path):
    """0 to 1 s and, started again from the checkpoint at 0.75 s on other processes, from
    0.8 s to 1.2 s; before them a run that was started afresh."""
    write(tmp_path, 1, [0.0, 0.5], last=False)
    write(tmp_path, 2, [round(0.1 * n, 1) for n in range(11)], TWO, last=False, bodies=(0, 1))
    write(tmp_path, 3, [0.8, 0.9, 1.0, 1.1, 1.2], THREE, went_on=True, extra=True)
    return tmp_path


TIMES = [round(0.1 * n, 1) for n in range(13)]


def test_the_runs_before(case):
    history = run_log(case)
    assert [r.id for r in before(case, history, name(3))] == [name(2)]
    assert before(case, history, name(2)) == []
    assert before(case, history, "another") == []


def test_one_run_to_the_reader(case):
    opened = open_case(case)
    for role in ("free_surface", "volume", "body", "mooring"):
        found = opened.by_role(role)
        np.testing.assert_allclose(found.times, TIMES)
        assert found.steps == list(range(13)), role
        assert found.run_id == name(3) and not found.earlier_run


@pytest.mark.parametrize("t", [0, 7, 8, 12])
def test_every_output_as_written(case, t):
    """On the grid of the last run, whatever the blocks were (one time in either run)."""
    opened = open_case(case)
    time = TIMES[t]
    surface = opened.by_role("free_surface")
    np.testing.assert_allclose(surface.output.read("eta", t), eta(time), atol=1e-6)
    np.testing.assert_allclose(surface.read(t).points[:, 2], eta(time).ravel(), atol=1e-6)
    volume = opened.by_role("volume").output
    np.testing.assert_allclose(volume.read("velocity", t), velocity(time), atol=1e-5)
    np.testing.assert_allclose(volume.read("velocity", t, level=3), velocity(time)[3], atol=1e-5)
    np.testing.assert_allclose(volume.heights(t)[-1], eta(time), atol=1e-6)
    body = opened.by_role("body").read(t, [])
    assert len(body.points) == (8 if t < 8 else 4)  # (CORAL's own are not written any more)
    assert body.points[:, 0].min() == pytest.approx(time, abs=1e-6)
    lines = opened.by_role("mooring").particles
    assert len(lines.positions(t)) == 2 + t % 3
    np.testing.assert_allclose(lines.point_field("Tension", t), 100.0 * time)
    assert len(lines.cell_set(t)[0]) == 2 + t % 3


def test_the_arrays_read_as_one(case):
    """Every way the readers ask for a part of an array: as from the whole."""
    output = open_case(case).by_role("volume").output
    whole = np.stack([velocity(t) for t in TIMES])
    for block in output.blocks:
        (i0, j0), (i1, j1) = block.start, block.stop
        mine = whole[:, :, j0:j1, i0:i1]
        array = output.array(block, "velocity")
        assert array.shape == mine.shape and array.ndim == mine.ndim
        keys = [3, 9, -1, (2, 1), (2, slice(1, 3)), (2, slice(None), 2, slice(0, 4)),
                (7, slice(None), slice(1, 3), 5), (slice(5, 11), 4, 2, 3),
                (slice(None), slice(None), 0, 1), (slice(8, 8), 1)]  # fmt: skip
        for key in keys:
            np.testing.assert_allclose(array[key], mine[key], atol=1e-5, err_msg=str(key))
        with pytest.raises(IndexError):
            array[13]
    np.testing.assert_allclose(output.series("velocity", 12, 6, 4), whole[:, 4, 6, 12], atol=1e-5)
    np.testing.assert_allclose(
        output.column_heights(12, 6)[:, -1], [eta(t)[6, 12] for t in TIMES], atol=1e-6
    )


def test_a_section_and_a_probe_over_the_restart(case):
    opened = open_case(case)
    volume = opened.by_role("volume")
    for t in (7, 8):
        section = volume.read_slice(t, 1, 1.0, ["velocity"])
        assert section.points[:, 2].max() == pytest.approx(eta(TIMES[t])[2].max(), abs=1e-6)
    _, values = opened.by_role("free_surface").point_series("eta", 5.0, 2.0)
    np.testing.assert_allclose(values, [eta(t)[4, 10] for t in TIMES], atol=1e-6)


def test_a_variable_written_only_later(case):
    surface = open_case(case).by_role("free_surface")
    assert np.isnan(surface.output.read("foam", 3)).all()
    np.testing.assert_allclose(surface.output.read("foam", 11), 1.1)


def test_refined_blocks(tmp_path):
    write(tmp_path, 1, TIMES[:10], last=False, refined=True)
    write(tmp_path, 2, TIMES[8:], went_on=True, refined=True)
    ((_solver, blocks),) = store_blocks(tmp_path / "REEF3D_NHFLOW.lagoon")
    assert blocks.steps == list(range(13))
    for step in (3, 11):
        (key,) = blocks.keys(step)
        assert blocks.box(key)[0] == pytest.approx(0.1 * step)


def test_it_grows_with_the_run(case):
    surface = open_case(case).by_role("free_surface")
    writer = StoreWriter.open(case / "REEF3D_NHFLOW.lagoon")
    cut = [(slice(j, j + n), slice(i, i + m)) for (i, j), (m, n) in THREE]
    level = eta(1.3)
    writer.output("free_surface").append(1.3, 13, [{"z": level[c], "eta": level[c]} for c in cut])
    writer.close()
    assert surface.refresh() and len(surface) == 14
    np.testing.assert_allclose(surface.output.read("eta", 13), level, atol=1e-6)
    np.testing.assert_allclose(surface.output.read("eta", 2), eta(0.2), atol=1e-6)


def test_a_run_that_goes_on_twice(case):
    (case / "REEF3D_NHFLOW.lagoon").rename(case / f"REEF3D_NHFLOW-{name(3)}.lagoon-earlier")
    write(case, 4, [1.3, 1.4], went_on=True)
    surface = open_case(case).by_role("free_surface")
    np.testing.assert_allclose(surface.times, [*TIMES, 1.3, 1.4])
    np.testing.assert_allclose(surface.output.read("eta", 14), eta(1.4), atol=1e-6)


def test_before_its_first_output(case):
    """The run has just gone on: what there is is shown."""
    (case / "REEF3D_NHFLOW.lagoon").rename(case / f"REEF3D_NHFLOW-{name(3)}.lagoon-earlier")
    write(case, 4, [], went_on=True)
    surface = open_case(case).by_role("free_surface")
    np.testing.assert_allclose(surface.times, TIMES)


def test_bodies_that_waited_for_their_lag(tmp_path):
    """CORAL's bodies follow the water by 0.3 s: the outputs that waited at the checkpoint
    are in the new store, with their times. The water of these times is in the one before."""
    write(tmp_path, 1, TIMES[:9], last=False, body_times=TIMES[:6])
    write(tmp_path, 2, TIMES[9:], went_on=True, body_times=TIMES[6:10])
    opened = open_case(tmp_path)
    np.testing.assert_allclose(opened.by_role("free_surface").times, TIMES)
    body = opened.by_role("body")
    np.testing.assert_allclose(body.times, TIMES[:10])
    assert [float(body.read(t, []).points[:, 0].min()) for t in range(10)] == pytest.approx(
        TIMES[:10], abs=1e-6
    )


def test_a_run_from_the_beginning_stands_alone(case):
    (case / "REEF3D_NHFLOW.lagoon").rename(case / f"REEF3D_NHFLOW-{name(3)}.lagoon-earlier")
    write(case, 4, [0.0, 0.1])
    np.testing.assert_allclose(open_case(case).by_role("free_surface").times, [0.0, 0.1])


def test_not_the_run_that_stopped_long_before(tmp_path):
    """A run from the beginning that ended at 0.1 s left no checkpoint at 0.75 s: the one
    before it did."""
    write(tmp_path, 1, [round(0.1 * n, 1) for n in range(8)], last=False)
    write(tmp_path, 2, [0.0, 0.1], last=False)
    write(tmp_path, 3, [0.8, 0.9], went_on=True)
    np.testing.assert_allclose(open_case(tmp_path).by_role("free_surface").times, TIMES[:10])


def test_another_grid_is_not_joined(case):
    shutil.rmtree(case / f"REEF3D_NHFLOW-{name(2)}.lagoon-earlier")
    other = case.parent / "other"
    other.mkdir()
    made = write(other, 2, [0.0, 0.7], last=False, x=2.0 * X)
    shutil.move(made, case / made.name)
    np.testing.assert_allclose(open_case(case).by_role("volume").times, TIMES[8:])


def test_the_parts_of_the_run_are_not_left_over(case):
    """Clean up case folder: only the run started afresh before it."""
    assert [g.run for g in inventory(case) if g.kind == "earlier store"] == [
        f"REEF3D_NHFLOW-{name(1)}.lagoon-earlier"
    ]
