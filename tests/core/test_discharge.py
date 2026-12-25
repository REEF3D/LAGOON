# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Discharge through a line and the balance of an area, on a basin that fills steadily:
there the flow through every section is known."""

import numpy as np
import pytest
from reef3d_fixtures import make_run, write_parallel, write_piece

from lagoonviz.core import Session, discharge, sampling
from lagoonviz.core.sampling import Recipe

LONG, WIDE, RISE = 10.0, 4.0, 0.1


def flow(x):
    """What crosses a section of the whole basin at x, closed at its far end [m3/s]."""
    return RISE * (LONG - x) * WIDE


def basin(root, solver="NHFLOW", frames=4, cells=(20, 8, 10), step=0.5, bend=0.0, walls=False,
          shift=(0.0, 0.0), sky=0.0):  # fmt: skip
    """A flat basin whose water rises from 1 m by RISE, filled at x = 0, the velocity linear
    over the depth. SFLOW: its surface; else a volume of two pieces; CFD with air above.
    ``bend``: grid lines swept in x; ``walls``: the outermost nodes with 3/4 of the
    velocity, as REEF3D writes them."""
    nx, ny, nz = cells
    root.mkdir(parents=True)
    (root / "ctrl.txt").write_text(f"P 30 {step}\nN 40 3\n")
    volume = solver != "SFLOW"
    tag = "VTU" if volume else "VTP_FSF"
    folder = root / f"REEF3D_{solver}_{tag}"
    folder.mkdir()
    for frame in range(frames):
        names = []
        level = 1.0 + RISE * frame * step
        for rank, (i0, i1) in enumerate(((0, nx // 2), (nx // 2, nx))):
            s = np.linspace(0, 1, nz + 1) if volume else np.array([1.0])
            i, j, s = np.meshgrid(np.arange(i0, i1 + 1), np.arange(ny + 1), s, indexing="ij")
            across = j / ny
            x = LONG * i / nx + bend * np.sin(np.pi * i / nx) * (across - 0.5)
            z = s * (sky or level)
            share = 2 * z / level if volume else np.ones_like(z)  # 0 at the bed
            u = RISE * (LONG - x) / level * share
            if walls:
                u = np.where((j == 0) | (j == ny), 0.75 * u, u)
            if sky:
                u = np.where(z > level, -7.0, u)  # (the air's own)
            shape = (i1 - i0 + 1, ny + 1, s.shape[2])
            node = np.arange(np.prod(shape)).reshape(shape)
            points = np.stack([x + shift[0], WIDE * across + shift[1], z], -1).reshape(-1, 3)
            data = {"velocity": np.stack([u, 0 * u, 0 * u], -1).reshape(-1, 3)}
            ring = [node[:-1, :-1], node[1:, :-1], node[1:, 1:], node[:-1, 1:]]
            if volume:
                corners = [r[..., :-1] for r in ring] + [r[..., 1:] for r in ring]
                quads = np.stack(corners, -1).reshape(-1, 8)
                offsets, types = np.arange(1, len(quads) + 1) * 8, np.full(len(quads), 12, np.uint8)
                conn, kind, ext = quads.ravel(), "UnstructuredGrid", "vtu"
                if sky:
                    data["phi"] = (level - z).ravel()
            else:
                q = np.stack(ring, -1).reshape(-1, 4)
                conn = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
                offsets, types, kind, ext = np.arange(1, len(conn) + 1) * 3, None, "PolyData", "vtp"
                conn, data["waterlevel"] = conn.ravel(), z.ravel()
            data = {n: v.astype(np.float32) for n, v in data.items()}
            stem = f"REEF3D-{solver}" + ("" if volume else "-FSF")
            names.append(f"{stem}-{frame:08d}-{rank + 1:06d}.{ext}")
            write_piece(folder / names[-1], kind, points, data, conn, offsets, types)
        sizes = {n: v.shape[1] if v.ndim == 2 else 1 for n, v in data.items()}
        write_parallel(folder / f"{stem}-{frame:08d}.p{ext}", kind, names, sizes)
    return root


def opened(folder):
    session = Session()
    return session, session.open_case(str(folder))


CASES = [
    ("SFLOW", {}),
    ("NHFLOW", {}),
    ("NHFLOW", {"bend": 1.0}),
    ("CFD", {"sky": 1.8, "cells": (20, 8, 40)}),
]


@pytest.mark.parametrize(("solver", "more"), CASES)
def test_what_flows_through_a_line(tmp_path, solver, more):
    session, _case = opened(basin(tmp_path / "run", solver, **more))
    # straight across, and slanting: the same water between the ends' x
    item = session.add_discharge([(4.0, 4.0), (4.0, 0.0)])
    table = session.data.series(item)
    assert table.columns["Q"] == pytest.approx(flow(4.0), rel=0.02)
    assert table.columns["volume"][-1] == pytest.approx(flow(4.0) * 1.5, rel=0.02)
    level = 1.0 + RISE * table.time
    assert table.columns["area"] == pytest.approx(level * WIDE, rel=0.01)
    assert table.columns["width"] == pytest.approx(WIDE)
    assert table.columns["level"] == pytest.approx(level, rel=0.01)
    assert table.columns["velocity"] == pytest.approx(flow(4.0) / WIDE / level, rel=0.02)
    slanting = session.data.series(session.add_discharge([(6.0, 4.0), (5.0, 2.0), (3.0, 0.0)]))
    mean = 0.5 * flow(5.5) + 0.5 * flow(4.0)
    assert slanting.columns["Q"] == pytest.approx(mean, rel=0.02)
    assert [t.name for t in session.data.traces(item)] == ["Q"]
    assert table.units["Q"] == "m3/s"


def test_turned_round_and_back_flow(tmp_path):
    session, _case = opened(basin(tmp_path / "run"))
    line = [(4.0, 4.0), (4.0, 0.0)]
    there = session.data.series(session.add_discharge(line)).columns
    back = session.data.series(session.add_discharge(line, turned=True)).columns
    assert back["Q"] == pytest.approx(-there["Q"])
    assert back["Q back"] == pytest.approx(back["Q"]) and there["Q back"] == pytest.approx(0)
    turned = session.data.series(session.add_discharge(line[::-1])).columns
    assert turned["Q"] == pytest.approx(back["Q"])


def test_the_outermost_nodes_beside_walls(tmp_path):
    """They have 3/4 of the velocity: in a channel of four cells 6 % of the discharge."""
    session, _case = opened(basin(tmp_path / "run", cells=(20, 4, 10), walls=True))
    table = session.data.series(session.add_discharge([(4.0, 4.0), (4.0, 0.0)]))
    assert table.columns["Q"] == pytest.approx(flow(4.0), rel=0.02)


def test_a_flume_of_one_cell(tmp_path):
    session, _case = opened(basin(tmp_path / "run", cells=(20, 1, 10)))
    for x in (0.0, 4.0):
        table = session.data.series(session.add_discharge([(x, 4.0), (x, 0.0)]))
        assert table.columns["Q"] == pytest.approx(flow(max(x, 0.5)), rel=0.02)


@pytest.mark.parametrize(("solver", "more"), CASES)
def test_the_balance_of_an_area_closes(tmp_path, solver, more):
    session, _case = opened(basin(tmp_path / "run", solver, **more))
    corners = [(2.2, 0.7), (2.6, 3.1), (7.3, 3.4), (6.1, 0.9)]
    ends = zip(corners, corners[1:] + corners[:1], strict=True)
    area = 0.5 * abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in ends))
    item = session.add_balance(corners)  # (clockwise: as good)
    c = session.data.series(item).columns
    assert c["water area"] == pytest.approx(area, rel=0.01)
    assert c["storage"] == pytest.approx(area * (1 + RISE * 0.5 * np.arange(4)), rel=0.015)
    assert c["storage change"] == pytest.approx(area * RISE, rel=0.02)
    assert c["net inflow"] == pytest.approx(area * RISE, rel=0.03)
    assert abs(c["unaccounted volume"]).max() < 0.05 * c["inflow volume"][-1]
    assert sum(c[f"side {k}"] for k in range(1, 5)) == pytest.approx(c["net inflow"])
    assert [t.name for t in session.data.traces(item)] == ["net inflow", "storage change"]


def test_the_balance_of_the_whole_domain(tmp_path):
    session, _case = opened(basin(tmp_path / "run"))
    item = session.add_balance()
    c = session.data.series(item).columns
    assert c["water area"] == pytest.approx(9.0 * 3.0, rel=1e-3)  # a cell inside
    assert c["x min"] == pytest.approx(flow(0.5) * 3 / 4, rel=0.02)
    assert c["x max"] == pytest.approx(-flow(9.5) * 3 / 4, rel=0.02)
    assert abs(c["unaccounted volume"]).max() < 0.02 * c["inflow volume"][-1]
    marks = session.data.gauge_marks(item)
    assert marks.staffs.shape == (4, 2, 3) and marks.staffs[..., 0].max() == pytest.approx(9.5)


def test_a_domain_that_is_no_rectangle(tmp_path):
    session, _case = opened(basin(tmp_path / "run", bend=3.0))
    folder = tmp_path / "run"
    points = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0]], np.float32)
    mesh = discharge.SurfaceMesh(points, np.array([[0, 1, 2]]), {})
    with pytest.raises(ValueError, match="draw the area"):
        discharge.rectangle(mesh, 0.1)
    assert not (folder / "LAGOON_Gauges").exists()


def test_the_line_with_its_arrow_in_3d(tmp_path):
    session, _case = opened(basin(tmp_path / "run"))
    item = session.add_discharge([(4.0, 4.0), (4.0, 0.0)])
    marks = session.data.gauge_marks(item)
    assert marks.visible and marks.staffs.shape == (4, 2, 3)
    assert marks.staffs[1, 1, 0] > 4.5  # to where it is positive: along the basin
    session.update_sampling(item)
    recipe = session.sampling_recipe(item)
    recipe.turned = True
    job = session.sampling_job(recipe, item=item)
    job.run()
    assert job.finish() == item and "highest discharge" in job.notes[0]
    assert session.data.gauge_marks(item).staffs[1, 1, 0] < 3.5


def test_in_the_coordinates_of_the_files(tmp_path):
    session, _case = opened(basin(tmp_path / "run", shift=(570000.0, 7030000.0)))
    item = session.add_discharge([(570004.0, 7030004.0), (570004.0, 7030000.0)])
    assert session.data.series(item).columns["Q"] == pytest.approx(flow(4.0), rel=0.02)
    kept = discharge.line_of(session.sampling_file(item))[1]
    assert kept[:, 0] == pytest.approx(570004.0)
    assert abs(session.data.gauge_marks(item).staffs[0, :, 0] - 4).max() < 0.1


def test_another_run_through_the_same_line(tmp_path):
    session, case = opened(basin(tmp_path / "one"))
    other = session.open_case(str(basin(tmp_path / "two", "SFLOW")))
    item = session.add_discharge([(4.0, 4.0), (4.0, 0.0)], case=case, also=other)
    assert session.sampling_other(item) == other
    (dashed,) = session.data.measured_traces(item)
    assert dashed.measured_for == "Q" and dashed.values == pytest.approx(flow(4.0), rel=0.02)


def test_from_the_surface_alone_it_is_said(tmp_path):
    run = make_run(tmp_path / "run", volume=False, print_interval=0.5)
    session, case = opened(run)
    dataset = discharge.sources(session.data.case(case))
    if not dataset:  # (no depth written: nothing to read it from)
        with pytest.raises(ValueError, match="velocity and the depth"):
            session.add_discharge([(2.0, 0.0), (2.0, 1.0)])
        return
    assert discharge.is_approximate(dataset[0])
    job = session.sampling_job(Recipe("discharge", [(2.0, 0.0), (2.0, 1.0)]))
    job.run()
    assert any("estimate" in note for note in job.notes)


def test_outputs_too_far_apart_for_volumes():
    times = np.arange(9) * 1.0
    assert discharge._unsure(times, np.ones(9)) == pytest.approx(0)
    assert discharge._unsure(times, (-1.0) ** np.arange(9)) > 0.3
    assert discharge._unsure(times[:2], np.ones(2)) == float("inf")


def test_what_cannot_be_read(tmp_path):
    session, _case = opened(basin(tmp_path / "run"))
    with pytest.raises(ValueError, match="outside"):
        session.add_discharge([(90.0, 0.0), (90.0, 4.0)])
    with pytest.raises(ValueError, match="no area"):
        session.add_balance([(1, 1), (2, 1), (3, 1)])
    for kind, points in (("discharge", [(0, 0)]), ("balance", [(0, 0), (1, 1)]), ("flow", [])):
        with pytest.raises(ValueError):
            Recipe(kind, points)
    job = session.sampling_job(Recipe("discharge", [(4.0, 6.0), (4.0, 0.0)]))
    job.run()  # a third of the line beside the basin: said
    assert any("lie outside" in note for note in job.notes)


def test_the_table_is_no_wave_gauge(tmp_path):
    session, _case = opened(basin(tmp_path / "run"))
    item = session.add_discharge([(4.0, 4.0), (4.0, 0.0)])
    assert not session.data.series(item).locations
    session.save_sampling(item, tmp_path / "q.csv")
    assert (tmp_path / "q.csv").read_text().startswith("time [s],Q [m3/s],volume [m3]")
    path = session.sampling_file(item)
    assert path.parent.name == sampling.GAUGES
    session, _case = opened(tmp_path / "run")  # there again with the case
    again = [i for i in session.data.series_items() if session.sampling_file(i)]
    assert len(again) == 1 and session.sampling_recipe(again[0]).kind == "discharge"
    session.remove_sampling(again[0])
    assert not path.exists()


def test_a_run_that_sets_in_between_two_outputs():
    """1600 m3/s from some time in the first 250 s: that much is not known."""
    times = np.arange(13) * 250.0
    rate = np.where(times > 0, 1600.0, 0.0)
    assert discharge._unsure(times, rate) == pytest.approx(200_000)
    assert discharge._unsure(times[1:], rate[1:]) == pytest.approx(0)


def test_dry_land_with_a_film_of_water_is_no_part_of_a_section(tmp_path):
    """A bank from y = 2 on, on which the run leaves its threshold, A 244."""
    from test_difference import slope_run

    run = slope_run(tmp_path / "run", lambda t: 1.0)
    session, case = opened(run)
    item = session.add_discharge([(0.0, 1.0), (10.0, 1.0)], case=case)
    assert session.data.series(item).columns["width"][-1] == pytest.approx(5.0, abs=0.3)
    (run / "ctrl.txt").write_text("P 30 1.0\nA 544 0.4\n")
    session, case = opened(run)
    assert session.data.wet_depth(case) == pytest.approx(0.42)
    item = session.add_discharge([(0.0, 1.0), (10.0, 1.0)], case=case)
    # deeper than 0.42 m: up to x = (1 - 0.42) / 0.2
    assert session.data.series(item).columns["width"][-1] == pytest.approx(2.9, abs=0.3)


@pytest.mark.parametrize("fields", [("WL",), ()])
def test_on_refined_grids_with_and_without_a_written_depth(tmp_path, monkeypatch, fields):
    import reef3d_fixtures as made

    names = ("eta", "elevation", "bed", "u_top", "v_top", *fields)
    monkeypatch.setitem(made.AMR_FIELDS, "NHFLOW", names)
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "ctrl.txt").write_text("P 30 0.5\n")
    made.make_amr(tmp_path / "run", nx=64, ny=24)
    session, case = opened(tmp_path / "run")
    (dataset,) = discharge.sources(session.data.case(case))
    assert dataset.role == "amr" and discharge.is_approximate(dataset)
    for x in (0.7, 1.0, 2.0, 3.0, 5.0):  # (from x = 1 to 3 m refined)
        item = session.add_discharge([(x, 3.0), (x, 0.0)], source=dataset.key)
        table = session.data.series(item)
        y = np.linspace(0, 3, 301)
        for k, t in enumerate(table.time):
            depth = made.AMR_DEPTH + made.amr_eta(x, y, t)
            q = np.mean(depth * np.cos(2 * x - 1.5 * t)) * 3.0
            assert table.columns["Q"][k] == pytest.approx(q, abs=0.03)
            assert table.columns["area"][k] == pytest.approx(depth.mean() * 3.0, rel=0.01)
    section = session.add_section([(0.5, 1.5), (7.5, 1.5)], source=dataset.key)
    assert section and session.add_balance([(1, 1), (5, 1), (5, 2), (1, 2)], source=dataset.key)
