# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Cases in full UTM coordinates (lagoonviz.core.data.origin): the same as near (0, 0)."""

import far_case
import numpy as np
import pytest
import reef3d_fixtures

from lagoonviz.core import Session
from lagoonviz.core.data import origin
from lagoonviz.core.data.reef3d import open_case

OFF = np.array([*far_case.FAR, 0.0])


def _shift(case):
    return np.array([*far_case.FAR, 0.0]) - [*case.origin.shift, 0.0]


@pytest.fixture(autouse=True)
def _forgotten():
    yield
    origin._known.by_folder.clear()
    origin._known.far = False


# ======================================================================== the numbers
@pytest.mark.parametrize("step", [2.0, 1.25, 0.8, 1.7, 5.0, 12.5, 40.0 / 3.0])
@pytest.mark.parametrize("first", [6640000.0, 6640000.21, 5933217.77])
def test_the_grids_lines_are_found_again(step, first):
    """Half a metre of single precision undone: evenly spaced lines, a hundredth of it off."""
    exact = first + step * np.arange(400)
    rounded = exact.astype(np.float32).astype(np.float64)
    lines = origin.even(rounded)
    assert lines is not None
    back = lines.straightened(rounded)
    assert abs(np.diff(back) - step).max() < 2e-3 * step
    assert abs(back - exact).max() < 0.26  # (all of them alike: where they begin is rounded)
    assert abs(lines.begun(first).straightened(rounded) - exact).max() < 0.02
    # places that are on no line stay
    assert lines.straightened(np.array([exact[3] + 0.5 * step])) == exact[3] + 0.5 * step or (
        0.5 * step <= lines.off
    )


def test_uneven_lines_stay_as_they_are():
    x = 6.64e6 + np.cumsum(np.linspace(2.0, 9.0, 200))
    assert origin.even(x.astype(np.float32)) is None
    found = origin.made(np.linspace(0, 100, 50) + 5.0e5, x.astype(np.float32))
    assert found.y == 6640000.0 and found.lines[1] is None and not found.lost


def test_finer_blocks_lie_on_the_lines_too():
    coarse, fine = 6.64e6 + 8.0 * np.arange(60), 6.64e6 + 160.0 + 2.0 * np.arange(80)
    x = np.concatenate([coarse, fine]).astype(np.float32)
    lines = origin.even(x)
    assert lines is not None and lines.step == pytest.approx(2.0, rel=1e-6)


def test_only_what_is_far_is_moved():
    assert origin.taken_off((0, 0), (90000, 40000)) == (0, 0)
    assert origin.taken_off((-50, 12), (400, 300)) == (0, 0)
    # 100 km from 0, but 300 km long: a large model of its own
    assert origin.taken_off((100e3, 0), (400e3, 10)) == (0, 0)
    assert origin.taken_off((569123, 6640999), (570000, 6642000)) == (569000, 6640000)
    assert origin.taken_off((-569123, 5), (-568000, 9)) == (-570000, 0)


def test_cells_smaller_than_single_precision_are_said():
    y = (6.64e6 + 0.2 * np.arange(300)).astype(np.float32)
    assert origin.made(5.69e5 + 0.2 * np.arange(300), y).lost == 0.5


# ======================================================================== whole cases
@pytest.fixture(params=["NHFLOW", "CFD"])
def both(tmp_path, request):
    near = far_case.run(tmp_path / "near", solver=request.param)
    far = far_case.run(tmp_path / "far", far_case.FAR, solver=request.param)
    return near, far


def test_a_far_case_is_the_same_as_a_near_one(both):
    near, far = (open_case(p) for p in both)
    assert not near.origin and far.origin.shift == (569000.0, 6640000.0)
    assert set(near.datasets) == set(far.datasets)
    for key, a in near.datasets.items():
        b = far.datasets[key]
        for index in range(len(a.frames)):
            p, q = a.read(index), b.read(index)
            assert np.array_equal(p.triangles, q.triangles)
            assert abs(q.points - p.points - _shift(far)).max() < 3e-3  # (not half a metre)
            for name, values in p.point_data.items():
                np.testing.assert_array_equal(values, q.point_data[name])


def test_gauges_and_lines_are_where_the_water_is(both):
    near, far = (open_case(p) for p in both)
    (a,), (b,) = ([f for f in c.series.values() if f.group == "wave gauges"] for c in (near, far))
    a, b = a.read().locations, b.read().locations
    assert a.keys() == b.keys() and len(a) == 3
    for name in a:  # (their places are written with six digits: ctrl.txt has them all)
        np.testing.assert_allclose(np.array(b[name]) - a[name], _shift(far)[:2], atol=1e-6)
    (a,), (b,) = (list(c.profiles.values()) for c in (near, far))
    a, b = a.at(0.5).lines, b.at(0.5).lines
    for number in a:
        assert b[number].y - a[number].y == pytest.approx(_shift(far)[1], abs=1e-6)
        np.testing.assert_allclose(b[number].x - a[number].x, _shift(far)[0], atol=1e-6)


def test_refined_grids(tmp_path):
    for name, off in (("near", (0.0, 0.0)), ("far", far_case.FAR)):
        with far_case.written(off):
            reef3d_fixtures.make_amr(tmp_path / name)
    near, far = (open_case(tmp_path / n) for n in ("near", "far"))
    a, b = (c.by_role("amr").read(1) for c in (near, far))
    assert far.origin and len(a.points) == len(b.points)
    assert np.ptp((b.points - a.points)[:, :2], axis=0).max() < 2e-3


def test_cases_beside_each_other_count_from_one_place(tmp_path):
    one = far_case.run(tmp_path / "one", far_case.FAR)
    other = far_case.run(tmp_path / "other", (far_case.FAR[0] + 1500.0, far_case.FAR[1] - 700.0))
    session = Session()
    session.open_case(one)
    session.open_case(other)
    ids = [i.id for i in session.scene if i.kind == "case"]
    assert session.data.origin(ids[0]).shift == session.data.origin(ids[1]).shift


def test_a_case_within_another_ones_folder(tmp_path):
    outer = far_case.run(tmp_path / "outer", far_case.FAR)
    inner = far_case.run(outer / "variant", (0.0, 0.0))
    a, b = open_case(outer), open_case(inner)
    assert a.origin and not b.origin
    assert b.by_role("bed").read(0).points[:, :2].min() == 0.0
    assert not origin.of(inner / "ctrl.txt") and origin.of(outer / "ctrl.txt")


def test_the_store_keeps_what_reef3d_wrote(tmp_path):
    from lagoon_format.store import Store

    from lagoonviz.core.convert import convert

    folder = far_case.run(tmp_path / "far", far_case.FAR)
    before = open_case(folder)
    surface = before.by_role("free_surface").read(1).points
    gauges = next(f for f in before.series.values() if f.group == "wave gauges").read().locations
    lines = next(iter(before.profiles.values())).at(0.5).lines
    convert(folder)
    output = Store(next(folder.glob("*.lagoon"))).outputs["free_surface"]
    assert output.y[0] > 6.6e6 and output.x[0] > 5.6e5
    after = open_case(folder)  # (from its store now)
    dataset = after.by_role("free_surface")
    assert "LAGOON" in dataset.label and after.origin == before.origin
    np.testing.assert_allclose(
        np.sort(dataset.read(1).points, axis=0), np.sort(surface, axis=0), atol=2e-3
    )
    again = next(f for f in after.series.values() if f.group == "wave gauges").read().locations
    for name in gauges:
        np.testing.assert_allclose(again[name], gauges[name], atol=1e-6)
    np.testing.assert_allclose(
        next(iter(after.profiles.values())).at(0.5).lines[1].x, lines[1].x, atol=1e-6
    )


# ======================================================================== the set-up, the map
def test_the_setup_is_drawn_where_the_results_are_and_keeps_its_numbers(both):
    marks = []
    for folder in both:
        session = Session()
        case_id = session.open_case(folder)
        item = session.add_item("setup", case=case_id)
        setup = session.data.case_setup(case_id)
        marks.append(session.data.setup_marks(item))
    assert setup.domain[2] == pytest.approx(far_case.FAR[1])  # as control.txt says
    a, b = (np.concatenate([s.reshape(-1, 3) for _, s in m.lines]) for m in marks)
    off = b - a
    np.testing.assert_allclose(off, np.broadcast_to([0.4, 0.3, 0.0], off.shape), atol=2e-2)


def test_the_map_lies_under_the_case(both):
    session = Session()
    case_id = session.open_case(both[1])
    session.set_georef("EPSG:25832", (0.0, 0.0), case=case_id)
    data = session.data
    assert data.georef(case_id).origin == (0.0, 0.0)  # (of the numbers in the files)
    x, y = data.place(case_id).to_world(0.4, 0.3)
    assert (x, y) == pytest.approx(far_case.FAR, abs=1e-6)
    domain = data.backgrounds.domain(case_id)
    assert domain[0] == pytest.approx(far_case.FAR[0]) and domain[3] > 6.6e6


def test_the_probe_says_utm(both):
    session = Session()
    session.open_case(both[1])
    sea = next(i.id for i in session.scene if i.kind == "free_surface")
    session.data.load(sea)
    probe = session.data.probe(sea, 0, (1.0, 0.0, 0.0))
    assert abs(probe.point[1]) < 1000 and probe.place[1] > 6.6e6
    assert dict(probe.rows())["y"].startswith("66400")


@pytest.mark.parametrize("solver", ["CFD", "NHFLOW"])
def test_porous_structures_stand_where_the_water_is(tmp_path, solver):
    """A box with a core and an armour, set up in UTM: the same as near (0, 0)."""
    meshes = []
    for name, off in (("near", (0.0, 0.0)), ("far", far_case.FAR)):
        run = far_case.run(tmp_path / name, off, solver=solver, frames=2)
        x, y = off
        box = f"{x + 20!r} {x + 60!r} {y + 10!r} {y + 30!r} 0.0 4.0"
        asked = f"B 270 {box} 0.40 0.20 1000.0 1.1\n"
        if solver == "NHFLOW":
            asked = "A 10 5\nB 200 1\nB 201 0.40 0.20 1000.0 1.1\n"
            asked += f"B 202 1.82 0.42 0.91 1000.0 1.1\nB 210 {box}\n"
        with open(run / "ctrl.txt", "a") as ctrl:
            ctrl.write(asked)
        s = Session()
        s.open_case(run)
        item = next(i for i in s.scene if i.name == "Porous structures")
        meshes.append(s.data.load(item.id))
    near, far = meshes
    assert near.n_triangles and near.n_triangles == far.n_triangles
    # (the far case counts from round thousands)
    shift = far.points[:, :2].min(axis=0) - near.points[:, :2].min(axis=0)
    assert np.allclose(shift, np.mod(far_case.FAR, 1000.0), atol=0.01)
    assert np.allclose(far.points[:, :2] - shift, near.points[:, :2], atol=0.01)
