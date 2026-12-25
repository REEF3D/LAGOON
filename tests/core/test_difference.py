# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The difference of two runs: surfaces whose difference is known, on the same and on
other grids and times, over dry land, between solvers and over the whole run."""

import numpy as np
import pytest
from reef3d_fixtures import write_parallel, write_piece
from test_remote import cluster  # noqa: F401
from test_volume_between import cfd_run
from test_volume_between import eta as cfd_eta

from lagoonviz.core import Session, difference
from lagoonviz.core.data.mesh import SurfaceMesh
from lagoonviz.core.data.reef3d_values import whole_eta


def slope_run(root, level, frames=5, step=1.0, n=(41, 11), solver="NHFLOW", current=1.0, bed=None):
    """Water at ``level(t)`` over a beach rising from 0 to 2 m over 10 m, 2 m wide, on a grid
    of ``n`` points; the current ``current * depth`` along x."""
    x, y = (a.ravel() for a in np.meshgrid(np.linspace(0, 10, n[0]), np.linspace(0, 2, n[1]),
                                           indexing="ij"))  # fmt: skip
    ny = n[1]
    q = np.array([(i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1)
                  for i in range(n[0] - 1) for j in range(ny - 1)])  # fmt: skip
    triangles = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    ground = 0.2 * x if bed is None else bed(x)
    root.mkdir(parents=True)
    (root / "ctrl.txt").write_text(f"P 30 {step}\nF 60 1.0\n")
    for part, count in (("FSF", frames), ("BED", frames)):
        folder = root / f"REEF3D_{solver}_VTP_{part}"
        folder.mkdir()
        for k in range(count):
            z = np.maximum(level(k * step), ground) if part == "FSF" else ground
            depth = z - ground
            if part == "FSF":
                data = {"velocity": np.stack([current * depth, 0 * x, 0 * x], 1), "eta": z - 1.0,
                        "WL": depth}  # fmt: skip
            else:
                data = {"elevation": ground + 0.01 * k}
                z = ground + 0.01 * k
            data = {n: v.astype(np.float32) for n, v in data.items()}
            name = f"REEF3D-{solver}-{part}-{k:08d}"
            write_piece(folder / f"{name}-000001.vtp", "PolyData", np.stack([x, y, z], 1), data,
                        triangles.ravel(), np.arange(1, len(triangles) + 1) * 3)  # fmt: skip
            sizes = {n: v.shape[1] if v.ndim == 2 else 1 for n, v in data.items()}
            write_parallel(folder / f"{name}.pvtp", "PolyData", [f"{name}-000001.vtp"], sizes)
    return root


def two(first, second):
    """A session with the reference opened first, and the run."""
    session = Session()
    return session, session.open_case(str(first)), session.open_case(str(second))


def shown(session, item):
    return session.data.load_drawn(item)


def test_the_last_opened_minus_the_first(tmp_path):
    a = slope_run(tmp_path / "before", lambda t: 1.0 + 0.1 * t)
    b = slope_run(tmp_path / "after", lambda t: 1.0 + 0.15 * t, current=2.0)
    session, before, after = two(a, b)
    item = session.add_difference()
    assert session.scene.get(item).name == "after − before"
    assert session.scene.get(item).properties["variable"] == "level_diff"
    session.set_time(4.0)
    mesh = shown(session, item)
    d = session.data.dataset(item).read(4)
    x = d.points[:, 0]
    both, only = 0.2 * x < 1.4 - 0.02, (0.2 * x > 1.4 + 0.02) & (0.2 * x < 1.6 - 0.02)
    assert d.point_data["level_diff"][both] == pytest.approx(0.2, abs=1e-5)
    assert np.isnan(d.point_data["level_diff"][only]).all()  # the reference is dry there
    # its depth is the whole depth, and it says so
    assert d.point_data["depth_diff"][only] == pytest.approx(1.6 - 0.2 * x[only], abs=1e-5)
    assert (d.point_data["flooded"][only] == 1).all() and (d.point_data["flooded"][both] == 0).all()
    assert np.isnan(d.point_data["depth_diff"][0.2 * x > 1.62]).all()
    speed = 2 * (1.6 - 0.2 * x) - (1.4 - 0.2 * x)
    assert d.point_data["speed_diff"][both] == pytest.approx(speed[both], abs=1e-4)
    # drawn: about zero, and only where there is something to compare
    t = session.data.display(item, mesh).triangles
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2])]
    assert 0 < len(t) < len(mesh.triangles) and 0.2 * mesh.points[t, 0].max() < 1.41
    session.set_property(item, "variable", "flooded")
    drawn = session.data.load_drawn(item)
    t = session.data.display(item, drawn).triangles
    assert 0.2 * drawn.points[t[t[:, 0] != t[:, 1]], 0].max() == pytest.approx(1.6, abs=0.06)
    session.undo()
    low, high = session.data.value_range(item, mesh)
    assert low == -high and high == pytest.approx(0.2, abs=1e-3)
    off = {
        i.kind for i in session.scene if not i.visible and session.data.case_item(i.id).id == after
    }
    assert "free_surface" in off and not session.scene.get(before).visible
    session.undo()
    assert session.scene.get(before).visible and item not in session.scene


def test_the_numbers(tmp_path):
    session, *_ = two(
        slope_run(tmp_path / "a", lambda t: 1.0), slope_run(tmp_path / "b", lambda t: 1.2)
    )
    item = session.add_difference()
    n = session.difference_numbers(item, time=2.0)
    assert (n.mean, n.rms, n.highest, n.lowest) == pytest.approx((0.2,) * 4, abs=1e-5)
    # 1.2 m of water reach 6 m up the beach, 1.0 m reach 5 m (cells of 0.25 m)
    assert n.wet == pytest.approx(12, abs=0.6) and n.wet_reference == pytest.approx(10, abs=0.6)
    assert n.only_run == pytest.approx(2, abs=0.3) and n.only_reference == 0
    assert "only the run" in "\n".join(n.lines())
    said = session.difference_numbers(item, "flooded", 2.0).lines()
    assert len(said) == 1 and said[0].startswith("flooded: ")
    table = session.save_difference(item, tmp_path / "n.csv").read_text().splitlines()
    assert len(table) == 6 and table[0].startswith("time [s],mean,rms")
    assert float(table[1].split(",")[1]) == pytest.approx(0.2, abs=1e-5)


def test_other_grid_and_other_output_times(tmp_path):
    a = slope_run(tmp_path / "coarse", lambda t: 1.0 + 0.1 * t, 3, 2.0, (21, 5))
    b = slope_run(tmp_path / "fine", lambda t: 1.0 + 0.1 * t, 9, 0.5, (81, 17))
    session, *_ = two(a, b)
    item = session.add_difference()
    data = session.data.dataset(item)
    assert data.between(1) and not data.between(4)
    for k in (1, 4, 7):  # the reference between its outputs: the same water
        assert session.difference_numbers(item, time=0.5 * k).area > 9
        mesh = data.read(k)
        deep = 0.2 * mesh.points[:, 0] < (0.95 if k == 1 else 1.15)
        assert mesh.point_data["level_diff"][deep] == pytest.approx(0, abs=1e-5)
    assert session.difference_numbers(item, time=2.0).rms < 1e-5  # its own output: everywhere
    session.set_property(item, "reference_shift", 1.0)  # its flood starts later
    assert session.difference_numbers(item, time=3.0).mean == pytest.approx(0.1, abs=1e-4)
    # past its end there is nothing to compare with
    session.set_property(item, "reference_shift", -3.0)
    assert session.difference_numbers(item, time=4.0).area == 0


def test_the_beds(tmp_path):
    a = slope_run(tmp_path / "a", lambda t: 1.0)
    b = slope_run(tmp_path / "b", lambda t: 1.0, n=(31, 9), bed=lambda x: 0.2 * x + 0.1)
    session, *_ = two(a, b)
    item = session.add_difference(source="nhflow_bed")
    n = session.difference_numbers(item, time=1.0)
    assert n.mean == pytest.approx(0.1, abs=1e-5) and n.rms == pytest.approx(0.1, abs=1e-5)
    assert n.wet is None  # (a bed is not flooded)
    assert "elevation_diff" in session.data.dataset(item).components


def test_over_the_whole_run(tmp_path):
    a = slope_run(tmp_path / "a", lambda t: 1.0 + 0.2 * np.sin(t), 13, 0.5)
    b = slope_run(tmp_path / "b", lambda t: 1.0 + 0.4 * np.sin(t), 13, 0.5)
    session, *_ = two(a, b)
    steps = []
    item = session.add_difference(over="the whole run", progress=lambda f, t: steps.append((f, t)))
    assert steps[-1][0] == pytest.approx(1.0) and any("reference" in t for _f, t in steps)
    data = session.data.dataset(item)
    assert data.still and session.data.frame_index(item, 0.3) == 0
    assert session.scene.get(item).properties["variable"] in data.components
    mesh = data.read(0)
    x = mesh.points[:, 0]
    deep = 0.2 * x < 0.55
    top = np.sin(np.arange(13) * 0.5).max()
    assert mesh.point_data["max_depth_diff"][deep] == pytest.approx(0.2 * top, abs=1e-4)
    share = mesh.point_data["Hs"][deep] / mesh.point_data["Hs_ref"][deep]
    assert share == pytest.approx(2, abs=1e-3)
    ever = (0.2 * x > 1 + 0.2 * top + 0.02) & (0.2 * x < 1 + 0.4 * top - 0.02)
    assert (mesh.point_data["flooded"][ever] == 1).all()
    # kept in both cases: there at once the next time
    assert all(list((run / "LAGOON_Statistics").glob("*.npz")) for run in (a, b))
    # to the time shown and back: the variable shown is one there is
    session.set_property(item, "over", "the time shown")
    assert session.scene.get(item).properties["variable"] == "level_diff"
    assert shown(session, item) is not None


def test_cfd_against_the_same_wave_on_another_grid(tmp_path):
    """The free surface of a volume, laid over its floor, against a surface output."""
    session, _a, _b = two(cfd_run(tmp_path / "a"), cfd_run(tmp_path / "b", vof=True))
    item = session.add_difference()
    data = session.data.dataset(item)
    assert data.run.role == "free_surface" and "volume" in data.label
    session.set_time(0.5)
    mesh = data.read(session.data.frame_index(item))
    x = mesh.points[:, 0]
    assert mesh.point_data["level"] == pytest.approx(cfd_eta(x, 0.5), abs=0.05)
    assert session.difference_numbers(item).rms < 0.03
    assert mesh.point_data["depth"] == pytest.approx(cfd_eta(x, 0.5), abs=0.05)


def test_what_cannot_be_compared(tmp_path):
    a = slope_run(tmp_path / "a", lambda t: 1.0)
    session = Session()
    case = session.open_case(str(a))
    with pytest.raises(ValueError, match="two cases"):
        session.add_difference()
    with pytest.raises(ValueError, match="two cases"):
        session.add_difference(run=case, reference=case)
    other = slope_run(tmp_path / "other", lambda t: 1.0)
    session.open_case(str(other))
    with pytest.raises(ValueError, match="no salinity"):
        session.add_difference(salinity=1)
    assert not [i for i in session.scene if i.kind == "difference"]


def test_places_apart(tmp_path, monkeypatch):
    session, *_ = two(
        slope_run(tmp_path / "a", lambda t: 1.0), slope_run(tmp_path / "b", lambda t: 1.0)
    )
    from lagoonviz.core import sampling

    boxes = iter([(0, 10, 0, 2), (50, 60, 0, 2)])
    monkeypatch.setattr(sampling, "extent", lambda _d: next(boxes))
    with pytest.raises(ValueError, match="different places"):
        session.add_difference()


def test_a_reference_read_again(tmp_path):
    a = slope_run(tmp_path / "a", lambda t: 1.0)
    session, before, _ = two(a, slope_run(tmp_path / "b", lambda t: 1.2))
    item = session.add_difference()
    session.set_time(1.0)
    assert session.data.load(item).scalar("level_diff")[0] == pytest.approx(0.2, abs=1e-5)
    import shutil

    shutil.rmtree(a)
    slope_run(a, lambda t: 1.1)
    session.reload(before)
    assert session.data.load(item).scalar("level_diff")[0] == pytest.approx(0.1, abs=1e-5)


def test_in_a_saved_session_and_a_script(tmp_path):
    session, *_ = two(
        slope_run(tmp_path / "a", lambda t: 1.0), slope_run(tmp_path / "b", lambda t: 1.2)
    )
    item = session.add_difference()
    session.save(tmp_path / "s.lagoon-session")
    again = Session.open(tmp_path / "s.lagoon-session")
    assert again.difference_numbers(item, time=1.0).mean == pytest.approx(0.2, abs=1e-5)
    script = next(line for line in session.to_script().splitlines() if "add_difference" in line)
    made = Session.from_script(session.to_script())
    assert made.scene.get(item).properties == session.scene.get(item).properties, script


# ------------------------------------------------------------------ gauges and sections
def test_gauges_and_sections_of_both_runs(tmp_path):
    session, before, after = two(
        slope_run(tmp_path / "a", lambda t: 1.0 + 0.1 * t),
        slope_run(tmp_path / "b", lambda t: 1.0 + 0.2 * t, n=(31, 9)),
    )
    gauges = session.add_gauges([(1.0, 1.0), (2.0, 0.5)], case=after, also=before)
    dashed = session.data.measured_traces(gauges)
    assert [t.measured_for for t in dashed] == ["P1", "P2"]
    assert dashed[0].values == pytest.approx(0.1 * dashed[0].time, abs=1e-5)
    assert session.data.compared_with(gauges) == "a"
    stats = session.data.comparisons(gauges)["P1"]
    assert stats.bias == pytest.approx(0.2, abs=1e-4)  # mean of 0.1 t over 4 s
    section = session.add_section([(0, 1), (10, 1)], case=after, also=before, spacing=0.25)
    session.set_time(4.0)
    line = session.data.profile_lines(section)[0]
    here = line.x < 6.5
    assert (line.eta - line.theory)[here] == pytest.approx(0.4, abs=0.02)
    assert session.data.compared_with(section) == "a: Section 1"
    # read again: both; and compared with nothing any more
    assert session.sampling_other(gauges) == session.sampling_other(section) == before
    session.update_sampling(gauges)
    assert session.data.measured_traces(gauges)
    job = session.sampling_job(item=section, also="")
    job.run()
    job.finish()
    assert (
        session.sampling_other(section) == ""
        and session.data.profile_lines(section)[0].theory is None
    )


# ------------------------------------------------------------------ FNPF's halved elevation
def flume(half=True, waves=0.05, across=2):
    x, y = (a.ravel() for a in np.meshgrid(np.linspace(0, 30, 121), np.linspace(0, 0.1, across)))
    eta = waves * np.sin(1.2 * x)
    points = np.stack([x, y, 1 + eta], 1).astype(np.float32)
    share = np.where((x > 0) & (x < 30), 0.5, 0.75) if half else 1.0
    data = {"eta": (eta * share).astype(np.float32), "Fifsf": (3 * eta * share).astype(np.float32)}
    return points, {**data, "depth": np.ones(len(x), np.float32)}, eta


def test_the_halved_elevation_of_flumes_is_whole_again():
    points, data, eta = flume()
    found = whole_eta(points, data)
    assert found["eta"] == pytest.approx(eta, abs=1e-6)
    assert found["Fifsf"] == pytest.approx(3 * eta, abs=1e-6)
    assert found["depth"] is data["depth"]


@pytest.mark.parametrize("how", [{"half": False}, {"across": 3}, {"waves": 0.0}])
def test_other_elevations_stay(how):
    points, data, _eta = flume(**how)
    assert whole_eta(points, data)["eta"] is data["eta"]


def test_numbers_of_nothing():
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    mesh = SurfaceMesh(points, np.array([[0, 1, 2]]), {"level_diff": np.full(3, np.nan)})
    assert "nothing to compare" in difference.numbers(mesh, "level_diff").lines()[0]


def test_a_run_on_another_computer(tmp_path, cluster):  # noqa: F811
    a = slope_run(tmp_path / "a", lambda t: 1.0)
    b = slope_run(tmp_path / "b", lambda t: 1.2, n=(31, 9))
    session, *_ = two(a, f"ssh://idun{b}")
    item = session.add_difference()
    assert session.difference_numbers(item, time=2.0).mean == pytest.approx(0.2, abs=1e-5)
    whole = session.add_difference(over="the whole run")
    deep = session.data.dataset(whole).read(0).point_data["max_depth_diff"][0]
    assert deep == pytest.approx(0.2, abs=1e-5)
    assert not (b / "LAGOON_Statistics").exists()


def test_two_runs_on_refined_grids_without_a_written_depth(tmp_path, monkeypatch):
    """The depth is the height above the bed that the refined surface has with it."""
    import reef3d_fixtures as made

    names = ("eta", "elevation", "bed", "u_top", "v_top")
    monkeypatch.setitem(made.AMR_FIELDS, "NHFLOW", names)
    session, cases = Session(), []
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "ctrl.txt").write_text("P 30 0.5\n")
        made.make_amr(tmp_path / name)
        cases.append(session.open_case(str(tmp_path / name)))
    item = session.add_difference(run=cases[1], reference=cases[0], source="nhflow_amr")
    dataset = session.data.dataset(item)
    mesh = dataset.read(1, ["depth", "depth_diff"])
    assert np.nanmax(np.abs(mesh.point_data["depth_diff"])) < 1e-6
    assert np.nanmean(mesh.point_data["depth"]) == pytest.approx(made.AMR_DEPTH, abs=0.02)
