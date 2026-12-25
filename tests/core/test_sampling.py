# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Gauges and sections placed after the run: read from its outputs, against waves whose
values are known, and against REEF3D's own gauges."""

import shutil
from pathlib import Path

import numpy as np
import pytest
from reef3d_fixtures import DEPTH, amr_eta, make_amr, make_run, write_parallel, write_piece
from reef3d_fixtures import eta as grid_eta
from test_remote import cluster  # noqa: F401
from test_volume_between import STEP, cfd_run
from test_volume_between import eta as cfd_eta

from lagoonviz.core import Session, sampling
from lagoonviz.core.data.mesh import SurfaceMesh
from lagoonviz.core.data.reef3d import open_case
from lagoonviz.core.data.series import read_series

STOKES = Path(__file__).parents[1] / "data" / "reef3d_stokes5_restart"


def opened(folder):
    session = Session()
    return session, session.open_case(str(folder))


# ------------------------------------------------------------------ places
def test_places_in_triangles_between_them_and_beside():
    points = np.array([[0, 0, 1], [2, 0, 3], [2, 2, 5], [0, 2, 3]], np.float32)
    mesh = SurfaceMesh(points, np.array([[0, 1, 2], [0, 2, 3]]), {})
    places = sampling.Places([[1.5, 0.5], [2, 2], [1, 1], [2.3, 1.9], [9, 9]])
    places.look(mesh)
    z = places.values(points[:, 2])  # z = 1 + x + y
    assert z[:3] == pytest.approx([3, 5, 3])
    assert z[3] == 5  # just past the rim: its nearest corner
    assert np.isnan(z[4])  # far outside


def test_the_highest_of_surfaces_over_each_other():
    low = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1]], np.float32)
    points = np.concatenate([low, low + [0, 0, 1], low + [0, 0, 0.5]]).astype(np.float32)
    mesh = SurfaceMesh(points, np.arange(9).reshape(3, 3), {})
    places = sampling.Places([[0.2, 0.2]])
    places.look(mesh)
    assert places.values(points[:, 2]) == pytest.approx([2])


def test_a_line_of_legs():
    places, s, way = sampling.along([(0, 0), (3, 0), (3, 4)], 0.5)
    assert s[0] == 0 and s[-1] == pytest.approx(7)
    corner = int(np.argmin(abs(s - 3)))
    assert places[corner] == pytest.approx((3, 0))
    assert way[0] == pytest.approx((1, 0)) and way[-1] == pytest.approx((0, 1))
    assert np.diff(s).max() <= 0.51
    with pytest.raises(ValueError, match="two different"):
        sampling.along([(1, 1), (1, 1)], 0.5)


@pytest.mark.parametrize(
    ("kind", "points"), [("gauges", []), ("section", [(0, 0)]), ("section", [(0, 0, 1), (1, 0, 1)]),
                         ("gauges", [(0, 0), (1, 0, 2)]), ("gauges", [(0, float("nan"))])]
)  # fmt: skip
def test_what_is_no_recipe(kind, points):
    with pytest.raises(ValueError):
        sampling.Recipe(kind, points)


def test_points_clicked_beside_a_flume():
    box = (0.0, 20.0, 0.0, 0.1)
    assert sampling.flume(box) == 1 and sampling.flume((0, 20, 0, 5)) is None
    assert sampling.put_in([(5, 3), (25, -1)], box) == [(5, 0.05), (20, 0.05)]
    assert sampling.put_in([(5, 3), (25, -1)], (0, 20, 0, 5)) == [(5, 3), (20, 0)]


# ------------------------------------------------------------------ gauges
def test_gauges_have_the_wave_of_the_run(tmp_path):
    session, _case = opened(make_run(tmp_path / "run", frames=5, print_interval=0.5))
    item = session.add_gauges([(2.0, 1.0), (4.0, 2.0)])
    assert session.scene.get(item).kind == "series" and session.scene.get(item).name == "Gauges 1"
    table = session.data.series(item)
    assert table.time == pytest.approx([0, 0.5, 1, 1.5, 2])
    for name, (x, y) in {"P1": (2.0, 1.0), "P2": (4.0, 2.0)}.items():
        wave = [grid_eta(np.array([x]), np.array([y]), k)[0] for k in range(5)]
        assert table.columns[name] == pytest.approx(wave, abs=1e-5)
        assert table.columns[f"{name} u"] == pytest.approx(np.cos(x), abs=1e-5)
        assert table.columns[f"{name} speed"].min() >= abs(np.cos(x)) - 1e-5
    assert table.locations == {"P1": (2.0, 1.0), "P2": (4.0, 2.0)}
    assert table.units["P1"] == "m" and table.units["P1 speed"] == "m/s"
    # plotted as REEF3D's: the elevations, with their marks in the 3D view
    assert [t.name for t in session.data.traces(item)] == ["P1", "P2"]
    session.set_time(1.0)
    marks = session.data.gauge_marks(item)
    assert marks.dots[0] == pytest.approx((2, 1, DEPTH + grid_eta(2.0, 1.0, 2)), abs=1e-4)
    # and there again when the case is opened again, switched off as REEF3D's
    again, _ = opened(tmp_path / "run")
    placed = [i for i in again.scene if i.kind == "series"]
    assert [i.name for i in placed] == ["Gauges 1"] and not placed[0].visible


def test_against_reef3ds_own_gauges(tmp_path):
    """NHFLOW on cells of 2 m: the still water at rest, the wave to the grid's accuracy."""
    shutil.copytree(STOKES, tmp_path / "run")
    session, case = opened(tmp_path / "run")
    own = session.data.case(case).series["nhflow_wsf_hg"].read()
    table = session.data.series(session.add_gauges([p[:2] for p in own.locations.values()]))
    assert table.columns["P2"] == pytest.approx(0, abs=1e-5)
    at = np.interp(table.time, own.time, own.columns["P1"])
    assert np.abs(table.columns["P1"] - at).max() < 0.03 < np.ptp(at)
    lines = session.data.case(case).profiles["nhflow_wsfline"]
    end = table.time[-1]
    line = lines.at(end).lines[1]
    section = session.add_section([(line.x[0], line.y), (line.x[-1], line.y)])
    kept = session.data.profile_set(section)
    mine = kept.line(kept.index_at(end), "z")
    gap = np.interp(line.x, mine.x, mine.eta) - line.eta
    assert np.sqrt(np.mean(gap**2)) < 0.01


@pytest.mark.parametrize("vof", [False, True])
def test_cfd_from_its_volume(tmp_path, vof):
    session, _case = opened(cfd_run(tmp_path / "run", vof=vof))
    table = session.data.series(session.add_gauges([(4.0, 0.2), (7.3, 0.1)]))
    for name, x in {"P1": 4.0, "P2": 7.3}.items():  # the height itself, as REEF3D's CFD
        close = 0.05 if vof else 0.01
        assert table.columns[name] == pytest.approx(cfd_eta(x, table.time), abs=close)


def test_a_section_of_cfd_without_a_known_water_level(tmp_path):
    session, case = opened(cfd_run(tmp_path / "run"))
    assert session.data.still_level(case) is None
    section = session.data.profile_set(session.add_section([(1, 0.2), (11, 0.2)]))
    assert "eta" not in section.shows() and section.usual() == "z"
    with open(tmp_path / "run" / "ctrl.txt", "a") as ctrl:
        ctrl.write("F 60 2.0\n")
    session, case = opened(tmp_path / "run")
    section = session.data.profile_set(session.add_section([(1, 0.2), (11, 0.2)], name="b"))
    line = section.at(2 * STEP).lines[1]
    assert section.usual() == "eta"
    assert line.eta == pytest.approx(cfd_eta(line.x, 2 * STEP) - 2.0, abs=0.01)


def test_probes_in_the_water(tmp_path):
    session, _case = opened(cfd_run(tmp_path / "run"))
    places = [(4.0, 0.2, 1.0), (7.1, 0.2, 1.33), (4.0, 0.1, 0.5)]
    item = session.add_gauges(places)
    table = session.data.series(item)
    assert "P1" not in table.names and "P1 pressure" in table.names
    for k, (_x, _y, z) in enumerate(places):
        assert table.columns[f"P{k + 1} pressure"] == pytest.approx(9810 * (2 - z), rel=1e-3)
    assert [t.name for t in session.data.traces(item)] == ["P1 speed", "P2 speed", "P3 speed"]
    assert session.data.gauge_marks(item).dots == pytest.approx(np.array(places), abs=1e-5)


def test_refined_blocks_first_and_the_bed(tmp_path):
    """A run with refined blocks: read from these, as shown; its bed: its height there."""
    run = make_run(tmp_path / "run", print_interval=0.5)
    make_amr(run)
    session, case = opened(run)
    assert sampling.sources(session.data.case(case))[0].role == "amr"
    places = [(2.0, 1.0), (3.3, 1.2), (7.0, 0.8)]
    table = session.data.series(session.add_gauges(places))
    for k, (x, y) in enumerate(places):
        assert table.columns[f"P{k + 1}"] == pytest.approx(amr_eta(x, y, table.time), abs=0.008)
    bed = session.data.series(session.add_gauges([(2, 1)], source="nhflow_bed"))
    assert bed.columns["P1"] == pytest.approx(0.2) and "P1 depth" in bed.names


def test_outside_and_unknown(tmp_path):
    session, _case = opened(make_run(tmp_path / "run", print_interval=0.5))
    with pytest.raises(ValueError, match="outside"):
        session.add_gauges([(500, 500)])
    with pytest.raises(ValueError, match="no salinity"):
        session.add_gauges([(1, 1)], variables=["salinity"])
    with pytest.raises(ValueError, match="no output"):
        session.add_gauges([(1, 1)], source="other")
    assert not [i for i in session.scene if i.kind == "series"]
    job = session.sampling_job(sampling.Recipe("gauges", [(1, 1), (500, 500)]))
    job.run()
    assert job.notes == ["P2: outside the output or never in the water"]
    assert np.isnan(session.data.series(job.finish()).columns["P2"]).all()


def test_a_surface_with_an_interval_of_its_own(tmp_path):
    """P 182 without a run log: the surface's times are its numbers times P 182, the
    volume's times P 30."""
    run = make_run(tmp_path / "run", frames=4)
    (run / "ctrl.txt").write_text("P 30 5\nP 180 1\nP 182 0.5\n")
    session, _case = opened(run)
    table = session.data.series(session.add_gauges([(2, 1)]))
    assert table.time == pytest.approx([0, 0.5, 1, 1.5])
    kinds = {d.role: d for d in open_case(run).datasets.values()}
    assert kinds["volume"].times == pytest.approx([0, 5, 10, 15])
    (run / "ctrl.txt").write_text("P 30 0.5\nP 180 1\nP 182 0.5\n")
    assert all(d.times is None for d in open_case(run).datasets.values())


# ------------------------------------------------------------------ sections
def beach_run(root, frames=5):
    """A flood running up a slope: water where the bed is below the level."""
    x, y = (a.ravel() for a in np.meshgrid(np.linspace(0, 10, 51), [0, 1, 2], indexing="ij"))
    quads = np.array([(i * 3 + j, i * 3 + j + 3, i * 3 + j + 4, i * 3 + j + 1)
                      for i in range(50) for j in range(2)])  # fmt: skip
    triangles = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    folder = root / "REEF3D_SFLOW_VTP_FSF"
    folder.mkdir(parents=True)
    (root / "ctrl.txt").write_text("P 30 1\n")
    bed = 0.2 * x
    for frame in range(frames):
        depth = np.maximum(0.5 + 0.2 * frame - bed, 0)
        data = {"velocity": np.stack([1.0 + 0 * x, 2.0 + 0 * x, 0 * x], 1).astype(np.float32),
                "waterlevel": depth.astype(np.float32)}  # fmt: skip
        name = f"REEF3D-SFLOW-FSF-{frame:08d}"
        points = np.stack([x, y, bed + depth], 1)
        write_piece(folder / f"{name}-000001.vtp", "PolyData", points, data,
                    triangles.ravel(), np.arange(1, len(triangles) + 1) * 3)  # fmt: skip
        write_parallel(folder / f"{name}.pvtp", "PolyData", [f"{name}-000001.vtp"],
                       {"velocity": 3, "waterlevel": 1})  # fmt: skip
    return root


def test_a_section_over_wet_and_dry_land(tmp_path):
    session, _case = opened(beach_run(tmp_path / "run"))
    item = session.add_section([(0, 0), (10, 2)], spacing=0.1)
    assert session.scene.get(item).kind == "profile"
    section = session.data.profile_set(item)
    assert section.axis == "s" and section.usual() == "z"
    x = section.points[:, 0]
    assert section.values["bed"][2] == pytest.approx(0.2 * x, abs=1e-5)
    wet = 0.2 * x < 0.9 - 0.05
    assert section.values["z"][2][wet] == pytest.approx(0.9, abs=0.01)
    assert np.isnan(section.values["z"][2][0.2 * x > 0.95]).all()  # dry: no water drawn
    way = np.array([10, 2]) / np.hypot(10, 2)
    assert section.values["along"][0] == pytest.approx(way @ [1, 2], abs=1e-5)
    assert section.values["across"][0] == pytest.approx(way @ [2, -1], abs=1e-5)
    # in the 3D view along its way, only where there is water
    session.set_time(2.0)
    marks = session.data.profile_marks(item)
    ends = marks.staffs[:, 1]
    assert ends[:, 1] == pytest.approx(0.2 * ends[:, 0], abs=1e-4)
    assert ends[:, 0].max() == pytest.approx(4.5, abs=0.2)
    # what is shown is chosen, and the whole run is a table of place and time
    session.set_property(item, "shows", "depth")
    line = session.data.profile_lines(item)[0]
    assert line.eta[0] == pytest.approx(0.9, abs=1e-5) and line.under is None
    s, times, values = section.table("along")
    assert values.shape == (len(times), len(s)) == (5, len(section.s))
    assert ("Velocity along it", "along") in session.data.labelled_choices(item, "section_values")


def test_over_time_of_reef3ds_own_lines(tmp_path):
    session, case = opened(make_run(tmp_path / "run", print_interval=0.5, profiles=True))
    lines = next(iter(session.data.case(case).profiles.values()))
    x, times, values = lines.table()
    assert values.shape == (len(lines.times), len(x)) and np.isfinite(values).all()
    assert len(lines.table(most=3)[1]) == 3


# ------------------------------------------------------------------ kept, changed
def test_read_again_changed_renamed_deleted(tmp_path):
    run = make_run(tmp_path / "run", frames=3, print_interval=0.5)
    session, _case = opened(run)
    item = session.add_gauges([(2, 1)], name="Harbour: mouth")
    path = session.sampling_file(item)
    assert path.name == "NHFLOW-Harbour_ mouth.dat" and session.sampling_recipe(item).points == [
        (2.0, 1.0)
    ]
    make_run(run, frames=6, print_interval=0.5)  # the run went on
    session.reload()
    session.update_sampling(item)
    assert len(session.data.series(item).time) == 6
    recipe = session.sampling_recipe(item)
    recipe.points, recipe.name = [(2, 1), (3, 1)], "Quay"
    job = session.sampling_job(recipe, item=item)
    job.run()
    assert job.finish() == item
    assert session.scene.get(item).name == "Quay" and not path.exists()
    assert session.data.series(item).names[0] == "P1" and len(session.data.traces(item)) == 2
    file = session.sampling_file(item)
    session.remove_sampling(item)
    assert not file.exists() and item not in session.scene
    # names that differ in signs only stay apart
    a, b = session.add_gauges([(2, 1)], name="a b"), session.add_gauges([(3, 1)], name="a-b")
    assert session.data.series(a).locations != session.data.series(b).locations


def test_reef3ds_own_are_not_changed(tmp_path):
    session, _case = opened(make_run(tmp_path / "run", print_interval=0.5, series=True))
    own = next(i.id for i in session.scene if i.kind == "series")
    assert session.sampling_recipe(own) is None
    for refused in (session.update_sampling, session.remove_sampling):
        with pytest.raises(ValueError):
            refused(own)


def test_saved_tables(tmp_path):
    session, _case = opened(make_run(tmp_path / "run", print_interval=0.5))
    gauges, section = session.add_gauges([(2, 1)]), session.add_section([(0, 1), (5, 1)])
    text = session.save_sampling(gauges, tmp_path / "g.csv").read_text().splitlines()
    assert text[0].startswith("time [s],P1 [m],") and len(text) == 4
    text = session.save_sampling(section, tmp_path / "s.csv").read_text().splitlines()
    assert text[0].startswith("s [m],x [m],y [m],eta at 0 s,")
    assert len(text) == 1 + len(session.data.profile_set(section).s)


def test_cancelled_leaves_nothing(tmp_path):
    session, _case = opened(make_run(tmp_path / "run", frames=6, print_interval=0.5))

    def stop(fraction, _text):
        if fraction > 0.3:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        session.add_gauges([(2, 1)], progress=stop)
    assert not list((tmp_path / "run").glob("LAGOON_*/*"))


def test_on_the_sessions_clock(tmp_path):
    """A case shifted in time: the file keeps the run's times, the plot the session's."""
    session, case = opened(make_run(tmp_path / "run", print_interval=0.5))
    session.set_property(case, "clock", "shifted")
    session.set_property(case, "time_shift", 10.0)
    gauges, section = session.add_gauges([(2, 1)]), session.add_section([(0, 1), (5, 1)])
    assert read_series(session.sampling_file(gauges)).time[0] == 0
    assert session.data.series(gauges).time[0] == 10
    assert session.data.profile_set(section).times[0] == 10


def test_wave_analysis_takes_them(tmp_path):
    """REEF3D's format: found with the wave gauges of the case."""
    session, case = opened(make_run(tmp_path / "run", print_interval=0.5))
    session.add_gauges([(2, 1), (3, 1)])
    series = session.data.case(case).series["nhflow_gauges_1"]
    assert series.solver == "NHFLOW" and series.name == "Gauges 1"
    text = series.path.read_text()
    assert "x_coord" in text and sampling.RECIPE_MARK in text


def test_a_batch_takes_them_where_the_run_has_none(tmp_path):
    from lagoonviz.core.nwt import read_gauges

    run = make_run(tmp_path / "run", frames=12, print_interval=0.5)
    session, _case = opened(run)
    session.add_gauges([(2, 1, 0.5)], name="probe")  # in the water: no elevation
    assert read_gauges(run, "NHFLOW") == []
    session.add_gauges([(2, 1), (3, 1)])
    assert [g.name for g in read_gauges(run, "NHFLOW")] == ["P1", "P2"]


def test_a_case_in_full_utm(tmp_path):
    """Places given, kept and saved as in the files; the values those of the case near 0,
    but for where single precision puts the wave."""
    import far_case

    near, far = far_case.run(tmp_path / "near"), far_case.run(tmp_path / "far", far_case.FAR)
    here, there = opened(near)[0], opened(far)[0]
    places = [(50.0, 25.0), (87.5, 50.0)]
    moved = [(x + far_case.FAR[0], y + far_case.FAR[1]) for x, y in places]
    a, b = here.add_gauges(places), there.add_gauges(moved)
    assert there.data.series(b).columns["P1"] == pytest.approx(
        here.data.series(a).columns["P1"], abs=1e-3
    )
    assert there.sampling_recipe(b).points == [pytest.approx(p) for p in moved]
    assert f"{moved[0][1]:.10g}" in there.sampling_file(b).read_text()
    off = there.data.origin(b).shift
    assert there.data.series(b).locations["P2"] == pytest.approx(np.subtract(moved[1], off))
    a, b = here.add_section(places), there.add_section(moved)
    one, other = here.data.profile_set(a), there.data.profile_set(b)
    assert other.points == pytest.approx(one.points + far_case.FAR - np.array(off), abs=1e-6)
    assert other.values["eta"] == pytest.approx(one.values["eta"], abs=2e-3)
    row = there.save_sampling(b, tmp_path / "s.csv").read_text().splitlines()[1].split(",")
    assert float(row[2]) == pytest.approx(moved[0][1], abs=1)


def test_of_a_case_on_another_computer(tmp_path, cluster):  # noqa: F811
    """Read there, kept in its copy here; a section made there is seen here."""
    run = make_run(tmp_path / "run", print_interval=0.5)
    here, _ = opened(run)
    mine = here.data.series(here.add_gauges([(2, 1)], name="mine"))
    here.add_section([(0, 0), (5, 2)], name="slanted")
    there = Session()
    there.open_case(f"ssh://idun{run}")
    found = there.data.series(there.add_gauges([(2, 1)], name="theirs"))
    assert found.columns["P1"] == pytest.approx(mine.columns["P1"])
    lines = next(i.id for i in there.scene if i.kind == "profile")
    line = there.data.profile_lines(lines)[0]
    assert line.path[-1] == pytest.approx((5, 2))
    assert not (run / sampling.GAUGES / "NHFLOW-theirs.dat").exists()


def test_a_section_over_a_bank_whose_dry_land_is_written_far_below(tmp_path):
    """SFLOW writes dry land at any height; at the water's edge a point is a mean with it."""
    from lagoonviz.core.data.mesh import SurfaceMesh
    from lagoonviz.core.sampling import Recipe, _Reader

    x, y = np.meshgrid(np.arange(6.0), np.arange(3.0), indexing="ij")
    row = lambda *v: (np.array(v, float)[:, None] + 0 * y).ravel()  # noqa: E731
    n = np.arange(18).reshape(6, 3)
    a, b, c, d = (k.ravel() for k in (n[:-1, :-1], n[1:, :-1], n[1:, 1:], n[:-1, 1:]))
    triangles = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    points = np.stack([x.ravel(), y.ravel(), row(5, 5, 5, -50, -111, -111)], 1)
    data = {"waterlevel": row(2, 1, 0.6, 0.3, 0, 0), "wetdry": row(1, 1, 1, 0.5, 0, 0)}

    class Output:
        role, kind, label, solver = "free_surface", "PolyData", "water", "SFLOW"
        components = {"waterlevel": 1, "wetdry": 1, "velocity": 3}

    places = np.array([[0.5, 1.2], [2.6, 1.2], [3.5, 1.2], [4.6, 1.2]])
    reader = _Reader(Output(), Recipe("gauges", places.tolist(), variables=[]), places, 0.0)
    found = reader.values([SurfaceMesh(points, triangles, data)])
    assert found["z"] == pytest.approx([5, 5, 5, -111])
