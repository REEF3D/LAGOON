# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Vertical profiles read after the run (lagoonviz.core.verticals)."""

import math

import numpy as np
import pytest
from reef3d_fixtures import make_run
from test_remote import cluster  # noqa: F401
from test_volume_between import cfd_run
from test_volume_between import eta as cfd_eta
from verticals_fixtures import ROUGH, SHEAR, WAY, law, river

from lagoonviz.core import Session, verticals
from lagoonviz.core.convert import convert


@pytest.fixture
def session(tmp_path):
    made = Session()
    made.open_case(str(river(tmp_path / "river")))
    return made


def curves(session, item, **properties):
    for name, value in properties.items():
        session.set_property(item, name, value)
    return session.data.vertical_curves(item)


def test_from_the_bed_to_the_surface_along_the_flow(session):
    item = session.add_vertical_profiles([(2.0, 1.0), (7.25, 3.1)])
    assert session.scene.get(item).name == "Profiles 1"
    session.set_time(1.0)
    first, second = curves(session, item)
    assert (first.bed, first.top) == pytest.approx((-1.2, 0.1), abs=1e-4)
    assert (second.bed, second.top) == pytest.approx((-1.725, 0.1), abs=1e-4)
    assert len(first.heights) == 21 and (np.diff(first.heights) > 0).all()  # the grid's levels
    assert first.values == pytest.approx(1.1 * law(first.above), abs=1e-4)
    found = session.data.vertical_set(item)
    assert found.ways()[0] == pytest.approx(WAY, abs=1e-4)
    assert session.data.vertical_value(item) == ("Velocity along the flow", "m/s")
    (across, _), (u, _) = (curves(session, item, shows=s) for s in ("across", "u"))
    assert np.abs(across.values).max() < 1e-4
    assert u.values == pytest.approx(WAY[0] * first.values, abs=1e-4)
    (pressure, _) = curves(session, item, shows="pressure")
    assert pressure.values == pytest.approx(9810 * (0.1 - first.heights), rel=1e-3, abs=1)
    with pytest.raises(ValueError, match="outside"):
        session.add_vertical_profiles([(50.0, 1.0)])
    with pytest.raises(ValueError, match="no salinity"):
        session.add_vertical_profiles([(2.0, 1.0)], variables=["salinity"])


def test_the_law_of_the_wall_is_found_again(session):
    item = session.add_vertical_profiles([(2.0, 1.0)], log_law=True)
    session.set_time(0.0)
    (one,) = curves(session, item)
    assert one.fit.shear == pytest.approx(SHEAR, rel=1e-3)
    assert one.fit.rough == pytest.approx(ROUGH, rel=1e-2) and one.fit.right > 0.9999
    assert one.fit.top <= 0.3 * 1.2 * 1.001
    heights, values = one.fitted()
    assert values[0] == pytest.approx(0, abs=1e-6) and heights[0] == pytest.approx(-1.199, abs=1e-4)
    assert values[-1] == pytest.approx(float(law(one.fit.top)), rel=1e-3)
    for counted in ("above the bed", "share of the depth"):  # the same numbers
        (same,) = curves(session, item, counted=counted)
        assert same.fit.shear == pytest.approx(one.fit.shear)
    (none,) = curves(session, item, shows="across")
    assert none.fit is None
    # against the way the numbers count, and nothing to fit
    above = np.linspace(0, 1, 11)
    turned = verticals.log_fit(above, -law(above), 0.5, 1.0)
    assert turned.shear == pytest.approx(-SHEAR) and turned.at(0.5) == pytest.approx(-law(0.5))
    assert verticals.log_fit(above, 1 - above, 0.5, 1.0) is None
    assert verticals.log_fit(above, law(above), 0.15, 1.0) is None


def test_the_mean_and_the_lowest_and_highest(session):
    item = session.add_vertical_profiles([(2.0, 1.0)])
    (one,) = curves(session, item, when="mean over time", counted="share of the depth", band=True)
    assert one.heights[[0, -1]] == pytest.approx((0, 1)) and one.low is not None
    # over the shares of the depth: every output has all of them
    middle = np.searchsorted(one.heights, 0.5)
    share = one.heights[middle]
    every = [(1 + 0.1 * k) * law(share * (1.2 + 0.1 * math.sin(k * math.pi / 2))) for k in range(4)]
    assert one.values[middle] == pytest.approx(np.mean(every), rel=5e-3)
    assert one.low[middle] == pytest.approx(min(every), rel=5e-3)
    assert one.high[middle] == pytest.approx(max(every), rel=5e-3)
    # over z the top is there only when the water is high: the mean of those times
    (high,) = curves(session, item, counted="z")
    assert high.heights[-1] == pytest.approx(0.1, abs=1e-5)
    assert high.values[-1] == pytest.approx(1.1 * law(1.3), rel=1e-3)
    (later,) = curves(session, item, start=2.0, end=3.0, counted="share of the depth")
    assert later.values[middle] == pytest.approx(np.mean(every[2:]), rel=5e-3)
    low, top, foot, head = session.data.vertical_frame(item, [later])
    assert low == 0 and top > later.high.max() and (foot, head) == pytest.approx((0, 1))


def test_the_mean_over_the_depth(session):
    item = session.add_vertical_profiles([(0.0, 0.0)])  # the corner of the grid
    session.set_time(0.0)
    (one,) = curves(session, item)
    h = np.linspace(0, 1, 20001)
    assert one.mean == pytest.approx(np.trapezoid(law(h), h), rel=0.02)


def test_waves_go_to_and_fro():
    flow = np.zeros((40, 1, 5, 3))
    flow[..., 0, :, :2] = -np.cos(np.linspace(0, 8 * math.pi, 40))[:, None, None] * [0.6, 0.8]
    made = verticals.VerticalSet.__new__(verticals.VerticalSet)
    made.values, made.points, made._ways = {"velocity": flow}, np.zeros((1, 2)), None
    assert made.ways()[0] == pytest.approx((0.6, 0.8))


@pytest.mark.parametrize("stored", [False, True])
def test_a_wave_tank_from_files_and_from_a_store(tmp_path, stored):
    run = make_run(tmp_path / "run", print_interval=0.5)
    if stored:
        convert(run)
    session = Session()
    session.open_case(str(run))
    places = [(2.0, 1.0), (4.3, 2.2), (0.0, 0.0), (8.0, 4.0), (4.0, 2.0)]
    session.add_vertical_profiles(places)
    found = session.data.vertical_set(next(i.id for i in session.scene if i.kind == "vertical"))
    assert np.isfinite(found.z[:, :, 0]).all()  # on the rim and on grid lines too
    gauges = session.data.series(session.add_gauges(places, variables=[]))
    for p in range(len(places)):  # its top is the water's surface
        _foot, top = found.ends(p)
        surface = gauges.columns[f"P{p + 1}"]
        assert np.ptp(top - surface) < 2e-3
    # and the values those of a slice there
    volume = session.data.case(next(i.id for i in session.scene if i.kind == "case")).by_role(
        "volume"
    )
    cut = volume.read_slice(1, 0, 4.0, ["velocity"])
    near = np.abs(cut.points[:, 1] - 2.0) < 1e-4
    order = np.argsort(cut.points[near, 2])
    k = np.isfinite(found.z[1, 4])
    expected = np.interp(
        found.z[1, 4][k], cut.points[near, 2][order], cut.point_data["velocity"][near, 0][order]
    )
    assert found.values["velocity"][1, 4][k][:, 0] == pytest.approx(expected, abs=1e-4)


def test_cfd_only_in_the_water(tmp_path):
    session = Session()
    session.open_case(str(cfd_run(tmp_path / "cfd")))
    item = session.add_vertical_profiles([(4.0, 0.2), (7.3, 0.1)])
    found = session.data.vertical_set(item)
    for p, x in enumerate((4.0, 7.3)):
        _foot, top = found.ends(p)
        assert top == pytest.approx(cfd_eta(x, found.times), abs=0.02)


def test_water_over_water_and_solids():
    """An overturning wave: no values in the air between; nothing under the bed."""
    reader = verticals._Reader.__new__(verticals._Reader)
    reader.level, reader.solids = ("phi", 0.0), ["topo"]

    class Mesh:
        point_data = {
            "phi": np.array([1, 1, 1, -1, -1, 1, -1.0]),
            "topo": np.array([-1, 1, 1, 1, 1, 1, 1.0]),
        }

    z = np.arange(7.0)
    got, values = reader._in_water(
        z, {"u": z.copy()}, lambda v: np.asarray(v, float), Mesh, np.arange(7)
    )
    assert got.tolist() == [0.5, 1, 2, 2.5, 3, 4, 4.5, 5, 5.5]
    assert np.isnan(values["u"][4:6]).all()
    assert values["u"][[0, 3, 6, 8]].tolist() == [0.5, 2.5, 4.5, 5.5]


def test_kept_read_again_and_removed(session, tmp_path):
    item = session.add_vertical_profiles([(2.0, 1.0)], name="Pier: front", when="mean over time")
    file = session.sampling_file(item)
    assert file.parent.name == "LAGOON_Profiles" and file.name == "NHFLOW-Pier_ front.npz"
    assert session.sampling_recipe(item).kind == "verticals"
    table = session.save_sampling(item, tmp_path / "a.csv").read_text().splitlines()
    assert table[0].startswith("place,x [m],y [m],height above the bed [m],z [m],Velocity along")
    assert len(table) == 22 and table[1].startswith("1,2,1,0,")
    assert session.update_sampling(item) == item
    again = Session()  # with the case, switched off
    again.open_case(str(file.parent.parent))
    there = next(i for i in again.scene if i.kind == "vertical")
    assert there.name == "Pier: front" and not there.visible
    assert len(again.data.vertical_curves(there.id)) == 1
    session.remove_sampling(item)
    assert not file.exists() and item not in session.scene


def test_with_measurements_and_another_run(session, tmp_path):
    river(tmp_path / "other")
    there = session.open_case(str(tmp_path / "other"))
    here = next(i.id for i in session.scene if i.kind == "case" and i.id != there)
    (tmp_path / "flume.csv").write_text("z,u\n-1.0,0.5\n-0.5,0.7\n")
    item = session.add_vertical_profiles(
        [(2.0, 1.0)], case=here, also=there, measured=str(tmp_path / "flume.csv")
    )
    (one,) = session.data.vertical_curves(item)
    assert one.other[1] == pytest.approx(one.values, abs=1e-5)
    assert one.measured[0].tolist() == [-1.0, -0.5] and one.measured[1].tolist() == [0.5, 0.7]
    assert session.data.compared_with(item).endswith("Profiles 1")
    assert session.sampling_other(item) == there
    session.set_property(item, "measured", "gone.csv")
    assert session.data.vertical_curves(item)[0].measured is None


def test_drawn_at_their_places(session):
    item = session.add_vertical_profiles([(2.0, 1.0), (7.0, 3.0)])
    session.set_time(0.0)
    marks = session.data.profile_marks(item)
    assert marks.names == ["P1", "P2"] and marks.visible and len(marks.colors) == len(marks.staffs)
    staff = marks.staffs[0]
    assert staff[:, :2] == pytest.approx(np.array([[2, 1], [2, 1]]))
    assert sorted(staff[:, 2]) == pytest.approx([-1.2, 0], abs=1e-4)
    mine = marks.staffs[np.array(marks.colors) == marks.colors[0]]
    out = (mine[:, 1, :2] - (2, 1)) @ np.array(WAY)
    size = out.max()
    assert (
        size > 0.05 and np.abs((mine[:, 1, :2] - (2, 1)) @ np.array([-WAY[1], WAY[0]])).max() < 1e-3
    )
    session.set_property(item, "size", 2.0)
    wider = session.data.profile_marks(item).staffs[:, 1, 0].max()
    assert wider > marks.staffs[:, 1, 0].max()
    session.set_property(item, "profile_3d", False)
    assert not session.data.profile_marks(item).visible


def test_of_a_case_on_another_computer(tmp_path, cluster):  # noqa: F811
    """Read there, kept in its copy here."""
    run = river(tmp_path / "river")
    here, there = Session(), Session()
    here.open_case(str(run))
    there.open_case(f"ssh://idun{run}")
    found = there.data.vertical_set(there.add_vertical_profiles([(2.0, 1.0)]))
    mine = here.data.vertical_set(here.add_vertical_profiles([(2.0, 1.0)], name="mine"))
    assert found.values["velocity"] == pytest.approx(mine.values["velocity"])
    assert [p.name for p in (run / verticals.FOLDER).iterdir()] == ["NHFLOW-mine.npz"]


def test_a_case_in_full_utm(tmp_path):
    """Places given and kept as in the files."""
    import far_case

    place = (far_case.FAR[0] + 50.0, far_case.FAR[1] + 25.0)
    session = Session()
    case = session.open_case(str(far_case.run(tmp_path / "far", far_case.FAR)))
    if not verticals.sources(session.data.case(case)):
        with pytest.raises(ValueError, match="no outputs of a volume"):
            session.add_vertical_profiles([place])
        return
    item = session.add_vertical_profiles([place])
    assert session.sampling_recipe(item).points == [pytest.approx(place)]
    off = session.data.origin(item).shift
    found = session.data.vertical_set(item)
    assert found.points[0] == pytest.approx(np.subtract(place, off))
    row = session.save_sampling(item, tmp_path / "s.csv").read_text().splitlines()[1].split(",")
    assert float(row[2]) == pytest.approx(place[1], abs=0.01)
