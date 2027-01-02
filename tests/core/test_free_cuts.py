# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Slices at an angle and along a line (lagoonviz.core.data.cuts)."""

import math

import numpy as np
import pytest
from lagoon_format.store import StoreWriter, sigma_heights
from reef3d_fixtures import DEPTH, eta, make_run
from test_slices import CUBE, area

from lagoonviz.core import Session
from lagoonviz.core.convert import convert
from lagoonviz.core.data import cuts
from lagoonviz.core.data.lagoon import store_datasets
from lagoonviz.core.data.reef3d_dataset import Dataset

LINE = [(0.5, 0.5), (4.0, 3.2), (7.5, 1.0)]


def volume_of(folder):
    session = Session()
    case = session.open_case(str(folder))
    return session.data.case(case).by_role("volume")


@pytest.fixture(params=["files", "store"])
def volume(request, tmp_path):
    """A wave tank of NHFLOW, 8 m by 4 m, from two processes."""
    run = make_run(tmp_path / "run", print_interval=0.5)
    if request.param == "store":
        convert(run)
        found = volume_of(run)
        assert "LAGOON" in found.label
        return found
    return volume_of(run)


def one_cell(cut, data=None):
    made = cuts.CellCuts().cut(
        cut, 0, CUBE, np.arange(8), np.array([8]), np.array([12]), data or {"f": CUBE[:, 2].copy()}
    )
    return made


@pytest.mark.parametrize(
    "direction, lean, expected",
    [
        (0, 0, 1.0),
        (90, 0, 1.0),
        (45, 0, math.sqrt(2)),
        (0, 45, math.sqrt(2)),
        (0, 90, 1.0),
        (225, 0, math.sqrt(2)),
    ],
)
def test_planes_through_a_cube(direction, lean, expected):
    (mesh,) = one_cell(cuts.plane((0.5, 0.5, 0.5), direction, lean))
    assert area(mesh) == pytest.approx(expected)
    np.testing.assert_allclose(mesh.point_data["f"], mesh.points[:, 2], atol=1e-6)
    normal = cuts._normal(direction, lean)
    np.testing.assert_allclose((mesh.points - 0.5) @ normal, 0.0, atol=1e-6)


def test_a_plane_is_moved_square_to_itself():
    (mesh,) = one_cell(cuts.plane((0.5, 0.5, 0.5), 0.0, 90.0, shift=0.3))
    np.testing.assert_allclose(mesh.points[:, 2], 0.8, atol=1e-6)
    assert not one_cell(cuts.plane((0.5, 0.5, 0.5), 0.0, 90.0, shift=0.6))


def test_a_line_ends_where_it_ends(volume):
    """Inside a cell too; its own area, the water's depth along it."""
    mesh = volume.read_cut(1, cuts.line(LINE), ["pressure", "velocity"])
    s = np.concatenate([np.linspace(0, 1, 4001)[:-1], [1.0]])
    expected = 0.0
    for (x0, y0), (x1, y1) in zip(LINE[:-1], LINE[1:], strict=True):
        level = DEPTH + eta(x0 + s * (x1 - x0), y0 + s * (y1 - y0), 1)
        expected += level.mean() * math.hypot(x1 - x0, y1 - y0)
    # (the water's surface is flat between the grid's points, a metre apart)
    assert area(mesh) == pytest.approx(expected, rel=0.01)
    plan = mesh.points[:, :2]
    for end in LINE:
        assert np.hypot(*(plan - end).T).min() < 1e-5
    # linear over the depth, so exact
    z = mesh.points[:, 2]
    assert mesh.point_data["pressure"] == pytest.approx(1000 * 9.81 * (DEPTH - z), abs=0.05)
    assert mesh.point_data["velocity"][:, 2] == pytest.approx(z, abs=1e-5)
    assert mesh.outlines is not None and mesh.normals is not None


def test_files_and_store_give_the_same(tmp_path):
    run = make_run(tmp_path / "run", print_interval=0.5)
    files = volume_of(run)
    convert(run)
    store = volume_of(run)
    assert type(files) is not type(store)
    for cut in (
        cuts.line(LINE),
        cuts.plane((4.0, 2.0, 1.0), 20.0),
        cuts.plane((4.0, 2.0, 1.0), 20.0, 35.0),
    ):
        a, b = (d.read_cut(2, cut, ["pressure", "velocity"]) for d in (files, store))
        assert area(a) == pytest.approx(area(b), rel=2e-3)
        for mesh in (a, b):
            used = np.unique(mesh.triangles)
            z = mesh.points[used, 2]
            assert mesh.point_data["pressure"][used] == pytest.approx(9810 * (DEPTH - z), abs=0.05)


def test_along_an_axis_it_is_the_slice(volume):
    plain = volume.read_slice(1, 1, 2.0, ["velocity"])
    drawn = volume.read_cut(1, cuts.line([(0, 2.0), (8, 2.0)]), ["velocity"])
    endless = volume.read_cut(1, cuts.plane((3.3, 2.0, 0.0), 0.0), ["velocity"])
    for mesh in (drawn, endless):
        assert area(mesh) == pytest.approx(area(plain), rel=1e-5)
        np.testing.assert_allclose(mesh.points[:, 1], 2.0, atol=1e-6)
        # along it: u; through it, to the left of its way: v
        np.testing.assert_allclose(
            mesh.point_data[cuts.ALONG], mesh.point_data["velocity"][:, 0], atol=1e-6
        )
        np.testing.assert_allclose(mesh.point_data[cuts.ACROSS], 0.0, atol=1e-6)
    back = volume.read_cut(1, cuts.line([(8, 2.0), (0, 2.0)]), ["velocity"])
    np.testing.assert_allclose(
        back.point_data[cuts.ALONG], -back.point_data["velocity"][:, 0], atol=1e-6
    )


def test_through_grid_points_and_on_the_rim(volume):
    """A line over the grid's own points and edges has no gap and nothing twice."""
    diagonal = volume.read_cut(0, cuts.line([(0, 0), (4, 4)]), [])
    low, high = area(diagonal), 4 * math.sqrt(2)
    assert low == pytest.approx(high * 2.04, rel=0.05)
    edge = volume.read_cut(0, cuts.line([(0, 0), (8, 0)]), [])
    assert area(edge) in (pytest.approx(0.0), pytest.approx(16.0, rel=0.05))
    outside = volume.read_cut(0, cuts.line([(20, 20), (30, 20)]), ["velocity"])
    assert outside.n_points == 0 and cuts.ACROSS in outside.point_data


def test_a_bend_of_a_river(tmp_path):
    """A cross-section of a curvilinear grid: the discharge through it."""
    i, j = np.arange(13.0), np.arange(7.0)
    angle, radius = np.radians(90.0 * i / 12), 100.0 + 10.0 * j
    xc, yc = radius[:, None] * np.cos(angle), radius[:, None] * np.sin(angle)
    sigma = np.array([0.0, 0.5, 1.0])
    blocks = [((0, 0), (7, 7)), ((6, 0), (7, 7))]
    writer = StoreWriter.create(tmp_path / "REEF3D_NHFLOW.lagoon", solver="NHFLOW")
    out = writer.add_output(
        "volume", "sigma", i, j, {"velocity": 3}, blocks, sigma=sigma, xc=xc, yc=yc
    )
    bed, top = np.full(xc.shape, -2.0), np.zeros(xc.shape)
    z = sigma_heights(bed, top, sigma)
    turn = np.stack([-np.sin(angle), np.cos(angle), 0 * angle], axis=-1)  # round the bend
    velocity = np.broadcast_to(turn[None, None], (*z.shape, 3)).astype(np.float32)
    out.append(0.0, 0, [
        {"z_bed": bed[:, w], "z_surface": top[:, w], "velocity": velocity[:, :, w]}
        for w in (slice(0, 7), slice(6, 13))
    ])  # fmt: skip
    writer.close()
    (volume,) = (d for d in store_datasets(tmp_path / "REEF3D_NHFLOW.lagoon") if d.role == "volume")
    # from the inner bank to the outer, at 41 degrees: the flow crosses it from the right
    way = np.array([math.cos(math.radians(41)), math.sin(math.radians(41))])
    cut = cuts.line([tuple(90 * way), tuple(170 * way)])
    mesh = volume.read_cut(0, cut, ["velocity"])
    assert area(mesh) == pytest.approx(2.0 * 60.0, rel=0.02)
    used = np.unique(mesh.triangles)
    assert mesh.point_data[cuts.ACROSS][used] == pytest.approx(1.0, abs=0.01)
    assert mesh.point_data[cuts.ALONG][used] == pytest.approx(0.0, abs=0.02)
    cells = Dataset.read_cut(volume, 0, cut, ["velocity"])  # the hexahedra cut
    assert area(cells) == pytest.approx(area(mesh), rel=1e-3)


def test_only_the_tiles_beside_it_are_read(tmp_path, monkeypatch):
    nx, ny = 200, 160
    x, y, sigma = np.arange(nx, dtype=float), np.arange(ny, dtype=float), np.linspace(0, 1, 4)
    writer = StoreWriter.create(tmp_path / "REEF3D_NHFLOW.lagoon", solver="NHFLOW")
    out = writer.add_output(
        "volume", "sigma", x, y, {"pressure": 1}, [((0, 0), (nx, ny))], sigma=sigma
    )
    flat = np.zeros((ny, nx))
    out.append(0.0, 0, [
        {"z_bed": flat - 1, "z_surface": flat, "pressure": np.zeros((4, ny, nx))}
    ])  # fmt: skip
    writer.close()
    (volume,) = store_datasets(tmp_path / "REEF3D_NHFLOW.lagoon")
    asked = []
    array = volume.output.array(volume.output.blocks[0], "pressure")
    get = type(array).__getitem__
    monkeypatch.setattr(
        type(array), "__getitem__", lambda self, key: asked.append(get(self, key)) or asked[-1]
    )
    mesh = volume.read_cut(0, cuts.line([(3, 3), (190, 150)]), ["pressure"])
    assert mesh.n_triangles
    assert sum(a.size for a in asked) < 0.35 * 2 * 4 * nx * ny  # (pressure, bed, surface)


def test_an_item_along_a_line(tmp_path):
    s = Session()
    s.open_case(str(make_run(tmp_path / "run", print_interval=0.5)))
    item = s.add_slice_along(LINE, variable=cuts.ACROSS)
    props = s.scene.get(item).properties
    assert props["normal"] == "along a line" and props["line"] == "0.5 0.5; 4 3.2; 7.5 1"
    assert {cuts.ALONG, cuts.ACROSS} <= set(s.data.variable_choices(item))
    mesh = s.data.load(item)
    shown = s.data.display(item, mesh)
    low, high = s.data.value_range(item, mesh)
    assert shown.values is not None and low == pytest.approx(-high)
    # a flow texture and arrows on it, the lines of the grid
    s.set_properties(item, lic_of="velocity", vectors_of="velocity", grid_lines="dark")
    mesh = s.data.load(item)
    shown = s.data.display(item, mesh)
    texture = s.data.lic_texture(item, mesh, shown)
    assert texture is not None and len(texture.positions) == 2 * mesh.n_points
    assert s.data.vector_arrows(item, mesh, shown) is not None
    assert s.data.patch_outlines(item, mesh, shown) is not None
    # square to an axis again, it has no such velocity: coloured by what there is
    s.set_property(item, "normal", "y")
    assert s.scene.get(item).properties["variable"] == "velocity"
    assert s.data.load(item) is not None
    s.undo()
    assert s.scene.get(item).properties["variable"] == cuts.ACROSS
    again = Session.from_script(s.to_script())
    assert again.scene.get(item).properties == s.scene.get(item).properties


def test_a_line_not_drawn_yet_shows_nothing(tmp_path):
    s = Session()
    s.open_case(str(make_run(tmp_path / "run")))
    item = s.add_item("slice", normal="along a line")
    for text in ("", "1 1", "1 1; 1 1", "1 2 3; 4 5 6", "a b; c d"):
        s.set_property(item, "line", text)
        assert s.data.frame_key(item) is None
    s.set_property(item, "line", "1, 1\n6, 3")  # as pasted from a table
    assert s.data.load(item).n_triangles


def test_at_an_angle_moved_and_scaled(tmp_path):
    s = Session()
    s.open_case(str(make_run(tmp_path / "run", print_interval=0.5)))
    item = s.add_slice_at_an_angle(direction=30.0, lean=50.0)
    props = s.scene.get(item).properties
    assert (props["through_x"], props["through_y"]) == pytest.approx((4.0, 2.0))
    s.set_property(item, "position", 0.4)
    s.set_property("case-1", "exaggeration", 3.0)
    s.set_property(item, "lic_of", "velocity")
    mesh = s.data.load(item)
    normal = cuts._normal(30.0, 50.0)
    through = [props[f"through_{a}"] for a in "xyz"]
    np.testing.assert_allclose((mesh.points - through) @ normal, 0.4, atol=1e-5)
    assert s.data.lic_texture(item, mesh, s.data.display(item, mesh)) is not None


def test_cfd_only_in_the_water_and_between_outputs(tmp_path):
    from test_volume_between import STEP, cfd_run

    s = Session()
    case = s.open_case(str(cfd_run(tmp_path / "cfd")))
    low, high = s.data.case(case).by_role("volume").bounds(0)
    ends = [(float(low[0]), float(low[1])), (float(high[0]), float(high[1]))]
    item = s.add_slice_along(ends, variable=cuts.ALONG)
    assert s.scene.get(item).properties["water_only"]
    s.set_time(2 * STEP)
    mesh = s.data.load(item)
    assert mesh.point_data["phi"][np.unique(mesh.triangles)].min() > -1e-5
    s.data.start_between(0.01)
    half = s.data.load_drawn(item, 2.5 * STEP)
    assert half.n_triangles and cuts.ALONG in half.point_data
    flow, way = half.point_data["velocity"], np.subtract(ends[1], ends[0])
    along = flow[:, :2] @ way / np.hypot(*way)
    np.testing.assert_allclose(half.point_data[cuts.ALONG], along, atol=1e-4)


def test_a_strip_drawn_wider():
    """A 2D case as wide as the 3D cases beside it: the cut in the strip's own y."""
    cut = cuts.stretched(cuts.line([(0, 0), (8, 4)]), 0.0, 0.1, 0.0, 4.0)
    assert cut[1] == pytest.approx([(0, 0), (8, 0.1)])
    wide = cuts.plane((4.0, 2.0, 1.0), 30.0, 40.0)
    own = cuts.stretched(wide, 0.0, 0.1, 0.0, 4.0)
    normal, here = cuts._normal(*wide[2:]), cuts._normal(*own[2:])
    rng = np.random.default_rng(1)
    p = rng.uniform((0, 0, 0), (8, 0.1, 2), (50, 3))
    far = (p * (1, 40, 1) - wide[1]) @ normal
    near = (p - own[1]) @ here
    np.testing.assert_allclose(near / far, (near / far)[0], rtol=1e-6)


def test_lines_as_text():
    assert cuts.read_line("1 2; 3,4;\n 5\t6") == [(1, 2), (3, 4), (5, 6)]
    assert cuts.write_line([(1.0, 2.5), (3, 4)]) == "1 2.5; 3 4"
    with pytest.raises(ValueError, match="x y"):
        cuts.read_line("1 2 3")
    with pytest.raises(ValueError, match="two points"):
        cuts.line([(1, 1), (1, 1)])
    with pytest.raises(ValueError, match="200 points"):
        cuts.line([(k, 0) for k in range(300)])
