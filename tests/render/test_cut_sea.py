# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""CFD's free surface in the Sea and Harbour looks (lagoonviz.render.cut_sea): light from the
right side, the sea around a surface cut from a volume, natural colours as a case opens."""

import shutil

import numpy as np
import pytest
from reef3d_fixtures import DEPTH, make_run
from test_water import _surface, _view, gpu

from lagoonviz.render.cut_sea import SeaAroundCut, calmed, edge_heights, faces_up, round_the_box


def _in_pieces(points, triangles, normals):
    """A surface whose triangles share no points, its normals into the water: as CFD's."""
    flat = np.asarray(triangles).ravel()
    return points[flat], np.arange(len(flat), dtype=np.uint32).reshape(-1, 3), -normals[flat]


def _sea(level=3.0, **more):
    points, triangles, normals = _in_pieces(*_surface(**more))
    sea = SeaAroundCut()
    p, t, n = sea(points, triangles, -normals, level)
    return sea, points, p, t, n


def test_which_way_the_normals_point():
    points, triangles, normals = _surface()
    assert faces_up(points, normals, triangles) == 1.0
    assert faces_up(points, -normals, triangles) == -1.0
    # a jet over the water: its under side faces down, and most of it still up
    over = points[:200] + np.float32([0, 0, 1])
    p = np.concatenate([points, over])
    n = np.concatenate([normals, -normals[:200]])
    few = triangles[(triangles < 200).all(axis=1)] + len(points)
    assert faces_up(p, -n, np.concatenate([triangles, few])) == -1.0
    assert faces_up(p, n, np.zeros((0, 3), np.uint32)) == 1.0


def test_it_joins_the_edge_and_ends_flat():
    sea, _, p, t, n = _sea()
    m = len(sea._edge)
    assert np.isfinite(p).all() and np.isfinite(n).all() and t.max() < len(p)
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-5)
    edge = p[:m]
    on = np.isin(edge[:, 0], [0, 20]) | np.isin(edge[:, 1], [0, 10])
    assert on.all()
    # (straight between the points of the surface, 0.5 m apart)
    assert np.allclose(edge[:, 2], 3.0 + 0.2 * np.cos(0.8 * edge[:, 0]), atol=0.012)
    rings = p[: m * (len(sea._distances) + 1)].reshape(-1, m, 3)
    assert np.allclose(rings[-1][:, 2], 3.0, atol=1e-4)
    # no crease along the side: the wave goes on where it is, and dies out from there
    side = np.flatnonzero((edge[:, 1] == 0) & (edge[:, 0] > 3) & (edge[:, 0] < 17))
    assert np.allclose(rings[1][side, 0], edge[side, 0])
    assert np.abs(n[m : 2 * m][side, 1]).max() < 0.02
    # it lies round the domain, not over it, and none of it is turned over
    outside = t[(t < rings.size // 3).all(axis=1)]
    at = p[outside].mean(axis=1)
    assert not ((at[:, 0] > 0) & (at[:, 0] < 20) & (at[:, 1] > 0) & (at[:, 1] < 10)).any()
    a, b, c = (p[outside[:, k]].astype(float) for k in range(3))
    assert (np.cross(b - a, c - a)[:, 2] >= -1e-3).all()


def test_the_rings_stay_when_the_cells_change():
    """CFD's surface has other triangles at every output: the sea around must not swim."""
    points, triangles, normals = _in_pieces(*_surface())
    sea = SeaAroundCut()
    first = sea(points, triangles, -normals, 3.0)
    other = sea(*_in_pieces(*_surface(nx=81, ny=41, dx=0.25))[:2], np.tile([0, 0, 1.0], (38400, 1)), 3.0)  # fmt: skip  # noqa: E501
    assert np.array_equal(first[0][:, :2], other[0][:, :2]) and first[1] is other[1]


def test_a_drop_at_the_side_raises_no_ridge_and_a_jet_is_closed():
    points, triangles, normals = _in_pieces(*_surface(amplitude=0.0))
    # a drop cut by the side y = 0, from 4.0 to 4.4 m, 0.3 m wide
    ring = [(8.0, 4.2), (8.15, 4.0), (8.3, 4.2), (8.15, 4.4)]
    drop = [(*a, *b) for a, b in zip(ring, ring[1:] + ring[:1], strict=True)]
    more = np.float32([[(x, 0, z), (u, 0, w), (8.15, 0.2, 4.2)] for x, z, u, w in drop])
    points = np.concatenate([points, more.reshape(-1, 3)])
    triangles = np.arange(len(points), dtype=np.uint32).reshape(-1, 3)
    normals = np.concatenate([normals, np.tile(np.float32([0, 0, -1]), (12, 1))])
    edge, sides, along = round_the_box((0, 0), (20, 10), 0.05)
    top, _, foot, under = edge_heights(points, triangles, normals, (0, 0), (20, 10), sides, along)
    k = np.argmin(np.abs(edge - (8.15, 0)).sum(axis=1))
    assert top[k] == pytest.approx(4.4, abs=0.02) and foot[k] == pytest.approx(3.0)
    assert under[k] == pytest.approx(4.0, abs=0.02)
    assert np.isneginf(under[np.argmin(np.abs(edge - (4, 0)).sum(axis=1))])
    assert calmed(top, 0.05).max() < 3.15


def test_a_side_without_water_is_still():
    """A dam break: the domain is the bed's, the sea lies still where it is dry."""
    points, triangles, normals = _in_pieces(*_surface(nx=11, amplitude=0.0, level=4.0))
    bed = np.array([[0, 0, 0], [20, 0, 0], [20, 10, 0], [0, 10, 0]], float)
    sea = SeaAroundCut()
    p, _, _ = sea(points, triangles, -normals, 3.0, bed)
    edge = p[: len(sea._edge)]
    assert np.allclose(edge[edge[:, 0] < 5, 2], 4.0) and np.allclose(edge[edge[:, 0] > 6, 2], 3.0)
    assert sea(np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 3)), 3.0) is None


@pytest.fixture
def cfd(tmp_path):
    from lagoonviz.core import Session

    make_run(tmp_path / "run", "CFD")
    (tmp_path / "run" / "ctrl.txt").write_text(f"N 40 3\nP 30 1.0\nF 60 {DEPTH + 0.05}\n")
    for name in ("REEF3D_CFD_VTP_FSF", "REEF3D_CFD_VTP_BED"):  # CFD writes a volume only
        shutil.rmtree(tmp_path / "run" / name)
    session = Session()
    session.open_case(tmp_path / "run")
    return session


def test_natural_as_the_case_opens(cfd):
    from lagoonviz.core.legend import colour_bars

    water = next(i for i in cfd.scene if i.kind == "iso_surface")
    assert water.properties["variable"] == "velocity"
    assert cfd.data.has_default_colours(water.id)
    assert water.visible
    assert water.id not in [b.item_id for b in colour_bars(cfd, look="sea")]
    assert water.id in [b.item_id for b in colour_bars(cfd, look="studio")]
    shown = cfd.data.display(water.id, cfd.data.load(water.id))
    assert shown.level == pytest.approx(DEPTH + 0.05)  # (its outputs do not say it)
    cfd.set_property(water.id, "colormap", "rainbow")  # chosen: kept
    assert not cfd.data.has_default_colours(water.id)


@gpu
@pytest.mark.parametrize("look", ["sea", "harbour"])
def test_it_is_drawn_as_the_sea_out_to_the_horizon(cfd, look):
    """It was one flat colour, as seen from under water, over a block of sand in the air."""
    view = _view(cfd, look)
    image = view.render(1.0)[..., :3].astype(float)
    water = next(i.id for i in cfd.scene if i.kind == "iso_surface")
    shown = view.scene._shown[water]
    assert shown.display.values is None
    assert view.scene._faces(shown) == -1.0
    assert view.scene._around[water][1].visible
    low = image[-60:]  # the foreground: water, with ripples in it
    assert low.std(axis=(0, 1)).max() > 1.0
    again = view.render(1.0)[..., :3].astype(float)
    assert np.abs(again - image).max() <= 2  # a time has one picture (but for rounding)
    cfd.set_sea_look(ocean=False)
    view.render(1.0)
    assert water not in view.scene._around


def test_an_older_session_gets_the_white_water_setting(cfd, tmp_path):
    from lagoonviz.core import Session

    water = next(i.id for i in cfd.scene if i.kind == "iso_surface")
    del cfd.scene.get(water).properties["foam"]
    cfd.save(tmp_path / "s.lagoon-session")
    session = Session.open(tmp_path / "s.lagoon-session")
    assert session.scene.get(water).properties["foam"] == "medium"


@gpu
def test_the_foam_is_as_much_as_wanted(cfd, monkeypatch):
    """CFD's white water could not be set: always medium."""
    view = _view(cfd, "sea")
    view.render(1.0)
    water = next(i.id for i in cfd.scene if i.kind == "iso_surface")
    shown = view.scene._shown[water]
    monkeypatch.setattr(view.scene._water, "has_foam", True)  # (nothing breaks in this run)
    assert view.scene._foam_amount(shown) == 1.0
    cfd.set_sea_look(foam=0.25)
    view.render(1.0)
    view.scene._water.has_foam = True
    assert view.scene._foam_amount(shown) == 0.25
    cfd.set_property(water, "foam", "none")
    view.render(1.0)
    view.scene._water.has_foam = True
    assert view.scene._foam_amount(view.scene._shown[water]) == 0.0
    # its pattern is as large as the waves, not as the fine cells, however the look is set
    for wet in (True, False):
        view.scene._water.waves = 0.0
        cfd.set_sea_look(wet=wet, spray=True)
        cfd.set_property(water, "foam", "medium")
        view.render(1.0)
        assert view.scene._water.waves > 0
    view.scene._water.waves = 3.0
    assert view.scene._foam_tile(shown, 0.1) == 3.0
    assert view.scene._caps_tile(shown) == pytest.approx(0.6 * 260.0)
    view.scene._draw_rollers()
    assert view.scene._roller is None


@gpu
def test_the_bed_of_a_domain_in_the_open_sea_has_no_edge(cfd):
    """It was a slab with straight sides in the water; without the ocean it is all seen."""
    view = _view(cfd, "sea")
    water = next(i.id for i in cfd.scene if i.kind == "iso_surface")
    for ocean in (True, False):
        cfd.set_sea_look(ocean=ocean)
        view.render(1.0)
        shown = view.scene._shown[water]
        size = np.asarray(shown.high)[:2] - np.asarray(shown.low)[:2]
        box = shown.mesh.material.uniform_buffer.data["bed_box"]
        assert np.allclose(box[2:], size if ocean else 0.0, atol=1e-3)


def test_foam_lasts_as_long_as_wanted(cfd, monkeypatch):
    from lagoonviz.render.foam_layer import DRIFT, FoamLayer

    layer = FoamLayer(cfd)
    assert layer.picture(0.0) is not None
    middle = layer.canvas.low + 0.5 * layer.canvas.size
    # breaks at the first output only
    monkeypatch.setattr(
        layer,
        "_paint_breaking",
        lambda field, start, end, dt: (
            layer.canvas.paint(field, middle[None], 1.0, 0.2) if layer._now == 0 else None
        ),
        raising=False,
    )
    monkeypatch.setattr(layer, "_paint_bodies", lambda *_: None)
    came = FoamLayer._came

    def counted(field, t0, stops):
        layer._now = 0 if t0 < layer.outputs[1] else 1
        return came(layer, field, t0, stops)

    monkeypatch.setattr(layer, "_came", counted)
    layer._now, left = 0, {}
    time = float(layer.outputs[-1])
    for lasting in (1.0, 3.0, 0.2, 0.0):
        cfd.set_sea_look(foam_life=lasting)
        layer._ticks.clear()
        left[lasting] = float(layer.picture(time).density.max())
    assert left[3.0] > left[1.0] > left[0.2] >= left[0.0]
    assert left[1.0] > 0.01 and left[0.0] < 1e-6
    assert layer.lasts == pytest.approx(1e-3 * layer.life)
    # the pattern is not carried through a breaker's shear for all of the foam's life
    assert layer._pattern_life < DRIFT * layer.life
