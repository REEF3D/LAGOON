# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The Wave basin look in the 3D view (lagoonviz.render.basin), off screen, on a GPU."""

import numpy as np
import pytest
from test_water import _view, gpu, sea_session  # noqa: F401 (a fixture)

from lagoonviz.render.basin import LightNet, colours, light_in_water, spread


def _surface(n=121, long=2.0, high=0.03):
    """Waves along x on a square of 6 m: points, slopes and the heights."""
    x, y = np.meshgrid(np.linspace(0, 6, n), np.linspace(0, 6, n))
    k = 2 * np.pi / long
    z = 0.5 * high * np.cos(k * x)
    slopes = np.stack([-0.5 * high * k * np.sin(k * x), 0 * x], -1).reshape(-1, 2)
    return np.stack([x, y, z], -1).reshape(-1, 3), slopes, z


def test_light_gathers_under_the_crests():
    points, slopes, z = _surface()
    for folds in (False, True):
        canvas, bent = LightNet()._map(points, slopes, np.ones(len(points), bool), folds)
        k = np.pi
        assert bent.min() == pytest.approx(-0.015 * k * k, rel=0.2)  # as the waves are curved
        row = bent[bent.shape[0] // 2]
        x = canvas.low[0] + (np.arange(len(row)) + 0.5) * canvas.cell
        inside = (x > 0.3) & (x < 5.7)
        assert np.corrcoef(row[inside], np.cos(k * x[inside]))[0, 1] < -0.98
    dry = np.ones(len(points), bool)
    dry[points[:, 0] > 3] = False
    canvas, bent = LightNet()._map(points, slopes, dry, False)
    assert not bent[:, int(4.0 / canvas.cell) :].any()  # none where there is no water


def test_the_light_goes_down_steeper_in_the_water():
    from lagoonviz.core.looks import LOOK_SUNS

    sun = np.array(LOOK_SUNS["wave_basin"]) / np.linalg.norm(LOOK_SUNS["wave_basin"])
    inside = light_in_water()
    assert np.linalg.norm(inside) == pytest.approx(1.0) and inside[2] > sun[2]
    assert inside[0] * sun[1] == pytest.approx(inside[1] * sun[0])


def test_the_hall_has_windows_on_one_side_and_lamps_over_it():
    up, window, wall, down = colours(
        np.array([[0.0, 0.001, 1.0], [0.05, 1.0, 0.2], [0.05, -1.0, 0.2], [0.0, 0.0, -1.0]])
    )
    assert window.min() > 0.85 > wall.max() and down[2] > 1.3 * down[0]
    fan = np.stack([np.linspace(-1, 1, 400), np.full(400, 0.3), np.ones(400)], -1)
    assert colours(fan).max() > 1.5 and np.isfinite(up).all()


@gpu
def test_the_wave_basin_look_draws_the_hall(sea_session):  # noqa: F811
    view = _view(sea_session, "wave_basin")
    first = view.render(1.0)[..., :3].astype(int)
    scene, scenery = view.scene, view.scene.scenery
    assert {"hall floor", "hall", "hall things", "hall beams"} <= set(scenery._drawn)
    assert not scene._around and scene._hall is not None  # no sea round a basin
    assert first.std() > 10
    # one sees into it from outside: no beams in the way; from inside they are there
    assert not scenery.shown("hall beams").visible
    middle = np.array([*scene._hall.middle, scene._hall.level + 2 * scene._hall.unit])
    scene.camera.local.position = middle
    scene.camera.look_at(tuple(middle + (1.0, 0.2, 0.4)))
    view._camera_set = True
    view.render(1.0)
    assert scenery.shown("hall beams").visible
    # the session's sun and sky do not get in
    sea_session.set_sun(azimuth=10, elevation=80)
    sea_session.set_sky("night")
    fresh = _view(sea_session, "wave_basin")
    assert np.abs(fresh.render(1.0)[..., :3].astype(int) - first).max() <= 2
    # off: the domain alone
    sea_session.set_sea_look(hall=False, look="wave_basin")
    fresh.render(1.0)
    assert not fresh.scene.scenery._drawn


@gpu
def test_the_hall_goes_with_the_look(sea_session):  # noqa: F811
    plain = _view(sea_session, "sea").render(1.0)[..., :3].astype(int)
    view = _view(sea_session, "sea")
    view.render(1.0)
    view.scene.set_style("wave_basin")
    view.render(1.0)
    assert view.scene.scenery._drawn
    view.scene.set_style("sea")
    after = view.render(1.0)[..., :3].astype(int)
    assert view.scene._hall is None and not view.scene.scenery._drawn
    assert np.abs(after - plain).max() <= 2  # as if it had never been there


@gpu
def test_the_waves_draw_a_net_of_light_on_the_floor(sea_session):  # noqa: F811
    view = _view(sea_session, "wave_basin")
    view.render(1.0)
    x, y = view.scene._hall.middle
    view.scene.camera.local.position = (x, y - 1.0, view.scene._hall.level + 4.0)
    view.scene.camera.look_at((x, y, view.scene._hall.level))
    view._camera_set = True
    lit = view.render(1.0)[..., :3].astype(int)
    assert view.scene._net is not None and view.scene._net.texture is not None
    sea_session.set_sea_look(caustics=False, look="wave_basin")
    even = view.render(1.0)[..., :3].astype(int)
    # (on four by eight cells of a metre it is faint, but all over the floor)
    assert (np.abs(lit - even) > 0).mean() > 0.2


@gpu
def test_gauges_stand_in_the_basin(sea_session):  # noqa: F811
    from lagoonviz.core.data.manager import GaugeMarks

    view = _view(sea_session, "wave_basin")
    view.render(1.0)
    hall = view.scene._hall
    x, y = hall.middle
    staffs = np.array([[[x, y, hall.floor], [x, y, hall.deck]]], np.float32)
    dots = np.array([[x, y, hall.level]], np.float32)
    marks = GaugeMarks("series-9", ["g"], staffs, dots, ["#ff0000"], True)
    scene = view.scene
    scene.update_gauges(marks)
    scene._update_scenery()
    assert scene.scenery.shown("wave gauges") is not None
    assert not any(child.visible for child in scene._gauges["series-9"].children)
    scene.set_style("studio")
    scene._update_scenery()
    assert all(child.visible for child in scene._gauges["series-9"].children)


@gpu
def test_the_water_looks_for_things_only_where_they_are(sea_session):  # noqa: F811
    view = _view(sea_session, "wave_basin")
    view.render(1.0)
    scene = view.scene
    hall = scene._hall
    inside = scene._things_in_basin([], hall.level)
    assert inside[0][2] < inside[0][0] and inside[1][2] < inside[1][0]  # nothing: no box
    x, y = hall.middle
    scene._gauge_places = np.array([[x - 1.0, y], [x + 0.5, y + 2.0]])
    under, over, tall = scene._things_in_basin([], hall.level)
    assert under == over and under[0] < x - 1.0 and under[3] > y + 2.0
    assert under[2] - under[0] < 1.5 + 0.2 * hall.unit and tall > 0


@gpu
def test_smaller_pictures_in_a_large_window_only(sea_session):  # noqa: F811
    from lagoonviz.render.scene_parts import water

    view = _view(sea_session, "wave_basin")
    view.render(1.0)
    pictures = view.scene._water
    assert pictures.mirror is not None  # (the basin's edge, though no body stands in it)
    film = pictures.mirror.size
    view.scene.live = True
    most, water.LIVE_PIXELS = water.LIVE_PIXELS, 0.25 * np.prod(film)
    try:
        view.render(1.0)
    finally:
        water.LIVE_PIXELS = most
    assert np.divide(pictures.mirror.size, film) == pytest.approx([0.5, 0.5], abs=0.01)
    view.scene.live = False
    view.render(1.0)
    assert pictures.mirror.size == film


@gpu
def test_soft_light_has_no_shapes(sea_session):  # noqa: F811
    """The water mirrors the lamps' light, but not each lamp; as bright on the whole."""
    view = _view(sea_session, "wave_basin")
    view.render(1.0)
    hall, camera = view.scene._hall, view.scene.camera
    x, y = hall.middle
    # down on the water, where it mirrors the ceiling
    camera.local.position = (x, y - 0.5 * hall.unit, hall.level + 3.0 * hall.unit)
    camera.look_at((x, y, hall.level))
    view._camera_set = True

    def picture(soft):
        sea_session.set_sea_look(look="wave_basin", soft_light=soft, caustics=False)
        image = view.render(1.0)[..., :3].astype(float).mean(axis=2)
        shell = view.scene.scenery.shown("hall").children[0].material
        assert shell.uniform_buffer.data["even"] == pytest.approx(spread(soft))
        return image

    clear, half, soft = picture(0.0), picture(0.5), picture(1.0)
    edges = [np.quantile(np.abs(np.diff(p, axis=1)), 0.995) for p in (clear, half, soft)]
    assert edges[0] > 3.0 * max(edges[1:])
    assert abs(soft.mean() - clear.mean()) < 12.0
    np.testing.assert_array_equal(picture(0.0), clear)


def test_no_shader_takes_the_tanh_of_a_large_number():
    """On some graphics cards, Apple's among them, that is not a number, and what it lights is
    black: soft light at low values left holes in the picture."""
    import re
    from pathlib import Path

    from lagoonviz.render import basin

    assert "clamp(vec2<f32>(x + half, x - half) / b, vec2<f32>(-9.0)" in basin.WGSL
    for path in Path(basin.__file__).parent.rglob("*.py"):
        for line in path.read_text(encoding="utf-8").splitlines():
            bare = re.findall(r"(?<![\w.])(?:tanh|sinh|cosh)\((?!to\.)", line)
            assert not bare, f"{path.name}: {line.strip()}"
