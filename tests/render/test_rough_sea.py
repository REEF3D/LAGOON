# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A rough sea in the Sea look: whitecaps, the waves around the domain, clouds with a body,
the weathered paint of bodies and the film camera."""

import numpy as np
import pytest
from coral_landing import landing
from test_water import gpu

from lagoonviz.core.data.sea_waves import Sea, SeaWaves
from lagoonviz.render import water


def _grid(n=41, size=200.0):
    x = np.linspace(0, size, n)
    xy = np.stack(np.meshgrid(x, x, indexing="ij"), -1).reshape(-1, 2)
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]
    faces = [np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]
    return xy, np.concatenate(faces).astype(np.uint32)


def test_the_sea_around_has_the_waves_of_the_theory():
    k = 2 * np.pi / 100.0
    waves = SeaWaves(*(np.array([v]) for v in (1.5, np.sqrt(9.81 * k), 0.3, k, 0.0)))
    xy, faces = _grid()
    eta, sx, sy = Sea(waves, xy).at(7.0)
    points = np.column_stack([xy, 5.0 + eta])
    normals = np.column_stack([-sx, -sy, np.ones(len(xy))])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    p, t, n = water.SeaAround()(points, faces, normals, 5.0, None, (waves, 7.0))
    assert p.shape == n.shape and t.max() < len(p)
    out = np.hypot(*(p[:, :2] - 100.0).T)
    near, far = out < 400, out > water.WAVES_OUT * 200 + 200
    there = Sea(waves, p[near, :2]).at(7.0)[0]
    print(
        np.abs(p[near, 2] - 5.0 - there).max(),
        out[near][np.argmax(np.abs(p[near, 2] - 5.0 - there))],
    )
    assert np.abs(p[near, 2] - 5.0 - there).max() < 0.02  # they go on without a seam
    assert np.abs(p[far, 2] - 5.0).max() < 0.02  # and end before the horizon
    # without them the edge dies out as before
    still = water.SeaAround()(points, faces, normals, 5.0)[0]
    assert np.abs(still[np.hypot(*(still[:, :2] - 100.0).T) > 500, 2] - 5.0).max() < 0.02


def test_whitecaps_cover_as_much_as_in_nature():
    caps = water.Whitecaps(texels=512)
    cover = np.mean([(caps.density(t) > 0.45).mean() for t in (0.0, 31.3, 77.7)])
    assert 0.5 * water.CAPS_COVER < cover < 1.7 * water.CAPS_COVER
    a, b = caps.density(12.0), caps.density(12.1)
    assert np.array_equal(a, caps.density(12.0)) and a.max() <= 1.0  # a time has one picture
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.9 and not np.array_equal(a, b)


def test_the_parts_of_a_painted_body_are_known(tmp_path):
    from lagoonviz.core.coral.shapes import dress, stl_rest

    case = landing(tmp_path / "case") or tmp_path / "case"
    rest = stl_rest(case / "ship.stl")
    assert rest.shape == (72, 4) and rest[:, 0].min() == pytest.approx(-32.5, abs=0.2)
    assert np.allclose(rest[:, 3] % 1 * 1000, 65.0, atol=0.5)  # its length
    made = dress(case, [24, 12])
    assert made.rest[0] is not None and made.rest[1] is None  # (not painted)


@gpu
def test_clouds_with_a_body():
    from lagoonviz.render import cloudscape

    angle = np.radians(np.arange(0, 360, 6))
    d = np.concatenate(
        [np.stack([np.cos(angle), np.sin(angle), np.full(60, np.tan(e))], 1) for e in (0.2, 0.7)]
    )
    d /= np.linalg.norm(d, axis=1)[:, None]
    light, through = cloudscape.clouds(d, (0.6, 0.2, 0.5), 0.68, 3.0)
    assert light.shape == (120, 2) and np.isfinite(light).all() and light.min() >= 0
    assert (through < 0.2).any() and (through > 0.6).any()  # clouds and gaps
    none = cloudscape.clouds(d, (0.6, 0.2, 0.5), 0.0)
    assert none[1].min() == pytest.approx(1.0) and none[0].max() == 0.0


@gpu
def test_weathered_paint_and_the_film_camera_are_drawn(tmp_path):
    import pygfx as gfx

    from lagoonviz.render import solids

    if not solids.available():
        pytest.skip("this pygfx has another shader")
    pictures = []
    for worn in (0.0, 1.0):
        geometry = gfx.plane_geometry(50, 50)
        points = geometry.positions.data
        rest = np.column_stack([points[:, 0], np.zeros(len(points)), points[:, 1]])
        geometry.rest = gfx.Buffer(np.column_stack([rest, np.full(len(points), 0.1)]).astype("f4"))
        geometry.colors = gfx.Buffer(np.full((len(points), 3), 0.5, np.float32))
        material = solids.solid_classes()[0](color_mode="vertex", side="both", roughness=0.6)
        material.set(weathering=worn)
        from rendercanvas.offscreen import RenderCanvas

        canvas = RenderCanvas(size=(120, 120), pixel_ratio=1)
        renderer, scene, camera = gfx.WgpuRenderer(canvas), gfx.Scene(), gfx.OrthographicCamera(50)
        renderer.effect_passes = (solids.lens_class()(), *renderer.effect_passes)
        scene.add(gfx.Mesh(geometry, material), gfx.AmbientLight(intensity=2.0))
        camera.local.z = 10
        canvas.request_draw(lambda r=renderer, s=scene, c=camera: r.render(s, c))
        pictures.append(np.asarray(canvas.draw())[..., :3].astype(float))
    assert pictures[0].mean() > 20
    assert pictures[1].std() > 2 * pictures[0][30:90, 30:90].std()  # joints, streaks, rust


@gpu
def test_the_rough_sky_grows_dark_after_sunset():
    from lagoonviz.render import cloudscape, sky

    if cloudscape.clouds(np.array([[0.0, 0.0, 1.0]]), (0.6, 0.2, 0.5), 0.5) is None:
        pytest.skip("no GPU makes these clouds")
    angle = np.radians(np.arange(0, 360, 12))
    d = np.concatenate(
        [np.stack([np.cos(angle), np.sin(angle), np.full(30, np.tan(e))], 1) for e in (0.2, 0.9)]
    )
    d /= np.linalg.norm(d, axis=1)[:, None]
    seen = []
    for height in (20.0, -2.5, -7.0, -14.0):
        sun = np.array([np.cos(np.radians(height)), 0.0, np.sin(np.radians(height))])
        seen.append(np.clip(sky.sky_picture(d, sun, "rough", 0.0), 0, 1).mean(axis=0))
    noon, dusk, late, night = seen
    assert noon.mean() > 1.3 * dusk.mean() > 1.3 * late.mean()
    assert late.max() < 0.35 and night.max() < 0.35  # (its clouds were as fire)


def test_the_film_camera_takes_the_place_of_the_camera_look():
    from lagoonviz.core.looks import SEA_GROUPS, SEA_OPTIONS

    named = [name for group in SEA_GROUPS.values() for name in group]
    assert sorted(named) == sorted(set(named)) and set(named) <= set(SEA_OPTIONS)
    assert {"camera", "lens", "weathering", "cloud_shadows"} <= set(named)
