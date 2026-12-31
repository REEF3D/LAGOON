# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The Sea look's water (lagoonviz.render.water): ripples, the sea around the domain, the
mirror camera (NumPy), and what the 3D view draws (off screen, on a GPU)."""

import numpy as np
import pytest

from lagoonviz.render.water import (
    REACH,
    RIPPLE_TILE_MOST,
    Ripples,
    SeaAround,
    cell_size,
    film_time,
    flat_sea,
    mirror_matrices,
    ripple_slope,
    ripple_tile,
    ripple_time,
)


def _surface(nx=41, ny=21, dx=0.5, amplitude=0.2, level=3.0):
    x, y = np.meshgrid(np.arange(nx) * dx, np.arange(ny) * dx)
    z = level + amplitude * np.cos(0.8 * x)
    points = np.stack([x, y, z], -1).reshape(-1, 3).astype(np.float32)
    i = np.arange(nx * ny).reshape(ny, nx)
    a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
    triangles = np.concatenate(
        [np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]
    )
    normals = np.tile(np.array([0, 0, 1], np.float32), (len(points), 1))
    return points, triangles.astype(np.uint32), normals


# ======================================================================== ripples
def test_ripples_have_unit_slope_and_tile_and_repeat():
    ripples = Ripples(64)
    slopes = ripples.slopes(3.0, 5.0)
    assert slopes.shape == (64, 64, 4)
    assert np.mean([ripples.slopes(t, 5.0)[..., 2].mean() for t in range(20)]) == pytest.approx(
        1.0, rel=0.05
    )
    assert abs(slopes[..., :2].mean()) < 1e-6  # no slope left over: it tiles
    assert np.array_equal(slopes, ripples.slopes(3.0, 5.0))  # a time has one picture
    # slopes of one surface: d(slope x)/dy = d(slope y)/dx
    k = np.fft.fftfreq(64, 1 / 64)
    along_y = np.fft.ifft2(1j * k[:, None] * np.fft.fft2(slopes[..., 0])).real
    along_x = np.fft.ifft2(1j * k[None, :] * np.fft.fft2(slopes[..., 1])).real
    assert np.allclose(along_y, along_x, atol=1e-3 * np.abs(along_y).max())


def test_ripples_travel_as_deep_water_waves():
    """After the period of a wave of the tile its part of the field is back."""
    ripples = Ripples(32)
    row, column = np.unravel_index(np.argmax(np.abs(ripples.heights)), ripples.heights.shape)
    k = 2 * np.pi * ripples.k[row, column] / 5.0
    period = 2 * np.pi / np.sqrt(9.81 * k)

    def part(t):
        return np.fft.fft2(ripples.slopes(t, 5.0)[..., 0])[row, column]

    assert part(period) == pytest.approx(part(0.0), rel=1e-4)
    assert abs(part(period / 2) - part(0.0)) > 0.5 * abs(part(0.0))


def test_ripples_follow_the_grid_and_the_outputs():
    assert ripple_tile(0.01) == pytest.approx(0.24)  # a flume
    assert ripple_tile(500.0) == RIPPLE_TILE_MOST  # a storm surge
    assert ripple_slope(0.24) < 0.5 * ripple_slope(40.0)
    assert ripple_time(12.0, 0.04, 40.0) == 12.0  # a film's outputs: real time
    slow = ripple_time(7200.0, 600.0, 40.0) - ripple_time(6600.0, 600.0, 40.0)
    assert 0 < slow < 1.0  # outputs ten minutes apart: no jumps
    assert ripple_time(5.0, None, 1.0) == 5.0
    # a flood that runs 50 times as fast: ripples on the screen as fast as in nature
    for clock in (lambda t: ripple_time(t, 2.0, 48.0), lambda t: film_time(t, 2.0)):
        assert clock(102.0) - clock(100.0) == pytest.approx(0.04)


# ======================================================================== the sea around
def test_the_sea_around_joins_the_edge_and_ends_flat():
    points, triangles, normals = _surface()
    sea = SeaAround()
    q, faces, n = sea(points, triangles, normals, 3.0)
    edge = 2 * (41 + 21) - 4
    on_edge = {tuple(p) for p in np.round(q[:edge].astype(float), 4)}
    assert on_edge <= {tuple(p) for p in np.round(points.astype(float), 4)}
    far = np.hypot(*(q[:, :2] - points[:, :2].mean(axis=0)).T) > 60
    assert np.allclose(q[far, 2], 3.0, atol=1e-3)  # the waves died out
    assert np.abs(q[:, :2]).max() > 0.9 * REACH * 20.0  # out to the horizon
    corners = q[faces].astype(float)
    up = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 2]
    assert (up >= -1e-3).all() and np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-5)
    # the next frame: other heights, the same rings
    points2 = points.copy()
    points2[:, 2] = 3.0
    q2, faces2, _ = sea(points2, triangles, normals, 3.0)
    assert faces2 is faces and np.allclose(q2[:, 2], 3.0)


def test_a_flat_sea_fills_around_any_outline():
    """An L-shaped domain: sea in its notch, none over the domain itself."""
    x, y = np.meshgrid(np.linspace(0, 10, 101), np.linspace(0, 10, 101))
    keep = (x < 4) | (y < 4)
    points = np.stack([x[keep], y[keep], 0 * x[keep]], 1)
    q, faces = flat_sea(points, 0.1, 1.5, 1000.0)
    assert np.allclose(q[:, 2], 1.5)
    middle = q[faces].mean(axis=1)[:, :2]
    inside = ((middle > 0.6) & (middle < 9.4)).all(axis=1)
    notch = inside & (middle > 4.6).all(axis=1)
    domain = inside & ((middle < 3.4).any(axis=1))
    assert notch.sum() > 100 and not domain.any()
    corners = q[faces].astype(float)
    area = 0.5 * np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 2]
    assert (area > 0).all()
    assert area.sum() == pytest.approx(2000.0**2 - 64.0, rel=1e-4)  # no gap, no overlap


def test_cell_size_is_a_cells_side():
    points, triangles, _ = _surface(dx=0.25)
    assert cell_size(points, triangles) == pytest.approx(0.25)


# ======================================================================== mirror
def test_the_mirror_camera_sees_what_the_water_mirrors():
    """A point of the water and what it mirrors project to one place, and what lies
    under water is cut off."""
    level = 2.0
    eye = np.array([10.0, -20.0, 8.0])
    forward = np.array([-0.3, 0.9, -0.2])
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, (0, 0, 1))
    right /= np.linalg.norm(right)
    world = np.eye(4)
    world[:3, 0], world[:3, 1], world[:3, 2] = right, np.cross(right, forward), -forward
    world[:3, 3] = eye
    near, far, f = 0.1, 1e4, 1.8
    projection = np.zeros((4, 4))
    projection[0, 0], projection[1, 1] = f, f
    projection[2, 2], projection[2, 3] = -far / (far - near), -far * near / (far - near)
    projection[3, 2] = -1.0
    mirrored, oblique = mirror_matrices(world, projection, level)
    assert np.linalg.det(mirrored[:3, :3]) == pytest.approx(1.0)  # a camera, not its mirror
    assert mirrored[2, 3] == pytest.approx(2 * level - eye[2])

    def project(p):
        clip = oblique @ np.linalg.inv(mirrored) @ np.append(p, 1.0)
        return clip[:3] / clip[3]

    on_water = np.array([6.0, 5.0, level])
    ray = on_water - eye
    bounced = on_water + 0.7 * ray * (1, 1, -1)
    assert np.allclose(project(on_water)[:2], project(bounced)[:2])
    assert project(on_water)[2] == pytest.approx(0.0, abs=1e-9)  # the water: the near plane
    assert 0 < project(bounced)[2] < 1
    assert project(bounced * (1, 1, 0))[2] < 0  # under water: cut


# ======================================================================== drawn
def _adapter() -> bool:
    try:
        import wgpu

        request = getattr(wgpu.gpu, "request_adapter_sync", None) or wgpu.gpu.request_adapter
        return request(power_preference="high-performance") is not None
    except Exception:  # noqa: BLE001
        return False


gpu = pytest.mark.skipif(not _adapter(), reason="no GPU adapter")


@pytest.fixture
def sea_session(reef3d_run):
    from lagoonviz.core import Session

    session = Session()
    session.open_case(reef3d_run)
    session.set_property("free_surface-1", "variable", "none")
    return session


def _view(session, style="sea", size=(240, 135)):
    from lagoonviz.render.movie import OffscreenView

    return OffscreenView(session, size, style, "perspective")


@gpu
def test_the_sea_look_fills_the_view_and_repeats(sea_session):
    view = _view(sea_session)
    image = view.render(1.0)[..., :3].astype(float)
    assert "free_surface-1" in view.scene._around  # the sea runs on around the domain
    assert (image[..., 2] > image[..., 0]).mean() > 0.6  # water, bluer than red
    again = view.render(1.0)[..., :3].astype(float)
    assert np.abs(again - image).max() <= 2  # a time has one picture (but for rounding)
    assert not np.array_equal(view.render(2.0)[..., :3], image)


@gpu
def test_the_sea_keeps_its_colour_under_a_high_sun(sea_session):
    """It went darker and bluer there (25 to 29 December 2026), and lost its feel."""

    def seen(elevation):
        sea_session.set_sun(elevation=elevation)
        view = _view(sea_session)
        view.render(1.0)
        camera = view.scene.camera
        item = view.scene._shown["free_surface-1"].display.positions
        low, high = np.nanmin(item, axis=0), np.nanmax(item, axis=0)
        middle, far = (low + high) / 2, float(np.linalg.norm(high - low))
        camera.local.position = middle + np.array([0.0, -0.5 * far, 1.0 * far])
        camera.look_at(middle)
        view._camera_set = True
        return view.render(1.0)[..., :3].astype(float).mean(axis=(0, 1))

    try:
        own, noon = seen(32.0), seen(80.0)
    finally:
        sea_session.set_sun(None)
    assert noon.mean() > 0.94 * own.mean()  # (0.97; it was 0.90)
    assert noon[1] / noon[2] > 0.99 * own[1] / own[2]  # (1.00; it was 0.98)


@gpu
def test_the_short_waves_go_by_the_slider_and_the_ocean_can_be_switched_off(sea_session):
    rough = _view(sea_session).render(1.0)[..., :3].astype(float)
    view = _view(sea_session)
    smooth, light, strong = (
        (sea_session.set_sea_look(ripples=r), view.render(1.0)[..., :3].astype(float))[1]
        for r in (0.0, 0.5, 2.0)
    )

    def detail(image):
        return np.abs(np.diff(image.mean(axis=2), axis=1)).mean()

    assert detail(smooth) < 0.5 * detail(rough)
    assert detail(smooth) < detail(light) < detail(rough) < detail(strong)
    assert view.scene._around
    sea_session.set_sea_look(ocean=False)
    view.render(1.0)
    assert not view.scene._around
    sea_session.set_sea_look(ocean=True)  # and there again
    view.render(1.0)
    assert view.scene._around


@gpu
def test_waves_of_the_wind_lift_the_water(sea_session):
    view = _view(sea_session)
    calm = view.render(1.0)[..., :3].astype(float)
    sea_session.set_sea_look(wind_waves=0.4)
    rough = view.render(1.0)[..., :3].astype(float)
    assert np.abs(rough - calm).mean() > 1.0
    assert np.abs(view.render(1.0)[..., :3] - rough).max() <= 2  # a time has one picture
    assert np.abs(view.render(2.0)[..., :3] - rough).mean() > 0.5
    sea_session.set_sea_look(wind_waves=0.0)  # off: the water as it was
    assert np.abs(view.render(1.0)[..., :3] - calm).max() <= 2


@gpu
def test_steep_crests_overturn_when_wished(sea_session):
    """A steep front drawn with its foam: the sheet it throws, the hollow under it; and
    nothing of them left when they are switched off or in another look."""
    from dataclasses import replace

    from lagoonviz.core.lips import overturns
    from lagoonviz.core.rollers import Front
    from lagoonviz.render.foam_layer import FoamPicture

    view = _view(sea_session)
    view.render(1.0)
    scene, shown = view.scene, view.scene._shown["free_surface-1"].display
    low, size, high = (0.0, 0.0), (120.0, 90.0), 6.0
    x, y = np.meshgrid(np.arange(121.0), np.arange(91.0))
    z = high / (1.0 + np.exp(np.clip(0.4 * (x - 60.0), -50, 50)))
    i = np.arange(x.size).reshape(x.shape)
    a, b, c, d = (v.ravel() for v in (i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]))
    up = np.stack([-np.gradient(z, axis=1), 0 * z, np.ones_like(z)], -1).reshape(-1, 3)
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    wave = replace(
        shown,
        positions=np.stack([x, y, z], -1).reshape(-1, 3).astype(np.float32),
        triangles=np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]).astype("u4"),
        normals=up.astype(np.float32),
        whole=None,
        wet=None,
        values=None,
    )
    at = np.arange(120) + 0.5
    much = np.tile(np.clip(1.6 - np.abs(at - 60.0) / 5.0, 0, 1), (90, 1)).astype(np.float32)
    front = Front(low, size, np.stack([much, 8.0 + 0 * much, 0 * much], -1))
    thrown = overturns(z[:90, :120].astype(np.float32), front, high, 1.0)
    picture = FoamPicture(low, size, 0.8 * much, waves=high, front=front)
    picture.thrown = (3.0, [(t, thrown) for t in (1.0, 2.0, 3.0)])

    def draw():
        view.canvas.request_draw(lambda: scene.render(view.renderer))
        return np.asarray(view.canvas.draw())[..., :3].astype(float)

    scene.update("free_surface", wave)
    scene.set_foam(picture)
    scene.camera.local.position = (100.0, 45.0, 14.0)
    scene.camera.show_pos((60.0, 45.0, 3.0))
    plain = draw()
    # each triangle in parts, curved, for waves so high on cells of 1 m: the sea around, too
    materials = [scene._shown["free_surface-1"].mesh.material]
    materials += [mesh.material for _, mesh in scene._around.values()]
    assert [m.parts for m in materials] == [2] * len(materials)
    assert all(m.uniform_buffer.data["parts"] == 2.0 for m in materials)
    assert scene._lip is None and not scene._water.formed
    # from far away no more of them than can be seen, for both alike: no gap between
    near = scene.camera.get_state()
    scene.camera.local.position = (100.0, 45.0, 9000.0)
    scene.camera.show_pos((60.0, 45.0, 3.0))
    draw()
    assert [m.parts for m in materials] == [1] * len(materials)
    # (what is drawn on them needs them: the waves of the wind, crests that turn over)
    for drawn in ({"wind_waves": 0.4}, {"lips": True}):
        scene.set_sea_look(drawn)
        draw()
        assert [m.parts for m in materials] == [2] * len(materials)
    scene.set_sea_look({})
    scene.camera.set_state(near)
    draw()
    assert [m.parts for m in materials] == [2] * len(materials)
    scene.set_sea_look({"lips": True})
    over = draw()
    assert scene._lip is not None and scene._water.formed
    assert scene._lip.geometry.positions.data[:, 2].max() < 1.15 * high
    assert np.abs(over - plain).max() > 20
    made = scene._lip
    draw()
    assert scene._lip is made  # the same water: made once
    scene.set_sea_look({})
    assert np.abs(draw() - plain).max() <= 2
    assert scene._lip is None and not scene._water.formed
    scene.set_sea_look({"lips": True})
    draw()
    assert scene._lip is not None
    values = wave.positions[:, 2]  # in a variable's colours: the surface as the results have it
    scene.update("free_surface", replace(wave, values=values, vmin=0.0, vmax=6.0))
    draw()
    assert scene._lip is None and not scene._water.formed
    scene.update("free_surface", wave)
    draw()
    assert scene._lip is not None
    scene.set_style("studio")
    draw()
    assert scene._lip is None


def test_the_flat_sea_joins_troughs_at_the_domains_side_too():
    """A trough at the edge lies under the still water: a slope goes up from it, or one would
    look under the flat sea into nothing."""
    points, triangles, normals = _surface(level=3.0)
    dry = np.ones(len(triangles), bool)
    dry[300:340] = False  # a hole at a side: no single clear edge
    around = SeaAround()
    q, faces, up = around(points, triangles[dry], normals, 3.0, whole=triangles)
    rim = around._rim
    rings = q[-len(rim) * 6 :].reshape(6, len(rim), 3)
    np.testing.assert_allclose(rings[0], points[rim], atol=1e-5)
    np.testing.assert_allclose(rings[-1][:, 2], 3.0, atol=1e-5)
    low = points[rim, 2] < 2.9
    assert low.any() and (np.diff(rings[:, low, 2], axis=0) > -1e-6).all()


@gpu
def test_the_sea_look_leaves_the_other_looks_as_they_were(sea_session):
    """From studio to sea and back: the same picture, nothing of the sea left."""
    view = _view(sea_session, "studio")
    before = view.render(1.0)
    view.scene.set_style("sea")
    sea = view.render(1.0)
    view.scene.set_style("studio")
    after = view.render(1.0)
    assert not np.array_equal(before, sea)
    assert np.array_equal(before, after)
    assert not view.scene._around and not view.scene._seas()


@gpu
def test_a_body_is_mirrored_in_the_water(sea_session):
    """The pictures the water takes: the mirror's only when something stands over it."""
    from lagoonviz.core.data.manager import DisplaySurface

    view = _view(sea_session)
    view.render(1.0)
    assert view.scene._water.mirror is None  # only the bed, under water
    low, high = view.scene.bounds()
    x, y = (low[:2] + high[:2]) / 2
    top = high[2] + 0.3 * (high[0] - low[0])
    points = np.array([(x - 1, y, low[2]), (x + 1, y, low[2]), (x + 1, y, top), (x - 1, y, top)])
    view.scene.update(
        "body",
        DisplaySurface(
            item_id="wall",
            positions=points.astype(np.float32),
            triangles=np.array([(0, 1, 2), (0, 2, 3)], np.uint32),
            normals=np.tile(np.array([0, -1, 0], np.float32), (4, 1)),
            values=None,
            vmin=0.0,
            vmax=1.0,
            colormap="reef3d",
            opacity=1.0,
            visible=True,
            variable="none",
            frame=0,
            color="#ff0000",
        ),
    )
    view.canvas.request_draw(lambda: view.scene.render(view.renderer))
    view.canvas.draw()
    assert view.scene._water.mirror is not None


# ======================================================================== natural colours
def test_an_outline_with_bays_gets_the_flat_sea_not_rings():
    """A harbour or a coast: rings out from its edge crossed and lay over the results as
    dark patches in the wave troughs (Schilksee, 22 Dec 2026)."""
    points, triangles, normals = _surface(61, 41)
    middle = points[triangles][:, :, :2].mean(axis=1)
    bay = (middle[:, 0] > 20) & (np.abs(middle[:, 1] - 10) < 4)  # cut in from the side
    q, faces, _ = SeaAround()(points, triangles[~bay], normals, 3.0)
    crest = points[:, 2].max()
    edge = np.abs(q[:, 2] - 3.0) > 1e-6  # flat, but where a crest runs out of the domain
    assert edge.any() and q[:, 2].max() <= crest + 1e-6
    at = q[faces].mean(axis=1)
    over = (at[:, 0] > 1.5) & (at[:, 0] < 18) & (at[:, 1] > 1.5) & (at[:, 1] < 18.5)
    assert not over.any()
    # a long shallow bay along a coast: little area, and the rings crossed all the same
    shallow = middle[:, 1] < 0.6 * np.sin(np.pi * np.clip(middle[:, 0] / 30.0, 0, 1)) ** 2
    sea = SeaAround()
    q, faces, _ = sea(points, triangles[~shallow], normals, 3.0)
    assert sea._flat is not None


def test_natural_colours_only_for_the_default_ones():
    from lagoonviz.core.looks import drawn_natural

    assert drawn_natural("sea", "free_surface", True)
    assert drawn_natural("sea", "bathymetry", True)
    assert not drawn_natural("sea", "free_surface", False)  # a variable or map chosen
    assert not drawn_natural("sea", "body", True)
    assert not drawn_natural("studio", "free_surface", True)
    assert not drawn_natural(None, "free_surface", True)


@gpu
def test_the_sea_look_is_natural_by_itself(reef3d_run):
    """No setting needed (it was not: water in eta's colours, 22 Dec 2026); back in studio
    the colours are there again; and what is natural has no colour bar."""
    from lagoonviz.core import Session
    from lagoonviz.core.legend import colour_bars

    session = Session()
    session.open_case(reef3d_run)
    view = _view(session)
    view.render(1.0)
    shown = view.scene._shown
    assert shown["free_surface-1"].display.values is None
    assert [b.item_id for b in colour_bars(session, look="sea")] == []
    assert "free_surface-1" in [b.item_id for b in colour_bars(session, look="studio")]
    view.scene.set_style("studio")
    assert shown["free_surface-1"].display.values is not None
    studio = _view(session, "studio").render(1.0)
    assert np.array_equal(view.render(1.0), studio)
    session.set_property("free_surface-1", "colormap", "rainbow")  # chosen: kept
    view = _view(session)
    view.render(1.0)
    assert view.scene._shown["free_surface-1"].display.values is not None
    assert "free_surface-1" in [b.item_id for b in colour_bars(session, look="sea")]
