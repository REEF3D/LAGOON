# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The Sea look's light on bodies, structures and land (lagoonviz.render.solids)."""

import numpy as np
import pytest
from test_water import _view, gpu

from lagoonviz.render import solids
from lagoonviz.render.scene3d import _seen_on


def _camera(position, target):
    import pygfx as gfx

    camera = gfx.PerspectiveCamera(45, 16 / 9)
    camera.world.reference_up = (0, 0, 1)
    camera.local.position = position
    camera.look_at(target)
    return camera


def test_the_shadows_are_aimed_at_what_is_seen_from_near():
    low, high = np.array([0.0, 0, -10]), np.array([1000.0, 1000, 20])
    a, b = _seen_on(_camera((500, 400, 30), (500, 480, 0)), (160, 90), 0.0, low, high)
    assert (b - a).max() < 200 and a[1] > 400 and b[1] < 700  # the harbour, not the fjord
    a, b = _seen_on(_camera((500, 500, 1500), (500, 501, 0)), (160, 90), 0.0, low, high)
    assert (b - a).min() > 800  # from high above all of it
    assert _seen_on(_camera((500, 400, 30), (500, 480, 90)), (160, 90), 0.0, low, high) is None


@gpu
def test_this_pygfx_has_the_places_the_light_goes_in():
    assert solids.available()


@gpu
def test_only_the_sea_look_has_the_solid_light(reef3d_run):
    from lagoonviz.core import Session

    session = Session()
    session.open_case(reef3d_run)
    view = _view(session)
    view.render(1.0)
    material, corners = solids.solid_classes()
    bed = view.scene._shown["bathymetry-1"].mesh
    assert isinstance(bed.material, material)
    data = bed.material.uniform_buffer.data
    assert data["has_sea"] == 1 and data["wave_reach"] > 0 and data["haze"] > 0
    assert any(isinstance(p, corners) for p in view.renderer.effect_passes)
    view.scene.set_style("open_ocean")
    view.render(1.0)
    assert not isinstance(bed.material, material)
    assert not any(isinstance(p, corners) for p in view.renderer.effect_passes)


@gpu
def test_corners_are_darker_and_open_ground_is_not():
    """A box on a floor under even light: dark where they meet, as before far from it."""
    import pygfx as gfx
    import wgpu

    texture = gfx.Texture(
        dim=2,
        size=(160, 120, 1),
        format="rgba8unorm",
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT
        | wgpu.TextureUsage.COPY_SRC
        | wgpu.TextureUsage.TEXTURE_BINDING,
    )
    renderer = gfx.WgpuRenderer(texture, pixel_ratio=1, ppaa="none")
    scene, camera = gfx.Scene(), _camera((0, -8, 6), (0, 0, 0))
    floor = gfx.Mesh(gfx.plane_geometry(60, 60), gfx.MeshBasicMaterial(color="#808080"))
    box = gfx.Mesh(gfx.box_geometry(2, 2, 2), gfx.MeshBasicMaterial(color="#808080"))
    box.local.position = (0, 0, 1)
    scene.add(floor, box)
    renderer.render(scene, camera)
    plain = np.asarray(renderer.snapshot())[..., 0].astype(int)
    corners = solids.solid_classes()[1]()
    camera.set_view_size(160, 120)
    corners.set(camera, 120, 1.5)
    renderer.effect_passes = (corners,)
    renderer.render(scene, camera)
    shaded = np.asarray(renderer.snapshot())[..., 0].astype(int)
    assert plain[-5:].mean() - shaded[-5:].mean() < 3  # open floor in front
    foot = camera.projection_matrix @ np.linalg.inv(camera.world.matrix) @ [0, -1.05, 0, 1]
    row = int(120 * (0.5 - 0.5 * foot[1] / foot[3]))
    here = slice(row - 1, row + 3), slice(75, 85)
    assert plain[here].mean() - shaded[here].mean() > 8


def test_low_land_that_is_dry_stays_dry():
    x, y = np.meshgrid(np.arange(101.0), np.arange(61.0))
    points = np.stack([x, y, np.zeros_like(x)], -1).reshape(-1, 3)
    i = np.arange(101 * 61).reshape(61, 101)
    triangles = np.concatenate(
        [
            np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:]], -1).reshape(-1, 3),
            np.stack([i[:-1, :-1], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 3),
        ]
    )
    wet = triangles[points[triangles][..., 0].max(axis=1) <= 50]  # water up to x = 50
    (x0, y0, width, height), near = solids.shore(points, wet)

    def at(x, y):
        row = int((y - y0) / height * near.shape[0])
        return float(near[row, int((x - x0) / width * near.shape[1]), 0])

    assert min(at(20, 30), at(50, 30)) > 0.99 and at(52, 30) > 0.3  # the shore and just by it
    assert near.shape[0] / height * 60 > 20
    assert x0 + width < 75  # further inland there is no map: its edge, dry, goes on
    assert near[:, -1].max() == 0 and near[0].max() == 0


@pytest.mark.parametrize("surface", ["sand", "rock", "wood"])
def test_wet_ground_is_much_darker_than_wet_paint(surface):
    assert solids.WET[surface] > 3 * solids.WET_ELSE
