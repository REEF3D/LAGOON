# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Where the sun reaches on the land (lagoonviz.core.land_light), and the tiles its ground is
drawn from (lagoonviz.core.ground)."""

import numpy as np
import pytest

from lagoonviz.core import ground, land_light
from lagoonviz.core.scenery import Builder, Land


def _land(height, cell=10.0, low=(0.0, 0.0)):
    height = np.asarray(height, np.float32)
    none = np.zeros(height.shape)
    return Land(np.array(low), cell, height, none.astype(bool), none)


def _ridge(n=201, high=100.0):
    height = np.zeros((n, n))
    height[:, n // 2] = high
    return _land(height)


@pytest.mark.parametrize("rise", [0.25, 0.5, 1.0])
def test_a_ridge_shades_as_far_as_the_sun_is_low(rise):
    land = _ridge()
    shade = land_light.shade(land, (1.0, 0.0, rise))  # from +x: the shadow falls to -x
    row = shade[100]
    away = (100 - np.arange(201)) * land.cell
    behind = (away > 15) & (away < 100 / rise - 15)
    np.testing.assert_allclose(row[behind], 100 - rise * away[behind], atol=6)
    assert (row[away > 100 / rise + 25] < 0).all() and (row[away < -15] < 0).all()
    # with the sun overhead nothing is in a shadow
    assert (land_light.shade(land, (0, 0, 1)) == land_light.NO_SHADE).all()


def test_the_farther_land_shades_the_nearer():
    far = _land(np.pad(np.full((41, 1), 300.0), ((0, 0), (30, 10))), 100.0, (0.0, 0.0))
    near = _land(np.zeros((51, 51)), 10.0, (2400.0, 1800.0))
    sun = (1.0, 0.0, 0.5)
    wide = land_light.shade(far, sun)
    alone = land_light.shade(near, sun)
    both = land_light.shade(near, sun, (far, wide))
    assert (alone < 0).all() and both[25, 10] > 0  # 500 m before a wall of 300 m


def test_a_valley_sees_less_of_the_sky():
    x = np.abs(np.arange(101) - 50.0)
    valley = _land(np.tile(6.0 * x, (101, 1)))
    seen = land_light.openness(valley)
    assert seen[50, 50] < 0.8 and seen[50, 50] < seen[50, 20] <= 1.0
    assert (land_light.openness(_land(np.zeros((20, 20)))) == 1).all()


def test_the_maps_cover_the_land_and_are_not_too_large():
    ((box, made),) = land_light.light_map(_ridge(), (1, 0, 0.5), most=100)
    assert made.shape[2] == 2 and max(made.shape) <= 101
    assert box[:2] == (0.0, 0.0) and box[2] == pytest.approx((made.shape[1] - 1) * 30.0)
    islands = _land(np.full((21, 21), 7.0), 5.0, (300.0, 300.0))
    islands.height[[0, -1]] = islands.height[:, [0, -1]] = -9.0
    both = land_light.together(_ridge(), islands)
    assert both.height[35, 35] == 7.0 and both.height[80, 80] == 0.0


def test_the_grounds_tiles_go_on_seamlessly():
    made = ground.tiles(256)
    assert made.shape == (len(ground.KINDS), 256, 256, 4) and made.dtype == np.uint8
    for tile in made.astype(float):
        within = np.abs(np.diff(tile, axis=1)).mean((0, 1))
        across = np.abs(tile[:, 0] - tile[:, -1]).mean(0)
        assert (across < 1.6 * within + 1.0).all()
        assert abs(tile[..., :2].mean() - 127.5) < 2.0  # level on the whole
        assert 95 < tile[..., 2].mean() < 160 and tile[..., 2].std() > 10
    np.testing.assert_array_equal(made, ground.tiles.__wrapped__(256))


def test_what_is_turned_keeps_its_shape():
    plain, turned = Builder(), Builder()
    plain.box(0, 4, 0, 2, 0, 3, (1, 1, 1))
    with turned.turned(10.0, 20.0, np.pi / 2):
        turned.box(0, 4, 0, 2, 0, 3, (1, 1, 1))
        turned.lamp((4.0, 0.0, 1.0))
    turned.box(0, 1, 0, 1, 0, 1, (1, 1, 1))  # as before again
    a = plain.solids()["paint"]
    solids = turned.solids()
    b = solids["paint"]
    n = len(a.points)
    np.testing.assert_allclose(b.points[:n, :, 0], 10 - a.points[..., 1], atol=1e-5)
    np.testing.assert_allclose(b.points[:n, :, 1], 20 + a.points[..., 0], atol=1e-5)
    np.testing.assert_allclose(b.normals[:n, :, 1], a.normals[..., 0], atol=1e-5)
    np.testing.assert_allclose(solids.lamps[0, :3], (10, 24, 1), atol=1e-5)
    assert b.points[n:].min() == 0 and b.points[n:].max() == 1
