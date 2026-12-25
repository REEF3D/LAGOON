# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The free surface laid out to the land, and the rollers on it (core.shoreline, core.rollers)."""

import numpy as np
import pytest

from lagoonviz.core import rollers, shoreline


def _grid(nx=21, ny=9, cell=1.0):
    x, y = np.meshgrid(np.arange(nx) * cell, np.arange(ny) * cell, indexing="ij")
    q = np.arange(nx * ny).reshape(nx, ny)
    a, b, c, d = (m.ravel() for m in (q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]))
    return x.ravel(), y.ravel(), np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


@pytest.mark.parametrize("wall", (False, True))
def test_water_goes_on_level_to_the_land(wall):
    x, y, triangles = _grid()
    ground = np.where(x > 10, 5.0, -2.0) if wall else 0.2 * (x - 10.3)
    wet = ground < 0
    points = np.column_stack([x, y, np.where(wet, 0.0, ground)])  # dry points at the ground
    normals = np.tile((0.0, 0.0, 1.0), (len(points), 1))
    p, n, t = shoreline.laid(points, normals, triangles, wet, ground)
    drawn = np.unique(t)
    assert np.ptp(p[drawn, 2]) < 1e-6 and len(t) == len(triangles)
    # past the last wet point, so the ground cuts it, but not all over the land
    assert x[wet].max() < p[drawn, 0].max() <= x[wet].max() + shoreline.RINGS + 0.01
    np.testing.assert_array_equal(p[wet], points[wet].astype(np.float32))
    np.testing.assert_allclose(np.linalg.norm(n[drawn], axis=1), 1.0, atol=1e-5)
    same = shoreline.laid(points, normals, triangles, np.ones(len(points), bool), ground)
    np.testing.assert_array_equal(same[2], triangles)


def test_water_comes_down_to_lower_land_behind_its_edge():
    x, y, triangles = _grid()
    ground = np.full(len(x), -1.0)
    wet = x < 8
    points = np.column_stack([x, y, np.where(wet, 0.0, ground)])
    p, _, t = shoreline.laid(points, np.tile((0, 0, 1.0), (len(x), 1)), triangles, wet, ground)
    beyond = (x > 7.5) & np.isin(np.arange(len(x)), np.unique(t[t.any(axis=1)]))
    assert beyond.any() and (p[beyond, 2] < -0.99).all()


def test_which_points_are_wet():
    share = np.array([0.0, 0.25, 0.5, 1.0, np.nan])
    assert shoreline.wet_points(share, None, 5).tolist() == [False, False, True, True, False]
    assert shoreline.wet_points(None, np.array([0.0, 0.1]), 2).tolist() == [False, True]
    assert shoreline.wet_points(None, None, 3) is None


def test_the_ground_under_a_surface_of_other_points():
    x, y, _ = _grid()
    bed = np.column_stack([x, y, 0.1 * x])
    ground = shoreline.Ground()
    np.testing.assert_allclose(ground(bed, bed), bed[:, 2])
    other = np.column_stack([x[:50] + 0.3, y[:50] + 0.2, 0 * x[:50]])
    np.testing.assert_allclose(ground(other, bed), 0.1 * other[:, 0], atol=0.08)


def test_rollers_lean_forward_where_it_breaks_and_only_there():
    x, y, triangles = _grid(41, 21)
    points = np.column_stack([x, y, 0 * x])
    normals = np.tile((0.0, 0.0, 1.0), (len(points), 1))
    field = np.zeros((40, 80, 3), np.float32)
    field[10:30, 30:42, 0], field[..., 1] = 1.0, 4.0
    front = rollers.Front((0.0, 0.0), (40.0, 20.0), field)
    p, n, t = rollers.roller(points, normals, triangles, front, 2.0, 5.0)
    used = p[np.unique(t)]
    assert used[:, 0].min() > 12 and used[:, 0].max() < 24
    assert 0.2 < used[:, 2].max() < 1.4 * rollers.HEAP * 2.0 and used[:, 2].min() > -0.01
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-5)
    again = rollers.roller(points, normals, triangles, front, 2.0, 5.0)
    np.testing.assert_array_equal(p, again[0])  # a time has one picture
    later = rollers.roller(points, normals, triangles, front, 2.0, 5.04)[0]
    assert 0 < np.abs(later - p).max() < 0.25  # it moves, but does not jump
    calm = rollers.Front(front.low, front.size, 0 * field)
    assert rollers.roller(points, normals, triangles, calm, 2.0, 5.0) is None


def test_beside_a_wall_the_height_is_that_of_its_foot():
    from lagoonviz.core.shoreline import Heights

    x, y = np.meshgrid(np.arange(0, 20.0), np.arange(0, 10.0), indexing="ij")
    ground = np.column_stack([x.ravel(), y.ravel(), np.where(x > 10, 8.0, 0.05 * x).ravel()])
    look = Heights()
    at = look(ground, np.array([[4.5, 5.2], [10.4, 5.2], [15.0, 5.0]]))
    assert abs(at[0] - 0.225) < 0.02 and at[1] < 0.6 and at[2] == 8.0
