# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The rollers drawn on breaking crests (lagoonviz.core.rollers)."""

import numpy as np
import pytest

from lagoonviz.core.rollers import HEAP, LEAN, Front, period, riding, roller

HEIGHT = 1.2


def _plane(step=1.0, tilt=0.0):
    x, y = np.meshgrid(np.arange(0, 40 + step, step), np.arange(0, 30 + step, step), indexing="ij")
    points = np.stack([x, y, 10 - tilt * x], -1).reshape(-1, 3)
    q = np.arange(x.size).reshape(x.shape)
    a, b, c, d = (m.ravel() for m in (q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]))
    triangles = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    normal = np.array([tilt, 0.0, 1.0]) / np.hypot(tilt, 1.0)
    return points, np.tile(normal, (len(points), 1)), triangles


def _front(speed=4.0, at=20.0):
    x, y = np.meshgrid(np.arange(80) * 0.5 + 0.25, np.arange(60) * 0.5 + 0.25)
    much = np.clip(1.5 - abs(x - at) / 2.0, 0, 1) * np.clip(1.5 - abs(y - 15.0) / 5.0, 0, 1)
    return Front((0.0, 0.0), (40.0, 30.0), np.stack([much, speed + 0 * x, 0 * x], -1))


def test_the_heap_is_low_and_only_where_it_breaks():
    points, normals, triangles = _plane()
    made, up, index = roller(points, normals, triangles, _front(), HEIGHT, 7.0)
    used = made[np.unique(index)]
    over = used[:, 2] - 10.0
    assert over.min() > -1e-4 and 0.3 * HEAP * HEIGHT < over.max() < 1.31 * HEAP * HEIGHT
    outside = (abs(used[:, 0] - 20) > 4.0) | (abs(used[:, 1] - 15) > 8.5)
    assert over[outside].size == 0 or over[outside].max() < 0.02 * HEIGHT
    # it leans the way the wave goes, no further than its own height or so
    assert used[:, 0].max() < 23.0 + LEAN * HEAP * HEIGHT + 1.1
    np.testing.assert_allclose(np.linalg.norm(up, axis=1), 1.0, atol=1e-5)
    assert (up[:, 2] > 0).all()


@pytest.mark.parametrize("time", [3.0, 611.7, 1023.9])
def test_it_moves_little_from_picture_to_picture(time):
    """However late in a run, and though a crest's speed is never quite the same."""
    points, normals, triangles = _plane()
    here, _, index = roller(points, normals, triangles, _front(4.0), HEIGHT, time)
    then, _, again = roller(points, normals, triangles, _front(4.05), HEIGHT, time + 0.02)
    np.testing.assert_array_equal(index, again)
    assert abs(here - then).max() < 0.05 * HEAP * HEIGHT * 4


def test_the_pattern_goes_along_with_the_crest():
    rng = np.random.default_rng(3)
    xy = rng.uniform(0, 200, (4000, 2))
    crest = np.tile([5.0, -2.0], (len(xy), 1))
    size, long = 2.0, period(1.0)
    dt = 0.05
    now = riding(xy, crest, 100.0, size, long)
    ahead = riding(xy + dt * crest, crest, 100.0 + dt, size, long)
    stays = riding(xy, crest, 100.0 + dt, size, long)
    assert 0 <= now.min() and now.max() <= 1
    assert np.std(ahead - now) < 0.5 * np.std(stays - now)


def test_nothing_breaks_nothing_is_drawn():
    points, normals, triangles = _plane()
    front = _front()
    assert roller(points, normals, triangles, front, 0.0, 1.0) is None
    calm = Front(front.low, front.size, 0 * front.field)
    assert roller(points, normals, triangles, calm, HEIGHT, 1.0) is None
    far = Front((500.0, 0.0), front.size, front.field)
    assert roller(points, normals, triangles, far, HEIGHT, 1.0) is None


def test_corners_that_are_no_numbers_are_left_out():
    points, normals, triangles = _plane()
    points[(points[:, 1] < 13), 2] = np.nan
    made, up, index = roller(points, normals, triangles, _front(), HEIGHT, 1.0)
    assert np.isfinite(made[index]).all() and np.isfinite(up[index]).all()
    points[:, 2] = np.nan
    assert roller(points, normals, triangles, _front(), HEIGHT, 1.0) is None


def test_large_grids_and_flumes_stay_within_bounds():
    from lagoonviz.core.rollers import MOST

    points, normals, triangles = _plane(0.1)
    made, _, index = roller(points, normals, triangles, _front(), HEIGHT, 1.0)
    assert len(made) <= MOST and index.max() < len(made)
    # a flume at 1:100 has the same rollers, a hundredth in size
    points, normals, triangles = _plane()
    whole = _front(0.0)
    small = Front((0.0, 0.0), (0.4, 0.3), whole.field)
    a = roller(points, normals, triangles, whole, HEIGHT, 1.0)
    b = roller(points / 100, normals, triangles, small, HEIGHT / 100, 1.0)
    assert len(a[2]) == len(b[2])
