# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Loose stones on steep banks (lagoonviz.core.rubble)."""

import numpy as np

from lagoonviz.core.rubble import MOST, SHAPES, stone, stones


def _channel(size=1.0, step=0.25):
    """A channel along x: flat, 1.5 m deep, its banks at 40 degrees, flat land beside it."""
    y, x = np.mgrid[-12 : 12 + step / 2 : step, 0 : 40 + step / 2 : step]
    z = np.clip((np.abs(y) - 6) * np.tan(np.radians(40)), 0, 1.5)
    points = np.stack([x, y, z], -1).reshape(-1, 3) * size
    i = np.arange(x.size).reshape(x.shape)
    quads = [i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]]
    faces = np.concatenate(
        [np.stack([quads[k] for k in c], -1).reshape(-1, 3) for c in ((0, 1, 2), (0, 2, 3))]
    )
    return points, faces


def test_they_lie_on_the_banks():
    points, faces = _channel()
    which, frames = stones(points, faces, 0.8)
    at = frames[:, :3, 3]
    assert len(at) > 100 and set(which) <= set(range(SHAPES))
    away = np.abs(at[:, 1])
    assert away.min() > 5.9 and away.max() < 8.1  # none in the stream or on the land
    sizes = np.linalg.norm(frames[:, :3, 0], axis=1)
    assert 0.2 < np.median(sizes) < 0.6 and np.linalg.det(frames[:, :3, :3]).min() > 0
    again = stones(points, faces, 0.8)
    assert np.array_equal(again[1], frames)  # the same bed, the same stones
    # as many in a flume, as large for it
    small = stones(*_channel(0.1), 0.08)
    assert np.isclose(len(small[0]), len(which), rtol=0.15)


def test_none_where_there_is_no_bank():
    points, faces = _channel()
    assert stones(points * (1, 1, 0.1), faces, 0.0) is None  # a gentle slope
    assert stones(points, faces, 50.0) is None  # deep under water
    assert stones(*_channel(40.0), 0.0) is None  # cells of 10 m
    dry = points.copy()
    dry[:, 2] = np.nan
    assert stones(dry, faces, 0.0) is None and stones(points, faces[:0], 0.0) is None


def test_they_keep_off_structures_and_are_not_too_many():
    points, faces = _channel()
    pier = np.array([[20.0, y, 0.0] for y in np.arange(-9, 9, 0.3)])
    _, frames = stones(points, faces, 0.8, pier)
    assert np.abs(frames[:, 0, 3] - 20).min() > 0.25
    longer = np.concatenate([points + (41 * k, 0, 0) for k in range(200)])
    more = np.concatenate([faces + len(points) * k for k in range(200)])
    assert len(stones(longer, more, 0.8)[0]) < 1.05 * MOST


def test_a_stone_is_as_large_as_it_says():
    for kind in range(SHAPES):
        (solid,) = stone(kind).values()
        p = solid.points.reshape(-1, 3)
        assert 0.99 < np.ptp(p, axis=0).max() < 1.01 and np.linalg.norm(p, axis=1).max() < 0.75
        outward = (solid.normals * solid.points).sum(-1)
        assert outward.min() > 0
