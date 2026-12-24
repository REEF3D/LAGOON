# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""SFLOW's surface pressed down by a ship, closed for the Sea and Harbour looks
(lagoonviz.core.hull_dents)."""

import numpy as np
from harbour_case import hull

from lagoonviz.core import hull_dents

CELL = 5.0


def _water(dent=True, trough=False):
    x, y = np.meshgrid(np.arange(-150, 151, CELL), np.arange(-60, 61, CELL))
    z = 5.0 + 0.2 * np.sin(0.03 * x)
    if dent:
        z = np.where((np.abs(x) < 60) & (np.abs(y) < 9), 5.0 - 7.0, z)
    if trough:  # elsewhere: the water's own
        z = np.where((np.abs(x) < 20) & (y > 45), 5.0 - 3.0, z)
    points = np.stack([x, y, z], -1).reshape(-1, 3).astype(np.float32)
    return points, np.tile(np.float32([0, 0, 1]), (len(points), 1))


def _ship(at=(0, 0, 5.0)):
    p = (hull() + at).reshape(-1, 3)
    return p, np.arange(len(p)).reshape(-1, 3)


def test_the_trench_round_a_hull_is_closed_and_nothing_else():
    points, normals = _water(trough=True)
    before = points.copy()
    closed, n, eta = hull_dents.filled(points, normals, [_ship()], 5.0, CELL, points[:, 2] - 5)
    assert np.array_equal(points, before)  # the results stay
    changed = np.abs(closed[:, 2] - points[:, 2]) > 1e-6
    under = (np.abs(points[:, 0]) < 60) & (np.abs(points[:, 1]) < 9)
    assert changed[under].all() and np.abs(closed[under, 2] - 5.0).max() < 0.35
    assert np.abs(eta[under]).max() < 0.35  # what colours it, too
    far = (np.abs(points[:, 1]) > 25) | (np.abs(points[:, 0]) > 80)
    assert not changed[far].any()  # the waves and the trough elsewhere stay
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0)


def test_nothing_to_close():
    points, normals = _water(dent=False)
    assert hull_dents.filled(points, normals, [_ship()], 5.0, CELL) is None
    points, normals = _water()
    assert hull_dents.filled(points, normals, [], 5.0, CELL) is None
    assert hull_dents.filled(points, normals, [_ship((0, 0, 40.0))], 5.0, CELL) is None  # aloft
    assert hull_dents.filled(points, normals, [_ship((0, 400, 5.0))], 5.0, CELL) is None
