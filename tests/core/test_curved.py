# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The water drawn curved between the points of its grid (lagoonviz.core.curved)."""

import numpy as np
import pytest

from lagoonviz.core.curved import FLAT, MOST, PARTS, TRIANGLES, bends, over, parts, seen, slopes


def _triangles(height, rise):
    """Two triangles that share an edge, on a surface with the ``rise`` (d/dx, d/dy)."""
    xy = np.array([(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)])
    p = np.column_stack([xy, height(*xy.T)])
    n = np.column_stack([-np.broadcast_to(r, 4) for r in rise(*xy.T)] + [np.ones(4)])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    t = np.array([(0, 1, 2), (0, 2, 3)])
    return p[t], n[t]


SHARES = np.array([(i, j, 8 - i - j) for i in range(9) for j in range(9 - i)]) / 8.0


def test_a_plane_stays_one_and_the_grids_points_stay_where_they_are():
    corners, normals = _triangles(lambda x, y: 1 + 0.3 * x - 0.2 * y, lambda x, y: (0.3, -0.2))
    np.testing.assert_allclose(
        over(corners, normals, SHARES), np.einsum("mc,kc->km", SHARES, corners[..., 2])
    )
    corners, normals = _triangles(lambda x, y: x * x, lambda x, y: (2 * x, 0 * y))
    made = over(corners, normals, np.eye(3))
    np.testing.assert_allclose(made, corners[..., 2])
    np.testing.assert_allclose(over(corners, -normals, np.eye(3)), made)  # (either way up)


def test_it_follows_a_curve_that_flat_triangles_cut_off():
    corners, normals = _triangles(lambda x, y: 0.1 * x * x, lambda x, y: (0.2 * x, 0 * y))
    x = np.einsum("mc,kc->km", SHARES, corners[..., 0])
    np.testing.assert_allclose(over(corners, normals, SHARES), 0.1 * x * x, atol=1e-9)


def test_no_gap_along_an_edge():
    rng = np.random.default_rng(2)
    xy = np.array([(0.0, 0.0), (2.0, 0.3), (2.2, 2.0), (-0.1, 1.8)])
    p = np.column_stack([xy, rng.normal(size=4)])
    n = np.column_stack([rng.normal(size=(4, 2)), np.ones(4)])
    s = np.linspace(0, 1, 9)
    one = over(p[None, [0, 1, 2]], n[None, [0, 1, 2]], np.column_stack([1 - s, 0 * s, s]))
    two = over(p[None, [2, 3, 0]], n[None, [2, 3, 0]], np.column_stack([s, 0 * s, 1 - s]))
    np.testing.assert_allclose(one, two)
    flat = (1 - s) * p[0, 2] + s * p[2, 2]  # and no overshoot however steep the slopes
    assert np.abs(one - flat).max() <= 0.76 * MOST * np.linalg.norm(xy[2] - xy[0])


def test_a_front_goes_on_evenly_over_a_coarse_grid():
    """With flat triangles it runs over one cell and creeps over the next."""
    x = np.arange(0.0, 120.0, 6.0)
    fine = np.linspace(0, 1, 60, endpoint=False)
    places = np.stack([1 - fine, fine, 0 * fine], 1)

    def speeds(curve):
        found = []
        for at in np.arange(40.0, 70.0, 0.5):
            e = np.exp((x - at) / 3.5)
            z, rise = 7.0 / (1 + e), -7.0 / 3.5 * e / (1 + e) ** 2
            p = np.stack([x, 0 * x, z], 1)
            n = np.stack([-rise, 0 * x, 1 + 0 * x], 1)
            i = np.arange(len(x) - 1)
            t = np.stack([i, i + 1, i + 1], 1)
            h = (
                over(p[t], n[t], places)
                if curve
                else z[i, None] * (1 - fine) + z[i + 1, None] * fine
            )
            xs = (x[i, None] + 6.0 * fine).ravel()
            k = int(np.argmax(h.ravel() < 5.5))
            a, b = h.ravel()[k - 1], h.ravel()[k]
            found.append(xs[k - 1] + (a - 5.5) / (a - b) * (xs[k] - xs[k - 1]))
        return np.diff(found) / 0.5

    assert speeds(True).std() < 0.5 * speeds(False).std()


def test_finer_on_coarse_grids_within_limits():
    assert parts(0.5, 8.0, 1000) == 1 and parts(2.0, 8.0, 1000) == 3
    assert parts(50.0, 1.0, 1000) == PARTS
    assert parts(6.0, 8.0, TRIANGLES // 5) == 2 and parts(6.0, 8.0, 2 * TRIANGLES) == 1
    assert parts(6.0, 0.0, 1000) == parts(0.0, 1.0, 1000) == 1
    assert slopes(np.array([0.0, 0.0, 0.0])) == pytest.approx([0.0, 0.0])


def _bowl(n=21, cell=0.1, curve=0.5):
    """A grid of ``cell`` metres on a surface whose slope grows by ``curve`` a metre along x."""
    x, y = (v.ravel() for v in np.meshgrid(np.arange(n) * cell, np.arange(n) * cell))
    at = np.arange(n * n).reshape(n, n)
    a, b, c, d = (v.ravel() for v in (at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]))
    triangles = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    normals = np.column_stack([-curve * x, 0 * x, 1 + 0 * x])
    return np.column_stack([x, y, 0.5 * curve * x * x]), triangles, normals


def test_no_more_parts_than_can_be_seen():
    flat, bowl = bends(*_bowl(curve=0.0)), bends(*_bowl())
    near, far = np.array([1.0, 1.0, 1.5]), np.array([1.0, 1.0, 400.0])
    assert seen(4, [flat], 1000.0, near) == 1
    assert seen(4, [bowl], 1000.0, far) == 1 < seen(99, [bowl], 1000.0, near)
    assert seen(4, [bowl], 1e9, near) == 4  # (never more than the grid asks for)
    assert seen(4, [flat, bowl], 1e9, near) == 4  # (the most bent one counts)
    # what is left of the curve is less than half a pixel, and no part is for nothing
    off = bowl[2].max()
    assert off == pytest.approx(0.1 * np.sqrt(2) * 0.05 / 8)
    for pixels in (300.0, 3000.0, 30000.0):
        n = seen(99, [bowl], pixels, None)
        assert off * pixels / n**2 <= FLAT + 1e-6
        assert n == 1 or off * pixels / (n - 1) ** 2 > FLAT


def test_the_bend_of_water_with_holes():
    positions, triangles, normals = _bowl()
    positions[30] = normals[31] = np.nan
    assert all(np.isfinite(v).all() for v in bends(positions, triangles, normals))
    none = bends(positions, triangles[:0], normals)
    assert seen(4, [none], 1000.0, np.zeros(3)) == 1 and seen(4, [], 1000.0, None) == 1
