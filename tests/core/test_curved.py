# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The water drawn curved between the points of its grid (lagoonviz.core.curved)."""

import numpy as np
import pytest

from lagoonviz.core.curved import MOST, PARTS, TRIANGLES, bend, over, parts, seen, slopes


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


def test_no_more_parts_than_can_be_seen():
    assert seen(4, 0.1, 0.0, 1000.0) == 1  # flat water
    assert seen(4, 0.1, 0.2, 100.0) == 1 and seen(4, 0.1, 0.2, 1000.0) == 4
    assert seen(4, 0.1, 0.2, 1e9) == 4  # (never more than the grid asks for)
    # what is left of the curve is less than a pixel's quarter
    for pixels in (300.0, 900.0, 3000.0):
        n = seen(99, 0.1, 0.2, pixels)
        assert 0.1 * 0.2 / 8 * pixels / n**2 <= 0.25 + 1e-9
        assert n == 1 or 0.1 * 0.2 / 8 * pixels / (n - 1) ** 2 > 0.25


def test_how_much_the_water_bends_within_a_triangle():
    x = np.linspace(0.0, 2.0, 21)
    normals = np.column_stack([-0.5 * x, 0 * x, 1 + 0 * x])  # the slope grows by 0.05 a step
    triangles = np.column_stack([np.arange(20), np.arange(1, 21), np.arange(20)])
    assert bend(triangles, normals) == pytest.approx(0.05)
    assert bend(triangles[:0], normals) == 0.0
    normals[3] = np.nan
    assert np.isfinite(bend(triangles, normals))
