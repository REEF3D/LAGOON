# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Where water meets land, for the natural looks: the free surface laid out to the land.

The free surface ends at the edge of the grid's wet cells: a line of steps on a beach, and
at a wall triangles that climb it, from a wet point up to a dry one on top. Here it goes on
**level** from the wet points to the dry ones next to them, so it ends where the ground
comes out of it: inside the grid's cells, and horizontally at a wall. Where the land behind
the edge is lower than the water (the front of a flood) it comes down to it there. Nothing
is moved where the results have water. NumPy only.
"""

from __future__ import annotations

import numpy as np

#: how far under the ground the water goes on where it lies higher than that [share of the
#: water's depth at the edge]
UNDER = 0.02
#: rings of points around the wet ones that it goes on to
RINGS = 2
#: ground that differs so much from one point to the next is a wall [m]
WALL = 1.2


def wet_points(wetdry, depth, n: int) -> np.ndarray | None:
    """Which points have water: by the share of wet cells round each (``wetdry``) or the
    water's ``depth``; None where the results do not say."""
    if wetdry is not None and np.ndim(wetdry) == 1 and len(wetdry) == n:
        return np.nan_to_num(np.asarray(wetdry)) >= 0.5
    if depth is not None and np.ndim(depth) == 1 and len(depth) == n:
        return np.nan_to_num(np.asarray(depth)) > 0.0
    return None


def laid(points, normals, triangles, wet, ground=None):
    """(points, normals, triangles) of the free surface laid out to the land: ``triangles``
    all of the mesh, ``wet`` which points have water, ``ground`` its height at the points
    (None: not known). A triangle without water stays in the list as a degenerate one."""
    points = np.array(points, np.float32)
    normals = np.array(normals, np.float32)
    triangles = np.asarray(triangles)
    known = np.asarray(wet, bool) & np.isfinite(points).all(axis=1)
    if known.all():
        return points, normals, triangles
    # only the triangles near the edge are worked on
    some = known[triangles].any(axis=1)
    for _ in range(RINGS):
        edge = triangles[known[triangles].any(axis=1) & ~known[triangles].all(axis=1)]
        if not len(edge):
            break
        there = known[edge]
        count = there.sum(axis=1)
        z = np.where(there, points[edge, 2], 0.0).sum(axis=1) / count
        n = np.where(there[..., None], normals[edge], 0.0).sum(axis=1) / count[:, None]
        corner, dry = edge.ravel(), ~there.ravel()
        corner, which = corner[dry], np.repeat(np.arange(len(edge)), 3)[dry]
        ids, at = np.unique(corner, return_inverse=True)
        shares = np.bincount(at)
        height = np.bincount(at, z[which]) / shares
        if ground is not None:
            # lower land behind the edge: down to it, a hair below its surface
            low = np.asarray(ground)[ids]
            height = np.where(np.isfinite(low) & (low < height), low - UNDER, height)
        points[ids, 2] = height
        for k in range(3):
            normals[ids, k] = np.bincount(at, n[which, k]) / shares
        known[ids] = True
        some |= known[triangles].all(axis=1)
    size = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(size > 1e-6, normals / np.maximum(size, 1e-6), (0.0, 0.0, 1.0))
    out = np.array(triangles)
    out[~known[triangles].all(axis=1)] = 0
    return points, normals.astype(np.float32), out


class Ground:
    """The bed's height at the points of the free surface (kept while both stay)."""

    def __init__(self) -> None:
        self._key: tuple | None = None
        self._near = None

    def __call__(self, points, bed) -> np.ndarray:
        """``points`` (n, 2+) of the surface, ``bed`` (m, 3) those of the bed."""
        from scipy.spatial import cKDTree

        points, bed = np.asarray(points), np.asarray(bed)
        key = (len(points), len(bed), *map(float, points[0, :2]), *map(float, points[-1, :2]),
               *map(float, bed[0, :2]), *map(float, bed[-1, :2]))  # fmt: skip
        if key != self._key:
            same = len(points) == len(bed) and np.allclose(points[:, :2], bed[:, :2], atol=1e-3)
            if same:
                self._near = None
            else:
                ok = np.isfinite(bed).all(axis=1)
                away, near = cKDTree(bed[ok, :2]).query(np.nan_to_num(points[:, :2]), k=3)
                share = 1.0 / np.maximum(away, 1e-6) ** 2
                self._near = np.flatnonzero(ok)[near], share / share.sum(axis=1, keepdims=True)
            self._key = key
        if self._near is None:
            return bed[:, 2]
        near, share = self._near
        return (bed[near, 2] * share).sum(axis=1)


class Heights:
    """The height of a surface (points, m, 3) at places (n, 2): from the three points
    nearest to each; which ones these are is kept while the points stay where they are. Beside
    a wall, where these lie more than :data:`WALL` apart, it is that of the lowest."""

    def __init__(self) -> None:
        self._key: tuple | None = None
        self._tree = None
        self._known = None

    def __call__(self, points, xy) -> np.ndarray:
        from scipy.spatial import cKDTree

        points = np.asarray(points)
        ends = points[[0, len(points) // 2, -1], :2]
        key = (len(points), *map(float, np.nan_to_num(ends).ravel()))
        if key != self._key:
            self._known = np.flatnonzero(np.isfinite(points[:, :2]).all(axis=1))
            self._tree = cKDTree(points[self._known, :2])
            self._key = key
        away, near = self._tree.query(np.asarray(xy, float)[:, :2], k=min(3, len(self._known)))
        away, near = away.reshape(len(xy), -1), near.reshape(len(xy), -1)
        z = points[self._known[near], 2]
        share = np.where(np.isfinite(z), 1.0 / np.maximum(away, 1e-4) ** 2, 0.0)
        height = (np.nan_to_num(z) * share).sum(axis=1) / np.maximum(share.sum(axis=1), 1e-12)
        lowest = np.where(np.isfinite(z), z, np.inf).min(axis=1)
        wall = np.isfinite(lowest) & (np.nan_to_num(z, nan=-np.inf).max(axis=1) > lowest + WALL)
        return np.where(wall, lowest, height)
