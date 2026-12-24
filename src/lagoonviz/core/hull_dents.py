# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The water under ships, as one sees it from outside.

SFLOW has a ship as a pressure on the water: under her the free surface of the results lies
as deep as her draft, with walls a cell wide around it. That is right for the flow, and a
trench round the hull in a picture. For the looks that show things as they are (Sea and
Harbour) :func:`filled` closes it: the surface goes on under the hull at the level around it.
Only drawn; plots, values, probes and the other looks keep the results.
"""

from __future__ import annotations

import numpy as np

#: the surface is pressed down where it lies lower than this share of the draft ...
PRESSED = 0.08
#: ... and near a hull: within so many cells of it; as many are closed round it
NEAR, ROUND = 3.0, 2.3


def hull_points(points: np.ndarray, triangles: np.ndarray, level: float, spacing: float):
    """Points on the triangles below the water, about ``spacing`` apart, seen from above."""
    p = np.asarray(points, float)[np.asarray(triangles)]
    p = p[p[..., 2].min(1) < level]
    if not len(p):
        return np.zeros((0, 2))
    sides = np.linalg.norm(p - np.roll(p, 1, axis=1), axis=2).max(1)
    parts = np.clip(np.ceil(sides / max(spacing, 1e-9)), 1, 12).astype(int)
    out = [p[..., :2].reshape(-1, 2)]
    for n in np.unique(parts[parts > 1]):
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
        keep = i + j <= n
        a, b = i[keep] / n, j[keep] / n
        weights = np.stack([1 - a - b, a, b], 1)
        out.append(np.einsum("wk,nkd->nwd", weights, p[parts == n][..., :2]).reshape(-1, 2))
    return np.concatenate(out)


def filled(points, normals, bodies, level: float, cell: float, values=None):
    """(points, normals, values) of a free surface with the dents of ``bodies``, a list of
    (points, triangles), closed; None where there are none. ``cell``: the size of its cells."""
    from scipy.spatial import cKDTree

    hulls, lowest = [], np.inf
    for p, t in bodies:
        if len(p) and len(t):
            hulls.append(hull_points(p, t, level, 2 * cell))
            if len(hulls[-1]):
                lowest = min(lowest, float(np.nanmin(np.asarray(p)[:, 2])))
    hulls = [h for h in hulls if len(h)]
    if not hulls or not np.isfinite(lowest):
        return None
    points = np.asarray(points)
    deep = points[:, 2] < level - PRESSED * (level - lowest)
    if not deep.any():
        return None
    xy = points[:, :2].astype(float)
    places = np.flatnonzero(deep)
    away, _ = cKDTree(np.concatenate(hulls)).query(xy[places], distance_upper_bound=NEAR * cell)
    places = places[np.isfinite(away)]
    if not len(places):
        return None
    low, high = xy[places].min(0) - 12 * cell, xy[places].max(0) + 12 * cell
    around = np.flatnonzero(((xy >= low) & (xy <= high)).all(1))
    away, _ = cKDTree(xy[places]).query(xy[around], distance_upper_bound=ROUND * cell)
    inside, outside = around[np.isfinite(away)], around[~np.isfinite(away)]
    outside = outside[np.abs(points[outside, 2] - level) < 0.5 * (level - lowest)]  # (not land)
    if len(outside) < 8:
        return None
    away, which = cKDTree(xy[outside]).query(xy[inside], k=8)
    weight = 1.0 / np.maximum(away, 0.1 * cell) ** 2
    weight /= weight.sum(1, keepdims=True)
    points, normals = np.array(points), np.array(normals)
    points[inside, 2] = (points[outside, 2][which] * weight).sum(1)
    n = (normals[outside][which] * weight[..., None]).sum(1)
    normals[inside] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    if values is not None:
        values = np.array(values)
        values[inside] = (values[outside][which] * weight).sum(1)
    return points, normals, values
