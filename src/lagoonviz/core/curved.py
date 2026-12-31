# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The water between the points of its grid, curved as its slopes at them say.

Drawn as flat triangles a wave has corners, and a steep front goes on by fits and starts: fast
over one cell, slow over the next, the more so the coarser the grid. Here the height over a
triangle is the cubic through its corners' heights with their slopes (a Bezier triangle), the
same along an edge from both of its sides: no gaps. At the grid's points nothing changes. The
water's shader does the same (lagoonviz.render.water). NumPy only.
"""

from __future__ import annotations

import math

import numpy as np

#: a slope at a point moves the edge by no more than this share of its length: no overshoot
#: where the water ends or falls over a sill
MOST = 0.10
#: parts of a cell in which a wave as high as the run's shows no corners: this share of it
FINE = 0.10
#: a triangle in no more parts a side, and no more triangles in all
PARTS, TRIANGLES = 6, 3_000_000


def parts(cell: float, waves: float, triangles: int) -> int:
    """In how many parts a side to draw the triangles of a grid of cells ``cell`` wide [m] for
    waves so high [m] (1: as they are)."""
    if not (cell > 0 and waves > 0 and triangles > 0):
        return 1
    wanted = int(np.ceil(cell / (FINE * waves)))
    return max(min(wanted, PARTS, int(np.sqrt(TRIANGLES / triangles))), 1)


#: a part is flat enough where the curve leaves it by no more than this [pixels]
FLAT = 0.25


def bend(triangles: np.ndarray, normals: np.ndarray, most: int = 40_000) -> float:
    """How much the slope of the water differs between the corners of a triangle, nearly at
    its most."""
    some = np.asarray(triangles)[:: max(len(triangles) // most, 1), :3]
    if not len(some):
        return 0.0
    corners = slopes(np.asarray(normals)[some])
    corners = corners[np.isfinite(corners).all(axis=(1, 2))]
    apart = np.linalg.norm(np.ptp(corners, axis=1), axis=1) if len(corners) else np.zeros(1)
    return float(np.quantile(apart, 0.999))


def seen(parts: int, cell: float, bend: float, pixels: float) -> int:
    """No more of the ``parts`` than can be seen: a cell ``cell`` wide [m] over which the slope
    changes by ``bend`` is ``cell * bend / 8`` higher in its middle than flat; ``pixels``: how
    large 1 m is at its nearest."""
    off = cell * bend / 8.0 * pixels / FLAT
    return min(parts, max(int(np.ceil(math.sqrt(max(off, 0.0)))), 1))


def slopes(normals: np.ndarray) -> np.ndarray:
    """(..., 2) how the water rises along x and y, from its normals (either way up)."""
    n = np.nan_to_num(np.asarray(normals, np.float64))
    up = np.where(np.abs(n[..., 2:]) < 0.05, np.where(n[..., 2:] < 0, -0.05, 0.05), n[..., 2:])
    return -n[..., :2] / up


def over(corners: np.ndarray, normals: np.ndarray, shares: np.ndarray) -> np.ndarray:
    """(k, m) the heights over ``k`` triangles (their corners (k, 3, 3), normals (k, 3, 3)) at
    places given by the corners' ``shares`` (m, 3)."""
    p, g = np.asarray(corners, np.float64), slopes(normals)
    z = p[..., 2]
    ways = {}
    for i in range(3):
        for j in range(3):
            if i != j:
                way = p[:, j, :2] - p[:, i, :2]
                most = MOST * np.linalg.norm(way, axis=1)
                line = (z[:, j] - z[:, i]) / 3.0
                off = np.clip((g[:, i] * way).sum(1) / 3.0 - line, -most, most)
                ways[i, j] = z[:, i] + line + off  # a third of the way from i to j
    middle = 0.25 * sum(ways.values()) - z.sum(axis=1) / 6.0
    s = np.asarray(shares, np.float64)
    out = np.einsum("ki,mi->km", z, s**3) + 6.0 * middle[:, None] * s.prod(axis=1)
    for (i, j), height in ways.items():
        out += 3.0 * height[:, None] * (s[:, i] ** 2 * s[:, j])
    return out
