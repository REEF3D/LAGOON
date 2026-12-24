# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Mountains behind the coast of the Sea and Harbour looks, as along the Norwegian coast.

The land that :func:`lagoonviz.core.scenery.survey` carries on beyond the domain rises here
from a narrow strip at the shore to ridges and valleys, and goes on past the squares of the
nearer land, out to where the haze takes it (:attr:`lagoonviz.core.scenery.Land.far`). The
bed of the run stays as it is, as does the flat ground of a terminal.

All of it is noise that depends on the place alone, so the nearer and the farther land meet,
and a case has the same mountains every time. Drawn, not surveyed. NumPy and SciPy only.
"""

from __future__ import annotations

import numpy as np

#: how far the land goes on [m], and its points across
FAR, FAR_CELLS = 15000.0, 540
#: the forest ends at most so high, snow lies at least so high [m]
TREE_LINE, SNOW_LINE = 600.0, 680.0


def noise(x: np.ndarray, y: np.ndarray, size: float, seed: int) -> np.ndarray:
    """Smooth noise of about -1 to 1 with hills ``size`` [m] across, the same at a place
    whatever grid it is asked on."""
    turn = 0.61 * seed + 0.4  # (each its own direction: no lines from the squares)
    c, s = np.cos(turn), np.sin(turn)
    u, v = (c * x - s * y) / size + 31.7 * seed, (s * x + c * y) / size - 17.3 * seed
    i, j = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    u, v = u - i, v - j
    fu, fv = (t * t * t * (t * (6 * t - 15) + 10) for t in (u, v))

    def corner(a: int, b: int) -> np.ndarray:
        h = ((i + a) * 374761393 + (j + b) * 668265263 + seed * 974711) & 0xFFFFFFFF
        h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
        angle = ((h ^ (h >> 16)) & 0xFFFF) * (2 * np.pi / 65536)
        return np.cos(angle) * (u - a) + np.sin(angle) * (v - b)

    low = corner(0, 0) * (1 - fu) + corner(1, 0) * fu
    high = corner(0, 1) * (1 - fu) + corner(1, 1) * fu
    return 1.5 * (low * (1 - fv) + high * fv)


def winding(x: np.ndarray, y: np.ndarray, off: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where to look for the shore of a place ``off`` [m] from the domain, so that the coast
    winds, in bays and further out in fjords."""
    near, wide = np.minimum(0.45 * off, 420.0), np.clip(0.32 * (off - 700.0), 0.0, 2300.0)
    sx = x + near * noise(x, y, 640.0, 1) + wide * noise(x, y, 3900.0, 2)
    sy = y + near * noise(x, y, 640.0, 3) + wide * noise(x, y, 3900.0, 4)
    return sx, sy


def ridges(x: np.ndarray, y: np.ndarray, shore: np.ndarray) -> np.ndarray:
    """How high the land is, from 0 to about 1, ``shore`` [m] behind the water."""
    bx = x + 420.0 * noise(x, y, 2100.0, 11)
    by = y + 420.0 * noise(x, y, 2100.0, 12)
    total, share, weight, sum_ = 0.0, 1.0, 1.0, 0.0
    for k, size in enumerate((3300.0, 1650.0, 820.0, 400.0, 205.0, 104.0)):
        ridge = (1.0 - np.minimum(np.abs(noise(bx, by, size, 20 + k)), 1.0)) ** 2.2
        total = total + share * weight * ridge
        sum_ += share
        weight = np.clip(1.35 * ridge, 0.0, 1.0)  # (rough on the ridges, smooth in the valleys)
        share *= 0.50
    total = total / sum_
    t = np.clip((noise(x, y, 4300.0, 31) + 0.50) / 0.70, 0.0, 1.0)
    massif = 0.24 + 0.76 * t * t * (3 - 2 * t)
    behind = 1.0 - np.exp(-((np.maximum(shore - 60.0, 0.0) / 700.0) ** 1.25))
    return total * massif * behind


def raised(land, bed_tree, bed_z, level: float, highest: float, off, flat):
    """``land`` (:class:`lagoonviz.core.scenery.Land`) with mountains whose highest tops are
    ``highest`` [m] over the water, and the land beyond it as its ``far``. ``bed_tree``: the
    run's bed as a tree of points, ``bed_z`` their heights; ``off``: the distance of the land's
    points from the domain, ``flat``: from ground that stays level (inf: none)."""
    from dataclasses import replace

    from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

    ny, nx = land.height.shape
    size = land.cell * np.array([nx - 1, ny - 1])
    middle, wide = land.low + 0.5 * size, max(FAR, 0.75 * float(size.max()))
    cell = 2 * wide / FAR_CELLS
    low = middle - wide
    n = FAR_CELLS + 1
    ax, ay = low[0] + cell * np.arange(n), low[1] + cell * np.arange(n)
    gx, gy = np.meshgrid(ax, ay)
    away = bed_tree.query(np.column_stack([gx.ravel(), gy.ravel()]), workers=-1)[0]
    sx, sy = winding(gx, gy, away.reshape(gx.shape))
    near = bed_tree.query(np.column_stack([sx.ravel(), sy.ravel()]), workers=-1)[1]
    ground = (bed_z[near] - level > 0.3).reshape(gx.shape)
    # the nearer land knows its shore better
    x, y = land.low[0] + land.cell * np.arange(nx), land.low[1] + land.cell * np.arange(ny)
    i, j = (gx - land.low[0]) / land.cell, (gy - land.low[1]) / land.cell
    known = (i >= 0) & (j >= 0) & (i <= nx - 1) & (j <= ny - 1)
    at = [np.clip(j, 0, ny - 1), np.clip(i, 0, nx - 1)]
    seen = map_coordinates((land.shore > 0).astype(np.float32), at, order=1) > 0.5
    ground = np.where(known, seen, ground)
    if not ground.any():
        return land
    if ground.all():
        shore = np.full(gx.shape, 1e4)
    else:
        shore = (distance_transform_edt(ground) - distance_transform_edt(~ground)) * cell
        shore = gaussian_filter(shore, 1.0)
        ground = shore > 0
    high = ridges(gx, gy, shore)
    scale = highest / max(float(np.quantile(high[ground], 0.9995)), 1e-6)
    foot = np.interp(shore, [-120, -10, 10, 90], [-9, -3, 1.0, 5.0])
    far_height = np.where(ground, np.maximum(foot + scale * high, 0.6), np.minimum(foot, -1.0))
    inner = known & (i > 2) & (j > 2) & (i < nx - 3) & (j < ny - 3)
    far = replace(land, low=low, cell=cell, height=far_height.astype(np.float32), inside=inner,
                  shore=shore.astype(np.float32), far=None)  # fmt: skip
    # the same on the nearer land's squares, let in from the domain's edge
    gx, gy = np.meshgrid(x, y)
    at = [(gy - low[1]) / cell, (gx - low[0]) / cell]
    behind = np.maximum(map_coordinates(shore, at, order=1), 0.0)
    behind = np.minimum(behind, np.maximum(land.shore, 0.0) + 2 * cell)
    more = scale * ridges(gx, gy, behind)

    def let_in(distance, reach: float):
        t = np.clip(distance / reach, 0.0, 1.0)
        return t * t * (3 - 2 * t)

    more *= let_in(off - 25.0, 500.0) * let_in(np.maximum(land.shore, 0.0), 90.0)
    more *= let_in(flat, 420.0)
    height = np.where(land.inside | (land.shore <= 0), land.height, land.height + more)
    return replace(land, height=height.astype(np.float32), far=far, tops=float(highest))


def lines(tops: float) -> tuple[float, float]:
    """(tree line, snow line) [m] over the water of mountains ``tops`` high; 0, 0 for hills
    that need neither."""
    if tops < 120.0:
        return 0.0, 0.0
    return min(0.55 * tops, TREE_LINE), max(0.74 * tops, SNOW_LINE)
