# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Loose stones on the banks of a river or a shore, for the Sea and Harbour looks.

A grid draws a bank of blocks as a smooth slope. Here stones are laid where the bed is steep
(:data:`STEEP`), above the foot of the slope and not far under the lowest water, their size by
the height of the bank. **Drawn, not surveyed**: the run's bed stays as it is, and the water
does not feel them. NumPy and SciPy, no GPU; the same bed gets the same stones.
"""

from __future__ import annotations

import numpy as np

from lagoonviz.core.scenery import Builder, Solids

#: slopes [degrees]: none lie below the first, all there is room for from the second; the
#: third and fourth: a wall, off which they fall
STEEP = (13.0, 24.0, 62.0, 74.0)
#: how large the stones are, in heights of the bank, and between which sizes [m]
SIZE, SIZES = 0.30, (0.03, 1.6)
#: the ground is judged within so many sizes; how much of it they cover; at most so many
NEAR, COVER, MOST = 10.0, 0.8, 12_000
#: a bed with coarser cells [m], or cells of so many stones, has no banks to lay them on
COARSE, CELLS = 6.0, 12.0
#: shapes of stones, and their colours (linear light): greywacke, basalt, granite, moss
SHAPES = 8
_COLOURS = (
    (0.165, 0.158, 0.145),
    (0.115, 0.112, 0.108),
    (0.225, 0.215, 0.195),
    (0.145, 0.150, 0.110),
)


def _ball(parts: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """The points and triangles of a ball: an octahedron, its triangles in four, ``parts`` times
    more."""
    p = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], float)
    t = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
    corners = p[np.array(t)]
    for _ in range(parts + 1):
        a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        four = ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))
        corners = np.concatenate([np.stack(f, 1) for f in four])
        corners /= np.linalg.norm(corners, axis=-1, keepdims=True)
    points, index = np.unique(np.round(corners.reshape(-1, 3), 9), axis=0, return_inverse=True)
    return points, index.reshape(-1, 3)


def stone(kind: int) -> Solids:
    """A stone 1 across: broken along some planes, its edges worn."""
    r = np.random.default_rng(100 + kind)
    # spread over all ways (a gap between them would leave a spike), then shaken
    k = np.arange(13)
    up, round_ = 1 - (2 * k + 1) / 13, k * np.pi * (3 - 5**0.5)
    across = np.sqrt(1 - up**2)
    planes = np.stack([across * np.cos(round_), across * np.sin(round_), up], 1)
    planes += r.normal(0, 0.22, (13, 3))
    planes /= np.linalg.norm(planes, axis=1, keepdims=True)
    far = r.uniform(0.68, 0.95, 13)
    ways, t = _ball()
    # how far each way is to the nearest plane, the edges between two rounded off
    sharp = 17.0
    hits = np.exp(sharp * (ways @ planes.T) / far)
    p = ways * (sharp / np.log(hits.sum(axis=1)))[:, None]
    n = (np.exp(sharp * (p @ planes.T) / far)[..., None] * (planes / far[:, None])).sum(axis=1)
    flat = np.array([0.60, 0.50, 0.41])
    p, n = p * flat, n / flat
    p /= np.ptp(p, axis=0).max()
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    b = Builder(kind)
    shade = np.asarray(_COLOURS[kind % len(_COLOURS)]) * r.uniform(0.85, 1.15)
    b.add(p[t], np.clip(shade, 0, 1), "concrete", n[t])
    return b.solids()


def stones(points, triangles, lowest_water: float, keep_off=None):
    """Where stones lie on a bed: (which shape (n,), frames (n, 4, 4)); None where there is no
    bank for them. ``lowest_water``: the height of the lowest water in the results;
    ``keep_off``: points of structures and quays."""
    from scipy.ndimage import maximum_filter, minimum_filter
    from scipy.spatial import cKDTree

    p = np.asarray(points, np.float64)
    t = np.asarray(triangles, np.int64).reshape(-1, 3)
    t = t[np.isfinite(p[t]).all(axis=(1, 2))]
    if not len(t):
        return None
    a, ab, ac = p[t[:, 0]], p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]
    normal = np.cross(ab, ac)
    area = 0.5 * np.linalg.norm(normal, axis=1)
    level_area = 0.5 * np.abs(normal[:, 2])
    whole = level_area > 1e-12
    a, ab, ac, normal, area = (v[whole] for v in (a, ab, ac, normal, area))
    if not len(a):
        return None
    cell = float(np.sqrt(2 * np.median(level_area[whole])))
    if cell > COARSE:
        return None
    normal *= np.where(normal[:, 2] < 0, -1, 1)[:, None] / (2 * area)[:, None]
    slope = np.degrees(np.arccos(np.clip(normal[:, 2], 0, 1)))
    steep = (slope > STEEP[0]) & (slope < STEEP[3])
    if not steep.any():
        return None

    # the foot and the top of the banks, on a grid of the bed's cells
    low, high = p[t].min(axis=(0, 1)), p[t].max(axis=(0, 1))
    step = max(2 * cell, float((high - low)[:2].max()) / 1500)
    shape = np.floor((high - low)[:2] / step).astype(int) + 1
    bottom, top = np.full(shape, np.inf), np.full(shape, -np.inf)
    used = p[np.unique(t)]
    ij = tuple(np.floor((used[:, :2] - low[:2]) / step).astype(int).T)
    np.minimum.at(bottom, ij, used[:, 2])
    np.maximum.at(top, ij, used[:, 2])
    middle = a + (ab + ac) / 3
    at = tuple(np.floor((middle[:, :2] - low[:2]) / step).astype(int).T)

    def ground(reach: float):
        n = 2 * max(int(round(reach / step)), 1) + 1
        return minimum_filter(bottom, n)[at], maximum_filter(top, n)[at]

    foot, crest = ground(4 * step)
    height = float(np.median((crest - foot)[steep]))
    for _ in range(3):  # (how far to look goes with the size, that with what is seen)
        size = float(np.clip(SIZE * height, *SIZES))
        foot, crest = ground(NEAR * size)
        height = float(np.median((crest - foot)[steep]))
    if height < 1e-3 or cell > CELLS * size:
        return None

    def soft(x, x0, x1):
        s = np.clip((x - x0) / (x1 - x0), 0, 1)
        return s * s * (3 - 2 * s)

    much = soft(slope, *STEEP[:2]) * (1 - soft(slope, *STEEP[2:]))
    much *= soft((middle[:, 2] - foot) / np.maximum(crest - foot, 1e-9), 0.10, 0.35)
    much *= middle[:, 2] > lowest_water - 2 * size
    much *= crest - foot > 1.5 * size
    wanted = much * area * COVER / (0.42 * size**2)
    total = float(wanted.sum())
    if total < 1:
        return None
    r = np.random.default_rng(5)
    count = r.poisson(wanted * min(1.0, MOST / total))
    which = np.repeat(np.arange(len(count)), count)
    if not len(which):
        return None
    u, v = r.random(len(which)), r.random(len(which))
    over = u + v > 1
    u[over], v[over] = 1 - u[over], 1 - v[over]
    place = a[which] + u[:, None] * ab[which] + v[:, None] * ac[which]
    # many small ones, few large
    sizes = size * np.exp(r.normal(-0.25, 0.42, len(which))).clip(0.35, 1.8)
    if keep_off is not None and len(keep_off):
        far, _ = cKDTree(np.asarray(keep_off, float)[:, :2]).query(place[:, :2])
        free = far > 1.5 * sizes + cell
        place, sizes, which = place[free], sizes[free], which[free]
    n = len(place)
    if not n:
        return None
    # each turned as it fell, half in the ground
    q = r.normal(size=(n, 4)) * (0.3, 0.3, 1.0, 1.0)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    x, y, z, w = q.T
    turn = np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        1,
    )
    frames = np.zeros((n, 4, 4))
    frames[:, :3, :3] = turn * sizes[:, None, None]
    frames[:, :3, 3] = place + 0.12 * sizes[:, None] * normal[which]
    frames[:, 3, 3] = 1.0
    return r.integers(0, SHAPES, n), frames
