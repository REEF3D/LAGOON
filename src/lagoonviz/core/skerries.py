# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Skerries in front of the coast of the Sea and Harbour looks: the skjærgård.

Low islands of bare rock, ground round by the ice, in groups along the shore that
:func:`lagoonviz.core.scenery.survey` carries on beyond the domain; heath and a few pines on
the larger ones, some cabins and a lighthouse on one of the outermost. They keep clear of the
domain, and of the water straight out from it, where most waves come in: the waves of the run
do not know of them. Drawn, not surveyed. NumPy and SciPy only.
"""

from __future__ import annotations

import numpy as np

from lagoonviz.core.mountains import noise
from lagoonviz.core.scenery import (
    FLOOD,
    UNDER_WATER,
    Builder,
    Land,
    Solids,
    _house,
    cabin,
    spruce_places,
)

#: they lie so far off the shore [m], and are so high at most
NEAREST, FARTHEST, HIGHEST = 90.0, 3000.0, 15.0
#: over the water [m]: bare rock below, heath above, no forest and no snow
GRASS_FROM, TREE_LINE, SNOW_LINE = 3.6, 7.0, 1e6


def rocks(land: Land) -> Land | None:
    """The skerries off a ``land``, on squares of their own (heights over the water, below it
    around them), or None where there is no shore or no room."""
    from scipy.ndimage import distance_transform_edt, map_coordinates

    if not (land.shore > 0).any() or not (land.shore < 0).any():
        return None
    j, i = np.nonzero(land.inside)
    if not len(i):
        return None
    ny, nx = land.height.shape
    size = land.cell * np.array([nx - 1, ny - 1])
    low = land.low + land.cell * np.array([i.min(), j.min()])
    high = land.low + land.cell * np.array([i.max(), j.max()])
    middle, extent = 0.5 * (low + high), float((high - low).max())
    cell = float(np.clip(land.cell, 4.0, 10.0))
    nx, ny = (np.floor(size / cell).astype(int) + 1).tolist()
    x, y = land.low[0] + cell * np.arange(nx), land.low[1] + cell * np.arange(ny)
    gx, gy = np.meshgrid(x, y)
    at = [(gy - land.low[1]) / land.cell, (gx - land.low[0]) / land.cell]
    away = -map_coordinates(land.shore, at, order=1, mode="nearest")
    off = distance_transform_edt(~land.inside) * land.cell
    off = map_coordinates(off, at, order=1, mode="nearest")

    def up(value, a: float, b: float):
        t = np.clip((value - a) / (b - a), 0.0, 1.0)
        return t * t * (3 - 2 * t)

    # in groups, each island with smaller ones round it
    rock = 0.55 * noise(gx, gy, 520.0, 51) + 0.52 * noise(gx, gy, 210.0, 52)
    rock += 0.36 * noise(gx, gy, 88.0, 53) + 0.17 * noise(gx, gy, 37.0, 54)
    rock += 0.07 * noise(gx, gy, 17.0, 55) + 0.42 * noise(gx, gy, 1700.0, 56) - 0.20
    # not on the shore, fewer far out, none at the end of the squares
    rock -= 1.6 * (1.0 - up(away, NEAREST, NEAREST + 130.0))
    rock -= 0.9 * up(away, 0.45 * FARTHEST, FARTHEST)
    ends = np.minimum(np.minimum(gx - x[0], x[-1] - gx), np.minimum(gy - y[0], y[-1] - gy))
    rock -= 1.2 * (1.0 - up(ends, 0.0, 0.14 * float(size.min())))
    # clear water round the domain, and a wide lane straight out to sea
    clear = float(np.clip(0.22 * extent, 90.0, 700.0))
    rock -= 1.8 * (1.0 - up(off, clear, 1.9 * clear))
    dy, dx = np.gradient(land.shore)
    out = -np.array([dx[land.inside].mean(), dy[land.inside].mean()])
    if np.hypot(*out) > 0.15:
        out /= np.hypot(*out)
        way = np.stack([gx - middle[0], gy - middle[1]], -1)
        ahead = (way @ out) / np.maximum(np.linalg.norm(way, axis=-1), 1e-9)
        rock -= 1.4 * up(ahead, 0.55, 0.85)
    # round tops, steeper at the water: HIGHEST is where they flatten out
    height = np.where(rock > 0, HIGHEST * (1.0 - np.exp(-3.4 * rock)), 30.0 * rock)
    height = np.where(away > 0, np.maximum(height, -9.0), -9.0).astype(np.float32)
    if not (height > 1.0).any():
        return None
    shore = distance_transform_edt(height > 0).astype(np.float32) * cell
    return Land(land.low, cell, height, np.zeros(height.shape, bool), shore)


def surface(rocks: Land, level: float):
    """(points, triangles, normals) of the skerries down to where the water hides them."""
    h, cell = rocks.height, rocks.cell
    ny, nx = h.shape
    top = np.maximum.reduce([h[:-1, :-1], h[1:, :-1], h[:-1, 1:], h[1:, 1:]])
    j, i = np.nonzero(top > UNDER_WATER)
    q = np.arange(nx * ny).reshape(ny, nx)
    a, b, c, d = q[j, i], q[j, i + 1], q[j + 1, i + 1], q[j + 1, i]
    triangles = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    dy, dx = np.gradient(h, cell)
    n = np.stack([-dx, -dy, np.ones_like(dx)], 2).reshape(-1, 3)
    used, triangles = np.unique(triangles, return_inverse=True)
    n = n[used] / np.linalg.norm(n[used], axis=1, keepdims=True)
    x, y = rocks.low[0] + cell * (used % nx), rocks.low[1] + cell * (used // nx)
    points = np.column_stack([x, y, level + h.ravel()[used]])
    triangles = triangles.reshape(-1, 3)
    return points.astype(np.float32), triangles.astype(np.uint32), n.astype(np.float32)


def pines(rocks: Land, level: float, most: int = 900, seed: int = 14) -> np.ndarray:
    """(n, 5) low trees on the larger islands, as :func:`lagoonviz.core.scenery.trees`."""
    r = np.random.default_rng(seed)
    from lagoonviz.core.mountains import noise

    # in groves in the lee, not one by one all over
    j, i = np.mgrid[0 : rocks.height.shape[0], 0 : rocks.height.shape[1]]
    x, y = rocks.low[0] + rocks.cell * i, rocks.low[1] + rocks.cell * j
    grove = noise(x, y, 120.0, 61) + 0.5 * noise(x, y, 45.0, 62) > 0.38
    xy = _places(rocks, grove & (rocks.height > 4.5) & (rocks.shore > 20.0), r, most)
    height = rocks.at(xy, rocks.height)
    # (all lean the way the wind from the sea has bent them)
    tall = r.triangular(2.5, 4.5, 8.0, len(xy))
    out = spruce_places(xy, level + height - 0.3, tall, r)
    out[:, 4] = 0.7 + r.normal(0, 0.45, len(xy))
    return out


def bushes(rocks: Land, level: float, most: int = 2200, seed: int = 16) -> np.ndarray:
    """(n, 5) junipers and willows low on the ground, as :func:`pines`."""
    r = np.random.default_rng(seed)
    xy = _places(rocks, (rocks.height > 3.5) & (rocks.shore > 14.0), r, most)
    return spruce_places(
        xy, level + rocks.at(xy, rocks.height) - 0.1, r.triangular(0.4, 0.8, 1.9, len(xy)), r
    )


def boulders(rocks: Land, level: float, most: int = 2600, seed: int = 17):
    """(which, frames) of loose stones that the ice and the storms have left: as those of
    :func:`lagoonviz.core.rubble.stones`."""
    from lagoonviz.core.rubble import SHAPES

    r = np.random.default_rng(seed)
    xy = _places(rocks, (rocks.height > -0.6) & (rocks.shore < 45.0), r, most)
    if not len(xy):
        return None
    size = np.exp(r.normal(-0.35, 0.55, len(xy))).clip(0.25, 3.2)
    frames = np.zeros((len(xy), 4, 4))
    turn, tip = r.uniform(0, 2 * np.pi, len(xy)), r.normal(0, 0.25, len(xy))
    c, s, ct, st = np.cos(turn), np.sin(turn), np.cos(tip), np.sin(tip)
    zero = np.zeros(len(xy))
    axes = np.stack([np.stack([c * ct, s * ct, -st], 1), np.stack([-s, c, zero], 1),
                     np.stack([c * st, s * st, ct], 1)], 2)  # fmt: skip
    frames[:, :3, :3] = axes * size[:, None, None]
    frames[:, :2, 3] = xy
    frames[:, 2, 3] = level + rocks.at(xy, rocks.height) + 0.10 * size
    frames[:, 3, 3] = 1.0
    return r.integers(0, SHAPES, len(xy)), frames


def _places(rocks: Land, where: np.ndarray, r, most: int) -> np.ndarray:
    j, i = np.nonzero(where)
    some = r.permutation(len(i))[: min(most, len(i) // 3)]
    at = np.column_stack([i[some], j[some]]) + r.uniform(-0.5, 0.5, (len(some), 2))
    return rocks.low + rocks.cell * at


def built(rocks: Land, land: Land, level: float, seed: int = 15) -> Solids:
    """A few cabins on the larger islands, and a lighthouse on one far out."""
    from scipy.ndimage import maximum_filter

    r = np.random.default_rng(seed)
    b = Builder(seed)
    slope = np.hypot(*np.gradient(rocks.height, rocks.cell))
    good = (rocks.height > 3.5) & (rocks.shore > 20.0) & (slope < 0.3)
    for x, y in _places(rocks, good, r, 14):
        h, s = (float(rocks.at(np.array([(x, y)]), w)[0]) for w in (rocks.height, slope))
        cabin(b, x, y, level + h - 0.7 - 3.5 * s, 3.5 * s)
    # on the top of an island, one of the high ones
    summit = maximum_filter(rocks.height, 2 * int(70.0 / rocks.cell) + 1)
    j, i = np.nonzero((rocks.height >= summit) & (summit > 0.6 * rocks.height.max()))
    xy = rocks.low + rocks.cell * np.column_stack([i, j])
    # out at sea, but no further than it is seen from the domain
    away = -land.at(xy, land.shore)
    inside = np.argwhere(land.inside)[:, ::-1]
    seen = np.linalg.norm(xy - (land.low + land.cell * inside.mean(0)), axis=1)
    x, y = xy[np.argmax(away - 0.35 * seen)]
    _lighthouse(b, float(x), float(y), level + float(rocks.at(np.array([(x, y)]), rocks.height)[0]))
    return b.solids()


def _lighthouse(b: Builder, x: float, y: float, z: float) -> None:
    white, red, stone = (0.62, 0.61, 0.58), (0.34, 0.035, 0.025), (0.22, 0.215, 0.205)
    b.tube((x, y, z - 2.0), (x, y, z + 1.4), 4.2, stone, 20)
    b.tube((x, y, z + 1.4), (x, y, z + 10.5), 2.9, white, 24, 2.35)
    b.tube((x, y, z + 10.5), (x, y, z + 14.0), 2.35, red, 24, 2.15)
    b.tube((x, y, z + 14.0), (x, y, z + 14.4), 3.0, stone, 24)
    b.tube((x, y, z + 14.4), (x, y, z + 16.8), 1.6, (0.5, 0.5, 0.45), 16)
    b.tube((x, y, z + 16.8), (x, y, z + 18.6), 1.9, red, 16, 0.15)
    b.lamp((x, y, z + 15.7), FLOOD, 14.0)
    # the keeper's house, white
    with b.turned(x + 13.0, y - 5.0, 0.35):
        _house(b, -5.5, -3.5, z - 2.2, 1.0, 11.0, 7.0, 2, (0.60, 0.59, 0.55), (0.055, 0.056, 0.06))
