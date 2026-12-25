# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Streets between the buildings of a run (:mod:`lagoonviz.core.buildings`), for the Sea and
Harbour looks. They are drawn, not computed: the bed keeps its shape and its roughness.

A street lies half way between two blocks of buildings that stand far enough from each other: a
carriageway, kerbs, and a pavement up to the walls in a town or to the gardens of small houses.
Buildings close together, as a row of houses, are one block. Where the land is under the still
water, too steep or far from any building there is none. :func:`plan` gives this as maps on
squares, for the renderer's shader. NumPy and SciPy only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lagoonviz.core.scenery import SODIUM, Builder

#: small houses this near to each other [m], and larger buildings, are one block
GARDENS, YARDS = 15.0, 8.4
#: a small house is no larger [m2] and no higher [m]
SMALL_AREA, SMALL_HIGH = 260.0, 9.8
#: the middle of a street is so far from the walls beside it [m]
NEAREST, FARTHEST = 4.2, 25.0
#: half a carriageway [m]; a pavement; streets this wide [m] are paved from wall to wall
HALF, WALK, NARROW = (1.7, 3.3), 2.1, 21.0
#: a street is no shorter [m], no steeper than, and so high over the still water [m]
SHORTEST, STEEPEST, OVER = 24.0, 0.16, 0.25
#: maps have no more squares one way
MOST = 2048
#: lamps stand so far from each other [m], no more than
LAMPS, MOST_LAMPS = 27.0, 700


@dataclass
class Streets:
    """Maps on squares (ny, nx): ``road``: how far from the kerb [m], below 0 on the
    carriageway; ``paved``: how far from the end of the paving, below 0 on it; ``way`` (ny, nx,
    2): along which way its slabs are laid. ``middle`` (n, 2): points in the middle of the
    streets, ``along`` (n, 2): which way these go, ``half`` (n): half their carriageway [m]."""

    low: np.ndarray  # x, y of the first square's middle
    step: float
    road: np.ndarray
    paved: np.ndarray
    way: np.ndarray
    middle: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    along: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    half: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def box(self) -> tuple[float, float, float, float]:
        """x, y, width and height of the maps."""
        ny, nx = self.road.shape
        x, y = np.asarray(self.low) - 0.5 * self.step
        return float(x), float(y), nx * self.step, ny * self.step

    def at(self, xy, what) -> np.ndarray:
        from scipy.ndimage import map_coordinates

        i = (np.asarray(xy, float)[:, :2] - self.low) / self.step
        return map_coordinates(what, [i[:, 1], i[:, 0]], order=1, mode="nearest")

    def off(self, xy, by: float) -> np.ndarray:
        """Which places are not on the paving, nor ``by`` metres beside it."""
        xy = np.asarray(xy, float)
        x, y, wide, high = self.box
        out = (xy[:, 0] < x) | (xy[:, 0] > x + wide) | (xy[:, 1] < y) | (xy[:, 1] > y + high)
        paved = np.minimum(self.at(xy, self.road) - 2.0, self.at(xy, self.paved))
        return out | (paved > by)


def plan(bed, level: float, found) -> Streets | None:
    """The streets between the buildings ``found`` in a ``bed`` (its points (n, 3), heights as
    they are); None where there are none."""
    from scipy.ndimage import (
        binary_dilation,
        distance_transform_edt,
        gaussian_filter,
        label,
        maximum_filter,
    )
    from scipy.spatial import cKDTree

    p = np.asarray(bed, float)
    p = p[np.isfinite(p).all(axis=1)]
    if len(p) < 30 or not found:
        return None
    ends = np.array([(b.outline.min(0), b.outline.max(0)) for b in found])
    low = np.maximum(p[:, :2].min(0), ends[:, 0].min(0) - FARTHEST)
    high = np.minimum(p[:, :2].max(0), ends[:, 1].max(0) + FARTHEST)
    if (high - low).min() < 10.0:
        return None
    step = max(0.5, float((high - low).max()) / (MOST - 1))
    if step > 2.0:
        return None
    nx, ny = np.ceil((high - low) / step).astype(int) + 1
    number = _drawn(found, low, step, (ny, nx))
    # blocks: what stands close together
    rows = np.bincount([b.part for b in found])
    small = np.array([_small(b) and rows[b.part] < 2 for b in found])
    is_small = np.append(False, small)[number]
    there = number > 0
    if not there.any():
        return None
    close = there.copy()
    for some, apart in ((there & is_small, GARDENS), (there, YARDS)):
        if some.any():  # (and what lies between them goes with them: one front to the street)
            wide = distance_transform_edt(~some) * step < 0.5 * apart
            close |= distance_transform_edt(wide) * step > 0.5 * apart
    blocks, _ = label(close, structure=np.ones((3, 3)))
    away, near = distance_transform_edt(~there, return_indices=True)
    away = away * step
    beside = number[tuple(near)] - 1  # the building next to each square
    front, near = distance_transform_edt(~close, return_indices=True)
    front = front * step
    mine = blocks[tuple(near)]
    # half way between two of them
    ridge = np.zeros(number.shape, bool)
    for axis in (0, 1):
        one, two = np.moveaxis(mine, axis, 0), np.moveaxis(ridge, axis, 0)
        two[1:] |= one[1:] != one[:-1]
    ground, steep = _ground(p, low, step, (ny, nx), there)
    fine = (ground > level + OVER) & (steep < STEEPEST)
    ridge &= (front > NEAREST) & (front < FARTHEST) & fine
    pieces, count = label(binary_dilation(ridge, iterations=2), structure=np.ones((3, 3)))
    long = np.bincount(pieces[ridge], minlength=count + 1) * step
    ridge &= (long > SHORTEST)[pieces]
    if not ridge.any():
        return _yards(there, low, step, found, beside, away)
    # how wide it is goes with the room there is, and does not jump
    soft = 5.0 / step
    weight = np.maximum(gaussian_filter(ridge * 1.0, soft), 1e-9)
    room = gaussian_filter(np.where(ridge, front, 0.0), soft) / weight
    apart, near = distance_transform_edt(~ridge, return_indices=True)
    room = room[tuple(near)]
    half = np.clip(room - 2.3, *HALF)
    # (without the steps of the squares)
    road = gaussian_filter(apart * step, 1.6 / step) - half
    # a pavement along it; in a town all from wall to wall, and along the walls
    town = ~np.append(False, small)[beside + 1]
    narrow = (2.0 * room < NARROW) & town
    paved = road - WALK
    wide = np.where(narrow, np.minimum(road - WALK - 9.0, away - 7.0), np.inf)
    along_walls = np.where(town & (road < 14.0), away - 2.2, np.inf)
    paved = np.minimum(np.minimum(paved, wide), along_walls)
    paved = np.minimum(paved, _yard(there, away))
    paved = np.where(fine | there, paved, 3.0)
    paved = gaussian_filter(np.clip(paved, -4.0, 4.0), 0.8 / step)
    road = np.where(maximum_filter(~fine & ~there, 3), np.maximum(road, 0.5), road)
    out = Streets(low, step, road.astype(np.float32), paved.astype(np.float32),
                  _way(found, beside))  # fmt: skip
    # points along the middle, each with its way
    j, i = np.nonzero(ridge)
    xy = low + step * np.column_stack([i, j])
    xy = xy[_apart(xy, 2.0)]
    tree = cKDTree(xy)
    along = np.zeros_like(xy)
    for k, some in enumerate(tree.query_ball_point(xy, 9.0)):
        d = xy[some] - xy[some].mean(0)
        _, vectors = np.linalg.eigh(d.T @ d)
        along[k] = vectors[:, 1]
    out.middle, out.along, out.half = xy, along, out.at(xy, half)
    return out


def _small(house) -> bool:
    return (
        len(house.outline) == 4
        and not house.holes
        and house.area < SMALL_AREA
        and house.height < SMALL_HIGH
    )


def _drawn(found, low, step: float, shape) -> np.ndarray:
    """The number (from 1) of the building on each square; 0: none."""
    from PIL import Image, ImageDraw

    ny, nx = shape
    picture = Image.new("I", (nx, ny))
    draw = ImageDraw.Draw(picture)
    for k, house in sorted(enumerate(found, 1), key=lambda one: -one[1].area):
        for ring, value in [(house.outline, k), *((hole, 0) for hole in house.holes)]:
            draw.polygon([tuple(map(float, at)) for at in (ring - low) / step], fill=value)
    return np.asarray(picture, np.int32).copy()


def _ground(p, low, step: float, shape, there):
    """(height, slope) of the land on the squares, under the buildings as beside them."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    from scipy.spatial import cKDTree

    ny, nx = shape
    coarse = max(step, 2.0)
    x, y = (np.arange(0, n * step + coarse, coarse) for n in (nx, ny))
    gx, gy = np.meshgrid(x, y)
    z = p[cKDTree(p[:, :2]).query(low + np.column_stack([gx.ravel(), gy.ravel()]), workers=-1)[1],
          2].reshape(gx.shape)  # fmt: skip
    j = np.clip(np.round(y / step).astype(int), 0, ny - 1)
    i = np.clip(np.round(x / step).astype(int), 0, nx - 1)
    # (the bed goes down from a wall over a cell or two)
    on = distance_transform_edt(~there)[np.ix_(j, i)] * step < 1.5
    if on.all():
        return np.full(shape, -np.inf), np.zeros(shape)
    z = z[tuple(distance_transform_edt(on, return_distances=False, return_indices=True))]
    smooth = gaussian_filter(z, 1.0)
    steep = np.hypot(*np.gradient(smooth, coarse))
    rows = np.minimum(np.round(np.arange(ny) * step / coarse).astype(int), len(y) - 1)
    columns = np.minimum(np.round(np.arange(nx) * step / coarse).astype(int), len(x) - 1)
    part = np.ix_(rows, columns)
    return smooth[part], steep[part]


def _yard(there, away) -> np.ndarray:
    """Courtyards are paved: below 0 in them."""
    from scipy.ndimage import binary_fill_holes, label

    open_ = binary_fill_holes(there) & ~there
    if not open_.any():
        return np.full(there.shape, np.inf)
    number, count = label(open_)
    deep = np.zeros(count + 1)
    np.maximum.at(deep, number.ravel(), np.where(open_, away, 0.0).ravel())
    return np.where(open_ & (deep[number] < 25.0), -3.0, np.inf)  # (not a park)


def _yards(there, low, step: float, found, beside, away) -> Streets | None:
    """Courtyards alone, where there is no street."""
    paved = np.minimum(_yard(there, away), 3.0)
    if paved.min() > 0:
        return None
    return Streets(
        low, step, np.full(there.shape, 9.0, np.float32), paved.astype(np.float32),
        _way(found, beside),
    )  # fmt: skip


def _way(found, beside) -> np.ndarray:
    """The way along the longest wall of the building next to each square."""
    ways = np.zeros((len(found), 2))
    for k, house in enumerate(found):
        sides = np.roll(house.outline, -1, 0) - house.outline
        long = sides[int(np.argmax(np.linalg.norm(sides, axis=1)))]
        ways[k] = long / max(np.hypot(*long), 1e-9)
    return ways[beside].astype(np.float32)


def _apart(xy, least: float) -> np.ndarray:
    """Which points to keep so that they are ``least`` apart (one per square of that size)."""
    keys = np.floor(xy / least).astype(np.int64)
    return np.sort(np.unique(keys, axis=0, return_index=True)[1])


# ======================================================================== what stands in them
def lamps(streets: Streets, height, level: float, stretched: float = 1.0, seed: int = 21):
    """Street lamps along the kerbs, on one side and the other in turn: ``height(xy)`` gives
    the land's; as :class:`~lagoonviz.core.scenery.Solids`."""
    b = Builder(seed)
    for k, (at, way) in enumerate(zip(*_posts(streets), strict=True)):
        foot = float(height(at[None])[0])
        if not np.isfinite(foot):
            continue
        foot = level + (foot - level) * stretched
        turn = float(np.arctan2(way[1], way[0]))
        with b.turned(at[0], at[1], turn):  # (its arm reaches over the road, along x)
            grey = np.array((0.060, 0.066, 0.070)) * (0.9 + 0.2 * ((k * 7) % 5) / 5)
            b.box(-0.09, 0.09, -0.09, 0.09, foot - 0.6, foot + 1.0, grey, "paint")
            b.box(-0.05, 0.05, -0.05, 0.05, foot + 1.0, foot + 5.6, grey, "paint")
            b.box(-0.05, 0.95, -0.03, 0.03, foot + 5.52, foot + 5.6, grey, "paint")
            b.box(0.55, 1.15, -0.13, 0.13, foot + 5.44, foot + 5.58, grey * 1.3, "paint")
            b.lamp((0.85, 0.0, foot + 5.38), tuple(1.7 * c for c in SODIUM), 2.1, 17.0)
    return b.solids()


def _posts(streets: Streets):
    """(places, ways to the road) of the lamps."""
    from scipy.spatial import cKDTree

    if not len(streets.middle):
        return np.zeros((0, 2)), np.zeros((0, 2))
    places, ways = [], []
    left = np.ones(len(streets.middle), bool)
    tree = cKDTree(streets.middle)
    order = np.lexsort((streets.middle[:, 1], streets.middle[:, 0]))
    for n, k in enumerate(order):
        if not left[k] or len(places) >= MOST_LAMPS:
            continue
        left[tree.query_ball_point(streets.middle[k], LAMPS)] = False
        across = np.array([-streets.along[k][1], streets.along[k][0]])
        for side in (1.0, -1.0) if n % 2 else (-1.0, 1.0):
            at = streets.middle[k] + side * across * (streets.half[k] + 0.45)
            road = float(streets.at(at[None], streets.road)[0])
            paved = float(streets.at(at[None], streets.paved)[0])
            if 0.15 < road < 1.2 and paved < -0.3:  # (not in a crossing)
                places.append(at)
                ways.append(-side * across)
                break
    return np.array(places).reshape(-1, 2), np.array(ways).reshape(-1, 2)


def parking(streets: Streets, seed: int = 22) -> tuple[np.ndarray, np.ndarray]:
    """(places (n, 2), turns) for cars at the kerb of streets wide enough, in mixed order."""
    r = np.random.default_rng(seed)
    wide = np.flatnonzero(streets.half > 2.5)
    places, turns = [], []
    for k in r.permutation(wide):
        way = streets.along[k]
        side = 1.0 if (k * 7919) % 5 else -1.0  # (mostly on one side)
        across = side * np.array([-way[1], way[0]])
        at = streets.middle[k] + across * (streets.half[k] - 1.12)
        ends = at + np.array([[-3.2], [0.0], [3.2]]) * way
        road = streets.at(ends, streets.road)
        if np.all((road > -1.9) & (road < -0.6)):  # (not in a bend or a crossing)
            places.append(at)
            turns.append(np.arctan2(way[1], way[0]) + (np.pi if side > 0 else 0.0))
    return np.array(places).reshape(-1, 2), np.array(turns)
