# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The buildings of a run: blocks of its bed that stand up from the land with steep walls, as a
city's houses are put into a flood model; and how they are drawn in the Sea and Harbour looks,
with walls of windows and a roof.

:func:`find` tells them from what else is high and steep: quays and cliffs (larger, or open to
one side), rocks (not flat on top), piers and caissons (they stand in the water), walls (too
thin). Its outlines run along the foot of the bed's walls, straight and square as houses are,
so that the water stands at the drawn wall where it stands in the run. :func:`dressed` makes the
walls (their windows are drawn by :mod:`lagoonviz.render.solids`) and roofs. The walls are as
high as the run's; what is on top of them, doors and windows are made up. NumPy and SciPy only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from lagoonviz.core.scenery import SODIUM, Builder

#: a wall: ground so much higher [m] than what is beside it
WALL = 2.4
#: a building is no wider than this one way, no thinner than, no smaller than, no higher than
LARGEST, THINNEST, LEAST_AREA, HIGHEST = 90.0, 2.6, 14.0, 220.0
#: nor longer than
LONGEST = 400.0
#: at most so many are drawn, the largest ones
MOST = 4000
#: so much of what goes round it has to be wall
ROUND = 0.8
#: no building where the still water beside it is deeper than this [m]
IN_WATER = 0.6
#: a dam along the domain's edge is longer than any house there, and higher than a terrace [m]
LONG_DAM, HIGH_DAM = 110.0, 8.0


@dataclass
class Building:
    """``outline`` (n, 2): its foot, counter-clockwise, not closed; ``holes``: courtyards,
    clockwise; ``ground`` (n): how high the land is at the outline's corners; ``top``: of its
    walls; ``part``: the block of the bed it is of (a row of houses is one)."""

    outline: np.ndarray
    ground: np.ndarray
    top: float
    holes: list[np.ndarray] = field(default_factory=list)
    part: int = 0

    @property
    def area(self) -> float:
        return abs(_area(self.outline)) - sum(abs(_area(h)) for h in self.holes)

    @property
    def height(self) -> float:
        return float(self.top - np.median(self.ground))


def _area(ring: np.ndarray) -> float:
    x, y = np.asarray(ring, float).T
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


# ======================================================================== finding them
@dataclass
class Raised:
    """The bed on squares seen from above, and the parts of it that are buildings."""

    low: np.ndarray  # x, y of the first square's middle
    step: float
    z: np.ndarray  # (nx, ny)
    ground: np.ndarray  # the land under and round what stands on it
    parts: np.ndarray  # (nx, ny): the number of a building; 0: none
    pieces: np.ndarray  # (nx, ny): the number of the roof (or the land) it is of
    count: int
    foot: float = 1.0  # (:func:`_crisp`)

    def at(self, xy, what) -> np.ndarray:
        from scipy.ndimage import map_coordinates

        i = (np.asarray(xy, float)[:, :2] - self.low) / self.step
        return map_coordinates(what, i.T, order=1, mode="nearest")


def raised(points, level: float = -np.inf, cell: float | None = None) -> Raised | None:
    """The parts of a bed (its points, (n, 3)) that stand up as buildings; ``level``: of the
    still water, which counts as level with the shore (a quay is no building)."""
    from scipy.ndimage import (
        binary_dilation,
        distance_transform_edt,
        label,
        minimum_filter,
    )

    p = np.asarray(points, float)
    p = p[np.isfinite(p).all(axis=1)]
    if len(p) < 30:
        return None
    low, high = p[:, :2].min(axis=0), p[:, :2].max(axis=0)
    if cell is None:
        cell = _spacing(p)
    step = max(cell, 1.0)
    if (high - low).max() / step > 6000 or step > 0.25 * LARGEST or (high - low).min() < 3 * step:
        return None
    ij = np.floor((p[:, :2] - low) / step + 0.5 * (cell >= 1.0)).astype(int)
    shape = tuple(ij.max(axis=0) + 1)
    z = np.full(shape, -np.inf)
    np.maximum.at(z, (ij[:, 0], ij[:, 1]), p[:, 2])
    holes = ~np.isfinite(z)
    if holes.any():
        away, near = distance_transform_edt(holes, return_indices=True)
        z = z[tuple(near)]
        outside = away > 3.0  # (nothing of the run there)
    else:
        outside = np.zeros(shape, bool)
    ditch = _outfall(z, step, level)
    if ditch.any():
        near = distance_transform_edt(ditch, return_distances=False, return_indices=True)
        z = z[tuple(near)]
    over = np.maximum(z, level)
    none = Raised(low, step, z, z, *[np.zeros(shape, int)] * 2, 0)
    # pieces of the bed without a step in them: the land is one, however it slopes, each roof
    # is one, and what a grid has half way up a wall
    core, crisp, foot = _crisp(over)
    most = 0.45 * step if foot < 1.0 else step  # (in narrow gaps points half way up are left)
    pieces, sizes = _pieces(core, float(np.clip(most, 0.7 if foot < 1.0 else 0.9, 1.6)))
    small = sizes * step**2 < LARGEST * 2.0 * LONGEST
    falls = crisp - minimum_filter(crisp, size=5)
    rim = _rim(pieces)
    if not rim.any():
        return none
    own = core - minimum_filter(core, size=5)  # (not what is only half way up beside a piece)
    drops = np.bincount(pieces[rim], own[rim] > WALL, len(sizes))
    drops /= np.maximum(np.bincount(pieces[rim], minlength=len(sizes)), 1)
    roofs = small & (sizes * step**2 >= 0.25 * LEAST_AREA) & (drops > 0.2)
    if not roofs.any():
        return none
    stands = roofs[pieces]
    beside = binary_dilation(stands, iterations=2) & (falls > 0.6 * WALL)
    stands |= beside & (small & (sizes * step**2 < 0.5 * LARGEST**2))[pieces]
    stands |= binary_dilation(roofs[pieces], np.ones((3, 3))) & (crisp - core > 0.4 * WALL)
    stands &= ~outside
    parts, count = label(stands)
    if not count:
        return none
    # how many of the places round each go down as a wall, and how wide it is
    rim = stands & binary_dilation(~stands)
    number = parts[rim]
    if not len(number):
        return none
    share = np.bincount(number, falls[rim] > WALL, count + 1)
    share /= np.maximum(np.bincount(number, minlength=count + 1), 1)
    wide = np.zeros(count + 1)
    np.maximum.at(wide, parts.ravel(), 2.0 * step * distance_transform_edt(stands).ravel())
    keep = (share > (ROUND if foot == 1.0 else ROUND - 0.1)) & (
        wide < LARGEST
    )  # (a quay, a cliff: open to one side)
    keep[0] = False
    if not keep.any():
        return none
    parts = np.where(keep[parts], parts, 0)
    pieces = np.where(roofs[pieces], pieces, -1)
    built = parts > 0
    # the land under them: as beside them
    away, near = distance_transform_edt(built, return_indices=True)
    ground = z[tuple(near)]
    return Raised(low, step, z, ground, parts, pieces, count, foot)


def _pieces(z, step: float) -> tuple[np.ndarray, np.ndarray]:
    """(the number of the piece each square is in, how many squares each piece has): from
    one square of a piece to the next the height changes by less than ``step``."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = np.arange(z.size).reshape(z.shape)
    a, b = [], []
    for one, two in (
        ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
        ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
    ):
        joined = np.abs(z[one] - z[two]) < step
        a.append(n[one][joined])
        b.append(n[two][joined])
    a, b = np.concatenate(a), np.concatenate(b)
    links = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(z.size, z.size))
    count, number = connected_components(links, directed=False)
    return number.reshape(z.shape), np.bincount(number, minlength=count)


def _rim(pieces) -> np.ndarray:
    """The squares beside another piece."""
    rim = np.zeros(pieces.shape, bool)
    for axis in (0, 1):
        n = pieces.shape[axis]
        p, q = np.take(pieces, range(n - 1), axis), np.take(pieces, range(1, n), axis)
        differ = np.moveaxis(p != q, axis, 0)
        moved = np.moveaxis(rim, axis, 0)
        moved[:-1] |= differ
        moved[1:] |= differ
    return rim


def without(points, level: float = -np.inf) -> tuple[np.ndarray, np.ndarray, list[Building]]:
    """A bed's points with the land in place of its buildings, (n, 2) points all over these, and
    the buildings: the land beyond the domain goes on without them, no tree stands on them."""
    p = np.array(points, float)
    made = raised(p, level)
    found = _found(made, level)
    parts = {b.part for b in found}
    if made is None or not parts:
        return p, np.zeros((0, 2)), []
    built = np.isin(made.parts, list(parts))
    known = np.isfinite(p).all(axis=1)
    ij = np.zeros((len(p), 2), int)
    ij[known] = np.round((p[known, :2] - made.low) / made.step)
    ij = np.clip(ij, 0, np.array(made.parts.shape) - 1)
    on = known & built[ij[:, 0], ij[:, 1]]
    p[on, 2] = np.minimum(p[on, 2], made.ground[ij[on, 0], ij[on, 1]])
    return p, made.low + made.step * np.argwhere(built), found


def roofed(points, level: float = -np.inf) -> np.ndarray:
    """A bed's points as high as what is drawn on its buildings (roofs, chimneys): a camera
    stays over them."""
    p = np.array(points, float)
    made = raised(p, level)
    up: dict[int, float] = {}
    for house in _found(made, level):
        up[house.part] = max(up.get(house.part, 0.0), house.top + rise(house))
    if not up:
        return p
    known = np.isfinite(p).all(axis=1)
    ij = np.clip(
        np.round((p[known, :2] - made.low) / made.step).astype(int),
        0,
        np.array(made.parts.shape) - 1,
    )
    high = np.full(int(made.parts.max()) + 1, -np.inf)
    high[list(up)] = list(up.values())
    # (and a cell more round them: eaves)
    from scipy.ndimage import maximum_filter

    over = maximum_filter(high[made.parts], size=3)
    p[known, 2] = np.maximum(p[known, 2], over[ij[:, 0], ij[:, 1]])
    return p


def rise(house: Building) -> float:
    """How high a roof and its chimneys may stand over the walls [m]."""
    ring = house.outline
    wide = float(np.linalg.norm(np.roll(ring, -1, 0) - ring, axis=1).min())
    if len(ring) != 4:  # (roofs over wings: the first is no wider than this)
        wide = min(house.area**0.5, 23.0) if 4 < len(ring) <= 12 and house.area <= 520 else 99.0
    steep = 0.43 if wide < 11.0 else 0.28
    return steep * wide + 1.5 if wide < 25.0 else 2.7


def _outfall(z: np.ndarray, step: float, level: float = -np.inf) -> np.ndarray:
    """A trench along the domain's edge that the water falls into, as an outflow is often made,
    or a long and high dam there on dry land (not a quay: that stands in the water, whose still
    ``level`` this is) that closes it but for the inflow: these belong to the run and not to the
    land."""
    from scipy.ndimage import binary_dilation, maximum_filter, minimum_filter

    n = np.array(z.shape)
    most = max(0.10 * float(n.min()), 3.0)  # (so many squares wide)
    i, j = np.indices(z.shape)
    off = np.minimum(np.minimum(i, n[0] - 1 - i), np.minimum(j, n[1] - 1 - j))
    pieces, sizes = _pieces(z, float(np.clip(step, 0.9, 1.6)))
    far = np.zeros(len(sizes))
    np.maximum.at(far, pieces.ravel(), off.ravel())
    along = np.zeros(len(sizes), int)
    np.add.at(along, pieces[off == 0], 1)
    maybe = (far < most) & (along >= 0.5 * n.min())
    if not maybe.any():
        return np.zeros(z.shape, bool)
    rim = _rim(pieces)
    round_it = np.maximum(np.bincount(pieces[rim], minlength=len(sizes)), 1)
    rises = maximum_filter(z, size=5) - z > WALL
    foot = minimum_filter(z, size=5)
    falls = (z - foot > WALL) & (foot > level - IN_WATER)
    ditch, dam, high = (
        np.bincount(pieces[rim], v[rim], len(sizes)) / round_it for v in (rises, falls, z - foot)
    )
    dam = (dam > ROUND) & (high > HIGH_DAM) & (along * step > LONG_DAM)
    ditch = (maybe & ((ditch > ROUND) | dam))[pieces]
    return binary_dilation(ditch, np.ones((3, 3)), iterations=2) if ditch.any() else ditch


def level_ground(points, level: float = -np.inf) -> np.ndarray:
    """A bed's points with the land beside it in place of a trench along the domain's edge
    that takes the water out of the run, or of a dam that keeps it in."""
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree

    p = np.array(points, float)
    known = np.isfinite(p).all(axis=1)
    q = p[known]
    if len(q) < 30:
        return p
    low, step = q[:, :2].min(axis=0), max(_spacing(q), 1.0)
    shape = tuple(np.floor((q[:, :2].max(axis=0) - low) / step + 0.5).astype(int) + 1)
    if min(shape) < 12 or max(shape) > 6000:
        return p
    at = low + step * np.stack(np.indices(shape), -1).reshape(-1, 2)
    away, near = cKDTree(q[:, :2]).query(at, workers=-1)
    z = q[near, 2].reshape(shape)
    ditch = _outfall(z, step, level) & (away.reshape(shape) < 2 * step)
    if not ditch.any():
        return p
    z = z[tuple(distance_transform_edt(ditch, return_distances=False, return_indices=True))]
    ij = np.clip(np.round((q[:, :2] - low) / step).astype(int), 0, np.array(shape) - 1)
    q[:, 2] = np.where(ditch[ij[:, 0], ij[:, 1]], z[ij[:, 0], ij[:, 1]], q[:, 2])
    p[known] = q
    return p


def _crisp(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Heights with walls that go down at once: of the roofs' cores, which narrow gaps keep
    apart, and of all that stands up; and how many squares outside its high points a drawn wall
    stands. A set-up's bed goes down from one point to the next. REEF3D's results have it at the
    corners of its cells, as the mean of those round each: the wall is half way up at its true
    place, and the drawn one stands just outside it."""
    from scipy.ndimage import maximum_filter, minimum_filter

    low, high = minimum_filter(z, size=5), maximum_filter(z, size=5)
    wall = high - low > 0.85 * WALL
    if not wall.any():
        return z, z, 1.0
    up = (z - low) / np.maximum(high - low, 1e-9)
    if float(np.mean((up[wall] > 0.3) & (up[wall] < 0.7))) < 0.15:
        return z, z, 1.0
    # what is level with some of its neighbours is a roof (or the land) of its own height
    level = np.zeros(z.shape, int)
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
        near = np.abs(z - np.roll(z, (di, dj), (0, 1))) < 0.16 * WALL
        level += near + np.roll(near, (-di, -dj), (0, 1))
    own = ~wall | (level >= 5)
    top = np.where(up > 0.85, z, high)
    return (
        np.where(own, z, np.where(up >= 0.64, top, low)),
        np.where(own, z, np.where(up >= 0.42, top, low)),
        0.6,
    )


def _spacing(p: np.ndarray) -> float:
    from scipy.spatial import cKDTree

    some = p[:: max(len(p) // 4000, 1), :2]
    away = cKDTree(p[:, :2]).query(some, k=3, workers=-1)[0]
    away = away[:, 1:][away[:, 1:] > 1e-9]
    return float(np.median(away)) if len(away) else 1.0


def find(points, level: float = -np.inf) -> list[Building]:
    """The buildings in a bed (its points (n, 3), heights as they are)."""
    return _found(raised(points, level), level)


def _found(made: Raised | None, level: float) -> list[Building]:
    from scipy.ndimage import distance_transform_edt, find_objects

    if made is None or not made.count:
        return []
    out = []
    for number, box in enumerate(find_objects(made.parts), 1):
        if box is None:
            continue
        window = tuple(
            slice(max(s.start - 3, 0), min(s.stop + 3, n))
            for s, n in zip(box, made.z.shape, strict=True)
        )
        whole = made.parts[window] == number
        z, ground = made.z[window], made.ground[window]
        # houses in a row that are not equally high are houses of their own
        pieces = made.pieces[window]
        there, sizes = np.unique(pieces[whole], return_counts=True)
        tops = there[(there >= 0) & (sizes >= max(4, 0.7 * LEAST_AREA / made.step**2))]
        if len(tops) > 1:
            seeds = np.where(np.isin(pieces, tops) & whole, pieces + 1, 0)
            near = distance_transform_edt(seeds == 0, return_indices=True)[1]
            owner = np.where(whole, seeds[tuple(near)], 0)
            owners = [owner == k + 1 for k in tops]
        else:
            owners = [whole]
        corner = made.low + made.step * np.array([s.start for s in window])
        for mask in owners:
            one = _building(mask, whole, pieces >= 0, z, ground, corner, made, level)
            if one is not None:
                one.part = number
                out.append(one)
    out.sort(key=lambda b: -b.area)
    return out[:MOST]


def _building(mask, whole, roof, z, ground, corner, made: Raised, level: float) -> Building | None:
    from scipy.ndimage import binary_dilation, distance_transform_edt

    step = made.step
    cells = int(mask.sum())
    if cells < 2 or cells * step**2 < 0.4 * LEAST_AREA:
        return None
    heights = z[mask]
    beside = binary_dilation(mask, iterations=2) & ~whole
    if not beside.any():
        return None
    land = z[beside]
    top, base = float(np.quantile(heights, 0.98)), float(np.median(land))
    high = top - base
    if not 0.8 * WALL < high < HIGHEST:
        return None
    if np.mean(land < level - IN_WATER) > 0.6:  # a pier, a caisson
        return None
    middle = mask & (distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] > 1.5)
    large = middle.sum() >= 8
    if middle.sum() < 4:  # (without what a grid has half way up its walls)
        middle = mask & roof if (mask & roof).any() else mask
    # a rock, a mound: neither level on top nor as high everywhere over sloping land
    # (sharpened walls make a dome look like a block: there the roof has to be more level)
    uneven = min(_relief(z[middle]), _relief((z - ground)[middle]))
    if uneven > (0.24 if large and made.foot < 1.0 else 0.35) * high:
        return None
    ring, holes = _outline(mask, corner, step, made.foot)
    if ring is None:
        return None
    if (whole & ~mask).any():
        ring = _beside(ring, whole & ~mask, corner, step, made.foot)
    if abs(_area(ring)) < LEAST_AREA:
        return None
    sides = np.linalg.norm(np.roll(ring, -1, 0) - ring, axis=1)
    if len(ring) == 4:
        thick, long = sides.min() - step, sides.max() - step  # (without the walls' feet)
        if thick < THINNEST or (thick < 5.0 and long > 10.0 * thick):  # a wall
            return None
    if abs(_area(ring)) / max(0.5 * sides.sum(), 1e-9) < 0.5 * THINNEST:  # a wall
        return None
    inside = ring.mean(axis=0)
    way = ring - inside
    out = ring + way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9) * step
    return Building(ring, made.at(out, made.ground), top, holes)


def _foot(way, step: float, slope: float) -> float:
    """How far outside the outermost high points of the bed a wall along or across ``way``
    has its slope behind it."""
    return slope * float(np.abs(way).sum()) * step + 0.04


def _beside(ring, others, corner, step: float, slope: float) -> np.ndarray:
    """The outline of a house in a row: a side where the next one stands is the wall between
    them, not out at its foot."""
    from scipy.ndimage import map_coordinates

    ring = np.array(ring, float)
    out = ring.copy()
    for k in range(len(ring)):
        p, q = ring[k], ring[(k + 1) % len(ring)]
        long = max(float(np.hypot(*(q - p))), 1e-9)
        way = np.array([q[1] - p[1], p[0] - q[0]]) / long  # (outwards)
        t = np.linspace(0.2, 0.8, 9)[:, None]
        at = (p + t * (q - p) + 0.3 * step * way - corner) / step
        if np.mean(map_coordinates(others.astype(float), at.T, order=0)) > 0.5:
            out[[k, (k + 1) % len(ring)]] -= (_foot(way, step, slope) - 0.46 * step) * way
    return out


def _relief(heights) -> float:
    return float(np.quantile(heights, 0.9) - np.quantile(heights, 0.1))


def _outline(mask, corner, step: float, slope: float):
    """(outline, holes) of the squares of a building, along the foot of its walls: a
    rectangle turned as it lies where that is what they fill, else square corners."""
    ij = np.argwhere(mask)
    xy = corner + step * ij
    angle, (a0, a1, b0, b1) = _least_rectangle(xy)
    way = np.array([math.cos(angle), math.sin(angle)])
    side = np.array([-way[1], way[0]])
    # the bed goes down from the outermost point to the next one, a cell further out
    # (across the corners of its squares it reaches further)
    foot = _foot(way, step, slope)

    def turned(ab) -> np.ndarray:
        ab = np.asarray(ab, float)
        return ab[:, :1] * way + ab[:, 1:] * side

    filled = len(ij) * step**2 / max((a1 - a0 + step) * (b1 - b0 + step), 1e-9)
    from scipy.ndimage import binary_fill_holes, map_coordinates

    yard = (binary_fill_holes(mask).sum() - len(ij)) * step**2 > 30.0
    if not yard and filled > (0.72 if min(a1 - a0, b1 - b0) < 6 * step else 0.80):
        a0, a1, b0, b1 = a0 - foot, a1 + foot, b0 - foot, b1 + foot
        return turned([(a0, b0), (a1, b0), (a1, b1), (a0, b1)]), []
    # on squares turned as it lies
    n = np.ceil((np.array([a1 - a0, b1 - b0]) + 4 * step) / step).astype(int) + 1
    a = a0 - 2 * step + step * np.arange(n[0])
    b = b0 - 2 * step + step * np.arange(n[1])
    ga, gb = np.meshgrid(a, b, indexing="ij")
    at = (turned(np.column_stack([ga.ravel(), gb.ravel()])) - corner) / step
    there = map_coordinates(mask.astype(float), at.T, order=1, mode="constant") > 0.45
    rings = _rings(there.reshape(ga.shape))
    if not rings:
        return None, []
    rings = [_straight(r, 2.2) for r in rings]
    areas = [_area(_corners(r)) if len(r) >= 4 else 0.0 for r in rings]
    outer = int(np.argmax(areas))
    if areas[outer] <= 0:
        return None, []
    first = np.array([a[0], b[0]]) - 0.5 * step
    grown = foot - 0.5 * step
    ring = _round(turned(first + _corners(_moved(rings[outer] * step, grown))), xy, step, foot)
    holes = [
        _round(turned(first + _corners(_moved(r * step, grown))), xy, step, foot)
        for k, r in enumerate(rings)
        if k != outer and areas[k] < -20.0 and min(_sides(r)) > 3.0
    ]
    return ring, holes


def _round(ring, xy, step: float, foot: float) -> np.ndarray:
    """An outline with square corners moved out where high points ``xy`` of the bed would
    stand less than ``foot`` inside a wall, or outside it."""
    ring = np.array(ring, float)
    for k in range(len(ring)):
        n = (k + 1) % len(ring)
        p, q = ring[k], ring[n]
        long = float(np.hypot(*(q - p)))
        if long < 1e-6:
            continue
        way = (q - p) / long
        out = np.array([way[1], -way[0]])
        along, over = (xy - p) @ way, (xy - p) @ out
        near = (along > -0.5 * step) & (along < long + 0.5 * step) & (np.abs(over) < 2.5 * step)
        if near.any():
            by = min(float(over[near].max()) + foot, 1.6 * step)
            if by > 0:
                ring[[k, n]] += by * out
    return ring


def _least_rectangle(xy) -> tuple[float, tuple[float, float, float, float]]:
    """(its angle, how far it reaches along it and across) of the least rectangle round
    points."""
    from scipy.spatial import ConvexHull, QhullError

    try:
        ring = xy[ConvexHull(xy).vertices]
    except (QhullError, ValueError):
        ring = xy
    ways = np.roll(ring, -1, 0) - ring
    angles = np.unique(np.round(np.mod(np.arctan2(ways[:, 1], ways[:, 0]), 0.5 * np.pi), 4))
    best = None
    for angle in np.append(angles, 0.0):
        c, s = math.cos(angle), math.sin(angle)
        a, b = ring @ (c, s), ring @ (-s, c)
        size = (np.ptp(a) + 1e-9) * (np.ptp(b) + 1e-9) * (1.0 if angle else 0.97)
        if best is None or size < best[0]:
            best = size, float(angle), (a.min(), a.max(), b.min(), b.max())
    return best[1], tuple(float(v) for v in best[2])


# A ring with square corners is kept as one number per side: the sides lie in turn along x
# (their y) and along y (their x); a corner is where two that follow meet.
def _rings(mask) -> list[np.ndarray]:
    """The rings round the squares of a mask (n, m), counter-clockwise round what is there,
    clockwise round holes in it."""
    m = np.pad(np.asarray(mask, bool), 1)
    follow: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for (di, dj), (p, q) in {
        (0, -1): ((0, 0), (1, 0)),
        (1, 0): ((1, 0), (1, 1)),
        (0, 1): ((1, 1), (0, 1)),
        (-1, 0): ((0, 1), (0, 0)),
    }.items():
        edge = m & ~np.roll(m, (-di, -dj), (0, 1))
        for i, j in np.argwhere(edge) - 1:
            follow.setdefault((i + p[0], j + p[1]), []).append((i + q[0], j + q[1]))
    rings = []
    while follow:
        start = at = next(iter(follow))
        before = None
        corners = []
        while True:
            ways = follow[at]
            if len(ways) > 1 and before is not None:  # two squares meet at a corner: turn left
                d = (at[0] - before[0], at[1] - before[1])
                ways.sort(key=lambda w: d[0] * (w[1] - at[1]) - d[1] * (w[0] - at[0]))
            to = ways.pop()
            if not ways:
                del follow[at]
            corners.append(at)
            before, at = at, to
            if at == start:
                break
        c = np.array(corners)
        d = np.roll(c, -1, 0) - c
        turn = (d != np.roll(d, 1, 0)).any(axis=1)
        c, d = c[turn], d[turn]
        if d[0, 0] == 0:  # (the first side lies along x)
            c, d = np.roll(c, -1, 0), np.roll(d, -1, 0)
        rings.append(np.where(d[:, 0] != 0, c[:, 1], c[:, 0]).astype(float))
    return rings


def _sides(ring: np.ndarray) -> np.ndarray:
    """How long each side is."""
    return np.abs(np.roll(ring, -1) - np.roll(ring, 1))


def _corners(ring: np.ndarray) -> np.ndarray:
    """(n, 2): where each side begins."""
    k = np.arange(len(ring))
    before = np.roll(ring, 1)
    return np.column_stack([np.where(k % 2 == 0, before, ring), np.where(k % 2 == 0, ring, before)])


def _straight(ring: np.ndarray, least: float) -> np.ndarray:
    """Without the steps shorter than ``least``: the two sides beside one become one."""
    ring = np.asarray(ring, float)
    while len(ring) > 4:
        sides = _sides(ring)
        k = int(np.argmin(sides))
        if sides[k] >= least:
            break
        ring = np.roll(ring, 2 * ((2 - k) // 2) if k % 2 == 0 else 2 * ((3 - k) // 2))
        k = 2 if k % 2 == 0 else 3
        long = _signed(ring)
        a, b = long[k - 1], long[(k + 1) % len(ring)]
        before, after = ring[k - 1], ring[(k + 1) % len(ring)]
        if a * b >= 0:  # a step: in between, as they are long
            now = (abs(a) * before + abs(b) * after) / max(abs(a) + abs(b), 1e-9)
        else:  # a bump or a notch: the longer one goes on
            now = before if abs(a) > abs(b) else after
        ring[k - 1] = now
        ring = np.delete(ring, [k, k + 1])
    return ring


def _signed(ring: np.ndarray) -> np.ndarray:
    return np.roll(ring, -1) - np.roll(ring, 1)


def _moved(ring: np.ndarray, out: float) -> np.ndarray:
    """All sides moved outwards (to the right of the way round)."""
    k = np.arange(len(ring))
    # along +x the outside is at -y, along +y at +x
    return ring + out * np.sign(_signed(ring)) * np.where(k % 2 == 0, -1.0, 1.0)


# ======================================================================== drawing them
#: a floor's height [m] in houses, in blocks
_FLOOR = {"house": 2.75, "block": 3.15}
#: what the renderer's windows are like: plain in frames, brick with lintels, shops below
STYLES = {"plaster": 0, "brick": 1, "shops": 2, "hall": 3}
#: walls: plaster (warm and cool), brick
_PLASTER = ((0.60, 0.56, 0.47), (0.62, 0.60, 0.56), (0.52, 0.41, 0.27), (0.56, 0.36, 0.25),
            (0.47, 0.50, 0.50), (0.60, 0.49, 0.36), (0.42, 0.47, 0.41))  # fmt: skip
_BRICK = ((0.29, 0.115, 0.075), (0.33, 0.155, 0.10), (0.24, 0.10, 0.075))
_TILES = ((0.30, 0.105, 0.060), (0.26, 0.095, 0.065), (0.085, 0.085, 0.095), (0.17, 0.075, 0.055))


def packed(along, over, long: float, high: float, floors: int, style: int, door: bool):
    """What a wall's corner tells the renderer (``rest``): how far ``along`` the wall and
    ``over`` its floor it is [m]; how long and high the wall is, its floors, its kind and
    whether it has the door."""
    kind = 1000.0 * (style + 4 * bool(door)) + round(min(long, 990.0), 2)
    size = -(1.0 + 256.0 * floors + round(min(high, 250.0), 2))
    along, over = np.broadcast_arrays(np.asarray(along, float), np.asarray(over, float))
    return np.stack([along, over, np.full(along.shape, kind), np.full(along.shape, size)], -1)


def dressed(found: list[Building], level: float = 0.0, stretched: float = 1.0, seed: int = 9):
    """The buildings as :class:`~lagoonviz.core.scenery.Solids`; heights drawn ``stretched``
    times about the ``level``."""
    b = Builder(seed)
    for house in found:
        _dress(b, house, level, stretched)
    return b.solids()


def _dress(b: Builder, house: Building, level: float, stretched: float) -> None:
    ring = np.asarray(house.outline, float)
    # (each one its own way, wherever it is in the list)
    key = np.floor(np.abs(ring.mean(axis=0)) * 4.0).astype(np.int64)
    r = np.random.default_rng([int(key[0]), int(key[1]), 77])
    high, area = house.height, house.area
    sides = np.linalg.norm(np.roll(ring, -1, 0) - ring, axis=1)
    square = len(ring) == 4 and not house.holes
    wide = float(min(sides[0], sides[1])) if square else 0.5 * area / max(sides.max(), 1e-9)
    hall = not house.holes and ((area > 900 and high < 9.5) or (area > 420 and high < 5.5))
    parts = [] if square or hall or house.holes or area > 520 or high > 9.5 else _wings(ring)
    small = (square and area < 230 and high < 9.5) or bool(parts)
    # its floors count from the ground on the uphill side
    ground = np.asarray(house.ground, float)
    base = min(float(ground.max()) + 0.12, house.top - min(0.6 * high, 2.3))
    over = house.top - base
    floors = max(int(round(over / _FLOOR["house" if small else "block"])), 1)
    if hall:
        style, wall = "hall", np.array((0.45, 0.45, 0.44)) * r.uniform(0.7, 1.15)
        floors = max(int(round(over / 6.0)), 1)
    elif r.random() < (0.30 if small else 0.38):
        style, wall = "brick", np.array(_BRICK[r.integers(len(_BRICK))]) * r.uniform(0.85, 1.15)
    else:
        style = "shops" if not small and floors > 1 and r.random() < 0.55 else "plaster"
        wall = np.array(_PLASTER[r.integers(len(_PLASTER))]) * r.uniform(0.85, 1.08)

    def z(h):
        return level + (np.asarray(h, float) - level) * stretched

    eaves = float(z(house.top)) + 0.06
    pitched = bool(parts) or (
        square and not hall and (wide < 17.0 or (wide < 25.0 and r.random() < 0.55))
    )
    parapet = 0.0 if pitched else 0.3 if hall else 0.75
    # the door: on a long side where the ground is level with its floor
    after = np.roll(ground, -1)
    uneven = np.abs(after - ground) + 2.0 * (ground.max() - np.maximum(ground, after))
    entrance = int(
        np.argmax(np.minimum(sides, 15.0) - 8.0 * uneven + r.uniform(0, 2.0, len(sides)))
    )
    for k, hole in [(None, ring), *enumerate(house.holes)]:
        lands = ground if k is None else np.full(len(hole), np.median(ground))
        _walls(b, hole, z(lands), float(z(base)), eaves, parapet, floors, STYLES[style], wall,
               entrance if k is None else -1)  # fmt: skip
    if pitched:
        steep = r.uniform(0.62, 0.85) if wide < 11.0 else r.uniform(0.40, 0.56)
        tiles = np.array(_TILES[r.integers(len(_TILES))]) * r.uniform(0.8, 1.15)
        if parts:
            _over_wings(b, parts, eaves, steep, wall, tiles, r)
        else:
            _pitched(b, ring, eaves, steep, wall, tiles, r, hipped=not small and r.random() < 0.6)
    else:
        _flat(b, house, eaves, parapet, wall, r, hall)
    if r.random() < 0.6:  # a lamp by the door
        a, e = ring[entrance], ring[(entrance + 1) % len(ring)]
        d = (e - a) / max(np.hypot(*(e - a)), 1e-9)
        at = 0.5 * (a + e) + 0.35 * np.array([d[1], -d[0]]) + 1.3 * d
        b.lamp((*at, float(z(base)) + 2.6), SODIUM, 3.0, 9.0)


def _walls(b, ring, ground, base, eaves, parapet, floors: int, style: int, wall, entrance) -> None:
    """The walls round a building or a courtyard, up to the top of the ``parapet``. Its floors
    are level all round it, from ``base`` upwards; down a slope there are more under them."""
    each = max(eaves - base, 0.5) / floors
    ends = np.roll(ring, -1, 0)
    for k, (p, q) in enumerate(zip(ring, ends, strict=True)):
        long = float(np.hypot(*(q - p)))
        if long < 0.05:
            continue
        lands = ground[k], ground[(k + 1) % len(ring)]
        more = max(int((base - max(lands)) / each + 0.12), 0)
        floor = base - more * each
        low = float(min(lands)) - 1.6
        high = eaves + parapet
        corners = [(*p, low), (*q, low), (*q, high), (*p, high)]
        along = np.array([0.0, long, long, 0.0])
        over = np.array([low, low, high, high]) - floor
        rest = packed(along, over, long, eaves - floor, floors + more, style, k == entrance)
        pick = [0, 1, 2, 0, 2, 3]
        b.add([corners[i] for i in pick], wall, "facade", rest=rest[pick])


def _wings(ring) -> list[tuple[np.ndarray, bool]]:
    """An outline with square corners as rectangles (their first side the ridge's way): the
    largest one, then its wings, each reaching into what it stands at; [] where it is none, or
    too much of a thing."""
    ring = np.asarray(ring, float)
    d = np.roll(ring, -1, 0) - ring
    long = np.linalg.norm(d, axis=1)
    if not 4 < len(ring) <= 12 or long.min() < 0.3:
        return []
    d /= long[:, None]
    if np.abs((d * np.roll(d, -1, 0)).sum(axis=1)).max() > 0.02:
        return []
    x = d[int(np.argmax(long))]
    turn = np.array([x, [-x[1], x[0]]])
    ab = ring @ turn.T
    lines = []
    for k in (0, 1):
        v = np.sort(ab[:, k])
        lines.append(v[np.append(True, np.diff(v) > 0.05)])
    us, vs = lines
    mu, mv = (0.5 * (w[1:] + w[:-1]) for w in lines)
    inside = np.zeros((len(mu), len(mv)), bool)
    for (a0, b0), (a1, b1) in zip(ab, np.roll(ab, -1, 0), strict=True):
        if abs(b1 - b0) > 0.05:  # (a side across: what lies on one side of it)
            across = (mv > min(b0, b1)) & (mv < max(b0, b1))
            inside ^= (mu < 0.5 * (a0 + a1))[:, None] & across[None]
    parts: list[tuple[float, float, float, float]] = []
    out = []
    left = inside.copy()
    while left.any() and len(parts) < 6:
        best = None
        for i, j in np.argwhere(left):
            for p in range(i + 1, len(mu) + 1):
                for q in range(j + 1, len(mv) + 1):
                    if not left[i:p, j:q].all():
                        break
                    size = (us[p] - us[i]) * (vs[q] - vs[j])
                    if best is None or size > best[0] + 1e-6:
                        best = size, (i, p, j, q)
        i, p, j, q = best[1]
        left[i:p, j:q] = False
        a0, a1, b0, b1 = us[i], us[p], vs[j], vs[q]
        over = a1 - a0 >= b1 - b0
        for c0, c1, e0, e1 in parts:  # the one it stands at: its ridge goes in there
            beside = min(b1, e1) - max(b0, e0) > 0.3
            if beside and (abs(a0 - c1) < 0.05 or abs(a1 - c0) < 0.05):
                by = 0.5 * (c1 - c0)
                a0, a1, over = (a0 - by, a1, True) if abs(a0 - c1) < 0.05 else (a0, a1 + by, True)
                break
            before = min(a1, c1) - max(a0, c0) > 0.3
            if before and (abs(b0 - e1) < 0.05 or abs(b1 - e0) < 0.05):
                by = 0.5 * (e1 - e0)
                b0, b1, over = (b0 - by, b1, False) if abs(b0 - e1) < 0.05 else (b0, b1 + by, False)
                break
        parts.append((us[i], us[p], vs[j], vs[q]))
        c = np.array([(a0, b0), (a1, b0), (a1, b1), (a0, b1)]) @ turn
        out.append((c if over else np.roll(c, -1, 0), len(parts) == 1))
    return out


def _over_wings(b, parts, eaves: float, steep: float, wall, tiles, r) -> None:
    """Roofs over an outline of rectangles (:func:`_wings`), none higher than the first."""
    highest = None
    for ring, main in parts:
        wide = float(np.hypot(*(ring[2] - ring[1])))
        rise = 0.5 * steep * wide
        if highest is None:
            highest = rise
        least = min(steep, (highest - 0.12) / (0.5 * wide)) if not main else steep
        _pitched(b, ring, eaves, max(least, 0.08), wall, tiles, r, False, main, True)


def _pitched(
    b, ring, eaves: float, steep: float, wall, tiles, r, hipped: bool, stacks=True, as_is=False
) -> None:
    """A roof over a rectangle, its ridge along the longer side (``as_is``: the first one),
    standing over the walls; ``stacks``: with chimneys."""
    ring = np.asarray(ring, float)
    if not as_is and np.hypot(*(ring[1] - ring[0])) < np.hypot(*(ring[2] - ring[1])):
        ring = np.roll(ring, -1, 0)
    x, y = ring[1] - ring[0], ring[3] - ring[0]
    long, wide = float(np.hypot(*x)), float(np.hypot(*y))
    x, y = x / long, y / wide
    o, thick = 0.5, 0.18
    top = eaves + steep * 0.5 * wide
    down = o * steep

    def at(u, v, h) -> tuple[float, float, float]:
        return (*(ring[0] + u * x + v * y), h)

    back = min(0.5 * wide, 0.42 * long) if hipped else -o
    ridge = [at(back, 0.5 * wide, top), at(long - back, 0.5 * wide, top)]
    low = eaves - down
    c = [at(-o, -o, low), at(long + o, -o, low), at(long + o, wide + o, low), at(-o, wide + o, low)]

    def raise_(p, by=thick):
        return (p[0], p[1], p[2] + by)

    trim = np.array((0.50, 0.49, 0.46))
    faces = [(c[0], c[1], ridge[1], ridge[0]), (c[2], c[3], ridge[0], ridge[1])]
    for face in faces:
        b.quad(*[raise_(p) for p in face], tiles, "roof")
        b.quad(*face[::-1], trim * 0.55)
        b.quad(face[0], face[1], raise_(face[1]), raise_(face[0]), trim)
    if hipped:
        for p, q, t in ((c[1], c[2], ridge[1]), (c[3], c[0], ridge[0])):
            b.add([raise_(p), raise_(q), raise_(t)], tiles, "roof")
            b.add([q, p, t], trim * 0.55)
            b.quad(p, q, raise_(q), raise_(p), trim)
    else:
        for u, turned in ((0.0, False), (long, True)):  # the gables
            p = [at(u, 0.0, eaves), at(u, wide, eaves), at(u, 0.5 * wide, top)]
            b.add(p if turned else p[::-1], wall * 0.98)
        for face in faces:
            for p, q in ((face[1], face[2]), (face[3], face[0])):
                b.quad(p, q, raise_(q), raise_(p), trim)
    for _ in range(stacks * (1 + (long > 14.0) * int(r.integers(0, 3)))):
        u = r.uniform(back + 0.6, max(long - back - 0.6, back + 0.7))
        v = 0.5 * wide + r.choice((-1, 1)) * r.uniform(0.3, 0.16 * wide + 0.3)
        foot = top - steep * abs(v - 0.5 * wide)
        s = 0.38
        p = np.array([ring[0] + (u + i * s) * x + (v + j * s) * y
                      for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))])  # fmt: skip
        _shaft(b, p, foot - 0.5, top + r.uniform(0.6, 1.1), (0.23, 0.12, 0.085), "stone")


def _shaft(b, ring, low: float, high: float, colour, detail: str, lid: str | None = None) -> None:
    """An upright block over a ring of four corners."""
    ends = np.roll(ring, -1, 0)
    for p, q in zip(ring, ends, strict=True):
        b.quad((*p, low), (*q, low), (*q, high), (*p, high), colour, detail)
    b.quad(*[(*p, high) for p in ring], colour, lid or detail)


def _flat(b, house: Building, eaves: float, high: float, wall, r, hall: bool) -> None:
    """A level roof behind a parapet, with what stands on such a roof."""
    from lagoonviz.core.surroundings import triangulated

    ring = _joined(house.outline, house.holes)
    grey = np.array((0.21, 0.205, 0.195)) * r.uniform(0.7, 1.35)
    b.add(np.column_stack([ring, np.full(len(ring), eaves)])[triangulated(ring)], grey, "gravel")
    thick = 0.28
    cap = np.array((0.42, 0.41, 0.39))
    for one in (house.outline, *house.holes):
        inner = _inset(one, thick)
        for k in range(len(one)):
            p, q = one[k], one[(k + 1) % len(one)]
            s, t = inner[k], inner[(k + 1) % len(one)]
            b.quad((*t, eaves), (*s, eaves), (*s, eaves + high), (*t, eaves + high), wall * 0.8)
            b.quad((*p, eaves + high), (*q, eaves + high), (*t, eaves + high),
                   (*s, eaves + high), cap)  # fmt: skip
    if len(house.outline) != 4 or house.holes:
        return
    a, x, y = house.outline[0], *(house.outline[[1, 3]] - house.outline[0])
    long, wide = np.hypot(*x), np.hypot(*y)
    if min(long, wide) < 9.0:
        return
    x, y = x / long, y / wide
    # the lift's head, some machines, skylights
    for size, up, colour in [((3.4, 2.8), 2.5, wall * 0.9)] * (not hall) + [
        ((1.6, 1.2), 1.1, (0.40, 0.41, 0.42))
    ] * int(r.integers(1, 5)):
        u = r.uniform(2.0, max(long - 2.0 - size[0], 2.1))
        v = r.uniform(2.0, max(wide - 2.0 - size[1], 2.1))
        p = np.array([a + (u + i * size[0]) * x + (v + j * size[1]) * y
                      for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))])  # fmt: skip
        _shaft(b, p, eaves - 0.05, eaves + up, colour, "paint", "gravel" if up > 2 else None)


def _inset(ring: np.ndarray, by: float) -> np.ndarray:
    """The corners of a ring moved inwards (to the left of the way round), its corners square."""
    ring = np.asarray(ring, float)
    d = np.roll(ring, -1, 0) - ring
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    n = np.column_stack([-d[:, 1], d[:, 0]])
    return ring + by * (n + np.roll(n, 1, 0))


def _joined(ring: np.ndarray, holes) -> np.ndarray:
    """An outline with its courtyards as one ring: cut open to each of them."""
    ring = np.asarray(ring, float)
    for hole in sorted(holes, key=lambda h: -h[:, 0].max()):
        away = np.linalg.norm(ring[:, None] - hole[None], axis=2)
        i, j = np.unravel_index(int(np.argmin(away)), away.shape)
        ring = np.concatenate([ring[: i + 1], np.roll(hole, -j, 0), hole[j : j + 1], ring[i:]])
    return ring
