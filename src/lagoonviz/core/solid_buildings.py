# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The buildings of a run that are solids and not part of its bed (:mod:`lagoonviz.core.buildings`
finds those): blocks with upright walls and a level top that stand on the land, as a town is put
into NHFLOW or CFD with one STL.

Such solids are often cut out of the grid's cells, so an outline goes in steps where a house
stands turned: it is drawn straight, as large as before. And often they are columns through the
whole domain, only made to be higher than the water: then the height says nothing, and the house
gets one or two floors by how large it is. NumPy and SciPy only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lagoonviz.core import buildings
from lagoonviz.core.buildings import Building

#: squares to judge footprints on [m], at most so many one way
SQUARE, MOST = 0.5, 4000
#: more triangles facing up than this are no town
MOST_FACES = 60000
#: in a town a solid as small as this [m2] is a shed
SHED = 4.0
#: columns: so high [m], and so many times as high as wide
COLUMN, SLENDER = 20.0, 2.6
#: where an outline is no closer to the footprint than this it stays the solid it is
ALIKE = 0.80


@dataclass
class Block:
    """The triangles of a solid that a house is drawn for."""

    triangles: np.ndarray
    cargo: np.ndarray


def find(points, triangles, bed, level: float, seed: int = 5):
    """(buildings, their triangles as one :class:`Block` each) among solids (``points``,
    ``triangles``) that stand on a ``bed`` (its points, heights as they are); ``level``: of the
    still water."""
    from scipy.ndimage import distance_transform_edt, find_objects, label
    from scipy.spatial import cKDTree

    p = np.asarray(points, float)
    t = np.asarray(triangles).reshape(-1, 3)
    land = np.asarray(bed, float)
    land = land[np.isfinite(land).all(axis=1)]
    if not len(t) or len(land) < 30 or not np.isfinite(p[t]).all():
        return [], []
    corners = p[t]
    n = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    size = 0.5 * np.linalg.norm(n, axis=1)
    up = np.abs(n[:, 2]) / np.maximum(2.0 * size, 1e-12)
    caps = (up > 0.98) & (size > 1e-9)
    if not caps.any() or caps.sum() > MOST_FACES:
        return [], []
    low, step, shape = _squares(corners[caps][..., :2])
    if shape is None:
        return [], []
    top, foot = _seen_from_above(corners[caps], low, step, shape)
    there = np.isfinite(top)
    parts, count = label(there)
    if not count:
        return [], []
    # which part each triangle is of: by the square its middle is on or beside
    beside = distance_transform_edt(~there, return_distances=False, return_indices=True)
    ij = np.floor((corners.mean(axis=1)[:, :2] - low) / step).astype(int)
    out = ((ij < -1) | (ij > np.array(shape))).any(axis=1)
    ij = np.clip(ij, 0, np.array(shape) - 1)
    number = parts[tuple(beside[:, ij[:, 0], ij[:, 1]])]
    number[out] = 0
    slanted = np.bincount(number, size * ((up > 0.05) & (up <= 0.98)), count + 1)
    whole = np.maximum(np.bincount(number, size, count + 1), 1e-9)
    near = cKDTree(land[:, :2])

    def ground(xy) -> np.ndarray:
        return land[near.query(xy)[1], 2]

    found, blocks, sheds = [], [], []
    order = np.argsort(number, kind="stable")
    begins = np.searchsorted(number[order], np.arange(count + 2))
    for k, box in enumerate(find_objects(parts), 1):
        if slanted[k] > 0.05 * whole[k]:
            continue
        window = tuple(
            slice(max(s.start - 2, 0), min(s.stop + 2, m)) for s, m in zip(box, shape, strict=True)
        )
        mask = parts[window] == k
        corner = low + step * (np.array([s.start for s in window]) + 0.5)
        ring, holes = _footprint(mask, corner, step)
        if ring is None:
            continue
        sides = np.linalg.norm(np.roll(ring, -1, 0) - ring, axis=1)
        area = abs(buildings._area(ring))
        wide = 2.0 * step * float(distance_transform_edt(np.pad(mask, 1)).max())
        if area < SHED or wide < 1.4 or wide > buildings.LARGEST:
            continue
        shed = area < buildings.LEAST_AREA or wide < buildings.THINNEST
        if len(ring) == 4 and sides.max() > 14.0 * max(sides.min(), 1e-9):  # a wall
            continue
        foots = ground(ring)
        base = float(np.median(foots))
        roof = float(np.median(top[window][mask]))
        if base < level - buildings.IN_WATER:  # a pier, a caisson
            continue
        if roof - base < 0.8 * buildings.WALL or float(np.median(foot[window][mask])) > base + 1.0:
            continue  # (a deck: it does not stand on the ground)
        found.append(Building(ring, foots, roof, holes, part=k))
        blocks.append(Block(order[begins[k] : begins[k + 1]], np.zeros(0, int)))
        sheds.append(shed)
    if sheds.count(False) < 3:  # (a small block alone is a post; in a town it is a shed)
        found, blocks = (
            [v for v, s in zip(w, sheds, strict=True) if not s] for w in (found, blocks)
        )
    _heights(found, seed)
    return found, blocks


def _squares(xy) -> tuple[np.ndarray, float, tuple[int, int] | None]:
    """(the first corner, the size, how many) of squares over the footprints: the grid's own
    cells where the solids are cut out of these."""
    flat = xy.reshape(-1, 2)
    low, high = flat.min(axis=0), flat.max(axis=0)
    step = None
    if len(flat) > 60:
        apart = [np.diff(np.unique(np.round(flat[:, k], 3))) for k in (0, 1)]
        apart = np.concatenate(apart)
        apart = apart[apart > 0.02]
        if len(apart) and apart.min() > 0.4:
            q = float(np.median(apart[apart < 1.2 * apart.min()]))
            steps = (flat - low) / q
            if np.abs(steps - np.round(steps)).max() < 0.05:
                step = q
    if step is None:
        step = max(SQUARE, float((high - low).max()) / MOST)
    if step > 6.0:
        return low, step, None
    shape = tuple(np.maximum(np.ceil((high - low) / step - 0.02).astype(int), 1))
    return low, step, shape if max(shape) <= MOST + 1 else None


def _seen_from_above(corners, low, step: float, shape) -> tuple[np.ndarray, np.ndarray]:
    """(highest, lowest) level face over the middle of each square; -inf, inf: none."""
    top, foot = np.full(shape, -np.inf), np.full(shape, np.inf)
    at = (corners[..., :2] - low) / step - 0.5  # (in squares, from the first one's middle)
    begin = np.maximum(np.ceil(at.min(axis=1) - 1e-6).astype(int), 0)
    end = np.minimum(np.floor(at.max(axis=1) + 1e-6).astype(int), np.array(shape) - 1)
    z = corners[..., 2].mean(axis=1)
    for a, (i0, j0), (i1, j1), high in zip(at, begin, end, z, strict=True):
        if i1 < i0 or j1 < j0:
            continue
        x, y = np.arange(i0, i1 + 1)[:, None], np.arange(j0, j1 + 1)[None]
        turn = (a[1, 0] - a[0, 0]) * (a[2, 1] - a[0, 1]) - (a[1, 1] - a[0, 1]) * (a[2, 0] - a[0, 0])
        inside = np.ones((i1 - i0 + 1, j1 - j0 + 1), bool)
        for p, q in ((0, 1), (1, 2), (2, 0)):
            d = (a[q, 0] - a[p, 0]) * (y - a[p, 1]) - (a[q, 1] - a[p, 1]) * (x - a[p, 0])
            inside &= d * np.sign(turn) >= -1e-6
        part = np.s_[i0 : i1 + 1, j0 : j1 + 1]
        top[part] = np.where(inside, np.maximum(top[part], high), top[part])
        foot[part] = np.where(inside, np.minimum(foot[part], high), foot[part])
    return top, foot


def _footprint(mask, corner, step: float):
    """(outline, courtyards) of the squares of a solid, as large as these: a rectangle where
    that is what they are, else square corners turned as it lies, else the squares themselves;
    (None, []) for something round."""
    fine = 3 if mask.size < 900 else 1
    there = np.kron(mask, np.ones((fine, fine), bool))
    i, j = np.indices(there.shape).reshape(2, -1)
    xy = corner - 0.5 * step + step / fine * (np.column_stack([i, j]) + 0.5)
    area = float(mask.sum()) * step**2

    def alike(ring, holes) -> float:
        drawn = _within(ring, xy)
        for hole in holes:
            drawn &= ~_within(hole, xy)
        drawn = drawn.reshape(there.shape)
        return float((drawn & there).sum() / max((drawn | there).sum(), 1))

    if mask.sum() > 40:
        middle = xy[there.ravel()].mean(axis=0)
        disc = (np.hypot(*(xy - middle).T) < np.sqrt(area / np.pi)).reshape(there.shape)
        if (disc & there).sum() > 0.92 * (disc | there).sum():  # a tank, a pile
            return None, []
    angle, _ = buildings._least_rectangle(corner + step * np.argwhere(mask))
    ring = _as_large(_rectangle(mask, corner, step, angle), [], area)
    if alike(ring, []) > ALIKE:
        return ring, []
    best = alike(ring, []) - 0.05, ring, []
    for turn in (angle, 0.0, *np.radians(np.arange(10.0, 90.0, 10.0))):
        ring, holes = _turned(mask, corner, step, turn)
        if ring is None:
            continue
        ring = _as_large(ring, holes, area)
        # (a corner has to be worth it)
        good = alike(ring, holes) - 0.012 * len(ring) + 0.02 * (turn == angle)
        if good > best[0]:
            best = good, ring, holes
        if good + 0.012 * len(ring) > 0.94:
            break
    # (of a few coarse squares it can not be told so well)
    enough = ALIKE if step < 1.0 else ALIKE - (0.10 if mask.sum() > 16 else 0.22)
    if best[0] + 0.012 * len(best[1]) > enough:
        return best[1], best[2]
    first = corner - 0.5 * step
    rings = [first + step * buildings._corners(r) for r in buildings._rings(mask)]
    areas = [buildings._area(r) for r in rings]
    outer = int(np.argmax(areas))
    return rings[outer], [r for k, r in enumerate(rings) if k != outer and areas[k] < -20.0]


def _rectangle(mask, corner, step: float, angle: float) -> np.ndarray:
    way = np.array([np.cos(angle), np.sin(angle)])
    side = np.array([-way[1], way[0]])
    xy = corner + step * np.argwhere(mask)
    half = 0.5 * step * np.abs(way).sum()
    (a0, b0), (a1, b1) = (f(np.column_stack([xy @ way, xy @ side]), 0) for f in (np.min, np.max))
    a0, a1, b0, b1 = a0 - half, a1 + half, b0 - half, b1 + half
    return np.array([(a0, b0), (a1, b0), (a1, b1), (a0, b1)]) @ np.array([way, side])


def _as_large(ring, holes, area: float) -> np.ndarray:
    """An outline moved in (or out) until it is as large as the squares it is for: steps along
    a turned wall become one through their middle."""
    yards = sum(abs(buildings._area(h)) for h in holes)
    for _ in range(4):
        sides = np.linalg.norm(np.roll(ring, -1, 0) - ring, axis=1)
        by = (abs(buildings._area(ring)) - yards - area) / max(sides.sum(), 1e-9)
        ring = buildings._inset(ring, float(np.clip(by, -0.3 * sides.min(), 0.3 * sides.min())))
    return ring


def _turned(mask, corner, step: float, angle: float):
    """(outline, courtyards) with square corners along an ``angle``."""
    from scipy.ndimage import map_coordinates

    way = np.array([np.cos(angle), np.sin(angle)])
    turn = np.array([way, [-way[1], way[0]]])
    ab = (corner + step * np.argwhere(mask)) @ turn.T
    each = 0.5 * step
    first = ab.min(axis=0) - 2.0 * step
    n = np.ceil((ab.max(axis=0) + 2.0 * step - first) / each).astype(int) + 1
    i, j = np.indices(tuple(n)).reshape(2, -1)
    at = ((first + each * np.column_stack([i, j])) @ turn - corner) / step
    there = map_coordinates(mask.astype(float), at.T, order=1, mode="constant") > 0.5
    rings = [
        buildings._straight(r, max(2.6 * (angle != 0.0), 1.0 / each) if step > 1 else 2.2)
        for r in buildings._rings(there.reshape(tuple(n)))
    ]
    rings = [(first - 0.5 * each + each * buildings._corners(r)) @ turn for r in rings]
    areas = [buildings._area(r) if len(r) >= 4 else 0.0 for r in rings]
    if not rings or max(areas) <= 0:
        return None, []
    outer = int(np.argmax(areas))
    return rings[outer], [r for k, r in enumerate(rings) if k != outer and areas[k] < -20.0]


def _within(ring, xy) -> np.ndarray:
    """Which places lie in an outline."""
    inside = np.zeros(len(xy), bool)
    for (x0, y0), (x1, y1) in zip(ring, np.roll(ring, -1, 0), strict=True):
        if y0 == y1:
            continue
        crosses = (y0 > xy[:, 1]) != (y1 > xy[:, 1])
        inside ^= crosses & (xy[:, 0] < (x1 - x0) * (xy[:, 1] - y0) / (y1 - y0) + x0)
    return inside


def within(found, xy, beside: float = 0.0) -> np.ndarray:
    """Which places (n, 2) lie in buildings, or as near to their walls as ``beside``."""
    xy = np.asarray(xy, float)[:, :2]
    out = np.zeros(len(xy), bool)
    for house in found:
        ring = buildings._inset(house.outline, -beside) if beside else house.outline
        near = np.flatnonzero(((xy > ring.min(0)) & (xy < ring.max(0))).all(axis=1) & ~out)
        if len(near):
            out[near] = _within(ring, xy[near])
    return out


def others(found: list[Building], known) -> list[Building]:
    """Those of ``found`` that are not among ``known`` ones: none stands where they are."""
    if not found or not known:
        return list(found)
    middles = np.array([b.outline.mean(axis=0) for b in found])
    return [b for b, there in zip(found, within(known, middles), strict=True) if not there]


def places(found, apart: float = 2.0) -> np.ndarray:
    """(n, 2) points all over buildings: no tree is planted there."""
    out = [np.zeros((0, 2))]
    for house in found:
        low, high = house.outline.min(0), house.outline.max(0)
        x, y = (np.arange(low[k], high[k] + apart, apart) for k in (0, 1))
        xy = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
        out += [xy[_within(house.outline, xy)], house.outline]
    return np.concatenate(out)


def bare(points, triangles, blocks) -> np.ndarray:
    """The points of what is no house: of the triangles in none of the ``blocks``."""
    t = np.asarray(triangles).reshape(-1, 3)
    rest = np.ones(len(t), bool)
    for block in blocks:
        rest[block.triangles] = False
    return points[np.unique(t[rest])]


def _heights(found: list[Building], seed: int) -> None:
    """Heights by size for columns that go up through the whole domain."""
    if not found:
        return
    high = np.array([b.height for b in found])
    tops = np.array([b.top for b in found])
    feet = np.array([np.median(b.ground) for b in found])
    # one top for all of them whatever they stand on, far up
    level = len(found) > 2 and np.ptp(tops) < 0.05 and np.ptp(feet) > 0.5 and np.median(high) > 15
    for k, house in enumerate(found):
        slender = high[k] > SLENDER * np.sqrt(house.area)
        if not (level or (high[k] > COLUMN and slender)):
            continue
        key = np.floor(np.abs(house.outline.mean(axis=0)) * 4.0).astype(np.int64)
        r = np.random.default_rng([int(key[0]), int(key[1]), seed])
        if house.area < 50:  # a shed, a garage
            floors, each = 1, 2.6
        elif house.area < 420:
            floors, each = (1, 3.0) if r.random() < 0.62 else (2, 2.85)
        else:
            floors, each = (1, 4.6) if r.random() < 0.5 else (2, 3.2)
        house.top = float(np.max(house.ground)) + floors * each + 0.15
