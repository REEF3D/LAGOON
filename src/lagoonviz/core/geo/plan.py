# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A triangle surface seen from above, as a map has it: a raster, or areas.

- :class:`Grid` is a raster's place in a CRS (north up), :class:`Finder` says for each of its
  pixels which triangle lies at the pixel's centre and with which weights. The triangles come
  in pixel coordinates, so the model may be turned against north, and the map's CRS need not
  be the case's.
- :func:`areas` are the outlines of where a value lies between two others, cut exactly through
  the triangles: closed rings, the holes in them told apart (:func:`polygons`).

NumPy only.
"""

from __future__ import annotations

import math
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

#: pixels looked at in one go (memory)
CHUNK = 2_000_000
#: triangles looked at in one go
TRIANGLES = 500_000
WORKERS = min(6, os.cpu_count() or 1)
#: a pixel's centre this far outside a triangle [pixels] still counts: no gaps along edges
_RIM = 1e-6


def _side_by_side(work, count: int):
    """``work(first)`` of each piece of ``count`` triangles, on several threads, handed out in
    their order, no more of them at a time than there are threads."""
    pieces = range(0, count, TRIANGLES)
    if len(pieces) < 2:
        yield from map(work, pieces)
        return
    with ThreadPoolExecutor(WORKERS, thread_name_prefix="lagoon-plan") as pool:
        ahead: deque = deque()
        for first in pieces:
            ahead.append(pool.submit(work, first))
            if len(ahead) > WORKERS:
                yield ahead.popleft().result()
        while ahead:
            yield ahead.popleft().result()


@dataclass(frozen=True)
class Grid:
    """A north-up raster: its upper left corner, the pixels' width and height, how many."""

    crs: str
    west: float
    north: float
    dx: float
    dy: float
    cols: int
    rows: int

    @property
    def transform(self) -> tuple[float, float, float, float, float, float]:
        """The GDAL geotransform."""
        return self.west, self.dx, 0.0, self.north, 0.0, -self.dy

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(west, south, east, north)."""
        return (
            self.west,
            self.north - self.rows * self.dy,
            self.west + self.cols * self.dx,
            self.north,
        )

    def pixels(self, x, y) -> np.ndarray:
        """(n, 2) fractional column and row of points; pixel (0, 0) reaches from 0 to 1."""
        return np.column_stack(
            [
                (np.asarray(x, np.float64) - self.west) / self.dx,
                (self.north - np.asarray(y, np.float64)) / self.dy,
            ]
        )


def grid_over(x, y, crs: str, dx: float, dy: float | None = None, most: int = 0) -> Grid:
    """The raster over points with pixels of ``dx`` by ``dy``, whose edges are whole multiples
    of these (maps made of the same place at other times or of other runs lie on each other).
    ``most``: pixels it may have; it is made coarser to have no more."""
    dy = dx if dy is None else dy
    x0, x1, y0, y1 = (float(v) for v in (np.min(x), np.max(x), np.min(y), np.max(y)))
    if not all(map(math.isfinite, (x0, x1, y0, y1, dx, dy))) or dx <= 0 or dy <= 0:
        raise ValueError("nothing to put on a map")
    if most:
        count = max((x1 - x0) / dx, 1.0) * max((y1 - y0) / dy, 1.0)
        if count > most:
            factor = math.sqrt(count / most) * 1.0005
            dx, dy = dx * factor, dy * factor
    slip = 1e-6
    first, last = math.floor(x0 / dx + slip), math.ceil(x1 / dx - slip)
    low, high = math.floor(y0 / dy + slip), math.ceil(y1 / dy - slip)
    return Grid(crs, first * dx, high * dy, dx, dy, max(last - first, 1), max(high - low, 1))


class Finder:
    """Which triangle is at each pixel's centre: kept while neither the points nor the
    triangles change (a surface that only moves up and down)."""

    def __init__(self, grid: Grid) -> None:
        self.grid = grid
        self.nodes = np.zeros((0, 3), np.int64)
        self.weights = np.zeros((0, 3), np.float32)
        self.at = np.zeros(0, np.int64)
        self._of: tuple | None = None

    def look(self, pixels: np.ndarray, triangles: np.ndarray, height=None) -> None:
        """``pixels``: the points in pixel coordinates; ``height``: of the points, where the
        surface may lie over itself: the highest is seen."""
        if self._of is not None:
            known, before = self._of
            if (triangles is before or np.array_equal(triangles, before)) and np.array_equal(
                pixels, known
            ):
                if height is None:
                    return
        triangles = np.asarray(triangles)
        order = None
        if height is not None and len(triangles):  # the highest last
            up = np.asarray(height, np.float32)
            order = np.argsort(up[triangles].mean(axis=1), kind="stable")
        rows, cols = self.grid.rows, self.grid.cols
        which = np.full(rows * cols, -1, np.int32)

        # (some hundred thousand triangles at a time: a grid of millions would take gigabytes)
        def covered(first: int) -> list[tuple[np.ndarray, np.ndarray]]:
            some = slice(first, first + TRIANGLES)
            mine = np.arange(first, min(first + TRIANGLES, len(triangles)))
            if order is not None:
                mine = order[some]
            corners = pixels[triangles[mine]]
            good = np.isfinite(corners).all(axis=(1, 2)) & (
                np.abs(_twice_area(corners[:, 0], corners[:, 1], corners[:, 2])) > 1e-12
            )
            mine, corners = mine[good], corners[good]
            return [
                (row * cols + col, mine[own]) for own, col, row in _covered(corners, cols, rows)
            ]

        for parts in _side_by_side(covered, len(triangles)):
            for at, owner in parts:
                which[at] = owner  # (the last, the highest, stays)
        self.at = np.flatnonzero(which >= 0)
        self.nodes = np.empty((len(self.at), 3), np.int32)
        self.weights = np.empty((len(self.at), 3), np.float32)
        for k in range(0, len(self.at), CHUNK):
            some = slice(k, k + CHUNK)
            at = self.at[some]
            nodes = self.nodes[some] = triangles[which[at]]
            a, b, c = (pixels[nodes[:, n]] for n in range(3))
            p = np.column_stack([at % cols + 0.5, at // cols + 0.5])
            whole = _twice_area(a, b, c)
            one = np.clip(_twice_area(p, b, c) / whole, 0.0, 1.0)
            two = np.clip(_twice_area(a, p, c) / whole, 0.0, 1.0)
            self.weights[some, 0], self.weights[some, 1] = one, two
            self.weights[some, 2] = np.clip(1.0 - one - two, 0.0, 1.0)
        self._of = (np.array(pixels), triangles)

    def raster(self, values: np.ndarray) -> np.ndarray:
        """A point array as (rows, cols) float32, NaN where there is no surface."""
        out = np.full(self.grid.rows * self.grid.cols, np.nan, np.float32)
        values = np.asarray(values)
        for k in range(0, len(self.at), CHUNK):
            some = slice(k, k + CHUNK)
            corner = values[self.nodes[some]].astype(np.float64)
            out[self.at[some]] = np.einsum("ij,ij->i", corner, self.weights[some])
        return out.reshape(self.grid.rows, self.grid.cols)


def _twice_area(a, b, c) -> np.ndarray:
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])


def _covered(corners: np.ndarray, cols: int, rows: int):
    """The pixels whose centres lie in each triangle: (triangle, column, row) arrays, some
    million at a time, the triangles in their order. Row by row, from edge to edge."""
    if not len(corners):
        return
    y = corners[:, :, 1]
    first = np.ceil(y.min(axis=1) - 0.5 - _RIM).clip(0, rows).astype(np.int64)
    last = np.floor(y.max(axis=1) - 0.5 + _RIM).clip(-1, rows - 1).astype(np.int64)
    count = np.maximum(last - first + 1, 0)
    ends = np.cumsum(count)
    begin = 0
    while begin < len(corners):
        before = ends[begin - 1] if begin else 0
        stop = max(int(np.searchsorted(ends, before + CHUNK, "right")), begin + 1)
        n = count[begin:stop]
        owner = np.repeat(np.arange(begin, stop), n)
        starts = np.repeat(np.cumsum(n) - n, n)
        row = first[owner] + np.arange(len(owner)) - starts
        yield from _spans(corners, owner, row, cols)
        begin = stop


def _spans(corners, owner, row, cols):
    level = row + 0.5
    low, high = np.full(len(row), np.inf), np.full(len(row), -np.inf)
    for k in range(3):
        p, q = corners[owner, k], corners[owner, (k + 1) % 3]
        rise = q[:, 1] - p[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (level - p[:, 1]) / rise
        flat = np.abs(rise) < 1e-12
        on = np.where(flat, np.abs(level - p[:, 1]) <= _RIM, (t >= -_RIM) & (t <= 1 + _RIM))
        t = np.where(flat, 0.0, np.clip(np.nan_to_num(t), 0.0, 1.0))
        x = p[:, 0] + t * (q[:, 0] - p[:, 0])
        far = np.where(flat, q[:, 0], x)
        low = np.where(on, np.minimum(low, np.minimum(x, far)), low)
        high = np.where(on, np.maximum(high, np.maximum(x, far)), high)
    some = np.isfinite(low) & np.isfinite(high)
    owner, row, low, high = owner[some], row[some], low[some], high[some]
    first = np.ceil(low - 0.5 - _RIM).clip(0, cols).astype(np.int64)
    last = np.floor(high - 0.5 + _RIM).clip(-1, cols - 1).astype(np.int64)
    n = np.maximum(last - first + 1, 0)
    ends = np.cumsum(n)
    begin = 0
    while begin < len(n):
        before = ends[begin - 1] if begin else 0
        stop = max(int(np.searchsorted(ends, before + CHUNK, "right")), begin + 1)
        m = n[begin:stop]
        which = np.repeat(np.arange(begin, stop), m)
        col = first[which] + np.arange(len(which)) - np.repeat(np.cumsum(m) - m, m)
        if len(which):
            yield owner[which], col, row[which]
        begin = stop


# ======================================================================== areas
def areas(
    points: np.ndarray, triangles: np.ndarray, values: np.ndarray, low: float, high: float
) -> list[np.ndarray]:
    """Where ``low <= values < high`` on a triangle surface seen from above: closed rings of
    (x, y), the area on their left (outlines counter-clockwise, holes clockwise). The value is
    linear in a triangle, so the edge of the area is cut through it; the surface's own rim is
    an edge too. Triangles with a value missing are left out."""
    points, values = np.asarray(points), np.asarray(values)
    triangles = np.asarray(triangles)
    n = len(points)
    # piece by piece; within one most sides are shared by two of its triangles and go
    parts = list(
        _side_by_side(
            lambda k: _sides(points, triangles[k : k + TRIANGLES], values, low, high),
            len(triangles),
        )
    )
    if not parts:
        return []
    start, stop = _unshared(*(np.concatenate(p) for p in zip(*parts, strict=True)))
    if not len(start):
        return []
    names, inside = np.unique(np.concatenate([start, stop]), return_inverse=True)
    i, j = inside[: len(start)], inside[len(start) :]
    where = np.empty((len(names), 2))
    node = names < n
    where[node] = points[names[node], :2]
    cross = names[~node] - n
    pair = cross // 2
    p, q = pair // n, pair % n
    vp, vq = values[p].astype(np.float64), values[q].astype(np.float64)
    level = np.where(cross % 2 == 0, low, high)
    t = np.clip((level - vp) / (vq - vp), 0.0, 1.0)
    from_, to = points[p, :2].astype(np.float64), points[q, :2].astype(np.float64)
    where[~node] = from_ + t[:, None] * (to - from_)
    return [ring for ring in (_plain(where[r]) for r in _rings(i, j)) if len(ring) >= 3]


def _unshared(start: np.ndarray, stop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The directed sides that have no counterpart the other way round: a side two triangles
    share is no edge of the area."""
    if not len(start):
        return start, stop
    names, inside = np.unique(np.concatenate([start, stop]), return_inverse=True)
    m = len(names)
    i, j = inside[: len(start)], inside[len(start) :]
    own = ~np.isin(i * m + j, j * m + i)
    return start[own], stop[own]


def _sides(points, tri, values, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
    """The sides of the part of each triangle that lies between the values, from point to
    point, anticlockwise, without those two of these triangles share. A point is a corner (its
    number) or where a side crosses a value (its two corners and which value)."""
    none = np.zeros(0, np.int64), np.zeros(0, np.int64)
    n = len(points)
    tri = tri.astype(np.int64)
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
    some = values[tri].astype(np.float64)
    keep = np.isfinite(some).all(axis=1)
    keep &= (some.max(axis=1) >= low) & (some.min(axis=1) < high)
    tri = tri[keep]
    plan = points[tri, :2].astype(np.float64)
    turn = _twice_area(plan[:, 0], plan[:, 1], plan[:, 2])
    tri = np.where((turn < 0)[:, None], tri[:, ::-1], tri)[np.isfinite(turn) & (turn != 0)]
    if not len(tri):
        return none
    a, b = tri, np.roll(tri, -1, axis=1)
    pair = np.minimum(a, b) * n + np.maximum(a, b)
    va, vb = values[a].astype(np.float64), values[b].astype(np.float64)
    # round a triangle: its corners inside, and where its sides cross the two values
    slots = np.full((len(tri), 9), -1, np.int64)
    slots[:, 0::3] = np.where((va >= low) & (va < high), a, -1)
    at_low = np.where((va >= low) != (vb >= low), n + 2 * pair, -1)
    at_high = np.where((va >= high) != (vb >= high), n + 2 * pair + 1, -1)
    rising = vb > va
    slots[:, 1::3] = np.where(rising, at_low, at_high)
    slots[:, 2::3] = np.where(rising, at_high, at_low)
    used = slots >= 0
    count = used.sum(axis=1)
    whole = count >= 3
    slots, used, count = slots[whole], used[whole], count[whole]
    if not len(slots):
        return none
    start = slots[used]
    stop = np.roll(start, -1)
    last = np.cumsum(count) - 1
    stop[last] = start[last - count + 1]
    differ = start != stop
    return _unshared(start[differ], stop[differ])


def _rings(start: np.ndarray, stop: np.ndarray) -> list[np.ndarray]:
    """Directed edges put together to closed rings (each ends where it began)."""
    order = np.argsort(start, kind="stable")
    start, stop = start[order], stop[order]
    first = np.searchsorted(start, start, "left")
    follow = np.searchsorted(start, stop, "left")  # the first edge that leaves its end
    follow = np.where(
        (follow < len(start)) & (start[np.minimum(follow, len(start) - 1)] == stop), follow, -1
    )
    taken = np.zeros(len(start), bool)
    begun = first.copy().tolist()  # the next edge not taken, by a point's first edge
    names, after, done = start.tolist(), follow.tolist(), taken.tolist()
    rings = []
    for k in range(len(names)):
        if done[k]:
            continue
        ring, at = [], k
        while at >= 0 and not done[at]:
            done[at] = True
            ring.append(names[at])
            at = after[at]
            if at < 0:
                break
            head, now = at, begun[at]
            while now < len(names) and names[now] == names[head] and done[now]:
                now += 1
            begun[head] = now
            at = now if now < len(names) and names[now] == names[head] else -1
        if len(ring) >= 3:
            rings.append(np.asarray(ring))
    return rings


def _plain(ring: np.ndarray) -> np.ndarray:
    """A ring without points twice at a place, or on the way between their neighbours."""
    for _ in range(2):
        if len(ring) < 3:
            return ring
        size = float(np.abs(np.ptp(ring, axis=0)).max()) or 1.0
        ring = ring[np.abs(ring - np.roll(ring, 1, axis=0)).max(axis=1) > 1e-9 * size]
        if len(ring) < 3:
            return ring
        back, on = ring - np.roll(ring, 1, axis=0), np.roll(ring, -1, axis=0) - ring
        cross = back[:, 0] * on[:, 1] - back[:, 1] * on[:, 0]
        length = np.hypot(*back.T) * np.hypot(*on.T)
        ring = ring[np.abs(cross) > 1e-6 * length]
    return ring


def ring_area(ring: np.ndarray) -> float:
    """The area in a ring: positive counter-clockwise, negative clockwise (a hole)."""
    x, y = (ring - ring[0]).T
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _inside(point: np.ndarray, ring: np.ndarray) -> bool:
    x, y = point
    a, b = ring, np.roll(ring, -1, axis=0)
    over = (a[:, 1] > y) != (b[:, 1] > y)
    a, b = a[over], b[over]
    at = a[:, 0] + (y - a[:, 1]) / (b[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0])
    return bool(np.count_nonzero(at > x) % 2)


def polygons(rings: list[np.ndarray]) -> list[list[np.ndarray]]:
    """Rings sorted into polygons: an outline and the holes in it, the largest first."""
    sized = [(ring_area(r), r) for r in rings]
    outer = sorted((s for s in sized if s[0] > 0), key=lambda s: s[0])
    made: list[list[np.ndarray]] = [[r] for _a, r in outer]
    if not outer:
        return []
    boxes = np.array([[*r.min(axis=0), *r.max(axis=0)] for _a, r in outer])
    sizes = np.array([a for a, _r in outer])
    for area, hole in sized:
        if area >= 0:
            continue
        # (a point of a hole may lie on the outline too, where they touch: the middle of a
        # side does not)
        point = 0.5 * (hole[0] + hole[1])
        fits = (
            (boxes[:, :2] <= point).all(axis=1)
            & (boxes[:, 2:] >= point).all(axis=1)
            & (sizes >= -area)
        )
        for k in np.flatnonzero(fits):  # the smallest that has it
            if _inside(point, outer[k][1]):
                made[k].append(hole)
                break
    return made[::-1]
