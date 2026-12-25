# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Areas and lines out of a grid of values: where a map lies between two values, as polygons
with holes, and its contour lines, joined up.

The grid's squares are cut in two triangles each and the value is linear in these, so an
outline runs between the grid's points and the areas of neighbouring bands meet exactly.
Values are at the middle of the pixels of a raster; NaN: outside. An area ends there at the
pixels' edge, half-way, not at the last middle. Places come back as (column, row) of the
raster's corners, as :meth:`~lagoonviz.core.geo.raster.GeoImage.world` takes them.
"""

from __future__ import annotations

import numpy as np


class Field:
    """A map to take outlines from (once made, for any number of bands)."""

    def __init__(self, values: np.ndarray) -> None:
        inner = np.asarray(values, np.float64)
        v = np.full((inner.shape[0] + 2, inner.shape[1] + 2), np.nan)
        v[1:-1, 1:-1] = inner
        self.shape = v.shape
        known = np.isfinite(v)
        # a frame of points on the outer edge of the outermost pixels, with their values:
        # the mean of the pixels beside each, or of those across its corners
        near = np.pad(known, 1)
        beside = near[2:, 1:-1] | near[:-2, 1:-1] | near[1:-1, 2:] | near[1:-1, :-2]
        across = near[2:, 2:] | near[2:, :-2] | near[:-2, 2:] | near[:-2, :-2]
        wide = v.shape[1]
        flat, given = v.ravel(), known.ravel()
        frame, places = [], []
        for some, steps in (
            (beside & ~known, (1, -1, wide, -wide)),
            (across & ~beside & ~known, (wide + 1, wide - 1, 1 - wide, -wide - 1)),
        ):
            n = np.flatnonzero(some.ravel())
            total, count = np.zeros((3, len(n))), np.zeros(len(n))
            row, column = n // wide, n % wide
            for step in steps:
                m = n + step
                ok = (m >= 0) & (m < flat.size)
                m = np.where(ok, m, 0)
                ok &= given[m] & (abs(m % wide - column) <= 1)
                total += np.where(ok, np.stack([flat[m], m % wide, m // wide]), 0.0)
                count += ok
            mean = total / count
            frame.append(n)
            places.append((mean[0], 0.5 * (column + mean[1]) - 0.5, 0.5 * (row + mean[2]) - 0.5))
        self.frame = np.concatenate(frame)
        order = np.argsort(self.frame)
        value, x, y = (np.concatenate([p[k] for p in places])[order] for k in range(3))
        self.frame, self._frame_at = self.frame[order], np.stack([x, y], axis=1)
        flat[self.frame] = value
        known.ravel()[self.frame] = True
        self.v, self.known = flat, known

    def _at(self, nodes: np.ndarray) -> np.ndarray:
        """(column, row) of points of the grid."""
        wide = self.shape[1]
        out = np.stack([nodes % wide - 0.5, nodes // wide - 0.5], axis=1)
        if len(self.frame):
            k = np.minimum(np.searchsorted(self.frame, nodes), len(self.frame) - 1)
            on = self.frame[k] == nodes
            out[on] = self._frame_at[k[on]]
        return out

    def _squares(self) -> np.ndarray:
        """The squares with a value at every corner."""
        return _all(self.known)

    # ------------------------------------------------------------- areas
    def between(self, low: float, high: float = np.inf) -> list[list[np.ndarray]]:
        """Where low <= value < high: polygons, each a list of rings, the outer first."""
        v = self._off(low, high)
        inside = self.known & (v >= low) & (v < high)
        # squares wholly inside with only such around them have no part in an outline
        full = _all(inside)
        around = np.pad(full, 1)
        deep = full.copy()
        for dr in (0, 1, 2):
            for dc in (0, 1, 2):
                deep &= around[dr : dr + full.shape[0], dc : dc + full.shape[1]]
        some = _any(v >= low) & _any(v < high) & self._squares() & ~deep
        start, end = self._cut(v.ravel(), some, low, high)
        if not len(start):
            return []
        # an edge that two triangles have, once each way, is no outline
        a, b = np.minimum(start, end), np.maximum(start, end)
        order = np.lexsort((b, a))
        a, b = a[order], b[order]
        same = (a[1:] == a[:-1]) & (b[1:] == b[:-1])
        alone = ~(np.append(same, False) | np.insert(same, 0, False))
        keep = order[alone]
        start, end = start[keep], end[keep]
        # nor is one against a square left out above
        keep = ~self._beside_deep(start, end, deep)
        rings = _rings(start[keep], end[keep])
        if not rings:
            return []
        places = self._places(np.concatenate(rings), v.ravel(), low, high)
        rings = np.split(places, np.cumsum([len(r) for r in rings])[:-1])
        return _polygons(rings)

    def lines(self, level: float) -> list[np.ndarray]:
        """The contour lines of a value, joined up; closed ones end where they began."""
        v = self._off(level, np.inf)
        some = _any(v >= level) & _any(v < level) & self._squares()
        start, end = self._cut(v.ravel(), some, level, np.inf)
        cut = (start >= v.size) & (end >= v.size)  # (across a triangle, not along its side)
        paths = _paths(start[cut], end[cut])
        found = [_straight(self._places(p, v.ravel(), level, np.inf)) for p in paths]
        return [line for line in found if len(line) > 1]

    # ------------------------------------------------------------- how
    def _off(self, *levels: float) -> np.ndarray:
        """The values, none exactly at a level (an area would touch itself there)."""
        v = self.v.reshape(self.shape)
        for level in levels:
            if np.isfinite(level):
                same = v == level
                if same.any():
                    v = np.where(same, level + 1e-7 * max(abs(level), 1.0), v)
        return v

    def _cut(self, v, squares, low: float, high: float):
        """The sides (from, to) of the part of every triangle that lies in the band. A
        point is a node, or beyond these a place on an edge: at the low or high value."""
        row, column = np.nonzero(squares)
        wide = self.shape[1]
        n = row * wide + column
        corners = [n, n + wide, n + wide + 1, n + 1]
        t = np.concatenate(
            [np.stack([corners[k] for k in ks], axis=1) for ks in ((0, 1, 2), (0, 2, 3))]
        )
        slots, valid = [], []
        for k in range(3):
            i, j = t[:, k], t[:, (k + 1) % 3]
            vi, vj = v[i], v[j]
            first = np.minimum(i, j)
            gap = np.maximum(i, j) - first
            side = np.where(gap == 1, 0, np.where(gap == wide, 1, 2))
            edge = v.size + 2 * (3 * first + side)
            at_low, at_high = (vi < low) != (vj < low), (vi < high) != (vj < high)
            up = vj > vi
            slots += [i, np.where(up, edge, edge + 1), np.where(up, edge + 1, edge)]
            valid += [
                (vi >= low) & (vi < high),
                np.where(up, at_low, at_high),
                np.where(up, at_high, at_low),
            ]
        slots, valid = np.stack(slots, axis=1), np.stack(valid, axis=1)
        enough = valid.sum(axis=1) >= 2
        slots, valid = slots[enough], valid[enough]
        if not len(slots):
            nothing = np.zeros(0, np.int64)
            return nothing, nothing
        who, where = np.nonzero(valid)
        points = slots[who, where]
        last = np.append(who[1:] != who[:-1], True)
        begin = np.flatnonzero(np.insert(last[:-1], 0, True))
        follows = np.arange(len(points)) + 1
        follows[last] = begin
        return points, points[follows]

    def _beside_deep(self, start, end, deep) -> np.ndarray:
        size, wide = self.v.size, self.shape[1]
        nodes = (start < size) & (end < size)
        first = np.where(nodes, np.minimum(start, end), 0)
        gap = np.where(nodes, np.maximum(start, end) - first, 0)
        row, column = first // wide, first % wide
        padded = np.pad(deep, 1)  # (square (r, c) at r + 1, c + 1)
        flat = (gap == 1) & (padded[row, column + 1] | padded[row + 1, column + 1])
        steep = (gap == wide) & (padded[row + 1, column] | padded[row + 1, column + 1])
        return nodes & (flat | steep)

    def _places(self, ids: np.ndarray, v, low: float, high: float) -> np.ndarray:
        """(column, row) of points on an outline."""
        size, wide = v.size, self.shape[1]
        out = np.empty((len(ids), 2))
        node = ids < size
        out[node] = self._at(ids[node])
        cut = ids[~node] - size
        level = np.where(cut % 2 == 0, low, high)
        first, side = (cut // 2) // 3, (cut // 2) % 3
        second = first + np.choose(side, [1, wide, wide + 1])
        va, vb = v[first], v[second]
        share = np.clip((level - va) / (vb - va), 0.0, 1.0)[:, None]
        a, b = self._at(first), self._at(second)
        out[~node] = a + share * (b - a)
        return out


def _all(a: np.ndarray) -> np.ndarray:
    """Per square of a grid whether all its corners are so."""
    return a[:-1, :-1] & a[1:, :-1] & a[:-1, 1:] & a[1:, 1:]


def _any(a: np.ndarray) -> np.ndarray:
    return a[:-1, :-1] | a[1:, :-1] | a[:-1, 1:] | a[1:, 1:]


def _rings(start: np.ndarray, end: np.ndarray) -> list[np.ndarray]:
    """Directed sides joined to rings that nowhere touch themselves."""
    onward: dict[int, list[int]] = {}
    for a, b in zip(start.tolist(), end.tolist(), strict=True):
        onward.setdefault(a, []).append(b)
    rings = []
    for first in start.tolist():
        while onward.get(first):
            path, at = [first], {first: 0}
            here = first
            while onward.get(here):
                here = onward[here].pop()
                if here in at:  # a ring closed: taken off the path
                    k = at[here]
                    rings.append(np.array(path[k:], np.int64))
                    for gone in path[k + 1 :]:
                        del at[gone]
                    del path[k + 1 :]
                else:
                    at[here] = len(path)
                    path.append(here)
    return rings


def _paths(start: np.ndarray, end: np.ndarray) -> list[np.ndarray]:
    """Directed pieces joined to lines, open ones from their beginning."""
    onward = dict(zip(start.tolist(), end.tolist(), strict=True))
    ends = set(end.tolist())
    lines = []
    for first in [*(a for a in onward if a not in ends), *list(onward)]:
        if first not in onward:
            continue
        path = [first]
        while path[-1] in onward:
            path.append(onward.pop(path[-1]))
        lines.append(np.array(path, np.int64))
    return lines


def _straight(line: np.ndarray) -> np.ndarray:
    """A line without repeated points and those on a straight way between two others."""
    line = line[np.append(True, (np.abs(np.diff(line, axis=0)) > 1e-9).any(axis=1))]
    while len(line) > 2:
        a, b = line[1:-1] - line[:-2], line[2:] - line[1:-1]
        across = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        needless = (across < 1e-9) & ((a * b).sum(axis=1) > 0)
        needless[1:] &= ~needless[:-1]  # (not two beside each other at once)
        if not needless.any():
            break
        line = line[np.concatenate([[True], ~needless, [True]])]
    return line


def _area(ring: np.ndarray) -> float:
    x, y = (ring - ring[0]).T
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _polygons(rings: list[np.ndarray]) -> list[list[np.ndarray]]:
    """Rings sorted into polygons: the outer ones turn one way, holes the other.

    A hole's polygon is found by looking left from it: the first ring met is the polygon's
    outer one, or another of its holes. The sides of the rings are short, so only those in
    the same row of squares are asked."""
    area = [_area(r) for r in rings]  # (they turn anticlockwise with the rows upwards)
    kept = [k for k, a in enumerate(area) if abs(a) > 1e-9]
    outer = {k: [_ring(rings[k])] for k in kept if area[k] < 0}
    holes = [k for k in kept if area[k] > 0]
    if holes:
        whole = np.concatenate([rings[k] for k in kept])
        after = np.concatenate([np.roll(rings[k], -1, axis=0) for k in kept])
        whose = np.repeat(kept, [len(rings[k]) for k in kept])
        steep = np.flatnonzero(np.abs(after[:, 1] - whole[:, 1]) > 1e-12)
        whole, after, whose = whole[steep], after[steep], whose[steep]
        ends = np.floor(np.sort([whole[:, 1], after[:, 1]], axis=0) + 0.5).astype(np.int64)
        rows = ends[1] - ends[0] + 1  # (one, at an uneven rim two)
        order = np.repeat(np.arange(len(whole)), rows)
        row = ends[0][order] + np.arange(len(order)) - np.repeat(np.cumsum(rows) - rows, rows)
        by_row = np.argsort(row, kind="stable")
        order, row = order[by_row], row[by_row]
        whole, after, whose = whole[order], after[order], whose[order]
        beside: dict[int, int] = {}
        for k in holes:
            ring = rings[k]
            # (at its leftmost corner: so the next ring reaches further left, never back)
            n = int(np.argmin(ring[:, 0]))
            up, down = ring[(n + 1) % len(ring), 1] - ring[n, 1], ring[n - 1, 1] - ring[n, 1]
            y = ring[n, 1] + 1e-4 * (up if abs(up) > abs(down) else down)
            here = int(np.floor(y + 0.5))
            some = slice(np.searchsorted(row, here, "left"), np.searchsorted(row, here, "right"))
            a, b, who = whole[some], after[some], whose[some]
            met = (a[:, 1] > y) != (b[:, 1] > y)
            a, b, who = a[met], b[met], who[met]
            x = a[:, 0] + (y - a[:, 1]) / (b[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0])
            own = x[who == k]
            left = x < (own.min() if len(own) else ring[n, 0]) - 1e-12
            if left.any():
                beside[k] = int(who[left][np.argmax(x[left])])
        for k in holes:
            at, seen = beside.get(k), {k}
            while at is not None and at not in outer and at not in seen:
                seen.add(at)
                at = beside.get(at)
            if at in outer:
                outer[at].append(_ring(rings[k]))
    return [[r for r in p if len(r) > 2] for p in outer.values() if len(p[0]) > 2]


def _ring(ring: np.ndarray) -> np.ndarray:
    ring = _straight(np.concatenate([ring, ring[:1]]))[:-1]
    if len(ring) > 3:  # (where it was begun may lie on a straight way as well)
        turned = _straight(np.concatenate([ring[-1:], ring[:2]]))
        if len(turned) == 2:
            ring = ring[1:]
    return ring


__all__ = ["Field"]
