# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The sea around CFD's free surface, for the Sea and Harbour looks.

CFD's free surface is cut from the volume (phi at 0): another surface at every output, in
pieces that share no points, that folds over where a wave breaks, with drops and bubbles of
its own. It has no outer edge to go round as the other solvers' surfaces have
(:class:`~lagoonviz.render.water.SeaAround`). But the domain is a box, and where the surface
meets its sides it is cut into short lines: their top is the edge the sea goes on from.

Two things a cut surface needs:

* :func:`faces_up`: phi grows into the water, so its normals point down into it. Light needs
  them to point out of the water, on the under side of a plunging jet too;
* :class:`SeaAroundCut`: rings from the box's sides out to the horizon. What is short along
  the edge (a splash, a ripple) dies out within its own length, the waves themselves farther
  out: no ridges run out over the sea from a rough edge. NumPy and SciPy only.
"""

from __future__ import annotations

import math

import numpy as np

from lagoonviz.render.water import REACH, SeaAround, _evenly_along, _ring_normals, _wave_rings

#: at most so many corners round the box
MOST_ROUND = 1600
#: a spike on the edge this many corners wide is a drop, not the surface, where it stands more
#: than so many steps over what is beside it
DROP_WIDE, DROP_HIGH = 9, 2.0
#: a stretch of a side without water longer than this share of the way round is dry
DRY_SHARE = 0.03
#: rings go round a corner of the box in so many corners of their own
FAN = 25
#: the waves at the edge are gone this many domain sizes out
WAVES_REACH = 0.32
#: how fast what is short along the edge is lost: a width of its smoothing over the way out
SPREAD = 0.35


def faces_up(positions, normals, triangles) -> float:
    """1 where a water surface's normals point out of the water, -1 where they point into it:
    whatever folds over, seen from above more of a surface faces up than down."""
    t = np.asarray(triangles).reshape(-1, 3)
    if not len(t):
        return 1.0
    t = t[:: max(len(t) // 40000, 1)]
    p, n = np.asarray(positions, np.float64)[t], np.asarray(normals, np.float64)[t]
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    return -1.0 if np.nansum(area * n[..., 2].mean(axis=1)) < 0 else 1.0


def round_the_box(low, high, step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(corners (m, 2) counter-clockwise round a box, the side each lies on, its place along
    it): the box's own corners among them, each at the start of a side."""
    (x0, y0), (x1, y1) = low, high
    step = max(float(step), 2.0 * (x1 - x0 + y1 - y0) / MOST_ROUND, 1e-9)
    ends = [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]
    points, sides, along = [], [], []
    for side, (a, b) in enumerate(ends):
        a, b = np.array(a, float), np.array(b, float)
        n = max(int(np.ceil(np.abs(b - a).sum() / step - 1e-9)), 1)
        share = np.arange(n)[:, None] / n
        points.append(a + share * (b - a))
        sides.append(np.full(n, side))
        along.append(points[-1][:, side % 2])
    return np.concatenate(points), np.concatenate(sides), np.concatenate(along)


def edge_heights(positions, triangles, normals, low, high, sides, along):
    """(height, normal) of the surface's top where the box's sides cut it, at places round
    them, NaN where there is no water; how far down they cut it there; and where the under
    side of what lies on top is (-inf: it is water all the way down)."""
    p = np.asarray(positions)
    t = np.asarray(triangles).reshape(-1, 3)
    z = np.full(len(sides), np.nan)
    n, foot = np.zeros((len(sides), 3)), np.full(len(sides), np.inf)
    under = np.full(len(sides), -np.inf)
    tol = 1e-5 * max(float(np.max(np.subtract(high, low))), 1e-9)
    # (side, the axis it is on, where it lies)
    for side, (axis, at) in enumerate(((1, low[1]), (0, high[0]), (1, high[1]), (0, low[0]))):
        on = np.abs(p[:, axis] - at) <= tol
        if not on.any():
            continue
        touching = on[t]
        two = np.flatnonzero(touching.sum(axis=1) == 2)
        if not len(two):
            continue
        # the two corners of each that lie on the side
        rows = touching[two]
        a = t[two, np.argmax(rows, axis=1)]
        b = t[two, 2 - np.argmax(rows[:, ::-1], axis=1)]
        other = 1 - axis
        sa, sb = p[a, other].astype(np.float64), p[b, other].astype(np.float64)
        swap = sa > sb
        a, b = np.where(swap, b, a), np.where(swap, a, b)
        sa, sb = np.where(swap, sb, sa), np.where(swap, sa, sb)
        here = np.flatnonzero(sides == side)
        # the first place of a side is the end of the one before it, too
        here = np.append(here, (here[-1] + 1) % len(sides))
        where = along[here].copy()
        where[-1] = (high if side < 2 else low)[other]
        order = np.argsort(where)
        here, where = here[order], where[order]
        first = np.searchsorted(where, sa - tol)
        count = np.searchsorted(where, sb + tol, side="right") - first
        line = np.repeat(np.arange(len(a)), count)
        if not len(line):
            continue
        place = np.arange(len(line)) - np.repeat(np.cumsum(count) - count, count)
        place += np.repeat(first, count)
        share = np.clip((where[place] - sa[line]) / np.maximum(sb - sa, 1e-12)[line], 0.0, 1.0)
        height = (1 - share) * p[a[line], 2] + share * p[b[line], 2]
        np.minimum.at(foot, here[place], height)
        # the highest of each place comes last, and stays
        rank = np.lexsort((height, place))
        place, height, line, share = place[rank], height[rank], line[rank], share[rank]
        last = np.append(place[1:] != place[:-1], True)
        # (two lines that meet at a place are one crossing)
        below = height < np.repeat(height[last], np.diff(np.flatnonzero(last), prepend=-1)) - tol
        np.maximum.at(under, here[place[below]], height[below])
        to, height, line, share = here[place[last]], height[last], line[last], share[last]
        better = ~(z[to] >= height)
        to, height, line, share = to[better], height[better], line[better], share[better, None]
        z[to] = height
        n[to] = (1 - share) * normals[a[line]] + share * normals[b[line]]
    return z, n, foot, under


def calmed(z: np.ndarray, step: float) -> np.ndarray:
    """Heights round the edge without what is narrow and stands high (drops, splashes), and
    without holes narrower than the waves are high (the pocket under a plunging jet): what
    the sea beyond has nothing of."""
    from scipy.ndimage import grey_closing, grey_opening

    if len(z) < 2 * DROP_WIDE:
        return z
    most = DROP_HIGH * step
    z = np.minimum(z, grey_opening(z, size=DROP_WIDE, mode="wrap") + most)
    wide = int(np.clip(np.ptp(z) / step, DROP_WIDE, len(z) // 4))
    return np.maximum(z, grey_closing(z, size=wide, mode="wrap") - most)


def dying_out(h: np.ndarray, step: float, distances: np.ndarray, far: float) -> np.ndarray:
    """(k, m) heights over the still water on rings ``distances`` out from an edge with
    ``h``: smoothed along the edge the more the farther out, and gone past ``far``. They
    leave the edge level, so there is no crease in the light along it."""
    turns = np.fft.rfftfreq(len(h), d=step) * 2.0 * np.pi
    d = np.minimum(distances, 50.0 * far)[:, None]
    kept = np.fft.rfft(h)[None] * np.exp(-0.5 * (SPREAD * d * turns[None]) ** 2)
    return np.fft.irfft(kept, n=len(h), axis=1) * np.exp(-((d / far) ** 2))


class SeaAroundCut(SeaAround):
    """The sea around a surface cut from a volume (module doc), frame after frame."""

    _wall: tuple | None = None  # the triangles with the wall along the edge, its normals

    def __call__(
        self,
        positions,
        triangles,
        normals,
        level: float,
        bed=None,
        waves=None,
        whole=None,
        wet=None,
    ):
        """As :class:`~lagoonviz.render.water.SeaAround`; ``normals`` out of the water."""
        from lagoonviz.render.pathtrace import outward_rings, ring_distances, ring_triangles
        from lagoonviz.render.water import cell_size

        p = np.asarray(positions)
        there = p[np.isfinite(p).all(axis=1), :2]
        if not len(there):
            return None
        low, high = there.min(axis=0).astype(float), there.max(axis=0).astype(float)
        if bed is not None and len(bed):  # the domain: water may not fill it (a dam break)
            low = np.minimum(low, np.nanmin(np.asarray(bed)[:, :2], axis=0))
            high = np.maximum(high, np.nanmax(np.asarray(bed)[:, :2], axis=0))
        extent = float(np.max(high - low))
        if not (high - low).min() > 1e-6 * extent > 0:
            return None
        kind = waves[0] if waves is not None else None
        # (the finest cells change with the surface: the rings stay, or the sea would swim)
        box = (*low, *high)
        if self._edge is None or not np.allclose(self._box, box) or self._waves is not kind:
            self._box, self._waves, self._sea, self._wall = box, kind, None, None
            loop, self._sides, self._along = round_the_box(low, high, cell_size(p, triangles))
            self._extent = extent
            self._step = step = float(2.0 * (high - low).sum() / len(loop))
            self._inner = np.array([low + step, high - step])
            starts = np.flatnonzero(np.diff(self._sides, prepend=-1))
            if kind is not None:
                self._times = np.ones(len(loop), int)
                self._edge = loop
                self._distances = _wave_rings(step, extent)
                rings = outward_rings(loop, self._distances, extent)
                self._rings = _evenly_along(rings, loop, self._distances / (10 * step))
            else:
                self._times = np.ones(len(loop), int)
                self._times[starts] = FAN
                self._edge = np.repeat(loop, self._times, axis=0)
                self._distances = ring_distances(step, REACH * extent, 1.2)
                self._rings = fanned_rings(
                    self._edge, starts + np.arange(4) * (FAN - 1), low, high, self._distances
                )
            m = len(self._edge)
            self._faces = ring_triangles(np.arange(m), m, len(self._distances)).astype(np.uint32)
        top, n, foot, under = edge_heights(
            p, triangles, np.asarray(normals), low, high, self._sides, self._along
        )
        z, n = _filled(top, n, level)
        top = z
        z = calmed(z, self._step)
        # (what stands over the edge: a jet or a drop cut by the side is closed by water, too)
        top = np.maximum(top, z)
        wall = np.stack([z, np.minimum(foot, z), top, np.clip(under, z, top)], 1)
        n[:, 2] = np.maximum(n[:, 2], 0.25)  # (no wall at the edge of a sea that is none)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        z, n, wall = (np.repeat(a, self._times, axis=0) for a in (z, n, wall))
        edge = np.column_stack([self._edge, z])
        if waves is not None:
            return self._closed(edge, wall, *self._with_waves(edge, n, level, waves[1]))
        out = level + dying_out(z - level, self._step, self._distances, WAVES_REACH * extent)
        grid = np.concatenate([edge[None], np.concatenate([self._rings, out[..., None]], axis=2)])
        slopes = _ring_normals(grid)
        slopes[0] = n
        return self._closed(
            edge,
            wall,
            grid.reshape(-1, 3).astype(np.float32),
            self._faces,
            slopes.reshape(-1, 3).astype(np.float32),
        )

    def _closed(self, edge, wall, points, faces, normals):
        """The sea with water along its edge: down to where the surface meets the side of the
        domain, and over it where the side cuts through a jet (``wall``: heights (m, 4) of
        both, from and to): no gap where it folds over, or where the edge was calmed. Its
        foot lies a step inside, just under the surface: where the two have their corners at other
        places no light shows between them."""
        m = len(edge)
        if self._wall is None:
            i, j = np.arange(m), np.roll(np.arange(m), -1)
            faces = [faces]
            for a, b in ((0, 1), (2, 3)):
                a, b = len(points) + a * m, len(points) + b * m
                faces += [np.stack([i + a, j + b, i + b], 1), np.stack([i + a, j + a, j + b], 1)]
            out = self._edge - self._edge.mean(axis=0)
            out /= np.linalg.norm(out, axis=1, keepdims=True)
            inward, outward = (np.column_stack([s * out, np.full(m, 0.6)]) for s in (-1.0, 1.0))
            slopes = np.concatenate([inward, inward, outward, outward]) / math.hypot(1.0, 0.6)
            self._wall = np.concatenate(faces).astype(np.uint32), slopes.astype(np.float32)
        walls = np.tile(edge, (4, 1)).astype(np.float32)
        walls[:, 2] = wall.T.ravel()
        walls[m : 2 * m, :2] = np.clip(edge[:, :2], *self._inner)
        up = normals[:m]
        goes = -((walls[m : 2 * m, :2] - edge[:, :2]) * up[:, :2]).sum(axis=1) / up[:, 2]
        walls[m : 2 * m, 2] = np.minimum(wall[:, 1], edge[:, 2] + goes) - 0.1 * self._step
        slopes = self._wall[1].copy()
        low = np.tile(wall[:, 0] - wall[:, 1] < 3.0 * self._step, 2)
        slopes[: 2 * m][low] = np.tile(up, (2, 1))[low]  # (as the water it lies in)
        return (
            np.concatenate([points, walls]),
            self._wall[0],
            np.concatenate([normals, slopes]),
        )


def fanned_rings(edge, corners, low, high, distances) -> np.ndarray:
    """Rings (k, m, 2) round a box ``distances`` out from its ``edge`` (m, 2), whose corners
    are there FAN times, from ``corners`` on: straight out from the sides, so a wave at the
    edge goes on where it is, and in a quarter circle round each corner."""
    middle = 0.5 * (np.asarray(low, float) + np.asarray(high, float))
    half = 0.5 * (np.asarray(high, float) - np.asarray(low, float))
    q = (edge - middle) / half
    out = np.where(np.abs(q) > 1.0 - 1e-9, np.sign(q), 0.0)
    turn = np.linspace(0.0, 0.5 * np.pi, FAN)
    for k, start in enumerate(corners):  # (from the way out of one side to that of the next)
        angle = -np.pi + 0.5 * np.pi * k + turn
        out[start : start + FAN] = np.column_stack([np.cos(angle), np.sin(angle)])
    return edge[None] + np.asarray(distances)[:, None, None] * out[None]


def _filled(z: np.ndarray, n: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """The edge where no water meets the side: between its neighbours in a small gap, at the
    still water ``level`` in a wide one."""
    gone = ~np.isfinite(z)
    up = np.array([0.0, 0.0, 1.0])
    if gone.all():
        return np.full(len(z), float(level)), np.tile(up, (len(z), 1))
    if gone.any():
        m = len(z)
        at = np.flatnonzero(~gone)
        before = np.searchsorted(at, np.arange(m), side="right") - 1
        after = (before + 1) % len(at)
        wide = (at[after] - at[before]) % m
        wide = np.where(wide == 0, m, wide)
        z = np.interp(np.arange(m), at, z[at], period=m)
        n = np.column_stack([np.interp(np.arange(m), at, n[at, c], period=m) for c in range(3)])
        dry = gone & (wide > max(DRY_SHARE * m, 3))
        z[dry], n[dry] = level, up
    bad = ~(np.linalg.norm(n, axis=1) > 1e-6)
    n[bad] = up
    return z, n
