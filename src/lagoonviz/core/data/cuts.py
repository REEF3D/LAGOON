# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Cuts through a volume that are not square to an axis (no Qt, no GPU).

Two kinds, as plain tuples (a frame's key, and what another computer is asked for):

* ``("plane", (x, y, z), direction, lean)``: a plane through a point. It runs along
  ``direction`` [deg], seen from above and counted from x towards y, and leans ``lean`` [deg]
  from upright (90: flat);
* ``("line", ((x, y), (x, y), ...))``: upright along a line drawn from above, like a curtain: a
  river's cross-section, the scour hole along the flow, the way round a pier.

:func:`curtain` cuts a structured grid (its points stand in columns: REEF3D's sigma grids, a
CFD volume, curvilinear grids) along an upright cut: only the columns beside the line are
asked for. :func:`through_cells` cuts any cells. Both give the edges of the cells as the cut's
grid lines, and where there is a ``velocity``, its parts :data:`ALONG` the cut and
:data:`ACROSS` it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from lagoonviz.core.data.mesh import (
    SurfaceMesh,
    clip_surface,
    plan_cell_edges,
    plan_level,
    unique_edges,
)

#: the velocity in the cut (to the right, seen from its front) and through it (to the left of
#: the way the line is drawn: that is what flows through a river's cross-section)
ALONG, ACROSS = "velocity along", "velocity across"
PARTS = (ALONG, ACROSS)
#: points of a line at most
MOST_POINTS = 200

Cut = tuple


# ======================================================================== what is cut
def plane(point, direction: float, lean: float = 0.0, shift: float = 0.0) -> Cut:
    """A plane through a point, moved by ``shift`` [m] along its normal."""
    direction, lean = float(direction) % 360.0, float(lean)
    place = np.asarray(point, np.float64) + float(shift) * _normal(direction, lean)
    return ("plane", tuple(float(v) for v in place), direction, lean)


def line(points) -> Cut:
    """An upright cut along a line of two or more points (x, y)."""
    found: list[tuple[float, float]] = []
    for point in points:
        place = (float(point[0]), float(point[1]))
        if not all(math.isfinite(v) for v in place):
            raise ValueError("a point of the line is no number")
        if not found or place != found[-1]:
            found.append(place)
    if len(found) < 2:
        raise ValueError("a line needs two points at least")
    if len(found) > MOST_POINTS:
        raise ValueError(f"a line has {MOST_POINTS} points at most")
    return ("line", tuple(found))


def read_line(text: str) -> list[tuple[float, float]]:
    """The points of a line written as ``x y; x y; ...`` (also one a row)."""
    points = []
    for row in text.replace("\n", ";").split(";"):
        numbers = row.replace(",", " ").split()
        if not numbers:
            continue
        if len(numbers) != 2:
            raise ValueError(f"{row.strip()!r}: a point is x y, points are parted by ;")
        points.append((float(numbers[0]), float(numbers[1])))
    return points


def write_line(points) -> str:
    return "; ".join(f"{float(x):.10g} {float(y):.10g}" for x, y, *_ in points)


def is_cut(extra) -> bool:
    """Whether a slice's plane is one of these (else the number of an axis)."""
    return isinstance(extra, tuple)


def upright(cut: Cut) -> bool:
    return cut[0] == "line" or abs(cut[3]) < 1e-9


def _normal(direction: float, lean: float) -> np.ndarray:
    a, e = math.radians(direction), math.radians(lean)
    return np.array([-math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])


def stretched(cut: Cut, low: float, high: float, to_low: float, to_high: float) -> Cut:
    """The cut in a strip's own y from ``low`` to ``high`` that is drawn from ``to_low`` to
    ``to_high`` (a 2D case as wide as the 3D cases beside it)."""
    share = (high - low) / (to_high - to_low)

    def own(y: float) -> float:
        return low + (y - to_low) * share

    if cut[0] == "line":
        return ("line", tuple((x, own(y)) for x, y in cut[1]))
    (x, y, z), direction, lean = cut[1:]
    a, n = math.radians(direction), _normal(direction, lean)
    # the run and the normal in the narrower strip
    turned = math.degrees(math.atan2(math.sin(a) * share, math.cos(a)))
    n = np.array([n[0], n[1] / share, n[2]])
    level = math.hypot(n[0], n[1])
    return ("plane", (x, own(y), z), turned % 360.0, math.degrees(math.atan2(n[2], level)))


@dataclass(frozen=True)
class Leg:
    """A straight part of an upright cut: from ``start`` (x, y) along ``way`` (a unit vector)
    for ``length`` [m] (infinite: a plane, both ways); ``before``: the cut's length up to it."""

    start: np.ndarray
    way: np.ndarray
    length: float
    before: float = 0.0

    @property
    def first(self) -> float:
        """Where it begins, counted from ``start``."""
        return 0.0 if math.isfinite(self.length) else -math.inf

    def off(self, x, y) -> np.ndarray:
        """How far points are to the left of it [m]."""
        return (y - self.start[1]) * self.way[0] - (x - self.start[0]) * self.way[1]

    def along(self, x, y) -> np.ndarray:
        return (x - self.start[0]) * self.way[0] + (y - self.start[1]) * self.way[1]


def legs(cut: Cut) -> list[Leg]:
    """The straight parts of an upright cut."""
    if cut[0] == "plane":
        a = math.radians(cut[2])
        way = np.array([math.cos(a), math.sin(a)])
        return [Leg(np.asarray(cut[1][:2], np.float64), way, math.inf)]
    points = np.asarray(cut[1], np.float64)
    found, before = [], 0.0
    for a, b in zip(points[:-1], points[1:], strict=True):
        length = float(np.hypot(*(b - a)))
        found.append(Leg(a, (b - a) / length, length, before))
        before += length
    return found


# ======================================================================== seen from its front
def seen(cut: Cut, points: np.ndarray, *vectors: np.ndarray) -> tuple[np.ndarray, ...]:
    """Points on a cut by their place in it: how far along and how far up; then the parts of
    vectors there in the same two directions."""
    p = np.asarray(points, np.float64)
    if cut[0] == "plane":
        a = math.radians(cut[2])
        run = np.array([math.cos(a), math.sin(a), 0.0])
        up = np.cross(run, _normal(cut[2], cut[3]))
        frame = np.stack([run, up], axis=1)
        return (
            (p - np.asarray(cut[1])) @ frame,
            *(np.asarray(v, np.float64) @ frame for v in vectors),
        )
    parts = legs(cut)
    best, s, ways = np.full(len(p), np.inf), np.zeros(len(p)), np.zeros((len(p), 2))
    for leg in parts:
        t = np.clip(leg.along(p[:, 0], p[:, 1]), 0.0, leg.length)
        gap = np.hypot(
            p[:, 0] - leg.start[0] - t * leg.way[0], p[:, 1] - leg.start[1] - t * leg.way[1]
        )
        nearer = gap < best - 1e-9
        best[nearer], s[nearer], ways[nearer] = gap[nearer], leg.before + t[nearer], leg.way
    places = np.stack([s, p[:, 2]], axis=1)
    out = [places]
    for vector in vectors:
        v = np.asarray(vector, np.float64)
        out.append(np.stack([v[:, 0] * ways[:, 0] + v[:, 1] * ways[:, 1], v[:, 2]], axis=1))
    return tuple(out)


def with_parts(cut: Cut, mesh: SurfaceMesh) -> SurfaceMesh:
    """A cut whose velocity was changed, with its parts along and across made again."""
    if ALONG not in mesh.point_data or "velocity" not in mesh.point_data:
        return mesh
    v = np.asarray(mesh.point_data["velocity"], np.float64)
    if cut[0] == "plane":
        a, normal = math.radians(cut[2]), _normal(cut[2], cut[3])
        return replace(
            mesh, point_data=_with_parts(mesh.point_data, (math.cos(a), math.sin(a)), normal)
        )
    _places, along = seen(cut, mesh.points, v)
    _places, across = seen(cut, mesh.points, np.stack([v[:, 1], -v[:, 0], v[:, 2]], axis=1))
    parts = {ALONG: along[:, 0].astype(np.float32), ACROSS: across[:, 0].astype(np.float32)}
    return replace(mesh, point_data=mesh.point_data | parts)


def _with_parts(data: dict, way: np.ndarray, normal: np.ndarray) -> dict:
    """The velocity along and across a cut, beside the other values."""
    velocity = data.get("velocity")
    if velocity is None or np.ndim(velocity) != 2 or np.shape(velocity)[1] != 3:
        return data
    v = np.asarray(velocity, np.float64)
    run = np.array([way[0], way[1], 0.0])
    return data | {
        ALONG: (v @ run).astype(np.float32),
        ACROSS: (v @ np.asarray(normal, np.float64)).astype(np.float32),
    }


# ======================================================================== cells of any kind
class CellCuts:
    """Cuts of a cell set (an MPI piece): planned once for an upright cut, as the points of
    a sigma grid move only up and down; only the points and values are mixed for a frame."""

    def __init__(self, most: int = 64) -> None:
        self.most = most
        self._plans: dict = {}

    def cut(self, cut: Cut, key, points, connectivity, offsets, types, data) -> list[SurfaceMesh]:
        """The parts of a cut in the cells; ``key``: what the cells are told by."""
        if cut[0] == "plane" and not upright(cut):
            normal = _normal(cut[2], cut[3])
            far = (np.asarray(points, np.float64) - np.asarray(cut[1])) @ normal
            a = math.radians(cut[2])
            mesh = _plan(far, connectivity, offsets, types).apply(points, data)
            way = (math.cos(a), math.sin(a))
            return [_finished(mesh, way, normal)] if mesh.n_points else []
        made = []
        for number, leg in enumerate(legs(cut)):
            named = (key, cut, number)
            plan = self._plans.get(named)
            if plan is None:
                x, y = points[:, 0].astype(np.float64), points[:, 1].astype(np.float64)
                plan = _plan(leg.off(x, y), connectivity, offsets, types)
                while len(self._plans) >= max(self.most, 4):
                    self._plans.pop(next(iter(self._plans)), None)
                self._plans[named] = plan
            if not plan.n_points:
                continue
            mesh = plan.apply(points, data)
            if math.isfinite(leg.length):  # (from corner to corner of the line)
                for bound, keep in ((0.0, "above"), (leg.length, "below")):
                    if mesh.n_triangles:
                        s = leg.along(mesh.points[:, 0], mesh.points[:, 1])
                        mesh = clip_surface(mesh, s, bound, keep)
            if mesh.n_triangles:
                made.append(_finished(mesh, leg.way, (-leg.way[1], leg.way[0], 0.0)))
        return made


def _plan(far, connectivity, offsets, types):
    plan = plan_level(far, connectivity, offsets, types)
    a, b, t = plan_cell_edges(far, connectivity, offsets, types)
    return replace(plan, line_a=a, line_b=b, line_t=t)


def _finished(mesh: SurfaceMesh, way, normal) -> SurfaceMesh:
    return replace(mesh, point_data=_with_parts(mesh.point_data, np.asarray(way), normal))


# ======================================================================== grids in columns
@dataclass
class Posts:
    """Where an upright cut goes through a grid's columns, seen from above.

    Each post stands on a cell's edge, or where the line begins, turns or ends in a cell: a mix
    (``shares``) of four columns (``j``, ``i``). ``panels`` are the pairs of posts with a cell of
    the grid between them; ``leg``: which straight part of the cut a post is of."""

    j: np.ndarray  # (k, 4)
    i: np.ndarray
    shares: np.ndarray  # (k, 4)
    panels: np.ndarray  # (m, 2)
    leg: np.ndarray  # (k,)

    def mix(self, values: np.ndarray) -> np.ndarray:
        """Values of the columns (..., k, 4[, 3]) at the posts (..., k[, 3])."""
        vector = values.ndim > 2 and values.shape[-1] == 3 and values.shape[-2] == 4
        w = self.shares[..., None] if vector else self.shares
        return (values * w).sum(axis=-2 if vector else -1)


def posts(x: np.ndarray, y: np.ndarray, cut: Cut) -> Posts | None:
    """The posts of an upright cut in a grid with its points at ``x``, ``y`` (both (ny, nx));
    None: it does not go through."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ny, nx = x.shape
    if ny < 2 or nx < 2:
        return None
    found = {"nodes": [], "shares": [], "panels": [], "leg": []}
    count = 0
    for number, leg in enumerate(legs(cut)):
        made = _leg_posts(x, y, leg)
        if made is None:
            continue
        nodes, shares, panels = made
        found["nodes"].append(nodes)
        found["shares"].append(shares)
        found["panels"].append(panels + count)
        found["leg"].append(np.full(len(nodes), number))
        count += len(nodes)
    if not count:
        return None
    nodes = np.concatenate(found["nodes"])
    return Posts(
        nodes // nx,
        nodes % nx,
        np.concatenate(found["shares"]),
        np.concatenate(found["panels"]),
        np.concatenate(found["leg"]),
    )


def _leg_posts(x, y, leg: Leg):
    """(four nodes of each post, their shares, panels) of a straight part."""
    ny, nx = x.shape
    left = leg.off(x, y) > 0
    some = left[:-1, :-1].astype(np.int8) + left[:-1, 1:] + left[1:, 1:] + left[1:, :-1]
    crossed = (some > 0) & (some < 4)
    if math.isfinite(leg.length):  # (cells beyond its ends are not looked at)
        s = leg.along(x, y)
        corner = np.stack([s[:-1, :-1], s[:-1, 1:], s[1:, 1:], s[1:, :-1]])
        crossed &= (corner.max(axis=0) >= 0) & (corner.min(axis=0) <= leg.length)
    j, i = np.nonzero(crossed)
    if not len(j):
        return None
    base = j * nx + i
    ring = np.stack([base, base + 1, base + nx + 1, base + nx], axis=1)  # round the cell
    side = left.ravel()[ring]
    # the two edges of each cell it goes through: in over one, out over the other
    change = side != np.roll(side, -1, axis=1)
    two = change.sum(axis=1) == 2
    ring, change = ring[two], change[two]
    if not len(ring):
        return None
    first = change.argmax(axis=1)
    last = 3 - change[:, ::-1].argmax(axis=1)
    rows = np.arange(len(ring))
    ends = []
    off, along = leg.off(x, y).ravel(), leg.along(x, y).ravel()
    for edge in (first, last):
        a, b = ring[rows, edge], ring[rows, (edge + 1) % 4]
        a, b = np.minimum(a, b), np.maximum(a, b)  # (the same from both cells)
        t = off[a] / (off[a] - off[b])
        ends.append((a, b, t, along[a] + t * (along[b] - along[a])))
    # along the line
    turn = ends[0][3] > ends[1][3]
    (a0, b0, t0, s0), (a1, b1, t1, s1) = (
        [np.where(turn, v, w) for v, w in zip(ends[1 - k], ends[k], strict=True)] for k in (0, 1)
    )
    keep = s1 - s0 > 1e-9 * max(float(np.ptp(along)), 1e-12)
    keep &= (s1 > leg.first) & (s0 < leg.length)
    if not keep.any():
        return None
    a0, b0, t0, s0, a1, b1, t1, s1 = (v[keep] for v in (a0, b0, t0, s0, a1, b1, t1, s1))
    nodes, shares = [], []
    for end, here in enumerate((s0, s1)):
        # where the line ends inside the cell: between its two posts
        bound = leg.length if end else leg.first
        t = np.full(len(here), float(end))
        inside = here > bound if end else here < bound
        t[inside] = (bound - s0[inside]) / (s1[inside] - s0[inside])
        nodes.append(np.stack([a0, b0, a1, b1], axis=1))
        shares.append(np.stack([(1 - t) * (1 - t0), (1 - t) * t0, t * (1 - t1), t * t1], axis=1))
    nodes, shares = np.concatenate(nodes), np.concatenate(shares)
    # posts two panels share once: those on an edge, by the edge
    n = len(a0)
    whole = np.concatenate([s0 >= leg.first, s1 <= leg.length])
    edge = np.concatenate([a0 * x.size + b0, a1 * x.size + b1])
    edge = np.where(whole, edge, -1 - np.arange(2 * n))
    _, kept, which = np.unique(edge, return_index=True, return_inverse=True)
    which = which.reshape(-1)
    return nodes[kept], shares[kept], np.stack([which[:n], which[n:]], axis=1)


def curtain(
    found: Posts,
    x: np.ndarray,
    y: np.ndarray,
    heights: np.ndarray,
    values: Callable[[str], np.ndarray],
    names: list[str],
    cut: Cut,
) -> SurfaceMesh:
    """The cut: a strip of quads for each panel. ``heights`` and ``values(name)`` are those of
    the posts, (levels, posts[, 3])."""
    nz, n = heights.shape
    px = found.mix(np.asarray(x, np.float64)[found.j, found.i])
    py = found.mix(np.asarray(y, np.float64)[found.j, found.i])
    points = np.empty((nz * n, 3), np.float32)
    points[:, 0], points[:, 1] = np.tile(px, nz), np.tile(py, nz)
    points[:, 2] = heights.ravel()
    data = {}
    for name in names:
        one = np.asarray(values(name), np.float32)
        data[name] = one.reshape(-1, one.shape[-1]) if one.ndim == 3 else one.ravel()
    if data.get("velocity") is not None and data["velocity"].ndim == 2:
        ways = np.stack([leg.way for leg in legs(cut)])[np.tile(found.leg, nz)]
        v = data["velocity"].astype(np.float64)
        data[ALONG] = (v[:, 0] * ways[:, 0] + v[:, 1] * ways[:, 1]).astype(np.float32)
        data[ACROSS] = (-v[:, 0] * ways[:, 1] + v[:, 1] * ways[:, 0]).astype(np.float32)
    level = (np.arange(nz - 1) * n)[:, None]
    a, b = (found.panels[:, k][None, :] + level for k in (0, 1))
    quads = np.stack([a, b, b + n, a + n], axis=-1).reshape(-1, 4)
    missing = ~np.isfinite(points).all(axis=1)
    if missing.any():
        quads = quads[~missing[quads].any(axis=1)]
    triangles = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    edges = unique_edges(
        np.concatenate([quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]])
    )
    return SurfaceMesh(points, triangles.astype(np.uint32), data, outlines=edges)
