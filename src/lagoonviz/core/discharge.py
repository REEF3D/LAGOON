# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Discharge through a line and the water balance of an area, from a run's outputs.

At every place of the plan the velocity over the water's depth gives the transport ``q``
[m2/s], a vector: SFLOW's depth-averaged velocity times its depth; of NHFLOW, FNPF and CFD
the 3D output integrated from the bed to the surface (:class:`FlowOfVolume`), of CFD the
water alone. Then

- the **discharge** through a line of one or more legs is what of ``q`` crosses it,
  positive to the left of the line as drawn (*turned*: to the right), with the wetted area,
  the width, the mean velocity and level, and the volume that has passed;
- the **water balance** of an area adds up what crosses its sides and the volume in it: what
  flows in and is not found there is *unaccounted*: rain, seepage, a source in the area, or
  the error of the run and of what is read off its outputs.

The surface velocity of NHFLOW or FNPF times the depth stands in where a run has no 3D
output: right for long waves, too much under short ones and over a rough bed; it is said.

Tables are kept as those of placed gauges (:mod:`lagoonviz.core.sampling`), in the same
folder.
"""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lagoonviz.core.data import origin
from lagoonviz.core.data.mesh import SurfaceMesh
from lagoonviz.core.sampling import (
    FLOWS,
    READERS,
    RECIPE_MARK,
    VELOCITY,
    Places,
    Recipe,
    _level,
    _spacing,
    file_of,
)
from lagoonviz.core.statistics import (
    WET_DEPTH,
    depth_names,
    depth_of,
    uncertain,
    water_level,
    wet_share,
)

#: the sides of a rectangular domain, anticlockwise from its lower left corner
SIDES = ("y min", "x max", "y max", "x min")
UNITS = {
    "Q": "m3/s", "volume": "m3", "area": "m2", "width": "m", "level": "m", "velocity": "m/s",
    "Q forward": "m3/s", "Q back": "m3/s", "net inflow": "m3/s", "storage change": "m3/s",
    "inflow": "m3/s", "outflow": "m3/s", "storage": "m3", "inflow volume": "m3",
    "unaccounted volume": "m3", "water area": "m2",
}  # fmt: skip

CORNER_MARK = "# corner "

Progress = Callable[[float, str], None]


# ======================================================================== which output
def sources(case) -> list:
    """The outputs of a case the flow can be read from, the best first: SFLOW's surface,
    volumes, and last the surface velocity of the others."""
    if case is None:
        return []
    main = [d for d in case.main_datasets().values()]
    every = [*main, *(d for d in case.datasets.values() if d not in main)]
    averaged, volumes, surfaces = [], [], []
    for dataset in every:
        if dataset.components.get(VELOCITY) != 3 or not len(dataset.frames):
            continue
        if dataset.role in ("free_surface", "amr") and depth_names(dataset):
            if getattr(dataset, "volume", None) is not None and _made_of_volume(dataset):
                continue
            (averaged if dataset.solver == "SFLOW" else surfaces).append(dataset)
        elif dataset.kind == "UnstructuredGrid" and dataset.role == "volume":
            if dataset.solver != "CFD" or _level(dataset):
                volumes.append(dataset)
    averaged.sort(key=lambda d: d.role != "amr")
    if volumes and all(len(d.frames) < 2 for d in volumes) and any(
        len(d.frames) > 1 for d in surfaces
    ):  # fmt: skip
        return [*averaged, *surfaces, *volumes]
    return [*averaged, *volumes, *surfaces]


def _made_of_volume(dataset) -> bool:
    from lagoonviz.core.data.lagoon import VolumeTopDataset

    return isinstance(dataset, VolumeTopDataset)


def is_approximate(dataset) -> bool:
    """The surface velocity stands in for the mean over the depth."""
    return dataset.kind != "UnstructuredGrid" and dataset.solver != "SFLOW"


# ======================================================================== the transport
@dataclass
class Transport:
    """What flows at every place of the plan at an output."""

    mesh: SurfaceMesh  # (its heights: 0)
    q: np.ndarray  # (n, 2) [m2/s]
    depth: np.ndarray  # (n,) [m]
    level: np.ndarray  # (n,) the water level [m], NaN where dry
    wet: float = WET_DEPTH  # the depth above which land is wet [m]


class FlowOfSurface:
    """The transport of a surface output: its velocity times its depth."""

    def __init__(self, dataset, wet: float = WET_DEPTH) -> None:
        self.dataset, self.depths, self.wet = dataset, depth_names(dataset), wet
        self.share = wet_share(dataset)
        self.rim = _Rim()

    def read(self, index: int) -> Transport:
        mesh = self.dataset.read(index, sorted({VELOCITY, *self.depths, *self.share}))
        depth = np.maximum(np.nan_to_num(depth_of(mesh, self.depths)), 0.0)
        wet = self.wet + uncertain(mesh, self.depths)
        flow = np.nan_to_num(np.asarray(mesh.point_data[VELOCITY], np.float64)[:, :2])
        z = water_level(mesh, depth, wet, *(mesh.point_data[n] for n in self.share))
        found = Transport(mesh, flow * depth[:, None], depth, z, wet)
        # (LAGOON's own means over the cells of refined grids have no ghost cells in them, and
        # the nodes between two levels are not on the rim)
        return found if self.dataset.role == "amr" else self.rim.mended(found)


@dataclass
class _Columns:
    """The points of a volume in their columns (they stay there from output to output)."""

    low: np.ndarray  # indices of the lower ends of the pieces of the columns
    high: np.ndarray
    column: np.ndarray  # the column of each of these
    top: np.ndarray  # the index of the uppermost point of each column
    points: np.ndarray  # (columns, 3), z 0
    triangles: np.ndarray


class FlowOfVolume:
    """The transport of a 3D output: its velocity integrated over each column of the grid
    (σ-grids, stretched and curvilinear ones), of CFD where the level set says water."""

    def __init__(self, dataset, wet: float = WET_DEPTH) -> None:
        self.dataset, self.wet = dataset, wet
        self.level = _level(dataset)
        own = dataset.components
        self.solids = [n for n in ("topo", "solid") if own.get(n) == 1 and self.level]
        self.arrays = [VELOCITY, *([self.level[0]] if self.level else []), *self.solids]
        self._plans: dict[tuple, _Columns] = {}
        self.rim = _Rim()

    def _plan(self, frame, sizes: tuple[int, ...]) -> _Columns:
        plan = self._plans.get(sizes)
        if plan is None:
            pieces = [self.dataset._piece(path, point_arrays=[]) for path in frame.pieces]
            plan = self._plans[sizes] = _columns(pieces)
        return plan

    def read(self, index: int) -> Transport:
        frame = self.dataset.frames[index]
        pieces = [
            self.dataset._piece(path, point_arrays=self.arrays, with_cells=False)
            for path in frame.pieces
        ]
        plan = self._plan(frame, tuple(len(p.points) for p in pieces))
        z = np.concatenate([p.points[:, 2] for p in pieces]).astype(np.float64)
        flow = np.concatenate([p.point_data[VELOCITY][:, :2] for p in pieces]).astype(np.float64)
        flow = np.nan_to_num(flow)
        a, b, column = plan.low, plan.high, plan.column
        dz = np.maximum(z[b] - z[a], 0.0)
        n = len(plan.points)
        if self.level is None:
            part = 0.5 * (flow[a] + flow[b]) * dz[:, None]
            depth = np.bincount(column, dz, n)
            level = np.where(depth > self.wet, z[plan.top], np.nan)
        else:
            f = self._water(pieces)
            part, wet, up = _wet_parts(z[a], dz, f[a], f[b], flow[a], flow[b])
            depth = np.bincount(column, wet, n)
            level = np.full(n, -np.inf)
            np.maximum.at(level, column, np.where(wet > 0, up, -np.inf))
            level[~np.isfinite(level)] = np.nan
        q = np.stack([np.bincount(column, part[:, d], n) for d in (0, 1)], axis=1)
        mesh = SurfaceMesh(plan.points, plan.triangles, {})
        return self.rim.mended(Transport(mesh, q, depth, level, self.wet))

    def _water(self, pieces) -> np.ndarray:
        """Above 0 in the water: the level set, below 0 in the bed and in solids."""
        name, value = self.level
        f = np.concatenate([p.point_data[name] for p in pieces]).astype(np.float64) - value
        for solid in self.solids:
            other = np.concatenate([p.point_data[solid] for p in pieces]).astype(np.float64)
            # (distances both: the nearer surface; a volume fraction: in or out)
            f = np.minimum(f, other) if name == "phi" else np.where(other < 0, -0.5, f)
        return np.nan_to_num(f, nan=-1.0)


class _Rim:
    """The nodes on the rim of the plan take the values of the node beside them.

    REEF3D writes a mean of the cells around a node, on the rim with the ghost cells beyond
    a wall or a boundary: there the velocity comes out at three quarters or less. With the
    value of the cell the sum over the nodes is that over the cells again."""

    def __init__(self) -> None:
        self._of: tuple = ()

    def mended(self, flow: Transport) -> Transport:
        mesh = flow.mesh
        known = self._of
        if not known or known[0] is not mesh.triangles:
            if not known or not (
                np.array_equal(known[0], mesh.triangles) and len(known[1]) == len(mesh.points)
            ):
                known = (mesh.triangles, _inward(mesh.points, mesh.triangles))
            self._of = known
        to = known[1]
        return Transport(mesh, flow.q[to], flow.depth[to], flow.level[to], flow.wet)


def _inward(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """For each node the one its value is taken from: itself, or for those on the rim the
    nearest inner one (in a flume of one cell across, whose nodes are all on the rim, for
    its four corners the next ones along it)."""
    to = np.arange(len(points))
    if not len(triangles):
        return to
    corners = points[:, :2].astype(np.float64)[triangles]
    angle = np.zeros(len(points))
    for k in range(3):
        u = corners[:, (k + 1) % 3] - corners[:, k]
        v = corners[:, (k + 2) % 3] - corners[:, k]
        turn = np.abs(np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], (u * v).sum(axis=1)))
        angle += np.bincount(triangles[:, k], turn, len(points))
    a = np.concatenate([triangles[:, [0, 1, 2]].ravel(), triangles[:, [1, 2, 0]].ravel()])
    b = np.concatenate([triangles[:, [1, 2, 0]].ravel(), triangles[:, [0, 1, 2]].ravel()])
    better = angle[b] > angle[a] + 0.5
    a, b = a[better], b[better]
    far = np.linalg.norm(points[a, :2].astype(np.float64) - points[b, :2], axis=1)
    order = np.lexsort((far, a))
    a, b = a[order], b[order]
    first = np.append(True, a[1:] != a[:-1]) if len(a) else np.zeros(0, bool)
    to[a[first]] = b[first]
    return to[to]  # (a corner: by way of its neighbour on the rim)


def _wet_parts(z, dz, fa, fb, ua, ub):
    """Of pieces of columns with the level set ``fa`` at their lower and ``fb`` at their
    upper end: (transport, height of water, the water's upper end)."""
    in_a, in_b = fa > 0, fb > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        cut = np.clip(np.nan_to_num(fa / (fa - fb)), 0.0, 1.0)  # from the lower end
    share = np.where(in_a & in_b, 1.0, np.where(in_a, cut, np.where(in_b, 1.0 - cut, 0.0)))
    wet = share * dz
    # (at the surface the velocity of the end in the water: the air's says nothing)
    mean = np.where((in_a & in_b)[:, None], 0.5 * (ua + ub), np.where(in_a[:, None], ua, ub))
    up = np.where(in_b, z + dz, z + cut * dz)
    return mean * wet[:, None], wet, up


def _columns(pieces) -> _Columns:
    """The columns of a volume's points and the plan of its cells."""
    points = np.concatenate([np.asarray(p.points, np.float64) for p in pieces])
    owner = np.repeat(np.arange(len(pieces)), [len(p.points) for p in pieces])
    start = np.cumsum([0, *(len(p.points) for p in pieces)])
    cells = [
        np.asarray(p.connectivity, np.int64).reshape(-1, 8) + s
        for p, s in zip(pieces, start, strict=False)
        if len(p.connectivity) and len(p.connectivity) == 8 * len(p.offsets)
    ]
    if not cells:
        raise ValueError("the volume has no cells of eight corners to add up")
    cells = np.concatenate(cells)
    sides = np.linalg.norm(points[cells[:, 1], :2] - points[cells[:, 0], :2], axis=1)
    sides = sides[sides > 0]
    fine = 1e-3 * float(np.min(sides)) if len(sides) else 1e-6
    fine = max(fine, 4 * float(np.spacing(np.float32(np.abs(points[:, :2]).max()))))
    grid = np.round((points[:, :2] - points[:, :2].min(axis=0)) / fine).astype(np.int64)
    key = grid[:, 0] * (int(grid[:, 1].max()) + 1) + grid[:, 1]
    _known, first, column = np.unique(key, return_index=True, return_inverse=True)
    column = column.ravel()
    count = len(first)
    # a column on the rim of two ranks is written by both: the first one's
    holder = np.full(count, len(pieces))
    np.minimum.at(holder, column, owner)
    kept = np.flatnonzero(owner == holder[column])
    order = kept[np.lexsort((points[kept, 2], column[kept]))]
    same = column[order[1:]] == column[order[:-1]]
    low, high = order[:-1][same], order[1:][same]
    top = np.zeros(count, np.int64)
    top[column[order]] = order  # (the last of each: the uppermost)
    # the plan: each cell's lower face, once
    quads = column[cells[:, :4]]
    quads = quads[(np.sort(quads, axis=1)[:, 1:] != np.sort(quads, axis=1)[:, :-1]).all(axis=1)]
    if not len(quads):
        raise ValueError("the cells of the volume do not stand in columns")
    _once, nth = np.unique(np.sort(quads, axis=1), axis=0, return_index=True)
    quads = quads[nth]
    triangles = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    plan = np.column_stack([points[first, :2], np.zeros(count)])
    return _Columns(low, high, column[low], top, plan, triangles)


def flow_of(dataset, wet: float = WET_DEPTH):
    kind = FlowOfVolume if dataset.kind == "UnstructuredGrid" else FlowOfSurface
    return kind(dataset, wet)


# ======================================================================== lines and areas
class _Line:
    """The places a line is asked at: the middle of short pieces of its legs."""

    def __init__(self, a, b, spacing: float, turned: bool = False) -> None:
        a, b = np.asarray(a, np.float64)[:2], np.asarray(b, np.float64)[:2]
        way = b - a
        self.length = float(np.hypot(*way))
        n = int(np.clip(np.ceil(self.length / max(spacing, 1e-12)), 1, 5000))
        self.ds = self.length / n
        way = way / max(self.length, 1e-300)
        self.normal = np.array([-way[1], way[0]]) * (-1.0 if turned else 1.0)
        self.places = Places(a + (np.arange(n) + 0.5)[:, None] * self.ds * way)

    def ask(self, flow: Transport) -> dict[str, float]:
        self.places.look(flow.mesh)
        across = np.nan_to_num(self.places.values(flow.q) @ self.normal)
        depth = np.nan_to_num(self.places.values(flow.depth))
        wet = depth > flow.wet
        depth = np.where(wet, depth, 0.0)
        level = self.places.values(np.where(np.isfinite(flow.level), flow.level, 0.0))
        share = self.places.values(np.isfinite(flow.level).astype(float))
        with np.errstate(divide="ignore", invalid="ignore"):
            level = np.where(share > 0.01, level / share, np.nan)
        known = wet & np.isfinite(level)
        return {
            "Q": float(across.sum() * self.ds),
            "Q forward": float(np.maximum(across, 0).sum() * self.ds),
            "Q back": float(np.minimum(across, 0).sum() * self.ds),
            "area": float(depth.sum() * self.ds),
            "width": float(wet.sum() * self.ds),
            "level sum": float(level[known].sum() * self.ds),
            "level width": float(known.sum() * self.ds),
        }

    @property
    def outside(self) -> float:
        """How much of it lies outside the output (once asked) [m]."""
        return float((self.places.nodes[:, 0] < 0).sum() * self.ds)


class _Area:
    """The volume of water in a polygon (anticlockwise; None: everywhere)."""

    def __init__(self, polygon: np.ndarray | None) -> None:
        self.polygon = polygon
        self._of: tuple | None = None
        self.weights = np.zeros(0)

    def ask(self, flow: Transport) -> dict[str, float]:
        points, triangles = flow.mesh.points, flow.mesh.triangles
        known = self._of
        if (
            known is None
            or known[0] != len(triangles)
            or not np.array_equal(known[1], points[:, :2])
        ):
            self.weights = _weights(points.astype(np.float64), triangles, self.polygon)
            self._of = (len(triangles), points[:, :2].copy())
        return {
            "storage": float(self.weights @ flow.depth),
            "water area": float(self.weights @ (flow.depth > flow.wet)),
        }


def _within(places: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Which places lie in a polygon."""
    inside = np.zeros(len(places), bool)
    x, y = places[:, 0], places[:, 1]
    for (x0, y0), (x1, y1) in zip(polygon, np.roll(polygon, -1, axis=0), strict=True):
        if y0 == y1:
            continue
        crosses = (y0 > y) != (y1 > y)
        inside ^= crosses & (x < x0 + (y - y0) * (x1 - x0) / (y1 - y0))
    return inside


#: how finely a triangle that the polygon cuts is divided (its share: 1 in this squared)
_PARTS = 12


def _weights(points, triangles, polygon) -> np.ndarray:
    """The area each point stands for within the polygon [m2]."""
    corners = points[:, :2][triangles]
    u, v = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    area = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    share = np.full((len(triangles), 3), 1.0 / 3.0)
    if polygon is not None:
        low, high = corners.min(axis=1), corners.max(axis=1)
        near = (high >= polygon.min(axis=0)).all(axis=1) & (low <= polygon.max(axis=0)).all(axis=1)
        inside = np.zeros((len(triangles), 3), bool)
        inside[near] = _within(corners[near].reshape(-1, 2), polygon).reshape(-1, 3)
        cut = near & ~inside.all(axis=1)
        whole = inside.all(axis=1)
        # (a corner or a side of the polygon may lie in a triangle whose corners are all in)
        for a, b in zip(polygon, np.roll(polygon, -1, axis=0), strict=True):
            touched = (high >= np.minimum(a, b)).all(axis=1) & (low <= np.maximum(a, b)).all(axis=1)
            cut |= touched & near
        share = np.where((whole & ~cut)[:, None], share, 0.0)
        if cut.any():
            i, j = np.meshgrid(np.arange(_PARTS), np.arange(_PARTS))
            keep = i + j < _PARTS
            up = np.stack([(i[keep] + 1 / 3), (j[keep] + 1 / 3)], axis=1) / _PARTS
            down = i + j < _PARTS - 1
            up = np.concatenate(
                [up, np.stack([(i[down] + 2 / 3), (j[down] + 2 / 3)], axis=1) / _PARTS]
            )
            bary = np.column_stack([1 - up.sum(axis=1), up])  # (parts, 3), equal parts
            places = np.einsum("pk,tkd->tpd", bary, corners[cut])
            hit = _within(places.reshape(-1, 2), polygon).reshape(places.shape[:2])
            share[cut] = (hit @ bary) / len(bary)
    return np.bincount(triangles.ravel(), (share * area[:, None]).ravel(), len(points))


def rectangle(mesh: SurfaceMesh, spacing: float) -> np.ndarray:
    """The outline of a rectangular output, a cell inside its rim (the values on the rim
    are half those of the walls and boundaries); ValueError for another shape."""
    p = mesh.points[:, :2].astype(np.float64)
    low, high = p.min(axis=0), p.max(axis=0)
    size = high - low
    whole = float(_weights(p, mesh.triangles, None).sum())
    if abs(whole - size.prod()) > 0.01 * size.prod():
        raise ValueError("the domain is no rectangle: draw the area")
    inset = np.where(size > 6 * spacing, spacing, 0.0)
    (x0, y0), (x1, y1) = low + inset, high - inset
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


# ======================================================================== over the run
@dataclass
class Flows:
    """What was worked out: a value per output for each column."""

    times: np.ndarray
    columns: dict[str, np.ndarray]
    points: np.ndarray
    solver: str = ""
    label: str = ""
    notes: list[str] = field(default_factory=list)
    #: how far off the volumes may be, from the outputs' interval [m3]
    unsure: float = 0.0


class _Measured:
    """A recipe's lines or sides, asked at every output."""

    def __init__(self, dataset, recipe: Recipe, first: Transport, where: origin.Origin) -> None:
        spacing = 0.5 * (recipe.spacing or _plan_spacing(first.mesh) or _spacing(dataset))
        corners = np.asarray(recipe.points, np.float64).reshape(-1, 2)
        corners = where.points(corners) if len(corners) else corners
        self.sides: list[str] = []
        self.area: _Area | None = None
        if recipe.kind == "balance":
            if len(corners):
                corners = _anticlockwise(corners)
                self.sides = [f"side {k + 1}" for k in range(len(corners))]
            else:
                corners = rectangle(first.mesh, 2 * spacing)
                self.sides = list(SIDES)
            ends = zip(corners, np.roll(corners, -1, axis=0), strict=True)
            self.area = _Area(corners)
        else:
            ends = zip(corners[:-1], corners[1:], strict=True)
        lines = [_Line(a, b, spacing, recipe.turned) for a, b in ends]
        self.lines = [line for line in lines if line.length > 0]
        if not self.lines:
            raise ValueError("a line needs two different points")
        self.dataset, self.where, self.corners = dataset, where, corners
        self.rows: list[list[dict[str, float]]] = []
        self.stored: list[dict[str, float]] = []

    def ask(self, flow: Transport) -> None:
        self.rows.append([line.ask(flow) for line in self.lines])
        if self.area is not None:
            self.stored.append(self.area.ask(flow))

    def flows(self, times: np.ndarray) -> Flows:
        """What came out over all outputs."""
        dataset, lines, rows = self.dataset, self.lines, self.rows
        out = Flows(times, {}, self.corners.copy(), dataset.solver, dataset.label)
        out.points[:, :2] += self.where.shift
        length, outside = sum(ln.length for ln in lines), sum(ln.outside for ln in lines)
        if outside > 0.999 * length:
            raise ValueError("the line lies outside the output")
        if outside > 0.01 * length:
            out.notes.append(f"{outside:.4g} of {length:.4g} m lie outside the output")
        if is_approximate(dataset):
            out.notes.append("from the surface velocity (no 3D output): an estimate")
        of = {n: np.array([[one[n] for one in row] for row in rows]) for n in rows[0][0]}
        if self.area is None:
            out.columns = _through(times, of)
        else:
            out.columns = _balance(times, of["Q"], self.sides, self.stored)
        rate = out.columns["Q" if self.area is None else "net inflow"]
        out.unsure = max(_unsure(times, v) for v in (rate, *_starting(times, of["Q"])))
        passed = out.columns["volume" if self.area is None else "inflow volume"]
        if len(times) < 3 or out.unsure > 0.02 * float(np.ptp(passed)):
            how = "" if len(times) < 3 else f" (by about {out.unsure:.2g} m3)"
            out.notes.append(f"the outputs are too far apart for exact volumes{how}")
        return out


def measure_all(
    dataset,
    times: np.ndarray,
    recipes: list[Recipe],
    progress: Progress | None = None,
    where: origin.Origin = origin.NONE,
    wet: float = WET_DEPTH,
) -> list[Flows | ValueError]:
    """:func:`measure` for several lines and areas with the outputs read once; the error
    in place of one that cannot be."""
    times = np.asarray(times, np.float64)
    reader = flow_of(dataset, wet)
    count = min(len(dataset.frames), len(times))
    if not count:
        raise ValueError("the output has nothing in it")
    first = reader.read(0)
    asked: list[_Measured | ValueError] = []
    for recipe in recipes:
        try:
            asked.append(_Measured(dataset, recipe, first, where))
        except ValueError as error:
            asked.append(error)
    if all(isinstance(one, ValueError) for one in asked):
        return asked
    readers = min(READERS, 2 if dataset.kind == "UnstructuredGrid" else READERS)
    with ThreadPoolExecutor(readers, thread_name_prefix="lagoon-flow") as pool:
        ahead: deque = deque()
        try:
            for k in range(count):
                while len(ahead) < 2 * readers and k + len(ahead) < count:
                    n = k + len(ahead)
                    ahead.append(pool.submit(reader.read, n) if n else pool.submit(lambda: first))
                if progress is not None:
                    progress(k / count, f"Output {k + 1} of {count}")
                flow = ahead.popleft().result()
                for one in asked:
                    if isinstance(one, _Measured):
                        one.ask(flow)
        finally:
            for waiting in ahead:
                waiting.cancel()
    if progress is not None:
        progress(1.0, "Written")
    out: list[Flows | ValueError] = []
    for one in asked:
        try:
            out.append(one.flows(times[:count]) if isinstance(one, _Measured) else one)
        except ValueError as error:
            out.append(error)
    return out


def measure(
    dataset,
    times: np.ndarray,
    recipe: Recipe,
    progress: Progress | None = None,
    where: origin.Origin = origin.NONE,
    wet: float = WET_DEPTH,
) -> Flows:
    """The discharge through a recipe's line, or the balance of its area, at every output.
    ``wet``: the depth above which land counts as wet [m]."""
    (found,) = measure_all(dataset, times, [recipe], progress, where, wet)
    if isinstance(found, ValueError):
        raise found
    return found


def _plan_spacing(mesh: SurfaceMesh) -> float:
    t = mesh.triangles[:: max(len(mesh.triangles) // 20_000, 1)]
    a, b, c = (mesh.points[t[:, k], :2].astype(np.float64) for k in range(3))
    area = 0.5 * np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    return float(np.sqrt(2 * np.median(area))) if len(t) else 0.0


def _anticlockwise(corners: np.ndarray) -> np.ndarray:
    x, y = corners.T
    twice = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if abs(twice) < 1e-12:
        raise ValueError("the corners enclose no area")
    return corners if twice > 0 else corners[::-1]


def _passed(times: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """What a rate adds up to since the first output."""
    if len(times) < 2:
        return np.zeros(len(times))
    return np.append(0.0, np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(times)))


def _unsure(times: np.ndarray, rate: np.ndarray) -> float:
    """How far off the volume that has passed may be, from every other output alone."""
    if len(times) < 3:
        return float("inf")
    n = len(times) - (len(times) + 1) % 2
    half = _passed(times[:n:2], rate[:n:2])
    off = float(np.abs(half - _passed(times[:n], rate[:n])[::2]).max()) / 3.0
    if _sets_in(rate):
        off = max(off, 0.5 * abs(float(rate[1])) * float(times[1] - times[0]))
    return off


def _sets_in(rate: np.ndarray) -> bool:
    """Whether a flow begins at some time between the first two outputs."""
    most = float(np.abs(rate).max())
    return most > 0 and abs(rate[0]) < 0.01 * most and abs(rate[1]) > 0.3 * most


def _starting(times: np.ndarray, through: np.ndarray) -> list[np.ndarray]:
    """Of the flow through each side (outputs, sides) those that set in late: what is not
    known of one is not made good by another."""
    if len(times) < 3:
        return []
    return [one for one in through.T if _sets_in(one) and np.ptp(one) > 0]


def _through(times, of) -> dict[str, np.ndarray]:
    each = {n: v.sum(axis=1) for n, v in of.items()}
    with np.errstate(divide="ignore", invalid="ignore"):
        velocity = np.where(each["area"] > 0, each["Q"] / each["area"], np.nan)
        wide = each["level width"]
        level = np.where(wide > 0, each["level sum"] / wide, np.nan)
    return {
        "Q": each["Q"],
        "volume": _passed(times, each["Q"]),
        "area": each["area"],
        "width": each["width"],
        "level": level,
        "velocity": velocity,
        "Q forward": each["Q forward"],
        "Q back": each["Q back"],
    }


def _balance(times, through, sides, stored) -> dict[str, np.ndarray]:
    """``through``: (outputs, sides) into the area."""
    storage = np.array([s["storage"] for s in stored])
    net = through.sum(axis=1)
    came = _passed(times, net)
    change = np.gradient(storage, times) if len(times) > 1 else np.full(len(times), np.nan)
    return {
        "net inflow": net,
        "storage change": change,
        "inflow": np.maximum(through, 0).sum(axis=1),
        "outflow": -np.minimum(through, 0).sum(axis=1),
        "storage": storage,
        "inflow volume": came,
        "unaccounted volume": storage - storage[0] - came,
        "water area": np.array([s["water area"] for s in stored]),
        **{side: through[:, k] for k, side in enumerate(sides)},
    }


def summary(found: Flows) -> str:
    """What came out, in a few words."""
    c = found.columns
    if "Q" in c:
        k = int(np.argmax(np.abs(c["Q"])))
        return (
            f"highest discharge {c['Q'][k]:.4g} m3/s at {found.times[k]:.6g} s, "
            f"{c['volume'][-1]:.4g} m3 passed"
        )
    missing = float(np.abs(c["unaccounted volume"]).max())
    return (
        f"{c['storage'][-1]:.4g} m3 of water at the end, {c['inflow volume'][-1]:.4g} m3 net "
        f"inflow, unaccounted at most {missing:.3g} m3"
    )


# ======================================================================== kept
def write(recipe: Recipe, found: Flows, folder: Path) -> Path:
    """Keep a table in the case folder (written beside, then put in place)."""
    path = file_of(folder, recipe, found.solver)
    path.parent.mkdir(parents=True, exist_ok=True)
    what = "Discharge through a line" if recipe.kind == "discharge" else "Water balance"
    names = [f"{n} [{UNITS.get(n, 'm3/s')}]" for n in found.columns]
    lines = [
        f"# {what}, worked out after the run by LAGOON from {found.label}",
        RECIPE_MARK + recipe.text(),
        *(f"# {note}" for note in found.notes),
        *(f"{CORNER_MARK}{p[0]:.10g} {p[1]:.10g}" for p in found.points),
        "",
        "\t".join(["time [s]", *names]),
    ]
    table = np.column_stack([found.times, *found.columns.values()])
    table = np.where(np.isfinite(table), table, -1e20)
    lines += ["\t".join(f"{value:.8g}" for value in row) for row in table]
    part = path.with_name(path.name + ".part")
    part.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(part, path)
    return path


def line_of(path: Path) -> tuple[Recipe, np.ndarray] | None:
    """The recipe of a table of flows and the corners of its line or area as they were
    used (n, 2), in the coordinates of the files; None for another table."""
    recipe, corners = None, []
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.startswith(RECIPE_MARK):
                    recipe = Recipe.read(line[len(RECIPE_MARK) :])
                elif line.startswith(CORNER_MARK):
                    corners.append([float(v) for v in line[len(CORNER_MARK) :].split()])
                elif not line.startswith("#"):
                    break
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if recipe is None or recipe.kind not in FLOWS or len(corners) < 2:
        return None
    return recipe, np.array(corners, np.float64).reshape(-1, 2)


def drawn(recipe: Recipe, corners: np.ndarray) -> np.ndarray:
    """A line or an area as segments (n, 2, 2): with an arrow at each leg to where its
    discharge is positive."""
    if recipe.kind == "balance":
        return np.stack([corners, np.roll(corners, -1, axis=0)], axis=1)
    legs = np.stack([corners[:-1], corners[1:]], axis=1)
    way = legs[:, 1] - legs[:, 0]
    length = np.linalg.norm(way, axis=1)
    legs, way = legs[length > 0], way[length > 0] / length[length > 0, None]
    across = np.column_stack([-way[:, 1], way[:, 0]]) * (-1.0 if recipe.turned else 1.0)
    size = 0.15 * float(length.sum())
    middle = legs.mean(axis=1)
    tip = middle + size * across
    barbs = [tip - 0.3 * size * across + s * 0.15 * size * way for s in (-1, 1)]
    return np.concatenate(
        [legs, np.stack([middle, tip], axis=1), *(np.stack([b, tip], axis=1) for b in barbs)]
    )


__all__ = [
    "FLOWS", "Flows", "FlowOfSurface", "FlowOfVolume", "SIDES", "drawn", "flow_of",
    "is_approximate", "line_of",
    "measure", "measure_all", "rectangle", "sources", "summary", "write",
]  # fmt: skip
