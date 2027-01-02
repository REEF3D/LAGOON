# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Gauges and sections placed after the run: what its outputs have at points and along
lines, over all of them (no Qt, no drawing).

REEF3D's gauges (P 51) and free surface lines (P 52) must be known before a run. These
are read from the outputs it wrote::

    recipe = Recipe("gauges", [(2.0, 0.1), (3.5, 0.1)], name="Gauges 1")
    write(recipe, sample(source, times, recipe), folder)      # LAGOON_Gauges/...

- **Gauges** become a table as REEF3D's wave gauges are (``LAGOON_Gauges``): ``P1`` is the
  surface elevation, as there, ``P1 depth``, ``P1 speed``, ``P1 u`` ... what else the
  output has. So everything that takes REEF3D's gauges takes these: plots, spectra,
  reflection, RAO, measured data, figures, campaigns. With a height z a point lies in the
  volume (a velocity or pressure probe).
- A **section** is a line of one or more legs drawn over the domain (``LAGOON_Sections``):
  the surface, the depth, the bed, the velocity along and across it, at every output; read
  as free surface lines are (:class:`SectionSet`).

A value lies on the surface as it is drawn: weighted from the three corners of the
triangle at the place. CFD's free surface is cut from the volume (the highest one where
it overturns). The outputs' interval limits what gauges see: a wave needs some ten outputs
a period for its height, an impact's peak falls between two.
"""

from __future__ import annotations

import json
import os
import re
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from lagoonviz.core.data import origin
from lagoonviz.core.data.mesh import SurfaceMesh
from lagoonviz.core.data.near import near
from lagoonviz.core.data.profiles import Profile, ProfileLine, ProfileSet

GAUGES, SECTIONS = "LAGOON_Gauges", "LAGOON_Sections"
#: kinds of recipes that ask what flows (:mod:`lagoonviz.core.discharge`)
FLOWS = ("discharge", "balance")
#: the kinds, their names and how many points they need
KINDS = {
    "gauges": ("Gauges", 1),
    "section": ("Section", 2),
    "discharge": ("Discharge", 2),
    "balance": ("Water balance", 3),
    "verticals": ("Profiles", 1),
}
#: a gauge table's line with the recipe it was made from
RECIPE_MARK = "# recipe "
#: points along a section at most, and unasked for
MOST, USUAL = 5000, 800
#: outputs read at a time
READERS = min(4, os.cpu_count() or 1)
#: roles of outputs gauges and sections are read from, the first there is unless asked
#: (refined blocks before the coarse surface under them, as the case opens)
ROLES = ("amr", "free_surface", "water_surface", "volume", "bed", "seastate")
#: names of the water's surface height above still water, of a depth and of a velocity
ETA, DEPTH, VELOCITY = "eta", "depth", "velocity"

UNITS = {
    ETA: "m", DEPTH: "m", "elevation": "m", "bed": "m", "WL": "m", "waterlevel": "m",
    "pressure": "Pa", "speed": "m/s", "u": "m/s", "v": "m/s", "w": "m/s",
    "along": "m/s", "across": "m/s", "Hs": "m", "Tp": "s",
}  # fmt: skip

Progress = Callable[[float, str], None]


@dataclass
class Recipe:
    """What to read.

    ``kind``: of :data:`KINDS`; ``points``: (x, y) each or, in the volume, (x, y, z),
    in the coordinates of the case's files (:mod:`lagoonviz.core.data.origin`);
    ``source``: the output's key (empty: the free surface); ``variables`` besides the
    elevation (None: velocity and depth where there are); ``spacing`` of a section's
    points [m] (0: the grid's); ``turned``: a discharge positive to the right of its line.
    A balance without points is that of the whole domain."""

    kind: str
    points: list[tuple[float, ...]]
    source: str = ""
    variables: list[str] | None = None
    spacing: float = 0.0
    name: str = ""
    turned: bool = False

    def __post_init__(self) -> None:
        self.points = [tuple(float(v) for v in p) for p in self.points]
        if self.kind not in KINDS:
            raise ValueError(f"{self.kind!r} is none of {', '.join(KINDS)}")
        word, fewest = KINDS[self.kind]
        if self.kind == "balance" and not self.points:
            return
        if len(self.points) < fewest:
            needs = "a point" if fewest == 1 else f"{fewest} points"
            raise ValueError(f"{word}: {needs} at least")
        if len({len(p) for p in self.points}) > 1 or len(self.points[0]) not in (2, 3):
            raise ValueError("points are x y each, or x y z each")
        if not np.isfinite(np.asarray(self.points)).all():
            raise ValueError("a point is no number")
        if self.kind != "gauges" and len(self.points[0]) == 3:
            raise ValueError(f"{word}: drawn from above, x y (Slice cuts a volume)")

    @property
    def in_volume(self) -> bool:
        return bool(self.points) and len(self.points[0]) == 3

    @classmethod
    def read(cls, text: str) -> Recipe:
        found = json.loads(text)
        found["points"] = [tuple(p) for p in found["points"]]
        return cls(**{k: v for k, v in found.items() if k in cls.__dataclass_fields__})

    def text(self) -> str:
        return json.dumps(asdict(self))


@dataclass
class Sample:
    """What was read: values (outputs, points[, 3]) by name, at the run's own times."""

    times: np.ndarray
    points: np.ndarray  # (n, 2) or (n, 3), in the coordinates of the files
    values: dict[str, np.ndarray]
    solver: str = ""
    label: str = ""
    #: a section: the distance along it, and the unit vector of its leg at each point
    s: np.ndarray | None = None
    way: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)


# ======================================================================== where
class Places:
    """Points looked up in the triangles of a mesh, seen along an axis (from above)."""

    def __init__(self, points: np.ndarray, axes: tuple[int, int] = (0, 1)) -> None:
        self.points = np.asarray(points, np.float64).reshape(-1, 2)
        self.axes = axes
        self.nodes: np.ndarray | None = None
        self.weights: np.ndarray | None = None
        self._of: tuple | None = None

    def look(self, mesh: SurfaceMesh, highest: bool = True) -> None:
        """Find the points in ``mesh``: the triangle's corners and their weights (nodes
        -1: outside). Where several lie over each other the highest one. As before while
        the grid does not change (surfaces of a sigma grid move only up and down)."""
        plan = mesh.points[:, self.axes]
        triangles = mesh.triangles
        if self._of is not None and self._of[:2] == (len(plan), len(triangles)):
            known = self.nodes[self.nodes[:, 0] >= 0]
            if np.array_equal(plan[known], self._of[2]):
                return
        n = len(self.points)
        nodes, weights = np.full((n, 3), -1, np.int64), np.zeros((n, 3))
        if len(triangles) and n:
            owner, which, w = _inside(plan.astype(np.float64), triangles, self.points)
            if len(owner):
                up = 3 - sum(self.axes)
                height = np.einsum("ij,ij->i", mesh.points[triangles[which], up], w)
                order = np.lexsort((height if highest else -height, owner))
                last = np.append(np.flatnonzero(np.diff(owner[order])), len(order) - 1)
                best = order[last]
                nodes[owner[best]], weights[owner[best]] = triangles[which[best]], w[best]
        self.nodes, self.weights = nodes, weights
        self._beside(plan, triangles)
        self._of = (len(plan), len(triangles), plan[self.nodes[self.nodes[:, 0] >= 0]])

    def _beside(self, plan, triangles) -> None:
        """Points just past the rim (a wall, a tank one cell wide): the nearest corner."""
        out = np.flatnonzero(self.nodes[:, 0] < 0)
        if not len(out) or not len(triangles):
            return
        some = triangles[:: max(len(triangles) // 2000, 1)]
        size = np.median(np.linalg.norm(plan[some[:, 0]] - plan[some[:, 1]], axis=1))
        used = np.unique(triangles)
        from scipy.spatial import cKDTree

        gap, near = cKDTree(plan[used]).query(self.points[out], distance_upper_bound=0.75 * size)
        close = np.isfinite(gap)
        self.nodes[out[close]] = used[near[close]][:, None]
        self.weights[out[close]] = (1.0, 0.0, 0.0)

    def values(self, field_values: np.ndarray) -> np.ndarray:
        """A point array of the mesh at the places (NaN outside)."""
        found = np.asarray(field_values, np.float64)
        shape = (len(self.points), *found.shape[1:])
        out = np.full(shape, np.nan)
        ok = self.nodes[:, 0] >= 0
        corners = found[self.nodes[ok]]
        out[ok] = np.einsum("ij,ij...->i...", self.weights[ok], corners)
        return out


def _inside(plan, triangles, points):
    """(point, triangle, weights) of every triangle over a point."""
    a, b, c = (plan[triangles[:, k]] for k in range(3))
    low, high = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
    # the points in order along the axis they spread over most: few per triangle
    d = int(np.argmax(np.ptp(points, axis=0)))
    order = np.argsort(points[:, d], kind="stable")
    line = points[order, d]
    size = 1e-9 * max(float(np.abs(plan).max(initial=1.0)), 1.0)
    first = np.searchsorted(line, low[:, d] - size, "left")
    last = np.searchsorted(line, high[:, d] + size, "right")
    e = 1 - d
    across = (high[:, e] + size >= points[:, e].min()) & (low[:, e] - size <= points[:, e].max())
    count = np.where(across, last - first, 0)
    if count.sum() > 20 * (len(points) + len(triangles)) + 100_000:
        return _inside_binned(a, b, c, low, high, points, size)
    which = np.repeat(np.arange(len(triangles)), count)
    if not len(which):
        return which, which, np.zeros((0, 3))
    offset = np.arange(len(which)) - np.repeat(np.cumsum(count) - count, count)
    owner = order[first[which] + offset]
    p = points[owner]
    ok = (p[:, e] >= low[which, e] - size) & (p[:, e] <= high[which, e] + size)
    return _weighted(a, b, c, points, owner[ok], which[ok])


def _weighted(a, b, c, points, owner, which):
    """Of pairs (point, triangle) those where the point is inside, with its weights."""
    p, pa, pb, pc = points[owner], a[which], b[which], c[which]
    area = (pb[:, 0] - pa[:, 0]) * (pc[:, 1] - pa[:, 1]) - (pc[:, 0] - pa[:, 0]) * (
        pb[:, 1] - pa[:, 1]
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        wb = (
            (p[:, 0] - pa[:, 0]) * (pc[:, 1] - pa[:, 1])
            - (pc[:, 0] - pa[:, 0]) * (p[:, 1] - pa[:, 1])
        ) / area
        wc = (
            (pb[:, 0] - pa[:, 0]) * (p[:, 1] - pa[:, 1])
            - (p[:, 0] - pa[:, 0]) * (pb[:, 1] - pa[:, 1])
        ) / area
        w = np.stack([1 - wb - wc, wb, wc], axis=1)
    ok = np.isfinite(w).all(axis=1) & (w > -1e-6).all(axis=1)
    return owner[ok], which[ok], np.clip(w[ok], 0, 1)


def _inside_binned(a, b, c, low, high, points, size):
    """:func:`_inside` for many points all over a surface: the triangles sorted into the
    squares of a plan, each point asked against those of its square."""
    start = low.min(axis=0) - size
    span = np.maximum(high.max(axis=0) + size - start, 1e-300)
    side = max(float(np.median(high - low)), float(np.sqrt(span.prod() / (4 * len(low)))), 1e-300)
    while True:  # (a stretched grid's large triangles lie over many squares)
        shape = np.maximum(np.ceil(span / side).astype(np.int64), 1)
        first = np.clip(((low - size - start) / side).astype(np.int64), 0, shape - 1)
        last = np.clip(((high + size - start) / side).astype(np.int64), 0, shape - 1)
        wide = last - first + 1
        count = wide.prod(axis=1)
        if count.sum() <= 40 * len(low) or shape.max() == 1:
            break
        side *= 2
    which = np.repeat(np.arange(len(low)), count)
    nth = np.arange(len(which)) - np.repeat(np.cumsum(count) - count, count)
    i = first[which, 0] + nth % wide[which, 0]
    j = first[which, 1] + nth // wide[which, 0]
    square = j * shape[0] + i
    order = np.argsort(square, kind="stable")
    square, which = square[order], which[order]
    at = ((points - start) / side).astype(np.int64)
    known = np.flatnonzero(((points >= start) & (at < shape)).all(axis=1))
    mine = at[known, 1] * shape[0] + at[known, 0]
    begin = np.searchsorted(square, mine, "left")
    many = np.searchsorted(square, mine, "right") - begin
    found = []
    for part in np.array_split(np.arange(len(known)), int(many.sum()) // 4_000_000 + 1):
        if not len(part):
            continue
        n = many[part]
        nth = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        found.append(
            _weighted(
                a, b, c, points, np.repeat(known[part], n), which[np.repeat(begin[part], n) + nth]
            )
        )
    if not found:
        nothing = np.zeros(0, np.int64)
        return nothing, nothing, np.zeros((0, 3))
    return tuple(np.concatenate(one) for one in zip(*found, strict=True))


def along(points, spacing: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points on a line of legs every ``spacing``: (places (n, 2), distance along it,
    the leg's unit vector at each)."""
    corners = np.asarray(points, np.float64)[:, :2]
    legs = np.diff(corners, axis=0)
    long = np.hypot(*legs.T)
    corners, legs = corners[np.append(True, long > 0)], legs[long > 0]
    long = long[long > 0]
    if not len(long):
        raise ValueError("a section needs two different points")
    total = np.append(0.0, np.cumsum(long))
    count = int(np.clip(round(total[-1] / max(spacing, 1e-12)), 1, MOST - 1))
    # evenly, and the corners themselves
    s = np.unique(np.round(np.concatenate([np.linspace(0, total[-1], count + 1), total]), 9))
    s = s[np.append(True, np.diff(s) > 1e-6 * total[-1])]
    leg = np.clip(np.searchsorted(total, s, "right") - 1, 0, len(long) - 1)
    way = legs[leg] / long[leg, None]
    return corners[leg] + (s - total[leg])[:, None] * way, s, way


# ======================================================================== what
def sources(case, volume: bool = False) -> list:
    """The outputs of a case gauges and sections can be read from, the one taken unless
    asked first. ``volume``: for points with a height."""
    if case is None:
        return []
    main = case.main_datasets()
    found = []
    for role in ("volume",) if volume else ROLES:
        lead = main.get(role) or case.by_role(role)
        same = [d for d in case.datasets.values() if d.role == role]
        for dataset in [lead, *same] if lead is not None else []:
            if dataset in found or dataset.role != role or not len(dataset.frames):
                continue
            if role == "volume" and not volume and not _level(dataset):
                continue  # (no free surface in it)
            if role == "volume" and dataset.kind != "UnstructuredGrid":
                continue
            found.append(dataset)
    return found


def _level(dataset) -> tuple[str, float] | None:
    """The iso-surface that is a volume's free surface (CFD); None: it has none."""
    from lagoonviz.core.data.reef3d_values import plic_marker_phi

    if dataset.kind != "UnstructuredGrid" or "phi" not in dataset.components:
        return None
    return ("VOF", 0.5) if plic_marker_phi(dataset) else ("phi", 0.0)


def variables_of(dataset) -> list[str]:
    """What gauges and sections can take from an output besides the elevation."""
    from lagoonviz.core.statistics import depth_names

    names = [n for n, c in dataset.components.items() if c in (1, 3) and n != ETA]
    if depth_names(dataset):
        names = [DEPTH, *(n for n in names if n not in (DEPTH, "WL", "waterlevel"))]
    return names


def usual_variables(dataset, volume: bool = False) -> list[str]:
    """Those taken unless asked (``volume``: at points with a height)."""
    wanted = (VELOCITY, DEPTH)
    if volume:
        wanted = (VELOCITY, "pressure")
    elif dataset.role in ("bed", "seastate"):
        wanted = (VELOCITY, DEPTH, "Hs", "Tp")
    return [v for v in wanted if v in variables_of(dataset)]


class _Reader:
    """An output's values at places, frame by frame."""

    def __init__(self, dataset, recipe: Recipe, places: np.ndarray, still: float | None, wet=0.01):
        from lagoonviz.core.statistics import depth_names, wet_share

        self.dataset, self.still, self.wet = dataset, still, wet
        self.volume = recipe.in_volume
        self.level = None if self.volume else _level(dataset)
        wanted = recipe.variables
        if wanted is None:
            wanted = usual_variables(dataset, self.volume)
        known = variables_of(dataset)
        unknown = [v for v in wanted if v not in known]
        if unknown:
            raise ValueError(f"{dataset.label} has no {', '.join(unknown)}")
        self.wanted = list(wanted)
        self.depth = depth_names(dataset) if DEPTH in self.wanted else ()
        self.arrays = sorted(
            {*self.depth, *(v for v in self.wanted if v != DEPTH or not self.depth)}
        )
        #: (what the water's edge is told by, of a surface that says it)
        flat = not self.volume and self.level is None
        self.edge = (depth_names(dataset), wet_share(dataset)) if flat else ((), ())
        if all(self.edge):
            self.arrays = sorted({*self.arrays, *self.edge[0], *self.edge[1]})
        if self.volume:  # cut by planes, looked up in them
            d = int(len(np.unique(places[:, 1])) > len(np.unique(places[:, 0])))
            self.axis = 1 - d  # the planes' normal: that with the fewer of them
            self.planes = []
            for value in np.unique(places[:, self.axis]):
                at = np.flatnonzero(places[:, self.axis] == value)
                axes = (1 - self.axis, 2)
                self.planes.append((float(value), at, Places(places[at][:, axes], axes)))
        else:
            self.places = Places(places[:, :2])
        #: only the cells round the places are read, where the output lets it
        self.near = near(dataset, places) if flat else None
        self.count = len(places)

    def fetch(self, index: int) -> list[SurfaceMesh]:
        """What is read of an output (in any thread)."""
        if self.volume:
            planes = [value for value, _at, _places in self.planes]
            return [self.dataset.read_slice(index, self.axis, v, self.arrays) for v in planes]
        if self.level is not None:
            name, value = self.level
            options = {"grid_lines": False, "water_side": name == "phi"}
            return [self.dataset.read_iso(index, name, value, self.arrays, **options)]
        return [(self.near or self.dataset).read(index, self.arrays)]

    def values(self, meshes: list[SurfaceMesh]) -> dict[str, np.ndarray]:
        """The values at the places, from what :meth:`fetch` read (one output at a time)."""
        if self.volume:
            return self._in_volume(meshes)
        mesh = meshes[0]
        found: dict[str, np.ndarray] = {}
        if not mesh.n_triangles:
            nothing = np.full(self.count, np.nan)
            for name in self.wanted:
                width = self.dataset.components.get(name, 1)
                found[name] = np.full((self.count, 3), np.nan) if width == 3 else nothing
            return {"z": nothing, **({} if self.still is None else {ETA: nothing}), **found}
        self.places.look(mesh)
        at = self.places.values
        found["z"] = at(mesh.points[:, 2])
        if all(self.edge):
            found["z"] = self._level_at_edges(mesh, found["z"])
        # (from the surface's own height, not its variable "eta": that is half of it in
        # 2D flumes written by FNPF until late 2026)
        if self.still is not None and self.dataset.role not in ("bed", "seastate"):
            found[ETA] = found["z"] - self.still
        for name in self.wanted:
            if name == DEPTH and self.depth == ("bed",):
                found[DEPTH] = found["z"] - at(mesh.point_data["bed"])
            elif name == DEPTH and self.depth:  # (a bed's own "depth" is a variable)
                found[DEPTH] = sum(
                    found[ETA] if n == ETA and ETA in found else at(mesh.point_data[n])
                    for n in self.depth
                )
            else:
                found[name] = at(mesh.point_data[name])
        return found

    def _level_at_edges(self, mesh: SurfaceMesh, z: np.ndarray) -> np.ndarray:
        """The heights at the places, beside dry land from the points in the water alone:
        those of dry land are no water level, nor is a mean with them."""
        from lagoonviz.core.statistics import depth_of, water_level

        depth = np.nan_to_num(depth_of(mesh, self.edge[0]))
        level = water_level(mesh, depth, self.wet, mesh.point_data[self.edge[1][0]])
        there = np.isfinite(level)
        if there.all():
            return z
        share = self.places.values(there.astype(np.float64))
        beside = (share > 1e-6) & (self.places.values(depth) > self.wet)
        if not beside.any():
            return z
        with np.errstate(divide="ignore", invalid="ignore"):
            water = self.places.values(np.where(there, level, 0.0)) / share
        return np.where(beside, water, z)

    def _in_volume(self, meshes: list[SurfaceMesh]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for name in self.wanted:
            width = self.dataset.components.get(name, 1)
            out[name] = np.full((self.count, 3) if width == 3 else self.count, np.nan)
        for (_value, at, places), mesh in zip(self.planes, meshes, strict=True):
            if not mesh.n_triangles:
                continue
            places.look(mesh)
            for name in self.wanted:
                out[name][at] = places.values(mesh.point_data[name])
        return out


def _spacing(dataset) -> float:
    """The grid's spacing seen from above: the usual side of its triangles."""
    level = _level(dataset)
    index = len(dataset) // 2
    if level is not None:
        mesh = dataset.read_iso(index, level[0], level[1], [], grid_lines=False)
    else:
        mesh = dataset.read(index, [])
    if not mesh.n_triangles:
        return 0.0
    t = mesh.triangles[:: max(mesh.n_triangles // 20_000, 1)]
    plan = mesh.points[:, :2].astype(np.float64)
    a, b, c = (plan[t[:, k]] for k in range(3))
    area = 0.5 * np.abs(np.cross(np.c_[b - a, np.zeros(len(a))], np.c_[c - a, np.zeros(len(a))]))
    return float(np.sqrt(2 * np.median(area[:, 2])))


def extent(dataset) -> tuple[float, float, float, float]:
    """(x0, x1, y0, y1) of an output seen from above."""
    level, index = _level(dataset), len(dataset.frames) // 2
    if level is not None:
        mesh = dataset.read_iso(index, level[0], level[1], [], grid_lines=False)
    else:
        mesh = dataset.read(index, [])
    if not len(mesh.points):
        raise ValueError(f"{dataset.label} has no surface at its middle output")
    low, high = np.nanmin(mesh.points, axis=0), np.nanmax(mesh.points, axis=0)
    return float(low[0]), float(high[0]), float(low[1]), float(high[1])


def flume(box) -> int | None:
    """The axis across a flume (0: x, 1: y), None for an output that is no flume."""
    size = (box[1] - box[0], box[3] - box[2])
    narrow = int(size[1] <= size[0])
    return narrow if size[narrow] < 0.03 * size[1 - narrow] else None


def put_in(points, box) -> list[tuple[float, ...]]:
    """Points clicked beside an output put on its rim, in a flume in its middle."""
    out, across = [], flume(box)
    for point in points:
        place = [
            min(max(float(point[d]), box[2 * d]), box[2 * d + 1])
            if d != across
            else 0.5 * (box[2 * d] + box[2 * d + 1])
            for d in (0, 1)
        ]
        out.append((*(tidy(v) for v in place), *map(float, point[2:])))
    return out


def tidy(value: float) -> float:
    """A clicked coordinate without digits that say nothing (a millimetre at most)."""
    return float(f"{value:.6g}") if abs(value) < 1000 else round(float(value), 3)


def sample(
    dataset,
    times: np.ndarray,
    recipe: Recipe,
    still: float | None = 0.0,
    bed=None,
    progress: Progress | None = None,
    where: origin.Origin = origin.NONE,
    wet: float = 0.01,
) -> Sample:
    """Read a recipe's points from every output of a dataset (``times``: the time of each,
    ``still``: the still water level, None where
    it is not known: no elevation above it then; ``bed``: the
    bed's dataset and its times, for a section; ``where``: what is taken off the case's
    coordinates; ``wet``: the depth above which land is wet)."""
    times = np.asarray(times, np.float64)
    s = way = None
    if recipe.kind == "section":
        spacing = recipe.spacing or _spacing(dataset)
        length = float(np.hypot(*np.diff(np.asarray(recipe.points)[:, :2], axis=0).T).sum())
        if not recipe.spacing:
            spacing = max(spacing, length / USUAL)
        places, s, way = along(where.points(np.asarray(recipe.points, np.float64)), spacing)
    else:
        places = where.points(np.asarray(recipe.points, np.float64))
    reader = _Reader(dataset, recipe, places, still, wet)
    under = _Bed(*bed, places) if bed is not None and s is not None else None
    values: dict[str, list[np.ndarray]] = {}
    count = min(len(dataset.frames), len(times))
    with ThreadPoolExecutor(READERS, thread_name_prefix="lagoon-gauges") as pool:
        ahead: deque = deque()
        try:
            for k in range(count):
                while len(ahead) < 2 * READERS and k + len(ahead) < count:
                    ahead.append(pool.submit(reader.fetch, k + len(ahead)))
                if progress is not None:
                    progress(k / count, f"Output {k + 1} of {count}")
                found = reader.values(ahead.popleft().result())
                if under is not None:
                    found["bed"] = under.at(times[k])
                for name, one in found.items():
                    values.setdefault(name, []).append(np.asarray(one, np.float32))
        finally:  # (cancelled, or an output that does not read)
            for waiting in ahead:
                waiting.cancel()
    if progress is not None:
        progress(1.0, "Written")
    out = Sample(
        times[:count], places, {n: np.stack(v) for n, v in values.items()},
        dataset.solver, dataset.label, s, way,
    )  # fmt: skip
    first = next(iter(out.values.values()), None)
    if first is not None:
        never = ~np.isfinite(first).reshape(count, len(places), -1).any(axis=(0, 2))
        if never.all():
            raise ValueError("the points lie outside the output")
        if never.any() and s is None:
            numbers = ", ".join(f"P{k + 1}" for k in np.flatnonzero(never))
            out.notes.append(f"{numbers}: outside the output or never in the water")
    if s is not None:
        _of_section(out, wet)
    out.points = places.copy()
    out.points[:, :2] += where.shift
    return out


class _Bed:
    """The bed's height at places, at any time (that of its output before it)."""

    def __init__(self, dataset, times, places) -> None:
        self.dataset, self.times = dataset, np.asarray(times, np.float64)
        self.places = Places(places[:, :2])
        self.near = near(dataset, places)
        self._last: tuple[int, np.ndarray] | None = None

    def at(self, time: float) -> np.ndarray:
        k = max(int(np.searchsorted(self.times, time + 1e-9, "right")) - 1, 0)
        k = min(k, len(self.dataset.frames) - 1)
        if self._last is None or self._last[0] != k:
            mesh = (self.near or self.dataset).read(k, [])
            self.places.look(mesh)
            self._last = (k, self.places.values(mesh.points[:, 2]))
        return self._last[1]


def _of_section(found: Sample, wet: float) -> None:
    """A section's own values: the velocity along and across it, the bed under the water
    where no output has it, no surface where it is dry."""
    v = found.values
    if VELOCITY in v:
        flow, way = v[VELOCITY], found.way.astype(np.float32)
        v["along"] = flow[..., 0] * way[:, 0] + flow[..., 1] * way[:, 1]
        v["across"] = -flow[..., 0] * way[:, 1] + flow[..., 1] * way[:, 0]
    if DEPTH in v:
        if "bed" not in v:
            v["bed"] = v["z"] - v[DEPTH]
        dry = v[DEPTH] <= wet
        for name in ("z", ETA):
            if name in v:
                v[name] = np.where(dry, np.nan, v[name])


# ======================================================================== kept
def file_of(folder: Path, recipe: Recipe, solver: str) -> Path:
    """Where gauges, a section or vertical profiles are kept in a case folder."""
    safe = re.sub(r"[^\w .()+-]", "_", recipe.name).strip(" .") or "Gauges"
    table = recipe.kind not in ("section", "verticals")
    where = Path(folder) / _folder(recipe.kind)
    return where / f"{solver or 'REEF3D'}-{safe}{'.dat' if table else '.npz'}"


def _folder(kind: str) -> str:
    from lagoonviz.core.verticals import FOLDER

    return {"section": SECTIONS, "verticals": FOLDER}.get(kind, GAUGES)


def free_name(folder: Path, kind: str) -> str:
    """ "Gauges 1", "Section 2", ...: the first not taken in a case folder."""
    where = Path(folder) / _folder(kind)
    taken = {p.stem.partition("-")[2] for p in where.glob("*")} if where.is_dir() else set()
    word = KINDS[kind][0]
    return next(name for n in range(1, 10_000) if (name := f"{word} {n}") not in taken)


def write(recipe: Recipe, found: Sample, folder: Path) -> Path:
    """Keep what was read in the case folder (written beside, then put in place)."""
    path = file_of(folder, recipe, found.solver)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    if recipe.kind == "gauges":
        part.write_text(_table(recipe, found), encoding="utf-8")
    else:
        with open(part, "wb") as handle:
            np.savez_compressed(
                handle,
                times=found.times,
                points=found.points,
                s=found.s,
                recipe=np.array(recipe.text()),
                label=np.array(found.label),
                solver=np.array(found.solver),
                **{f"v_{n}": v for n, v in found.values.items() if v.ndim == 2},
            )
    os.replace(part, path)
    return path


def _table(recipe: Recipe, found: Sample) -> str:
    """Gauges as REEF3D writes its wave gauges, with more columns."""
    names, columns = [], []
    v = found.values
    # REEF3D's gauges have the elevation above still water; CFD's the height itself
    own = found.solver != "CFD" and ETA in v
    main = ETA if own else "z" if "z" in v else None
    for k in range(len(found.points)):
        if main:
            names.append(f"P{k + 1} [m]")
            columns.append(v[main][:, k])
        for name, values in v.items():
            if name in (main, "z", ETA):
                continue
            if values.ndim == 3:
                if name == VELOCITY:
                    parts = ("speed", "u", "v", "w")
                else:
                    parts = (name, *(f"{name}.{c}" for c in "xyz"))
                each = [np.linalg.norm(values[:, k], axis=1), *values[:, k].T]
                unit = "m/s" if name == VELOCITY else ""
            else:
                parts, each, unit = (name,), (values[:, k],), UNITS.get(name, "")
            for part, one in zip(parts, each, strict=True):
                names.append(f"P{k + 1} {part}" + (f" [{unit}]" if unit else ""))
                columns.append(one)
    lines = [
        f"# Gauges placed after the run by LAGOON, read from {found.label}",
        RECIPE_MARK + recipe.text(),
        f"number of gauges:  {len(found.points)}",
        "",
        "x_coord\ty_coord" + ("\tz_coord" if recipe.in_volume else ""),
    ]
    for k, point in enumerate(found.points):
        lines.append("\t".join([str(k + 1), *(f"{c:.10g}" for c in point)]))
    lines += ["", "\t".join(["time [s]", *names])]
    table = np.column_stack([found.times, *columns]) if columns else found.times[:, None]
    table = np.where(np.isfinite(table), table, -1e20)  # (REEF3D's "no value")
    lines += ["\t".join(f"{value:.8g}" for value in row) for row in table]
    return "\n".join(lines) + "\n"


def recipe_of(path: Path) -> Recipe | None:
    """The recipe a gauge table or a section was made from; None: neither."""
    path = Path(path)
    try:
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as found:
                return Recipe.read(str(found["recipe"]))
        with open(path, encoding="utf-8", errors="replace") as handle:
            for _ in range(4):
                line = handle.readline()
                if line.startswith(RECIPE_MARK):
                    return Recipe.read(line[len(RECIPE_MARK) :])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


# ======================================================================== a section
#: what a section shows, in the order it is offered: name -> (label, unit)
SHOWN = {
    ETA: ("Surface elevation", "m"),
    "z": ("Water and bed", "m"),
    DEPTH: ("Water depth", "m"),
    "along": ("Velocity along it", "m/s"),
    "across": ("Velocity across it", "m/s"),
    "bed": ("Bed", "m"),
}


class SectionSet(ProfileSet):
    """A section kept in its file: a line at every output, as a free surface line."""

    def __init__(self, key: str, path: Path) -> None:
        self.file = Path(path)
        with np.load(self.file, allow_pickle=False) as found:
            self.s = np.asarray(found["s"], np.float64)
            self.points = origin.of(self.file).points(np.asarray(found["points"], np.float64))
            self.recipe = Recipe.read(str(found["recipe"]))
            self.values = {k[2:]: np.asarray(found[k]) for k in found.files if k.startswith("v_")}
            times = np.asarray(found["times"], np.float64)
            solver = str(found["solver"])
            self.made_from = str(found["label"])
        # a straight line in x or y has the place in x or y, not the way along it
        spread = np.ptp(self.points, axis=0)
        straight = spread < 1e-6 * max(spread.max(), 1e-12)
        axis, y = "s", 0.0
        self.x = self.s
        for d, name in enumerate("xy"):
            steps = np.diff(self.points[:, d])
            if straight[1 - d] and (np.all(steps > 0) or np.all(steps < 0)):
                axis, y, self.x = name, float(self.points[0, 1 - d]), self.points[:, d]
        fake = [self.file.parent / f"{self.file.stem}-{k}" for k in range(len(times))]
        super().__init__(key, self.file.parent, solver, fake, times, {1: y}, axis)

    @property
    def name(self) -> str:
        return self.recipe.name or self.file.stem

    @property
    def label(self) -> str:
        return f"{self.solver} {self.name} ({len(self.paths)} times, LAGOON)"

    def written_span(self) -> tuple[float, float]:
        try:
            stamp = self.file.stat().st_mtime
        except OSError:
            stamp = 0.0
        return stamp, stamp

    def shows(self) -> list[str]:
        """The names of what it can show."""
        first = [n for n in SHOWN if n in self.values]
        return first + [n for n in self.values if n not in SHOWN]

    def usual(self) -> str:
        """What it shows unless asked: the elevation; water and bed where the surface
        follows the ground (a river, a flood)."""
        eta, bed = self.values.get(ETA), self.values.get("bed")
        if eta is None:
            return self.shows()[0]
        if bed is not None and "z" in self.values:
            low, high = np.nanpercentile(eta, [2, 98]) if np.isfinite(eta).any() else (0, 0)
            depth = self.values.get(DEPTH)
            if depth is not None and np.isfinite(depth).any():
                if high - low > 0.3 * np.nanmedian(depth):
                    return "z"
        return ETA

    def line(self, index: int, shown: str = "") -> ProfileLine:
        shown = shown if shown in self.values else self.usual()
        line = ProfileLine(
            1, self.ys[1], self.x, self.values[shown][index].astype(np.float64), None, self.axis
        )
        line.path = self.points
        if shown == "z" and "bed" in self.values:
            line.under = self.values["bed"][index].astype(np.float64)
        return line

    def at(self, time: float, shown: str = "") -> Profile:
        index = self.index_at(time)
        lines = {1: self.line(index, shown)}
        return Profile(self.paths[index], float(self.times[index]), lines)

    def table(self, shown: str, line: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(places along it, times, values (times, places)) over the whole run."""
        shown = shown if shown in self.values else self.usual()
        return self.x, self.times, self.values[shown]


def find_sections(case_dir: Path) -> dict[str, SectionSet]:
    """The sections kept in a case folder, by key."""
    found: dict[str, SectionSet] = {}
    where = Path(case_dir) / SECTIONS
    if where.is_dir():
        for path in sorted(where.glob("*.npz")):
            key = "section_" + re.sub(r"[^a-z0-9]+", "_", path.stem.lower()).strip("_")
            while key in found:  # (names that differ in signs only)
                key += "_"
            try:
                found[key] = SectionSet(key, path)
            except (OSError, ValueError, KeyError, EOFError):
                continue  # (not whole, or of another make)
    return found


__all__ = [
    "FLOWS", "GAUGES", "KINDS", "SECTIONS", "Recipe", "Sample", "SectionSet", "Places",
    "along", "sample",
    "extent", "flume", "put_in", "sources", "variables_of", "usual_variables", "write",
    "recipe_of", "find_sections",
]  # fmt: skip
