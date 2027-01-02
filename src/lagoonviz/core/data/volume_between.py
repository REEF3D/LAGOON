# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A volume between two outputs, for smooth films and playing: CFD's free surface.

CFD's free surface is where the level set phi is 0 (VOF 0.5), cut anew from the volume of
every output: other points each time, so nothing to move from one output to the next. The
level set itself can be moved: the water at a place has come from somewhere at the output
before and goes somewhere until the next. :class:`FlowBetween` follows the flow from any
point back to the one and on to the other and takes the level set, the pressure, the
velocity ... from there; the surface is then cut from that as from any output. Mixing the
two outputs in place would flatten the crests, and a jet would fade out here and in there.

- The way there is the curve with both velocities at its ends: right for waves and jets.
  Where that leaves the two outputs apart, water has hit a wall or a pile between them, or
  is thrown up; there it goes in small steps through both flows, and through that of each
  output alone, and the way both outputs agree on best counts most
  (:meth:`FlowBetween.ways`). What stays unlike is smoothed, not left crumpled.
- Near the surface the air is another flow than the water: it goes with the velocity of
  the water nearest to it, smoothed where that jumps from one water to another.
- Away from the surface the outputs are mixed in place.
- Mesh refinement (:mod:`lagoonviz.core.data.amr3d`): the values come from the finest
  block at each place; the blocks shown are those of the nearer output.
- A free surface that REEF3D writes as triangles (P 180) gets a level set around it
  (:mod:`lagoonviz.core.data.surface_between`).
- Volumes without a level set (the sigma grids of NHFLOW and FNPF) keep their points from
  output to output: these move, with their values.

Only drawn, as :mod:`lagoonviz.core.data.between` says: splashes that live shorter than an
output's interval are not known.
"""

from __future__ import annotations

import copy
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np

from lagoonviz.core.data.mesh import SurfaceMesh, vertex_normals
from lagoonviz.core.data.reef3d_dataset import Dataset
from lagoonviz.core.data.reef3d_values import _interface_cells, plic_marker_phi
from lagoonviz.core.data.vtkxml import Piece

#: the level set and the flow it goes with
LEVEL_SET, FLOW = "phi", "velocity"
#: turned over counts as so many cells away (:class:`_Skin`)
FACING = 4.0
#: the fields the free surface is cut from
SURFACES = (LEVEL_SET, "VOF")
#: steps to find where the water at a place was and will be
STEPS = 2
#: cells the flow is smoothed over, and the surface where the two outputs disagree; from how
#: many cells apart to how many they do
SMOOTH_FLOW, SMOOTH_LEVEL, DOUBTFUL = 1.5, 1.3, (0.5, 2.0)
#: steps through the flow where one curve does not do (at walls, piles, splashes): more give
#: no better pictures
SMALL_STEPS = 2
#: cells the two outputs may be apart at a place for that curve to do, and from where to
#: where they are taken for different water (the nearer one counts, not half of both)
SURE, UNLIKE = 0.25, (1.0, 3.0)
#: the surface is looked for this many cells around where the flow takes it
MARGIN = 3.0
#: points looked up at a time by one thread
CHUNK = 60_000
_POOL: ThreadPoolExecutor | None = None
_POOL_LOCK = threading.Lock()
#: outputs and the flows between them kept for the next pictures: at least the last two of
#: each, more while they are in this part of the memory for frames
KEPT, KEPT_PART = 2, 0.2
#: of an output of more bytes than this only the levels around the surface are kept
LARGE = 200_000_000
#: the flow explains the way of the surface from one output to the next when it leaves less
#: than this share of it (and of a cell); else the way between is a guess
UNEXPLAINED = 0.6


def _workers() -> ThreadPoolExecutor:
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = ThreadPoolExecutor(min(6, os.cpu_count() or 1), "lagoon-between")
        return _POOL


def _step(x):
    """From 0 to 1 without an edge."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _nodes(lines) -> np.ndarray:
    """The nodes (n, 3) of grid lines (x, y, z), x the fastest."""
    z, y, x = np.meshgrid(*reversed(lines), indexing="ij")
    return np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)


def _wider(lines, cells: int) -> tuple[list[np.ndarray], tuple[slice, ...]]:
    """Grid lines with some more on either side, and where the first ones are in them."""
    out = []
    for line in lines:
        more = np.arange(1, cells + 1)
        low, high = line[0] - more[::-1] * (line[1] - line[0]), line[-1] - line[-2]
        out.append(np.concatenate([low, line, line[-1] + more * high]))
    return out, tuple(slice(cells, cells + len(a)) for a in reversed(lines))


def _around(found: np.ndarray, more: int) -> tuple[slice, ...] | None:
    """The box (k, j, i) around what is True, and some cells more; None: nothing is."""
    box = []
    for axis in range(3):
        at = np.flatnonzero(found.any(axis=tuple(d for d in range(3) if d != axis)))
        if not len(at):
            return None
        box.append(slice(max(at[0] - more, 0), at[-1] + more + 1))
    return tuple(box)


def _blurred(field: np.ndarray, cells: float) -> np.ndarray:
    """Smoothed over so many cells; not along an axis with hardly any (a 2D tank)."""
    from scipy.ndimage import gaussian_filter

    over = [cells if n > 3 else 0.0 for n in field.shape]
    return gaussian_filter(field, over, mode="nearest", truncate=2.0)


def mixed(a: np.ndarray, b: np.ndarray, after: np.ndarray) -> np.ndarray:
    """From ``a`` to ``b``. An arrow (the velocity) turns and keeps its length on the way:
    the mean of two arrows is shorter than both, and the speed under a wave would go down
    and up from output to output. One that turns round does go through nothing."""
    if a.ndim == 1:
        return ((1 - after) * a + after * b).astype(np.float32)
    out = (1 - after)[:, None] * a + after[:, None] * b
    if a.shape[1] == 3:
        long = [np.linalg.norm(v, axis=1) for v in (a, b, out)]
        meant = (1 - after) * long[0] + after * long[1]
        same = np.einsum("ij,ij->i", a, b) / np.maximum(long[0] * long[1], 1e-20)
        turns = _step((same + 0.7) / 0.7)  # (from 135 degrees on less, at 90 whole)
        out *= (1 + turns * (np.minimum(meant / np.maximum(long[2], 1e-20), 3.0) - 1))[:, None]
    return out.astype(np.float32)


# ======================================================================== one output
class _Grid:
    """Node values on a box of straight grid lines: ``fields`` (nz, ny, nx[, c])."""

    def __init__(self, x, y, z, fields: dict[str, np.ndarray]):
        self.axes = tuple(np.asarray(a, np.float64) for a in (x, y, z))
        self.fields = fields
        #: the spacing along each axis, None where it changes
        self.even: list[float | None] = []
        for axis in self.axes:
            step = float(axis[-1] - axis[0]) / max(len(axis) - 1, 1)
            alike = np.allclose(np.diff(axis), step, rtol=1e-3, atol=0)
            self.even.append(step if alike and step > 0 else None)

    @property
    def cell(self) -> float:
        return min(float(np.min(np.diff(a))) for a in self.axes if len(a) > 2 or a is self.axes[2])

    def places(self, points: np.ndarray):
        """The lower node and the share to the next along each axis, for points (n, 3)."""
        out = []
        for d, axis in enumerate(self.axes):
            p, step = points[:, d], self.even[d]
            if step is not None:
                at = np.clip((p - axis[0]) / step, 0.0, len(axis) - 1.0)
                low = np.minimum(at.astype(np.int64), len(axis) - 2)
            else:
                low = np.clip(np.searchsorted(axis, p, "right") - 1, 0, len(axis) - 2)
                at = low + np.clip((p - axis[low]) / (axis[low + 1] - axis[low]), 0.0, 1.0)
            out.append((low, (at - low).astype(np.float32)))
        return out

    def sample(self, names, points: np.ndarray) -> dict[str, np.ndarray]:
        """The fields at points, linear in each cell; beyond the box: its edge. Many
        points on several cores."""
        names = list(names)
        found = {n: np.empty((len(points), *self.fields[n].shape[3:]), np.float32) for n in names}
        parts = [slice(n, n + CHUNK) for n in range(0, len(points), CHUNK)]

        def work(part: slice) -> None:
            self._sample(points[part], {n: v[part] for n, v in found.items()})

        if len(parts) > 1:
            list(_workers().map(work, parts))
        elif parts:
            work(parts[0])
        return found

    def _sample(self, points: np.ndarray, into: dict[str, np.ndarray]) -> None:
        (i, fx), (j, fy), (k, fz) = self.places(points)
        nz, ny, nx = (len(self.axes[2]), len(self.axes[1]), len(self.axes[0]))
        first = (k * ny + j) * nx + i
        for name, out in into.items():
            whole = self.fields[name]
            flat = whole.reshape(nz * ny * nx, *whole.shape[3:])
            out[:] = 0.0
            for dk, wk in ((0, 1 - fz), (1, fz)):
                for dj, wj in ((0, 1 - fy), (1, fy)):
                    for di, wi in ((0, 1 - fx), (1, fx)):
                        weight = wk * wj * wi
                        values = flat.take(first + (dk * ny + dj) * nx + di, axis=0)
                        out += (weight if out.ndim == 1 else weight[:, None]) * values


class _Blocks:
    """The refined blocks of an output: the finest one at every place."""

    def __init__(self, grids: list[_Grid], levels: list[int]):
        self.grids = grids
        order = np.argsort(np.asarray(levels), kind="stable")
        ends = [np.array([[g.axes[d][0], g.axes[d][-1]] for g in grids]) for d in range(3)]
        self.edges = [np.unique(np.round(e, 9)) for e in ends]
        shape = tuple(len(e) - 1 for e in reversed(self.edges))
        self.owner = np.full(shape, -1, np.int32)
        for n in order:  # the finer ones over the coarser
            at = []
            for d in (2, 1, 0):
                low, high = np.searchsorted(self.edges[d], np.round(ends[d][n], 9))
                at.append(slice(low, high))
            self.owner[tuple(at)] = n

    def of(self, points: np.ndarray) -> np.ndarray:
        """The block each point lies in, -1: none."""
        at, inside = [], np.ones(len(points), bool)
        for d in (2, 1, 0):
            edges = self.edges[d]
            low = np.searchsorted(edges, points[:, d], "right") - 1
            inside &= (points[:, d] >= edges[0]) & (points[:, d] <= edges[-1])
            at.append(np.clip(low, 0, len(edges) - 2))
        return np.where(inside, self.owner[tuple(at)], -1)


class _Output:
    """An output's fields, at any point."""

    def __init__(self, base: _Grid, blocks: _Blocks | None = None):
        self.base, self.blocks = base, blocks

    @property
    def nbytes(self) -> int:
        return sum(v.nbytes for g in self.grids for v in g.fields.values())

    def apart(self) -> _Output:
        """The same fields, to add to without changing this one."""
        out = _Output(_Grid(*self.base.axes, dict(self.base.fields)), self.blocks)
        if self.blocks is not None:
            out.blocks = copy.copy(self.blocks)
            out.blocks.grids = [_Grid(*g.axes, dict(g.fields)) for g in self.blocks.grids]
        return out

    def levels(self, rows: slice) -> _Output:
        """Some levels of its own grid alone."""
        x, y, z = self.base.axes
        fields = {n: v[rows].copy() for n, v in self.base.fields.items()}
        return _Output(_Grid(x, y, z[rows], fields), self.blocks)

    @property
    def grids(self) -> list[_Grid]:
        return [self.base, *(self.blocks.grids if self.blocks else [])]

    def sample(self, names, points: np.ndarray) -> dict[str, np.ndarray]:
        names = list(names)
        found = self.base.sample(names, points)
        if self.blocks is None:
            return found
        owner = self.blocks.of(points)
        order = np.argsort(owner, kind="stable")
        ids, starts = np.unique(owner[order], return_index=True)
        parts = [
            (self.blocks.grids[n], order[at : min(at + CHUNK, high)])
            for n, low, high in zip(ids, starts, [*starts[1:], len(order)], strict=True)
            if n >= 0
            for at in range(low, high, CHUNK)
        ]

        def work(part) -> None:
            grid, at = part
            values = {n: np.empty((len(at), *v.shape[1:]), np.float32) for n, v in found.items()}
            grid._sample(points[at], values)
            for name in names:
                found[name][at] = values[name]

        if len(parts) > 1 and len(points) > 5000:
            list(_workers().map(work, parts))
        else:
            for part in parts:
                work(part)
        return found

    def with_water_velocity(self, reach: float) -> None:
        """The field ``going``: the velocity the surface goes with. In the water its own;
        in the air, up to ``reach`` from the surface, that of the water nearest to it
        (one cell into the water, along the level set's gradient)."""
        for grid in self.grids:
            phi, own = grid.fields[LEVEL_SET], grid.fields[FLOW]
            going = np.nan_to_num(own).astype(np.float32, copy=True)
            depth = grid.cell
            kk, jj, ii = np.nonzero((phi < depth) & (phi > -reach))
            if len(kk):
                normal = np.zeros((len(kk), 3), np.float32)
                x, y, z = grid.axes
                at = np.stack([x[ii], y[jj], z[kk]], axis=1)
                for d, (axis, n) in enumerate(((2, ii), (1, jj), (0, kk))):
                    line = grid.axes[d]
                    low, high = np.maximum(n - 1, 0), np.minimum(n + 1, len(line) - 1)
                    before, after = [kk, jj, ii], [kk, jj, ii]
                    before[axis], after[axis] = low, high
                    rise = phi[tuple(after)] - phi[tuple(before)]
                    normal[:, d] = rise / np.maximum(line[high] - line[low], 1e-12)
                length = np.linalg.norm(normal, axis=1)
                good = np.isfinite(length) & (length > 1e-6)
                normal[good] /= length[good, None]
                normal[~good] = 0.0
                into = at + normal * (depth - phi[kk, jj, ii])[:, None]
                going[kk, jj, ii] = np.nan_to_num(self.sample([FLOW], into)[FLOW])
            grid.fields["going"] = going
        self._without_jumps(reach)

    def _without_jumps(self, reach: float) -> None:
        """``going`` smoothed: carried into the air it jumps where another water is the
        nearest, and the surface it takes along would come out crumpled. The water counts
        more than the air; across the edges of refined blocks as inside."""
        smooth = []
        for n, grid in enumerate(self.grids):
            wide, inner = grid.fields, (slice(None),) * 3
            box = _around(np.abs(wide[LEVEL_SET]) < reach, 3)
            if box is None:
                smooth.append((inner, wide["going"]))
                continue
            if n:  # a block: with some of what is around it
                lines, inner = _wider(grid.axes, 3)
                wide = self._on([LEVEL_SET, "going"], lines)
                box = (slice(None),) * 3
            around = box
            weight = np.where(wide[LEVEL_SET][around] > 0, 1.0, 0.3).astype(np.float32)
            flow = wide["going"][around]
            fields = [weight, *(flow[..., d] * weight for d in range(3))]
            total, *parts = _workers().map(lambda f: _blurred(f, SMOOTH_FLOW), fields)
            going = np.stack([(p / total)[inner] for p in parts], axis=-1)
            smooth.append((box, going))
        for grid, (box, going) in zip(self.grids, smooth, strict=True):
            grid.fields["going"] = grid.fields["going"].copy()
            grid.fields["going"][box] = going

    def _on(self, names, lines) -> dict[str, np.ndarray]:
        """The fields on the nodes of grid lines (x, y, z), (nz, ny, nx[, c])."""
        shape = tuple(len(a) for a in reversed(lines))
        found = self.sample(names, _nodes(lines))
        return {n: v.reshape(*shape, *v.shape[1:]) for n, v in found.items()}


def _base_grid(dataset: Dataset, index: int, names: list[str]) -> _Grid | None:
    from lagoonviz.core.data.amr3d import volume_lattice

    pieces = [
        dataset._piece(path, point_arrays=names, with_cells=False)
        for path in dataset.frames[index].pieces
    ]
    lattice = volume_lattice(pieces, names)
    if lattice is None or any(n not in lattice[3] for n in names):
        return None
    x, y, z, fields = lattice
    grid = _Grid(x, y, z, {n: _filled(v) for n, v in fields.items()})
    if plic_marker_phi(dataset):
        grid.fields[LEVEL_SET] = _distance(grid, fields["VOF" if "VOF" in fields else LEVEL_SET])
    return grid


def _distance(grid: _Grid, water: np.ndarray) -> np.ndarray:
    """The distance to the surface of a VOF-PLIC run whose phi only says water or air
    (``water``: its VOF, or that phi)."""
    from scipy.ndimage import distance_transform_edt

    wet = water > (0.5 if water.max() <= 1.0 and water.min() >= 0.0 else 0.0)
    if wet.all() or not wet.any():
        return np.where(wet, 1e3, -1e3).astype(np.float32)
    cells = [float(np.median(np.diff(a))) for a in reversed(grid.axes)]
    inside, outside = (distance_transform_edt(v, sampling=cells) for v in (wet, ~wet))
    return (inside - outside).astype(np.float32)


def _filled(values: np.ndarray) -> np.ndarray:
    return values if np.isfinite(values).all() else np.nan_to_num(values, nan=-1e3)


def _output(dataset: Dataset, index: int, names: list[str]) -> _Output | None:
    base = getattr(dataset, "base", dataset)
    grid = _base_grid(base, index, names)
    if grid is None:
        return None
    if base is dataset:
        return _Output(grid)
    keys = dataset.amr_blocks(index)
    if not keys:
        return _Output(grid)
    nodes = dataset._seamless(index, names)
    grids, levels = [], []
    for key in keys:
        block = dataset.blocks.block(key)
        found = nodes.get(key, {})
        if all(n in found for n in names):
            fields = {n: _filled(np.asarray(found[n], np.float32)) for n in names}
            grids.append(_Grid(block.x, block.y, block.z, fields))
            levels.append(block.level)
    return _Output(grid, _Blocks(grids, levels) if grids else None)


# ======================================================================== between two
class FlowBetween:
    """The fields at any point and time between two outputs ``step`` seconds apart."""

    def __init__(self, a: _Output, b: _Output, step: float, deep: float | None = None):
        """``deep``: only the free surface is wanted, and the water so far below it."""
        self.step = float(step)
        self.cell = min(g.cell for g in a.grids)
        fastest = 0.0
        for output in (a, b):
            for grid in output.grids:
                wet = np.abs(grid.fields[LEVEL_SET]) < 3 * grid.cell
                if wet.any():
                    speed = np.linalg.norm(np.nan_to_num(grid.fields[FLOW][wet]), axis=1)
                    fastest = max(fastest, float(np.percentile(speed, 99.5)))
        self.reach = 1.5 * fastest * self.step + 2 * MARGIN * max(g.cell for g in a.grids)
        if deep is not None and a.blocks is None and b.blocks is None:
            rows = np.zeros(len(a.base.axes[2]), bool)
            for output in (a, b):
                phi = output.base.fields[LEVEL_SET]
                rows |= ((phi > -self.reach) & (phi < self.reach + deep)).any(axis=(1, 2))
            found = np.flatnonzero(rows)
            if len(found) > 1:
                rows = slice(max(found[0] - 1, 0), found[-1] + 2)
                a, b = a.levels(rows), b.levels(rows)
        self.a, self.b = a.apart(), b.apart()
        self.a.with_water_velocity(self.reach)
        self.b.with_water_velocity(self.reach)
        self.explained = self._explains()

    @property
    def nbytes(self) -> int:
        return self.a.nbytes + self.b.nbytes

    def _explains(self) -> bool:
        """Whether the flow takes the surface of the output before to where the next has it:
        outputs too far apart for the waves, or a splash's, do not say what is between."""
        grid = self.b.base
        phi = grid.fields[LEVEL_SET]
        at = np.nonzero(np.abs(phi) < grid.cell)
        if not len(at[0]):
            return True
        some = slice(None, None, max(len(at[0]) // 4000, 1))
        k, j, i = (n[some] for n in at)
        x, y, z = grid.axes
        points = np.stack([x[i], y[j], z[k]], axis=1)
        came = self.a.sample([LEVEL_SET], self.ways(points, 1.0)[1])[LEVEL_SET]
        was = self.a.sample([LEVEL_SET], points)[LEVEL_SET]
        left, way = np.abs(came - phi[k, j, i]), np.abs(was - phi[k, j, i])
        # (the middle ones: a corner of the surface where it hits a wall is not the rest)
        left, way = (
            float(np.sqrt(np.mean(np.sort(v)[: int(0.9 * len(v)) + 1] ** 2))) for v in (left, way)
        )
        return left < max(UNEXPLAINED * way, grid.cell)

    def near(self, share: float, phi, going, deep: float) -> np.ndarray:
        """Where the surface can be at ``share``: within the way of the flow (and a
        margin; into the water ``deep`` more) of where it was or will be."""
        found = np.zeros(phi[0].shape, bool)
        for field, flow, time in zip(
            phi, going, (share * self.step, (1 - share) * self.step), strict=True
        ):
            way = 1.5 * time * np.linalg.norm(flow, axis=-1) + MARGIN * self.cell
            found |= (field > -way) & (field < way + deep)
        return found

    def follow(self, points, share: float, going=None) -> tuple[np.ndarray, np.ndarray]:
        """Where the water at ``points`` was at the output before and will be at the next.
        ``going``: how the water goes there at both outputs, for a first guess alone."""
        before, after = share * self.step, (1 - share) * self.step
        x0 = x1 = points
        for _ in range(STEPS + 1 if going is None else 1):
            if going is not None:
                v0, v1 = going
            else:
                v0 = self.a.sample(["going"], x0)["going"]
                v1 = self.b.sample(["going"], x1)["going"]
            turn = (v1 - v0) / self.step
            x0 = points - v0 * before - 0.5 * turn * before**2
            x1 = points + v1 * after - 0.5 * turn * after**2
        return x0, x1

    def at(self, points, names, share: float, deep: float = 0.0) -> dict[str, np.ndarray]:
        """The fields ``names`` at points (n, 3) at the ``share`` of the way."""
        points = np.asarray(points, np.float64)
        height = "elevation" in names
        names = [n for n in names if n not in ("level", "elevation")]
        base = [*dict.fromkeys([*names, LEVEL_SET, "going"])]
        fa, fb = self.a.sample(base, points), self.b.sample(base, points)
        near = self.near(share, (fa[LEVEL_SET], fb[LEVEL_SET]), (fa["going"], fb["going"]), deep)
        out = {n: (1 - share) * fa[n] + share * fb[n] for n in names}
        if near.any():
            for name, values in self.carried(points[near], names, share).items():
                out[name][near] = values
        if height:
            out["elevation"] = points[:, 2].astype(np.float32)
        return out

    def _through(self, points, share: float) -> tuple[np.ndarray, np.ndarray]:
        """As :meth:`follow`, in small steps through both flows, standing and mixed in time:
        water that turns at a wall or a pile."""
        x0, x1 = points, points

        def flow(at, time):
            a, b = (o.sample(["going"], at)["going"] for o in (self.a, self.b))
            return ((1 - time) * a + time * b) * self.step

        for k in range(SMALL_STEPS):
            h = share / SMALL_STEPS
            time = share - k * h
            half = x0 - 0.5 * h * flow(x0, time)
            x0 = x0 - h * flow(half, time - 0.5 * h)
            h = (1 - share) / SMALL_STEPS
            time = share + k * h
            half = x1 + 0.5 * h * flow(x1, time)
            x1 = x1 + h * flow(half, time + 0.5 * h)
        return x0, x1

    def _on_its_own(self, points, share: float) -> tuple[np.ndarray, np.ndarray]:
        """As :meth:`follow`, from each output through its own flow alone: water that runs
        freely until it hits something, and what is thrown up from then on."""
        ends = []
        for output, time in ((self.a, -share * self.step), (self.b, (1 - share) * self.step)):
            at, h = points, time / SMALL_STEPS
            for _ in range(SMALL_STEPS):
                half = at + 0.5 * h * output.sample(["going"], at)["going"]
                at = at + h * output.sample(["going"], half)["going"]
            ends.append(at)
        return ends[0], ends[1]

    def ways(self, points, share: float):
        """How the water comes to points and goes on, and the level set that gives there:
        ``phi``, the places at the output before and at the next, how much the next one
        counts, and how far apart (cells) the first way leaves the two. The flow says it in
        more than one way (:meth:`follow`, and where that leaves the outputs apart
        :meth:`_through`, :meth:`_on_its_own`): the more both agree on a way, the more it
        counts."""
        most = 6 * self.cell

        def look(x0, x1):
            a = self.a.sample([LEVEL_SET], x0)[LEVEL_SET]
            b = self.b.sample([LEVEL_SET], x1)[LEVEL_SET]
            return a, b, np.abs(np.clip(a, -most, most) - np.clip(b, -most, most)) / self.cell

        def later(off):
            """Two outputs that do not agree: the nearer one, not half of both."""
            unlike = _step((off - UNLIKE[0]) / (UNLIKE[1] - UNLIKE[0]))
            return (1 - unlike) * share + unlike * _step(2 * share - 0.5)

        x0, x1 = self.follow(points, share)
        a, b, off = look(x0, x1)
        after, doubt = later(off), off
        phi = (1 - after) * a + after * b
        some = np.flatnonzero(off > SURE)
        if len(some):
            x0, x1 = np.array(x0), np.array(x1)
            least, weight = off[some].copy(), 1 / (off[some] + 0.25) ** 2
            total = weight * phi[some]
            joins = _step(off[some] / SURE - 1)  # (no edge where the others begin to count)
            for way in (self._through, self._on_its_own):
                y0, y1 = way(points[some], share)
                a, b, off = look(y0, y1)
                then = later(off)
                counts = joins / (off + 0.25) ** 2
                total += counts * ((1 - then) * a + then * b)
                weight += counts
                better = off < least
                at = some[better]
                x0[at], x1[at], after[at] = y0[better], y1[better], then[better]
                least = np.minimum(least, off)
            phi[some] = total / weight
        return phi.astype(np.float32), x0, x1, after.astype(np.float32), doubt

    def carried(self, points, names, share: float, going=None) -> dict[str, np.ndarray]:
        """The fields at points, taken along with the flow from both outputs. ``going``: a
        first guess alone (:meth:`follow`)."""
        names, out = list(names), {}
        if going is not None:
            x0, x1 = self.follow(points, share, going)
            after = np.full(len(points), share, np.float32)
        else:
            depth, x0, x1, after, _ = self.ways(points, share)
            if LEVEL_SET in names:
                out[LEVEL_SET] = depth
                names.remove(LEVEL_SET)
            if names:
                # water stays as deep under the surface as it is: without this the values of
                # a thin jet were partly those of the air beside it, and its colours paled
                x0 = self._to_depth(self.a, x0, depth)
                x1 = self._to_depth(self.b, x1, depth)
        fa, fb = self.a.sample(names, x0), self.b.sample(names, x1)
        for name in names:
            out[name] = mixed(fa[name], fb[name], after)
        return out

    def _to_depth(self, output: _Output, points, depth) -> np.ndarray:
        """Points moved along the level set's gradient to a depth, near the surface."""
        phi = output.sample([LEVEL_SET], points)[LEVEL_SET]
        off = np.clip(depth - phi, -MARGIN * self.cell, MARGIN * self.cell)
        some = np.flatnonzero((off > 0.02 * self.cell) & (np.abs(phi) < self.reach))
        if not len(some):
            return points
        at = points[some]
        slope = np.zeros((len(some), 3))
        for d, axis in enumerate(output.base.axes):
            if len(axis) < 3:
                continue
            step = np.zeros(3)
            step[d] = 0.5 * self.cell
            rise = [output.sample([LEVEL_SET], at + way * step)[LEVEL_SET] for way in (1, -1)]
            slope[:, d] = (rise[0] - rise[1]) / self.cell
        steep = np.sum(slope**2, axis=1)
        moved = np.array(points, np.float64)
        moved[some] += slope * (off[some] / np.maximum(steep, 0.25))[:, None]
        return moved

    def on_nodes(self, variable: str, share: float, deep: float) -> np.ndarray:
        """A variable (``phi``, ``VOF``, ``velocity.x`` ...) on the nodes of the volume's own
        grid."""
        from lagoonviz.core.data.mesh import scalar_values

        name = variable.partition(".")[0]
        out = self.on_lines(name, share, deep)
        return scalar_values({name: out.reshape(-1, *out.shape[3:])}, variable).reshape(
            out.shape[:3]
        )

    def on_lines(self, name: str, share: float, deep: float, lines=None) -> np.ndarray:
        """A field on the nodes of grid lines (x, y, z), the volume's own without: near the
        surface taken along with the flow, elsewhere mixed in place."""
        wanted = [*dict.fromkeys([name, LEVEL_SET, "going"])]
        if lines is None:
            lines = self.a.base.axes
            now, then = self.a.base.fields, self.b.base.fields
        else:
            now, then = self.a._on(wanted, lines), self.b._on(wanted, lines)
        flows = [f["going"] for f in (now, then)]
        out = (1 - share) * now[name] + share * then[name]
        at = np.nonzero(self.near(share, [f[LEVEL_SET] for f in (now, then)], flows, deep))
        if not len(at[0]):
            return out
        x, y, z = lines
        points = np.stack([x[at[2]], y[at[1]], z[at[0]]], axis=1)
        guess = self.carried(points, {name, LEVEL_SET}, share, [f[at] for f in flows])
        # (where it matters: exactly)
        close = np.abs(guess[LEVEL_SET]) < 1.3 * MARGIN * self.cell
        if name != LEVEL_SET:
            guess[name][close] = self.carried(points[close], [name], share)[name]
            out[at] = guess[name]
            return out
        guess[name][close], *_, doubt = self.ways(points[close], share)
        out[at] = guess[name]
        return self._calmed(out, tuple(n[close] for n in at), doubt)

    def _calmed(self, phi: np.ndarray, at, doubt: np.ndarray) -> np.ndarray:
        """The level set smoothed where the outputs disagree about it (at the nodes ``at``):
        what is made of two different waters is wrinkled, and none of it is known. A filter
        that gives back what smoothing takes, so that thin sheets stay."""
        low, high = DOUBTFUL
        where = np.zeros(phi.shape, np.float32)
        where[at] = _step((doubt - low) / (high - low))
        if not where.any():
            return phi
        where = np.clip(1.5 * _blurred(where, SMOOTH_LEVEL), 0.0, 1.0)
        most = 2 * MARGIN * self.cell
        level = np.clip(phi, -most, most)
        once = _blurred(level, SMOOTH_LEVEL)
        smooth = once + 1.5 * (once - _blurred(once, SMOOTH_LEVEL))
        near = np.abs(phi) < 4 * self.cell
        return np.where(near, (1 - where) * phi + where * smooth, phi).astype(np.float32)


class _Skin:
    """The free surface of an output with its colours, to look up where it is near and
    faces the same way (not the other side of a thin sheet)."""

    def __init__(self, mesh: SurfaceMesh | None, cell: float):
        from scipy.spatial import cKDTree

        self.data = mesh.point_data if mesh is not None else {}
        self.cell, self.tree = cell, None
        if mesh is not None and mesh.n_points:
            self.tree = cKDTree(
                self._facing(mesh.points, vertex_normals(mesh.points, mesh.triangles))
            )
        size = sum(np.asarray(v).nbytes for v in self.data.values())
        self.nbytes = size + (3 * mesh.points.nbytes if mesh is not None else 0)

    def _facing(self, points, normals) -> np.ndarray:
        return np.concatenate([points, FACING * self.cell * normals], axis=1)

    def at(self, points: np.ndarray, normals: np.ndarray, reach: float):
        """The values at the points' nearest places on it, and how much each counts (less
        beyond ``reach``: water that was not there)."""
        distance, near = self.tree.query(
            self._facing(points, normals), k=min(3, self.tree.n), workers=-1
        )
        distance, near = distance.reshape(len(points), -1), near.reshape(len(points), -1)
        weight = 1.0 / np.maximum(distance, 1e-3 * reach) ** 2
        weight = (weight / weight.sum(axis=1, keepdims=True)).astype(np.float32)
        counts = np.exp(-((distance[:, 0] / reach) ** 2)) + 1e-6

        def values(name: str) -> np.ndarray:
            found = np.asarray(self.data[name], np.float32)[near]
            return np.einsum("ij,ij...->i...", weight, found)

        return values, counts


def _skin(dataset: Dataset, index: int, names: list[str], cell: float) -> _Skin:
    return _kept(dataset).get(
        ("skin", index),
        set(names),
        lambda wanted: _Skin(
            dataset.read_iso(index, LEVEL_SET, 0.0, wanted, grid_lines=False, water_side=True),
            cell,
        ),
    )


def _worn(mesh: SurfaceMesh, flow: FlowBetween, share: float, skins, names) -> dict:
    """The colours of the free surface between two outputs: those it has at both, where its
    water was and will be. (Taken anew from below the surface they paled between the
    outputs in thin sheets, where the level set carried there is a little lower.)"""
    if any(skin.tree is None for skin in skins):
        return mesh.point_data
    _, *places, after, _ = flow.ways(np.asarray(mesh.points, np.float64), share)
    normals = vertex_normals(mesh.points, mesh.triangles)
    (a, near_a), (b, near_b) = (
        skin.at(x, normals, 3 * flow.cell) for skin, x in zip(skins, places, strict=True)
    )
    of_b = after * near_b / (after * near_b + (1 - after) * near_a)
    data = dict(mesh.point_data)
    for name in names:
        name = name.partition(".")[0]
        data[name] = mixed(a(name), b(name), of_b)
    return data


def _water_margin(folder, grid: _Grid) -> float:
    """How far below the free surface the water it takes its colours from lies."""
    return 2.5 * (_interface_cells(folder) + 0.3) * float(np.max(np.diff(grid.axes[2])))


def _cells_through(field: np.ndarray, low: float, high: float) -> tuple[np.ndarray, ...]:
    """The cells (k, j, i) an iso-surface from ``low`` to ``high`` passes through."""
    least = greatest = field
    for axis in range(3):
        first = tuple(slice(None, -1) if d == axis else slice(None) for d in range(3))
        second = tuple(slice(1, None) if d == axis else slice(None) for d in range(3))
        least = np.minimum(least[first], least[second])
        greatest = np.maximum(greatest[first], greatest[second])
    return np.nonzero((least <= high) & (greatest >= low))


class _Stand(Dataset):
    """A dataset at a time between two of its outputs, with that one frame: what reads
    volumes works on it as on any other."""

    def __init__(self, dataset: Dataset, index: int):
        for name in ("key", "solver", "role", "folder", "kind", "components"):
            setattr(self, name, getattr(dataset, name))
        self.of, self.index = dataset, index
        self.frames = [dataset.frames[index]]
        self.earlier_run, self.run_id, self.run_started = False, None, ""
        self._lock = threading.Lock()
        self._cells, self._cuts, self._column_plans, self._volume_plan = {}, {}, {}, None

    @property
    def own_times(self):
        return None

    @own_times.setter
    def own_times(self, _value) -> None: ...

    def smallest_cell_height(self, index: int) -> float | None:
        return self.of.smallest_cell_height(self.index)


class CartesianBetween(_Stand):
    """CFD's volume (its own grid) between two outputs."""

    def __init__(self, dataset: Dataset, index: int, share: float, flow: FlowBetween, whole=False):
        super().__init__(dataset, index)
        self.flow, self.share = flow, share
        #: under refined blocks its pieces are asked for one by one
        self.whole = whole
        self._fields: dict[str, np.ndarray] = {}

    def _water_margin(self) -> float:
        return _water_margin(self.folder, self.flow.a.base)

    def _piece(self, path, point_arrays=None, with_cells=True):
        names = [n for n in self.components if n != "level"]
        names = names if point_arrays is None else list(point_arrays)
        piece = self.of._piece(path, point_arrays=[], with_cells=with_cells)
        if names and len(piece.points):
            deep = self._water_margin()
            piece.point_data = self.flow.at(piece.points, names, self.share, deep)
            if LEVEL_SET in names:
                if LEVEL_SET not in self._fields:
                    self._fields[LEVEL_SET] = self.flow.on_nodes(LEVEL_SET, self.share, deep)
                level = _Grid(*self.flow.a.base.axes, {LEVEL_SET: self._fields[LEVEL_SET]})
                at = np.asarray(piece.points, np.float64)
                piece.point_data |= level.sample([LEVEL_SET], at)
        return piece

    def _iso_piece(
        self, number, path, variable, value, arrays, extra=0.0, near=False, stride=1
    ):  # fmt: skip
        if self.whole:
            return super()._iso_piece(number, path, variable, value, arrays)
        if number > 0:  # (the first stands for all: the cells are the whole grid's)
            return None
        deep = self._water_margin()
        grid = self.flow.a.base
        if variable not in self._fields:
            self._fields[variable] = self.flow.on_nodes(variable, self.share, deep)
        field = self._fields[variable]
        cells = _cells_through(field, value, value + (deep if extra is None else max(extra, 0.0)))
        return self._cells_of(cells, grid, arrays, variable, field)

    def _cells_of(self, cells, grid: _Grid, arrays, variable: str, field: np.ndarray):
        k, j, i = cells
        if not len(k):
            return None
        nx, ny = len(grid.axes[0]), len(grid.axes[1])
        first = (k * ny + j) * nx + i
        up = nx * ny
        corners = np.stack(
            [
                first, first + 1, first + nx + 1, first + nx,
                first + up, first + up + 1, first + up + nx + 1, first + up + nx,
            ],
            axis=1,
        )  # fmt: skip
        nodes, connectivity = np.unique(corners, return_inverse=True)
        x, y, z = grid.axes
        points = np.stack([x[nodes % nx], y[nodes // nx % ny], z[nodes // up]], axis=1)
        names = [n for n in arrays if n != variable]
        data = self.flow.at(points, names, self.share, self._water_margin()) if names else {}
        if "." not in variable:
            data[variable] = field.ravel()[nodes]
        offsets = np.arange(1, len(k) + 1, dtype=np.int64) * 8
        types = np.full(len(k), 12, np.uint8)  # hexahedra
        empty = np.zeros(0, np.int64)
        piece = Piece(self.kind, points.astype(np.float32), empty, empty, None, data)
        return piece, connectivity.ravel().astype(np.int64), offsets, types

    def read(self, index: int, variables=None) -> SurfaceMesh:
        return self._with_values(self.of.read(self.index, variables))

    def read_slice(self, index: int, axis: int, position: float, variables=None) -> SurfaceMesh:
        return self._with_values(self.of.read_slice(self.index, axis, position, variables))

    def read_cut(self, index: int, cut: tuple, variables=None) -> SurfaceMesh:
        from lagoonviz.core.data.cuts import with_parts

        return with_parts(cut, self._with_values(self.of.read_cut(self.index, cut, variables)))

    def _with_values(self, mesh: SurfaceMesh) -> SurfaceMesh:
        names = [n for n in mesh.point_data if n in self.components and n != "level"]
        if not names or not mesh.n_points:
            return mesh
        values = self.flow.at(mesh.points, names, self.share, self._water_margin())
        return replace(mesh, point_data={**mesh.point_data, **values})


class SurfaceBetween(CartesianBetween):
    """CFD's free surface that is written as triangles (P 180), between two outputs."""

    def __init__(self, dataset: Dataset, index: int, share: float, flow: FlowBetween):
        super().__init__(dataset, index, share, flow)
        self.kind = "UnstructuredGrid"  # (cut from cells, as a volume)


class _Cells(dict):
    """The cells' values of a refined block between two outputs, each made when it is asked
    for (the free surface asks for the level set alone)."""

    def __init__(self, own, lines, stand: CartesianBetween):
        from lagoonviz.core.data.amr3d import BLOCK_ARRAYS

        super().__init__({n: own[n] for n in BLOCK_ARRAYS if n in own})
        self.lines = tuple(0.5 * (a[:-1] + a[1:]) for a in lines)
        self.stand = stand
        self.more = {n for n in own if n in stand.flow.a.base.fields} - set(self)

    def __contains__(self, name) -> bool:
        return super().__contains__(name) or name in self.more

    def get(self, name, default=None):
        return self[name] if name in self else default

    def __missing__(self, name) -> np.ndarray:
        if name not in self.more:
            raise KeyError(name)
        flow, share, deep = self.stand.flow, self.stand.share, self.stand._water_margin()
        if name == LEVEL_SET:
            lines, inner = _wider(self.lines, 3)
            values = flow.on_lines(name, share, deep, lines)[inner]
        else:
            shape = tuple(len(a) for a in reversed(self.lines))
            values = flow.at(_nodes(self.lines), [name], share, deep)[name]
            values = values.reshape(*shape, *values.shape[1:])
        self[name] = values
        return values


class _BlocksBetween:
    """The refined blocks of the nearer output with the values between."""

    def __init__(self, blocks, stand: CartesianBetween):
        self.blocks, self.stand = blocks, stand
        self._made: dict = {}

    def __getattr__(self, name):
        return getattr(self.blocks, name)

    def block(self, key):
        from lagoonviz.core.data.amr3d import Block

        found = self._made.get(key)
        if found is None:
            own = self.blocks.block(key)
            cells = _Cells(own.cells, (own.x, own.y, own.z), self.stand)
            found = self._made[key] = Block(own.path, own.x, own.y, own.z, cells)
        return found


class MovingBetween(_Stand):
    """A volume whose points are the same from output to output, moved with their values."""

    def __init__(self, dataset: Dataset, index: int, share: float):
        super().__init__(dataset, index)
        self.share = share
        self.next = list(dataset.frames[index + 1].pieces)
        self.now = list(dataset.frames[index].pieces)

    def _between(self, a, b):
        return ((1 - self.share) * a + self.share * b).astype(np.asarray(a).dtype)

    def _piece(self, path, point_arrays=None, with_cells=True):
        a = self.of._piece(path, point_arrays=point_arrays, with_cells=with_cells)
        b = self.of._piece(self.next[self.now.index(path)], point_arrays, with_cells=False)
        if a.points.shape != b.points.shape:
            raise ValueError("the grid is another one at the next output")
        data = {n: self._between(v, b.point_data[n]) for n, v in a.point_data.items()}
        return replace_piece(a, self._between(a.points, b.points), data)

    def read(self, index: int, variables=None) -> SurfaceMesh:
        from lagoonviz.core.data.between import moved_between

        a, b = (self.of.read(self.index + n, variables) for n in (0, 1))
        made = moved_between(a, b, self.share, 1.0)
        if made is None:
            raise ValueError("the grid is another one at the next output")
        return made


def replace_piece(piece: Piece, points: np.ndarray, data: dict) -> Piece:
    return Piece(piece.kind, points, piece.connectivity, piece.offsets, piece.types, data)


# ======================================================================== reading
class _Kept:
    """What a dataset keeps between two pictures: outputs, and the flows between them."""

    def __init__(self):
        self.lock = threading.Lock()
        self.found: OrderedDict[tuple, tuple] = OrderedDict()  # key -> (names, what)
        self.making: dict[tuple, threading.Lock] = {}

    def get(self, key: tuple, names: set[str], make):
        """What is kept under a key and holds ``names``; else what ``make(names)`` gives
        (one thread makes it, the others wait for it)."""
        with self.lock:
            making = self.making.setdefault(key, threading.Lock())
        with making:
            with self.lock:
                known = self.found.get(key)
                if known is not None:
                    self.found.move_to_end(key)
            if known is not None and names <= known[0]:
                return known[1]
            names = names | (known[0] if known else set())
            made = make(sorted(names))
            with self.lock:
                self.found[key] = (names, made)
                self.found.move_to_end(key)
                self._tidy()
            return made

    def _tidy(self) -> None:
        from lagoonviz.core import memory

        room = KEPT_PART * memory.current().cache_bytes
        size = sum(what.nbytes for _, what in self.found.values() if what is not None)
        for key in list(self.found):
            if size <= room or sum(k[0] == key[0] for k in self.found) <= KEPT:
                continue
            what = self.found.pop(key)[1]
            self.making.pop(key, None)
            size -= what.nbytes if what is not None else 0


def _kept(dataset: Dataset) -> _Kept:
    return dataset.__dict__.setdefault("_between", _Kept())


def _flow(
    dataset: Dataset, index: int, step: float, names: set[str], surface: bool = False
) -> FlowBetween | None:
    """The flow between an output and the next. ``surface``: only the free surface is
    wanted, so of a large volume only the levels around it are kept."""
    kept = _kept(dataset)

    def make(wanted: list[str]) -> FlowBetween | None:
        outputs = []
        for n in (index, index + 1):
            outputs.append(
                kept.get(("output", n), set(wanted), lambda w, n=n: _output(dataset, n, w))
            )
        if None in outputs or not _alike(*outputs):
            return None
        if not surface or outputs[0].nbytes < LARGE:
            return FlowBetween(*outputs, step)
        with kept.lock:  # (the outputs whole only as long as it takes)
            for n in (index, index + 1):
                kept.found.pop(("output", n), None)
        return FlowBetween(*outputs, step, _water_margin(dataset.folder, outputs[0].base))

    return kept.get(("surface" if surface else "flow", index), names, make)


def _surface_flow(dataset: Dataset, index: int, step: float) -> FlowBetween | None:
    """The flow between two outputs of a free surface of triangles: a level set around it."""
    from lagoonviz.core.data.surface_between import grid_lines, level_set

    def make(_names) -> FlowBetween | None:
        meshes = [
            dataset.read_iso(n, LEVEL_SET, 0.0, [FLOW], grid_lines=False)
            for n in (index, index + 1)
        ]
        if any(not m.n_triangles for m in meshes):
            return None
        lines = grid_lines(meshes, dataset.volume_lines())
        return FlowBetween(*(_Output(_Grid(*lines, level_set(m, lines))) for m in meshes), step)

    return _kept(dataset).get(("surface", index), {LEVEL_SET, FLOW}, make)


def explained(dataset: Dataset, index: int) -> bool:
    """Whether what was made between an output and the next is more than a guess."""
    kept = _kept(dataset)
    with kept.lock:
        flows = [kept.found.get((kind, index)) for kind in ("flow", "surface")]
    return all(f is None or f[1] is None or f[1].explained for f in flows)


def _alike(a: _Output, b: _Output) -> bool:
    return all(
        len(p) == len(q) and np.allclose(p, q, atol=1e-6)
        for p, q in zip(a.base.axes, b.base.axes, strict=True)
    )


def read_between(
    dataset: Dataset, index: int, share: float, step: float, method: str, *args, **options
) -> SurfaceMesh | None:
    """``dataset.method(index, *args, **options)`` at the ``share`` of the time ``step`` [s]
    from output ``index`` to the next; None where nothing can be said between them."""
    written = dataset.role == "water_surface"  # as triangles
    if written and not (method == "read_iso" and args[0] == LEVEL_SET and args[1] == 0.0):
        return None
    if not written:
        moving = getattr(getattr(dataset, "output", None), "moving", 0)
        if dataset.kind != "UnstructuredGrid" or moving:
            return None
    if not {LEVEL_SET, FLOW} <= set(dataset.components):
        return getattr(MovingBetween(dataset, index, share), method)(0, *args, **options)
    names = {LEVEL_SET, FLOW}
    for value in args:  # the variables asked for
        for name in value if isinstance(value, list) else [value]:
            if isinstance(name, str) and name.partition(".")[0] in dataset.components:
                names.add(name.partition(".")[0])
    names -= {"level", "elevation"}
    surface = method == "read_iso" and args[0] in SURFACES and not hasattr(dataset, "blocks")
    if written:
        flow = _surface_flow(dataset, index, step) if FLOW in dataset.components else None
    else:
        flow = _flow(dataset, index, step, names, surface)
    if flow is None:
        return None
    options.pop("near_surface", None), options.pop("stride", None)
    coloured = []
    if method == "read_iso" and args[0] == LEVEL_SET and (written or options.get("water_side")):
        if float(args[1]) == 0.0:  # its colours: those of the surface at both outputs
            coloured, args = [n for n in args[2] if n.partition(".")[0] in names], (*args[:2], [])
            options["water_side"] = False
    mesh = _made(dataset, index, share, flow, method, args, options)
    if coloured and mesh is not None and mesh.n_points:
        skins = [_skin(dataset, n, coloured, flow.cell) for n in (index, index + 1)]
        mesh = replace(mesh, point_data=_worn(mesh, flow, share, skins, coloured))
    return mesh


def _made(dataset, index: int, share: float, flow, method: str, args, options):
    if not hasattr(dataset, "blocks"):
        written = dataset.role == "water_surface"
        stand = (SurfaceBetween if written else CartesianBetween)(dataset, index, share, flow)
        return getattr(stand, method)(0, *args, **options)
    from lagoonviz.core.data.amr3d import RefinedVolume

    shown = index if share < 0.5 else index + 1  # whose blocks
    base = CartesianBetween(dataset.base, shown, share, flow, whole=True)
    return getattr(RefinedVolume(base, _BlocksBetween(dataset.blocks, base)), method)(
        0, *args, **options
    )


__all__ = ["CartesianBetween", "FlowBetween", "MovingBetween", "explained", "read_between"]
