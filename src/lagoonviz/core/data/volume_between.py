# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A volume between two outputs, for smooth films and playing: CFD's free surface.

CFD's free surface is where the level set phi is 0 (VOF 0.5), cut anew from the volume of
every output: other points each time, so nothing to move from one output to the next. The
level set itself can be moved: the water at a place has come from somewhere at the output
before and goes somewhere until the next. :class:`FlowBetween` follows the flow from any
point back to the one and on to the other (on the curve with both velocities at its ends)
and takes the level set, the pressure, the velocity ... from there; the surface is then
cut from that as from any output. Mixing the two outputs in place would flatten the
crests, and a jet would fade out here and in there.

- Near the surface the air is another flow than the water: it goes with the velocity of
  the water nearest to it.
- Away from the surface the outputs are mixed in place.
- Mesh refinement (:mod:`lagoonviz.core.data.amr3d`): the values come from the finest
  block at each place; the blocks shown are those of the nearer output.
- Volumes without a level set (the sigma grids of NHFLOW and FNPF) keep their points from
  output to output: these move, with their values.

Only drawn, as :mod:`lagoonviz.core.data.between` says. Splashes that live shorter than an
output's interval, and water that hits a wall in it, are not known in between.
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


# ======================================================================== one output
class _Grid:
    """Node values on a box of straight grid lines: ``fields`` (nz, ny, nx[, c])."""

    def __init__(self, x, y, z, fields: dict[str, np.ndarray]):
        self.axes = tuple(np.asarray(a, np.float64) for a in (x, y, z))
        self.fields = fields

    @property
    def cell(self) -> float:
        return min(float(np.min(np.diff(a))) for a in self.axes if len(a) > 2 or a is self.axes[2])

    def places(self, points: np.ndarray):
        """The lower node and the share to the next along each axis, for points (n, 3)."""
        out = []
        for d, axis in enumerate(self.axes):
            p = points[:, d]
            step = (axis[-1] - axis[0]) / (len(axis) - 1)
            if np.allclose(np.diff(axis), step, rtol=1e-3, atol=0):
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
        for n, low, high in zip(ids, starts, [*starts[1:], len(order)], strict=True):
            if n < 0:
                continue
            at = order[low:high]
            for name, values in self.blocks.grids[n].sample(names, points[at]).items():
                found[name][at] = values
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
        came = self.a.sample([LEVEL_SET], self.follow(points, 1.0)[0])[LEVEL_SET]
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

    def carried(self, points, names, share: float, going=None) -> dict[str, np.ndarray]:
        """The fields at points, taken along with the flow from both outputs."""
        x0, x1 = self.follow(points, share, going)
        names, out = list(names), {}
        if going is None and set(names) - {LEVEL_SET}:
            # water stays as deep under the surface as it is: without this the values of a
            # thin jet were partly those of the air beside it, and its colours paled
            a, b = self.a.sample([LEVEL_SET], x0)[LEVEL_SET], self.b.sample([LEVEL_SET], x1)
            depth = (1 - share) * a + share * b[LEVEL_SET]
            x0 = self._to_depth(self.a, x0, a, depth)
            x1 = self._to_depth(self.b, x1, b[LEVEL_SET], depth)
            if LEVEL_SET in names:
                out[LEVEL_SET] = depth.astype(np.float32)
                names.remove(LEVEL_SET)
        fa, fb = self.a.sample(names, x0), self.b.sample(names, x1)
        return out | {n: ((1 - share) * fa[n] + share * fb[n]).astype(np.float32) for n in names}

    def _to_depth(self, output: _Output, points, phi, depth) -> np.ndarray:
        """Points moved along the level set's gradient to a depth, near the surface."""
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
        grids = self.a.base, self.b.base
        flows = [g.fields["going"] for g in grids]
        now, then = (g.fields[name] for g in grids)
        out = (1 - share) * now + share * then
        at = np.nonzero(self.near(share, [g.fields[LEVEL_SET] for g in grids], flows, deep))
        if len(at[0]):
            x, y, z = grids[0].axes
            points = np.stack([x[at[2]], y[at[1]], z[at[0]]], axis=1)
            names = [*dict.fromkeys([name, LEVEL_SET])]
            found = self.carried(points, names, share, [f[at] for f in flows])
            # (where it matters: exactly)
            close = np.abs(found[LEVEL_SET]) < 2 * MARGIN * self.cell
            found[name][close] = self.carried(points[close], [name], share)[name]
            out[at] = found[name]
        return scalar_values({name: out.reshape(-1, *out.shape[3:])}, variable).reshape(
            out.shape[:3]
        )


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
    places = flow.follow(np.asarray(mesh.points, np.float64), share)
    normals = vertex_normals(mesh.points, mesh.triangles)
    (a, near_a), (b, near_b) = (
        skin.at(x, normals, 3 * flow.cell) for skin, x in zip(skins, places, strict=True)
    )
    of_b = share * near_b / (share * near_b + (1 - share) * near_a)
    data = dict(mesh.point_data)
    for name in names:
        name = name.partition(".")[0]
        va, vb = a(name), b(name)
        w = of_b if va.ndim == 1 else of_b[:, None]
        data[name] = ((1 - w) * va + w * vb).astype(np.float32)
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
            piece.point_data = self.flow.at(piece.points, names, self.share, self._water_margin())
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

    def _with_values(self, mesh: SurfaceMesh) -> SurfaceMesh:
        names = [n for n in mesh.point_data if n in self.components and n != "level"]
        if not names or not mesh.n_points:
            return mesh
        values = self.flow.at(mesh.points, names, self.share, self._water_margin())
        return replace(mesh, point_data={**mesh.point_data, **values})


class _BlocksBetween:
    """The refined blocks of the nearer output with the values between."""

    def __init__(self, blocks, stand: CartesianBetween):
        self.blocks, self.stand = blocks, stand
        self._made: dict = {}

    def __getattr__(self, name):
        return getattr(self.blocks, name)

    def block(self, key):
        from lagoonviz.core.data.amr3d import BLOCK_ARRAYS, Block

        found = self._made.get(key)
        if found is None:
            own = self.blocks.block(key)
            x, y, z = (0.5 * (a[:-1] + a[1:]) for a in (own.x, own.y, own.z))
            kk, jj, ii = np.meshgrid(*(np.arange(len(a)) for a in (z, y, x)), indexing="ij")
            points = np.stack([x[ii.ravel()], y[jj.ravel()], z[kk.ravel()]], axis=1)
            stand = self.stand
            known = stand.flow.a.base.fields
            names = [n for n in own.cells if n in known and n not in BLOCK_ARRAYS]
            values = stand.flow.at(points, names, stand.share, stand._water_margin())
            cells = {n: own.cells[n] for n in BLOCK_ARRAYS if n in own.cells}
            cells |= {n: v.reshape(*kk.shape, *v.shape[1:]) for n, v in values.items()}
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
    if dataset.kind != "UnstructuredGrid" or getattr(getattr(dataset, "output", None), "moving", 0):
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
    flow = _flow(dataset, index, step, names, surface)
    if flow is None:
        return None
    options.pop("near_surface", None), options.pop("stride", None)
    coloured = []
    if method == "read_iso" and args[0] == LEVEL_SET and options.get("water_side"):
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
        stand = CartesianBetween(dataset, index, share, flow)
        return getattr(stand, method)(0, *args, **options)
    from lagoonviz.core.data.amr3d import RefinedVolume

    shown = index if share < 0.5 else index + 1  # whose blocks
    base = CartesianBetween(dataset.base, shown, share, flow, whole=True)
    return getattr(RefinedVolume(base, _BlocksBetween(dataset.blocks, base)), method)(
        0, *args, **options
    )


__all__ = ["CartesianBetween", "FlowBetween", "MovingBetween", "explained", "read_between"]
