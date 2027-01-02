# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""LAGOON stores as datasets: the same interface as REEF3D's VTK output.

Each block of a store output plays the part of one MPI piece: it is handed to the
VTK code paths (surfaces, volume boundaries, slices, iso-surfaces, streamlines)
as a piece with the same point order and hexahedral cells REEF3D writes, built
from the structured arrays. A probe reads one small chunk per output.
"""

from __future__ import annotations

import copy
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from lagoon_format.amr import AmrSet
from lagoon_format.bodies import BodySet
from lagoon_format.particles import ParticleSet
from lagoon_format.series import ProfileSet as StoredProfiles
from lagoon_format.series import Table
from lagoon_format.store import Output, Store, is_store, sigma_heights

from lagoonviz.core.data import origin
from lagoonviz.core.data.cuts import curtain, posts, upright
from lagoonviz.core.data.mesh import (
    SurfaceMesh,
    grid_normals,
    grid_points,
    grid_triangles,
    plan_normals,
    plan_points,
    scalar_values,
    unique_edges,
)
from lagoonviz.core.data.profiles import Profile, ProfileLine, ProfileSet
from lagoonviz.core.data.reef3d import CELL_DATA_ROLES, Dataset, Frame, _joined
from lagoonviz.core.data.reef3d_values import whole_eta
from lagoonviz.core.data.series import SeriesFile, TimeSeries
from lagoonviz.core.data.vtkxml import Piece

VTK_HEXAHEDRON = 12
#: threads reading a surface's variables beside its heights
_READS = ThreadPoolExecutor(4, thread_name_prefix="lagoon-store")
#: surfaces up to this many points give all their values for a colour range
SAMPLE_ALL = 500_000


def _crossed_layers(field: np.ndarray, value: float, top: float) -> np.ndarray:
    """The layers of cells between two levels of ``field`` (nz, ny, nx) where values
    above ``value`` and values up to ``top`` both occur (a cell crossing some level of
    the range is in one of them)."""
    known = np.isfinite(field)
    some_above = ((field > value) & known).reshape(len(field), -1).any(axis=1)
    some_below = ((field <= top) & known).reshape(len(field), -1).any(axis=1)
    return np.flatnonzero((some_above[:-1] | some_above[1:]) & (some_below[:-1] | some_below[1:]))


def _every(n: int, stride: int) -> np.ndarray:
    """Every ``stride``-th of ``n`` grid lines, and the last."""
    picked = np.arange(0, n, stride)
    return picked if picked[-1] == n - 1 else np.append(picked, n - 1)


def _hexahedra(nz: int, ny: int, nx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cells of a block whose points are ordered level, y, x (x fastest)."""
    k, j, i = np.meshgrid(np.arange(nz - 1), np.arange(ny - 1), np.arange(nx - 1), indexing="ij")
    base = ((k * ny + j) * nx + i).ravel()
    up = ny * nx
    corners = np.stack(
        [
            base,
            base + 1,
            base + nx + 1,
            base + nx,
            base + up,
            base + up + 1,
            base + up + nx + 1,
            base + up + nx,
        ],
        axis=1,
    )
    count = len(base)
    return (
        corners.ravel().astype(np.int64),
        np.arange(1, count + 1, dtype=np.int64) * 8,
        np.full(count, VTK_HEXAHEDRON, np.uint8),
    )


def _quads(ny: int, nx: int, missing: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Quadrilaterals of a surface block (points ordered y, x), leaving out those
    with a corner that has no point."""
    j, i = np.meshgrid(np.arange(ny - 1), np.arange(nx - 1), indexing="ij")
    base = (j * nx + i).ravel()
    corners = np.stack([base, base + 1, base + nx + 1, base + nx], axis=1)
    if missing is not None and missing.any():
        corners = corners[~missing.ravel()[corners].any(axis=1)]
    return corners.ravel().astype(np.int64), np.arange(1, len(corners) + 1, dtype=np.int64) * 4


def _face(
    points: np.ndarray, data: dict[str, np.ndarray], flip: bool, normals: np.ndarray | None = None
) -> SurfaceMesh:
    """A structured face (rows, cols, 3) as triangles; ``flip`` turns its normals.
    ``normals``: (rows, cols, 3) or one (3,) for a flat face, else made from the
    triangles later."""
    rows, cols = points.shape[:2]
    flat = points.reshape(-1, 3).astype(np.float32, copy=False)
    missing = ~np.isfinite(flat).all(axis=1)
    triangles = grid_triangles(rows, cols, missing.reshape(rows, cols) if missing.any() else None)
    if flip:
        triangles = np.ascontiguousarray(triangles[:, ::-1])
    values = {
        name: v.reshape(rows * cols, -1) if v.ndim == 3 else v.reshape(-1)
        for name, v in data.items()
    }
    if normals is not None:
        normals = np.broadcast_to(np.asarray(normals, np.float32), (rows, cols, 3)).reshape(-1, 3)
        normals = np.ascontiguousarray(normals)
    return SurfaceMesh(flat, triangles, values, normals=normals)


def _flat(values: np.ndarray, count: int) -> np.ndarray:
    """A grid's values (ny, nx[, c]) per point: (count,) or (count, c). Values flat
    already ((count,), or (count, c) vectors) are handed on as they are: the same
    array object."""
    if values.ndim == 1:
        return values
    if values.ndim == 2 and values.shape[0] == count and values.size != count:
        return values  # flat vectors
    return values.reshape(count, -1) if values.ndim == 3 else values.reshape(-1)


_SIDES: ThreadPoolExecutor | None = None


def _side_pool() -> ThreadPoolExecutor:
    """Threads that read a volume's four sides at once."""
    global _SIDES
    if _SIDES is None:
        _SIDES = ThreadPoolExecutor(4, thread_name_prefix="lagoon-sides")
    return _SIDES


class _BlockPieces(Sequence):
    """The blocks of one output of a store as a frame's pieces, their paths made when
    asked for: a long run's store has thousands of outputs of several blocks each (the
    paths of all of them took a second and a half each time the case was opened)."""

    __slots__ = ("folder", "numbers", "t")

    def __init__(self, folder: Path, numbers: tuple[int, ...], t: int):
        self.folder, self.numbers, self.t = folder, numbers, t

    def __len__(self) -> int:
        return len(self.numbers)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        return self.folder / f"b{self.numbers[index]:04d}" / f"t{self.t}"

    def __eq__(self, other) -> bool:
        return list(self) == list(other)


class StoreDataset(Dataset):
    """One output of a LAGOON store (volume, free surface, bed)."""

    source = "lagoon"

    def __init__(self, store: Store, output: Output, key: str):
        self.store = store
        self.output = output
        self._cells_cache: dict[tuple, tuple] = {}
        self._cells_lock = threading.Lock()
        #: an iso-surface of it can be cut coarser while the time moves (read_iso stride)
        self.coarse_iso = output.grid in ("sigma", "cartesian")
        #: where an iso-surface crossed each block in the frame read last (_crossing):
        #: (block, variable, value, top) -> (first level, end level, levels)
        self._bands: dict[tuple, tuple[int, int, int]] = {}
        #: where upright cuts go through the blocks' columns, by block and cut
        self._posts: dict[tuple, object] = {}
        #: surface variables the same in every output (a still water depth): read once
        self._fixed: dict = {}
        frames = self._frames()
        super().__init__(key, store.solver, output.role, frames, output.group.path)
        self.times = output.times.copy()
        self.run_id = store.run_id
        self.run_started = str(store.run.get("started", "")) if store.run else ""
        self._rest: StoreDataset | None = None

    # ------------------------------------------------------------- a moving grid
    @property
    def at_rest(self) -> StoreDataset:
        """This output with its grid where the store keeps it: itself, or for a moving
        tank (SPEC 2.4: REEF3D's B 181 - B 183, B 192) the tank at rest."""
        if not self.output.moving:
            return self
        if self._rest is None:
            still = copy.copy(self.output)
            still.moving = False
            self._rest = StoreDataset(self.store, still, self.key)
        return self._rest

    def placed(self, points: np.ndarray, t: int) -> np.ndarray:
        """Points of the grid (..., 3) where they are at output ``t``."""
        if not self.output.moving:
            return points
        matrix, shift = self.output.motion(t)
        return (points.astype(np.float64) @ matrix.T + shift).astype(np.float32)

    def _placed_mesh(self, mesh: SurfaceMesh, t: int) -> SurfaceMesh:
        """A mesh made of the tank at rest where it is at output ``t``."""
        if not self.output.moving:
            return mesh
        normals = mesh.normals
        if normals is not None:
            matrix, _ = self.output.motion(t)
            normals = np.ascontiguousarray((normals @ matrix.T).astype(np.float32))
        points = np.ascontiguousarray(self.placed(mesh.points, t))
        return replace(mesh, points=points, normals=normals)

    @property
    def recorded(self) -> str | None:
        """The key of the VTK output this was converted from."""
        return self.output.info.get("dataset")

    def _frames(self) -> list[Frame]:
        blocks = self.output.group.path / "blocks"
        numbers = tuple(b.number for b in self.output.blocks)
        return [
            Frame(int(step), self.store.path, _BlockPieces(blocks, numbers, t))
            for t, step in enumerate(self.output.steps)
        ]

    def refresh(self) -> bool:
        """Pick up outputs written since (a store still being written); True if any."""
        before = len(self.output.times)
        if self.output.refresh() == before:
            return False
        self.frames = self._frames()
        self.times = self.output.times.copy()
        self._step_array = None
        self._rest = None
        with self._cells_lock:
            self._fixed.clear()  # what stayed the same may not any more
        return True

    def _surface_array(self, name: str, index: int, detail: int = 1) -> np.ndarray:
        """A surface variable at an output (at a ``detail``, see :meth:`_surface`), as
        a grid (ny, nx[, c]). One that is the same in the first and the last output
        (FNPF's still water depth, its coastline) is read once and handed out again,
        flat and read-only: the very same array every frame, saving a read and what
        is worked out from it (the dry land)."""
        output = self.output
        rows, cols = self._lines(detail)

        def coarse(values: np.ndarray) -> np.ndarray:
            return values if rows is None else values[rows][:, cols]

        if len(output.times) < 2:
            return coarse(output.read(name, index))
        with self._cells_lock:
            known = name in self._fixed
            fixed = self._fixed.get(name)
            kept = self._fixed.get((name, detail))
        if not known:
            # some tiles of the first and the last output first (milliseconds): a
            # variable that changes (eta, the velocity) differs there already, and
            # both outputs are not read whole before the first frame is shown (they
            # were: the first frame of a large surface took several frames' time)
            end = len(output.times) - 1
            fixed = None
            if np.array_equal(output.sample(name, 0), output.sample(name, end), equal_nan=True):
                first = output.read(name, 0)
                if np.array_equal(first, output.read(name, end), equal_nan=True):
                    fixed = first
            with self._cells_lock:
                self._fixed[name] = fixed
        if fixed is None:
            return coarse(output.read(name, index))
        if kept is None:  # flat at this detail, made once
            grid = coarse(fixed)
            kept = np.ascontiguousarray(grid.reshape(grid.shape[0] * grid.shape[1], -1))
            if kept.shape[1] == 1:
                kept = kept.reshape(-1)
            kept.flags.writeable = False
            with self._cells_lock:
                kept = self._fixed.setdefault((name, detail), kept)
        return kept

    # ------------------------------------------------------------- description
    def _describe(self, first: Frame) -> tuple[str, dict[str, int]]:
        kind = "PolyData" if self.output.grid == "surface" else "UnstructuredGrid"
        components = dict(self.output.variables)
        if self.output.role == "seastate":  # vectors LAGOON makes from SEASTATE's scalars
            from lagoonviz.core.data.seastate import derived_components

            components.update(derived_components(components))
        return kind, components

    @property
    def label(self) -> str:
        return super().label + " (LAGOON)"

    def written_span(self) -> tuple[float, float]:
        if self._span is None:
            try:
                first = (self.output.group.path / "zarr.json").stat().st_mtime
                last = (self.output.group.path / "time" / "zarr.json").stat().st_mtime
            except OSError:
                first = last = 0.0
            self._span = (min(first, last), max(first, last))
        return self._span

    # ------------------------------------------------------------- pieces
    def _piece(self, path: Path, point_arrays: list[str] | None = None, with_cells: bool = True):
        """A block at an output, as the VTK piece REEF3D would have written."""
        number, t = int(path.parent.name[1:]), int(path.name[1:])
        output = self.output
        block = output.blocks[number]
        (i0, j0), (i1, j1) = block.start, block.stop
        xs = output.x[i0:i1].astype(np.float32)
        ys = output.y[j0:j1].astype(np.float32)
        z = output.heights(t, block)
        volume = output.grid != "surface"
        # where the block's grid points lie (a curvilinear grid: each its own place)
        px, py = (a.astype(np.float32) for a in output.plan(i0, i1, j0, j1))
        if volume:
            nz = z.shape[0]
            x = np.broadcast_to(px[None], z.shape)
            y = np.broadcast_to(py[None], z.shape)
        else:
            nz = 1
            x = np.broadcast_to(px, z.shape)
            y = np.broadcast_to(py, z.shape)
        points = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1).astype(np.float32)
        points = self.placed(points, t)
        names = list(output.variables) if point_arrays is None else point_arrays
        data = {}
        for name in names:
            if name not in output.variables:
                raise KeyError(f"{output.name}: no variable {name!r}")
            values = output.read_block(name, t, block)
            components = output.variables[name]
            data[name] = values.reshape(-1, components) if components > 1 else values.ravel()
        if not with_cells:
            empty = np.zeros(0, np.int64)
            types = np.zeros(0, np.uint8) if volume else None
            return Piece(self.kind, points, empty, empty, types, data)
        ny, nx = len(ys), len(xs)
        key = (number, nz, ny, nx)
        with self._cells_lock:
            cells = self._cells_cache.get(key)
            if cells is None:
                if volume:
                    cells = _hexahedra(nz, ny, nx)
                else:
                    connectivity, offsets = _quads(ny, nx, np.isnan(z))
                    cells = (connectivity, offsets, None)
                self._cells_cache[key] = cells
        connectivity, offsets, types = cells
        return Piece(self.kind, points, connectivity, offsets, types, data)

    def _read_bounds(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """From the coordinates and the lowest and highest heights of each block, not from
        all points put together (a grid of millions, only to know its box)."""
        output = self.output
        if output.moving or not output.blocks:
            return super()._read_bounds(index)
        t = int(self.frames[index].pieces[0].name[1:]) if self.frames[index].pieces else index

        def heights(block) -> tuple[float, float]:
            z = output.heights(t, block)
            z = z[np.isfinite(z)]
            return (float(z.min()), float(z.max())) if z.size else (np.inf, -np.inf)

        parts = list(_READS.map(heights, output.blocks))
        (x0, y0), (x1, y1) = self._plan_box()
        low, high = min(a for a, _ in parts), max(b for _, b in parts)
        if low > high:
            return super()._read_bounds(index)
        return np.array([x0, y0, low], np.float32), np.array([x1, y1, high], np.float32)

    def _plan_box(self) -> tuple[tuple[float, float], tuple[float, float]]:
        output = self.output
        x, y = (output.x, output.y) if output.xc is None else (output.xc, output.yc)
        return (float(np.nanmin(x)), float(np.nanmin(y))), (
            float(np.nanmax(x)),
            float(np.nanmax(y)),
        )

    def plan_bounds(self, index: int = 0) -> tuple[np.ndarray, np.ndarray]:
        if self.output.moving:
            return super().plan_bounds(index)
        low, high = self._plan_box()
        return np.array(low, np.float32), np.array(high, np.float32)

    # ------------------------------------------------------------- iso-surfaces
    def _iso_piece(
        self,
        number: int,
        path: Path,
        variable: str,
        value: float,
        arrays,
        extra: float | None = 0.0,
        near: bool = False,
        stride: int = 1,
    ):
        """The part of a block iso-surfaces from ``value`` to ``value + extra`` pass
        through: the level-set (or the iso variable) read whole, the other arrays only
        for the levels where it crosses them (a free surface lies in a few of a CFD
        volume's levels: the rest was read and searched in vain), with the cells of
        those levels. None when none crosses in this block. Surfaces, fields of more
        than one component and ``extra`` None: the whole block, as before.

        ``near``: the iso variable too is read only near where it crossed in the
        frame read before (:meth:`_crossing`): drops and bubbles away from the
        surface are not found. ``stride`` > 1: every so many grid lines across (and
        the block's last), all levels of the band: a coarser surface, while the time
        moves."""
        output = self.output
        name = variable.partition(".")[0]
        if (
            extra is None
            or output.grid not in ("sigma", "cartesian")
            or variable != name
            or output.variables.get(name) != 1
        ):
            return super()._iso_piece(number, path, variable, value, arrays, extra)
        t = int(path.name[1:])
        block = output.blocks[number]
        top = value + max(float(extra), 0.0)
        found = self._crossing(number, name, t, block, value, top, near)
        if found is None:
            return super()._iso_piece(number, path, variable, value, arrays, extra)
        if found == ():
            return None
        window, start, k0, k1 = found  # the field read for the levels start ...
        rows = slice(k0, k1)
        (i0, j0), (i1, j1) = block.start, block.stop
        px, py = (a.astype(np.float32) for a in output.plan(i0, i1, j0, j1))
        z = output.heights(t, block)[rows]
        take = None  # every stride-th grid line across, and the last (the next block's first)
        if stride > 1:
            ny_, nx_ = z.shape[1:]
            take = (_every(ny_, stride), _every(nx_, stride))
            px, py = px[np.ix_(*take)], py[np.ix_(*take)]
            z = z[:, take[0]][:, :, take[1]]
        x = np.broadcast_to(px[None], z.shape)
        y = np.broadcast_to(py[None], z.shape)
        points = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1).astype(np.float32)
        points = self.placed(points, t)
        data = {}
        for other in arrays:
            if other not in output.variables:
                raise KeyError(f"{output.name}: no variable {other!r}")
            if other == name:
                values = window[k0 - start : k1 - start]
            else:
                values = output.array(block, other).get((t, rows))
            if take is not None:
                values = values[:, take[0]][:, :, take[1]]
            components = output.variables[other]
            data[other] = values.reshape(-1, components) if components > 1 else values.ravel()
        connectivity, offsets, types = self._band_cells(number, *z.shape)
        piece = Piece(self.kind, points, np.zeros(0, np.int64), np.zeros(0, np.int64), None, data)
        piece.band = (k0, k1)
        return piece, connectivity, offsets, types

    def _band_cells(self, number: int, nz: int, ny: int, nx: int) -> tuple:
        """The cells of ``nz`` levels of a block of ny x nx points: the first of the
        cells of the deepest band cut from it so far (the points are numbered level
        by level, so the cells of fewer levels are those of more levels' first). One
        list per block and size across, not one per depth of the band: a surface
        whose band is as deep in no two frames left a list for each depth behind
        (tens of MB each, never dropped)."""
        key = ("band", number, ny, nx)
        with self._cells_lock:
            deepest = self._cells_cache.get(key)
            if deepest is None or deepest[0] < nz:
                deepest = self._cells_cache[key] = (nz, *_hexahedra(nz, ny, nx))
        _, connectivity, offsets, types = deepest
        count = (nz - 1) * (ny - 1) * (nx - 1)
        return connectivity[: 8 * count], offsets[:count], types[:count]

    def _crossing(self, number, name, t, block, value, top, near):
        """Where the field crosses the range ``value`` .. ``top`` in a block: (the field
        read, the level it starts at, the first and the end level of the layers of
        cells it crosses); () when it does not cross; None when the block is no 3D
        field.

        Whole: the field of all levels. ``near``: only the levels around where it
        crossed in the frame read before (by the same reader of the dataset) and a
        margin as deep as that band, at least 3 levels; where it reaches the edge of
        what was read, more is read (the band's depth again, to the top or the
        bottom), so a surface that moved or rose is followed. A crossing apart from
        the band (a drop above, a bubble deep down) is not seen. The first frame, and
        a block where it was not found near the band, is read whole."""
        output = self.output
        array = output.array(block, name)
        nz = None
        guess = self._bands.get((number, name, value, top)) if near else None
        if guess is not None:
            nz = guess[2]
            margin = max(3, guess[1] - guess[0])
            r0, r1 = max(0, guess[0] - margin), min(nz, guess[1] + margin)
            window = np.asarray(array.get((t, slice(r0, r1))), np.float32)
        else:
            window = np.asarray(output.read_block(name, t, block), np.float32)
            if window.ndim != 3 or window.shape[0] < 2:
                return None
            r0, r1, nz = 0, window.shape[0], window.shape[0]
        while True:
            layers = _crossed_layers(window, value, top)
            if not len(layers):
                if guess is None or (r0 == 0 and r1 == nz):
                    self._bands.pop((number, name, value, top), None)
                    return ()
                # not near the band (the surface left the block?): the whole block
                window = np.asarray(output.read_block(name, t, block), np.float32)
                r0, r1, guess = 0, nz, None
                continue
            k0, k1 = int(layers[0]) + r0, int(layers[-1]) + 2 + r0
            low = k0 == r0 and r0 > 0  # at an edge of what was read: read on
            high = k1 == r1 and r1 < nz
            if not (low or high):
                break
            step = max(3, k1 - k0)
            if low:
                below = max(0, r0 - step)
                more = np.asarray(array.get((t, slice(below, r0))), np.float32)
                window, r0 = np.concatenate([more, window]), below
            if high:
                above = min(nz, r1 + step)
                more = np.asarray(array.get((t, slice(r1, above))), np.float32)
                window, r1 = np.concatenate([window, more]), above
        if near:
            if len(self._bands) > 4096:
                self._bands.clear()
            self._bands[(number, name, value, top)] = (k0, k1, nz)
        return window, r0, k0, k1

    def smallest_cell_height(self, index: int) -> float | None:
        output = self.output
        if output.grid != "cartesian" or output.z is None or len(output.z) < 2:
            return None
        heights = np.diff(np.asarray(output.z, np.float64))
        heights = heights[heights > 0]
        return float(heights.min()) if len(heights) else None

    def _water_margin(self) -> float | None:
        """A cartesian volume: twice the interface band (F 45 and 0.3 cells) at its
        tallest cells, and a quarter more (see :meth:`Dataset._water_side`)."""
        output = self.output
        if output.grid != "cartesian" or output.z is None or len(output.z) < 2:
            return None
        from lagoonviz.core.data.reef3d import _interface_cells

        tallest = float(np.max(np.diff(np.asarray(output.z, np.float64))))
        return 2.5 * (_interface_cells(self.folder) + 0.3) * tallest

    # ------------------------------------------------------------- volume faces
    def read(self, index: int, variables: list[str] | None = None, detail: int = 1) -> SurfaceMesh:
        """The outer faces of a σ-grid volume straight from the store: the bottom and
        top levels and the four sides, so only those levels and the tiles along the
        sides are read. Surfaces are read as their pieces (``detail``: every so many
        grid lines, see :meth:`_surface`)."""
        output = self.output
        names = list(output.variables) if variables is None else self._arrays(variables) or []
        if self.role == "seastate":
            return self._sea_state(index, names, detail)
        if output.grid == "surface":
            return self._surface(index, names, detail)
        if output.grid not in ("sigma", "cartesian"):
            return super().read(index, variables)
        nz, ny, nx = output.shape
        faces = []
        x, y = output.x.astype(np.float32), output.y.astype(np.float32)
        curved = output.curvilinear
        for level, flip in ((0, True), (nz - 1, False)):
            z = output.heights(index, level=level)
            data = {n: output.read(n, index, level=level) for n in names}
            # the bottom and top are height fields: normals from their slopes (from
            # the triangles they took seconds for a large volume)
            if curved:
                points = plan_points(output.xc, output.yc, z).reshape(ny, nx, 3)
                normals = plan_normals(points)
            else:
                normals = grid_normals(z, x, y)
                points = grid_points(x, y, z).reshape(ny, nx, 3)
            if flip:
                normals *= -1.0
            faces.append(_face(points, data, flip, normals))
        sides = (
            (0, 0, True, (-1.0, 0.0, 0.0)),
            (0, nx - 1, False, (1.0, 0.0, 0.0)),
            (1, 0, False, (0.0, -1.0, 0.0)),
            (1, ny - 1, True, (0.0, 1.0, 0.0)),
        )
        # the four sides read at once (each a few small chunks per block: the time is in
        # opening files, which threads overlap)
        read = list(
            _side_pool().map(lambda side: self._side(index, side[0], side[1], names), sides)
        )
        for (axis, line, flip, outward), (z, data) in zip(sides, read, strict=True):
            if curved:  # the side follows the grid's boundary line; normals from its triangles
                px = output.xc[:, line] if axis == 0 else output.xc[line, :]
                py = output.yc[:, line] if axis == 0 else output.yc[line, :]
                flat_x = np.broadcast_to(px[None, :], z.shape)
                flat_y = np.broadcast_to(py[None, :], z.shape)
                points = np.stack([flat_x, flat_y, z], axis=-1).astype(np.float32)
                faces.append(_face(points, data, flip))
                continue
            along = y if axis == 0 else x
            a = np.broadcast_to(along[None, :], z.shape)
            p = np.full(z.shape, (x if axis == 0 else y)[line], np.float32)
            points = np.stack([p, a, z] if axis == 0 else [a, p, z], axis=-1)
            faces.append(_face(points, data, flip, np.array(outward, np.float32)))
        return self._placed_mesh(_joined(faces), index)

    def _sea_state(self, index: int, names: list[str], detail: int = 1) -> SurfaceMesh:
        """SEASTATE's map (REEF3D's store ``REEF3D_SEASTATE.lagoon``) with the vectors
        made from its scalars, and where it is wet, as from its files."""
        from lagoonviz.core.data.seastate import add_derived, sources

        stored = self.output.variables
        wanted = sources(names, stored) or []
        if "wet" in stored and "wet" not in wanted:
            wanted.append("wet")
        mesh = self._surface(index, wanted, detail)
        return replace(mesh, point_data=add_derived(mesh.point_data))

    def _surface(
        self, index: int, names: list[str], detail: int = 1, plain: bool = False
    ) -> SurfaceMesh:
        """A free surface or bed as one grid: the blocks joined, two triangles per
        grid cell whose corners all have a point (made once). ``detail`` > 1: every
        so many grid lines only (the first and last always), for playing very large
        surfaces (the streaming memory mode); ``plain``: without the normals."""
        output = self.output
        if self.role == "free_surface" and "eta" in output.variables and "eta" not in names:
            names = [*names, "eta"]  # needed for the vertical scale
        rows, cols = self._lines(detail)
        x, y = output.x, output.y
        # the variables read beside the heights, and while the points and normals
        # are made
        reads = {name: _READS.submit(self._surface_array, name, index, detail) for name in names}
        z = output.heights(index)
        xc, yc = output.xc, output.yc
        if rows is not None:
            z = z[rows][:, cols]
            x, y = x[cols], y[rows]
            if xc is not None:
                xc, yc = xc[rows][:, cols], yc[rows][:, cols]
        with self._cells_lock:
            triangles = self._cells_cache.get(("surface", detail))
            if triangles is None:
                missing = ~np.isfinite(z)
                triangles = grid_triangles(*z.shape, missing if missing.any() else None)
                self._cells_cache[("surface", detail)] = triangles
        if xc is not None:  # a curvilinear grid
            points = plan_points(xc, yc, z)
            normals = None if plain else plan_normals(points.reshape(*z.shape, 3)).reshape(-1, 3)
        else:
            points = grid_points(x, y, z)
            # the normals from the grid's slopes: much faster than from the triangles
            normals = None if plain else grid_normals(z, x, y).reshape(-1, 3)
        data = {name: future.result() for name, future in reads.items()}
        values = {n: _flat(v, z.size) for n, v in data.items()}
        if self.role == "free_surface" and self.solver == "FNPF":
            values = whole_eta(points, values)
        return SurfaceMesh(points, triangles, values, normals=normals)

    def read_plain(self, index: int, names: list[str]) -> SurfaceMesh:
        """A frame to be worked with, not drawn: a surface without its normals."""
        output = self.output
        known = all(n in output.variables for n in names)
        if output.grid != "surface" or output.moving or self.role == "seastate" or not known:
            return self.read(index, names)
        return self._surface(index, list(names), plain=True)

    def parts(self, index: int, names: list[str], least: int = 300_000):
        """A large surface piece by piece, the middle one first, each as points and values
        without triangles: for what any of them tells (the still water level). A small one
        whole."""
        output = self.output
        if output.grid != "surface" or len(output.x) * len(output.y) <= least:
            yield self.read(index, names)
            return
        pieces = self.frames[index].pieces
        order = sorted(range(len(pieces)), key=lambda k: abs(k - len(pieces) // 2))
        for k in order:
            piece = self._piece(pieces[k], names, with_cells=False)
            values = piece.point_data
            if self.role == "free_surface" and self.solver == "FNPF":
                values = whole_eta(piece.points, values)
            yield SurfaceMesh(piece.points, np.zeros((0, 3), np.int32), values)

    def _lines(self, detail: int) -> tuple[np.ndarray | None, np.ndarray | None]:
        """The rows and columns of the grid kept at a ``detail`` (None, None: all)."""
        if detail <= 1:
            return None, None
        output = self.output

        def every(n: int) -> np.ndarray:
            kept = np.arange(0, n, detail)
            return kept if kept[-1] == n - 1 else np.append(kept, n - 1)

        return every(len(output.y)), every(len(output.x))

    def points_per_frame(self) -> int | None:
        output = self.output
        return len(output.x) * len(output.y) * max(output.nlevels, 1)

    def surface_points(self) -> int | None:
        if self.output.grid != "surface":
            return None
        return len(self.output.x) * len(self.output.y)

    def read_values(self, index: int, variable: str) -> np.ndarray | None:
        """One variable of a surface output (sampling the colour range): its array
        alone, no points, triangles or normals."""
        output = self.output
        name = variable.partition(".")[0]
        if output.grid != "surface" or name not in output.variables:
            return super().read_values(index, variable)
        values = output.read(name, index)
        values = values.reshape(-1, values.shape[-1]) if values.ndim == 3 else values.reshape(-1)
        return scalar_values({name: values}, variable)

    def sample_values(self, index: int, variable: str) -> np.ndarray | None:
        """A large surface's values for a colour range: tiles spread over the grid
        (a few percent of it, read in milliseconds), not the whole array."""
        output = self.output
        name = variable.partition(".")[0]
        if output.grid != "surface" or name not in output.variables:
            return super().sample_values(index, variable)
        if len(output.x) * len(output.y) <= SAMPLE_ALL:
            return self.read_values(index, variable)
        values = output.sample(name, index)
        return scalar_values({name: values}, variable)

    def _side(self, t: int, axis: int, line: int, names: list[str]):
        """Heights (nz, n) and fields (nz, n[, 3]) on grid line ``line`` across ``axis``
        (x = x[line] for axis 0), from the blocks that hold it."""
        output = self.output
        nz, ny, nx = output.shape
        n = ny if axis == 0 else nx
        z = np.full((nz, n), np.nan, np.float32)
        data = {
            name: np.full(
                (nz, n, output.variables[name]) if output.variables[name] > 1 else (nz, n),
                np.nan,
                np.float32,
            )
            for name in names
        }
        # the highest numbered first: where blocks overlap, the lowest numbered wins
        for block in sorted(output.blocks, key=lambda b: -b.number):
            local = line - block.start[axis]
            if not 0 <= local < block.size[axis]:
                continue
            other = 1 - axis
            lo, hi = block.start[other], block.stop[other]
            rows = slice(block.k0, block.k0 + block.nz)

            def at(name, levels, block=block, local=local, width=hi - lo):
                return self._on_line(t, block, axis, local, name, levels, width)

            if output.grid == "cartesian":
                heights = np.broadcast_to(output.z[rows, None], (block.nz, hi - lo))
            else:
                bed = at("z_bed", False).astype(np.float64)
                top = at("z_surface", False)
                heights = bed[None] + output.sigma[:, None] * (top - bed)[None]
                heights += at("z_offset", True)
            z[rows, lo:hi] = heights
            for name in names:
                data[name][rows, lo:hi] = at(name, True)
        return z, data

    def _on_line(self, t, block, axis, local, name, levels, width) -> np.ndarray:
        """A block's array on its grid line ``local`` across ``axis``."""
        output = self.output
        if name == "z_offset" and not output.has(name, block.number):
            return np.zeros((block.nz, width), np.float32)
        head = (t, slice(None)) if levels else (t,)
        key = head + ((slice(None), local) if axis == 0 else (local, slice(None)))
        return output.array(block, name)[key]

    # ------------------------------------------------------------- slices
    def read_slice(
        self, index: int, axis: int, position: float, variables: list[str] | None = None
    ) -> SurfaceMesh:
        """A vertical slice of a σ-grid read straight from the store: only the two grid
        lines around the plane (the tiles holding them) are read, and the section is
        their interpolation (exactly what cutting REEF3D's hexahedra gives)."""
        output = self.output
        if output.moving:  # the plane stays, the tank moves: its hexahedra are cut
            return super().read_slice(index, axis, position, variables)
        if axis == 2 and output.grid == "cartesian":
            # a horizontal slice of a Cartesian grid lies between two of its levels
            flat = self._slice_level(index, position, self._arrays(variables) or [])
            return flat if flat is not None else super().read_slice(index, 2, position, variables)
        if output.grid not in ("sigma", "cartesian") or axis not in (0, 1) or output.curvilinear:
            # a curvilinear grid's lines are not planes: its hexahedra are cut
            return super().read_slice(index, axis, position, variables)
        lines = output.x if axis == 0 else output.y
        if len(lines) < 2 or not lines[0] <= position <= lines[-1]:
            return super().read_slice(index, axis, position, variables)
        i = int(np.clip(np.searchsorted(lines, position) - 1, 0, len(lines) - 2))
        w = float((position - lines[i]) / (lines[i + 1] - lines[i]))
        names = self._arrays(variables) or []
        parts = []
        for block in output.blocks:
            low = i - block.start[axis]
            if low < 0 or low + 1 >= block.size[axis]:
                continue  # the plane does not cross this block's cells
            parts.append(self._slice_block(index, block, axis, low, w, position, names))
        if not parts:
            return super().read_slice(index, axis, position, variables)
        return _joined(parts)

    def read_cut(self, index: int, cut: tuple, variables: list[str] | None = None) -> SurfaceMesh:
        """An upright cut along a line or in any direction read straight from the store: only
        the tiles of the columns beside it (the whole volume was read for every frame). A
        plane that leans cuts the hexahedra."""
        output = self.output
        if output.moving or output.grid not in ("sigma", "cartesian") or not upright(cut):
            return super().read_cut(index, cut, variables)
        names = self._arrays(variables)
        names = list(self.components) if names is None else names
        parts = []
        for block in output.blocks:
            (i0, j0), (i1, j1) = block.start, block.stop
            x, y = output.plan(i0, i1, j0, j1)
            key = (block.number, cut)
            if key not in self._posts:
                while len(self._posts) > max(64, 4 * len(output.blocks)):
                    self._posts.pop(next(iter(self._posts)), None)
                self._posts[key] = posts(x, y, cut)
            found = self._posts[key]
            if found is None:
                continue

            def at(name: str, levels: bool = True, block=block, found=found) -> np.ndarray:
                return found.mix(self._columns(index, block, name, found.j, found.i, levels))

            if output.grid == "cartesian":
                z = output.z[block.k0 : block.k0 + block.nz].astype(np.float32)
                z = np.repeat(z[:, None], len(found.j), axis=1)
            else:
                offset = at("z_offset") if output.has("z_offset", block.number) else None
                z = sigma_heights(at("z_bed", False), at("z_surface", False), output.sigma, offset)
            parts.append(curtain(found, x, y, z, at, names, cut))
        return _joined(parts) if parts else self._no_cut(names)

    def read_cuts(
        self, index: int, cuts: list[tuple], variables: list[str] | None = None
    ) -> list[SurfaceMesh]:
        grid = self.output.grid in ("sigma", "cartesian") and not self.output.moving
        if not grid or not all(upright(cut) for cut in cuts):
            return super().read_cuts(index, cuts, variables)
        return [self.read_cut(index, cut, variables) for cut in cuts]

    def _columns(self, t: int, block, name: str, j, i, levels: bool) -> np.ndarray:
        """A block's array in columns (``j``, ``i``, each (k, 4)): (levels, k, 4[, 3]), or
        (k, 4) of an array without levels; read tile by tile, those they stand in."""
        array = self.output.array(block, name)
        inner = array.inner or array.chunks
        high, wide = inner[2:4] if levels else inner[1:3]
        rows, columns = np.asarray(j), np.asarray(i)
        tiles, which = np.unique(
            (rows // high) * (block.size[0] + 1) + columns // wide, return_inverse=True
        )
        which = which.reshape(rows.shape)
        out = None
        for n in range(len(tiles)):
            here = which == n
            j0, i0 = int(rows[here].min()), int(columns[here].min())
            window = (
                slice(j0, int(rows[here].max()) + 1),
                slice(i0, int(columns[here].max()) + 1),
            )
            values = np.asarray(array[(t, slice(None), *window) if levels else (t, *window)])
            if out is None:
                head = values.shape[:1] if levels else ()
                tail = values.shape[3:] if levels else values.shape[2:]
                out = np.empty((*head, *rows.shape, *tail), np.float64)
            picked = (rows[here] - j0, columns[here] - i0)
            if levels:
                out[:, here] = values[:, picked[0], picked[1]]
            else:
                out[here] = values[picked]
        return out

    def _slice_level(self, t: int, position: float, names: list[str]) -> SurfaceMesh | None:
        """A horizontal slice of a Cartesian grid (CFD) read straight from the store:
        only the two levels around the plane are read, each block's part a grid of
        its points across with the values mixed between the levels (what cutting the
        hexahedra gives along their upright edges). The whole volume was read and
        all its cells searched for every frame: seconds for some million points.
        None: the plane does not lie between two levels."""
        output = self.output
        levels = np.asarray(output.z, np.float64)
        if len(levels) < 2 or not levels[0] <= position <= levels[-1]:
            return None
        k = int(np.clip(np.searchsorted(levels, position) - 1, 0, len(levels) - 2))
        w = float((position - levels[k]) / (levels[k + 1] - levels[k]))
        parts = []
        for block in output.blocks:
            low = k - block.k0
            if low < 0 or low + 1 >= (block.nz or 0):
                continue  # the plane does not cross this block's cells
            (i0, j0), (i1, j1) = block.start, block.stop
            px, py = output.plan(i0, i1, j0, j1)
            ny, nx = px.shape
            points = np.empty((ny * nx, 3), np.float32)
            points[:, 0] = px.reshape(-1)
            points[:, 1] = py.reshape(-1)
            points[:, 2] = position
            data = {}
            for name in names:
                pair = output.array(block, name).get((t, slice(low, low + 2))).astype(np.float64)
                values = ((1 - w) * pair[0] + w * pair[1]).astype(np.float32)
                components = output.variables[name]
                data[name] = values.reshape(-1, components) if components > 1 else values.ravel()
            j, i = np.meshgrid(np.arange(ny - 1), np.arange(nx - 1), indexing="ij")
            base = (j * nx + i).ravel()
            quads = np.stack([base, base + 1, base + nx + 1, base + nx], axis=1)
            triangles = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
            edges = unique_edges(
                np.concatenate(
                    [quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]]
                )
            )
            parts.append(SurfaceMesh(points, triangles.astype(np.uint32), data, outlines=edges))
        return _joined(parts) if parts else None

    def _slice_block(self, t, block, axis, low, w, position, names) -> SurfaceMesh:
        output = self.output
        pair = slice(low, low + 2)

        def two(name: str, levels: bool) -> np.ndarray:
            """The block's array at the two grid lines, then mixed: (…, n_along)."""
            array = output.array(block, name)
            head = (t, slice(None)) if levels else (t,)
            key = head + ((slice(None), pair) if axis == 0 else (pair, slice(None)))
            values = array[key]
            where = -1 if axis == 0 else -2
            if values.ndim > (3 if levels else 2):  # vector components last
                where -= 1
            a = np.take(values, 0, axis=where).astype(np.float64)
            b = np.take(values, 1, axis=where).astype(np.float64)
            return (1 - w) * a + w * b

        (i0, j0), (i1, j1) = block.start, block.stop
        if output.grid == "cartesian":
            n_along = (j1 - j0) if axis == 0 else (i1 - i0)
            levels = output.z[block.k0 : block.k0 + block.nz].astype(np.float32)
            z = np.repeat(levels[:, None], n_along, axis=1)
        else:
            bed, top = two("z_bed", False), two("z_surface", False)
            offset = two("z_offset", True) if output.has("z_offset", block.number) else None
            z = sigma_heights(bed, top, output.sigma, offset).astype(np.float32)  # (nz, n)
        along = (output.y[j0:j1] if axis == 0 else output.x[i0:i1]).astype(np.float32)
        nz, n = z.shape
        a = np.broadcast_to(along[None, :], z.shape)
        p = np.full(z.shape, position, np.float32)
        x, y = (p, a) if axis == 0 else (a, p)
        points = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
        data = {}
        for name in names:
            values = two(name, True).astype(np.float32)
            components = output.variables[name]
            data[name] = values.reshape(-1, components) if components > 1 else values.ravel()
        k, j = np.meshgrid(np.arange(nz - 1), np.arange(n - 1), indexing="ij")
        base = (k * n + j).ravel()
        quads = np.stack([base, base + 1, base + n + 1, base + n], axis=1)
        missing = ~np.isfinite(points).all(axis=1)
        if missing.any():
            quads = quads[~missing[quads].any(axis=1)]
        triangles = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
        # the grid lines: the quads' edges, each once
        edges = unique_edges(
            np.concatenate([quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]])
        )
        return SurfaceMesh(points, triangles.astype(np.uint32), data, outlines=edges)

    def _cut_layout(self, index: int):
        """(a moving tank: each output is cut at other cells)"""
        return index if self.output.moving else super()._cut_layout(index)

    def read_streamlines(self, index: int, *args, **options) -> SurfaceMesh:
        """Streamlines; of a moving tank those of the tank at rest, moved with it (its
        velocities are those in the tank)."""
        if not self.output.moving:
            return super().read_streamlines(index, *args, **options)
        return self._placed_mesh(self.at_rest.read_streamlines(index, *args, **options), index)

    # ------------------------------------------------------------- probes
    def point_series(self, variable: str, x: float, y: float) -> tuple[tuple, np.ndarray]:
        """A variable over all outputs at the grid point nearest to (x, y) (the top
        level of a volume): one small chunk per output."""
        name, _, component = variable.partition(".")
        if name not in self.components:
            raise KeyError(f"no variable {name!r} in {self.label}")
        output = self.output
        i, j = output.nearest(x, y)
        values = np.asarray(output.series(name, i, j), np.float64)
        if output.grid in ("sigma", "cartesian"):
            z = float(output.column_heights(i, j)[0, -1])
        else:
            z = float(output.series("z", i, j)[0])
        where = (*output.point_xy(i, j), z)
        if values.ndim == 1:
            return where, values
        if component:
            return where, values[:, "xyz".index(component)]
        return where, np.linalg.norm(values, axis=1)


#: the parts of a painted set of bodies that have no colour of their own (light grey)
BODY_PAINT = "#d3d7d5"


class StoreBodyDataset(Dataset):
    """The floating bodies of a store: each body's mesh moved by its stored motion."""

    source = "lagoon"

    def __init__(self, store: Store, bodies: BodySet):
        self.store = store
        self.bodies = bodies
        key = bodies.info.get("dataset") or f"{store.solver.lower()}_body"
        #: how they are drawn, per triangles of each body
        self._dress: dict[tuple[int, ...], tuple | None] = {}
        super().__init__(key, store.solver, "body", self._frames(), bodies.group.path)
        self.times = np.asarray(bodies.times, np.float64)
        self.run_id = store.run_id
        self.run_started = str(store.run.get("started", "")) if store.run else ""

    @property
    def recorded(self) -> str | None:
        return self.bodies.info.get("dataset")

    def _frames(self) -> list[Frame]:
        path = self.bodies.group.path
        return [
            Frame(int(step), path, [path / f"t{t}"]) for t, step in enumerate(self.bodies.steps)
        ]

    def refresh(self) -> bool:
        """Pick up outputs appended since; True if any."""
        before = len(self.frames)
        if len(self.bodies) == before:
            return False
        self.frames = self._frames()
        self.times = np.asarray(self.bodies.times, np.float64)
        self._step_array = None
        return True

    def _describe(self, first: Frame) -> tuple[str, dict[str, int]]:
        fields: dict[str, int] = {}
        for body in self.bodies.bodies.values():
            fields.update(body.fields)
        return "PolyData", fields

    @property
    def label(self) -> str:
        return super().label + " (LAGOON)"

    def written_span(self) -> tuple[float, float]:
        if self._span is None:
            try:
                first = (self.bodies.group.path / "zarr.json").stat().st_mtime
                last = (self.bodies.group.path / "time" / "zarr.json").stat().st_mtime
            except OSError:
                first = last = 0.0
            self._span = (min(first, last), max(first, last))
        return self._span

    def read(self, index: int, variables: list[str] | None = None) -> SurfaceMesh:
        points, triangles = self.bodies.mesh(index)
        points = origin.local(points, self.store.path)
        names = self._arrays(variables) if variables is not None else list(self.components)
        data = {}
        for name in names or []:
            bodies = self._bodies_at(index)
            parts = [body.field(name, index) for body in bodies if name in body.fields]
            if len(parts) == len(bodies):
                data[name] = np.concatenate(parts)
        mesh = SurfaceMesh(
            points=np.ascontiguousarray(points, np.float32),
            triangles=np.ascontiguousarray(triangles, np.uint32),
            point_data=data,
        )
        return self._dressed(mesh, index).with_normals()

    def _bodies_at(self, index: int) -> list:
        """The bodies of an output, in the order of the mesh (they may be others after a run
        went on: :class:`~lagoonviz.core.data.continued.JoinedBodies`)."""
        if hasattr(self.bodies, "at"):
            return self.bodies.at(index)
        return [body for _, body in sorted(self.bodies.bodies.items())]

    def _dressed(self, mesh: SurfaceMesh, index: int) -> SurfaceMesh:
        """The bodies as they are drawn: those of CORAL with a surface of their own in its
        colours, and not the solver's hull inside it (:mod:`lagoonviz.core.coral.shapes`)."""
        counts = tuple(len(body.triangles) for body in self._bodies_at(index))
        if counts not in self._dress:
            self._dress[counts] = self._make_dress(mesh, list(counts))
        made = self._dress[counts]
        if made is None:
            return mesh
        corners, paint, joined, rest = made
        return SurfaceMesh(
            points=mesh.points[corners],
            triangles=np.arange(len(corners), dtype=np.uint32).reshape(-1, 3),
            point_data={name: values[corners] for name, values in mesh.point_data.items()},
            paint=paint,
            joined=joined,
            rest=rest,
        )

    def _make_dress(self, mesh: SurfaceMesh, counts: list[int]):
        """The corners drawn (indices of points), their colours and shared normals; None:
        the bodies as they are."""
        from lagoonviz.core.coral.shapes import dress, round_groups

        made = dress(self.store.path.parent, counts)
        if made is None or made.plain:
            return None
        drawn = np.repeat(np.asarray(made.shown), counts)
        paint = None
        if any(c is not None for c in made.colours):
            plain = np.array(
                [[int(BODY_PAINT[i : i + 2], 16) / 255 for i in (1, 3, 5)]], np.float32
            )
            parts = [
                np.repeat(plain, n, axis=0) if c is None else c
                for c, n in zip(made.colours, counts, strict=True)
            ]
            paint = np.repeat(np.concatenate(parts)[drawn], 3, axis=0)
        triangles = mesh.triangles[drawn].astype(np.intp)
        rest = None
        if paint is not None and made.rest is not None:
            unknown = np.array([[0.0, 0.0, 0.0, -1.0]], np.float32)  # drawn as it is
            parts = [
                np.repeat(unknown, 3 * n, axis=0) if r is None or len(r) != 3 * n else r
                for r, n in zip(made.rest, counts, strict=True)
            ]
            rest = np.concatenate(parts)[np.repeat(drawn, 3)]
        return triangles.reshape(-1), paint, round_groups(mesh.points, triangles), rest


class StoreParticleDataset(Dataset):
    """Particles or objects of a store (SPEC 10): one point set per output, read
    by the same code as the VTK files (each output is one piece)."""

    source = "lagoon"

    def __init__(self, store: Store, particles: ParticleSet):
        self.store = store
        self.particles = particles
        info = particles.info
        role = str(info.get("role", "particles"))
        key = info.get("dataset") or f"{store.solver.lower()}_{role}"
        super().__init__(key, store.solver, role, self._frames(), particles.group.path)
        self.solver = self._solver(key, store.solver)
        self.times = np.asarray(particles.times, np.float64)
        self.run_id = store.run_id
        self.run_started = str(store.run.get("started", "")) if store.run else ""
        #: each element's centre at the first output, by its id (for "displacement")
        self._start: np.ndarray | None = None

    @property
    def _moves(self) -> bool:
        """DEM elements, ice floes and bodies with an id per point: they get the
        derived field "displacement", how far each element's centre has moved since the
        first output [m] (a stone that has moved shows in another colour)."""
        return self.role in ("dem", "ice", "rods") and "id" in self.particles.point_fields

    def _centres(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        """Each element's centre (mean of its points) at output t, by id: (ids of the
        points, centres indexed by id; NaN for ids without points)."""
        ids = np.asarray(self.particles.point_field("id", t)).astype(np.int64).ravel()
        points = np.asarray(origin.local(self.particles.positions(t), self.store.path), np.float64)
        n = int(ids.max()) + 1 if ids.size else 0
        count = np.bincount(ids, minlength=n).astype(np.float64)
        centres = np.stack([np.bincount(ids, points[:, k], minlength=n) for k in range(3)], 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            centres /= count[:, None]
        return ids, centres

    def _displacement(self, t: int) -> np.ndarray:
        if self._start is None:
            self._start = self._centres(0)[1]
        ids, now = self._centres(t)
        start = self._start
        if len(start) < len(now):  # elements that came later: from where they are now
            start = np.vstack([start, now[len(start) :]])
        moved = np.linalg.norm(now - start[: len(now)], axis=1)
        return np.nan_to_num(moved[ids], nan=0.0).astype(np.float32)

    @staticmethod
    def _solver(key: str, solver: str) -> str:
        """DEM output (``dem_dem``) keeps its own solver name, as in the VTK case."""
        prefix = key.split("_", 1)[0].upper()
        return prefix if prefix in ("DEM", "REEF3D") else solver

    @property
    def recorded(self) -> str | None:
        return self.particles.info.get("dataset")

    def _frames(self) -> list[Frame]:
        path = self.particles.group.path
        return [
            Frame(int(step), path, [path / f"t{t}"]) for t, step in enumerate(self.particles.steps)
        ]

    def _describe(self, first: Frame) -> tuple[str, dict[str, int]]:
        components = {n: c for n, (c, _d) in self.particles.point_fields.items()}
        if self._moves:
            components["displacement"] = 1
        if self.role in CELL_DATA_ROLES:
            for name, (c, _d) in self.particles.cell_fields.items():
                components.setdefault(name, c)
        kind = "Lines" if self.particles.cells == "lines" else "PolyData"
        return kind, components

    @property
    def label(self) -> str:
        return super().label + " (LAGOON)"

    def written_span(self) -> tuple[float, float]:
        if self._span is None:
            try:
                first = (self.particles.group.path / "zarr.json").stat().st_mtime
                last = (self.particles.group.path / "time" / "zarr.json").stat().st_mtime
            except OSError:
                first = last = 0.0
            self._span = (min(first, last), max(first, last))
        return self._span

    def _plain_piece(self, path: Path, arrays: list[str] | None, cell_data: bool) -> Piece:
        t = int(path.name[1:])
        particles = self.particles
        points = origin.local(particles.positions(t), self.store.path)
        point_fields = particles.point_fields
        cell_fields = particles.cell_fields if cell_data else {}
        names = list(point_fields) + list(cell_fields) if arrays is None else arrays
        connectivity, offsets = particles.cell_set(t)
        data = {}
        for name in names:
            if name == "displacement" and self._moves:
                data[name] = self._displacement(t)
            elif name in point_fields:
                data[name] = particles.point_field(name, t)
            elif name in cell_fields and offsets.size:
                values = particles.cell_field(name, t)
                sizes = np.diff(np.concatenate(([0], offsets)))
                spread = np.zeros((len(points), *values.shape[1:]), values.dtype)
                spread[connectivity] = np.repeat(values, sizes, axis=0)
                data[name] = spread
            elif name not in cell_fields:
                raise KeyError(f"{particles.key}: no array {name!r}")
        kind = "Lines" if particles.cells == "lines" else "PolyData"
        return Piece(kind, points, connectivity, offsets, None, data)


class StoreWaterSurface(StoreParticleDataset):
    """CFD's free surface as REEF3D cut it from the level set at its own outputs (P 180,
    a particle set with the role ``water_surface``): other triangles at every output, all
    facing the water. It is shown as what it is, the iso-surface of ``phi`` at 0, read
    instead of cut from the volume."""

    def _describe(self, first: Frame) -> tuple[str, dict[str, int]]:
        kind, components = super()._describe(first)
        return kind, {**components, "elevation": 1, "phi": 1}

    def _plain_piece(self, path: Path, arrays: list[str] | None, cell_data: bool) -> Piece:
        stored = self.particles.point_fields
        names = list(self.components) if arrays is None else arrays
        piece = super()._plain_piece(path, [n for n in names if n in stored], cell_data)
        if "elevation" in names and "elevation" not in stored:
            piece.point_data["elevation"] = np.array(piece.points[:, 2], np.float32)
        if "phi" in names and "phi" not in stored:
            piece.point_data["phi"] = np.zeros(len(piece.points), np.float32)
        return piece

    def volume_lines(self):
        """The grid lines (x, y, z) of the run's volume, which the surface was cut on; None
        without one."""
        for output in self.store.outputs.values():
            if output.grid == "cartesian" and output.z is not None and len(output.z) > 1:
                return output.x, output.y, output.z
        return None

    def read_iso(self, index, variable, value, variables=None, *args, **options) -> SurfaceMesh:
        """phi at 0: the surface itself; lines of its other variables, as on any surface."""
        if variable == "phi" and float(value) == 0.0:
            return self.read(index, self._arrays(variables))
        return super().read_iso(index, variable, value, variables, *args, **options)

    def read_iso_volume(self, index, variable, *args, **options) -> SurfaceMesh:
        if variable == "phi":
            raise ValueError("the surface alone is in this output, not the water under it")
        return super().read_iso_volume(index, variable, *args, **options)

    def bounds(self, index: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Of the first output from ``index`` on that has a surface."""
        for t in range(index, len(self)):
            points = self.particles.positions(t)
            if len(points):
                return points.min(axis=0), points.max(axis=0)
        return np.zeros(3, np.float32), np.zeros(3, np.float32)


def particle_dataset(store: Store, particles: ParticleSet) -> StoreParticleDataset:
    """The dataset of a particle set: particles or objects, or CFD's free surface."""
    surface = particles.info.get("role") == "water_surface"
    return (StoreWaterSurface if surface else StoreParticleDataset)(store, particles)


class StoreAmrDataset(Dataset):
    """An AMR surface of a store (SPEC 11): the leaf surface of each output's grids."""

    source = "lagoon"
    shown_as = "amr"

    def __init__(self, store: Store, amr: AmrSet):
        self.store = store
        self.amr = amr
        key = amr.info.get("dataset") or f"{store.solver.lower()}_{self.shown_as}"
        super().__init__(key, store.solver, self.shown_as, self._frames(), amr.group.path)
        self.times = np.asarray(amr.times, np.float64)
        self.run_id = store.run_id
        self.run_started = str(store.run.get("started", "")) if store.run else ""

    @property
    def recorded(self) -> str | None:
        return self.amr.info.get("dataset")

    def _frames(self) -> list[Frame]:
        path = self.amr.group.path
        return [Frame(int(step), path, [path / f"t{t}"]) for t, step in enumerate(self.amr.steps)]

    def _describe(self, first: Frame) -> tuple[str, dict[str, int]]:
        from lagoonviz.core.data.amr import with_velocity

        components = with_velocity({n: c for n, (c, _d) in self.amr.fields.items()})
        components["level"] = 1
        return "RectilinearGrid", components

    @property
    def label(self) -> str:
        return f"{self.solver} free surface AMR (LAGOON)"

    @property
    def curvilinear(self) -> bool:
        """Grids of a curvilinear grid (G 50): x and y of every node."""
        return bool(self.amr.curvilinear)

    def default_variable(self) -> str:
        for name in ("eta", "elevation", "Hs"):  # (Hs: SEASTATE's AMR maps)
            if name in self.components:
                return name
        return next(iter(self.components), "none")

    def written_span(self) -> tuple[float, float]:
        if self._span is None:
            try:
                first = (self.amr.group.path / "zarr.json").stat().st_mtime
                last = (self.amr.group.path / "time" / "zarr.json").stat().st_mtime
            except OSError:
                first = last = 0.0
            self._span = (min(first, last), max(first, last))
        return self._span

    def _grids(self, index: int, names: list[str] | None):
        from lagoonviz.core.data.amr import AmrGrid

        where = origin.of(self.amr.group.path)
        return [
            AmrGrid(
                level=g.level,
                x=where.axis(g.x, 0),
                y=where.axis(g.y, 1),
                cell_data=g.fields,
                name=f"rank {g.rank}",
            )
            for g in self.amr.grids(index, names)
        ]

    def read(
        self, index: int, variables: list[str] | None = None, max_level: int | None = None
    ) -> SurfaceMesh:
        from lagoonviz.core.data.amr import SURFACE_ARRAYS, leaf_mesh, wanted_arrays

        names = None
        if variables is not None:
            wanted = {v.partition(".")[0] for v in variables if v and v != "none"}
            wanted.update(SURFACE_ARRAYS)
            names = wanted_arrays(wanted, self.amr.fields)
        return leaf_mesh(self._grids(index, names), max_level)

    def read_slice(self, index, axis, position, variables=None) -> SurfaceMesh:
        raise ValueError(f"{self.label}: a surface cannot be sliced")

    def point_series(self, variable: str, x: float, y: float) -> tuple[tuple, np.ndarray]:
        from lagoonviz.core.data.amr import series_name, value_at, wanted_arrays

        if variable.partition(".")[0] not in self.components or variable == "level":
            raise KeyError(f"no variable {variable!r} in {self.label}")
        name = series_name(variable, self.amr.fields)
        arrays = wanted_arrays({name}, self.amr.fields)
        values = np.full(len(self.frames), np.nan)
        for index in range(len(self.frames)):
            found = value_at(self._grids(index, arrays), name, x, y)
            if found is not None:
                values[index] = found[0]
        return (float(x), float(y), 0.0), values


class StoreMapDataset(StoreAmrDataset):
    """Maps of a run's cells in a store (SPEC 11, roles ``maxima`` and ``tidal``):
    SFLOW's maxima (P 112: the highest water, its time, the largest depth and speed,
    how long a cell was flooded) and NHFLOW's long-run statistics (P 160: tidal
    constituents, mean levels and currents), of every grid of the run, the blocks of a
    multi-block grid too. Drawn cell by cell, each in its own value: a cell flooded next
    to one never wet keeps its number, and no value is the mean of two."""

    #: per role: what to colour by first, and the field above 0 where a cell was ever wet
    LOOKS = {  # noqa: RUF012
        "maxima": (("max_eta", "max_depth"), "inundation"),
        "tidal": (("M2_eta_amp", "eta_mean"), "wet_fraction"),
    }

    def __init__(self, store: Store, amr: AmrSet):
        self.shown_as = str(amr.info.get("role"))
        super().__init__(store, amr)

    def _describe(self, first: Frame) -> tuple[str, dict[str, int]]:
        hidden = ("covered",)
        return "RectilinearGrid", {
            n: c for n, (c, _d) in self.amr.fields.items() if n not in hidden
        }

    @property
    def label(self) -> str:
        return Dataset.label.fget(self) + " (LAGOON)"

    def default_variable(self) -> str:
        for name in self.LOOKS[self.role][0]:
            if name in self.components:
                return name
        return next(iter(self.components), "none")

    def read(
        self, index: int, variables: list[str] | None = None, max_level: int | None = None
    ) -> SurfaceMesh:
        from lagoonviz.core.data.amr import cell_mesh

        fields = self.amr.fields
        wet = self.LOOKS[self.role][1]
        names = None
        if variables is not None:
            wanted = {v.partition(".")[0] for v in variables if v and v != "none"}
            names = [n for n in fields if n in wanted or n in ("elevation", "covered", wet)]
        mesh = cell_mesh(self._grids(index, names))
        if wet in mesh.point_data:
            ever = np.nan_to_num(mesh.point_data[wet], nan=0.0) > 0.0
            mesh = replace(mesh, point_data={**mesh.point_data, "wet": ever.astype(np.float32)})
        return mesh


def amr_dataset(store: Store, amr: AmrSet) -> StoreAmrDataset:
    """The dataset of an AMR set of 2D grids: a free surface, or maps of the run."""
    known = str(amr.info.get("role", "amr")) in StoreMapDataset.LOOKS
    return StoreMapDataset(store, amr) if known else StoreAmrDataset(store, amr)


class VolumeTopDataset(Dataset):
    """The free surface of a run that writes none (FNPF or NHFLOW with ``P 10`` and no
    ``P 180``): the top level of its σ-grid volume in a store, which is the free surface,
    read alone (one level per output). ``eta`` is its height over the still water level
    (that of the bed's still water depth, else of the first output) and ``depth`` the
    still water depth over the volume's bottom (dry land where it is none), as REEF3D
    writes them with a free surface."""

    #: made from another output, not written by the run: not converted into a store
    derived = True
    source = "lagoon"

    def __init__(self, volume: StoreDataset, bed: Dataset | None = None):
        self.volume = volume
        self.bed = bed
        self._level: float | None = None
        super().__init__(
            f"{volume.key}_top", volume.solver, "free_surface", list(volume.frames), volume.folder
        )
        self.times = volume.own_times
        self.run_id = volume.run_id
        self.run_started = volume.run_started
        self.earlier_run = volume.earlier_run

    def _describe(self, first: Frame) -> tuple[str, dict[str, int]]:
        components = dict(self.volume.output.variables)
        components.update({"eta": 1, "elevation": 1, "depth": 1})
        return "PolyData", components

    @property
    def label(self) -> str:
        return f"{self.solver} free surface (top of the volume, LAGOON)"

    def written_span(self) -> tuple[float, float]:
        return self.volume.written_span()

    def refresh(self) -> bool:
        grown = self.volume.refresh()
        self.frames = list(self.volume.frames)
        self.times = self.volume.own_times
        self._step_array = None
        return grown

    def still_level(self) -> float:
        """The still water level: the bed's height plus its still water depth where it
        is under water, else the median height of the first output's surface."""
        if self._level is None:
            level = None
            if self.bed is not None:
                try:
                    bed = self.bed.read(0, ["depth"])
                    depth = bed.point_data.get("depth")
                    if depth is not None and np.ndim(depth) == 1:
                        wet = np.isfinite(depth) & (depth > 0)
                        if wet.any():
                            level = float(np.median(bed.points[wet, 2] + depth[wet]))
                except (OSError, ValueError, KeyError):
                    level = None
            if level is None:
                top = self.volume.output.heights(0, level=self.volume.output.shape[0] - 1)
                level = float(np.nanmedian(top))
            self._level = level
        return self._level

    def read(self, index: int, variables: list[str] | None = None, **_options) -> SurfaceMesh:
        output = self.volume.output
        nz, ny, nx = output.shape
        wanted = list(output.variables) if variables is None else variables
        names = [n for n in self.volume._arrays(wanted) or [] if n in output.variables]
        top = output.heights(index, level=nz - 1)
        bottom = output.heights(index, level=0)
        data = {n: output.read(n, index, level=nz - 1) for n in names}
        level = self.still_level()
        data["eta"] = (top - level).astype(np.float32)
        data["elevation"] = top.astype(np.float32)
        data["depth"] = (level - bottom).astype(np.float32)
        if output.curvilinear:
            points = plan_points(output.xc, output.yc, top).reshape(ny, nx, 3)
            normals = plan_normals(points)
        else:
            x, y = output.x.astype(np.float32), output.y.astype(np.float32)
            normals = grid_normals(top, x, y)
            points = grid_points(x, y, top).reshape(ny, nx, 3)
        return _face(points, data, False, normals)


def volume_tops(datasets: list[Dataset]) -> list[Dataset]:
    """The free surfaces of the σ-grid volumes in stores of runs that write no free
    surface (:class:`VolumeTopDataset`), with the bed of the run, if any."""
    tops = []
    for volume in datasets:
        if not isinstance(volume, StoreDataset) or volume.role != "volume":
            continue
        if volume.output.grid != "sigma":
            continue
        same = [d for d in datasets if d.solver == volume.solver and d.same_run_as(volume)]
        if any(d.role in ("free_surface", "amr") for d in same):
            continue
        beds = [d for d in same if d.role == "bed" and not getattr(d, "derived", False)]
        tops.append(VolumeTopDataset(volume, beds[0] if beds else None))
    return tops


def store_datasets(path: str | Path) -> list[Dataset]:
    """The datasets of a LAGOON store, keyed like REEF3D's (``fnpf_volume``); of a run that
    went on from a checkpoint with the outputs before it (:mod:`~lagoonviz.core.data.continued`)."""
    from lagoonviz.core.data.continued import join

    store = join(origin.store(path), origin.store)
    datasets: list[Dataset] = [
        StoreDataset(
            store, output, output.info.get("dataset") or f"{store.solver.lower()}_{output.role}"
        )
        for output in store.outputs.values()
        if len(output.times)
    ]
    datasets += [StoreBodyDataset(store, bodies) for bodies in store.bodies.values() if len(bodies)]
    datasets += [particle_dataset(store, p) for p in store.particles.values() if len(p)]
    datasets += [amr_dataset(store, a) for a in store.amr.values() if len(a) and a.dims != 3]
    return datasets


def store_blocks(path: str | Path) -> list[tuple[str, object]]:
    """The refined blocks of a store's volume (CFD's AMR sets of 3D grids): (solver,
    :class:`~lagoonviz.core.data.amr3d.StoreBlocks`)."""
    from lagoonviz.core.data.amr3d import StoreBlocks
    from lagoonviz.core.data.continued import join

    store = join(Store(path))
    return [(store.solver, StoreBlocks(a)) for a in store.amr.values() if len(a) and a.dims == 3]


def find_stores(case_dir: Path) -> list[Path]:
    """LAGOON stores in a case folder (``REEF3D_<SOLVER>.lagoon``)."""
    if not case_dir.is_dir():
        return []
    return sorted(p for p in case_dir.glob("*.lagoon") if p.is_dir() and is_store(p))


# ----------------------------------------------------------------- time series
class StoreSeriesFile(SeriesFile):
    """A time series table of a store, in place of the ``.dat`` file it came from."""

    def __init__(self, key: str, path: Path, solver: str, group: str, table: Table):
        super().__init__(key, path, solver, group)
        self.table = table
        self._series: TimeSeries | None = None

    @property
    def name(self) -> str:
        return self.table.name or super().name

    @property
    def label(self) -> str:
        return f"{self.solver} {self.name} (LAGOON)"

    def read_own(self) -> TimeSeries:
        with self._lock:
            if self._series is None:
                time, columns = self.table.read()
                found = origin.places(dict(self.table.locations), self.table.group.path)
                self._series = TimeSeries(self.path, time, columns, dict(self.table.units), found)
            return self._series


class StoreProfileSet(ProfileSet):
    """Free surface lines of a store, in place of the WSFLINE files."""

    def __init__(self, key: str, folder: Path, solver: str, stored: StoredProfiles):
        times = np.asarray(stored.times, np.float64)
        super().__init__(
            key,
            folder,
            solver,
            [folder / f"t{i}" for i in range(len(times))],  # one name per time
            times,
            {n: line.y for n, line in stored.lines.items()},
        )
        self.stored = stored

    @property
    def label(self) -> str:
        return f"{self.solver} free surface lines ({len(self.paths)} times, LAGOON)"

    def written_span(self) -> tuple[float, float]:
        try:
            stamp = (self.stored.group.path / "time" / "zarr.json").stat().st_mtime
        except OSError:
            stamp = 0.0
        return stamp, stamp

    def at(self, time: float) -> Profile:
        index = self.index_at(time)
        where = origin.of(self.stored.group.path)
        lines = {
            n: ProfileLine(
                n,
                line.y - where.y,
                where.axis(line.x, 0, rounded=False),
                line.eta(index).astype(np.float64),
                _maybe(line.theory(index)),
            )
            for n, line in self.stored.lines.items()
        }
        return Profile(self.paths[index], float(self.times[index]), lines)


def _maybe(values):
    return None if values is None else np.asarray(values, np.float64)


def _unchanged(path: Path, info: dict) -> bool:
    try:
        stat = path.stat()
    except OSError:
        return False
    return info.get("source_bytes") == stat.st_size and info.get("source_mtime") == stat.st_mtime


def stored_series(stores: list[Path], series: dict, profiles: dict) -> tuple[dict, dict]:
    """Time series and free surface lines from stores, in place of the text files they
    came from where those did not change since (or are gone)."""
    series, profiles = dict(series), dict(profiles)
    for path in stores:
        try:
            store = Store(path)
        except (OSError, ValueError):
            continue
        for key, table in store.tables.items():
            source = store.path.parent / table.source if table.source else table.group.path
            current = series.get(key)
            if current is not None and not _unchanged(current.path, table.info):
                continue  # the file is newer: a run still writing it
            where = source if source.exists() else table.group.path
            series[key] = StoreSeriesFile(key, where, store.solver, table.kind, table)
        for key, stored in store.profiles.items():
            current = profiles.get(key)
            if (
                current is not None
                and len(current.times)
                and (not len(stored.times) or current.times[-1] > stored.times[-1] + 1e-9)
            ):
                continue  # more profiles in the files
            folder = store.path.parent / (stored.source or key)
            profiles[key] = StoreProfileSet(key, folder, store.solver, stored)
    return series, profiles
