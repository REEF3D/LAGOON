# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A dataset of a case: one kind of output over time."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from lagoonviz.core.calculator import add_fields
from lagoonviz.core.data.cuts import PARTS, CellCuts
from lagoonviz.core.data.membranes import Collar, collars_of, find_membrane_dat, with_collars
from lagoonviz.core.data.mesh import (
    CutPlan,
    PieceMerger,
    SurfaceMesh,
    VolumePlan,
    line_segments,
    plan_cut,
    scalar_values,
    triangulate,
    tubes,
    variable_names,
)
from lagoonviz.core.data.reef3d_roles import _DERIVED, CELL_DATA_ROLES, PLAIN_ROLES, ROLE_LABELS
from lagoonviz.core.data.reef3d_values import (
    _by_level,
    _cut_piece,
    _empty_surface,
    _group_height,
    _interface_cells,
    _is_pressure,
    _joined,
    _lines_mesh,
    water_side_values,
    whole_eta,
)
from lagoonviz.core.data.vtkxml import legacy_point_arrays, read_header, read_legacy, read_piece


@dataclass
class Frame:
    """One output time of one dataset: the parallel file or the single serial file."""

    step: int
    path: Path  # .pvtu/.pvtp or the serial file
    pieces: list[Path]


class Dataset:
    """One kind of output of a run (free surface, bed, volume) over all its frames."""

    def __init__(self, key: str, solver: str, role: str, frames: list[Frame], folder: Path):
        if not frames:
            raise ValueError(f"{folder}: no frames")
        self.key = key
        self.solver = solver
        self.role = role
        self.frames = frames
        self.folder = folder
        self.kind, self.components = self._describe(frames[0])
        self._merger = PieceMerger("xy" if self.surface_like else "xyz")
        self._triangles = np.zeros((0, 3), np.uint32)
        self._volume_plan: VolumePlan | None = None
        self._step_array: np.ndarray | None = None
        self._cells: dict[int, tuple] = {}  # piece number -> cells, for slices
        self._column_plans: dict[tuple, object] = {}  # piece sizes -> ColumnPlan (streamlines)
        self._cuts: dict[tuple, CutPlan] = {}  # vertical slices: cut plans per piece
        self._free_cuts = CellCuts()  # those at any angle and along lines
        #: set for output left over from an earlier run in the same folder
        self.earlier_run = False
        #: from the run log (REEF3D_Case), when there is one: the run that wrote these
        #: frames, when it started, and the simulation time of every frame
        self.run_id: str | None = None
        self.run_started = ""
        self.times = None
        self._lock = threading.Lock()  # one merge plan per dataset
        self._span: tuple[float, float] | None = None

    # ------------------------------------------------------------- description
    def _describe(self, first: Frame) -> tuple[str, dict[str, int]]:
        """The kind of grid and the point arrays (name: components), from the first file."""
        if first.pieces[0].suffix == ".vtk":
            return "Lines", legacy_point_arrays(first.pieces[0])
        header = read_header(first.pieces[0])
        kind = "Lines" if header.lines else header.kind
        components = {name: info.components for name, info in header.point_data.items()}
        if self.role in CELL_DATA_ROLES:
            for name, info in header.cell_data.items():
                components.setdefault(name, info.components)
        if self.role == "seastate":  # vectors LAGOON makes from SEASTATE's scalars
            from lagoonviz.core.data.seastate import derived_components

            components.update(derived_components(components))
        return kind, components

    # ------------------------------------------------------------- the clock
    @property
    def times(self) -> np.ndarray | None:
        """The simulation time of every frame on the session's clock: the run's own
        (:attr:`own_times`, from its run log or its files) plus :attr:`time_offset`;
        None when they are not known."""
        own = getattr(self, "own_times", None)
        offset = getattr(self, "_time_offset", 0.0)
        if own is None or not offset:
            return own
        shifted = getattr(self, "_shifted", None)
        if shifted is None or shifted[0] is not own or shifted[1] != offset:
            shifted = self._shifted = (own, offset, np.asarray(own, np.float64) + offset)
        return shifted[2]

    @times.setter
    def times(self, value) -> None:
        self.own_times = value
        self._shifted = None

    @property
    def time_offset(self) -> float:
        """Seconds added to the run's own times (:attr:`Case.time_offset`): a CFD
        coupled to FNPF starts its clock at 0 where FNPF's is at I 241."""
        return getattr(self, "_time_offset", 0.0)

    @time_offset.setter
    def time_offset(self, value: float) -> None:
        self._time_offset = float(value)
        self._shifted = None

    @property
    def label(self) -> str:
        label = f"{self.solver} {ROLE_LABELS.get(self.role, self.role)}"
        if self.earlier_run:
            when = f" {self.run_started[:16].replace('T', ' ')}" if self.run_started else ""
            label += f" (earlier run{when}, outputs {self.steps[0]}–{self.last_step})"
        return label

    @property
    def surface_like(self) -> bool:
        """2.5D surfaces whose points move only vertically."""
        return self.role in ("free_surface", "bed", "seastate")

    @property
    def steps(self) -> list[int]:
        return [frame.step for frame in self.frames]

    def __len__(self) -> int:
        return len(self.frames)

    def variables(self) -> list[str]:
        """Colour-by choices, e.g. ``eta``, ``velocity``, ``velocity.x``."""
        return variable_names(self.components)

    def default_variable(self) -> str:
        preferred = {
            "free_surface": ("eta", "elevation", "WL"),
            "bed": (),  # by depth (made where the output has none): blues and sand
            "volume": ("velocity", "pressure", "elevation"),
            "particles": ("velocity", "age"),
            "water_surface": ("velocity",),
            "cpm_bed": ("bed_change",),
            "seastate": ("Hs",),
        }.get(self.role, ())
        if self.role in ("bed", "topo"):
            return "depth"  # a chart's colours ("seabed"); made where the output has none
        if self.role in ("body", "moving", "structure", "dem", "ice", "rods", "membrane"):
            return "none"  # drawn in their material colour, like steel
        for name in preferred:
            if name in self.components:
                return name
        return next(iter(self.components), "none")

    def written_span(self) -> tuple[float, float]:
        """Modification times of the first and last frame (when the run wrote them)."""
        if self._span is None:
            try:
                first = self.frames[0].pieces[0].stat().st_mtime
                last = self.frames[-1].pieces[0].stat().st_mtime
            except OSError:
                first = last = 0.0
            self._span = (min(first, last), max(first, last))
        return self._span

    def same_run_as(self, other: Dataset, margin: float = 600.0) -> bool:
        """True if both were written during one run: by the run log if both are in it,
        otherwise by overlapping write times."""
        if self.run_id and other.run_id:
            return self.run_id == other.run_id
        a0, a1 = self.written_span()
        b0, b1 = other.written_span()
        # DEM output belongs to whichever solver it is coupled to
        solvers = self.solver == other.solver or bool(
            {self.solver, other.solver} & {"DEM", "REEF3D"}
        )
        return solvers and a0 <= b1 + margin and b0 <= a1 + margin

    @property
    def last_step(self) -> int:
        return self.frames[-1].step

    def index_at_time(self, time: float) -> int | None:
        """Index of the frame shown at a simulation time (run log times): the last one
        written at or before it; None before the first."""
        if self.times is None:
            return None
        index = int(np.searchsorted(self.times, time + 1e-9, side="right")) - 1
        return index if index >= 0 else None

    def frame_index(self, frame: float) -> int:
        """Index of the frame shown at a (fractional) output number on the timeline.

        The timeline counts REEF3D's output numbers, so a dataset with missing or
        leftover outputs still lines up in time: the latest frame at or before the
        position is shown (the first frame before it starts).
        """
        if self._step_array is None:
            self._step_array = np.array(self.steps)
        index = int(np.searchsorted(self._step_array, round(frame), side="right")) - 1
        return min(max(index, 0), len(self.frames) - 1)

    @property
    def collars(self) -> list[Collar]:
        """Membranes: the collar rings of the case's flexible bags (membrane.dat),
        drawn with the fabric (REEF3D writes none)."""
        found = getattr(self, "_collars", None)
        if found is None:
            found = self._collars = collars_of(find_membrane_dat(Path(self.folder), 5))
        return found

    # ------------------------------------------------------------- reading
    def read(self, index: int, variables: list[str] | None = None) -> SurfaceMesh:
        """Read one frame as a surface with the arrays needed for ``variables``.

        ``variables=None`` reads every array. Surfaces are merged across MPI ranks;
        volumes are reduced to their outer boundary.
        """
        frame = self.frames[index]
        arrays = None
        if variables is not None:
            arrays = sorted({v.partition(".")[0] for v in variables if v and v != "none"})
            arrays = [name for name in arrays if name in self.components]
            if self.role == "free_surface" and "eta" in self.components and "eta" not in arrays:
                arrays.append("eta")  # needed for vertical exaggeration
        if self.role == "seastate":  # derived vectors: read their scalars, and wet
            from lagoonviz.core.data.seastate import sources

            on_file = {n: c for n, c in self.components.items() if c == 1 or n not in _DERIVED}
            arrays = sources(arrays, on_file)
            if arrays is not None and "wet" in on_file and "wet" not in arrays:
                arrays.append("wet")
        if self.role in PLAIN_ROLES:
            if self.role == "rods" and arrays is not None and "radius" in self.components:
                arrays = sorted({*arrays, "radius"})
            collars = self.collars if self.role == "membrane" else []
            if collars and arrays is not None and "displacement" in self.components:
                arrays = sorted({*arrays, "displacement"})  # where the ring's nodes started
            mesh = self._read_plain(frame, arrays, self.role in CELL_DATA_ROLES)
            if self.role == "rods" and mesh.segments is not None and "radius" in mesh.point_data:
                return tubes(mesh.points, mesh.segments, mesh.point_data["radius"], mesh.point_data)
            if collars:
                return with_collars(mesh, collars)
            return mesh
        # reading runs in parallel; only making a new plan is serialised
        light = [self._piece(path, point_arrays=arrays, with_cells=False) for path in frame.pieces]
        if self.kind == "UnstructuredGrid":
            with self._lock:
                plan = self._volume_plan
                if plan is None or not plan.accepts(light):
                    full = [self._piece(path, point_arrays=[]) for path in frame.pieces]
                    plan = self._volume_plan = VolumePlan.build(full)
                    del full
            points, data = plan.apply(light)
            triangles = plan.triangles
        else:
            with self._lock:
                if not self._merger.accepts(light):
                    full = [self._piece(path, point_arrays=[]) for path in frame.pieces]
                    merged = self._merger.make_plan(full).apply(full)
                    self._triangles = np.ascontiguousarray(
                        triangulate(merged.connectivity, merged.offsets), dtype=np.uint32
                    )
                plan = self._merger.plan
                triangles = self._triangles
            merged = plan.apply(light)
            points, data = merged.points, merged.point_data
        if self.role == "seastate":
            from lagoonviz.core.data.seastate import add_derived

            data = add_derived(data)
        elif self.role == "free_surface" and self.solver == "FNPF":
            data = whole_eta(points, data)
        mesh = SurfaceMesh(
            points=np.ascontiguousarray(points, dtype=np.float32),
            triangles=triangles,
            point_data=data,
        )
        return mesh.with_normals()  # here, so it runs in the loader thread

    def read_values(self, index: int, variable: str) -> np.ndarray | None:
        """One variable of a frame (to sample the colour range over a run); a store
        reads the array alone."""
        return self.read(index, [variable]).scalar(variable)

    def points_per_frame(self) -> int | None:
        """How many points a frame has, if known without reading one (a LAGOON
        store's grid; None otherwise)."""
        return None

    def surface_points(self) -> int | None:
        """The points of a surface that can be read coarser (a LAGOON store's), None:
        it is always read in full."""
        return None

    def detail_stride(self, points: int) -> int:
        """Every how many grid lines to read a frame to show about ``points`` points
        while playing (streaming); 1: it has no more than that, or is always read in
        full (:meth:`surface_points`)."""
        total = self.surface_points()
        return 1 if total is None else max(1, math.ceil(math.sqrt(total / max(points, 1))))

    def sample_values(self, index: int, variable: str) -> np.ndarray | None:
        """Values of a variable in a frame for a colour range: all of them (a large
        LAGOON store: some spread over the grid, see :meth:`Output.sample`)."""
        return self.read_values(index, variable)

    def _plain_piece(self, path: Path, arrays: list[str] | None, cell_data: bool):
        """One file of an object output (a store hands out its points instead)."""
        if path.suffix == ".vtk":
            return read_legacy(path, arrays)
        return read_piece(path, point_arrays=arrays, cell_to_points=cell_data)

    def _read_plain(
        self, frame: Frame, arrays: list[str] | None, cell_data: bool = False
    ) -> SurfaceMesh:
        """Bodies, mooring lines, structures, particles: the pieces side by side, not
        merged."""
        points, triangles, segments, data_parts = [], [], [], []
        offset = 0
        for path in frame.pieces:
            piece = self._plain_piece(path, arrays, cell_data)
            points.append(piece.points)
            if piece.kind == "Lines":
                # two-point segments, or polylines (CORAL: a cell per mooring line)
                segments.append(line_segments(piece.connectivity, piece.offsets) + offset)
            elif piece.offsets.size:
                triangles.append(triangulate(piece.connectivity, piece.offsets) + offset)
            data_parts.append(piece.point_data)
            offset += piece.points.shape[0]
        names = set.intersection(*(set(d) for d in data_parts)) if data_parts else set()
        mesh = SurfaceMesh(
            points=np.ascontiguousarray(np.concatenate(points), dtype=np.float32),
            triangles=np.ascontiguousarray(
                np.concatenate(triangles) if triangles else np.zeros((0, 3)), dtype=np.uint32
            ),
            point_data={name: np.concatenate([d[name] for d in data_parts]) for name in names},
            segments=np.concatenate(segments).astype(np.uint32) if segments else None,
        )
        return mesh.with_normals()

    def read_slice(
        self, index: int, axis: int, position: float, variables: list[str] | None = None
    ) -> SurfaceMesh:
        """The section of a volume frame with the plane ``x[axis] = position``.

        Each MPI piece is cut on its own; the cells of each piece are read once and
        kept, so later frames read only points and the arrays to colour by.
        """
        if self.kind != "UnstructuredGrid":
            raise ValueError(f"{self.label}: only volumes can be sliced")
        frame = self.frames[index]
        arrays = self._arrays(variables)
        layout = self._cut_layout(index)
        parts = []
        for number, path in enumerate(frame.pieces):
            piece = self._piece(path, point_arrays=arrays, with_cells=False)
            _, connectivity, offsets, types = self._piece_cells(number, path, piece)
            # σ-grids move only vertically: an x or y plane cuts the same edges in every frame
            key = (number, axis, float(position), piece.points.shape[0], layout)
            plan = self._cuts.get(key) if axis in (0, 1) else None
            if plan is None:
                plan = plan_cut(piece.points, connectivity, offsets, types, axis, position)
                if axis in (0, 1):
                    # positions dragged through: keep it small (a few planes' pieces)
                    if len(self._cuts) > max(64, 4 * len(frame.pieces)):
                        self._cuts.clear()
                    self._cuts[key] = plan
            parts.append(plan.apply(piece.points, piece.point_data))
        return _joined(parts)

    def read_cut(self, index: int, cut: tuple, variables: list[str] | None = None) -> SurfaceMesh:
        """The section of a volume frame with a plane at any angle, or upright along a line
        (:mod:`~lagoonviz.core.data.cuts`); with a velocity also its parts along the cut and
        across it."""
        return self.read_cuts(index, [cut], variables)[0]

    def read_cuts(
        self, index: int, cuts: list[tuple], variables: list[str] | None = None
    ) -> list[SurfaceMesh]:
        """Several of them (:meth:`read_cut`) with the volume read once."""
        if self.kind != "UnstructuredGrid":
            raise ValueError(f"{self.label}: only volumes can be sliced")
        arrays, layout = self._arrays(variables), self._cut_layout(index)
        pieces = self.frames[index].pieces
        kept = self._free_cuts
        kept.most = max(kept.most, 2 * len(cuts) * len(pieces))
        parts: list[list[SurfaceMesh]] = [[] for _cut in cuts]
        for number, path in enumerate(pieces):
            piece = self._piece(path, point_arrays=arrays, with_cells=False)
            _, connectivity, offsets, types = self._piece_cells(number, path, piece)
            key = (number, piece.points.shape[0], layout)
            cells = (piece.points, connectivity, offsets, types, piece.point_data)
            for cut, made in zip(cuts, parts, strict=True):
                made += kept.cut(cut, key, *cells)
        return [_joined(made) if made else self._no_cut(arrays) for made in parts]

    def _no_cut(self, arrays) -> SurfaceMesh:
        """A cut that misses the volume."""
        arrays = self.components if arrays is None else arrays
        names = {n: (0, 3) if self.components.get(n) == 3 else (0,) for n in arrays}
        empty = {n: np.zeros(shape, np.float32) for n, shape in names.items()}
        if "velocity" in empty:
            empty |= {n: np.zeros(0, np.float32) for n in PARTS}
        nothing = np.zeros((0, 2), np.uint32)
        return SurfaceMesh(
            np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32), empty, outlines=nothing
        ).with_normals()

    def _cuts_together(self, cuts: list[tuple]) -> list[tuple]:
        """The pieces an iso-surface is cut from (:meth:`_iso_piece`), those that
        are better cut as one put together: here each on its own (a volume with
        refined blocks: its many small blocks as one)."""
        return cuts

    def _cut_layout(self, index: int):
        """What the cells of a frame's pieces depend on besides the piece: nothing
        here (a volume with refined blocks: where they lie)."""
        return None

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
        """A piece to cut iso-surfaces from: (piece with ``arrays``, connectivity,
        offsets, types), or None when no level from ``value`` to ``value + extra`` is
        in it. Here the whole piece; a LAGOON store's volume reads only the levels
        those iso-surfaces pass through
        (:meth:`~lagoonviz.core.data.lagoon.StoreDataset._iso_piece`)."""
        piece = self._piece(path, point_arrays=arrays, with_cells=False)
        _, connectivity, offsets, types = self._piece_cells(number, path, piece)
        return piece, connectivity, offsets, types

    def smallest_cell_height(self, index: int) -> float | None:
        """The height of a frame's smallest cells (a volume's), None: not known."""
        return None

    def _water_margin(self) -> float | None:
        """How far into the water (in phi) the free surface's water-side colours
        look (twice the interface band and a bit, at the largest cell height): what a
        band read must hold besides phi = 0. None: unknown (whole pieces)."""
        return None

    def point_series(self, variable: str, x: float, y: float) -> tuple[tuple, np.ndarray]:
        """A variable over all frames at the grid point nearest to (x, y), e.g. eta
        under the probe: ((x, y, z) of that point, values per frame).

        REEF3D writes the same layout into every frame of an MPI piece, so the place
        of the value in the file is found once and every frame reads only its few
        bytes (thousands of frames in a second); a frame with another layout is read
        normally.
        """
        name, _, component = variable.partition(".")
        if name not in self.components:
            raise KeyError(f"no variable {name!r} in {self.label}")
        best = None
        for number, path in enumerate(self.frames[0].pieces):
            piece = read_piece(path, point_arrays=[], with_cells=False)
            if not len(piece.points):
                continue
            distance = (piece.points[:, 0] - x) ** 2 + (piece.points[:, 1] - y) ** 2
            index = int(np.argmin(distance))
            if best is None or distance[index] < best[0]:
                best = (
                    float(distance[index]),
                    number,
                    index,
                    tuple(map(float, piece.points[index])),
                )
        if best is None:
            raise ValueError(f"{self.label}: no points")
        _, number, index, where = best
        header = read_header(self.frames[0].pieces[number])
        info = header.point_data[name]
        width = info.components * info.dtype.itemsize
        fast = info.format == "appended" and not header.compressed and header.data_start is not None
        if fast:
            start = header.data_start + info.offset + header.header_dtype.itemsize + index * width
            size = self.frames[0].pieces[number].stat().st_size
        values = []
        for frame in self.frames:
            path = frame.pieces[number] if number < len(frame.pieces) else None
            raw = None
            if fast and path is not None and path.stat().st_size == size:
                with open(path, "rb") as handle:
                    handle.seek(start)
                    raw = np.frombuffer(handle.read(width), info.dtype)
            if raw is None or raw.size != info.components:
                if path is None:
                    values.append(np.full(info.components, np.nan))
                    continue
                raw = read_piece(path, point_arrays=[name], with_cells=False).point_data[name]
                raw = np.asarray(raw).reshape(-1, info.components)[index]
            values.append(np.asarray(raw, dtype=np.float64).ravel())
        values = np.array(values)
        if info.components == 1:
            return where, values[:, 0]
        if component:
            return where, values[:, "xyz".index(component)]
        return where, np.linalg.norm(values, axis=1)

    def read_iso(
        self,
        index: int,
        variable: str,
        value: float,
        variables: list[str] | None = None,
        grid_lines: bool = True,
        water_side: bool = False,
        near_surface: bool = False,
        stride: int = 1,
        calculated: tuple | None = None,
    ) -> SurfaceMesh:
        """The iso-surface of a volume frame where ``variable`` equals ``value``.

        Planned anew for every frame (the field moves), with the cells of each piece
        read once and kept, like slices; neighbouring cut points are merged so the
        surface shades smoothly. With ``grid_lines`` its grid lines too (the mesh's
        ``outlines``: where it crosses the cells' faces), a third of the time.

        With ``water_side`` (CFD's free surface, phi at 0) the colours come from just
        below the level set's interface band (:func:`water_side_values`): inside the
        band the density is smoothed over F 45 cells, so phi = 0 carries part of the
        hydrostatic pressure of the band and a blend of the water's and the air's
        velocity, both set by the cell size (with AMR: a step at every block edge).

        With ``near_surface`` a LAGOON store's volume is searched only near where the
        surface was in the frame read before (much less of a large volume read;
        drops and bubbles away from the surface are not found). ``stride``: while the
        time moves, a LAGOON store's volume (no AMR) is cut from every so many grid
        lines across (all its levels), a coarser surface in a fraction of the time.

        ``calculated``: (fields, constants) when ``variable`` is a calculated field
        (:mod:`lagoonviz.core.calculator`): each piece read whole with what the field
        is made of (``variables``), the field calculated at its points, then cut.
        """
        fields = None
        if calculated is not None and variable.partition(".")[0] not in self.components:
            fields, constants = calculated
        if self.kind != "UnstructuredGrid":  # a surface: its line at the value
            from lagoonviz.core.data.mesh import iso_lines

            surface = self.read(index, [*(variables or []), variable])
            if fields:
                surface = replace(
                    surface, point_data=add_fields(surface.point_data, fields, constants)
                )
            field = scalar_values(surface.point_data, variable)
            if field is None:
                raise ValueError(f"{self.label} has no {variable!r} for an iso-line")
            return iso_lines(surface, field, float(value))
        frame = self.frames[index]
        arrays = self._arrays([*(variables or []), variable]) or []
        side = water_side and variable == "phi" and float(value) == 0.0
        own = arrays
        if side and "level" in self.components and "level" not in arrays:
            arrays = [*arrays, "level"]  # (AMR) each grid's band its own depth
        # the water-side colours cut more surfaces below phi = 0: read the levels
        # down to them once, with the free surface's
        extra = self._water_margin() if side else 0.0
        cuts = []
        for number, path in enumerate(frame.pieces):
            if fields:  # a calculated field: the piece whole, the field at its points
                cut = Dataset._iso_piece(self, number, path, variable, float(value), arrays)
                cut[0].point_data = add_fields(cut[0].point_data, fields, constants)
            else:
                cut = self._iso_piece(
                    number, path, variable, float(value), arrays, extra, near_surface, stride
                )
            if cut is not None:  # None: no level of the cut in this piece
                cuts.append(cut)
        together = self._cuts_together(cuts)
        parts = [_cut_piece(cut, variable, float(value), grid_lines) for cut in together]
        surface = _joined(parts) if parts else _empty_surface()
        if side and surface.n_points:
            surface = self._water_side(frame, arrays, cuts, extra, surface)
        if arrays is not own:
            data = {k: v for k, v in surface.point_data.items() if k != "level"}
            surface = replace(surface, point_data=data)
        return surface

    def _water_side(
        self, frame: Frame, arrays: list[str], cuts: list[tuple], extra, surface: SurfaceMesh
    ) -> SurfaceMesh:
        """The free surface (phi at 0) with the colours of the water below it
        (:func:`water_side_values`): at phi = depth, the interface band of the grid the
        surface is on (F 45 of the case's ctrl.txt, default 2.1, plus 0.3 of its cell
        height), the pressure also at 2 depth. With AMR each grid level by its own
        cells: REEF3D's band is so many cells of each grid, and the coarsest grid's
        depth (half a metre and more) lay across a spillway's chute or a jet, whose
        velocity is another. ``cuts``: the pieces the free surface was cut from, holding
        phi up to ``extra`` (None: all of it); not as deep as the layers below: read
        whole."""
        groups = _by_level(cuts)
        median = float(np.median(surface.points[:, 2]))
        heights = {level: _group_height(group, median) for level, group in groups.items()}
        cells = _interface_cells(self.folder) + 0.3
        deepest = 2.0 * cells * max(heights.values(), default=0.0)
        if deepest <= 0.0:
            return surface
        if extra is not None and deepest > extra:
            cuts = [
                cut
                for number, path in enumerate(frame.pieces)
                if (cut := self._iso_piece(number, path, "phi", 0.0, arrays, None)) is not None
            ]
            groups = _by_level(cuts)
        pressure = any(_is_pressure(name) for name in arrays)
        levels = surface.point_data.get("level")
        on = np.rint(levels).astype(np.int64) if levels is not None else None
        data = {name: np.array(values, copy=True) for name, values in surface.point_data.items()}
        for level, group in groups.items():
            depth = cells * heights.get(level, 0.0)
            if depth <= 0.0:
                continue
            mask = (on == level) if on is not None and len(groups) > 1 else None
            if mask is not None and not mask.any():
                continue
            group = self._cuts_together(group)
            layers = []
            for at in (depth, 2.0 * depth) if pressure else (depth,):
                parts = [_cut_piece(cut, "phi", at, False) for cut in group]
                layer = _joined(parts) if parts else None
                layers.append(layer if layer is not None and layer.n_points else None)
            if layers[0] is None:
                continue
            points = surface.points if mask is None else surface.points[mask]
            values = {
                name: (values if mask is None else values[mask]) for name, values in data.items()
            }
            part = SurfaceMesh(points, np.zeros((0, 3), np.uint32), values)
            deeper = layers[1] if len(layers) > 1 else None
            got = water_side_values(part, layers[0], deeper, depth)
            for name, values in got.point_data.items():
                if mask is None:
                    data[name] = values
                else:
                    data[name][mask] = values
        return replace(surface, point_data=data)

    def read_iso_volume(
        self,
        index: int,
        variable: str,
        low: float,
        high: float,
        variables: list[str] | None = None,
        calculated: tuple | None = None,
    ) -> SurfaceMesh:
        """The part of a volume frame where ``variable`` lies between ``low`` and
        ``high`` (ParaView's iso-volume, e.g. the water where the level set phi >= 0),
        as its surface: the iso-surfaces at the two bounds (facing out of the part)
        and the volume's outer surface clipped to the range. ``calculated``: as for
        :meth:`read_iso`."""
        from lagoonviz.core.data.mesh import clip_surface

        low, high = sorted((float(low), float(high)))
        names = [*(variables or []), variable]

        def with_fields(mesh: SurfaceMesh) -> SurfaceMesh:
            if calculated is None or variable.partition(".")[0] in self.components:
                return mesh
            return replace(mesh, point_data=add_fields(mesh.point_data, *calculated))

        if self.kind != "UnstructuredGrid":  # a surface: its part in the range
            surface = with_fields(self.read(index, names))
            field = scalar_values(surface.point_data, variable)
            if field is None:
                raise ValueError(f"{self.label} has no {variable!r} for an iso-volume")
            known = np.isfinite(field)[surface.triangles].all(axis=1)  # dry land: none
            surface = SurfaceMesh(surface.points, surface.triangles[known], surface.point_data)
            part = clip_surface(surface, np.nan_to_num(field), low, "above")
            if part.n_triangles:
                part = clip_surface(part, scalar_values(part.point_data, variable), high, "below")
            return part
        parts = []
        bottom = self.read_iso(index, variable, low, names, calculated=calculated)
        if bottom.n_triangles:  # it faces the rising field: into the part, so turned
            parts.append(
                SurfaceMesh(
                    bottom.points,
                    np.ascontiguousarray(bottom.triangles[:, ::-1]),
                    bottom.point_data,
                )
            )
        top = self.read_iso(index, variable, high, names, calculated=calculated)
        if top.n_triangles:
            parts.append(top)
        outside = with_fields(self.read(index, names))
        field = scalar_values(outside.point_data, variable)
        if field is None:
            raise ValueError("an iso-volume needs a variable")
        outside = clip_surface(outside, field, low, "above")
        if outside.n_triangles:
            outside = clip_surface(
                outside, scalar_values(outside.point_data, variable), high, "below"
            )
        if outside.n_triangles:
            parts.append(SurfaceMesh(outside.points, outside.triangles, outside.point_data))
        if not parts:
            empty = np.zeros((0, 3), np.float32)
            return SurfaceMesh(empty, np.zeros((0, 3), np.uint32), {})
        return _joined(parts)

    def read_between(
        self, index: int, share: float, step: float, method: str, *args, **options
    ) -> SurfaceMesh | None:
        """``method`` (``read_iso``, ``read_slice`` ...) of the volume between two outputs:
        at the ``share`` of the ``step`` seconds from output ``index`` to the next
        (:mod:`lagoonviz.core.data.volume_between`); None when nothing can be said there."""
        from lagoonviz.core.data.volume_between import read_between

        return read_between(self, index, share, step, method, *args, **options)

    def read_streamlines(
        self,
        index: int,
        vector: str,
        axis: int,
        position: float,
        count: int,
        variables: list[str] | None = None,
        lines_in: str = "volume",
    ) -> SurfaceMesh:
        """Streamlines of a vector field, as line segments carrying the sampled
        variables. ``lines_in``:

        * ``"volume"``: through the volume, seeded on the plane ``x[axis] = position``;
        * ``"seed plane"``: in that plane only (the part of the field across the plane
          left out), like on a slice;
        * ``"free surface"``: on this free surface output, along the horizontal part
          of the field, seeded over the wet surface.
        """
        from lagoonviz.core.streamlines import ColumnPlan, SheetGrid, trace, trace_on_sheet

        arrays = self._arrays([*(variables or []), vector]) or []
        if lines_in == "free surface":
            extra = ["depth"] if "depth" in self.components else []
            mesh = self.read(index, [*arrays, *extra])
            if vector not in mesh.point_data or mesh.point_data[vector].ndim != 2:
                raise ValueError(f"{vector!r} is not a vector field of {self.label}")
            depth = mesh.point_data.get("depth")
            sheet = SheetGrid.from_points(
                mesh.points, mesh.point_data, wet=None if depth is None else depth > 0
            )
            lines = trace_on_sheet(sheet, vector, sheet.seeds(count))
            return _lines_mesh(lines, sheet)
        if self.kind != "UnstructuredGrid":
            raise ValueError(f"{self.label}: streamlines need a volume")
        pieces = [
            self._piece(p, point_arrays=arrays, with_cells=False) for p in self.frames[index].pieces
        ]
        names = set.intersection(*(set(p.point_data) for p in pieces)) if pieces else set()
        sizes = tuple(len(p.points) for p in pieces)
        with self._lock:
            plan = self._column_plans.get(sizes)
        if plan is None:  # once per grid: later frames only pick their values
            plan = ColumnPlan.build([p.points for p in pieces])
            with self._lock:
                self._column_plans[sizes] = plan
        grid = plan.grid(
            np.concatenate([p.points for p in pieces]),
            {n: np.concatenate([p.point_data[n] for p in pieces]) for n in names},
        )
        if vector not in grid.fields or grid.fields[vector].ndim != 4:
            raise ValueError(f"{vector!r} is not a vector field of {self.label}")
        follow = vector
        if lines_in == "seed plane":
            in_plane = grid.fields[vector].copy()
            in_plane[..., axis] = 0.0  # what crosses the plane is left out
            grid.fields["_in_plane"] = in_plane
            follow = "_in_plane"
        lines = trace(grid, follow, grid.seeds(axis, position, count))
        grid.fields.pop("_in_plane", None)
        return _lines_mesh(lines, grid)

    def _piece_cells(self, number: int, path: Path, piece) -> tuple:
        """The cells of one MPI piece, read once (the grid does not change); with
        memory use "low memory", read again every time instead of kept."""
        from lagoonviz.core import memory

        keep = memory.current().keep_cells
        with self._lock:
            cells = self._cells.get(number)
            if cells is None or cells[0] != piece.points.shape[0]:
                full = self._piece(path, point_arrays=[])
                cells = (
                    full.points.shape[0],
                    full.connectivity.astype(np.int32),
                    full.offsets.astype(np.int64),
                    full.types,
                )
                if keep:
                    self._cells[number] = cells
            if not keep and self._cells:
                self._cells.clear()  # kept before the mode changed
        return cells

    def _piece(self, path: Path, point_arrays: list[str] | None = None, with_cells: bool = True):
        """One piece of a frame (a VTK file here; a block of a LAGOON store in
        :class:`~lagoonviz.core.data.lagoon.StoreDataset`)."""
        return read_piece(path, point_arrays=point_arrays, with_cells=with_cells)

    def bounds(self, index: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper corner of a frame's points. Read once and kept: it is asked for
        again with every picture (the domain under a background map), and a frame does not
        change while the case stays as it was read (a reload makes new datasets)."""
        index = range(len(self.frames))[index]  # (-1: the last)
        kept = self.__dict__.setdefault("_bounds", {})
        found = kept.get(index)
        if found is None:
            found = kept[index] = self._read_bounds(index)
        low, high = found
        return low.copy(), high.copy()

    def _read_bounds(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        pieces = [
            self._piece(p, point_arrays=[], with_cells=False) for p in self.frames[index].pieces
        ]
        points = np.concatenate([p.points for p in pieces])
        return points.min(axis=0), points.max(axis=0)

    def plan_bounds(self, index: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """The lower and upper corner seen from above, (x, y): where the coordinates of the
        grid tell (a store), without reading the heights."""
        low, high = self.bounds(index)
        return low[:2], high[:2]

    def _arrays(self, variables: list[str] | None) -> list[str] | None:
        if variables is None:
            return None
        names = sorted({v.partition(".")[0] for v in variables if v and v != "none"})
        return [name for name in names if name in self.components]


def preferred(datasets: list[Dataset], short: float = 0.1) -> Dataset:
    """The run to show among alternatives: the latest, unless it is only a short start.

    A run stopped after a few outputs (a test, a crash) is usually not what one
    wants to look at; if the latest run has less than ``short`` times the outputs of
    the longest one, the longest is shown. The others stay selectable.
    """
    if all(d.run_started for d in datasets):  # the run log knows when each run began
        latest = max(datasets, key=lambda d: d.run_started)
    else:
        latest = max(datasets, key=lambda d: d.written_span()[1])
    longest = max(datasets, key=len)
    return latest if len(latest) >= short * len(longest) else longest
