# SPDX-License-Identifier: GPL-3.0-or-later
"""REEF3D cases: find the output of a run and read it frame by frame.

A REEF3D run writes one folder per kind of output next to ``ctrl.txt``::

    REEF3D_NHFLOW_VTU/       REEF3D-NHFLOW-00000012.pvtu  + one .vtu per MPI rank
    REEF3D_NHFLOW_VTP_FSF/   REEF3D-NHFLOW-FSF-00000012.pvtp  (free surface)
    REEF3D_NHFLOW_VTP_BED/   REEF3D-NHFLOW-BED-00000012.pvtp  (bed)
    REEF3D_FNPF_VTU/ ...     REEF3D_CFD_VTU/ ...

:func:`open_case` accepts the case folder, one of these output folders, or a single
file. Each output folder becomes a :class:`Dataset`; its frames are the numbered
files, merged across MPI ranks into one surface.
"""

from __future__ import annotations

import logging
import math
import os
import re
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from lagoon_format.run import FOLDER as RUN_FOLDER
from lagoon_format.run import Output, Run, RunLog, read_case

from lagoonviz.core.calculator import add_fields
from lagoonviz.core.data.membranes import Collar, collars_of, find_membrane_dat, with_collars
from lagoonviz.core.data.mesh import (
    CutPlan,
    PieceMerger,
    SurfaceMesh,
    VolumePlan,
    line_segments,
    orient_by_field,
    plan_cut,
    plan_level,
    scalar_values,
    triangulate,
    tubes,
    variable_names,
    with_grid_lines,
)
from lagoonviz.core.data.profiles import ProfileSet, find_profiles
from lagoonviz.core.data.series import SeriesFile, find_series
from lagoonviz.core.data.vtkxml import (
    legacy_point_arrays,
    read_header,
    read_legacy,
    read_parallel_header,
    read_piece,
    read_time_value,
    split_name,
    split_stem,
)

log = logging.getLogger(__name__)

SOLVERS = ("CFD", "NHFLOW", "FNPF", "SFLOW", "POTENTIAL")

#: dataset roles and the scene item kind that shows them
ROLES = {
    "free_surface": "free_surface",
    "bed": "bathymetry",
    "volume": "volume",
    "body": "body",
    "mooring": "mooring",
    "net": "net",
    "membrane": "membrane",  # NHFLOW's membranes (X 330): the fabric, a bag's collar
    "structure": "structure",
    "dem": "dem",
    "ice": "ice",
    "rods": "rods",
    "particles": "particles",
    "amr": "amr",
    "amr_blocks": "amr_blocks",  # CFD's refined blocks: their outlines
    "solid": "structure",  # DIVEMesh's solids (a monopile, the blocks under a beach)
    "forcing": "structure",  # NHFLOW's direct forcing solids (A 581 - A 589)
    "porous": "structure",  # CFD's porous structures (B 270 - B 291), layer by layer
    "topo": "bathymetry",  # DIVEMesh's bed (its topo objects, geo.dat), before a run
    "geodat": "geodat",  # the points of geo.dat, as DIVEMesh reads them
    "seastate": "seastate",  # SEASTATE's maps of the sea state (Hs, Tp, dir, ...)
    "cpm_bed": "bathymetry",  # the bed of CFD's CPM sediment model (its bedload layer)
    "rocks": "dem",  # rocks for the eye on porous (VRANS) structures: LAGOON_rocks.npz
    "boats": "dem",  # boats for the eye in a harbour: LAGOON_boats.npz (as the rocks)
    "marina": "dem",  # pontoons, jetties and piles for the eye: LAGOON_marina.npz (as the rocks)
}
#: roles of the case, not of a run: DIVEMesh's solids and bed, geo.dat's points
CASE_ROLES = ("solid", "topo", "geodat", "forcing", "porous", "rocks", "boats", "marina")

_FOLDER = re.compile(r"^REEF3D_(?P<solver>[A-Z0-9]+)_(?P<what>VTU|VTP(?:_(?P<tag>[A-Z0-9_]+))?)$")
_SUFFIXES = (".pvtu", ".pvtp", ".vtu", ".vtp", ".vtk")
#: folders of objects in the flow: floating bodies, mooring lines, porous or forced
#: structures, DEM elements (REEF3D_DEM_VTP, written by the DEM for any solver)
_OBJECT_FOLDER = re.compile(
    r"^REEF3D_(?:(?P<solver>[A-Z0-9]+)_)?"
    r"(?P<what>6DOF_VTP|6DOF_Mooring|6DOF_Net|Membrane_VTP|VRANS_VTP|FORCING_VTP|DEM_VTP|ICE|RodTree"
    r"|CPM_Particle|Particles)$"
)
_OBJECT_ROLES = {
    "6DOF_VTP": "body",
    "6DOF_Mooring": "mooring",
    "6DOF_Net": "net",  # nets of bars (X 320): REEF3D-Net-<net>-<output>.vtk
    # membranes (X 330): REEF3D-NHFLOW-Membrane-<membrane>-<output>.vtp, at their own interval
    "Membrane_VTP": "membrane",
    "VRANS_VTP": "structure",
    "FORCING_VTP": "structure",
    "DEM_VTP": "dem",
    "ICE": "ice",  # FNPF ice floes
    "RodTree": "rods",  # rod trees (corals, vegetation): lines with a radius
    "CPM_Particle": "particles",  # CFD's CPM sediment particles (one file per MPI rank)
    "Particles": "particles",  # NHFLOW's Lagrangian particles
}
#: object folders written like the main output: per output a .pvtp and a file per
#: MPI rank, or one serial file per output (not one file per object)
_PARALLEL_OBJECTS = ("CPM_Particle", "Particles")
#: objects shown with the run that wrote them
OBJECT_SHOWN = (
    "body",
    "mooring",
    "net",
    "membrane",
    "structure",
    "dem",
    "ice",
    "rods",
    "particles",
    "cpm_bed",
)
#: roles whose files are drawn as they are (no merging of MPI pieces)
PLAIN_ROLES = ("body", "mooring", "net", "membrane", "structure", "dem", "ice", "rods", "particles")
#: roles whose outputs have their own interval: their times come from the files
OWN_TIME_ROLES = ("dem", "ice", "rods", "particles", "membrane")
#: roles whose cell data (one value per floe or rod) is shown on their points
CELL_DATA_ROLES = ("ice", "rods", "membrane")
#: folders whose files are numbered one per output (not one per object)
_NUMBERED_FOLDERS = ("DEM_VTP", "_ICE", "RodTree")
_PIECE_STEP = re.compile(r"^(?P<stem>.+?)-(?P<piece>\d+)-(?P<step>\d+)$")
_SERIAL_STEP = re.compile(r"^(?P<stem>.+?)-(?P<step>\d+)$")


#: names of the vectors LAGOON makes from SEASTATE's scalars (not in the files)
_DERIVED = ("wave_direction", "wave_vector", "wind", "wave_force", "stokes_transport")


def _role(what: str, tag: str | None, kind: str) -> str:
    if tag in ("FSF", "FS"):
        return "free_surface"
    if tag == "BED":
        return "bed"
    if what == "VTU" or kind == "UnstructuredGrid":
        return "volume"
    return (tag or "surface").lower()


ROLE_LABELS = {
    "free_surface": "free surface",
    "bed": "bed",
    "volume": "volume",
    "body": "bodies",
    "mooring": "mooring lines",
    "net": "nets",
    "membrane": "membranes",
    "structure": "structures",
    "dem": "DEM elements",
    "ice": "ice floes",
    "rods": "rod trees",
    "particles": "particles",
    "cpm_bed": "CPM bed",
    "amr": "free surface AMR",
    "amr_blocks": "AMR blocks",
    "solid": "solids",
    "forcing": "direct forcing solids",
    "porous": "porous structures",
    "topo": "bed",
    "geodat": "geo.dat points",
    "seastate": "sea state",
    "rocks": "rocks (static)",
    "boats": "boats (static)",
    "marina": "marina (static)",
}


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
            "cpm_bed": ("bed_change",),
            "seastate": ("Hs",),
        }.get(self.role, ())
        if self.role in ("bed", "topo"):
            return "depth"  # a chart's colours ("seabed"); made where the output has none
        if self.role in ("body", "structure", "dem", "ice", "rods", "membrane"):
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
        """Lower and upper corner of a frame's points."""
        pieces = [
            self._piece(p, point_arrays=[], with_cells=False) for p in self.frames[index].pieces
        ]
        points = np.concatenate([p.points for p in pieces])
        return points.min(axis=0), points.max(axis=0)

    def _arrays(self, variables: list[str] | None) -> list[str] | None:
        if variables is None:
            return None
        names = sorted({v.partition(".")[0] for v in variables if v and v != "none"})
        return [name for name in names if name in self.components]


@dataclass
class Case:
    """A REEF3D run: its datasets and, if known, the time between outputs."""

    path: Path
    datasets: dict[str, Dataset] = field(default_factory=dict)
    print_interval: float | None = None  # seconds between frames (ctrl.txt P 30)
    #: gauge, 6DOF and force tables (read on first use)
    series: dict[str, SeriesFile] = field(default_factory=dict)
    #: free surface lines along lines (WSFLINE), by solver
    profiles: dict[str, ProfileSet] = field(default_factory=dict)
    #: not run yet: only the input files (control.txt, ctrl.txt), their set-up is shown
    setup_only: bool = False
    #: the domain of each run (lower, upper corner; from the run log), by run
    domains: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    #: the solver ctrl.txt sets up (A 10), "" if it names none
    ctrl_solver: str = ""
    #: outputs of the case folder left out because they do not read, and why
    skipped: list[str] = field(default_factory=list)
    #: where the run's clock starts on the clock of the run it is coupled to: a CFD
    #: coupled to FNPF (ctrl.txt B 92 61 or 62) starts at 0 where FNPF is at I 241
    coupled_offset: float = 0.0
    #: seconds added to every time of the run (outputs, time series, free surface
    #: lines) to put it on the session's clock (see :meth:`set_time_offset`)
    time_offset: float = 0.0

    def set_time_offset(self, offset: float) -> None:
        """Put the run on another clock: ``offset`` seconds added to the times of its
        outputs, time series and free surface lines (its own times are kept)."""
        offset = float(offset)
        if offset == self.time_offset:
            return
        self.time_offset = offset
        for dataset in self.datasets.values():
            if dataset.role not in CASE_ROLES:  # (its geometry is there at any time)
                dataset.time_offset = offset
        for series in self.series.values():
            series.time_offset = offset
        for profiles in self.profiles.values():
            own = getattr(profiles, "own_times", None)
            if own is None:
                own = profiles.own_times = np.asarray(profiles.times, np.float64)
            profiles.times = own + offset

    @property
    def solver(self) -> str:
        for dataset in self.datasets.values():
            return dataset.solver
        return ""

    def by_role(self, role: str) -> Dataset | None:
        """The dataset shown for a role when the item does not name one (see :func:`preferred`)."""
        matches = [d for d in self.datasets.values() if d.role == role]
        return preferred(matches) if matches else None

    @property
    def n_frames(self) -> int:
        """Length of the timeline: the highest output number plus one."""
        return max((d.last_step + 1 for d in self.datasets.values()), default=0)

    def _shown_run(self) -> list[Dataset]:
        """The shown datasets the run wrote (DIVEMesh's solids were written before it)."""
        return [d for d in self.main_datasets().values() if d.role not in CASE_ROLES]

    def main_profiles(self) -> list[ProfileSet]:
        """Free surface lines written during the shown run (as for :meth:`main_series`)."""
        shown = self._shown_run()
        if not shown:
            return list(self.profiles.values())
        start = min(d.written_span()[0] for d in shown) - 600.0
        end = max(d.written_span()[1] for d in shown) + 600.0
        return [p for p in self.profiles.values() if start <= p.written_span()[1] <= end]

    def main_series(self, limit: int = 4) -> list[SeriesFile]:
        """Time series to plot when the case is opened: those of the shown run.

        A series belongs to the run if its file was last written while the run's
        surfaces were written. Wave gauges come first, then forces and motions.
        """
        shown = self._shown_run()
        if shown:
            start = min(d.written_span()[0] for d in shown) - 600.0
            end = max(d.written_span()[1] for d in shown) + 600.0
        else:
            start, end = -np.inf, np.inf
        order = {"wave gauges": 0, "6DOF": 1, "forces": 2}
        picked = []
        for item in sorted(self.series.values(), key=lambda f: (order.get(f.group, 9), f.key)):
            written = item.written()
            if written is None:
                continue
            if not start <= written <= end:
                continue
            if item.group == "6DOF" and not any(
                word in item.path.stem for word in ("forces", "position")
            ):
                continue  # velocities and mooring lines stay available, not shown
            if item.group in ("wave theory", "CORAL"):
                continue  # (REEF3D writes one even without P 58; CORAL's: available)
            picked.append(item)
        return picked[:limit]

    def _pool(self) -> list[Dataset]:
        """The datasets the case opens with: those of the solver ctrl.txt sets up
        (A 10), when that solver wrote any (a folder holding an older NHFLOW or FNPF
        run next to the CFD run going on shows the CFD run), with the DEM elements
        coupled to it; and the case's own (DIVEMesh's solids and bed, geo.dat,
        forcing solids). All datasets when
        ctrl.txt names none or its solver wrote nothing yet."""
        every = list(self.datasets.values())
        if not self.ctrl_solver:
            return every
        own = [d for d in every if d.solver == self.ctrl_solver and d.role not in CASE_ROLES]
        if not own:
            return every
        # DEM output belongs to whichever solver it is coupled to (as in Dataset.same_run_as)
        return [
            d
            for d in every
            if d.solver == self.ctrl_solver or d.solver in ("DEM", "REEF3D") or d.role in CASE_ROLES
        ]

    def main_volume(self) -> Dataset | None:
        """The volume of the run :meth:`main_datasets` shows (None: it shows the
        volume itself, or the run wrote none)."""
        main = self.main_datasets()
        if "volume" in main:
            return None
        lead = main.get("free_surface") or main.get("amr") or main.get("bed")
        volumes = [
            d for d in self._pool() if d.role == "volume" and (lead is None or d.same_run_as(lead))
        ]
        return max(volumes, key=len) if volumes else None

    def main_datasets(self) -> dict[str, Dataset]:
        """What to show when the case is opened (see :meth:`_main_datasets`), and
        SEASTATE's sea state map of the latest run, if it wrote one."""
        chosen = self._main_datasets()
        maps = [d for d in self._pool() if d.role == "seastate"]
        if maps:
            chosen["seastate"] = preferred(maps)
        return chosen

    @staticmethod
    def _with_volume_top(
        pool: list[Dataset], surfaces: list[Dataset], refined: list[Dataset]
    ) -> list[Dataset]:
        """The surfaces to choose from when the latest run wrote a σ-grid volume and a
        bed but no free surface (FNPF or NHFLOW with ``P 10`` and no ``P 180``): the top
        of the volume (:class:`~lagoonviz.core.data.lagoon.VolumeTopDataset`) is its
        free surface. In a flume (one cell across, or far narrower than long) the
        volume itself is shown instead, so its beds are left out of the surfaces: from
        above, a flume's surfaces are thin lines and its tank is its side."""
        if not surfaces or refined or any(d.role == "free_surface" for d in surfaces):
            return surfaces
        volumes = [d for d in pool if d.role == "volume"]
        if not volumes:
            return surfaces
        lead = max(volumes, key=lambda d: d.written_span()[1])
        newest_bed = max(surfaces, key=lambda d: d.written_span()[1])
        if not (
            lead.same_run_as(newest_bed) or lead.written_span()[1] >= newest_bed.written_span()[1]
        ):
            return surfaces  # the volume is of an older run than the bed
        if _flume(lead):
            return []
        tops = [d for d in pool if d.role == "free_surface" and getattr(d, "volume", None) is lead]
        return surfaces + tops[:1] if tops else surfaces

    def _main_datasets(self) -> dict[str, Dataset]:
        """What to show when the case is opened: the most recent run's surfaces.

        A folder can hold output of several runs (REEF3D overwrites only the files it
        writes again), e.g. an FNPF run next to an older NHFLOW run, or a bed from an
        earlier run. The free surface (or bed) written last picks the run; outputs
        written during that run join it; a bed of the same solver joins in any case.
        Without surfaces, the volume is shown. Only the solver ctrl.txt sets up is
        looked at, if it wrote anything (:meth:`_pool`). An AMR surface of the run is shown in
        place of its free surface (its level 0 is that surface).
        """
        pool = self._pool()
        # (not the beds LAGOON makes of other outputs: they join what they belong to)
        surfaces = [
            d
            for d in pool
            if d.role in ("free_surface", "bed") and not getattr(d, "derived", False)
        ]
        refined = [d for d in pool if d.role == "amr"]
        surfaces = self._with_volume_top(pool, surfaces, refined)
        if not surfaces and refined:
            amr = preferred(refined)
            beds = [d for d in pool if getattr(d, "amr", None) is amr]
            return {"bed": beds[0], "amr": amr} if beds else {"amr": amr}
        if not surfaces:
            volumes = [d for d in pool if d.role == "volume"]
            if not volumes:  # not run yet: DIVEMesh's bed and solids, if any
                found = {}
                for role in ("topo", "solid", "forcing", "porous", "rocks", "boats", "marina"):
                    matches = [d for d in pool if d.role == role]
                    if matches:
                        found[role] = matches[0]
                # a run that wrote only its particles or objects (CPM parcels and
                # their bed, DEM elements): those of the latest run
                objects = [d for d in pool if d.role in OBJECT_SHOWN]
                if objects:
                    lead = preferred(objects)
                    for role in OBJECT_SHOWN:
                        options = [d for d in objects if d.role == role and d.same_run_as(lead)]
                        if options:
                            found[role] = max(options, key=len)
                return found
            lead = max(volumes, key=lambda d: d.written_span()[1])
            chosen = {"volume": lead}
            # the bed of a CFD run (it writes none, LAGOON makes it of the volume), or
            # the bed a σ-grid run (FNPF, NHFLOW) writes next to its volume
            beds = [d for d in pool if d.role == "bed" and getattr(d, "volume", None) is lead]
            beds += [
                d
                for d in pool
                if d.role == "bed" and not getattr(d, "derived", False) and d.same_run_as(lead)
            ]
            if beds:  # drawn first
                chosen = {"bed": beds[0], **chosen}
            solid = self._solids_of(lead)
            if solid is not None:
                chosen = {"solid": solid, **chosen}
            forcing = self.by_role("forcing")
            if forcing is not None:
                chosen = {"forcing": forcing, **chosen}
            porous = self.by_role("porous")
            if porous is not None:
                chosen = {"porous": porous, **chosen}
            for role in ("rocks", "boats", "marina"):
                shown = self.by_role(role)
                if shown is not None:
                    chosen[role] = shown
            # objects of the same run (CFD's floating bodies, structures, AMR blocks)
            for role in (*OBJECT_SHOWN, "amr_blocks"):
                options = [d for d in pool if d.role == role and d.same_run_as(lead)]
                if options:
                    chosen[role] = max(options, key=len)
            return _without_vrans_file(chosen)
        free = [d for d in surfaces if d.role == "free_surface"]
        lead = preferred(free or surfaces)
        chosen = {lead.role: lead}
        for role in ("bed", "free_surface"):
            if role in chosen:
                continue
            options = [d for d in surfaces if d.role == role and d.same_run_as(lead)]
            if not options and role == "bed":
                # the bed rarely changes between runs: take the solver's latest one
                options = [d for d in surfaces if d.role == "bed" and d.solver == lead.solver]
                options = [preferred(options)] if options else []
            if options:
                chosen[role] = max(options, key=len)
        # objects of the same run: bodies, mooring lines, structures
        for role in OBJECT_SHOWN:
            options = [d for d in pool if d.role == role and d.same_run_as(lead)]
            if options:
                chosen[role] = max(options, key=len)
        options = [d for d in refined if d.same_run_as(lead)]
        if options:
            chosen["amr"] = preferred(options)
            chosen.pop("free_surface", None)
            # its bed, of all blocks and patches (a curvilinear grid's), for the run's
            beds = [d for d in pool if getattr(d, "amr", None) is chosen["amr"]]
            if beds:
                chosen["bed"] = beds[0]
        solid = self._solids_of(lead)
        if solid is not None:
            chosen["solid"] = solid
        forcing = self.by_role("forcing")
        if forcing is not None:
            chosen["forcing"] = forcing
        porous = self.by_role("porous")
        if porous is not None:
            chosen["porous"] = porous
        for role in ("rocks", "boats", "marina"):
            shown = self.by_role(role)
            if shown is not None:
                chosen[role] = shown
        chosen = _without_vrans_file(chosen)
        # beds are drawn first, so a transparent free surface shows them
        order = (
            "bed",
            "cpm_bed",
            "solid",
            "forcing",
            "porous",
            "structure",
            "body",
            "rocks",
            "marina",
            "boats",
            "dem",
            "ice",
            "rods",
            "particles",
            "mooring",
            "net",
            "membrane",
            "free_surface",
            "amr",
        )
        return {role: chosen[role] for role in order if role in chosen}

    def _solids_of(self, lead: Dataset) -> Dataset | None:
        """DIVEMesh's solids, shown with any run of the case (they belong to the
        case, not to a run), unless they lie outside the domain of the run shown
        (``lead``'s, from the run log): then they are another case's."""
        solids = [d for d in self.datasets.values() if d.role == "solid"]
        if not solids:
            return None
        domain = self.domains.get(lead.run_id) if lead.run_id else None
        if domain is not None and not solids[0].reaches(*domain):
            return None
        return solids[0]

    def describe(self) -> str:
        lines = [f"REEF3D case {self.path}"]
        for dataset in self.datasets.values():
            lines.append(
                f"  {dataset.key}: {dataset.label}, {len(dataset)} frames, "
                f"{len(dataset.frames[0].pieces)} pieces, "
                f"variables: {', '.join(dataset.components)}"
            )
        return "\n".join(lines)


class SolidDataset(Dataset):
    """DIVEMesh's solids of a case (:mod:`lagoonviz.core.data.divemesh`): one frame,
    shown at any time, read from a LAGOON store (SPEC 12), from
    DIVEMesh_Paraview/REEF3D_Solid.vtp or built from control.txt. The faces that lie
    in the bed (``bed_source``'s first frame) are left out."""

    def __init__(self, source: Path, case_dir: Path) -> None:
        self.source = source
        #: read from a store (``source`` is the store's folder)
        self.stored = Path(source).is_dir()
        #: the bed whose faces the solids leave out (set when the case is opened)
        self.bed_source: Dataset | None = None
        self._mesh: SurfaceMesh | None = None
        self._plan: tuple[np.ndarray, np.ndarray] | None = None
        super().__init__(
            "divemesh_solids", "DIVEMesh", "solid", [Frame(0, source, [source])], case_dir
        )

    def _describe(self, first: Frame) -> tuple[str, dict[str, int]]:
        return "PolyData", {}

    @property
    def label(self) -> str:
        return "DIVEMesh solids"

    def read(self, index: int = 0, variables: list[str] | None = None) -> SurfaceMesh:
        if self._mesh is None:
            self._mesh = self._build()
        return self._mesh

    def plan_extent(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Lower and upper corner of the solids seen from above (x, y); None if
        there are none or they cannot be read."""
        if self._plan is None:
            try:
                if self.source.suffix == ".vtp":
                    points = read_piece(self.source, point_arrays=[], with_cells=False).points
                else:
                    points = self.triangles()[0]
            except (OSError, ValueError, KeyError, IndexError):
                return None
            points = np.asarray(points, np.float64).reshape(-1, 3)[:, :2]
            points = points[np.isfinite(points).all(axis=1)]
            if not len(points):
                return None
            self._plan = (points.min(axis=0), points.max(axis=0))
        return self._plan

    def reaches(self, low, high, margin: float = 0.05) -> bool:
        """True if the solids reach into a domain (lower, upper corner; seen from
        above, with a margin of a share of its size). True if they cannot be read."""
        extent = self.plan_extent()
        if extent is None:
            return True
        low, high = np.asarray(low, float)[:2], np.asarray(high, float)[:2]
        pad = margin * float(np.max(high - low))
        return bool((extent[0] <= high + pad).all() and (extent[1] >= low - pad).all())

    def triangles(self) -> tuple[np.ndarray, np.ndarray]:
        """The solids as they are (the faces in the bed too): points, triangles."""
        from lagoonviz.core.data.divemesh import solids_from_control

        if self.stored:
            from lagoon_format.store import Store

            found = Store(self.source).solids()
            if found is None:
                raise ValueError(f"{self.source.name} holds no solids")
            return found[0], found[1]
        if self.source.suffix == ".vtp":
            mesh = self._read_plain(self.frames[0], [], False)
            return mesh.points, mesh.triangles
        points, triangles, _ = solids_from_control(self.source)
        return points, triangles

    def _build(self) -> SurfaceMesh:
        from lagoonviz.core.data.divemesh import bed_faces

        points, triangles = self.triangles()
        if self.bed_source is not None and len(triangles):
            try:
                bed = self.bed_source.read(0, []).points
            except (OSError, ValueError):
                bed = None
            if bed is not None:
                triangles = triangles[~bed_faces(points, triangles, bed)]
        return SurfaceMesh(
            points=np.ascontiguousarray(points, dtype=np.float32),
            triangles=np.ascontiguousarray(triangles, dtype=np.uint32),
            point_data={},
        ).with_normals()

    def written_span(self) -> tuple[float, float]:
        try:
            written = self.source.stat().st_mtime
        except OSError:
            written = 0.0
        return written, written


class RocksDataset(Dataset):
    """Rocks for the eye (``LAGOON_rocks.npz`` in the case folder): rock shapes and
    where each lies, laid on structures the run models as porous (VRANS), so that a
    breakwater looks like rock where only part of it is DEM. One frame, shown at any
    time; not part of the simulation.

    The file: ``points`` and ``triangles`` of the shapes one after the other
    (``shape_point_start``, ``shape_triangle_start``: where each begins, one more at
    the end; triangles count from the shape's first point, facing out), and per rock
    its ``shape``, ``centre`` (n, 3) and ``rotation`` (n, 3, 3: body to case
    coordinates)."""

    FILE = "LAGOON_rocks.npz"
    KEY, ROLE, LABEL = "lagoon_rocks", "rocks", "Rocks (static, LAGOON_rocks.npz)"

    def __init__(self, source: Path, case_dir: Path) -> None:
        self.source = source
        self._mesh: SurfaceMesh | None = None
        self._stamp = None
        self._making = threading.Lock()  # made once, not by each reading thread
        super().__init__(self.KEY, "LAGOON", self.ROLE, [Frame(0, source, [source])], case_dir)

    def _describe(self, first: Frame) -> tuple[str, dict[str, int]]:
        return "PolyData", {}

    @property
    def label(self) -> str:
        return self.LABEL

    def read(self, index: int = 0, variables: list[str] | None = None) -> SurfaceMesh:
        try:
            info = self.source.stat()
            stamp = (info.st_mtime_ns, info.st_size)
        except OSError:
            stamp = None
        with self._making:
            if self._mesh is None or stamp != self._stamp:  # the file changed: again
                self._mesh = rocks_mesh(self.source)
                self._stamp = stamp
            return self._mesh

    def written_span(self) -> tuple[float, float]:
        try:
            written = self.source.stat().st_mtime
        except OSError:
            written = 0.0
        return written, written


class BoatsDataset(RocksDataset):
    """Boats for the eye (``LAGOON_boats.npz`` in the case folder): moored boats in a
    harbour, in the format of :class:`RocksDataset` (hull shapes and where each lies).
    One frame, shown at any time; not part of the simulation."""

    FILE = "LAGOON_boats.npz"
    KEY, ROLE, LABEL = "lagoon_boats", "boats", "Boats (static, LAGOON_boats.npz)"


class MarinaDataset(RocksDataset):
    """The berthing structures of a harbour for the eye (``LAGOON_marina.npz`` in the case folder):
    pontoons, jetties and piles, in the format of :class:`RocksDataset`. One frame, shown at any
    time; not part of the simulation."""

    FILE = "LAGOON_marina.npz"
    KEY, ROLE, LABEL = "lagoon_marina", "marina", "Marina (static, LAGOON_marina.npz)"


def rocks_mesh(path: str | Path) -> SurfaceMesh:
    """The rocks of a ``LAGOON_rocks.npz`` (:class:`RocksDataset`) as one surface."""
    with np.load(path) as z:
        shape_points, shape_triangles = z["points"], z["triangles"]
        ps, ts = z["shape_point_start"], z["shape_triangle_start"]
        shape, centre, rotation = z["shape"], z["centre"], z["rotation"]
    points, triangles, offset = [], [], 0
    for k in range(len(ps) - 1):
        chosen = np.flatnonzero(shape == k)
        if not len(chosen):
            continue
        body = shape_points[ps[k] : ps[k + 1]].astype(np.float64)
        faces = shape_triangles[ts[k] : ts[k + 1]].astype(np.int64)
        placed = np.einsum("nij,vj->nvi", rotation[chosen].astype(np.float64), body)
        placed += centre[chosen][:, None, :]
        points.append(placed.reshape(-1, 3))
        starts = offset + len(body) * np.arange(len(chosen))
        triangles.append((faces[None, :, :] + starts[:, None, None]).reshape(-1, 3))
        offset += len(body) * len(chosen)
    if not points:
        return SurfaceMesh(
            points=np.zeros((0, 3), np.float32), triangles=np.zeros((0, 3), np.uint32)
        )
    return SurfaceMesh(
        points=np.ascontiguousarray(np.vstack(points), dtype=np.float32),
        triangles=np.ascontiguousarray(np.vstack(triangles), dtype=np.uint32),
        point_data={},
    ).with_normals()


class ForcingDataset(Dataset):
    """NHFLOW's direct forcing solids (:mod:`lagoonviz.core.data.forcing`): one frame,
    shown at any time, read from REEF3D_NHFLOW_FORCING_VTP, built from ctrl.txt, or
    read from a LAGOON store (SPEC 12, group "forcing"; ``source`` the store's folder)."""

    def __init__(self, source: Path, case_dir: Path) -> None:
        self.source = source
        self._mesh: SurfaceMesh | None = None
        frames = [Frame(0, source, [source])]
        super().__init__("nhflow_forcing", "NHFLOW", "forcing", frames, case_dir)

    def _describe(self, first: Frame) -> tuple[str, dict[str, int]]:
        return "PolyData", {}

    @property
    def label(self) -> str:
        return "NHFLOW direct forcing solids"

    def read(self, index: int = 0, variables: list[str] | None = None) -> SurfaceMesh:
        if self._mesh is None:
            from lagoonviz.core.data.forcing import forcing_from_ctrl

            if Path(self.source).is_dir():
                from lagoon_format.store import Store

                found = Store(self.source).forcing_solids()
                if found is None:
                    raise ValueError(f"{Path(self.source).name} holds no forcing solids")
                points, triangles = found[0], found[1]
            elif self.source.suffix == ".vtp":
                mesh = self._read_plain(self.frames[0], [], False)
                points, triangles = mesh.points, mesh.triangles
            else:
                points, triangles, _ = forcing_from_ctrl(self.source)
            self._mesh = SurfaceMesh(
                points=np.ascontiguousarray(points, dtype=np.float32),
                triangles=np.ascontiguousarray(triangles, dtype=np.uint32),
                point_data={},
            ).with_normals()
        return self._mesh

    def written_span(self) -> tuple[float, float]:
        try:
            written = self.source.stat().st_mtime
        except OSError:
            written = 0.0
        return written, written


class PorousDataset(Dataset):
    """The porous structures of ctrl.txt (VRANS; :mod:`lagoonviz.core.data.porous`):
    CFD's (B 270 - B 291), each as REEF3D fills its cells (a later one holds where
    they overlap), or NHFLOW's body (B 210 - B 219) with its layers (B 201, B 202).
    One frame, shown at any time, with porosity, d50 and layer (its material's
    number) and its edges as outlines."""

    def __init__(self, source: Path, case_dir: Path) -> None:
        from lagoonviz.core.data.porous import read_porous

        self.source = source
        self._mesh: SurfaceMesh | None = None
        self._stamp = None
        self._making = threading.Lock()  # made once, not by each reading thread
        solver = "CFD" if read_porous(source) else "NHFLOW"
        frames = [Frame(0, source, [source])]
        super().__init__(f"{solver.lower()}_porous", solver, "porous", frames, case_dir)

    def _describe(self, first: Frame) -> tuple[str, dict[str, int]]:
        return "PolyData", {"porosity": 1, "d50": 1, "layer": 1}

    @property
    def label(self) -> str:
        return "Porous structures (ctrl.txt)"

    def default_variable(self) -> str:
        return "d50"  # the layers of a rubble mound: armour, filter, core

    def read(self, index: int = 0, variables: list[str] | None = None) -> SurfaceMesh:
        stamp = tuple(_stamp(p) for p in (self.source, self.source.parent / "solid.stl"))
        with self._making:
            # ctrl.txt or solid.stl (B 230) changed: again
            if self._mesh is None or stamp != self._stamp:
                from lagoonviz.core.data.porous import porous_from_ctrl

                self._mesh = porous_from_ctrl(self.source)
                self._stamp = stamp
            return self._mesh

    def written_span(self) -> tuple[float, float]:
        try:
            written = self.source.stat().st_mtime
        except OSError:
            written = 0.0
        return written, written


class TopoDataset(Dataset):
    """DIVEMesh's bed of a case (``DIVEMesh_Paraview/REEF3D_Topo.vtp``: its topo objects
    and the bed from geo.dat), one frame shown at any time: the bed of the set-up,
    before REEF3D has run."""

    def __init__(self, source: Path, case_dir: Path) -> None:
        self.source = source
        self._mesh: SurfaceMesh | None = None
        super().__init__(
            "divemesh_topo", "DIVEMesh", "topo", [Frame(0, source, [source])], case_dir
        )

    def _describe(self, first: Frame) -> tuple[str, dict[str, int]]:
        return "PolyData", {}

    @property
    def label(self) -> str:
        return "DIVEMesh bed"

    def read(self, index: int = 0, variables: list[str] | None = None) -> SurfaceMesh:
        if self._mesh is None:
            self._mesh = self._read_plain(self.frames[0], [], False)
        return self._mesh

    def written_span(self) -> tuple[float, float]:
        try:
            written = self.source.stat().st_mtime
        except OSError:
            written = 0.0
        return written, written


class GeoDatDataset(Dataset):
    """The points of a case's ``geo.dat`` (x y z per line), as DIVEMesh reads them
    with G 10 1 (scaled with G 12, z turned with G 23): one frame, shown at any time,
    read again when geo.dat or control.txt changes. Coloured by ``elevation`` (z) or
    ``depth`` (-z); :meth:`facts` gives their number and spacing."""

    def __init__(self, source: Path, case_dir: Path) -> None:
        self.source = source
        self._mesh: SurfaceMesh | None = None
        self._stamp: tuple | None = None
        self._facts: dict[str, str] | None = None
        super().__init__("geodat", "DIVEMesh", "geodat", [Frame(0, source, [source])], case_dir)

    def _describe(self, first: Frame) -> tuple[str, dict[str, int]]:
        return "Points", {"elevation": 1, "depth": 1}

    @property
    def label(self) -> str:
        return "geo.dat points"

    def default_variable(self) -> str:
        return "elevation"

    def _files_stamp(self) -> tuple:
        stamp = []
        for path in (self.source, self.folder / "control.txt"):
            try:
                info = path.stat()
                stamp.append((info.st_mtime_ns, info.st_size))
            except OSError:
                stamp.append(None)
        return tuple(stamp)

    def read(self, index: int = 0, variables: list[str] | None = None) -> SurfaceMesh:
        stamp = self._files_stamp()
        if self._mesh is None or stamp != self._stamp:
            from lagoonviz.core.data.controlfile import read_commands
            from lagoonviz.core.data.setup import read_geo

            points = read_geo(self.source, read_commands(self.folder / "control.txt"))
            points = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 3)
            z = np.ascontiguousarray(points[:, 2])
            normals = np.zeros_like(points)
            normals[:, 2] = 1.0
            self._mesh = SurfaceMesh(
                points,
                np.zeros((0, 3), np.uint32),
                {"elevation": z, "depth": -z},
                normals=normals,
            )
            self._stamp = stamp
            self._facts = None
        return self._mesh

    def facts(self) -> dict[str, str]:
        """Number of points, their spacing, extent and heights, as text."""
        mesh = self.read()
        if self._facts is None:
            from lagoonviz.core.data.setup import geo_spacing

            points = mesh.points.astype(np.float64)
            facts = {"Points": f"{len(points):,}"}
            if len(points):
                spacing = geo_spacing(points)
                if isinstance(spacing, tuple):
                    dx, dy = spacing
                    facts["Spacing"] = (
                        f"{dx:.4g} m (a regular grid)"
                        if abs(dx - dy) <= 1e-6 * max(dx, dy)
                        else f"{dx:.4g} × {dy:.4g} m (a regular grid)"
                    )
                elif spacing is not None:
                    facts["Spacing"] = f"{spacing:.4g} m (median to the nearest point)"
                low, high = points.min(axis=0), points.max(axis=0)
                facts["x"] = f"{low[0]:.6g} – {high[0]:.6g} m"
                facts["y"] = f"{low[1]:.6g} – {high[1]:.6g} m"
                facts["z"] = f"{low[2]:.6g} – {high[2]:.6g} m"
            self._facts = facts
        return self._facts

    def written_span(self) -> tuple[float, float]:
        try:
            written = self.source.stat().st_mtime
        except OSError:
            written = 0.0
        return written, written


def _stamp(path: Path) -> tuple[int, int] | None:
    """When a file was written, and its size (None: not there)."""
    try:
        info = path.stat()
    except OSError:
        return None
    return info.st_mtime_ns, info.st_size


def _without_vrans_file(chosen: dict) -> dict:
    """Without NHFLOW's file of its porous body (REEF3D_NHFLOW_VRANS_VTP) when the
    porous structures of ctrl.txt are shown: the same body, with its layers."""
    structure = chosen.get("structure")
    if "porous" not in chosen or structure is None or not structure.frames:
        return chosen
    pieces = structure.frames[0].pieces
    if pieces and "VRANS_VTP" in Path(pieces[0]).parent.name:
        chosen = {role: d for role, d in chosen.items() if role != "structure"}
    return chosen


def solid_datasets(case_dir: Path, stores: list[Path] | None = None) -> list[Dataset]:
    """DIVEMesh's solids and bed of a case folder, and its geo.dat, when it has any:
    the solids a store of the run holds (SPEC 12: the run's own, wherever the store is
    copied to; of ctrl.txt's solver first), else the case folder's own
    (:func:`~lagoonviz.core.data.divemesh.find_solids`), not what another case's
    DIVEMesh run left in the folder."""
    from lagoonviz.core.data.divemesh import find_solids, left_over
    from lagoonviz.core.data.divemesh_grid import TOPO
    from lagoonviz.core.data.forcing import find_forcing
    from lagoonviz.core.data.porous import find_porous

    found: list[Dataset] = []
    source = _stored_solids(stores or [], read_ctrl_solver(case_dir), case_dir)
    source = source or find_solids(case_dir)
    if source is not None:
        found.append(SolidDataset(source, case_dir))
    forcing = find_forcing(case_dir)
    if forcing is None and not (Path(case_dir) / "ctrl.txt").is_file():
        forcing = _stored_forcing(stores or [])  # a store copied elsewhere (SPEC 12)
    if forcing is not None:
        found.append(ForcingDataset(forcing, case_dir))
    porous = find_porous(case_dir)
    if porous is not None:
        found.append(PorousDataset(porous, case_dir))
    for kind in (RocksDataset, BoatsDataset, MarinaDataset):
        shown = case_dir / kind.FILE
        if shown.is_file():
            found.append(kind(shown, case_dir))
    topo = case_dir / TOPO
    if topo.is_file() and not left_over(topo, case_dir):
        found.append(TopoDataset(topo, case_dir))
    if (case_dir / "geo.dat").is_file():
        found.append(GeoDatDataset(case_dir / "geo.dat", case_dir))
    return found


def _stored_forcing(stores: list[Path]) -> Path | None:
    """The NHFLOW store that holds direct forcing solids (SPEC 12, group "forcing");
    None if none does."""
    from lagoon_format.store import Store, StoreError

    for store in sorted(stores, key=lambda s: _store_solver(s) != "NHFLOW"):
        try:
            if Store(store).forcing_solids() is not None:
                return Path(store)
        except (OSError, ValueError, KeyError, StoreError):
            continue
    return None


def _stored_solids(
    stores: list[Path], solver: str | None, case_dir: Path | None = None
) -> Path | None:
    """The store that holds solids (SPEC 12), of ``solver`` first; None if none does.

    Solids a store took from a ``REEF3D_Solid.vtp`` another case left in the folder
    (REEF3D before it checked control.txt) are passed over: when the case's
    control.txt, unchanged since the run began, has no solid commands."""
    from lagoon_format.store import Store, StoreError

    ordered = sorted(stores, key=lambda s: _store_solver(s) != (solver or "").upper())
    for store in ordered:
        try:
            if Store(store).solids() is None:
                continue
        except (OSError, ValueError, KeyError, StoreError):
            continue
        if case_dir is not None and _no_solids_set_up(Path(store), Path(case_dir)):
            log.info("%s: its solids not shown, control.txt has none", store)
            continue
        return store
    return None


def _no_solids_set_up(store: Path, case_dir: Path) -> bool:
    """True if the case's control.txt has no solid commands and was written before
    the store's solids (the run's control.txt, not one edited since)."""
    from lagoonviz.core.data.divemesh import read_commands

    control = case_dir / "control.txt"
    try:
        if control.stat().st_mtime > (store / "solids").stat().st_mtime:
            return False
        return not read_commands(control)[1]
    except (OSError, ValueError):
        return False


def run_domains(case_dir: Path, run_ids) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The domains (lower, upper corner) the run log gives for these runs, by run."""
    run_ids = {r for r in run_ids if r}
    if not run_ids:
        return {}
    try:
        log_ = run_log(case_dir)
    except (OSError, ValueError):
        return {}
    found = {}
    for run in log_.runs if log_ is not None else []:
        domain = run.record.get("domain") if run.id in run_ids else None
        try:
            low = np.asarray(domain["min"], np.float64)[:3]
            high = np.asarray(domain["max"], np.float64)[:3]
        except (TypeError, KeyError, ValueError, IndexError):
            continue
        if low.shape == high.shape == (3,):
            found[run.id] = (low, high)
    return found


# ----------------------------------------------------------------- discovery
def _frames_by_piece(folder: Path) -> dict[str, list[Frame]]:
    """Series named ``<stem>-<piece>-<step>`` (bodies, mooring lines) or unnumbered.

    Each output step becomes one frame whose pieces are the bodies or lines; a file
    without numbers (a fixed structure) is one frame at step 0.
    """
    steps: dict[str, dict[int, dict[int, Path]]] = {}
    # DEM output numbers its files; structure files may number structures instead
    numbered = folder.name.endswith(_NUMBERED_FOLDERS)
    # nets: the bars' .vtk files (a sheet net's .stl and Lagrange points are not read)
    suffixes = (".vtk",) if folder.name.endswith("_6DOF_Net") else _SUFFIXES
    for path in folder.iterdir():
        if path.suffix not in suffixes or path.name.startswith("."):
            continue
        match = _PIECE_STEP.match(path.stem)
        serial = _SERIAL_STEP.match(path.stem) if numbered else None
        if match:
            stem, piece, step = (
                match.group("stem"),
                int(match.group("piece")),
                int(match.group("step")),
            )
        elif serial:  # one file per output: REEF3D-DEM-000012
            stem, piece, step = serial.group("stem"), 0, int(serial.group("step"))
        else:
            stem, piece, step = path.stem, 0, 0
        steps.setdefault(stem, {}).setdefault(step, {})[piece] = path
    series = {}
    for stem, by_step in steps.items():
        series[stem] = [
            Frame(step, pieces[min(pieces)], [pieces[k] for k in sorted(pieces)])
            for step, pieces in sorted(by_step.items())
        ]
    return series


def _frames_in(folder: Path) -> dict[str, list[Frame]]:
    """Group the files of a folder into series of frames, keyed by file stem."""
    objects = _OBJECT_FOLDER.match(folder.name)
    if objects and objects.group("what") not in _PARALLEL_OBJECTS:
        return _frames_by_piece(folder)
    parallel: dict[str, dict[int, Path]] = {}
    serial: dict[str, dict[int, Path]] = {}
    # by name, a path only for the files kept: nearly all files of a run on many
    # processes are its pieces (a long run: hundreds of thousands), and a path made
    # for each took most of the time a case took to open (and to open again at
    # every new output of a run being followed)
    with os.scandir(folder) as entries:
        names_in = [entry.name for entry in entries]
    for name in names_in:
        file_stem, dot, extension = name.rpartition(".")
        suffix = dot + extension
        if not file_stem or suffix not in _SUFFIXES or name.startswith("."):
            continue
        is_parallel = suffix in (".pvtu", ".pvtp")
        stem, step, rank = split_stem(file_stem)
        if step is None or (rank is not None and not is_parallel):
            continue
        (parallel if is_parallel else serial).setdefault(stem, {})[step] = folder / name
    series: dict[str, list[Frame]] = {}
    for stem, steps in parallel.items():
        frames = []
        old = ""
        for step in sorted(steps):
            path = steps[step]
            header = read_parallel_header(path) if not frames else None
            if header is not None:
                pieces = header.pieces
                names = [p.name for p in pieces]
                old = f"-{step:0{_width(path)}d}-"
            else:
                # pieces follow the same naming in every frame: avoid parsing each file
                new = f"-{step:0{_width(path)}d}-"
                pieces = [folder / n.replace(old, new, 1) for n in names]
            frames.append(Frame(step, path, pieces))
        # a .pvtp/.pvtu whose pieces are gone (an earlier run's index file, its pieces
        # written again and removed by a run with P 18 1): not an output
        frames = [f for f in frames if f.pieces and f.pieces[0].is_file()]
        if frames:
            series[stem] = frames
    for stem, steps in serial.items():
        if stem not in series:
            series[stem] = [Frame(s, steps[s], [steps[s]]) for s in sorted(steps)]
    return series


def _width(path: Path) -> int:
    match = re.search(r"-(\d+)(?:-\d+)?$", path.stem)
    return len(match.group(1)) if match else 8


_OWNERS: dict[Path, tuple[tuple, dict]] = {}
#: the run logs read, by case folder: (their files' names, sizes and times, the log)
_LOGS: dict[Path, tuple[tuple, RunLog | None]] = {}


def _log_stamp(case_dir: Path) -> tuple:
    """The run log files of a case folder with their sizes and times: a new run or a
    longer log changes it."""
    logs = sorted((case_dir / "REEF3D_Case").glob("REEF3D_*_run.jsonl")) + sorted(
        case_dir.glob("REEF3D_*_run.jsonl")
    )
    stamps = []
    for p in logs:
        try:
            info = p.stat()
        except OSError:
            continue
        stamps.append((p.name, info.st_mtime, info.st_size))
    return tuple(stamps)


def _owners(case_dir: Path) -> dict[Path, tuple[Run, Output]]:
    """Which run wrote each file, and at which time, from the case's run log
    (REEF3D_Case/REEF3D_*_run.jsonl); empty without one. Read once per change."""
    case_dir = case_dir.resolve()
    stamp = _log_stamp(case_dir)
    cached = _OWNERS.get(case_dir)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    found: dict[Path, tuple[Run, Output]] = {}
    log = run_log(case_dir) if stamp else None
    if log is not None:
        # the case folder is resolved: its files' paths need not be (12000 of them took
        # seconds, each time a running simulation's log grew)
        for path, (run, output, _stream) in log.owners().items():
            found[Path(os.path.normpath(case_dir / path))] = (run, output)
    _OWNERS[case_dir] = (stamp, found)
    return found


def run_log(case_dir: Path) -> RunLog | None:
    """The run log of a case folder, if REEF3D wrote one: read once per change of its
    files (a long run's log is megabytes, and opening a case asked for it several
    times). Not to be changed by the caller."""
    case_dir = case_dir.resolve()
    stamp = _log_stamp(case_dir)
    cached = _LOGS.get(case_dir)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    log = read_case(case_dir)
    if len(_LOGS) > 32:
        _LOGS.clear()
    _LOGS[case_dir] = (stamp, log)
    return log


def _split(frames: list[Frame], owners: dict) -> list[tuple[list[Frame], Run | None, list]]:
    """Frames grouped by the run that wrote them, the latest run first, each with the
    simulation times of its frames. Uses the run log; frames it does not know are
    split by modification times, as before."""
    if owners:
        by_run: dict[str, tuple[Run, list[Frame], list[float]]] = {}
        unknown: list[Frame] = []
        folders: dict[Path, Path] = {}  # each folder resolved once, not each frame
        for frame in frames:
            parent = frame.path.parent
            folder = folders.get(parent)
            if folder is None:
                folder = folders[parent] = parent.resolve()
            owner = owners.get(folder / frame.path.name)
            if owner is None:
                unknown.append(frame)
                continue
            run, output = owner
            entry = by_run.setdefault(run.id, (run, [], []))
            entry[1].append(frame)
            entry[2].append(output.time)
        if by_run:
            groups = sorted(by_run.values(), key=lambda e: e[0].started, reverse=True)
            result = [(f, run, times) for run, f, times in groups]
            result += [(run, None, []) for run in split_runs(unknown)] if unknown else []
            return result
    return [(run, None, []) for run in split_runs(frames)]


def _lines_mesh(lines: list[np.ndarray], grid) -> SurfaceMesh:
    """Polylines as one mesh of segments, with every field of ``grid`` sampled."""
    if not lines:
        empty = np.zeros((0, 3), np.float32)
        return SurfaceMesh(
            empty, np.zeros((0, 3), np.uint32), {}, segments=np.zeros((0, 2), np.uint32)
        )
    points = np.concatenate(lines)
    starts = np.cumsum([0] + [len(line) for line in lines[:-1]])
    segments = np.concatenate(
        [
            np.stack([s + np.arange(len(line) - 1), s + np.arange(1, len(line))], axis=1)
            for s, line in zip(starts, lines, strict=True)
        ]
    )
    data = {name: grid.sample(name, points)[0].astype(np.float32) for name in grid.fields}
    return SurfaceMesh(
        points.astype(np.float32),
        np.zeros((0, 3), np.uint32),
        data,
        segments=segments.astype(np.uint32),
    )


def _cut_piece(cut: tuple, variable: str, value: float, grid_lines: bool) -> SurfaceMesh:
    """The iso-surface where ``variable`` is ``value`` in one piece (``cut``: the
    piece and its cells, :meth:`Dataset._iso_piece`), facing the rising field."""
    piece, connectivity, offsets, types = cut
    field = scalar_values(piece.point_data, variable)
    if field is None:
        raise ValueError("an iso-surface needs a variable")
    distance = field.astype(np.float64) - value
    plan = plan_level(distance, connectivity, offsets, types, True)
    plan = orient_by_field(plan, piece.points, field)
    if grid_lines:
        plan = with_grid_lines(plan, distance, connectivity, offsets, types)
    return plan.apply(piece.points, piece.point_data)


def _empty_surface() -> SurfaceMesh:
    return SurfaceMesh(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32), {})


#: arrays of the free surface that stay its own (where it is, which grid), not the water's
OWN_ARRAYS = ("phi", "elevation", "level", "covered")


def water_side_values(
    surface: SurfaceMesh, below: SurfaceMesh, deeper: SurfaceMesh | None, depth: float
) -> SurfaceMesh:
    """``surface`` (phi at 0) with the values of the water under it, taken at phi =
    ``depth`` (``below``) and 2 ``depth`` (``deeper``). The points of each layer are
    lifted against their normals (an iso-surface faces the rising phi, into the water)
    onto the free surface, and each point of ``surface`` gets the inverse distance
    weighted values of the four nearest lifted points of each layer.

    The pressure is extrapolated linearly up to phi = 0 (2 p(depth) - p(2 depth)): the
    hydrostatic pressure of the layer taken out. The velocity and the other variables
    are those at ``depth``, not extrapolated: in a thin, fast layer (a spillway's
    chute, a jet) 2 ``depth`` lies near the bed or across the layer, where the flow is
    another, and 2 v(depth) - v(2 depth) doubled the velocity. Points without the
    layers they need within twice ``depth`` keep their own values (``deeper`` None: the
    pressure its own)."""
    first, close = _lifted_values(surface, below, depth, 2.0 * depth)
    second, close_too = {}, close
    if deeper is not None:
        second, close_too = _lifted_values(surface, deeper, 2.0 * depth, 2.0 * depth)
    data = dict(surface.point_data)
    for name, value in first.items():
        if name in OWN_ARRAYS or name not in data:
            continue
        if _is_pressure(name):
            if name not in second:
                continue
            guess, near = 2.0 * value - second[name], close & close_too
        else:
            guess, near = value, close
        own = np.array(data[name], copy=True)
        own[near] = guess[near].astype(own.dtype, copy=False)
        data[name] = own
    return replace(surface, point_data=data)


def _by_level(cuts: list[tuple]) -> dict[int, list[tuple]]:
    """The pieces an iso-surface is cut from by their grid level (their ``level``
    array; without it, or a volume's own pieces: 0)."""
    groups: dict[int, list[tuple]] = {}
    for cut in cuts:
        levels = cut[0].point_data.get("level")
        level = 0
        if levels is not None and len(levels):
            top = float(np.nanmax(levels))
            level = int(round(top)) if np.isfinite(top) else 0
        groups.setdefault(level, []).append(cut)
    return groups


def _group_height(cuts: list[tuple], level: float) -> float:
    """The cell height of a grid level's pieces: a refined block's (even), the
    volume's own at ``level`` (the free surface's middle height; the tallest)."""
    heights = []
    for cut in cuts:
        points = cut[0].points
        if getattr(cut[0], "block", False):
            z = np.unique(np.round(points[:, 2].astype(np.float64), 7))
            heights.append(float(np.min(np.diff(z))) if len(z) > 1 else 0.0)
        else:
            heights.append(_cell_height(points, level))
    return max(heights, default=0.0)


def _is_pressure(name: str) -> bool:
    """A pressure (hydrostatic in the water: extrapolated up to the surface)."""
    return "pressure" in name.lower()


def _lifted_values(surface: SurfaceMesh, layer: SurfaceMesh, lift: float, reach: float):
    """The values of ``layer`` at the points of ``surface``, ``layer`` lifted by
    ``lift`` against its normals; and where a lifted point lies within ``reach``."""
    from scipy.spatial import cKDTree

    layer.with_normals()
    lifted = layer.points.astype(np.float64) - lift * layer.normals.astype(np.float64)
    k = min(4, len(lifted))
    # on every core (the nearest points of a large free surface: a third of its time)
    distance, index = cKDTree(lifted).query(surface.points.astype(np.float64), k=k, workers=-1)
    if k == 1:
        distance, index = distance[:, None], index[:, None]
    weight = 1.0 / np.maximum(distance, 1e-6 * reach)
    weight /= weight.sum(axis=1, keepdims=True)
    mixed = {
        name: np.einsum("nk,nk...->n...", weight, np.asarray(values, np.float64)[index])
        for name, values in layer.point_data.items()
        if name not in OWN_ARRAYS
    }
    return mixed, distance[:, 0] <= reach


def _cell_height(points: np.ndarray, level: float) -> float:
    """The height of a grid's cells at ``level`` (0: the grid does not reach it)."""
    heights = np.unique(np.round(points[:, 2].astype(np.float64), 7))
    above = int(np.searchsorted(heights, level))
    if above <= 0 or above >= len(heights):
        return 0.0
    return float(heights[above] - heights[above - 1])


_CTRL: dict[Path, dict[str, list[str]]] = {}


def _ctrl(folder: Path) -> dict[str, list[str]]:
    """The commands of the case's ctrl.txt (in ``folder`` or up to two folders above,
    as a store's output groups lie in it): "F 45" -> its first line's values."""
    folder = Path(folder)
    if folder not in _CTRL:
        found: dict[str, list[str]] = {}
        for where in (folder, *list(folder.parents)[:2]):
            ctrl = where / "ctrl.txt"
            if ctrl.is_file():
                try:
                    for line in ctrl.read_text(errors="replace").splitlines():
                        words = line.split()
                        if len(words) > 2 and words[0].isalpha() and words[1].isdigit():
                            found.setdefault(f"{words[0]} {words[1]}", words[2:])
                except OSError:
                    pass
                break
        _CTRL[folder] = found
    return _CTRL[folder]


def plic_case(folder: Path) -> bool:
    """A CFD run with VOF-PLIC (F 80 4 in its ctrl.txt): a sharp interface, no level
    set band."""
    words = _ctrl(folder).get("F 80")
    try:
        return bool(words) and int(float(words[0])) == 4
    except ValueError:
        return False


def _interface_cells(folder: Path) -> float:
    """The interface band in cells: F 45 of the case's ctrl.txt, default 2.1; a
    VOF-PLIC run (F 80 4): half a cell, its density is not smoothed over a band."""
    if plic_case(folder):
        return 0.5
    words = _ctrl(folder).get("F 45")
    try:
        return float(words[0]) if words else 2.1
    except ValueError:
        return 2.1


def plic_marker_phi(dataset) -> bool:
    """A VOF-PLIC run (F 80 4) whose phi is REEF3D's phase marker (+1 water, -1 air,
    (vof - 0.5) dz in the interface cells), as REEF3D wrote it before it printed the
    distance to the PLIC planes: phi = 0 of the marker lies at the cell centres (flat
    terraces); the free surface of such a run is drawn at VOF = 0.5. Known from a
    sample of phi: the marker is exactly 1 or -1 almost everywhere (at least 60 % of
    the values: a level set nowhere)."""
    components = getattr(dataset, "components", {}) or {}
    if "phi" not in components or "VOF" not in components:
        return False
    if not plic_case(dataset.folder):
        return False
    try:
        values = dataset.sample_values(0, "phi")
    except (OSError, ValueError, KeyError, IndexError) as error:
        log.debug("%s: phi not sampled (%s)", dataset.folder, error)
        return False
    if values is None:
        return False
    values = np.asarray(values, np.float64).ravel()
    values = values[np.isfinite(values)]
    return values.size > 0 and float(np.mean(np.abs(values) == 1.0)) >= 0.6


def _joined(parts: list[SurfaceMesh]) -> SurfaceMesh:
    """The surfaces cut from each MPI piece as one mesh."""
    points = np.concatenate([p.points for p in parts])
    shift = np.cumsum([0] + [p.points.shape[0] for p in parts[:-1]])
    triangles = np.concatenate(
        [p.triangles.astype(np.int64) + s for p, s in zip(parts, shift, strict=True)]
    )
    names = set.intersection(*(set(p.point_data) for p in parts)) if parts else set()
    data = {name: np.concatenate([p.point_data[name] for p in parts]) for name in names}
    outlines = None
    if parts and all(p.outlines is not None for p in parts):  # a slice's grid lines
        outlines = np.concatenate(
            [p.outlines.astype(np.int64) + s for p, s in zip(parts, shift, strict=True)]
        ).astype(np.uint32)
    normals = None
    if parts and all(p.normals is not None for p in parts):  # known: not made again
        normals = np.concatenate([p.normals for p in parts]).astype(np.float32, copy=False)
    mesh = SurfaceMesh(
        points,
        np.ascontiguousarray(triangles, dtype=np.uint32),
        data,
        outlines=outlines,
        normals=normals,
    )
    return mesh.with_normals()


def _dataset_from_folder(folder: Path) -> list[Dataset]:
    match = _FOLDER.match(folder.name)
    objects = _OBJECT_FOLDER.match(folder.name)
    owners = _owners(folder.parent) if folder.parent.exists() else {}
    datasets = []
    for stem, frames in _frames_in(folder).items():
        if objects:
            # DEM and rod tree output belong to whichever solver they are coupled to
            solver = objects.group("solver") or (
                "DEM" if objects.group("what") == "DEM_VTP" else "REEF3D"
            )
            role = _OBJECT_ROLES[objects.group("what")]
            key = f"{solver.lower()}_{role}"
            datasets += _datasets_by_run(key, solver, role, frames, folder, owners)
            continue
        # REEF3D-NHFLOW-FSF -> solver NHFLOW, tag FSF
        parts = stem.split("-")
        solver = parts[1] if len(parts) > 1 and parts[0] == "REEF3D" else "REEF3D"
        tag = "_".join(parts[2:]) or None
        what = "VTU" if frames[0].path.suffix in (".pvtu", ".vtu") else "VTP"
        if match:
            solver = match.group("solver")
            tag = match.group("tag") or tag
            what = "VTU" if match.group("what") == "VTU" else "VTP"
        kind = "UnstructuredGrid" if what == "VTU" else "PolyData"
        # SEASTATE's maps (REEF3D_SEASTATE_VTP, no tag): the sea state, not a surface
        role = "seastate" if solver == "SEASTATE" and what == "VTP" else _role(what, tag, kind)
        key = f"{solver.lower()}_{role}"
        datasets += _datasets_by_run(key, solver, role, frames, folder, owners)
    if objects and objects.group("what") == "CPM_Particle":  # the CPM bed (Q 58)
        from lagoonviz.core.data.cpm import bed_datasets

        datasets += bed_datasets(folder)
    return datasets


def _datasets_by_run(key, solver, role, frames, folder, owners) -> list[Dataset]:
    datasets = []
    for number, (run_frames, run, times) in enumerate(_split(frames, owners)):
        dataset = Dataset(
            key if number == 0 else f"{key}_earlier{number}", solver, role, run_frames, folder
        )
        dataset.earlier_run = number > 0
        if run is not None:
            dataset.run_id = run.id
            dataset.run_started = run.started
            order = np.argsort(times, kind="stable")
            if np.any(np.diff(np.asarray(times)) < 0):  # keep frames in time order
                dataset.frames = [run_frames[i] for i in order]
            dataset.times = np.asarray(times, dtype=np.float64)[order]
        elif role in OWN_TIME_ROLES:
            _times_from_files(dataset)
            if dataset.times is None and role == "membrane":
                _times_from_pvd(dataset, folder)
        datasets.append(dataset)
    return datasets


def _with_refinement(datasets: list[Dataset], solver: str, blocks, folder: Path) -> list[Dataset]:
    """The volume of a CFD run with its refined blocks (from its AMR folder or its
    store: the volume of the same solver written last stands in for itself), and the
    blocks' outlines as a dataset of their own."""
    from lagoonviz.core.data.amr3d import AmrBlocks, RefinedVolume

    if not blocks.steps:
        return datasets
    volumes = [d for d in datasets if d.role == "volume" and d.solver == solver]
    out = list(datasets)
    base = None
    if volumes:
        base = max(volumes, key=lambda d: d.written_span()[1])
        out[out.index(base)] = RefinedVolume(base, blocks)
    try:
        outlines = AmrBlocks(f"{solver.lower()}_amr_blocks", solver, blocks, folder)
    except ValueError:  # no output has a block
        return out
    if base is not None:
        outlines.run_id, outlines.run_started = base.run_id, base.run_started
        outlines.times = _times_by_step(base, outlines)
    own = getattr(blocks, "times", None)  # a store's blocks: their own times
    if own and all(step in own for step in outlines.steps):
        # (the volume is written after the blocks: its times lag one output behind)
        outlines.times = np.asarray([own[step] for step in outlines.steps], np.float64)
    out.append(outlines)
    return out


def _times_by_step(base: Dataset, other: Dataset) -> np.ndarray | None:
    """The simulation times of another dataset's frames from a dataset with the same
    output numbers (None if unknown)."""
    if base.own_times is None:
        return None
    by_step = dict(zip(base.steps, base.own_times, strict=False))
    times = [by_step.get(step) for step in other.steps]
    return None if any(t is None for t in times) else np.asarray(times, np.float64)


def _times_from_files(dataset: Dataset) -> None:
    """Simulation times from the files' TimeValue field data, for outputs written at
    their own interval (DEM: E 15), which output numbers cannot place on the timeline.
    Left unset unless every frame has one."""
    times = [
        read_time_value(frame.pieces[0] if frame.pieces else frame.path) for frame in dataset.frames
    ]
    if not times or any(t is None for t in times):
        return
    order = np.argsort(times, kind="stable")
    dataset.frames = [dataset.frames[i] for i in order]
    dataset.times = np.asarray(times, dtype=np.float64)[order]


_PVD_ENTRY = re.compile(r'timestep="(?P<time>[^"]+)"[^>]*file="(?P<file>[^"]+)"')


def _times_from_pvd(dataset: Dataset, folder: Path) -> None:
    """Simulation times from the .pvd collections beside the files (membranes, which
    write their files at their own interval and say when in REEF3D-NHFLOW-Membrane-
    <membrane>.pvd), for files without a TimeValue. Left unset unless every frame
    has one."""
    times: dict[str, float] = {}
    for pvd in sorted(Path(folder).glob("*.pvd")):
        try:
            text = pvd.read_text(errors="replace")
        except OSError:
            continue
        for match in _PVD_ENTRY.finditer(text):
            try:
                times[Path(match.group("file")).name] = float(match.group("time"))
            except ValueError:
                continue
    found = [
        times.get(frame.pieces[0].name if frame.pieces else frame.path.name)
        for frame in dataset.frames
    ]
    if not found or any(t is None for t in found):
        return
    order = np.argsort(found, kind="stable")
    dataset.frames = [dataset.frames[i] for i in order]
    dataset.times = np.asarray(found, dtype=np.float64)[order]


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


def split_runs(frames: list[Frame], tolerance: float = 1.0) -> list[list[Frame]]:
    """Split a series into the runs that wrote it, the latest run first.

    A run writes its outputs in order, so their modification times increase with
    the output number. REEF3D started again in the same folder overwrites outputs
    from the beginning; the outputs it did not reach are older than the ones before
    them. Each such drop in time starts the leftovers of an earlier run.
    """
    if len(frames) < 2:
        return [frames]
    times = []
    for frame in frames:
        try:
            times.append(frame.path.stat().st_mtime)
        except OSError:
            times.append(0.0)
    runs: list[list[Frame]] = [[frames[0]]]
    run_times = [[times[0]]]
    for frame, written, before in zip(frames[1:], times[1:], times[:-1], strict=True):
        if written < before - tolerance:
            runs.append([])
            run_times.append([])
        runs[-1].append(frame)
        run_times[-1].append(written)
    order = sorted(range(len(runs)), key=lambda i: max(run_times[i]), reverse=True)
    return [runs[i] for i in order]


#: ctrl.txt's A 10: the solver it sets up
CTRL_SOLVERS = {2: "SFLOW", 3: "FNPF", 5: "NHFLOW", 6: "CFD"}


def read_ctrl_solver(case_dir: Path) -> str:
    """The solver ``ctrl.txt`` sets up (``A 10``; REEF3D's default: CFD), "" without
    the file."""
    ctrl = Path(case_dir) / "ctrl.txt"
    if not ctrl.is_file():
        return ""
    found = "CFD"
    try:
        for line in ctrl.read_text(errors="replace").splitlines():
            fields = line.split("//")[0].split()
            if len(fields) >= 3 and fields[:2] == ["A", "10"]:
                found = CTRL_SOLVERS.get(int(float(fields[2])), "")
    except (OSError, ValueError):
        return ""
    return found


def read_print_interval(case_dir: Path, ctrl: Path | None = None) -> float | None:
    """Time between outputs from ``ctrl.txt`` (``P 30 dt``), if the run used it;
    ``ctrl``: another control file (the copy a run was started with)."""
    ctrl = case_dir / "ctrl.txt" if ctrl is None else ctrl
    if not ctrl.is_file():
        return None
    try:
        for line in ctrl.read_text(errors="replace").splitlines():
            fields = line.split()
            if len(fields) >= 3 and fields[0] == "P" and fields[1] == "30":
                value = float(fields[2])
                return value if value > 0 else None
    except (OSError, ValueError):
        return None
    return None


def _prefer_stores(datasets: list[Dataset], stored: list[Dataset]) -> list[Dataset]:
    """A LAGOON store's output replaces the VTK output it was converted from, unless
    the VTK output has outputs the store does not have yet (a run still going on,
    not converted again): then the VTK output is shown and the store is left out."""
    if not stored:
        return datasets
    kept = list(datasets)
    for store in stored:
        recorded = getattr(store, "recorded", None)
        # not the output of another run: REEF3D's store of the run going on next to
        # the files of the run before keeps both
        ours = [
            d
            for d in datasets
            if not d.earlier_run and (not d.run_id or not store.run_id or d.run_id == store.run_id)
        ]
        if recorded:  # the store says which output it was converted from
            same = [d for d in ours if d.key == recorded]
        else:
            same = [d for d in ours if d.role == store.role and d.solver == store.solver]
        if any(d.last_step > store.last_step for d in same):
            where = getattr(getattr(store, "store", None), "path", store.folder.parent)
            log.info("%s: the VTK output is newer than %s", store.key, Path(where).name)
            continue
        kept = [d for d in kept if d not in same]
        kept.append(store)
    return kept


def _current_in_stores(stored: list[Dataset], stores: list[Path], case_dir: Path) -> list[Dataset]:
    """The outputs of a store that are its latest run's, by the run log's streams.

    A store holds one run, but REEF3D before 2026-10-15 started SFLOW's store (no
    volume output) on top of the earlier one: the new run wrote its free surface and
    bed over the old ones and left the rest, e.g. the AMR surface of the run before,
    and the root's run id. An output the run log has from an earlier run into the
    store, but not from the latest, is left out; the others get the latest run's id.
    Without a run log, or with one that does not name the groups: as stored."""
    if not stored or not stores:
        return stored
    try:
        history = run_log(case_dir)
    except (OSError, ValueError):
        return stored
    if history is None or not history.runs:
        return stored
    kept = list(stored)
    for store in stores:
        writers = []  # (run, groups it wrote into this store)
        for run in history.runs:
            groups = {
                str(stream.get("group", ""))
                for stream in run.streams.values()
                if isinstance(stream, dict)
                and Path(str(stream.get("folder", ""))).name == store.name
                and stream.get("group")
            }
            if groups:
                writers.append((run, groups))
        if not writers:
            continue
        latest, current = max(writers, key=lambda w: w[0].started)
        earlier = set().union(*(g for r, g in writers if r is not latest))
        for dataset in stored:
            try:
                group = Path(dataset.folder).resolve().relative_to(store.resolve()).as_posix()
            except ValueError:
                continue  # another store's
            if group in current:
                dataset.run_id = latest.id
                dataset.run_started = latest.started
            elif group in earlier:
                log.info("%s/%s: left by an earlier run, not shown", store.name, group)
                kept.remove(dataset)
    return kept


def _store_solver(path: Path) -> str:
    """The solver a LAGOON store says it holds (upper case), or "" if it cannot say."""
    from lagoon_format.store import Store

    try:
        return str(Store(path).solver or "").upper()
    except (OSError, ValueError, KeyError):
        return ""


def open_case(path: str | Path, stores: bool = True) -> Case:
    """Open a REEF3D case folder, one output folder, one output file or a LAGOON
    store; REEF3D_Case (the run log and control files) opens its case.
    ``stores=False`` leaves LAGOON stores in the case folder out (the converter reads
    the VTK output). ``ssh://user@host/folder``: a case that stays on another computer
    (:mod:`lagoonviz.core.remote`)."""
    from lagoon_format.store import is_store

    from lagoonviz.core.remote import is_remote

    if is_remote(path):
        from lagoonviz.core.remote.case import open_remote

        return open_remote(path)

    from lagoonviz.core.data.amr import AMR_FOLDER, amr_beds, amr_datasets
    from lagoonviz.core.data.amr3d import FolderBlocks, amr_outputs, is_volume_amr
    from lagoonviz.core.data.lagoon import (
        find_stores,
        store_blocks,
        store_datasets,
        stored_series,
        volume_tops,
    )

    path = Path(path).expanduser()
    if path.is_dir() and path.name == RUN_FOLDER:
        path = path.parent  # REEF3D's own folder (run log, control files): the whole case
    if path.is_file() and path.suffix == ".vtm" and AMR_FOLDER.match(path.parent.name):
        path = path.parent  # an AMR index: its folder (all outputs)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")
    if path.is_dir() and path.suffix == ".lagoon" and not (path / "zarr.json").is_file():
        # a store folder REEF3D made but has not written into (yet)
        raise ValueError(
            f"{path.name} is an empty LAGOON store: nothing has been written into it. "
            f"REEF3D fills it while a run with P 18 goes on; open the case folder "
            f"({path.parent}) to see its other output."
        )
    datasets: list[Dataset] = []
    stored: list[Dataset] = []
    refined: list[tuple] = []  # CFD's refined blocks of its volume: (solver, blocks, folder)
    store_paths: list[Path] = []
    skipped: list[str] = []  # outputs of the case folder that do not read, and why
    alone = ""  # a store opened on its own: its solver
    if path.is_dir() and (path in find_stores(path.parent) or is_store(path)):
        # a LAGOON store, also one kept from an earlier run (``*.lagoon-earlier``)
        case_dir = path.parent
        stored = store_datasets(path)
        store_paths = [path]
        alone = _store_solver(path)
    elif path.is_file() and path.suffix == ".dat":
        # a gauge or force table: its case is the folder above REEF3D_*
        case_dir = path.parent.parent if path.parent.name.startswith("REEF3D_") else path.parent
    elif path.is_file():
        if path.suffix not in _SUFFIXES:
            raise ValueError(f"{path.name}: not a VTU/VTP file")
        folder = path.parent
        stem = split_name(path)[0]
        found = [d for d in _dataset_from_folder(folder) if d.frames[0].path.name.startswith(stem)]
        datasets = found
        case_dir = folder.parent if _FOLDER.match(folder.name) else folder
    elif AMR_FOLDER.match(path.name):
        datasets = amr_datasets(path)
        case_dir = path.parent
    elif _FOLDER.match(path.name) or _OBJECT_FOLDER.match(path.name):
        datasets = _dataset_from_folder(path)
        case_dir = path.parent
    elif path.name.startswith("REEF3D_"):  # e.g. REEF3D_NHFLOW_6DOF
        case_dir = path.parent
    else:
        case_dir = path
        for folder in sorted(path.iterdir()):
            if folder.name == "REEF3D_NHFLOW_FORCING_VTP":
                continue  # the case's direct forcing solids (solid_datasets)
            # an output that does not read (its first file empty or cut short: a run
            # just writing it, a full disk) is left out and said so: the case's other
            # outputs are shown (it stopped the whole case from opening)
            try:
                if folder.is_dir() and (
                    _FOLDER.match(folder.name) or _OBJECT_FOLDER.match(folder.name)
                ):
                    datasets += _dataset_from_folder(folder)
                elif folder.is_dir() and AMR_FOLDER.match(folder.name):
                    if is_volume_amr(folder):  # CFD: the refined blocks of its volume
                        solver = AMR_FOLDER.match(folder.name).group("solver")
                        refined.append((solver, FolderBlocks(amr_outputs(folder)), folder))
                    else:
                        datasets += amr_datasets(folder)
            except (OSError, ValueError) as error:
                skipped.append(f"{folder.name} is not shown: {error}")
        store_paths = []
        for store in find_stores(path) if stores else []:
            try:
                stored += store_datasets(store)
            except (OSError, ValueError, KeyError) as error:
                skipped.append(f"{store.name} is not shown: {error}")
                continue
            store_paths.append(store)
        for message in skipped:
            log.warning("%s", message)
        if not datasets and not stored:
            # a plain folder with VTU/VTP files
            datasets = _dataset_from_folder(path)
    stored = _current_in_stores(stored, store_paths, case_dir)
    datasets = _prefer_stores(datasets, stored)
    # the refined blocks: a store's first (its run's), else an AMR folder's
    in_stores = [(solver, blocks, st) for st in store_paths for solver, blocks in store_blocks(st)]
    taken = {solver for solver, _b, _f in in_stores}
    refined = in_stores + [r for r in refined if r[0] not in taken]
    for solver, blocks, folder in refined:
        datasets = _with_refinement(datasets, solver, blocks, folder)
    # on a curvilinear grid with blocks, the bed of the blocks is only in the AMR grids
    datasets += amr_beds(datasets)
    datasets += volume_beds(datasets)  # CFD writes no bed: its volume's
    datasets += volume_tops(datasets)  # FNPF, NHFLOW with only P 10: its volume's top
    if path == case_dir or store_paths:  # the case itself: its solids too
        datasets += solid_datasets(case_dir, store_paths)
    series = find_series(case_dir)
    profiles = find_profiles(case_dir)
    if store_paths:  # tables and profiles of LAGOON stores replace the text files
        series, profiles = stored_series(store_paths, series, profiles)
    if alone:
        # a store opened on its own is its solver's run: not the gauges of other
        # solvers' runs in the same folder
        series = {k: f for k, f in series.items() if f.solver.upper() == alone}
        profiles = {k: f for k, f in profiles.items() if f.solver.upper() == alone}
        if not stored and not series and not profiles:
            raise ValueError(
                f"{path.name} holds no outputs yet. REEF3D adds an output to the store "
                "when it writes the next one, and the last when the run ends: open it "
                "again (or File > Reload case) once the run has written more outputs."
            )
    from lagoonviz.core.data.setup import has_inputs

    run = [d for d in datasets if d.role not in CASE_ROLES]
    written = [f for f in series.values() if f.group != "sea conditions"]  # (for the set-up)
    setup_only = not run and not written and not profiles and path == case_dir
    if setup_only and skipped and not has_inputs(case_dir):
        raise ValueError("; ".join(skipped))  # nothing else there: why it does not open
    if setup_only and not has_inputs(case_dir):
        raise ValueError(
            f"no REEF3D VTU/VTP output, time series or input files (control.txt, ctrl.txt) "
            f"found in {path}. To start a case there: File → New case… "
            f"(session.new_case in a script)"
        )
    if not datasets and not series and not profiles and not setup_only:
        raise ValueError(f"no REEF3D VTU/VTP output or time series found in {path}")
    case = Case(
        case_dir,
        print_interval=read_print_interval(case_dir),
        ctrl_solver=read_ctrl_solver(case_dir),
        series=series,
        profiles=profiles,
        setup_only=setup_only,
        domains=run_domains(case_dir, (d.run_id for d in datasets)),
        skipped=skipped,
    )
    for dataset in datasets:
        key = dataset.key
        n = 2
        while key in case.datasets:
            key = f"{dataset.key}_{n}"
            n += 1
        dataset.key = key
        case.datasets[key] = dataset
    for dataset in case.datasets.values():
        if isinstance(dataset, SolidDataset):
            dataset.bed_source = case.by_role("bed")
    started_with = _run_print_interval(case)
    if started_with is not None:
        case.print_interval = started_with[0]
    case.coupled_offset = read_coupled_offset(case_dir)
    return case


def read_coupled_offset(case_dir: Path) -> float:
    """Where a run coupled to another starts on that one's clock: a CFD taking its
    waves from FNPF (ctrl.txt B 92 62: in the same MPI job; B 92 61: from FNPF's
    files) counts its time from 0 where FNPF is at I 241. 0 for any other run."""
    ctrl = Path(case_dir) / "ctrl.txt"
    if not ctrl.is_file():
        return 0.0
    coupled, start = False, 0.0
    try:
        for line in ctrl.read_text(errors="replace").splitlines():
            fields = line.split("//")[0].split()
            if len(fields) < 3:
                continue
            if fields[:2] == ["B", "92"]:
                coupled = int(float(fields[2])) in (61, 62)
            elif fields[:2] == ["I", "241"]:
                start = float(fields[2])
    except (OSError, ValueError):
        return 0.0
    return start if coupled and math.isfinite(start) else 0.0


def _run_print_interval(case: Case) -> tuple[float | None] | None:
    """P 30 of the control file the shown run was started with (the copy the run log
    names, REEF3D_Case/ctrl-<run>.txt): ctrl.txt may have been changed since, while
    the run goes on (P 30 0.05 at the start, 0.025 now: the times were half of
    REEF3D's). None when the run log does not have the copy."""
    runs = [d.run_id for d in case.main_datasets().values() if d.run_id]
    if not runs:
        return None
    try:
        history = run_log(case.path)
    except (OSError, ValueError):
        return None
    run = history.run(runs[0]) if history is not None else None
    ctrl = run.record.get("ctrl") if run is not None else None
    copy = ctrl.get("copy") if isinstance(ctrl, dict) else None
    if not copy or not (case.path / copy).is_file():
        return None
    return (read_print_interval(case.path, case.path / copy),)


# ======================================================================== the bed
class VolumeBedDataset(Dataset):
    """The bed of a CFD run, which writes no bed output: the zero level of its bed
    level set ``topo`` (with sediment or a bathymetry: every output, it may move),
    else the floor of its volume (the bottom of the domain, the first output; the
    solids on it are DIVEMesh's, shown as structures)."""

    #: made from another output, not written by the run: not converted into a store
    derived = True

    def __init__(self, volume: Dataset):
        self.volume = volume
        self.level_set = "topo" in volume.components
        frames = list(volume.frames) if self.level_set else list(volume.frames[:1])
        super().__init__(f"{volume.key}_bed", volume.solver, "bed", frames, volume.folder)
        if volume.own_times is not None:  # (its own: the case's clock is added to both)
            self.times = np.asarray(volume.own_times[: len(frames)], np.float64)
        self.run_id = volume.run_id
        self.run_started = volume.run_started
        self.earlier_run = volume.earlier_run

    def _describe(self, first: Frame) -> tuple[str, dict[str, int]]:
        return "PolyData", {"elevation": 1}

    @property
    def label(self) -> str:
        how = "topo" if getattr(self, "level_set", False) else "floor of the volume"
        return f"{self.solver} bed ({how})"

    def written_span(self) -> tuple[float, float]:
        return self.volume.written_span()

    def read(self, index: int, variables: list[str] | None = None, **_options) -> SurfaceMesh:
        if self.level_set:
            mesh = self.volume.read_iso(index, "topo", 0.0, [], grid_lines=False)
            points, triangles = mesh.points, mesh.triangles
        else:
            points, triangles = _floor(self.volume.read(index, []))
        points = np.asarray(points, np.float32)
        data = {"elevation": np.ascontiguousarray(points[:, 2])}
        return SurfaceMesh(points, np.asarray(triangles, np.uint32), data).with_normals()


def _floor(outside: SurfaceMesh) -> tuple[np.ndarray, np.ndarray]:
    """The bottom of a volume's outer surface: its triangles at the lowest height (to
    a millionth of its size), with only their points."""
    points = np.asarray(outside.points, np.float64)
    triangles = np.asarray(outside.triangles, np.int64)
    if not len(points) or not len(triangles):
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32)
    low = float(np.nanmin(points[:, 2]))
    tolerance = 1e-6 * float(max(np.ptp(points, axis=0).max(), 1e-9))
    on = points[:, 2] <= low + tolerance
    kept = triangles[on[triangles].all(axis=1)]
    used, inverse = np.unique(kept, return_inverse=True)
    return points[used].astype(np.float32), inverse.reshape(-1, 3).astype(np.uint32)


def _flume(volume: Dataset, narrow: float = 0.02) -> bool:
    """True for a volume in a flume: one cell across (two grid lines) in y or x, or
    narrower than ``narrow`` times its length (LAGOON stores' volumes; others: False)."""
    known = getattr(volume, "flume", None)
    if known is not None:  # (a run on another computer: found there)
        return known
    output = getattr(volume, "output", None)
    if output is None or getattr(output, "grid", "surface") not in ("sigma", "cartesian"):
        return False
    _nz, ny, nx = output.shape
    if min(ny, nx) <= 2:
        return True
    if getattr(output, "curvilinear", False):
        return False
    width = abs(float(output.y[-1]) - float(output.y[0]))
    length = abs(float(output.x[-1]) - float(output.x[0]))
    return min(width, length) < narrow * max(width, length)


def volume_beds(datasets: list[Dataset]) -> list[Dataset]:
    """The beds of CFD runs that write none (:class:`VolumeBedDataset`), one per
    volume of such a run."""
    beds = []
    for dataset in datasets:
        if dataset.role != "volume" or dataset.solver != "CFD":
            continue
        if any(d.role == "bed" and d.solver == dataset.solver for d in datasets):
            continue
        beds.append(VolumeBedDataset(dataset))
    return beds
