# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""What stands in a case by its input files: solids, rocks, forcing, porous layers, beds."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np

from lagoonviz.core.data import origin
from lagoonviz.core.data.mesh import SurfaceMesh
from lagoonviz.core.data.reef3d_dataset import Dataset, Frame
from lagoonviz.core.data.vtkxml import read_piece

log = logging.getLogger("lagoonviz.core.data.reef3d")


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
            return origin.local(np.asarray(found[0], np.float64), self.source), found[1]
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
        points=np.ascontiguousarray(origin.local(np.vstack(points), path), dtype=np.float32),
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
                points = origin.local(np.asarray(found[0], np.float64), self.source)
                triangles = found[1]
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
            points = origin.local(np.asarray(points, np.float64).reshape(-1, 3), self.source)
            points = np.ascontiguousarray(points, dtype=np.float32)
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


def _store_solver(path: Path) -> str:
    """The solver a LAGOON store says it holds (upper case), or "" if it cannot say."""
    from lagoon_format.store import Store

    try:
        return str(Store(path).solver or "").upper()
    except (OSError, ValueError, KeyError):
        return ""


class VolumeBedDataset(Dataset):
    """The bed of a CFD run, which writes no bed output: the zero level of its bed
    level set ``topo`` (with sediment or a bathymetry: every output, it may move),
    else the floor of its volume (the bottom of the domain, the first output, or of a
    tank that moves every output; the solids on it are DIVEMesh's, shown as
    structures)."""

    #: made from another output, not written by the run: not converted into a store
    derived = True

    def __init__(self, volume: Dataset):
        self.volume = volume
        self.level_set = "topo" in volume.components
        #: a tank that is shaken or tilted (a store's): its floor moves with it
        self.moves = bool(getattr(getattr(volume, "output", None), "moving", False))
        every = self.level_set or self.moves
        frames = list(volume.frames) if every else list(volume.frames[:1])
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
        elif self.moves:
            points, triangles = _floor(self.volume.at_rest.read(index, []))
            points = self.volume.placed(points, index)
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
