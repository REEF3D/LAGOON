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
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from lagoon_format.run import FOLDER as RUN_FOLDER

from lagoonviz.core.data import origin
from lagoonviz.core.data.profiles import ProfileSet, find_profiles
from lagoonviz.core.data.reef3d_dataset import Dataset, Frame, preferred  # noqa: F401
from lagoonviz.core.data.reef3d_outputs import (  # noqa: F401
    _LOGS,
    _OWNERS,
    _PVD_ENTRY,
    _current_in_stores,
    _dataset_from_folder,
    _datasets_by_run,
    _frames_by_piece,
    _frames_in,
    _log_stamp,
    _owners,
    _prefer_stores,
    _split,
    _times_by_step,
    _times_from_files,
    _times_from_pvd,
    _width,
    _with_refinement,
    read_print_interval,
    run_domains,
    run_log,
    split_runs,
)
from lagoonviz.core.data.reef3d_roles import (  # noqa: F401
    _DERIVED,
    _FOLDER,
    _NUMBERED_FOLDERS,
    _OBJECT_FOLDER,
    _OBJECT_ROLES,
    _PARALLEL_OBJECTS,
    _PIECE_STEP,
    _SERIAL_STEP,
    _SUFFIXES,
    CASE_ROLES,
    CELL_DATA_ROLES,
    OBJECT_SHOWN,
    OWN_TIME_ROLES,
    PLAIN_ROLES,
    ROLE_LABELS,
    ROLES,
    RUN_MAPS,
    SOLVERS,
    _role,
)
from lagoonviz.core.data.reef3d_solids import (  # noqa: F401
    CTRL_SOLVERS,
    BoatsDataset,
    ForcingDataset,
    GeoDatDataset,
    MarinaDataset,
    PorousDataset,
    RocksDataset,
    SolidDataset,
    TopoDataset,
    VolumeBedDataset,
    _floor,
    _no_solids_set_up,
    _stamp,
    _store_solver,
    _stored_forcing,
    _stored_solids,
    read_ctrl_solver,
    rocks_mesh,
    solid_datasets,
    volume_beds,
)
from lagoonviz.core.data.reef3d_values import (  # noqa: F401
    _CTRL,
    OWN_ARRAYS,
    _by_level,
    _cell_height,
    _ctrl,
    _cut_piece,
    _empty_surface,
    _group_height,
    _interface_cells,
    _is_pressure,
    _joined,
    _lifted_values,
    _lines_mesh,
    plic_case,
    plic_marker_phi,
    water_side_values,
)
from lagoonviz.core.data.series import PLACED, SeriesFile, find_series
from lagoonviz.core.data.vtkxml import (
    split_name,
)

log = logging.getLogger(__name__)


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
    #: vertical profiles read after the run (:mod:`lagoonviz.core.verticals`)
    verticals: dict = field(default_factory=dict)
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
    #: what is taken off the coordinates in its files (:mod:`lagoonviz.core.data.origin`)
    origin: origin.Origin = origin.NONE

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
        for found in self.verticals.values():
            own = found.__dict__.setdefault("own_times", found.times)
            found.times = own + offset
            found._kept.clear()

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
        # (sections drawn after the run are written whenever they were drawn)
        drawn = {d.solver for d in shown}
        return [
            p
            for p in self.profiles.values()
            if start <= p.written_span()[1] <= end
            or (p.folder.name == "LAGOON_Sections" and p.solver in drawn)
        ]

    def main_verticals(self) -> list:
        """Vertical profiles of the shown run's solver."""
        solvers = {d.solver for d in self._shown_run()}
        return [v for v in self.verticals.values() if not solvers or v.solver in solvers]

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
            if written is None or item.group == PLACED:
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
        solvers = {d.solver for d in shown}
        placed = [
            item
            for item in self.series.values()
            if item.group == PLACED and (not solvers or item.solver in solvers)
        ]
        return picked[:limit] + sorted(placed, key=lambda f: f.key)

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

    def run_maps(self) -> list[Dataset]:
        """Maps of all the latest run (SFLOW's maxima, NHFLOW's tidal statistics)."""
        found = []
        for role in RUN_MAPS:
            maps = [d for d in self._pool() if d.role == role]
            if maps:
                found.append(preferred(maps))
        return found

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
            "water_surface",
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
    far = origin.find(path)  # (a case in full UTM coordinates: counted from near it)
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
    from lagoonviz.core.sampling import find_sections

    profiles |= find_sections(case_dir)
    from lagoonviz.core.verticals import find as find_verticals

    verticals = find_verticals(case_dir)
    if alone:
        # a store opened on its own is its solver's run: not the gauges of other
        # solvers' runs in the same folder
        series = {k: f for k, f in series.items() if f.solver.upper() == alone}
        profiles = {k: f for k, f in profiles.items() if f.solver.upper() == alone}
        verticals = {k: f for k, f in verticals.items() if f.solver.upper() == alone}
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
        verticals=verticals,
        setup_only=setup_only,
        domains=run_domains(case_dir, (d.run_id for d in datasets)),
        skipped=skipped,
        origin=far,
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
    _surface_interval(case)
    return case


def _surface_interval(case: Case) -> None:
    """The times of a free surface written at an interval of its own (P 182), without a
    run log that says them: its output numbers times P 182, the volume's (P 30) times
    P 30. By P 30 alone, or by the numbers, everything would be at a wrong time."""
    ctrl = case.path / "ctrl.txt"
    if not ctrl.is_file():
        return
    from lagoonviz.core.data.controlfile import read_commands

    commands = read_commands(ctrl)
    own = commands.value("P 182") or 0.0
    windows = any(commands.value(code) for code in ("P 35", "P 184", "P 185"))
    if own <= 0 or own == case.print_interval or windows:
        return
    timed = [
        d
        for d in case.datasets.values()
        if d.own_times is None and d.role not in ("bed", *CASE_ROLES) and len(d.frames)
    ]
    surfaces = [d for d in timed if _FSF_FOLDER.search(d.folder.name)]
    if not surfaces:
        return
    for dataset in timed:
        every = own if dataset in surfaces else case.print_interval
        if every and (dataset in surfaces or dataset.role == "volume"):
            dataset.times = np.asarray(dataset.steps, np.float64) * every


#: folders of surfaces that REEF3D writes at P 182 (SFLOW's outputs all are)
_FSF_FOLDER = re.compile(r"_VTP_FSF$|^REEF3D_SFLOW_VTP(_FSF)?$")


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
