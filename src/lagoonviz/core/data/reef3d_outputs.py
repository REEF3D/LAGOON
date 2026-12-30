# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Finding a case's outputs: folders, pieces, runs, times and LAGOON stores."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

import numpy as np
from lagoon_format.run import Output, Run, RunLog, read_case

from lagoonviz.core.data import origin
from lagoonviz.core.data.reef3d_dataset import Dataset, Frame
from lagoonviz.core.data.reef3d_roles import (
    _FOLDER,
    _NUMBERED_FOLDERS,
    _OBJECT_FOLDER,
    _OBJECT_ROLES,
    _PARALLEL_OBJECTS,
    _PIECE_STEP,
    _SERIAL_STEP,
    _SUFFIXES,
    OWN_TIME_ROLES,
    _role,
)
from lagoonviz.core.data.vtkxml import read_parallel_header, read_time_value, split_stem

log = logging.getLogger("lagoonviz.core.data.reef3d")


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
            where = origin.of(case_dir)
            found[run.id] = where.points(low), where.points(high)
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


def _split(
    frames: list[Frame], owners: dict, case_dir: Path | None = None
) -> list[tuple[list[Frame], Run | None, list]]:
    """Frames grouped by the run that wrote them, the latest run first, each with the
    simulation times of its frames (a run that went on from a checkpoint with those of the
    runs before it). Uses the run log; frames it does not know are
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
            if case_dir is not None:
                _went_on(by_run, case_dir)
            groups = sorted(by_run.values(), key=lambda e: e[0].started, reverse=True)
            result = [(f, run, times) for run, f, times in groups]
            result += [(run, None, []) for run in split_runs(unknown)] if unknown else []
            return result
    return [(run, None, []) for run in split_runs(frames)]


def _went_on(by_run: dict[str, tuple[Run, list, list]], case_dir: Path) -> None:
    """Put the frames of the runs that the latest one goes on from (``I 45``) before its
    own: one run to the reader."""
    from lagoonviz.core.data.continued import before, kept

    latest = max((run for run, _, _ in by_run.values()), key=lambda r: r.started)
    runs = before(case_dir, run_log(case_dir), latest.id)
    if not any(run.id in by_run for run in runs):
        return
    parts, starts = [], []
    for run in [*runs, latest]:
        _, frames, times = by_run.get(run.id, (run, [], []))
        order = np.argsort(times, kind="stable")
        parts.append(([frames[i] for i in order], np.asarray(times, np.float64)[order]))
        starts.append(min((o.time for o in run.outputs), default=None))
        by_run.pop(run.id, None)
    count = kept([times for _, times in parts], starts)
    by_run[latest.id] = (
        latest,
        [f for (frames, _), n in zip(parts, count, strict=True) for f in frames[:n]],
        [float(t) for (_, times), n in zip(parts, count, strict=True) for t in times[:n]],
    )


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


#: outputs whose own time stamps are read where there is no run log: more would take long
STAMPS_READ = 5000


def _datasets_by_run(key, solver, role, frames, folder, owners) -> list[Dataset]:
    datasets = []
    for number, (run_frames, run, times) in enumerate(_split(frames, owners, folder.parent)):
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
        elif len(run_frames) <= STAMPS_READ:
            # (no run log: outputs are written at the first time step past each interval, not
            # evenly, and waves would run on by fits and starts between them)
            _times_from_files(dataset)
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
        # (the blocks of a moving tank do not move with it: the tank at rest, SPEC 2.4)
        out[out.index(base)] = RefinedVolume(getattr(base, "at_rest", base), blocks)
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
    their own interval (DEM: E 15), which output numbers cannot place on the timeline, and
    for those of runs without a log. Left unset unless every frame has one."""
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
