# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Runs that went on from a checkpoint (REEF3D's ``I 45``, *Go on…* in the Run mode).

REEF3D goes on with its gauges and logs in the same files, but begins a new LAGOON store and
renames the one before to ``REEF3D_<SOLVER>-<run>.lagoon-earlier``. To the reader it is one
run: :func:`join` puts the outputs of the stores before in front of those of the store that is
opened, so that every item shows the run from its start.

:func:`before` says which runs those are, from the run log (REEF3D_Case) and the control file
each run was started with. Of a run that went on past the checkpoint the next one started
from, only the outputs up to there belong to it: :func:`kept`.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
from lagoon_format.amr import AmrSet
from lagoon_format.bodies import Body, BodySet
from lagoon_format.particles import ParticleSet
from lagoon_format.run import Run, RunLog
from lagoon_format.store import Output, Store, is_store

log = logging.getLogger(__name__)

EARLIER = ".lagoon-earlier"


# ======================================================================== which runs
def goes_on(case_dir: Path, run: Run) -> bool:
    """Whether a run was started from a checkpoint: ``I 45`` in the copy of ctrl.txt REEF3D
    kept of it."""
    from lagoonviz.core.data.controlfile import read_commands

    ctrl = run.record.get("ctrl")
    copy = ctrl.get("copy") if isinstance(ctrl, dict) else None
    if not copy or not (case_dir / copy).is_file():
        return False
    try:
        given = read_commands(case_dir / copy).all("I 45")
    except (OSError, ValueError):
        return False
    return bool(given) and bool(given[-1]) and given[-1][0] > 0  # (the last one counts)


def _reaches(run: Run, start: float) -> bool:
    """Whether a run's outputs come up to ``start``, give or take the time between two."""
    times = np.unique([o.time for o in run.outputs])
    if not len(times):
        return False
    gap = float(np.diff(times).max()) if len(times) > 1 else 0.0
    return times[-1] + 1.5 * gap >= start


def before(case_dir: str | Path, history: RunLog | None, run_id: str | None) -> list[Run]:
    """The runs that the run ``run_id`` goes on from, the first one first; none when it
    started from the beginning (or the run log does not know it)."""
    case_dir = Path(case_dir)
    run = history.run(run_id) if history is not None and run_id else None
    if run is None or not goes_on(case_dir, run):
        return []
    older = [r for r in history.runs if r.solver == run.solver and r.started <= run.started]
    older = older[: next(i for i, r in enumerate(older) if r is run)]
    start = min((o.time for o in run.outputs), default=None)
    found: list[Run] = []
    for earlier in reversed(older):
        on = goes_on(case_dir, earlier)
        # (a run from the beginning that ended long before: not the one that left the
        # checkpoint)
        if not on and start is not None and not _reaches(earlier, start):
            continue
        found.insert(0, earlier)
        if not on:
            return found
        start = min([start, *(o.time for o in earlier.outputs)], key=_late)
    return found  # (the run log does not go back to the beginning)


def _late(time: float | None) -> float:
    return np.inf if time is None else time


def kept(times: list[np.ndarray], starts: list[float | None]) -> list[int]:
    """How many of the outputs of each run belong to the whole: those before the first
    output of any later run. ``times``: per run its output times, ``starts``: per run the
    first time it wrote anything (None: nothing yet)."""
    count, cut = [], np.inf
    for own, start in zip(reversed(times), reversed(starts), strict=True):
        limit = cut - 1e-9 * max(1.0, abs(cut)) if np.isfinite(cut) else np.inf
        count.insert(0, int(np.searchsorted(own, limit, side="left")))
        cut = min(cut, _late(start))
    return count


# ======================================================================== the stores
def _members(store: Store):
    return (store.outputs, store.bodies, store.particles, store.amr)


def _start(store: Store) -> float | None:
    """The first time a run wrote something of its own. (Not of its bodies, if there is
    anything else: those of CORAL may follow the water by a lag, and the ones that waited at
    the checkpoint come into the new store with their times before it.)"""
    outputs, bodies, *others = _members(store)
    for groups in ((outputs, *others), (bodies,)):
        firsts = [float(o.times[0]) for group in groups for o in group.values() if len(o)]
        if firsts:
            return min(firsts)
    return None


def stores_before(store: Store) -> list[Path]:
    """The stores of the runs that a store's run goes on from, the first one first (those
    still in the case folder)."""
    from lagoonviz.core.data.reef3d_outputs import run_log

    case_dir = store.path.parent
    if store.path.suffix != ".lagoon" or not store.run_id:
        return []  # (a store kept from an earlier run is shown as that run alone)
    kept_ones = sorted(case_dir.glob(f"{store.path.stem}-*{EARLIER}"))
    if not kept_ones:
        return []
    try:
        runs = before(case_dir, run_log(case_dir), store.run_id)
    except (OSError, ValueError):
        return []
    found = []
    for run in runs:
        for path in kept_ones:
            if run.id in path.name and is_store(path):
                found.append(path)
                break
    return found


def join(store: Store, opened=Store) -> Store:
    """A store with the outputs of the runs its run goes on from in front of its own
    (``store.parts``: their paths). ``opened``: how a store is opened. An output on another
    grid than it is now is left out."""
    store.parts = []
    earlier: list[Store] = []
    for path in stores_before(store):
        try:
            earlier.append(opened(path))
        except (OSError, ValueError, KeyError) as error:
            log.warning("%s is not shown: %s", path.name, error)
    if not earlier:
        return store
    store.parts = [s.path for s in earlier]
    chain = [*earlier, store]
    starts = [_start(s) for s in chain]
    kinds = (
        ("outputs", JoinedOutput, _same_grid),
        ("bodies", JoinedBodies, _same_bodies),
        ("particles", JoinedParticles, _same_particles),
        ("amr", JoinedAmr, _same_amr),
    )
    for name, kind, fits in kinds:
        groups = [getattr(s, name) for s in chain]
        together = getattr(store, name)
        for key in dict.fromkeys(k for group in reversed(groups) for k in group):
            parts, begins = [], []
            for group, start in zip(reversed(groups), reversed(starts), strict=True):
                part = group.get(key)
                if part is not None and parts and not fits(part, parts[0]):
                    log.info("%s: %s has changed since, not shown", part.group.path, key)
                    break
                # (a later run without this output still says where the ones before end)
                parts.insert(0, part) if part is not None else None
                if part is not None and len(part):
                    start = min(_late(start), float(part.times[0]))
                begins.insert(0, (part is not None, start))
            if len(parts) < 2 and parts and parts[0] is together.get(key):
                continue
            together[key] = kind(parts, begins)
    return store


class _Joined:
    """What the joined outputs have in common: the parts and which holds an output."""

    parts: list
    _begins: list[tuple[bool, float | None]]

    def _share_out(self, times: list[np.ndarray]) -> None:
        """Work out which outputs of each part are shown."""
        own = iter(times)
        nothing = np.zeros(0)
        all_times = [next(own) if has else nothing for has, _ in self._begins]
        count = kept(all_times, [start for _, start in self._begins])
        self.counts = [n for n, (has, _) in zip(count, self._begins, strict=True) if has]
        self.ends = np.cumsum(self.counts)

    def _where(self, t: int) -> tuple[int, int]:
        """The part that holds output ``t``, and its number there."""
        total = int(self.ends[-1])
        t = int(t) + (total if t < 0 else 0)
        if not 0 <= t < total:
            raise IndexError(f"output {t} out of range 0..{total - 1}")
        k = int(np.searchsorted(self.ends, t, side="right"))
        return k, t - (int(self.ends[k - 1]) if k else 0)

    def _all(self, arrays: list[np.ndarray]) -> np.ndarray:
        return np.concatenate([a[:n] for a, n in zip(arrays, self.counts, strict=True)])


# ------------------------------------------------------------- volume, surface, bed
def _close(a, b) -> bool:
    if a is None or b is None:
        return a is b
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        return False
    size = max(1.0, float(np.nanmax(np.abs(b)))) if b.size else 1.0
    return bool(np.allclose(a, b, rtol=0.0, atol=1e-6 * size, equal_nan=True))


def _same_grid(a: Output, b: Output) -> bool:
    if a.grid != b.grid or a.role != b.role or a.moving != b.moving:
        return False
    return all(_close(getattr(a, n), getattr(b, n)) for n in ("x", "y", "xc", "yc", "sigma", "z"))


def _extents(output: Output) -> list[tuple]:
    return [(tuple(b.start), tuple(b.size), b.k0, b.nz) for b in output.blocks]


class JoinedOutput(_Joined, Output):
    """One output of a run in parts: the grid, the blocks and the variables of the last."""

    def __init__(self, parts: list[Output], begins):
        # (Output's own reading of the group is done: what it found, taken over)
        self.__dict__.update(parts[-1].__dict__)
        self.parts, self._begins = parts, begins
        self._arrays, self._has, self._motion = {}, {}, None
        mine = _extents(self)
        self._alike = [_extents(p) == mine for p in parts]
        self._gather()

    def _gather(self) -> int:
        self._share_out([p.times for p in self.parts])
        self.times = self._all([p.times for p in self.parts])
        self.steps = self._all([p.steps for p in self.parts])
        return len(self.times)

    def refresh(self) -> int:
        self.parts[-1].refresh()  # (the others do not grow any more)
        self._has = {key: True for key, found in self._has.items() if found}
        return self._gather()

    def array(self, block, name: str) -> JoinedArray:
        number = block if isinstance(block, (int, np.integer)) else block.number
        key = (int(number), name)
        array = self._arrays.get(key)
        if array is None:
            array = self._arrays[key] = JoinedArray(self, int(number), name)
        return array

    def has(self, name: str, block: int | None = None) -> bool:
        if block is None:
            return any(self.has(name, b.number) for b in self.blocks)
        key = (int(block), name)
        found = self._has.get(key)
        if found is None:
            found = self._has[key] = any(
                p.has(name, key[0] if alike else None)
                for p, alike in zip(self.parts, self._alike, strict=True)
            )
        return found

    def motion(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        k, own = self._where(t)
        return self.parts[k].motion(own)


class JoinedArray:
    """An array of one block over the outputs of all parts, read as a
    :class:`lagoon_format.zarr3.Array` is. A part that was split into other blocks (another
    number of processes) is read from those."""

    def __init__(self, output: JoinedOutput, number: int, name: str):
        self.output, self.number, self.name = output, number, name
        self._whole: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self._lock = threading.Lock()
        for part, alike in zip(reversed(output.parts), reversed(output._alike), strict=True):
            if part.has(name, number if alike else None):
                holder = (
                    number if alike else next(b for b in part.blocks if part.has(name, b.number))
                )
                like = part.array(holder, name)
                break
        else:
            raise KeyError(f"{output.name}: no array {name!r}")
        self.dtype, self.ndim = like.dtype, like.ndim
        self.inner, self.chunks = like.inner, like.chunks
        block = output.blocks[number]
        self._levels = bool(output.nlevels) and name not in ("z_bed", "z_surface") and like.ndim > 3
        lead = (block.nz,) if self._levels else ()
        tail = like.shape[4 if self._levels else 3 :]
        self._rest = (*lead, block.size[1], block.size[0], *tail)

    @property
    def shape(self) -> tuple[int, ...]:
        return (int(self.output.ends[-1]), *self._rest)

    def reload(self) -> None:
        """(the parts are)"""

    def __getitem__(self, key) -> np.ndarray:
        return self.get(key)

    def get(self, key, parallel: bool = True) -> np.ndarray:
        key = key if isinstance(key, tuple) else (key,)
        t, rest = key[0], key[1:]
        if not isinstance(t, slice):
            return self._of(*self.output._where(t), rest, parallel)
        low, high, step = t.indices(self.shape[0])
        if step != 1:
            raise IndexError("only slices with step 1 are supported")
        found, first = [], 0
        for k, end in enumerate(self.output.ends):
            a, b = max(low, first) - first, min(high, int(end)) - first
            if b > a:
                found.append(self._of(k, slice(a, b), rest, parallel))
            first = int(end)
        if found:
            return np.concatenate(found) if len(found) > 1 else found[0]
        return np.zeros((0, *self._shape(rest)), self.dtype)

    def _shape(self, rest: tuple) -> tuple[int, ...]:
        """The shape of a selection within an output."""
        return np.empty(self._rest, np.bool_)[rest].shape if self._rest else ()

    def _of(self, k: int, t, rest: tuple, parallel: bool) -> np.ndarray:
        """The outputs ``t`` of part ``k``."""
        part, name = self.output.parts[k], self.name
        if self.output._alike[k]:
            if part.has(name, self.number):
                return part.array(self.number, name).get((t, *rest), parallel)
        elif part.has(name):
            if isinstance(t, slice):
                return np.stack([self._other(k, n, rest) for n in range(t.start, t.stop)])
            return self._other(k, t, rest)
        # an array the run did not write then: a grid without offsets, unknown values
        lead = (t.stop - t.start,) if isinstance(t, slice) else ()
        empty = 0.0 if name == "z_offset" else np.nan
        return np.full((*lead, *self._shape(rest)), empty, self.dtype)

    def _other(self, k: int, t: int, rest: tuple) -> np.ndarray:
        """One output of a part with other blocks: from the block there that holds all that
        is asked for, else from the whole grid, joined."""
        part, block = self.output.parts[k], self.output.blocks[self.number]
        (i0, j0), (i1, j1) = block.start, block.stop
        axes = [(block.k0, block.nz), (j0, j1 - j0), (i0, i1 - i0)][0 if self._levels else 1 :]
        rest = rest + (slice(None),) * (len(self._rest) - len(rest))
        spans = []  # on the whole grid: (first, end) of what is asked for
        for (first, size), wanted in zip(axes, rest, strict=False):
            if isinstance(wanted, slice):
                a, b, _ = wanted.indices(size)
            else:
                a = int(wanted) + (size if wanted < 0 else 0)
                b = a + 1
            spans.append((first + a, first + max(a, b)))
        for other in part.blocks:
            if not part.has(self.name, other.number):
                continue
            corner = [(other.k0, other.nz), (other.start[1], other.size[1])]
            corner = [*corner, (other.start[0], other.size[0])][0 if self._levels else 1 :]
            if all(c <= a and b <= c + n for (a, b), (c, n) in zip(spans, corner, strict=True)):
                key = tuple(
                    slice(a - c, b - c) if isinstance(wanted, slice) else a - c
                    for (a, b), (c, _), wanted in zip(spans, corner, rest, strict=False)
                )
                return part.array(other, self.name).get((t, *key, *rest[len(axes) :]))
        with self._lock:
            whole = self._whole.get((k, t))
        if whole is None:
            whole = part.read(self.name, t)
            with self._lock:
                self._whole[(k, t)] = whole
                while len(self._whole) > 1:
                    self._whole.popitem(last=False)
        key = tuple(
            slice(a, b) if isinstance(wanted, slice) else a
            for (a, b), wanted in zip(spans, rest, strict=False)
        )
        return np.array(whole[(*key, *rest[len(axes) :])])


# ------------------------------------------------------------- floating bodies
def _same_bodies(a: BodySet, b: BodySet) -> bool:
    both = set(a.bodies) & set(b.bodies)
    same = all(a.bodies[n].triangles.shape == b.bodies[n].triangles.shape for n in both)
    return bool(both) and same


class JoinedBodies(_Joined, BodySet):
    """The bodies of a run in parts; each part has their meshes and motions of its own, and
    may have others (REEF3D up to the end of 2026 wrote CORAL's own bodies only until a run
    went on: from then on the hulls alone)."""

    def __init__(self, parts: list[BodySet], begins):
        last = parts[-1]
        super().__init__(last.group, last.info, {})
        self.parts, self._begins = parts, begins
        self.bodies = last.bodies
        self._gather()

    def _gather(self) -> None:
        self._share_out([p.times for p in self.parts])

    def _count(self) -> int:
        self._gather()
        return int(self.ends[-1])

    @property
    def times(self) -> np.ndarray:
        self._gather()
        return self._all([p.times for p in self.parts])

    @property
    def steps(self) -> np.ndarray:
        self._gather()
        return self._all([p.steps for p in self.parts])

    def at(self, t: int) -> list[Body]:
        """The bodies of output ``t``, in the order of :meth:`mesh`."""
        k, own = self._where(t)
        return [_BodyThen(body, own) for _, body in sorted(self.parts[k].bodies.items())]

    def mesh(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        k, own = self._where(t)
        return self.parts[k].mesh(own)


class _BodyThen(Body):
    """A body at an output of the whole run, whose number in its part is known."""

    def __init__(self, body: Body, own: int):
        super().__init__(body.group, body.number, body.rigid, body.info)
        self._body, self._own = body, own

    @property
    def triangles(self) -> np.ndarray:
        return self._body.triangles

    def vertices(self, t: int) -> np.ndarray:
        return self._body.vertices(self._own)

    def field(self, name: str, t: int) -> np.ndarray:
        return self._body.field(name, self._own)


# ------------------------------------------------------------- particles, lines, grids
def _same_particles(a: ParticleSet, b: ParticleSet) -> bool:
    return a.cells == b.cells and a.info.get("role") == b.info.get("role")


def _same_amr(a: AmrSet, b: AmrSet) -> bool:
    same_role = a.info.get("role", "amr") == b.info.get("role", "amr")
    return a.dims == b.dims and a.curvilinear == b.curvilinear and same_role


def _unknown(count: int, components: int, dtype) -> np.ndarray:
    dtype = np.dtype(dtype)
    shape = (count, components) if components > 1 else (count,)
    return np.full(shape, np.nan if dtype.kind == "f" else 0, dtype)


class _JoinedRows(_Joined):
    """Sets whose outputs have rows of their own (their length read as they grow)."""

    def _begin(self, parts, begins) -> None:
        self.parts, self._begins = parts, begins
        self._seen = -1
        self._look()

    def _look(self) -> None:
        now = len(self.parts[-1])
        if now != self._seen:
            self._share_out([p.times for p in self.parts])
            self._seen = now

    def __len__(self) -> int:
        self._look()
        return int(self.ends[-1])

    @property
    def times(self) -> np.ndarray:
        self._look()
        return self._all([p.times for p in self.parts])

    @property
    def steps(self) -> np.ndarray:
        self._look()
        return self._all([p.steps for p in self.parts])

    def count(self, t: int) -> int:
        k, own = self._where(t)
        return self.parts[k].count(own)


class JoinedParticles(_JoinedRows, ParticleSet):
    """A particle set (particles, mooring lines, rods, DEM elements, ...) in parts."""

    def __init__(self, parts: list[ParticleSet], begins):
        super().__init__(parts[-1].group, parts[-1].info)
        self._begin(parts, begins)

    def positions(self, t: int) -> np.ndarray:
        k, own = self._where(t)
        return self.parts[k].positions(own)

    def point_field(self, name: str, t: int) -> np.ndarray:
        k, own = self._where(t)
        part = self.parts[k]
        if name in part.point_fields:
            return part.point_field(name, own)
        return _unknown(part.count(own), *self.point_fields[name])

    def cell_set(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        k, own = self._where(t)
        return self.parts[k].cell_set(own)

    def cell_field(self, name: str, t: int) -> np.ndarray:
        k, own = self._where(t)
        part = self.parts[k]
        if name in part.cell_fields:
            return part.cell_field(name, own)
        return _unknown(len(part.cell_set(own)[1]), *self.cell_fields[name])


class JoinedAmr(_JoinedRows, AmrSet):
    """An AMR set in parts: the grids of every output are its own anyway."""

    def __init__(self, parts: list[AmrSet], begins):
        super().__init__(parts[-1].group, parts[-1].info)
        self._begin(parts, begins)

    def table(self, t: int) -> dict[str, np.ndarray]:
        k, own = self._where(t)
        return self.parts[k].table(own)

    def grids(self, t: int, fields: list[str] | None = None):
        k, own = self._where(t)
        found = self.parts[k].grids(own, fields)
        wanted = [n for n in (self.fields if fields is None else fields) if n in self.fields]
        for name in wanted:
            if name in self.parts[k].fields:
                continue
            components, dtype = self.fields[name]
            for grid in found:
                shape = (grid.nz, grid.ny, grid.nx) if grid.z is not None else (grid.ny, grid.nx)
                flat = _unknown(grid.cells, components, dtype)
                grid.fields[name] = flat.reshape((*shape, *flat.shape[1:]))
        return found
