# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A case on another computer, as the rest of LAGOON sees it: a
:class:`~lagoonviz.core.data.reef3d.Case` like any other.

What is known without reading a frame (the outputs, their variables, their steps and
times) came with the case. Its datasets answer from that, and ask the server for the
rest with the same methods a local dataset has, so nothing above them needs to know.
Placing, mirroring, colouring and calculated fields are done here, on what comes.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from lagoonviz.core.data import origin
from lagoonviz.core.data.mesh import SurfaceMesh
from lagoonviz.core.data.profiles import Profile, ProfileLine, ProfileSet
from lagoonviz.core.data.reef3d import Case, Dataset, Frame, SolidDataset
from lagoonviz.core.data.series import SeriesFile, TimeSeries
from lagoonviz.core.remote import Address, RemoteError, client, mirror, parse
from lagoonviz.core.remote.client import Connection, connect

log = logging.getLogger(__name__)


class _Link:
    """An open case on a server; opened again there when the connection was lost."""

    def __init__(self, connection: Connection, number: int, address: Address | None = None):
        self.connection = connection
        self.number = number
        self.address = address
        #: its outputs when it was opened: the numbers asked for are theirs
        self.outputs: dict[str, tuple[np.ndarray, str]] = {}
        self.origin: list[float] = [0.0, 0.0]
        self._changed = ""
        self._closed = False
        self._lock = threading.Lock()

    def ask(self, what: str, timeout: float | None = None, **arguments: Any) -> Any:
        connection, number = self._now()
        try:
            return connection.call(what, timeout, case=number, **arguments)
        except RemoteError:
            if connection.alive or not connection.lost:
                raise
        # it broke meanwhile: once more over a new one
        connection, number = self._now()
        return connection.call(what, timeout, case=number, **arguments)

    def _now(self) -> tuple[Connection, int]:
        """The connection and the case's number there."""
        if self.connection.alive or self.address is None or self._closed:
            return self.connection, self.number
        if not self.connection.lost:  # closed: the session ended
            raise RemoteError(self.connection.ended)
        if self._changed:
            raise RemoteError(self._changed)
        if client.in_window():
            self._later()
            raise RemoteError(f"{self.connection.ended}. Connecting again…")
        with self._lock:
            if not self.connection.alive:
                self._again()
            return self.connection, self.number

    def _again(self) -> None:
        connection = connect(self.address, again=True)
        found = connection.call("open", path=self.address.folder, again=True)
        now = found["outputs"]
        # (another origin taken off the coordinates: its frames would lie elsewhere)
        moved = list(found["origin"]) != list(self.origin)
        for key, (steps, run) in self.outputs.items():
            there, there_run = now.get(key, (np.zeros(0, np.int64), ""))
            if moved or there_run != run or not np.array_equal(there[: len(steps)], steps):
                self._changed = (
                    f"{self.address.name} has changed on {self.address.host} since it was "
                    "opened: Reload case reads it again"
                )
                connection.request("close", case=int(found["case"]))
                raise RemoteError(self._changed)
        self.connection, self.number = connection, int(found["case"])

    def _later(self) -> None:
        """Connect again without the window waiting for it."""
        if self._lock.locked():
            return

        def work() -> None:
            try:
                self._now()
            except OSError as error:
                log.info("%s", error)
            else:
                client.came()

        threading.Thread(target=work, name="lagoon-remote-again", daemon=True).start()

    def close(self) -> None:
        self._closed = True
        if self.connection.alive:
            try:
                self.connection.request("close", case=self.number)
            except OSError:
                pass


class RemoteDataset(Dataset):
    """One output of a run on another computer."""

    #: read there: not in a process of this computer, not converted here
    remote = True

    def __init__(self, link: _Link, facts: dict, folder: Path):
        self._link = link
        self._facts = facts
        self._kept: dict[tuple, Any] = {}
        frames = [Frame(int(step), folder, []) for step in facts["steps"]]
        super().__init__(facts["key"], facts["solver"], facts["role"], frames, folder)
        self.times = facts["times"]
        self.run_id = facts["run_id"]
        self.run_started = facts["run_started"]
        self.earlier_run = facts["earlier_run"]
        self.derived = facts["derived"]
        self.coarse_iso = facts["coarse_iso"]
        self.flume = facts["flume"]
        #: the outputs it is made of, if any (set once all are there)
        self.volume: Dataset | None = None
        self.amr: Dataset | None = None

    def _describe(self, first: Frame) -> tuple[str, dict[str, int]]:
        return self._facts["kind"], dict(self._facts["components"])

    @property
    def label(self) -> str:
        return self._facts["label"]

    def default_variable(self) -> str:
        return self._facts["variable"]

    def written_span(self) -> tuple[float, float]:
        first, last = self._facts["written"]
        return float(first), float(last)

    def points_per_frame(self) -> int | None:
        return self._facts["points"]

    def surface_points(self) -> int | None:
        return self._facts["surface_points"]

    # ------------------------------------------------------------- asked for there
    def _ask(self, method: str, *args: Any, **kwargs: Any) -> Any:
        return self._link.ask(
            "read", dataset=self.key, method=method, args=list(args), kwargs=kwargs
        )

    def _once(self, method: str, *args: Any) -> Any:
        """What does not change while the case is open: asked for once."""
        key = (method, *args)
        if key not in self._kept:
            self._kept[key] = self._ask(method, *args)
        return self._kept[key]

    def read(
        self, index: int = 0, variables: list[str] | None = None, **options: Any
    ) -> SurfaceMesh:
        return self._ask("read", int(index), variables, **options)

    def read_values(self, index: int, variable: str) -> np.ndarray | None:
        return self._ask("read_values", int(index), variable)

    def sample_values(self, index: int, variable: str) -> np.ndarray | None:
        return self._ask("sample_values", int(index), variable)

    def bounds(self, index: int = 0) -> tuple[np.ndarray, np.ndarray]:
        low, high = self._once("bounds", int(index))
        return low.copy(), high.copy()

    def point_series(self, variable: str, x: float, y: float) -> tuple[tuple, np.ndarray]:
        return self._ask("point_series", variable, float(x), float(y))

    def smallest_cell_height(self, index: int) -> float | None:
        return self._once("smallest_cell_height", int(index))

    # cut there, next to the volume: only the surface (or the lines) comes
    def read_slice(
        self, index: int, axis: int, position: float, variables: list[str] | None = None
    ) -> SurfaceMesh:
        return self._ask("read_slice", int(index), int(axis), float(position), variables)

    def read_cut(self, index: int, cut: tuple, variables: list[str] | None = None) -> SurfaceMesh:
        return self._ask("read_cut", int(index), cut, variables)

    def read_cuts(
        self, index: int, cuts: list[tuple], variables: list[str] | None = None
    ) -> list[SurfaceMesh]:
        return [self.read_cut(index, cut, variables) for cut in cuts]

    def read_iso(self, index: int, variable: str, value: float, *args, **options) -> SurfaceMesh:
        return self._ask("read_iso", int(index), variable, float(value), *args, **options)

    def read_iso_volume(
        self, index: int, variable: str, low: float, high: float, *args, **options
    ) -> SurfaceMesh:
        return self._ask(
            "read_iso_volume", int(index), variable, float(low), float(high), *args, **options
        )

    def read_streamlines(self, index: int, vector: str, *args, **options) -> SurfaceMesh:
        return self._ask("read_streamlines", int(index), vector, *args, **options)

    def read_between(
        self, index: int, share: float, step: float, method: str, *args, **options
    ) -> SurfaceMesh | None:
        where = int(index), float(share), float(step), method
        return self._ask("read_between", *where, *args, **options)

    def triangles(self) -> tuple[np.ndarray, np.ndarray]:
        """Solids as they are, with their faces in the bed."""
        return self._once("triangles")

    def plan_extent(self) -> tuple[np.ndarray, np.ndarray] | None:
        return self._once("plan_extent")

    reaches = SolidDataset.reaches

    def facts(self) -> dict[str, str]:
        """geo.dat's (its points, their spacing)."""
        return self._ask("facts")


class RemoteSeriesFile(SeriesFile):
    """A time series read there, once."""

    def __init__(self, link: _Link, facts: dict, folder: Path):
        super().__init__(facts["key"], folder / facts["file"], facts["solver"], facts["group"])
        self._link, self._facts = link, facts

    @property
    def name(self) -> str:
        return self._facts["name"]

    @property
    def label(self) -> str:
        return self._facts["label"]

    def written(self) -> float:
        return float(self._facts["written"])

    def read_own(self) -> TimeSeries:
        if self._data is not None:
            return self._data
        # (another thread reads it just now: the window does not wait for that either)
        if not self._lock.acquire(timeout=client.WINDOW_SECONDS if client.in_window() else -1):
            raise RemoteError(f"{self.name} is still on its way")
        try:
            if self._data is None:
                found = self._link.ask("series", key=self.key)
                self._data = TimeSeries(
                    self.path,
                    found["time"],
                    found["columns"],
                    found["units"],
                    found["locations"],
                )
            return self._data
        finally:
            self._lock.release()


class RemoteProfileSet(ProfileSet):
    """Free surface lines read there, an output at a time."""

    def __init__(self, link: _Link, facts: dict, folder: Path):
        where = folder / facts["folder"]
        super().__init__(
            facts["key"],
            where,
            facts["solver"],
            [where / f"t{i}" for i in range(len(facts["times"]))],  # one name per output
            facts["times"],
            facts["ys"],
            facts["axis"],
            facts["averaged"],
        )
        self._link, self._facts = link, facts

    @property
    def label(self) -> str:
        return self._facts["label"]

    def written_span(self) -> tuple[float, float]:
        first, last = self._facts["written"]
        return float(first), float(last)

    def at(self, time: float) -> Profile:
        index = self.index_at(time)
        path = self.paths[index]
        with self._lock:
            found = self._cache.get(path)
        if found is None:
            sent = self._link.ask("profile", key=self.key, index=index)
            lines = {line[0]: ProfileLine(*line) for line in sent["lines"]}
            found = Profile(path, sent["time"], lines)
            with self._lock:
                if len(self._cache) > 400:
                    self._cache.clear()
                self._cache[path] = found
        return found


class RemoteCase(Case):
    """A case on another computer; ``path`` is the copy of its input files here."""

    address: Address
    link: _Link
    #: where it lies there
    folder: str = ""
    #: its georeference when only a LAGOON store there has it
    georef: object | None = None

    #: the fingerprint of its output folders there, as last heard
    heard: tuple = ()

    def signature(self) -> tuple | None:
        """The fingerprint of its output folders there (None: no answer now). The
        window gets the one last heard, and a new one is asked for meanwhile."""
        if client.in_window():
            if self._asking.acquire(blocking=False):
                threading.Thread(target=self._listen, name="lagoon-follow", daemon=True).start()
            return self.heard
        try:
            self.heard = self.link.ask("signature", timeout=60.0)
        except (OSError, ValueError):
            return None
        return self.heard

    def _listen(self) -> None:
        try:
            self.signature()
        finally:
            self._asking.release()

    def close(self) -> None:
        """Not shown any more, or read again."""
        mirror.remove(Path(self.path))
        self.link.close()

    def read_ahead(self, seconds: float) -> None:
        """Ask for what a window draws at once and would have to wait for: where the
        results lie, the gauges, the spread of the free surface lines. No longer than
        so many seconds; what is left is asked for when it is drawn."""
        end = time.monotonic() + seconds
        wanted = [
            lambda d=d: d.bounds(0)
            for role, d in self.main_datasets().items()
            if role in ("free_surface", "bed", "volume", "amr") and len(d)
        ]
        wanted += [series.read_own for series in self.series.values()]
        for lines in self.profiles.values():
            count = len(lines.times)
            picks = np.unique(np.linspace(0, count - 1, min(count, 12)).round().astype(int))
            wanted += [lambda s=lines, t=float(lines.times[i]): s.at(t) for i in picks]
        for read in wanted:
            if time.monotonic() > end or not self.link.connection.alive:
                return
            try:
                read()
            except (OSError, ValueError, KeyError, IndexError):
                pass  # (said when it is drawn)


#: cases opened ahead of the window's asking for them (:func:`prepare`), and when
_PREPARED: dict[str, tuple[RemoteCase, float]] = {}
_LOCK = threading.Lock()
#: one that was not asked for since is not what lies there now
FRESH_SECONDS = 60.0
#: seconds :func:`prepare` reads ahead for the window
AHEAD_SECONDS = 20.0


def prepare(text: object, check: Callable[[], None] | None = None, alone: bool = False) -> str:
    """Connect and open a case, not in the window's thread; the next
    :func:`open_remote` of it returns at once. Returns its address, written in full.
    ``check`` is called now and then: when it raises, nobody waits any longer.
    ``alone``: not asked for by the user (:func:`~lagoonviz.core.remote.client.connect`)."""
    address = parse(text)
    box: dict[str, Any] = {}
    lock, left = threading.Lock(), threading.Event()

    def work() -> None:
        try:
            case = _open(address, alone)
            case.read_ahead(AHEAD_SECONDS)
        except BaseException as error:  # noqa: BLE001 (raised where it is waited for)
            box["error"] = error
            return
        with lock:
            box["case"] = case
            gone = left.is_set()
        if gone:
            case.close()

    if check is None:
        work()
    else:
        worker = threading.Thread(target=work, name="lagoon-remote-open", daemon=True)
        worker.start()
        while worker.is_alive():
            worker.join(0.1)
            try:
                check()
            except BaseException:
                client.stop_connecting(address)
                with lock:
                    left.set()
                    done = box.get("case")
                if done is not None:
                    done.close()
                raise
    if "error" in box:
        raise box["error"]
    with _LOCK:
        old = _PREPARED.get(str(address))
        _PREPARED[str(address)] = box["case"], time.monotonic()
    if old is not None:
        old[0].close()
    return str(address)


def is_prepared(text: object) -> bool:
    with _LOCK:
        found = _PREPARED.get(str(parse(text)))
    return (
        found is not None
        and found[0].link.connection.alive
        and time.monotonic() - found[1] < FRESH_SECONDS
    )


def open_remote(text: object) -> RemoteCase:
    """The case at an address. The window's thread does not wait for it: it is told
    that the case is on its way, and (``client.arrived``) when it is there."""
    address = parse(text)
    ready = is_prepared(address)
    with _LOCK:
        found = _PREPARED.pop(str(address), None)
    if ready and found is not None:
        return found[0]
    if found is not None:
        found[0].close()
    if client.in_window():
        _bring(address)
        raise RemoteError(f"connecting to {address.host}…")
    return _open(address)


_COMING: set[str] = set()


def _bring(address: Address) -> None:
    name = str(address)
    with _LOCK:
        if name in _COMING:
            return
        _COMING.add(name)

    def work() -> None:
        try:
            prepare(address)
        except (OSError, ValueError) as error:
            client.say(f"{address.name} could not be opened: {error}")
        else:
            if client.opened is not None:
                client.opened(name)
        finally:
            with _LOCK:
                _COMING.discard(name)

    threading.Thread(target=work, name="lagoon-remote-open", daemon=True).start()


def _open(address: Address, alone: bool = False) -> RemoteCase:
    connection = connect(address, again=alone)
    found = connection.call("open", path=address.folder)
    link = _Link(connection, int(found["case"]), address)
    try:
        return _case(address, link, found)
    except OSError:
        link.close()
        raise
    except (KeyError, TypeError, AttributeError) as error:
        link.close()
        raise RemoteError(f"{address.host} sent a case that does not read: {error}") from error


def _case(address: Address, link: _Link, found: dict) -> RemoteCase:
    folder = mirror.lay(address, found["name"], found["files"])
    if found["left_out"]:
        log.info("%s: not copied here (large): %s", address, ", ".join(found["left_out"]))
    case = RemoteCase(
        folder,
        print_interval=found["print_interval"],
        ctrl_solver=found["ctrl_solver"],
        setup_only=found["setup_only"],
        skipped=found["skipped"],
        coupled_offset=found["coupled_offset"],
        domains=found["domains"],
    )
    case.address, case.link, case.folder = address, link, found["path"]
    # (what its server took off the coordinates: its set-up is read here)
    case.origin = origin.Origin(*found.get("origin", (0.0, 0.0)))
    origin.keep(folder, case.origin)
    case.heard, case._asking = found["signature"], threading.Lock()
    link.origin = list(found["origin"])
    link.outputs = {f["key"]: (f["steps"], f["run_id"]) for f in found["datasets"]}
    if found["georef"] is not None:
        from lagoon_format.geo import Georef

        case.georef = Georef(**found["georef"])
    for facts in found["datasets"]:
        case.datasets[facts["key"]] = RemoteDataset(link, facts, folder / facts["folder"])
    for facts in found["datasets"]:
        made = case.datasets[facts["key"]]
        made.volume = case.datasets.get(facts["volume"])
        made.amr = case.datasets.get(facts["amr"])
    for facts in found["series"]:
        case.series[facts["key"]] = RemoteSeriesFile(link, facts, folder)
    for facts in found["profiles"]:
        case.profiles[facts["key"]] = RemoteProfileSet(link, facts, folder)
    return case
