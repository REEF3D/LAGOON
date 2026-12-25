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
from pathlib import Path
from typing import Any

import numpy as np

from lagoonviz.core.data import origin
from lagoonviz.core.data.mesh import SurfaceMesh
from lagoonviz.core.data.profiles import Profile, ProfileLine, ProfileSet
from lagoonviz.core.data.reef3d import Case, Dataset, Frame, SolidDataset
from lagoonviz.core.data.series import SeriesFile, TimeSeries
from lagoonviz.core.remote import Address, RemoteError, mirror, parse
from lagoonviz.core.remote.client import Connection, connect

log = logging.getLogger(__name__)


class _Link:
    """An open case on a server."""

    def __init__(self, connection: Connection, number: int):
        self.connection = connection
        self.number = number

    def ask(self, what: str, timeout: float | None = None, **arguments: Any) -> Any:
        return self.connection.call(what, timeout, case=self.number, **arguments)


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
        with self._lock:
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

    def signature(self) -> tuple | None:
        """The fingerprint of its output folders there (None: no answer now)."""
        try:
            return self.link.ask("signature", timeout=10.0)
        except (OSError, ValueError):
            return None

    def close(self) -> None:
        """Not shown any more, or read again."""
        mirror.remove(Path(self.path))
        if self.link.connection.alive:
            try:
                self.link.connection.request("close", case=self.link.number)
            except OSError:
                pass


#: cases opened ahead of the window's asking for them (:func:`prepare`)
_PREPARED: dict[str, RemoteCase] = {}
_LOCK = threading.Lock()


def prepare(text: object) -> str:
    """Connect and open a case in this thread; the next :func:`open_remote` of it
    returns at once. Returns its address, written in full."""
    address = str(parse(text))
    case = _open(parse(text))
    with _LOCK:
        old, _PREPARED[address] = _PREPARED.get(address), case
    if old is not None:
        old.close()
    return address


def open_remote(text: object) -> RemoteCase:
    """The case at an address."""
    address = parse(text)
    with _LOCK:
        case = _PREPARED.pop(str(address), None)
    return case if case is not None and case.link.connection.alive else _open(address)


def _open(address: Address) -> RemoteCase:
    connection = connect(address)
    found = connection.call("open", path=address.folder)
    link = _Link(connection, int(found["case"]))
    try:
        return _case(address, link, found)
    except (KeyError, TypeError, AttributeError) as error:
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
