# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""``lagoon serve --stdio``: LAGOON's core next to the data, without a window.

Started on a cluster by a LAGOON elsewhere, through that user's SSH
(:mod:`lagoonviz.core.remote`). It opens cases there, reads their frames and sends what
the views draw: surfaces, not volumes. It reads requests from stdin and answers on
stdout (:mod:`~lagoonviz.core.remote.protocol`); its log goes to stderr, which the
LAGOON that started it shows in its own. It listens on no port, writes no file, and
ends when the connection does.

Requests are worked on side by side by a few threads, so answers come out of order.
Only the methods in :data:`METHODS` of a case's datasets can be asked for.
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import signal
import socket
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

import lagoonviz
from lagoonviz.core.data.cutters import cut_apart
from lagoonviz.core.data.mesh import SurfaceMesh
from lagoonviz.core.remote import mirror, packing, protocol

log = logging.getLogger(__name__)

#: threads that work on requests, and the cores all of this may use (a login node is
#: shared with others); LAGOON_SERVE_WORKERS or --workers gives another number
WORKERS = 4
#: frames kept near the data, for when they are asked for again
CACHE_BYTES = 1 << 30
#: what a LAGOON elsewhere may call on a dataset; all of it only reads
METHODS = frozenset(
    {
        "read",
        "read_values",
        "sample_values",
        "bounds",
        "point_series",
        "smallest_cell_height",
        # volumes, cut here
        "read_slice",
        "read_cut",
        "read_iso",
        "read_iso_volume",
        "read_streamlines",
        "read_between",
        # solids and geo.dat
        "triangles",
        "plan_extent",
        "facts",
    }
)
#: seconds without a word from the LAGOON that started it (it says something every few
#: seconds) until the server ends: its computer sleeps, or the line broke unnoticed
SILENT_SECONDS = 300.0
#: seconds without a request until the frames kept here are let go
IDLE_SECONDS = 600.0
#: seconds a closed case can still be asked for: requests on their way when it was
#: read again are answered, not failed
GRACE = 30.0
#: at most this many values of a variable are sent to find its range over a run
SAMPLE_VALUES = 199_998


@dataclass(frozen=True)
class _ReadKey:
    """A frame in the server's cache."""

    case: int
    dataset: str
    method: str
    asked: str


class Server:
    """Answers the requests that come in on one stream, on another."""

    def __init__(self, reader: BinaryIO, writer: BinaryIO, workers: int = WORKERS):
        from lagoonviz.core.data.manager import FrameCache

        self.reader, self.writer = reader, writer
        self.cases: dict[int, Any] = {}
        #: what each was opened as (the processes that cut open it themselves)
        self.paths: dict[int, str] = {}
        self.cache = FrameCache(CACHE_BYTES)
        #: the arrays the other side has of the frames sent before
        self.memory = packing.Memory()
        self._opened = 0
        #: when the other side was heard last, and when it last asked for something
        self.heard = self.asked = time.monotonic()
        self._met = False
        self._running: dict[int, Future] = {}
        self._lock = threading.Lock()
        self._writing = threading.Lock()
        self._pool = ThreadPoolExecutor(max(1, workers), thread_name_prefix="lagoon-serve")

    # ------------------------------------------------------------- the conversation
    def run(self) -> None:
        """Until the stream ends or ``bye``."""
        with self._writing:
            protocol.write(self.writer, [protocol.GREETING])
        try:
            while (came := protocol.read(self.reader)) is not None:
                request = came[0]
                self.heard = time.monotonic()
                what, number = str(request.get("do", "")), int(request.get("id", 0))
                if what == "bye":
                    break
                if what == "ping":
                    self._pong()
                    continue
                if what == "cancel":
                    with self._lock:
                        waiting = self._running.get(int(request.get("of", 0)))
                    if waiting is not None:
                        waiting.cancel()
                    continue
                self.asked = self.heard
                with self._lock:
                    future = self._pool.submit(self._answer, number, what, request)
                    self._running[number] = future
                future.add_done_callback(lambda _f, n=number: self._forget(n))
        finally:
            self._pool.shutdown(wait=False, cancel_futures=True)

    def _pong(self) -> None:
        """A sign of life; not needed while an answer is on its way."""
        if self._writing.acquire(blocking=False):
            try:
                protocol.write(self.writer, protocol.encode({"pong": 1}))
            except (OSError, ValueError):
                pass  # (reading ends too)
            finally:
                self._writing.release()

    def watch(self, end: Callable[[str], None], tick: float = 5.0) -> None:
        """In a thread: ``end(why)`` when nobody is there any more, and the memory let
        go while nobody asks."""
        while True:
            time.sleep(tick)
            now = time.monotonic()
            if now - self.heard > SILENT_SECONDS:
                end(f"nothing heard for {now - self.heard:.0f} s")
                return
            if now - self.asked > IDLE_SECONDS:
                self._let_go()
                self.asked = now

    def _let_go(self) -> None:
        """The frames kept near the data."""
        self.cache = type(self.cache)(CACHE_BYTES)

    def _forget(self, number: int) -> None:
        with self._lock:
            self._running.pop(number, None)

    def _answer(self, number: int, what: str, request: dict) -> None:
        start = time.perf_counter()
        draft = None
        try:
            handler = getattr(self, f"do_{what}", None)
            if handler is None:
                raise ValueError(f"unknown request {what!r}")
            if not self._met and what != "hello":
                raise ValueError("say hello first")
            answer = {"id": number, "ok": handler(request)}
            if isinstance(answer["ok"], SurfaceMesh):
                chunks, draft = protocol.encode_frame(answer, self.memory, _scope(request))
            else:
                chunks = protocol.encode(answer)
        except Exception as error:  # noqa: BLE001 (told to the one who asked)
            log.debug("%s failed", what, exc_info=True)
            if isinstance(error, MemoryError):
                self._let_go()
                error = MemoryError(f"{socket.gethostname()} has not enough memory for this")
            elif isinstance(error, (TypeError, AttributeError)):  # not the same LAGOON?
                error = ValueError(
                    f"{error} (if the LAGOON on {socket.gethostname()} is older or newer "
                    "than yours: install the same one there)"
                )
            said = error.args[0] if error.args and isinstance(error, KeyError) else error
            problem = {"type": type(error).__name__, "message": str(said)}
            chunks = protocol.encode({"id": number, "error": problem})
        took = time.perf_counter() - start
        try:
            with self._writing:
                gone = self.memory.to_forget()
                if gone:
                    protocol.write(self.writer, protocol.encode({"forget": gone}))
                protocol.write(self.writer, chunks)
                if draft is not None:  # (in the order written: named only once it is there)
                    self.memory.sent(draft)
        except (OSError, ValueError):
            return  # nobody there any more: reading ends too
        log.debug("%s: %.0f ms, %.2f MB", what, 1e3 * took, protocol.size(chunks) / 1e6)

    # ------------------------------------------------------------- the requests
    def do_hello(self, request: dict) -> dict:
        """Both sides say who they are; the same LAGOON on both, or none."""
        mine = {
            "version": lagoonviz.__version__,
            "protocol": protocol.PROTOCOL,
            "host": socket.gethostname(),
            "python": sys.version.split()[0],
            "pid": os.getpid(),
        }
        theirs = (request.get("version"), request.get("protocol"))
        self._met = theirs == (mine["version"], mine["protocol"])
        return mine

    def do_open(self, request: dict) -> dict:
        """Open a case; what a LAGOON elsewhere needs to stand for it."""
        from lagoonviz.core.data.manager import case_signature
        from lagoonviz.core.data.reef3d import open_case

        path = _folder_of(str(request["path"]))
        case = open_case(path)
        with self._lock:
            self._opened += 1
            number = self._opened
            self.cases[number] = case
            self.paths[number] = str(path)
        found = {"case": number, "signature": case_signature(case.path)}
        # (again, after a lost connection: only whether it is still the same is asked)
        return found | (describe_case(case) if not request.get("again") else _outputs(case))

    def do_close(self, request: dict) -> None:
        number = int(request["case"])

        def drop() -> None:
            self.cases.pop(number, None)
            self.paths.pop(number, None)
            self.cache.drop_case(number)  # type: ignore[arg-type]

        later = threading.Timer(GRACE, drop)
        later.daemon = True
        later.start()

    def _case(self, request: dict):
        case = self.cases.get(int(request["case"]))
        if case is None:
            raise ValueError("this case is not open there any more: reload it")
        return case

    def do_read(self, request: dict) -> Any:
        """``case.datasets[dataset].method(*args, **kwargs)``."""
        case = self._case(request)
        name, method = str(request["dataset"]), str(request["method"])
        if method not in METHODS:
            raise ValueError(f"{method!r} cannot be asked for")
        dataset = case.datasets.get(name)
        if dataset is None:
            raise KeyError(f"no dataset {name!r}")
        args, kwargs = list(request.get("args", [])), dict(request.get("kwargs", {}))
        key = _ReadKey(int(request["case"]), name, method, repr((args, kwargs)))
        found = self.cache.get(key)  # type: ignore[arg-type]
        if found is not None:
            return found
        found = None
        if method in ("read_iso", "read_iso_volume"):
            # a large volume: in a process of its own, as for a case opened here
            found = cut_apart(self.paths.get(key.case, ""), dataset, method, *args, **kwargs)
        if found is None:
            found = getattr(dataset, method)(*args, **kwargs)
        if isinstance(found, SurfaceMesh):
            self.cache.put(key, found)  # type: ignore[arg-type]
        elif method == "sample_values" and found is not None:
            found = _thinned(np.asarray(found))
        return found

    def do_series(self, request: dict) -> dict:
        table = self._case(request).series[str(request["key"])].read_own()
        return {
            "time": np.asarray(table.time),
            "columns": {name: np.asarray(v) for name, v in table.columns.items()},
            "units": dict(table.units),
            "locations": dict(table.locations),
        }

    def do_profile(self, request: dict) -> dict:
        """The free surface lines of one output."""
        profiles = self._case(request).profiles[str(request["key"])]
        found = profiles.at(float(profiles.times[int(request["index"])]))
        lines = [
            (n, line.y, np.asarray(line.x), np.asarray(line.eta), line.theory, line.axis, line.path)
            for n, line in found.lines.items()
        ]
        return {"time": float(found.time), "lines": lines}

    def do_signature(self, request: dict) -> tuple:
        from lagoonviz.core.data.manager import case_signature

        return case_signature(self._case(request).path)


def _folder_of(text: str) -> Path:
    """The folder an address names here: ``~``, ``~somebody`` and ``$SCRATCH`` as this
    computer knows them."""
    from lagoonviz.core.coupling import model_folders

    # ($SCRATCH/run was written as a folder in the home folder: user@host:$SCRATCH/run)
    plain = text[2:] if text.startswith("~/$") else text
    wide = os.path.expandvars(plain.removeprefix("/") if plain.startswith("/$") else plain)
    if "$" in wide and wide.startswith("$"):
        name = wide.split("/")[0]
        raise FileNotFoundError(f"{name} is not set on {socket.gethostname()} (for programs)")
    path = Path(wide).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"there is no {path} on {socket.gethostname()}")
    models = model_folders(path) if path.is_dir() else []
    if models:
        raise ValueError(
            f"{path.name} is a coupled run: open its models one by one, "
            + ", ".join(f"{path}/{m.name}" for m in models)
        )
    return path


def _outputs(case) -> dict:
    """The outputs of each dataset: whether a case is the one opened before."""
    return {
        "outputs": {
            key: (np.asarray(d.steps, np.int64), d.run_id) for key, d in case.datasets.items()
        },
        "origin": list(case.origin.shift),
    }


def _scope(request: dict) -> tuple:
    """What a frame asked for is a frame of: the same surface at other times."""
    method, args = str(request.get("method")), list(request.get("args", []))
    options = request.get("kwargs", {})
    # (a surface's points are the same whatever variables are read with them)
    rest = options if method == "read" else (args[1:], options)
    return (request.get("case"), request.get("dataset"), method, repr(rest))


# ------------------------------------------------------------------ descriptions
def _thinned(values: np.ndarray) -> np.ndarray:
    """Values for a colour range: some spread over all, with the lowest and highest."""
    values = values.ravel()
    values = values[np.isfinite(values)] if values.dtype.kind == "f" else values
    if values.size <= SAMPLE_VALUES:
        return values
    step = -(-values.size // SAMPLE_VALUES)
    return np.concatenate([values[::step], [values.min(), values.max()]]).astype(values.dtype)


def describe_case(case) -> dict:
    """What there is in a case, and its small input files."""
    from lagoonviz.core.data.background import stored_georef

    files, left_out = mirror.collect(Path(case.path))
    georef = stored_georef(case)
    return {
        "name": Path(case.path).resolve().name,
        "path": str(case.path),
        "datasets": [describe_dataset(case, d) for d in case.datasets.values()],
        "print_interval": case.print_interval,
        "ctrl_solver": case.ctrl_solver,
        "setup_only": case.setup_only,
        "skipped": list(case.skipped),
        "coupled_offset": case.coupled_offset,
        "domains": {run: tuple(box) for run, box in case.domains.items()},
        "georef": None if georef is None else _georef(georef),
        "origin": list(case.origin.shift),
        "series": [
            {
                "key": key,
                "file": _within(case, item.path),
                "solver": item.solver,
                "group": item.group,
                "name": item.name,
                "label": item.label,
                "written": item.written(),
            }
            for key, item in case.series.items()
        ],
        "profiles": [
            {
                "key": key,
                "folder": _within(case, item.folder),
                "solver": item.solver,
                "label": item.label,
                "times": np.asarray(item.times, np.float64),
                "ys": dict(item.ys),
                "axis": item.axis,
                "averaged": item.averaged,
                "written": item.written_span(),
            }
            for key, item in case.profiles.items()
        ],
        "files": files,
        "left_out": left_out,
    }


def describe_dataset(case, dataset) -> dict:
    """What a dataset is, without reading a frame of it."""
    from lagoonviz.core.data.reef3d import _flume

    own = dataset.own_times
    return {
        "key": dataset.key,
        "solver": dataset.solver,
        "role": dataset.role,
        "kind": dataset.kind,
        "components": {name: int(n) for name, n in dataset.components.items()},
        "label": dataset.label,
        "variable": dataset.default_variable(),
        "folder": _within(case, dataset.folder),
        "steps": np.asarray(dataset.steps, np.int64),
        "times": None if own is None else np.asarray(own, np.float64),
        "written": dataset.written_span(),
        "run_id": dataset.run_id,
        "run_started": dataset.run_started,
        "earlier_run": bool(dataset.earlier_run),
        "derived": bool(getattr(dataset, "derived", False)),
        # the output another is made of (CFD's bed of its volume): its key
        "volume": _key_of(case, getattr(dataset, "volume", None)),
        "amr": _key_of(case, getattr(dataset, "amr", None)),
        "points": dataset.points_per_frame(),
        "surface_points": dataset.surface_points(),
        "coarse_iso": bool(getattr(dataset, "coarse_iso", False)),
        "flume": bool(_flume(dataset)),
    }


def _key_of(case, dataset) -> str | None:
    if dataset is None:
        return None
    return next((key for key, d in case.datasets.items() if d is dataset), None)


def _within(case, path) -> str:
    """A path as seen from the case folder, else its name."""
    path = Path(path)
    try:
        return path.relative_to(case.path).as_posix()
    except ValueError:
        return path.name


def _georef(georef) -> dict:
    return {
        "crs": georef.crs,
        "origin": georef.origin,
        "rotation_deg": georef.rotation_deg,
        "vertical_datum": georef.vertical_datum,
        "z_offset": georef.z_offset,
    }


# ------------------------------------------------------------------ the program
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lagoon serve",
        description="LAGOON next to the data, for a LAGOON on another computer, which "
        "starts it over SSH (File > Open case on another computer). It needs no window.",
    )
    parser.add_argument(
        "--stdio", action="store_true", help="talk over stdin and stdout (the only way there is)"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=_workers(),
        help=f"threads that read, and the cores used at most (default {WORKERS})",
    )
    parser.add_argument("--verbose", action="store_true", help="log every request")
    args = parser.parse_args(argv)
    if not args.stdio:
        parser.error("it is started by the LAGOON on your own computer, as: lagoon serve --stdio")
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(name)s %(levelname)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )
    reader, writer = _own_streams()
    _keep_to(args.workers)
    server = Server(reader, writer, args.workers)
    log.info("LAGOON %s on %s", lagoonviz.__version__, socket.gethostname())
    for name in ("SIGTERM", "SIGHUP"):  # (a cluster's housekeeping: nothing left behind)
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: _leave("stopped"))
    threading.Thread(target=server.watch, args=(_leave,), daemon=True).start()
    try:
        server.run()
    except BaseException as error:  # noqa: BLE001 (whatever it is, it ends here)
        _leave(f"the connection ended: {error}")
    _leave("")


def _leave(why: str) -> None:
    if why:
        log.info("%s", why)
    # at once, whatever is still being read: nobody waits for it, and a login node is
    # no place to go on working for nobody
    _stop_processes()
    sys.stderr.flush()
    os._exit(0)


def _workers() -> int:
    raw = os.environ.get("LAGOON_SERVE_WORKERS", "").strip()
    return max(1, int(raw)) if raw.isdigit() else WORKERS


def _keep_to(cores: int) -> None:
    """Use at most so many of the computer's cores (some, not always the first): parts
    of the reading, and libraries under it, otherwise start a thread on every one."""
    if not hasattr(os, "sched_setaffinity"):
        return  # (not Linux)
    try:
        allowed = sorted(os.sched_getaffinity(0))
        if len(allowed) > max(1, cores):
            os.sched_setaffinity(0, random.sample(allowed, max(1, cores)))
    except OSError:
        pass


def _own_streams() -> tuple[BinaryIO, BinaryIO]:
    """stdin and stdout kept for the conversation alone: anything else in this process
    (or one it starts) that prints goes to stderr, and reads nothing."""
    sys.stdout.flush()
    reader = os.fdopen(os.dup(0), "rb")
    writer = os.fdopen(os.dup(1), "wb")
    nothing = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nothing, 0)
    os.close(nothing)
    os.dup2(2, 1)
    if os.name == "nt":
        import msvcrt

        for stream in (reader, writer):
            msvcrt.setmode(stream.fileno(), os.O_BINARY)
    return reader, writer


def _stop_processes() -> None:
    import multiprocessing

    for child in multiprocessing.active_children():
        child.terminate()


if __name__ == "__main__":
    raise SystemExit(main())
