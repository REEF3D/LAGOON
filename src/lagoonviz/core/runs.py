# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Running REEF3D cases from LAGOON: the queue of the Run mode (no Qt).

A :class:`RunQueue` holds the runs (:class:`Job`) of this Mac and starts them up to
its cores, in their order: DIVEMesh first when the case's grid is missing or older
than its control.txt, then REEF3D with ``mpirun -np M 10``. A run is a small shell
script started in a session of its own, its output in ``<case>/LAGOON_Run/run.log``
and its exit code in ``LAGOON_Run/exit``: it goes on when LAGOON closes and is found
again when LAGOON opens (the queue is saved in LAGOON's application data folder).
How a running case is going comes from its run log and main log
(:func:`lagoonviz.core.run_monitor.run_status`)::

    queue = RunQueue.load()
    job = queue.add("~/runs/flume")
    queue.step()            # start what fits, follow what runs (the Run mode: every 2 s)
    job.state, queue.progress(job).fraction, queue.log_tail(job)
    queue.stop(job)         # told to end; the next steps see it ended (or kill it)

A coupled run (core.coupling: a folder with one case folder per model, B 92 62) is one
job: its models' grids, then all of them side by side in one mpirun; how it goes is that
of the model that takes its waves from the others.

Runs can wait for a time of the day (:meth:`RunQueue.start_at`, :meth:`RunQueue.only_between`),
end once they have settled (:meth:`RunQueue.until_steady`, core.steady) and go on later from
the checkpoint REEF3D leaves (:meth:`RunQueue.go_on`).

What it keeps to:

- **One queue, several windows.** Every change is made under a lock on the queue's
  file, on the file as it is now: two LAGOON windows show the same queue and never
  start a run twice.
- **Only its own processes.** A run is known by a token on its command line, not by
  its process number alone, which another program may have after a restart: that one
  is never taken for the run, and never stopped.
- **This run's numbers.** Logs of an earlier run in the folder are not shown as this
  one's.
- **The files as they are when it starts** (M 10, the solver, the grid), not as they
  were when the case was added.
- **Nothing slow under the lock**: the checks before a start and the logs are read
  outside of it (the Run mode steps in a thread).

**Post-processing.** With ``queue.post_after`` a run that is done is analysed at once
(:mod:`lagoonviz.core.nwt`: wave spectra, reflection, spurious waves; pictures of the
3D view) as ``queue.recipe`` says, by ``lagoon-post`` in a process of its own: one at a
time for all windows, at a low priority, and ended when it takes longer than
:data:`POST_LIMIT`. :meth:`RunQueue.post_process` does it for any run with results::

    queue.set_post(Recipe(times=[20, "end"]), after=True)
    queue.add_finished("~/runs/from_the_cluster")     # it ran elsewhere: not started
    queue.result(job).reflection["Kr"]                # when job.post is "done"

The programs are found once (:func:`find_programs`): a setting, the environment
(``LAGOON_REEF3D``, ``LAGOON_MPIRUN``, ``LAGOON_DIVEMESH``), the PATH, then the usual
places (a source build in ``~/Codelite``, Homebrew's ``/opt/homebrew/bin``), as a Mac
app started from the Finder has a short PATH.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from lagoonviz.core.builds import builds
from lagoonviz.core.coupling import coupled_above, model_folders, read_coupled
from lagoonviz.core.divemesh_run import find_divemesh
from lagoonviz.core.nwt import POST_FOLDER, RESULT_FILE, Recipe, Result, read_result

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None

log = logging.getLogger(__name__)

#: the folder in a case that the run's script, output and exit code go to
RUN_FOLDER = "LAGOON_Run"
#: the states of a run, in the order of the Run mode's columns
STATES = ("waiting", "running", "done", "failed", "stopped")
#: the columns of the Run mode: their states
COLUMNS = {
    "Waiting": ("waiting",),
    "Running": ("running",),
    "Done": ("done",),
    "Needs a look": ("failed", "stopped"),
}

REEF3D_NAMES = ("REEF3D", "reef3d")
#: a run told to stop that has not ended after this is killed [s]
STOP_GRACE = 10.0
#: a run is not started with less than this free on its disk, and a running one warns
#: below the second [bytes]
DISK_NEEDED, DISK_LOW = 200e6, 2e9
#: a post-processing that takes longer than this is ended [s]
POST_LIMIT = 3600.0
#: REEF3D's folder of checkpoints (P 48), the line that makes it keep one at the end of a
#: run, and the one that makes a run go on from it (gone again once the run has ended)
CHECKPOINTS = "REEF3D_Checkpoint"
KEEP = "P 48 0 1e9 // LAGOON: a checkpoint at the end, so that the run can go on later"
GO_ON = "// LAGOON: goes on from the checkpoint"
#: a run that saves where it is before it stops has so long for it [s]
SAVE_GRACE = 90.0
#: how often a running case is looked at whether it has settled [s]
LOOK_EVERY = 20.0
#: a campaign is held when this many of its runs in a row failed
FAILURES = 3
MPIRUN_PLACES = ("/opt/homebrew/bin", "/usr/local/bin", "/opt/local/bin", "/usr/bin")


# ======================================================================== programs
def _executable(path: str | Path | None) -> Path | None:
    if not path:
        return None
    found = Path(str(path)).expanduser()
    return found if found.is_file() and os.access(found, os.X_OK) else None


def find_reef3d(preferred: str | Path | None = None) -> Path | None:
    """The REEF3D program: ``preferred`` (a setting), ``LAGOON_REEF3D``, the PATH, then
    the newest one built from its source in the home folder (:mod:`lagoonviz.core.builds`)."""
    for given in (preferred, os.environ.get("LAGOON_REEF3D")):
        found = _executable(given)
        if found is not None:
            return found
    for name in REEF3D_NAMES:
        on_path = shutil.which(name)
        if on_path:
            return Path(on_path)
    return next(iter(builds()), None)


def find_mpirun(preferred: str | Path | None = None) -> Path | None:
    """mpirun: ``preferred``, ``LAGOON_MPIRUN``, the PATH, then Homebrew's and
    MacPorts' places."""
    for given in (preferred, os.environ.get("LAGOON_MPIRUN")):
        found = _executable(given)
        if found is not None:
            return found
    for name in ("mpirun", "mpiexec"):
        on_path = shutil.which(name)
        if on_path:
            return Path(on_path)
        for place in MPIRUN_PLACES:
            found = _executable(Path(place) / name)
            if found is not None:
                return found
    return None


@dataclass
class Programs:
    """The programs a run needs: REEF3D, DIVEMesh (for the grid) and mpirun."""

    reef3d: Path | None = None
    divemesh: Path | None = None
    mpirun: Path | None = None

    def missing(self, processes: int = 1, grid: bool = False) -> list[str]:
        """What a run of ``processes`` (with the grid to make: ``grid``) lacks."""
        out = []
        if self.reef3d is None:
            out.append("REEF3D")
        if grid and self.divemesh is None:
            out.append("DIVEMesh")
        if processes > 1 and self.mpirun is None:
            out.append("mpirun")
        return out


def find_programs(reef3d=None, divemesh=None, mpirun=None) -> Programs:
    """The programs, each from its setting if given, else found (see the module doc)."""
    return Programs(find_reef3d(reef3d), find_divemesh(divemesh), find_mpirun(mpirun))


@lru_cache(maxsize=8)
def _mpi_flags(mpirun: str) -> tuple[str, ...]:
    """What mpirun is told besides -np. Open MPI ties the ranks to cores counted from
    the first: two runs side by side would share the same ones (measured on Linux: two
    runs took 40 s instead of 15 s). LAGOON counts the cores itself, so: no tying."""
    try:
        done = subprocess.run(
            [mpirun, "--version"], capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return ()
    text = (done.stdout + done.stderr).lower()
    return ("--bind-to", "none") if "open mpi" in text or "open-mpi" in text else ()


# ======================================================================== this Mac
@dataclass
class Machine:
    """A computer that runs cases: its name, cores, memory and whether it has a GPU."""

    name: str = "This Mac"
    model: str = ""
    #: its physical cores: what mpirun will start processes on
    cores: int = 1
    #: of these the fast ones (Apple silicon: the performance cores); 0: all alike
    fast_cores: int = 0
    memory: float = 0.0  # bytes
    gpu: bool = False

    @property
    def usual_cores(self) -> int:
        """The cores used unless told otherwise: the fast ones. An MPI run waits for its
        slowest process, so one on an efficiency core slows them all."""
        return self.fast_cores or self.cores

    @classmethod
    def local(cls) -> Machine:
        cores = os.cpu_count() or 1
        model, memory, gpu, fast = "", 0.0, False, 0
        if sys.platform == "darwin":
            model = _sysctl("machdep.cpu.brand_string")
            memory = float(_sysctl("hw.memsize") or 0)
            gpu = model.startswith("Apple")  # Apple silicon: the Metal solvers
            cores = int(_sysctl("hw.physicalcpu") or cores)
            fast = int(_sysctl("hw.perflevel0.physicalcpu") or 0)
            name = "This Mac"
        else:
            name = "This computer"
            try:
                for line in Path("/proc/meminfo").read_text().splitlines():
                    if line.startswith("MemTotal:"):
                        memory = float(line.split()[1]) * 1024
                        break
            except (OSError, ValueError, IndexError):
                memory = 0.0
            try:
                text = Path("/proc/cpuinfo").read_text()
            except OSError:
                text = ""
            found = re.search(r"^model name\s*:\s*(.+)$", text, re.M)
            model = found.group(1).strip() if found else ""
            packages = re.findall(r"^physical id\s*:\s*(\d+)$", text, re.M)
            ids = re.findall(r"^core id\s*:\s*(\d+)$", text, re.M)
            if ids and len(ids) == len(packages):  # not the hyperthreads
                cores = len(set(zip(packages, ids, strict=True)))
        return cls(name, model, max(cores, 1), fast if 0 < fast < cores else 0, memory, gpu)

    def describe(self) -> str:
        parts = [f"{self.cores} cores"]
        if self.fast_cores:
            parts[0] += f" ({self.fast_cores} fast)"
        if self.memory:
            parts.append(f"{self.memory / 2**30:.0f} GB")
        if self.gpu:
            parts.append("GPU")
        return " · ".join(parts)


def _sysctl(name: str) -> str:
    try:
        done = subprocess.run(
            ["sysctl", "-n", name], capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip()


# ======================================================================== runs
class Facts(NamedTuple):
    """What the queue knows of a case from its files."""

    solver: str
    processes: int
    cells: int
    #: a coupled run (core.coupling): the folder in it that is followed, its module
    model: str = ""
    model_solver: str = ""


@dataclass
class Job:
    """A run in the queue: a case folder and how it is going."""

    case: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    name: str = ""
    solver: str = ""
    processes: int = 1
    cells: int = 0
    state: str = "waiting"
    #: why it failed or stopped, in words
    message: str = ""
    added: float = field(default_factory=time.time)
    started: float = 0.0
    ended: float = 0.0
    pid: int = 0
    exit_code: int | None = None
    #: on the run's command line: which process is this run (the number alone may be
    #: another program's after a restart)
    token: str = ""
    #: the run its folder's run log ended with before this one (its id): not this run
    before: str = ""
    #: when it was told to stop (0: it was not), and its processes then: [number, command]
    stopping: float = 0.0
    tree: list = field(default_factory=list)
    #: the simulation time and progress last seen (for a run no longer followed)
    time: float | None = None
    progress: float | None = None
    machine: str = "This Mac"
    #: the folder of the campaign it belongs to (core.run_sets; "": none)
    campaign: str = ""
    #: the post-processing: "" (none), "waiting", "running", "done" or "failed"
    post: str = ""
    post_message: str = ""
    post_pid: int = 0
    post_token: str = ""
    post_started: float = 0.0
    #: a coupled run (its folder has one per model, core.coupling): the model that is
    #: followed, the one that takes its waves from the others, and its module
    model: str = ""
    model_solver: str = ""
    #: not started before this time (0: when its turn comes)
    not_before: float = 0.0
    #: ended once its gauges and forces change by less than this [%] (core.steady; 0: it
    #: runs to its end), and what that found
    steady: float = 0.0
    settled: str = ""
    #: told to stop, it first saves where it is (a checkpoint, P 48)
    saving: bool = False

    @property
    def folder(self) -> Path:
        return Path(self.case)

    @property
    def results(self) -> Path:
        """The case folder whose logs, gauges and results count: the job's own, that of
        the model followed in a coupled run."""
        return self.folder / self.model if self.model else self.folder

    @property
    def facts(self) -> Facts:
        return Facts(self.solver, self.processes, self.cells, self.model, self.model_solver)

    def take(self, facts: Facts) -> None:
        self.solver, self.processes, self.cells, self.model, self.model_solver = facts

    @property
    def run_folder(self) -> Path:
        return self.folder / RUN_FOLDER

    @property
    def can_go_on(self) -> bool:
        """Whether REEF3D left a checkpoint in its folder to go on from."""
        return not self.model and (self.folder / CHECKPOINTS / "latest").is_file()

    @property
    def log(self) -> Path:
        return self.run_folder / "run.log"

    @property
    def mark(self) -> str:
        """What tells the run's process from others: on its command line."""
        return self.token or str(self.run_folder / "run.sh")

    @property
    def column(self) -> str:
        return next(c for c, states in COLUMNS.items() if self.state in states)


def default_store() -> Path:
    """Where the queue is kept: ``LAGOON_RUNS``, else LAGOON's application data
    (``~/Library/Application Support/LAGOON/runs.json`` on a Mac)."""
    given = os.environ.get("LAGOON_RUNS")
    if given:
        return Path(given).expanduser()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "LAGOON" / "runs.json"
    if sys.platform.startswith("win"):
        return Path(os.environ.get("APPDATA", Path.home())) / "LAGOON" / "runs.json"
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "lagoon" / "runs.json"


class RunQueue:
    """The runs of this Mac (module doc). ``store``: the JSON file it is kept in, with a
    lock file beside it. Another window's changes are taken in place: a :class:`Job` got
    from the queue stays that run's."""

    #: who works with the queue here, for the campaigns only one program lets go on
    program = "LAGOON"

    def __init__(
        self,
        store: str | Path | None = None,
        programs: Programs | None = None,
        machine: Machine | None = None,
    ) -> None:
        self.store = Path(store).expanduser() if store else default_store()
        self.programs = programs or find_programs()
        self.machine = machine or Machine.local()
        self.jobs: list[Job] = []
        self.paused = False
        #: no run is started before this time (0: at once), and only between these times
        #: of the day [minutes after midnight] ([]: at any time)
        self.not_before = 0.0
        self.hours: list[int] = []
        #: a single run leaves a checkpoint at its end, so that it can go on (P 48)
        self.keep_checkpoints = True
        self._awake: subprocess.Popen | None = None
        self._looked: dict[str, float] = {}
        #: the campaigns that look for a goal: how many runs the last step added (0: it
        #: has ended); taken out by who has told of it
        self.goals: dict[str, int] = {}
        self._no_goal: set[str] = set()  # campaigns without one, or whose has ended
        #: how many cores the runs may take together (None: the Mac's usual_cores)
        self.core_limit: int | None = None
        #: campaigns (their folders) of which no run is started, and why
        self.held: dict[str, str] = {}
        #: of those, the ones that only the program which holds them lets go on
        self.held_by: dict[str, str] = {}
        self._released: dict[str, float] = {}  # when one was last let go on
        #: why no waiting run starts, in words ("" when nothing is wrong)
        self.blocked = ""
        #: post-process every run when it is done, and how
        self.post_after = False
        self.recipe = Recipe()
        #: the jobs whose post-processing ended in the last :meth:`step`
        self.posted: list[Job] = []
        self._status: dict[str, object] = {}
        self._posts: dict[str, subprocess.Popen] = {}
        self._process: dict[str, subprocess.Popen] = {}
        self._facts: dict[str, tuple] = {}
        self._seen: tuple | None = None  # the file as last read or written
        self._guard = threading.RLock()
        self._depth = 0

    # --------------------------------------------------------------- saving
    @classmethod
    def load(cls, store: str | Path | None = None, **kwargs) -> RunQueue:
        queue = cls(store, **kwargs)
        with queue._locked(write=False):
            pass
        return queue

    @property
    def cores(self) -> int:
        """The cores the runs may take together."""
        limit = self.core_limit or self.machine.usual_cores
        return max(1, min(limit, self.machine.cores))

    def save(self) -> None:
        """Write the queue as it is here (the methods save by themselves)."""
        with self._locked(read=False):
            pass

    @contextmanager
    def _locked(self, read: bool = True, write: bool = True):
        """The queue to oneself: other windows wait, the file is read if another one has
        changed it, and written at the end."""
        with self._guard:
            if self._depth:  # within another change
                yield
                return
            self.store.parent.mkdir(parents=True, exist_ok=True)
            handle = self._file_lock()
            self._depth = 1
            try:
                if read:
                    self._read()
                yield
                if write:
                    self._write()
            finally:
                self._depth = 0
                if handle is not None:
                    handle.close()  # (lets the lock go)

    def _file_lock(self, patience: float = 10.0):
        if fcntl is None:
            return None
        handle = open(self.store.with_suffix(".lock"), "a")  # noqa: SIM115 - held by the caller
        start = time.monotonic()
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return handle
            except BlockingIOError:
                if time.monotonic() - start > patience:
                    handle.close()
                    raise TimeoutError(
                        "the queue of runs is held by another LAGOON window that does not answer"
                    ) from None
                time.sleep(0.02)
            except OSError:  # a disk without locks: alone, as before
                return handle

    def _stamp(self) -> tuple | None:
        try:
            stat = self.store.stat()
        except OSError:
            return None
        return stat.st_mtime_ns, stat.st_size, stat.st_ino

    def _read(self) -> None:
        stamp = self._stamp()
        if stamp is None or stamp == self._seen:
            return
        data = self._parse(self.store)
        if data is None:  # cut short or edited by hand: kept aside, the last good one read
            aside = self.store.with_name(f"{self.store.stem}-damaged-{int(time.time())}.json")
            shutil.copy2(self.store, aside)
            log.warning("%s is damaged: kept as %s", self.store, aside.name)
            data = self._parse(self.store.with_suffix(".bak")) or {}
        known = Job.__dataclass_fields__
        mine = {job.id: job for job in self.jobs}
        jobs = []
        for entry in data.get("jobs", []):
            if not isinstance(entry, dict) or not isinstance(entry.get("case"), str):
                continue
            values = {k: v for k, v in entry.items() if k in known}
            if values.get("state") not in STATES:
                values["state"] = "failed"
            job = mine.get(values.get("id"))
            if job is None:
                job = Job(**values)
            else:
                for key, value in values.items():
                    setattr(job, key, value)
            jobs.append(job)
        self.jobs = jobs
        self.paused = bool(data.get("paused", False))
        clock = data.get("clock") if isinstance(data.get("clock"), dict) else {}
        try:
            self.not_before = float(clock.get("not_before", 0.0))
            self.hours = [int(m) % 1440 for m in clock.get("hours", [])][:2]
        except (TypeError, ValueError):
            self.not_before, self.hours = 0.0, []
        self.hours = self.hours if len(self.hours) == 2 else []
        self.keep_checkpoints = bool(data.get("checkpoints", True))
        campaigns = data.get("campaigns")
        campaigns = campaigns if isinstance(campaigns, dict) else {}
        self.held = {f: str(c["held"]) for f, c in campaigns.items() if c.get("held")}
        self.held_by = {f: str(campaigns[f]["by"]) for f in self.held if campaigns[f].get("by")}
        self._released = {f: float(c.get("released") or 0.0) for f, c in campaigns.items()}
        post = data.get("post") if isinstance(data.get("post"), dict) else {}
        self.post_after = bool(post.get("after", False))
        try:
            self.recipe = Recipe.from_dict(post.get("recipe") or {}).check()
        except (ValueError, TypeError):
            log.warning("the post-processing's settings do not read: the usual ones")
            self.recipe = Recipe()
        limit = data.get("cores")
        self.core_limit = limit if isinstance(limit, int) and limit > 0 else None
        self._seen = stamp

    @staticmethod
    def _parse(path: Path) -> dict | None:
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) and isinstance(data.get("jobs"), list) else None

    def _write(self) -> None:
        campaigns = dict.fromkeys(j.campaign for j in self.jobs if j.campaign)
        # (one that another program holds stays so when its runs are taken out and come back)
        self.held_by = {f: by for f, by in self.held_by.items() if f in self.held}
        for folder in self.held_by:
            if Path(folder).is_dir():
                campaigns.setdefault(folder)
        self.held = {f: why for f, why in self.held.items() if f in campaigns}
        self.held_by = {f: by for f, by in self.held_by.items() if f in campaigns}
        data = {
            "version": 2,
            "paused": self.paused,
            "clock": {"not_before": self.not_before, "hours": self.hours},
            "checkpoints": self.keep_checkpoints,
            "cores": self.core_limit,
            "campaigns": {
                f: {"held": self.held.get(f, ""), "released": self._released.get(f, 0.0)}
                | ({"by": self.held_by[f]} if f in self.held_by else {})
                for f in campaigns
                if f in self.held or f in self._released
            },
            "post": {"after": self.post_after, "recipe": self.recipe.to_dict()},
            "jobs": [asdict(j) for j in self.jobs],
        }
        text = json.dumps(data, indent=1)
        if self.store.is_file():
            if self._seen is not None and self.store.read_text() == text:
                return
            if self._parse(self.store) is not None:  # the last good one, beside it
                shutil.copy2(self.store, self.store.with_suffix(".bak"))
        temporary = self.store.with_suffix(".tmp")
        with open(temporary, "w") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(self.store)
        self._seen = self._stamp()

    # --------------------------------------------------------------- the jobs
    def add(self, case: str | Path, name: str = "") -> Job:
        """A case folder at the end of the queue (its name, solver, processes and grid
        from its files). One card per folder: a case waiting or running stays where it
        is, one that has run waits again."""
        from lagoonviz.core.remote import refuse_to_write

        folder = run_folder_of(case)
        refuse_to_write(folder / "ctrl.txt")  # (a case on another computer runs there)
        if not (folder / "ctrl.txt").is_file() and not model_folders(folder):
            raise FileNotFoundError(f"{folder} has no ctrl.txt")
        facts = self._case_facts(folder)
        with self._locked():
            known = self.of_case(folder)
            if known is not None:
                if known.state not in ("waiting", "running"):
                    self.retry(known)
                return known
            job = Job(
                str(folder),
                name=name or folder.name,
                machine=self.machine.name,
            )
            job.take(facts)
            self.jobs.append(job)
        return job

    def add_finished(self, case: str | Path) -> Job:
        """A case that has run already, here or on another computer, into the queue as
        done: it is not started, only there to be post-processed and compared. One that
        is in the queue stays as it is. ``ValueError`` without results in the folder."""
        from lagoonviz.core.remote import refuse_to_write

        folder = run_folder_of(case)
        known = self.of_case(folder)
        if known is not None:
            return known
        refuse_to_write(folder / "ctrl.txt")
        if not (folder / "ctrl.txt").is_file() and not model_folders(folder):
            raise FileNotFoundError(f"{folder} has no ctrl.txt")
        if not has_results(folder):
            raise ValueError(f"{folder.name} has no results (REEF3D_… folders)")
        with self._locked():
            for job in self.add_many([folder]):
                try:
                    last = max(p.stat().st_mtime for p in job.results.glob("REEF3D_*"))
                except (OSError, ValueError):
                    last = time.time()
                job.state, job.progress, job.ended = "done", 1.0, last
                job.message = "run elsewhere"
                self._post_there(job)
        return self.of_case(folder)

    def add_many(self, cases, campaign: str | Path = "") -> list[Job]:
        """Several new case folders at the end of the queue, in their order (the runs of
        a campaign: its folder)."""
        jobs = []
        for case in cases:
            folder = Path(case).expanduser().resolve()
            job = Job(
                str(folder),
                name=folder.name,
                machine=self.machine.name,
                campaign=str(Path(campaign).expanduser().resolve()) if campaign else "",
            )
            job.take(self._case_facts(folder))
            jobs.append(job)
        with self._locked():
            there = {j.case for j in self.jobs}
            jobs = [j for j in jobs if j.case not in there]
            self.jobs = self.jobs + jobs
        return jobs

    def open_campaign(self, folder: str | Path) -> list[Job]:
        """The runs of a campaign's folder that are not in the queue: those that have
        finished as done, the others waiting. A campaign that was not in the queue is
        held, so that nothing starts before it is let go on."""
        from lagoonviz.core.run_sets import campaign_runs

        folder = Path(folder).expanduser().resolve()
        runs = campaign_runs(folder)
        with self._locked():
            known = str(folder) in self.campaigns()
            there = {j.case for j in self.jobs}
            new = [r for r in runs if str(r) not in there]
            jobs = self.add_many(new, folder)
            for job in jobs:
                exit_file = job.run_folder / "exit"
                try:
                    code = int(exit_file.read_text().split()[0])
                    job.started = (job.run_folder / "run.sh").stat().st_mtime
                    job.ended = max(exit_file.stat().st_mtime, job.started)
                except (OSError, ValueError, IndexError):
                    job.started = job.ended = 0.0
                    continue  # not run yet, or interrupted
                if code == 0:
                    job.state, job.exit_code, job.progress = "done", 0, 1.0
                    self._post_there(job)
                else:
                    job.started = job.ended = 0.0
            if not known and any(j.state == "waiting" for j in jobs):
                self.held.setdefault(str(folder), "opened")
        return jobs

    def campaigns(self) -> dict[str, list[Job]]:
        """The runs in the queue by campaign (its folder), in the queue's order."""
        out: dict[str, list[Job]] = {}
        for job in self.jobs:
            if job.campaign:
                out.setdefault(job.campaign, []).append(job)
        return out

    def together(self):
        """Several changes written as one: ``with queue.together(): ...``."""
        return self._locked()

    def _case_facts(self, folder: Path) -> Facts:
        """What there is to know of a case, read again when its files change."""
        from lagoonviz.core.data.setup import read_setup

        stamps = []
        models = model_folders(folder)
        for path in [p / n for p in models or [folder] for n in ("ctrl.txt", "control.txt")]:
            try:
                stat = path.stat()
                stamps.append((str(path), stat.st_mtime_ns, stat.st_size))
            except OSError:
                stamps.append(None)
        kept = self._facts.get(str(folder))
        if kept is not None and kept[0] == stamps:
            return kept[1]
        if models:
            coupled = read_coupled(folder)
            main = coupled.main
            facts = Facts(
                coupled.label, coupled.processes, coupled.cell_count, main.name, main.solver
            )
        else:
            setup = read_setup(folder)
            processes = max(setup.ctrl.int("M 10", 1), 1) if setup.ctrl else 1
            cells = 0
            if setup.cells is not None:
                nx, ny, nz = setup.cells
                cells = int(nx * ny * (1 if setup.solver == "SFLOW" else nz))
            facts = Facts(setup.solver, processes, cells)
        self._facts[str(folder)] = (stamps, facts)
        return facts

    def get(self, job_id: str) -> Job | None:
        return next((j for j in self.jobs if j.id == job_id), None)

    def of_case(self, folder: str | Path) -> Job | None:
        """The run of a case folder, if it is in the queue."""
        return next((j for j in self.jobs if j.case == str(folder)), None)

    def remove(self, job: Job) -> None:
        """Out of the queue; its files stay. A running one has to be stopped first."""
        with self._locked():
            if job.state == "running":
                raise ValueError(f"{job.name} is running: stop it first")
            self._drop_post(job)
            self.jobs = [j for j in self.jobs if j.id != job.id]
        self._status.pop(job.id, None)

    def clear_done(self, campaign: str = "") -> int:
        """The finished runs out of the queue (their files stay), or only those of a
        campaign; how many. A campaign that still goes on keeps its finished ones, and a
        run stays until its post-processing has ended."""
        with self._locked():
            going = {j.campaign for j in self.jobs if j.state in ("waiting", "running")} - {""}
            before = len(self.jobs)
            self.jobs = [
                j
                for j in self.jobs
                if j.state != "done"
                or j.post in ("waiting", "running")
                or j.campaign in going
                or (campaign and j.campaign != campaign)
            ]
            return before - len(self.jobs)

    def move(self, job: Job, to: int) -> None:
        """A waiting run to the place ``to`` (0: the next) among the waiting ones."""
        with self._locked():
            waiting = [j for j in self.jobs if j.state == "waiting"]
            if job not in waiting:
                return
            places = [i for i, j in enumerate(self.jobs) if j.state == "waiting"]
            waiting.remove(job)
            waiting.insert(max(0, min(to, len(waiting))), job)
            for place, one in zip(places, waiting, strict=True):
                self.jobs[place] = one

    def retry(self, job: Job) -> None:
        """A run that has ended back in the queue, at its end."""
        with self._locked():
            if job.state in ("running", "waiting"):
                return
            _no_more_going_on(job.folder)  # (from the beginning)
            self._again(job)
        self._status.pop(job.id, None)

    def go_on(self, job: Job, end: float | None = None) -> None:
        """A run that has ended back in the queue, to go on from REEF3D's checkpoint, to
        the simulated time ``end`` (written into N 41). ValueError when it cannot."""
        if job.state in ("running", "waiting"):
            raise ValueError(f"{job.name} has not ended")
        if job.model:
            raise ValueError("a coupled run cannot go on: it runs again from the beginning")
        if not job.can_go_on:
            raise ValueError("REEF3D left no checkpoint (P 48) to go on from")
        ctrl = _ctrl(job.folder)
        was, reached = ctrl.value("N 41"), self.progress(job).time or 0.0
        if end is not None:
            if end <= reached:
                raise ValueError(f"it is at {reached:g} s already")
            ctrl.set("N 41", [end])
        elif was is not None and was <= reached + 1e-6:
            raise ValueError(f"it has reached its end time (N 41, {was:g} s): give a later one")
        text = ctrl.text()
        ctrl.set_text(text + ("" if text.endswith("\n") else "\n") + f"I 45 1 {GO_ON}\n")
        ctrl.write()
        with self._locked():
            self._again(job)
        self._status.pop(job.id, None)

    def _again(self, job: Job) -> None:
        """An ended job at the end of the waiting ones."""
        self._drop_post(job)
        job.state, job.message, job.exit_code = "waiting", "", None
        job.started = job.ended = job.stopping = 0.0
        job.pid, job.token, job.tree = 0, "", []
        job.time = job.progress = None
        job.settled, job.saving = "", False
        self.jobs = [j for j in self.jobs if j.id != job.id] + [job]

    # --------------------------------------------------------------- the clock
    def start_at(self, when: float = 0.0) -> None:
        """Start no run before this time (seconds since 1970; 0: at once)."""
        with self._locked():
            self.not_before = float(when)

    def only_between(self, start: int | None = None, end: int | None = None) -> None:
        """Start runs only between two times of the day, in minutes after midnight
        (22 * 60, 6 * 60: at night); None: at any time. The running ones go on."""
        with self._locked():
            self.hours = [int(start), int(end)] if start is not None and end is not None else []

    def opens(self, now: float | None = None) -> float:
        """When the clock lets runs start: 0 now, else the time (seconds since 1970)."""
        now = time.time() if now is None else now
        when = max(now, self.not_before)
        if self.hours and self.hours[0] != self.hours[1]:
            start, end = self.hours
            day = time.localtime(when)
            minute = day.tm_hour * 60 + day.tm_min
            inside = start <= minute < end if start < end else minute >= start or minute < end
            if not inside:
                ahead = 1 if minute >= start else 0
                when = time.mktime(
                    (day.tm_year, day.tm_mon, day.tm_mday + ahead, start // 60, start % 60, 0,
                     0, 0, -1)
                )  # fmt: skip
        return 0.0 if when <= now else when

    def postpone(self, job: Job, when: float = 0.0) -> None:
        """Do not start a waiting job before this time (0: when its turn comes)."""
        with self._locked():
            job.not_before = float(when)
            if job.state == "waiting":
                job.message = ""

    def _stay_awake(self) -> None:
        """A Mac that waits for the clock with runs in the queue must not go to sleep: they
        would not start. (While a run goes on, its own script sees to it.)"""
        if sys.platform != "darwin":
            return
        now = time.time()
        waits = not self.paused and any(
            j.state == "waiting" and (self.opens(now) or j.not_before > now) for j in self.jobs
        )
        going = self._awake is not None and self._awake.poll() is None
        if waits and not going:
            try:
                self._awake = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
            except OSError:
                self._awake = None
        elif going and not waits:
            self._awake.terminate()
            self._awake.wait(timeout=5)
            self._awake = None

    # --------------------------------------------------------------- goals
    def _follow_goals(self) -> None:
        """The next runs of the campaigns that look for a goal (core.goal), once the ones
        there are have ended."""
        if self.paused:
            return
        for folder, jobs in self.campaigns().items():
            if folder in self.held or folder in self._no_goal:
                continue
            if any(j.state in ("waiting", "running") for j in jobs):
                continue
            from lagoonviz.core.goal import GOAL, Goal, advance

            if not (Path(folder) / GOAL).is_file():
                self._no_goal.add(folder)
                continue
            with self._alone_in(Path(folder)) as alone:
                if not alone:  # another window does it
                    continue
                with self._locked(write=False):  # or has just done it
                    jobs = self.campaigns().get(folder, [])
                    if folder in self.held or any(j.state in ("waiting", "running") for j in jobs):
                        continue
                goal = Goal.load(folder)
                if goal is None or goal.ended:
                    self._no_goal.add(folder)
                    continue
                try:
                    new = advance(folder)
                    added = self.add_many(new, folder)
                    if added and all(j.steady for j in jobs):  # as those before them
                        self.until_steady(*added, tolerance=jobs[0].steady)
                except Exception as error:  # noqa: BLE001 - said on the campaign's card
                    log.exception("the goal of %s", folder)
                    self.hold_campaign(folder, f"its goal cannot go on: {error}")
                    continue
                self.goals[folder] = len(new)

    @contextmanager
    def _alone_in(self, folder: Path):
        """Whether no other window works in a campaign's folder now, held meanwhile."""
        try:
            handle = open(folder / ".lagoon.lock", "a")  # noqa: SIM115 - closed below
        except OSError:
            yield False
            return
        try:
            if fcntl is not None:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield True
        except BlockingIOError:
            yield False
        finally:
            handle.close()

    # --------------------------------------------------------------- settled runs
    def until_steady(self, *jobs: Job, tolerance: float = 2.0) -> None:
        """End these runs once their gauges and forces change by less than ``tolerance``
        % (core.steady); 0: let them run to their end."""
        with self._locked():
            for job in jobs:
                job.steady = float(tolerance)

    def _look_whether_settled(self) -> None:
        """End the running jobs that have settled and were to be ended then."""
        from lagoonviz.core.steady import settled

        for job in list(self.jobs):
            if job.state != "running" or not job.steady or job.stopping:
                continue
            if time.time() - self._looked.get(job.id, 0.0) < LOOK_EVERY:
                continue
            self._looked[job.id] = time.time()
            try:
                yes, why = settled(job.results, job.steady)
            except Exception:  # noqa: BLE001 - files being written must not stop the queue
                log.debug("not looked at whether %s has settled", job.case, exc_info=True)
                continue
            if yes:
                with self._locked():
                    if job.state == "running" and not job.stopping:
                        job.settled = f"steady: {why}"
                self.stop(job)

    def pause(self, on: bool) -> None:
        """Start no more runs (the running ones go on), or go on."""
        with self._locked():
            self.paused = bool(on)

    def limit_cores(self, cores: int | None) -> None:
        """How many cores the runs may take together (None: the Mac's fast ones)."""
        with self._locked():
            self.core_limit = int(cores) if cores else None

    @property
    def idle(self) -> bool:
        """Nothing to follow or start, and no other window has changed the queue: a
        step would do nothing."""
        going = ("waiting", "running")
        return self._stamp() == self._seen and not any(
            j.state in going or j.post in going for j in self.jobs
        )

    def in_column(self, column: str) -> list[Job]:
        return [j for j in self.jobs if j.state in COLUMNS[column]]

    def busy_cores(self) -> int:
        return sum(j.processes for j in self.jobs if j.state == "running")

    # --------------------------------------------------------------- running
    def step(self) -> list[Job]:
        """Follow the running jobs (ended? how far?) and start the waiting ones that
        fit on the free cores, in their order; a run too large for the free cores waits
        and lets smaller ones past. Returns the jobs whose state changed. Slow things
        (logs, the checks before a start) are done without holding the queue. The
        post-processing goes on too (:attr:`posted`: what ended)."""
        with self._locked(write=False):
            running = [j for j in self.jobs if j.state == "running"]
            looked = {j.id: j.pid for j in running}
            pids = set(looked.values()) | {p for j in running for p, _ in j.tree}
            posts = {j.post_pid for j in self.jobs if j.post == "running"}
        commands = _commands(pids | posts)
        for job in running:
            self.status(job, fresh=True)
        changed = []
        with self._locked():
            for job in running:
                # (stopped and started again by another window since? then the next step)
                same = job in self.jobs and job.pid == looked[job.id]
                if same and job.state == "running" and self._follow(job, commands):
                    changed.append(job)
                    if job.state == "failed":
                        self._hold_failing(job)
                    if job.state == "done" and self.post_after:
                        job.post, job.post_message = "waiting", ""
            self.posted = self._step_posts(commands, posts)
        self._look_whether_settled()
        self._follow_goals()
        changed += self._start_waiting()
        self._stay_awake()
        return changed

    def _start_waiting(self) -> list[Job]:
        changed: list[Job] = []
        blocked = ""
        if self.opens():
            self.blocked = ""
            return changed
        with self._locked(write=False):
            waiting = [j for j in self.jobs if j.state == "waiting"]
        for job in waiting:
            if self.paused or self.busy_cores() >= self.cores:
                break
            if job.campaign in self.held or job.not_before > time.time():
                continue
            # ---- as its files are now, without holding the queue
            problem = hold = before = ""
            grid: list[str] = []
            looked_at = False
            facts = job.facts
            try:
                facts = self._case_facts(job.folder)
                if self._fits(facts.processes):
                    looked_at = True
                    problem, hold, grid = self._before(job, facts.processes)
                    if not problem and not hold:
                        followed = job.folder / facts.model if facts.model else job.folder
                        before = _last_run(followed, facts.model_solver or facts.solver)
                elif not job.message and facts == job.facts:
                    continue
            except FileNotFoundError:
                problem = f"{job.folder} is not there (moved, deleted, or its disk not connected)"
            except (OSError, ValueError) as error:
                problem = f"its input files do not read: {error}"
            if hold.endswith("Programs…"):
                blocked = hold
                if self.programs.reef3d is None:  # nothing can start: no need to look on
                    with self._locked():
                        for one in self.jobs:
                            if one.state == "waiting":
                                one.message = hold
                    break
            if hold and hold == job.message:
                continue
            # ---- started, if it is still to be and still fits
            with self._locked():
                mine = job.state == "waiting" and job in self.jobs
                if not mine or self.paused or job.campaign in self.held:
                    continue
                if problem:
                    job.state, job.message, job.ended = "failed", problem, time.time()
                    self._hold_failing(job)
                    changed.append(job)
                    continue
                job.take(facts)
                job.message = hold
                if hold or not looked_at or not self._fits(facts.processes):
                    continue
                job.before = before
                try:
                    self._launch(job, grid)
                except OSError as error:
                    job.state, job.ended = "failed", time.time()
                    job.message = f"it did not start: {error.strerror or error}"
                    self._hold_failing(job)
                changed.append(job)
        self.blocked = blocked
        return changed

    def _fits(self, processes: int) -> bool:
        busy = self.busy_cores()
        return not busy or processes <= self.cores - busy

    # --------------------------------------------------------------- campaigns
    def hold_campaign(self, folder: str, why: str = "paused", by: str = "") -> None:
        """Start no more runs of a campaign (the running ones go on). ``by``: the program
        that alone may let it go on, as one in which its runs wait for an approval."""
        with self._locked():
            if self.kept_by(folder):
                return  # as the other program has it
            self.held[folder] = why
            self.held_by.pop(folder, None)
            if by:
                self.held_by[folder] = by

    def kept_by(self, folder: str) -> str:
        """The other program that alone lets a held campaign go on ("": none)."""
        by = self.held_by.get(folder, "")
        return "" if by == self.program else by

    def release_campaign(self, folder: str) -> None:
        """A held campaign goes on; the failures so far no longer count. ValueError when
        another program holds it."""
        with self._locked():
            if self.kept_by(folder):
                raise ValueError(
                    f"{Path(folder).name} is held by {self.kept_by(folder)}: {self.held[folder]}. "
                    "It goes on from there"
                )
            self._no_goal.discard(folder)
            self.held.pop(folder, None)
            self.held_by.pop(folder, None)
            self._released[folder] = time.time()

    def _hold_failing(self, job: Job) -> None:
        """Hold a campaign when its last runs all failed: the others would too."""
        if not job.campaign or job.campaign in self.held:
            return
        since = self._released.get(job.campaign, 0.0)
        ended = [
            j
            for j in self.jobs
            if j.campaign == job.campaign and j.state in ("done", "failed") and j.ended > since
        ]
        last = sorted(ended, key=lambda j: j.ended)[-FAILURES:]
        if len(last) == FAILURES and all(j.state == "failed" for j in last):
            same = len({j.message for j in last}) == 1
            self.held[job.campaign] = f"the last {FAILURES} runs failed" + (
                f": {last[-1].message}" if same else ""
            )

    def _before(self, job: Job, processes: int) -> tuple[str, str, list[str]]:
        """(why the run cannot be, why it has to wait, the folders in it whose grid is
        to be made: "." its own, those of a coupled run's models)."""
        folder = job.folder
        if fcntl is None:
            return "the Run mode starts runs on macOS and Linux", "", []
        coupled = read_coupled(folder)
        if coupled is None and not (folder / "ctrl.txt").is_file():
            raise FileNotFoundError(folder)
        if processes > self.machine.cores:
            return (
                f"it needs {processes} processes (M 10), {self.machine.name} has "
                f"{self.machine.cores} cores: M 10 {self.machine.cores} or less, in ctrl.txt "
                "and control.txt"
                + (" (of all its models together)" if coupled is not None else ""),
                "",
                [],
            )
        if not os.access(folder, os.W_OK):
            return f"{folder} cannot be written to", "", []
        try:
            free = shutil.disk_usage(folder).free
        except OSError:
            free = None
        if free is not None and free < DISK_NEEDED:
            return f"the disk is full ({free / 1e6:.0f} MB free)", "", []
        missing = self.programs.missing(processes)
        grid: list[str] = []
        if not missing:
            problems = []
            folders = [m.folder for m in coupled.models] if coupled is not None else [folder]
            for path in folders:
                if _running_in(path):
                    return "", "REEF3D is running in this folder already, started elsewhere", []
                wrong, to_make = _before_run(path)
                name = f"{path.name}/" if coupled is not None else ""
                problems += [name + problem for problem in wrong]
                if to_make:
                    grid.append(path.name if coupled is not None else ".")
            if problems:
                return "the input check stops it: " + "; ".join(problems), "", grid
            missing = self.programs.missing(processes, bool(grid))
        if missing:
            where = "they are" if len(missing) > 1 else "it is"
            return (
                "",
                f"{' and '.join(missing)} not found: say where {where} with Programs…",
                grid,
            )
        return "", "", grid

    def _launch(self, job: Job, grid: list[str]) -> None:
        job.run_folder.mkdir(exist_ok=True)
        for old in ("exit", "stage"):
            (job.run_folder / old).unlink(missing_ok=True)
        if job.log.is_file():  # the output of the run before, kept once
            job.log.replace(job.run_folder / "run-before.log")
        if not job.model and (job.steady or (self.keep_checkpoints and not job.campaign)):
            _leave_checkpoint(job.folder)
        script = job.run_folder / "run.sh"
        script.write_text(_script(job, self.programs, grid))
        script.chmod(0o755)
        job.token = f"lagoon-run-{uuid.uuid4().hex[:12]}"
        job.started, job.ended, job.exit_code = time.time(), 0.0, None
        job.time = job.progress = None
        job.stopping, job.tree, job.message = 0.0, [], ""
        self._status.pop(job.id, None)
        with open(job.log, "w") as output:
            process = subprocess.Popen(
                ["/bin/sh", str(script), job.token],
                cwd=str(job.folder),
                stdout=output,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,  # its own process group: it outlives LAGOON
            )
        self._process[job.id] = process  # (its end is collected in _follow)
        job.pid, job.state = process.pid, "running"

    def stop(self, job: Job) -> None:
        """Tell a running job to end. REEF3D is asked to save where it is and to stop at the
        end of its time step, when it writes checkpoints (P 48): it can go on later. Else,
        and when told a second time, its process group ends at once (DIVEMesh, mpirun,
        which ends REEF3D's processes). It is *stopped* once they are gone, seen by the
        next steps; what has not gone after STOP_GRACE (SAVE_GRACE when it saves) is
        killed. What it wrote stays."""
        with self._locked():
            if job.state != "running":
                return
            again = bool(job.stopping)
            if not job.stopping:
                job.stopping = time.time()
                job.message = "stopping"
            if job.mark not in _commands({job.pid}).get(job.pid, ""):
                return  # not ours (any more): the next step says how it ended
            job.tree = _family(job.pid)
            solver = [
                pid
                for pid, command in job.tree
                if str(self.programs.reef3d) in command and " -np " not in command  # (mpirun)
            ]
            if solver and not again and not job.model and _writes_checkpoints(job.folder):
                job.saving, job.message = True, "stopping: it saves where it is"
                for pid in solver:
                    _signal(pid, signal.SIGUSR1, group=False)
                return
            if again and job.saving:
                job.saving, job.stopping = False, time.time()
            _signal(job.pid, signal.SIGTERM)

    def saves(self, job: Job) -> bool:
        """Whether a running job saves where it is when it is stopped."""
        return not job.model and _writes_checkpoints(job.folder)

    def _follow(self, job: Job, commands: dict[int, str]) -> bool:
        """Whether a running job has ended (then its state and message are set)."""
        process = self._process.get(job.id)
        if process is not None:
            process.poll()  # collects it once it has ended
        alive = job.mark in commands.get(job.pid, "")
        left = [pid for pid, command in job.tree if commands.get(pid) == command]
        exit_file = job.run_folder / "exit"
        if job.stopping and (alive or left):
            if time.time() - job.stopping > (SAVE_GRACE if job.saving else STOP_GRACE):
                if alive:
                    _signal(job.pid, signal.SIGKILL)
                for pid in left:
                    _signal(pid, signal.SIGKILL, group=False)
            return False
        if alive and not exit_file.is_file():
            seen = self.progress(job)
            job.time, job.progress = seen.time, seen.fraction
            return False
        self._process.pop(job.id, None)
        try:
            code = int(exit_file.read_text().split()[0])
            job.ended = max(exit_file.stat().st_mtime, job.started)  # maybe long ago
        except (OSError, ValueError, IndexError):
            code = None
            try:
                job.ended = max(job.log.stat().st_mtime, job.started)
            except OSError:
                job.ended = time.time()
        seen = self.progress(job)
        job.time, job.progress, job.exit_code = seen.time, seen.fraction, code
        status = self.status(job)
        if job.stopping:  # (told to stop, it ended well: its exit file says what it is)
            job.ended = time.time()
            if job.settled:
                job.state, job.message, job.progress = "done", job.settled, 1.0
                exit_file.write_text("0 steady\n")
                if job.campaign:  # (it is not to go on: a checkpoint takes room)
                    shutil.rmtree(job.folder / CHECKPOINTS, ignore_errors=True)
            else:
                job.state, job.message = "stopped", "stopped in LAGOON"
                exit_file.write_text("130 stopped\n")
        elif code == 0 and status is not None and status.state == "stopped":
            job.state = "failed"  # its run log says so
            job.message = f"REEF3D ended: {status.ended or 'not finished'}"
        elif code == 0 and (why := _never_ran(job, status)):
            job.state, job.message = "failed", why
        elif code == 0:
            job.state, job.message, job.progress = "done", "", 1.0
        elif code is None:
            job.state = "failed"
            job.message = (
                f"interrupted: {self.machine.name} was restarted or shut down, or the run killed"
            )
        else:
            job.state, job.message = "failed", _why(job, code)
        job.stopping, job.tree, job.saving = 0.0, [], False
        if not job.model:
            _no_more_going_on(job.folder)
        return True

    # --------------------------------------------------------------- post-processing
    def set_post(self, recipe: Recipe | None = None, after: bool | None = None) -> None:
        """How runs are post-processed, and whether every run is when it is done.
        ``ValueError`` for a recipe that cannot be."""
        if recipe is not None:
            recipe.check()
        with self._locked():
            if recipe is not None:
                self.recipe = recipe
            if after is not None:
                self.post_after = bool(after)

    def post_process(self, *jobs: Job) -> int:
        """Put runs that have results in line for the post-processing (again, with the
        recipe there is now); how many. Not one that runs or has not run yet."""
        count = 0
        with self._locked():
            for job in jobs:
                if job in self.jobs and job.state not in ("waiting", "running"):
                    if job.post not in ("waiting", "running"):
                        job.post, job.post_message = "waiting", ""
                        count += 1
        return count

    def stop_posts(self) -> int:
        """End the post-processing that runs and take the others out of line."""
        with self._locked():
            going = [j for j in self.jobs if j.post in ("waiting", "running")]
            for job in going:
                self._drop_post(job)
                self._post_there(job)
        return len(going)

    def result(self, job: Job) -> Result | None:
        """What the post-processing of a job found, None before it is done."""
        return read_result(job.results) if job.post == "done" else None

    def _post_there(self, job: Job) -> None:
        """A post-processing made before (by lagoon-post, or another queue) counts."""
        try:
            made = (job.results / POST_FOLDER / RESULT_FILE).stat().st_mtime
        except OSError:
            return
        if made >= job.ended - 2.0:
            job.post, job.post_started = "done", made

    def _step_posts(self, commands: dict[int, str], looked: set[int]) -> list[Job]:
        """Follow the post-processing that runs and start the next: one at a time, the
        one of all windows. The jobs whose post-processing ended."""
        ended = []
        for job in self.jobs:
            if job.post != "running" or job.post_pid not in looked:
                continue  # (started by another window since: the next step looks)
            if job.post_token not in commands.get(job.post_pid, ""):
                self._end_post(job)
                ended.append(job)
            elif time.time() - job.post_started > POST_LIMIT:
                _signal(job.post_pid, signal.SIGKILL)
                self._end_post(job, f"ended after {POST_LIMIT / 60:.0f} minutes without a result")
                ended.append(job)
        while not any(job.post == "running" for job in self.jobs):
            job = next((j for j in self.jobs if j.post == "waiting" and j.state != "running"), None)
            if job is None:
                break
            try:
                self._start_post(job)
            except OSError as error:
                job.post = "failed"
                job.post_message = f"it did not start: {error.strerror or error}"
                ended.append(job)
        return ended

    def _start_post(self, job: Job) -> None:
        job.run_folder.mkdir(exist_ok=True)
        recipe = job.run_folder / "post.json"
        recipe.write_text(json.dumps(self.recipe.to_dict(), indent=1))
        job.post_token = f"lagoon-post-{uuid.uuid4().hex[:12]}"
        command = [*post_command(), str(job.results), "--recipe", str(recipe)]
        nice = shutil.which("nice")  # (the runs go first)
        with open(job.run_folder / "post.log", "w") as output:
            process = subprocess.Popen(
                [*([nice, "-n", "10"] if nice else []), *command, "--token", job.post_token],
                cwd=str(job.folder),
                stdout=output,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        self._posts[job.id] = process
        job.post, job.post_message, job.post_pid = "running", "", process.pid
        job.post_started = time.time()

    def _end_post(self, job: Job, why: str = "") -> None:
        """A post-processing that has ended: its result is there, or its output says why
        not."""
        process = self._posts.pop(job.id, None)
        if process is not None:
            try:
                process.wait(timeout=2)  # collects it
            except subprocess.TimeoutExpired:
                pass
        job.post_pid, job.post_token = 0, ""
        try:  # (file systems keep times to the second or two)
            made = (job.results / POST_FOLDER / RESULT_FILE).stat().st_mtime
        except OSError:
            made = 0.0
        if not why and made > job.post_started - 2.0:
            job.post, job.post_message = "done", ""
            return
        lines = _tail(job.run_folder / "post.log", 16000).strip().splitlines()
        said = lines[-1].strip() if lines else ""
        job.post = "failed"
        job.post_message = (
            why or said.removeprefix(f"{job.results.name}: ") or "it was killed (out of memory?)"
        )

    def _drop_post(self, job: Job) -> None:
        """Take a job out of the post-processing; one that runs is ended."""
        if job.post == "running" and job.post_token:
            if job.post_token in _commands({job.post_pid}).get(job.post_pid, ""):
                _signal(job.post_pid, signal.SIGKILL)
            process = self._posts.pop(job.id, None)
            if process is not None:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        job.post, job.post_message, job.post_pid, job.post_token = "", "", 0, ""

    # --------------------------------------------------------------- how it goes
    def status(self, job: Job, fresh: bool = False):
        """How a job's case is going (:class:`~lagoonviz.core.run_monitor.RunStatus`),
        kept between calls unless ``fresh``; None before this run has written its logs
        (those of an earlier run in the folder are not its own)."""
        if not job.started:
            return None
        if fresh or job.id not in self._status:
            from lagoonviz.core.run_monitor import run_status

            try:
                status = run_status(job.results, job.model_solver or job.solver)
            except Exception:  # noqa: BLE001 - a log just being written must not stop the queue
                log.exception("the logs of %s", job.case)
                status = None
            self._status[job.id] = status if _of_this_run(status, job) else None
        return self._status.get(job.id)

    def progress(self, job: Job) -> Progress:
        """How far a job is: from the run monitor's logs, else (FNPF writes no main log)
        from REEF3D's own output (its ``simtime:`` lines) and N 41 / N 45 of ctrl.txt."""
        out = Progress()
        if not job.started:
            return out
        try:
            out.stage = (job.run_folder / "stage").read_text().strip()
        except OSError:
            out.stage = ""
        status = self.status(job)
        if status is not None:
            out.time, out.end, out.fraction = status.time, status.end_time, status.progress
            out.iteration, out.eta = status.iteration, status.eta
            out.warnings = list(status.warnings)
        if out.time is None:
            seen = _from_output(self.log_tail(job, 400))
            if seen is not None:
                out.iteration, out.time = seen
                end, iterations = _ends(job.results)
                out.end = end
                parts = []
                if end:
                    parts.append(out.time / end)
                if iterations and out.iteration is not None:
                    parts.append(out.iteration / iterations)
                if parts:
                    out.fraction = max(0.0, min(1.0, max(parts)))
                elapsed = (job.ended or time.time()) - job.started
                if job.state == "running" and out.fraction and out.fraction > 0.005:
                    out.eta = elapsed * (1.0 - out.fraction) / out.fraction
        if job.state == "running":
            try:
                free = shutil.disk_usage(job.folder).free
                if free < DISK_LOW:
                    out.warnings.append(f"only {free / 1e9:.1f} GB free on its disk")
            except OSError:
                pass
        else:
            out.eta = None
        if job.state == "done":
            out.fraction = 1.0
        return out

    def log_tail(self, job: Job, lines: int = 40) -> str:
        """The end of a job's output (DIVEMesh's and REEF3D's)."""
        text = _tail(job.log, 32000)
        return "\n".join(text.splitlines()[-lines:])

    def gauge(self, job: Job) -> tuple[str, list[float], list[float]] | None:
        """(name, times, free surface) of the case's middle wave gauge (P 51) over the
        last part of this run; None without gauges."""
        for path in sorted(job.results.glob("REEF3D_*WSF/*WSF-HG.dat")):
            try:
                if path.stat().st_mtime < job.started - 1.0:
                    continue  # an earlier run's
            except OSError:
                continue
            # "number of gauges: n", a line "number x y" for each, "time P1 P2 ...", the
            # rows (the last one may be half written)
            try:
                with open(path, errors="replace") as file:
                    gauges = int(next(file, "").split(":")[1])
                    middle = (gauges + 1) // 2
                    place = [next(file, "") for _ in range(2 + middle)][-1].split()
            except (OSError, ValueError, IndexError):
                continue
            text = _tail(path, 200_000)
            start = re.search(r"^time\b.*$", text, re.M)
            if start is not None:
                text = text[start.end() :]
            times, heights = [], []
            for line in text.splitlines()[:-1]:
                values = line.split()
                if len(values) != gauges + 1:
                    continue
                try:
                    t, eta = float(values[0]), float(values[middle])
                except ValueError:
                    continue
                if abs(eta) < 1e10:
                    times.append(t)
                    heights.append(eta)
            if len(times) > 1:
                at = f" at x {place[1]} m" if len(place) == 3 else ""
                return f"wave gauge {middle}{at}", times, heights
        return None


def _ctrl(folder: Path):
    from lagoonviz.core.data.controlfile import ControlFile

    return ControlFile.read(folder / "ctrl.txt")


def _writes_checkpoints(folder: Path) -> bool:
    try:
        return any((v or 0) > 0 for v in _ctrl(folder).values("P 48") or [])
    except (OSError, ValueError):
        return False


def _leave_checkpoint(folder: Path) -> None:
    """P 48 into a case's ctrl.txt when it has none: a checkpoint at the end."""
    try:
        ctrl = _ctrl(folder)
        if "P 48" not in ctrl:
            text = ctrl.text()
            ctrl.set_text(text + ("" if text.endswith("\n") else "\n") + KEEP + "\n")
            ctrl.write()
    except OSError as error:  # a file that may only be read: it runs all the same
        log.warning("no checkpoint for %s: %s", folder, error)


def _no_more_going_on(folder: Path) -> None:
    """Take out the line that made a run go on: the next one starts from the beginning."""
    try:
        path = folder / "ctrl.txt"
        text = path.read_text(encoding="utf-8", errors="surrogateescape")
        lines = [line for line in text.splitlines(keepends=True) if GO_ON not in line]
        if "".join(lines) != text:
            path.write_text("".join(lines), encoding="utf-8", errors="surrogateescape")
    except OSError:
        pass


def run_folder_of(case: str | Path) -> Path:
    """The folder a case runs in: its own, or that of the coupled run it is a model of
    (its models only run together)."""
    folder = Path(case).expanduser().resolve()
    return coupled_above(folder) or folder


def has_results(folder: str | Path) -> bool:
    """Whether a case has run before: a new run writes over its results."""
    return any(
        path.is_dir() and any(path.iterdir())
        for case in model_folders(folder) or [Path(folder)]
        for path in case.glob("REEF3D_*")
        if path.name not in ("REEF3D_Case", "REEF3D_Log", "REEF3D_Log-Wave")
    )


def _of_this_run(status, job: Job) -> bool:
    """Whether what the logs say is this run's, not that of one before it."""
    if status is None:
        return False
    written = status.log_age is not None and time.time() - status.log_age >= job.started
    if status.log_age is not None and not written:
        return False  # the numbers are of an earlier run's main log
    if status.run_id and status.run_id != job.before:
        return True
    if written:
        status.state, status.ended = "running", ""  # (a REEF3D without a run log)
    return written


def _last_run(folder: Path, solver: str) -> str:
    """The id of the latest run in a folder's run logs ("": none)."""
    from lagoonviz.core.run_monitor import run_status

    try:
        return run_status(folder, solver).run_id or ""
    except Exception:  # noqa: BLE001 - an unreadable log of an old run must not stop a new one
        return ""


@dataclass
class Progress:
    """How far a run is: simulation time, its end, 0..1, iteration, seconds left."""

    time: float | None = None
    end: float | None = None
    fraction: float | None = None
    iteration: int | None = None
    eta: float | None = None
    warnings: list[str] = field(default_factory=list)
    #: what the script is at: "divemesh", "reef3d"
    stage: str = ""


def _from_output(text: str) -> tuple[int | None, float] | None:
    """(iteration, simulation time) of the last ``simtime:`` line REEF3D printed (the
    iteration is the line of dashes' next line before it)."""
    lines = text.splitlines()
    for index in range(len(lines) - 1, -1, -1):
        line = lines[index].strip()
        if line.startswith("simtime:"):
            try:
                simtime = float(line.split()[1])
            except (IndexError, ValueError):
                return None
            iteration = None
            if index > 0 and lines[index - 1].strip().isdigit():
                iteration = int(lines[index - 1].strip())
            return iteration, simtime
    return None


def _ends(folder: Path) -> tuple[float | None, int | None]:
    """N 41 and N 45 of a case's ctrl.txt (None: not set, or the huge defaults)."""
    from lagoonviz.core.data.controlfile import ControlFile

    try:
        ctrl = ControlFile.read(folder / "ctrl.txt")
    except OSError:
        return None, None
    end = ctrl.value("N 41")
    iterations = ctrl.value("N 45")
    end = end if end is not None and 0 < end < 1e8 else None
    iterations = int(iterations) if iterations is not None and 0 < iterations < 1e8 else None
    return end, iterations


def post_command() -> list[str]:
    """The command of the post-processing (``lagoon-post``) of this LAGOON: the Mac app
    has no Python of its own to call, it takes ``post`` as its first word."""
    if getattr(sys, "frozen", False):
        return [sys.executable, "post"]
    return [sys.executable, "-m", "lagoonviz.render.post"]


# ======================================================================== the script
def _before_run(folder: Path) -> tuple[list[str], bool]:
    """(the input check's errors other than the grid, whether DIVEMesh must make the
    grid first)."""
    from lagoonviz.core.input_check import GRID_FOLDER, check_case

    report = check_case(folder)
    grid = False
    problems = []
    for finding in report.errors:
        if finding.where == GRID_FOLDER or "run DIVEMesh" in finding.message:
            grid = True
        else:
            problems.append(f"{finding.where}: {finding.message}")
    return problems, grid


def _script(job: Job, programs: Programs, grid: list[str]) -> str:
    """The shell script of a run: DIVEMesh in the folders whose grid is to be made, then
    REEF3D (with mpirun for more than one process; the models of a coupled run side by
    side in one mpirun); the exit code into LAGOON_Run/exit."""
    q = shlex.quote
    exit_file, stage = q(f"{RUN_FOLDER}/exit"), q(f"{RUN_FOLDER}/stage")
    lines = [
        "#!/bin/sh",
        f"# LAGOON run {job.id}",
        f'echo "LAGOON: run {job.id} on $(hostname) at $(date)"; pwd',
        "code=0",
    ]
    if sys.platform == "darwin":  # the Mac stays awake while it runs (not the display)
        lines.append("caffeinate -i -w $$ >/dev/null 2>&1 &")
    if programs.mpirun is not None:  # (a Mac app from the Finder has a short PATH)
        lines.append(f"PATH={q(str(programs.mpirun.parent))}:$PATH; export PATH")
    for name in grid:
        run = q(str(programs.divemesh))
        what = "the grid"
        if name != ".":  # a model of a coupled run
            run, what = f"(cd {q(name)} && {run})", f"the grid of {name}"
        lines += [
            f"echo divemesh > {stage}",
            f"echo {q(f'LAGOON: DIVEMesh makes {what}')}",
            f"{run} || code=$?",
            f'if [ "$code" != 0 ]; then echo "$code divemesh" > {exit_file}; exit "$code"; fi',
        ]
    coupled = read_coupled(job.folder)
    if coupled is not None:
        flags = "".join(f"{flag} " for flag in _mpi_flags(str(programs.mpirun)))
        run = coupled.command(str(programs.mpirun), flags, str(programs.reef3d))
    elif job.processes > 1 or programs.mpirun is not None:
        flags = "".join(f"{flag} " for flag in _mpi_flags(str(programs.mpirun)))
        run = f"{q(str(programs.mpirun))} {flags}-np {job.processes} {q(str(programs.reef3d))}"
    else:
        run = q(str(programs.reef3d))
    lines += [
        f"echo reef3d > {stage}",
        f'echo "LAGOON: REEF3D on {job.processes} process{"es" if job.processes > 1 else ""}"',
        f"{run} || code=$?",
        f'echo "$code reef3d" > {exit_file}',
        'echo "LAGOON: ended with code $code at $(date)"',
        'exit "$code"',
    ]
    return "\n".join(lines) + "\n"


#: what REEF3D, mpirun and the system say when a run ends badly, and that in words
REASONS = (
    (
        "emergency stop  --  velocities exceeding",
        "the run diverged: velocities above the limit N 61",
    ),
    ("nan values", "the run diverged: NaN in the solution"),
    ("linear solver broke down", "the run diverged: the pressure solver broke down"),
    ("wave height is nan", "the run diverged: NaN in the wave height"),
    (
        "bodies are driven externally (fluid_body), all or none must be",
        "coral.txt has to take all floating bodies (fluid_body) or none",
    ),
    (
        "externally driven bodies (fluid_body) not with theta-robin",
        "bodies that CORAL drives (fluid_body) not with A 310 5: A 310 3 or 4",
    ),
    ("please convert stl file to ascii format", "an STL file is binary: REEF3D reads ASCII STL"),
    ("not enough slots", "mpirun has fewer cores than processes (M 10)"),
    ("no space left on device", "the disk is full"),
    ("library not loaded", "a library REEF3D needs is missing (see its output)"),
    ("error while loading shared libraries", "a library REEF3D needs is missing (see its output)"),
    ("bad cpu type", "REEF3D was built for another kind of processor"),
    ("signal 9", "it was killed (out of memory?)"),
    ("signal 11", "REEF3D crashed (segmentation fault)"),
    ("signal 10", "REEF3D crashed (bus error)"),
    ("signal 6", "REEF3D crashed (aborted)"),
)


#: "!!! REEF3D::CORAL: CORAL input, line 12 (body b): ... !!!" (coral_reef3d::fail)
_CORAL_SAID = re.compile(r"!!! REEF3D::CORAL: (.+?) !!!")


#: what comes after a program's own output: mpirun's words, and those of LAGOON's script
_AFTER = re.compile(r"^((mpirun|prterun|mpiexec)\b|Primary job|MPI_ABORT|Abort\(|LAGOON: ended)")
#: the messages with which REEF3D stops: "!!! ... !!!", "X 340: ... not found", "6DOF FNPF: ..."
_STOPS = re.compile(r"^(?:!!! *(?P<loud>.+?) *(?:!!!)?|(?P<plain>(?:[A-Z] \d+|6DOF [A-Z]+): .+))$")


def _last_words(tail: str) -> str:
    """The message a program stopped with: the last line of REEF3D's own output, when it is
    one of its messages ("" else)."""
    lines = [line.strip() for line in tail.splitlines()]
    end = next((n for n, line in enumerate(lines) if _AFTER.match(line)), len(lines))
    last = next((line for line in reversed(lines[:end]) if line.strip("-=")), "")
    said = _STOPS.match(last)
    return (said["loud"] or said["plain"]) if said else ""


def _never_ran(job: Job, status) -> str:
    """Why a run that ended well (code 0) did not run ("" when it did): REEF3D stops at
    some inputs with a message and code 0. Its run log then has no end, and its output
    a known message or no time step."""
    if status is None or not status.run_id or status.state == "finished":
        return ""  # (a REEF3D without a run log says nothing about its end)
    said = _why(job, 0)
    if said:
        return said
    tail = _tail(job.log, 64000)
    if _from_output(tail) is None and not status.time:
        words = _last_words(tail)
        return "REEF3D ended before its first time step: " + (words or "see its output")
    return ""


def _why(job: Job, code: int) -> str:
    """A failed run's reason in words, from its exit file and the end of its output
    ("" for code 0 without a known one)."""
    try:
        which = (job.run_folder / "exit").read_text().split()[1]
    except (OSError, IndexError):
        which = "reef3d"
    if which == "divemesh":
        return f"DIVEMesh stopped (code {code}): see its output"
    tail = _tail(job.log, 64000)
    said = _CORAL_SAID.search(tail)
    if said is not None:  # (it aborts the run: what mpirun says after it tells nothing)
        return f"REEF3D::CORAL stopped: {said.group(1).strip()}"
    known = tail.lower()
    for sign, words in REASONS:
        if sign in known:
            return words
    if code == 0:
        return ""
    if code == 127:
        return "REEF3D or mpirun was not found when it started: see Programs…"
    if code == 126:
        return "REEF3D or mpirun may not be started (its permissions): see Programs…"
    said = _last_words(tail) if code == 1 else ""  # (its own stops: 1)
    return f"REEF3D stopped (code {code}): {said or 'see its output'}"


# ======================================================================== processes
def _commands(pids) -> dict[int, str]:
    """The command lines of the processes ``pids`` that are there now."""
    wanted = sorted({p for p in pids if p and p > 1})
    if not wanted:
        return {}
    # (this process among them: without it in the answer, ps itself has failed)
    asked = [*wanted, os.getpid()]
    found = {pid: command for pid, _, command in _ps(["-p", ",".join(map(str, asked))])}
    if os.getpid() not in found:
        raise OSError("the running processes cannot be listed (ps)")
    return found


def _ps(which: list[str]) -> list[tuple[int, int, str]]:
    """(number, parent, command line) of processes; those that have ended but were not
    collected yet are left out."""
    try:
        done = subprocess.run(
            ["ps", "-ww", "-o", "pid=", "-o", "ppid=", "-o", "stat=", "-o", "args=", *which],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    out = []
    for line in done.stdout.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4 and parts[0].isdigit() and not parts[2].startswith("Z"):
            out.append((int(parts[0]), int(parts[1]), parts[3].strip()))
    return out


def _family(pid: int) -> list[list]:
    """The processes started by ``pid`` and theirs, as [number, command line]: mpirun
    gives each of REEF3D's a group of its own, out of a signal's reach."""
    everyone = _ps(["-ax"])
    family, found = {pid}, []
    grown = True
    while grown:
        grown = False
        for one, parent, command in everyone:
            if parent in family and one not in family:
                family.add(one)
                found.append([one, command])
                grown = True
    return found


def _signal(pid: int, what: int, group: bool = True) -> None:
    try:
        os.killpg(pid, what) if group else os.kill(pid, what)
    except (ProcessLookupError, PermissionError):
        pass


def _running_in(folder: Path) -> bool:
    """Whether a REEF3D works in ``folder`` now, whoever started it."""
    here = os.path.realpath(folder)
    if sys.platform == "darwin":
        try:
            done = subprocess.run(
                ["lsof", "-a", "-c", "REEF3D", "-d", "cwd", "-Fn"],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        return any(line[1:] == here for line in done.stdout.splitlines() if line[:1] == "n")
    for process in Path("/proc").glob("[0-9]*"):
        try:
            if (process / "comm").read_text().startswith("REEF3D"):
                if os.path.realpath(process / "cwd") == here:
                    return True
        except OSError:
            continue
    return False


def _tail(path: Path, size: int) -> str:
    try:
        with open(path, "rb") as file:
            file.seek(0, 2)
            file.seek(max(0, file.tell() - size))
            return file.read().decode(errors="replace")
    except OSError:
        return ""


__all__ = [
    "COLUMNS",
    "Job",
    "Machine",
    "Programs",
    "Progress",
    "RUN_FOLDER",
    "RunQueue",
    "default_store",
    "find_mpirun",
    "find_programs",
    "find_reef3d",
    "has_results",
    "post_command",
]
