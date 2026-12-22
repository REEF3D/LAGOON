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
    job.state, queue.status(job).progress, queue.log_tail(job)
    queue.stop(job)

The programs are found once (:func:`find_programs`): a setting, the environment
(``LAGOON_REEF3D``, ``LAGOON_MPIRUN``, ``LAGOON_DIVEMESH``), the PATH, then the usual
places (a source build in ``~/Codelite``, Homebrew's ``/opt/homebrew/bin``), as a Mac
app started from the Finder has a short PATH.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from lagoonviz.core.divemesh_run import find_divemesh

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
REEF3D_BUILDS = ("Codelite/REEF3D/bin", "Codelite/REEF3D", "REEF3D/bin", "REEF3D", "bin")
MPIRUN_PLACES = ("/opt/homebrew/bin", "/usr/local/bin", "/opt/local/bin", "/usr/bin")


# ======================================================================== programs
def _executable(path: str | Path | None) -> Path | None:
    if not path:
        return None
    found = Path(str(path)).expanduser()
    return found if found.is_file() and os.access(found, os.X_OK) else None


def find_reef3d(preferred: str | Path | None = None) -> Path | None:
    """The REEF3D program: ``preferred`` (a setting), ``LAGOON_REEF3D``, the PATH, then
    a source build in the home folder (``~/Codelite/REEF3D/bin/REEF3D`` from make)."""
    for given in (preferred, os.environ.get("LAGOON_REEF3D")):
        found = _executable(given)
        if found is not None:
            return found
    for name in REEF3D_NAMES:
        on_path = shutil.which(name)
        if on_path:
            return Path(on_path)
    for folder in REEF3D_BUILDS:
        for name in REEF3D_NAMES:
            found = _executable(Path.home() / folder / name)
            if found is not None:
                return found
    return None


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


# ======================================================================== this Mac
@dataclass
class Machine:
    """A computer that runs cases: its name, cores, memory and whether it has a GPU."""

    name: str = "This Mac"
    model: str = ""
    cores: int = 1
    memory: float = 0.0  # bytes
    gpu: bool = False

    @classmethod
    def local(cls) -> Machine:
        cores = os.cpu_count() or 1
        model, memory, gpu = "", 0.0, False
        if sys.platform == "darwin":
            model = _sysctl("machdep.cpu.brand_string")
            memory = float(_sysctl("hw.memsize") or 0)
            gpu = model.startswith("Apple")  # Apple silicon: the Metal solvers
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
                for line in Path("/proc/cpuinfo").read_text().splitlines():
                    if line.startswith("model name"):
                        model = line.split(":", 1)[1].strip()
                        break
            except OSError:
                model = ""
        return cls(name, model, cores, memory, gpu)

    def describe(self) -> str:
        parts = [f"{self.cores} cores"]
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
    #: the simulation time and progress last seen (for a run no longer followed)
    time: float | None = None
    progress: float | None = None
    machine: str = "This Mac"

    @property
    def folder(self) -> Path:
        return Path(self.case)

    @property
    def run_folder(self) -> Path:
        return self.folder / RUN_FOLDER

    @property
    def log(self) -> Path:
        return self.run_folder / "run.log"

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
    """The runs of this Mac (module doc). ``store``: the JSON file it is kept in."""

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
        self._status: dict[str, object] = {}

    # --------------------------------------------------------------- saving
    @classmethod
    def load(cls, store: str | Path | None = None, **kwargs) -> RunQueue:
        queue = cls(store, **kwargs)
        try:
            data = json.loads(queue.store.read_text())
        except (OSError, ValueError):
            data = {}
        known = {f for f in Job.__dataclass_fields__}
        for entry in data.get("jobs", []):
            if isinstance(entry, dict) and entry.get("case"):
                queue.jobs.append(Job(**{k: v for k, v in entry.items() if k in known}))
        queue.paused = bool(data.get("paused", False))
        return queue

    def save(self) -> None:
        self.store.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": 1, "paused": self.paused, "jobs": [asdict(j) for j in self.jobs]}
        temporary = self.store.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, indent=1))
        temporary.replace(self.store)

    # --------------------------------------------------------------- the jobs
    def add(self, case: str | Path, name: str = "") -> Job:
        """A case folder at the end of the queue (its name, solver, processes and grid
        from its files)."""
        from lagoonviz.core.data.setup import read_setup
        from lagoonviz.core.remote import refuse_to_write

        folder = Path(case).expanduser().resolve()
        refuse_to_write(folder / "ctrl.txt")  # (a case on another computer runs there)
        if not (folder / "ctrl.txt").is_file():
            raise FileNotFoundError(f"{folder} has no ctrl.txt")
        setup = read_setup(folder)
        processes = max(setup.ctrl.int("M 10", 1), 1) if setup.ctrl else 1
        cells = 0
        if setup.cells is not None:
            nx, ny, nz = setup.cells
            cells = nx * ny * (1 if setup.solver == "SFLOW" else nz)
        job = Job(
            str(folder),
            name=name or folder.name,
            solver=setup.solver,
            processes=processes,
            cells=cells,
            machine=self.machine.name,
        )
        self.jobs.append(job)
        self.save()
        return job

    def get(self, job_id: str) -> Job | None:
        return next((j for j in self.jobs if j.id == job_id), None)

    def remove(self, job: Job) -> None:
        """Out of the queue (a running job is stopped first); its files stay."""
        if job.state == "running":
            self.stop(job)
        self.jobs = [j for j in self.jobs if j.id != job.id]
        self.save()

    def move(self, job: Job, to: int) -> None:
        """Another place in the queue (the order the waiting runs start in)."""
        self.jobs.remove(job)
        self.jobs.insert(max(0, min(to, len(self.jobs))), job)
        self.save()

    def retry(self, job: Job) -> None:
        """A run that failed or was stopped back in the queue, at its end."""
        if job.state == "running":
            return
        job.state, job.message, job.exit_code = "waiting", "", None
        job.started = job.ended = 0.0
        job.pid, job.time, job.progress = 0, None, None
        self.jobs.remove(job)
        self.jobs.append(job)
        self.save()

    def in_column(self, column: str) -> list[Job]:
        return [j for j in self.jobs if j.state in COLUMNS[column]]

    def busy_cores(self) -> int:
        return sum(j.processes for j in self.jobs if j.state == "running")

    # --------------------------------------------------------------- running
    def step(self) -> list[Job]:
        """Follow the running jobs (ended? how far?) and start the waiting ones that
        fit on the free cores, in their order (one bigger than the whole Mac only when
        nothing else runs; one run per case folder at a time). Returns the jobs whose
        state changed."""
        changed = [job for job in self.jobs if job.state == "running" and self._follow(job)]
        if not self.paused:
            free = self.machine.cores - self.busy_cores()
            running = {j.case for j in self.jobs if j.state == "running"}
            for job in self.jobs:
                if job.state != "waiting" or job.case in running:
                    continue
                fits = job.processes <= free or (free == self.machine.cores)
                if not fits:
                    continue
                self.start(job)
                changed.append(job)
                if job.state == "running":
                    free -= job.processes
                    running.add(job.case)
        if changed:
            self.save()
        return changed

    def start(self, job: Job) -> None:
        """Start a job now (its grid first when DIVEMesh has to make it)."""
        folder = job.folder
        if not (folder / "ctrl.txt").is_file():
            self._fail(job, f"{folder} has no ctrl.txt (moved or deleted?)")
            return
        problems, grid = _before_run(folder)
        if problems:
            self._fail(job, "the input check stops it: " + "; ".join(problems))
            return
        missing = self.programs.missing(job.processes, grid)
        if missing:
            self._fail(
                job,
                f"{' and '.join(missing)} not found: choose {'them' if len(missing) > 1 else 'it'} "
                "with Programs…",
            )
            return
        job.run_folder.mkdir(exist_ok=True)
        for old in ("exit",):
            (job.run_folder / old).unlink(missing_ok=True)
        script = job.run_folder / "run.sh"
        script.write_text(_script(job, self.programs, grid))
        script.chmod(0o755)
        with open(job.log, "w") as log:
            process = subprocess.Popen(
                ["/bin/sh", str(script)],
                cwd=str(folder),
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,  # its own process group: it outlives LAGOON
            )
        self._process = getattr(self, "_process", {})
        self._process[job.id] = process  # (reaped in _follow: no zombie while LAGOON runs)
        job.pid = process.pid
        job.state, job.message = "running", ""
        job.started, job.ended, job.exit_code = time.time(), 0.0, None
        job.time = job.progress = None
        self.save()

    def stop(self, job: Job) -> None:
        """Stop a running job: its process group (DIVEMesh, mpirun and REEF3D's ranks)
        is told to end; what it wrote stays."""
        if job.state != "running" or not job.pid:
            return
        try:
            os.killpg(job.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        self._reap(job)
        job.state, job.message, job.ended = "stopped", "stopped in LAGOON", time.time()
        self.save()

    def _follow(self, job: Job) -> bool:
        """Whether a running job has ended (then its state and message are set)."""
        exit_file = job.run_folder / "exit"
        alive = _alive(job.pid) and not self._reaped(job)
        if alive and not exit_file.is_file():
            self.status(job, fresh=True)
            seen = self.progress(job)
            job.time, job.progress = seen.time, seen.fraction
            return False
        code = None
        try:
            code = int(exit_file.read_text().split()[0])
        except (OSError, ValueError, IndexError):
            code = None
        self._reap(job)
        status = self.status(job, fresh=True)
        seen = self.progress(job)
        job.time, job.progress = seen.time, seen.fraction
        job.exit_code, job.ended = code, time.time()
        if code == 0:
            job.state, job.message = "done", ""
            if status is not None and status.state == "stopped":  # its run log says so
                job.state = "failed"
                job.message = f"REEF3D ended: {status.ended or 'not finished'}"
        elif code is None:
            job.state, job.message = "failed", "it ended without an exit code (killed?)"
        else:
            job.state = "failed"
            job.message = _why(job, code)
        return True

    def _reaped(self, job: Job) -> bool:
        process = getattr(self, "_process", {}).get(job.id)
        return process is not None and process.poll() is not None

    def _reap(self, job: Job) -> None:
        process = getattr(self, "_process", {}).pop(job.id, None)
        if process is not None:
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass

    def _fail(self, job: Job, message: str) -> None:
        job.state, job.message, job.ended = "failed", message, time.time()
        self.save()

    # --------------------------------------------------------------- how it goes
    def status(self, job: Job, fresh: bool = False):
        """How a job's case is going (:class:`~lagoonviz.core.run_monitor.RunStatus`),
        kept between calls unless ``fresh``; None before it has run."""
        if not job.started:
            return None
        if fresh or job.id not in self._status:
            from lagoonviz.core.run_monitor import run_status

            try:
                self._status[job.id] = run_status(job.folder, job.solver)
            except (OSError, ValueError):
                self._status[job.id] = None
        return self._status.get(job.id)

    def progress(self, job: Job) -> Progress:
        """How far a job is: from the run monitor's logs, else (FNPF writes no main log)
        from REEF3D's own output (its ``simtime:`` lines) and N 41 / N 45 of ctrl.txt."""
        out = Progress()
        status = self.status(job)
        if status is not None:
            out.time, out.end, out.fraction = status.time, status.end_time, status.progress
            out.iteration, out.eta = status.iteration, status.eta
            out.warnings = list(status.warnings)
        if out.time is None and job.started:
            seen = _from_output(self.log_tail(job, 400))
            if seen is not None:
                out.iteration, out.time = seen
                end, iterations = _ends(job.folder)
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
        if job.state == "done":
            out.fraction, out.eta = 1.0, None
        return out

    def log_tail(self, job: Job, lines: int = 40) -> str:
        """The end of a job's output (DIVEMesh's and REEF3D's)."""
        try:
            with open(job.log, "rb") as file:
                file.seek(0, 2)
                size = file.tell()
                file.seek(max(0, size - 16000))
                text = file.read().decode(errors="replace")
        except OSError:
            return ""
        return "\n".join(text.splitlines()[-lines:])


@dataclass
class Progress:
    """How far a run is: simulation time, its end, 0..1, iteration, seconds left."""

    time: float | None = None
    end: float | None = None
    fraction: float | None = None
    iteration: int | None = None
    eta: float | None = None
    warnings: list[str] = field(default_factory=list)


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


def _script(job: Job, programs: Programs, grid: bool) -> str:
    """The shell script of a run: DIVEMesh when the grid is to be made, then REEF3D
    (with mpirun for more than one process); the exit code into LAGOON_Run/exit."""
    q = shlex.quote
    exit_file = q(f"{RUN_FOLDER}/exit")
    lines = [
        "#!/bin/sh",
        f"# LAGOON run {job.id}: {job.name}",
        f'echo "LAGOON: run {job.id} of {job.name} on $(hostname) at $(date)"',
        "code=0",
    ]
    if sys.platform == "darwin":  # the Mac stays awake while it runs (not the display)
        lines.append("caffeinate -i -w $$ >/dev/null 2>&1 &")
    if grid:
        lines += [
            'echo "LAGOON: DIVEMesh makes the grid"',
            f"{q(str(programs.divemesh))} || code=$?",
            f'if [ "$code" != 0 ]; then echo "$code divemesh" > {exit_file}; exit "$code"; fi',
        ]
    if job.processes > 1 or programs.mpirun is not None:
        run = f"{q(str(programs.mpirun))} -np {job.processes} {q(str(programs.reef3d))}"
    else:
        run = q(str(programs.reef3d))
    lines += [
        f'echo "LAGOON: REEF3D on {job.processes} process{"es" if job.processes > 1 else ""}"',
        f"{run} || code=$?",
        f'echo "$code reef3d" > {exit_file}',
        'echo "LAGOON: ended with code $code at $(date)"',
        'exit "$code"',
    ]
    return "\n".join(lines) + "\n"


def _why(job: Job, code: int) -> str:
    """A failed run's reason in words, from its exit file and the end of its output."""
    try:
        which = (job.run_folder / "exit").read_text().split()[1]
    except (OSError, IndexError):
        which = "reef3d"
    if which == "divemesh":
        return f"DIVEMesh stopped (code {code}): see its output"
    if code in (-signal.SIGTERM, 128 + signal.SIGTERM, 143):
        return "stopped"
    tail = ""
    try:
        tail = job.log.read_text(errors="replace")[-4000:].lower()
    except OSError:
        pass
    if " nan" in tail or "nan " in tail:
        return f"REEF3D stopped (code {code}): NaN in the solution (the run diverged)"
    if "time step" in tail and ("small" in tail or "collaps" in tail):
        return f"REEF3D stopped (code {code}): the time step collapsed"
    return f"REEF3D stopped (code {code}): see its output"


def _alive(pid: int) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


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
]
