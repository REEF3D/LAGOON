# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The validation library: cases with a known answer, run and compared with it (no Qt).

Two kinds of cases. Those with a theory (:data:`CASES`) are made from LAGOON's scenarios
and compared with a formula: a regular wave with its wave theory, a dam break with
Stoker's solution, a solitary wave's run-up with Synolakis' law, the force on a large
cylinder with diffraction theory, the level before a weir. Those with measurements are
folders: control.txt, ctrl.txt, the measured data as text files and a ``validation.json``
that says what is compared with what (with several solvers, ``ctrl.NHFLOW.txt`` counts
before ``ctrl.txt``); REEF3D's tutorials on wave forces come with
LAGOON, and a folder of one's own is read the same way (:func:`read_case`)::

    {"title": "...", "source": "who measured it", "solver": "CFD",
     "compare": [{"name": "Force", "series": "Force box 1", "column": "Fx", "unit": "N",
                  "data": "force_measured.txt", "waves": true, "limit": 15}]}

A set of cases is run as a campaign of the Run mode (:func:`make_suite`); each finished
run is measured (:func:`evaluate`), and two sets can be held against each other
(:func:`compare_suites`): the same cases before and after a change of REEF3D.
"""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lagoonviz.core.campaign_results import Run
from lagoonviz.core.campaigns import RECORD, TABLE
from lagoonviz.core.data.controlfile import CONTROL, CTRL, ControlFile
from lagoonviz.core.scenarios import SCENARIOS
from lagoonviz.core.scenarios.base import COST, G
from lagoonviz.core.scenarios.waves import maccamy_fuchs
from lagoonviz.core.waves import zero_crossing

#: the file that makes a folder a validation case, and the one that makes a campaign a
#: validation
CASE_FILE, SUITE_FILE = "validation.json", "validation_suite.json"
BUILT_IN = Path(__file__).resolve().parent / "validation_cases"


# ======================================================================== the outcome
@dataclass
class Measure:
    """One number of a run beside its reference."""

    name: str
    value: float
    reference: float
    unit: str = ""
    #: the difference in % (of the reference, or as said in the name)
    error: float = math.nan
    #: what it may be in %
    limit: float = 10.0

    @property
    def passed(self) -> bool:
        return math.isfinite(self.error) and abs(self.error) <= self.limit


@dataclass
class Curve:
    """A line of the plot: the run's, or the reference it is compared with."""

    label: str
    x: np.ndarray
    y: np.ndarray
    reference: bool = False


@dataclass
class Outcome:
    """What a finished run says against its reference."""

    measures: list[Measure] = field(default_factory=list)
    curves: list[Curve] = field(default_factory=list)
    x_label: str = "t [s]"
    y_label: str = ""
    #: what is to be known of the comparison (a shift in time)
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return bool(self.measures) and all(m.passed for m in self.measures)

    @property
    def worst(self) -> float:
        """The largest error in % (nan: none)."""
        errors = [abs(m.error) for m in self.measures if math.isfinite(m.error)]
        return max(errors) if errors else math.nan


def _relative(value: float, reference: float) -> float:
    return 100.0 * (value - reference) / abs(reference) if reference else math.nan


# ======================================================================== the cases
@dataclass
class Benchmark:
    """A case with a known answer."""

    key: str
    title: str
    #: what it is compared with, and where that is from
    reference: str
    solvers: tuple[str, ...]
    #: the input files for a solver: {name: text}
    files: Callable[[str], dict[str, str]]
    measure: Callable[[Run], Outcome]
    #: a folder of its own (measured data, with the other files in it)
    folder: Path | None = None

    def cost(self, solver: str) -> tuple[int, float]:
        """(cells, seconds of one process, rough)."""
        from lagoonviz.core.grid_study import grid_of

        texts = self.files(solver)
        control = ControlFile(CONTROL, texts[CONTROL])
        ctrl = ControlFile(CTRL, texts[CTRL])
        grid = grid_of(control)
        if grid is None:
            return 0, math.nan
        (xs, xe, _ys, _ye, zs, _ze), cells = grid
        count = math.prod(cells) // (cells[2] if solver == "SFLOW" else 1)
        dx = (xe - xs) / cells[0]
        depth = max((ctrl.value("F 60", 0.0) or 0.0) - zs, (ctrl.value("F 72", 0.0, 4) or 0.0))
        speed = math.sqrt(G * max(depth, dx))
        if solver == "CFD":
            period = ctrl.value("B 93", 0.0, 1) or math.inf
            orbital = math.pi * (ctrl.value("B 93", 0.0) or 0.0) / period
            speed = orbital + math.sqrt(G * dx) if orbital else 2.0 * speed
        steps = (ctrl.value("N 41", 0.0) or 0.0) * speed / ((ctrl.value("N 47") or 0.3) * dx)
        return count, count * steps * COST.get(solver, 5e-6)


# ----------------------------------------------------------------------- theories
def _scenario(name: str, **values):
    return SCENARIOS[name](**values)


def _texts(scenario) -> dict[str, str]:
    return {**scenario.files(), **scenario.data_files()}


def _tail(run: Run, name: str, column: str, periods: float) -> tuple[np.ndarray, np.ndarray]:
    """The last ``periods`` waves of a series."""
    table = run.series(name)
    if table is None or column not in table.columns:
        raise ValueError(f"the run wrote no {name.lower()} {column}")
    time, values = table.time, table.columns[column]
    good = np.isfinite(values) & (np.abs(values) < 1e15)
    time, values = time[good], values[good]
    if len(time) < 2:
        raise ValueError(f"no values in {name.lower()} {column}")
    keep = time >= time[-1] - periods * (run.period or 1.0)
    return time[keep], values[keep]


def _heights(run: Run, values: np.ndarray) -> np.ndarray:
    """A gauge's heights over z = 0: CFD writes them so, the others from the still water."""
    cfd = run.ctrl.int("A 10", 6) == 6
    return values if cfd else values + (run.ctrl.value("F 60") or 0.0)


def _regular_wave(solver: str):
    return _scenario(
        "wave_flume", solver=solver, depth=0.5, height=0.06, period=1.5, test_section=3.0
    )


def _measure_wave(run: Run) -> Outcome:
    """At the last gauge, after three wavelengths: height and form against the theory."""
    time, eta = _tail(run, "Wave gauges", "P3", 6.0)
    there, theory = _tail(run, "Wave gauges (theory)", "P3", 6.0)
    wanted = np.interp(time, there, theory)
    first = zero_crossing(time, eta, time[0], time[-1])
    second = zero_crossing(there, theory, there[0], there[-1])
    if not first.n or not second.n:
        raise ValueError("no whole wave at the last gauge")
    apart = float(np.sqrt(np.mean((eta - wanted) ** 2)))
    return Outcome(
        [
            Measure("Wave height", first.hmean, second.hmean, "m",
                    _relative(first.hmean, second.hmean), 5.0),
            Measure("Difference over time, of the wave height", apart, 0.0, "m",
                    100.0 * apart / second.hmean, 10.0),
        ],
        [Curve("theory", there, theory, True), Curve("REEF3D", time, eta)],
        y_label="η [m]",
    )  # fmt: skip


#: Stoker's dam break: the water before and behind the dam, the dam's place [m]
STOKER = {"high": 1.0, "low": 0.2, "dam": 20.0, "length": 40.0}


def stoker(x: float, time: np.ndarray, high: float, low: float, dam: float) -> np.ndarray:
    """The depth over time at ``x`` after a dam at ``dam`` breaks between water ``high``
    and ``low`` deep (Stoker 1957): the rarefaction, the level behind the bore, the bore."""
    c0 = math.sqrt(G * high)

    def jump(h: float) -> float:  # 0 at the depth behind the bore
        return 2.0 * (c0 - math.sqrt(G * h)) - (h - low) * math.sqrt(
            0.5 * G * (h + low) / (h * low)
        )

    a, b = low, high
    for _ in range(80):
        middle = 0.5 * (a + b)
        a, b = (middle, b) if jump(middle) > 0 else (a, middle)
    behind = 0.5 * (a + b)
    speed = 2.0 * (c0 - math.sqrt(G * behind))
    bore = speed * behind / (behind - low)
    time = np.asarray(time, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (x - dam) / time
    s = np.where(time > 0, s, math.copysign(math.inf, x - dam))
    depth = np.where(s < bore, behind, low)
    fan = (2.0 * c0 - s) ** 2 / (9.0 * G)
    depth = np.where(s < speed - math.sqrt(G * behind), fan, depth)
    return np.where(s <= -c0, high, depth)


def _stoker_case(solver: str):
    return _scenario(
        "dam_break", solver=solver, column=STOKER["high"], column_length=STOKER["dam"],
        length=STOKER["length"], tailwater=STOKER["low"], duration=5.0,
        resolution=20.0,
    )  # fmt: skip


def _measure_stoker(run: Run) -> Outcome:
    out = Outcome(y_label="depth [m]")
    table = run.series("Wave gauges")
    if table is None:
        raise ValueError("the run wrote no wave gauges")
    apart = []
    for name in ("P2", "P3"):
        x = table.locations[name][0]
        time, depth = table.time, _heights(run, table.columns[name])
        exact = stoker(x, time, STOKER["high"], STOKER["low"], STOKER["dam"])
        apart.append(float(np.mean(np.abs(depth - exact))))
        out.curves += [
            Curve(f"Stoker, x = {x:g} m", time, exact, True),
            Curve(f"REEF3D, x = {x:g} m", time, depth),
        ]
        if name == "P2":
            behind = time > time[-1] - 1.5
            value, wanted = float(np.mean(depth[behind])), float(np.mean(exact[behind]))
            out.measures.append(
                Measure("Depth behind the bore", value, wanted, "m", _relative(value, wanted), 2.0)
            )
    mean = float(np.mean(apart))
    out.measures.append(
        Measure("Mean difference, of the step", mean, 0.0, "m",
                100.0 * mean / (STOKER["high"] - STOKER["low"]), 2.0)
    )  # fmt: skip
    return out


def _run_up_case(solver: str):
    """Synolakis' plane beach, 1:19.85, and his small wave: H/d 0.019 does not break."""
    return _scenario(
        "solitary_wave", solver=solver, depth=0.5, height=0.0095, slope=19.85, test_section=0.5,
        resolution=400.0,
    )  # fmt: skip


def _measure_run_up(run: Run) -> Outcome:
    scenario = _run_up_case("NHFLOW")
    table = run.series("Maximum run-up gauges") or run.series("Run-up gauges")
    if table is None:
        raise ValueError("the run wrote no run-up")
    column = next(c for c in table.names if not c.startswith("X"))
    values = table.columns[column]
    value = float(np.nanmax(values)) - (run.ctrl.value("F 60") or 0.0)
    wanted = scenario.run_up()
    return Outcome(
        [Measure("Run-up", value, wanted, "m", _relative(value, wanted), 5.0)],
        [
            Curve("REEF3D", table.time, values - (run.ctrl.value("F 60") or 0.0)),
            Curve("Synolakis (1987)", table.time[[0, -1]], np.full(2, wanted), True),
        ],
        y_label="run-up [m]",
    )


#: the cylinder of the diffraction case
DIFFRACTION = {"depth": 0.5, "height": 0.02, "period": 1.2, "diameter": 0.6}


def _diffraction_case(solver: str):
    # (seven periods: then the pile's own waves are back from the flume's sides)
    return _scenario(
        "waves_on_pile", solver=solver, test_section=2.0, width=4.8, duration=8.4, **DIFFRACTION
    )


def _measure_diffraction(run: Run) -> Outcome:
    """Over the last two periods before the sides count: the theory's cylinder stands alone."""
    period = DIFFRACTION["period"]
    until = _diffraction_case("NHFLOW").alone_until()
    time, force = _tail(run, "Force box 1", "Fx", math.inf)
    if time[-1] < until - 0.5 * period:
        raise ValueError(f"the run ended at {time[-1]:.3g} s, before {until:.3g} s")
    kept = (time > until - 2.0 * period) & (time <= until)
    omega = 2.0 * math.pi / period

    def waves(t):
        return np.column_stack([np.cos(omega * t), np.sin(omega * t), np.ones(len(t))])

    a, b, _mean = np.linalg.lstsq(waves(time[kept]), force[kept], rcond=None)[0]
    value, turn = math.hypot(a, b), math.atan2(b, a)
    wanted = maccamy_fuchs(**DIFFRACTION)
    return Outcome(
        [Measure("Force amplitude", value, wanted, "N", _relative(value, wanted), 5.0)],
        [
            Curve("MacCamy and Fuchs", time, wanted * np.cos(omega * time - turn), True),
            Curve("REEF3D", time, force),
        ],
        y_label="Fx [N]",
        notes=[
            f"over the two periods before t = {until:.3g} s, when the waves the cylinder sends "
            "out come back from the sides; the theory's force is drawn in step with the run's"
        ],
    )


def _weir_case(solver: str):
    return _scenario("channel_weir", solver=solver)


def _measure_weir(run: Run) -> Outcome:
    scenario = _weir_case("NHFLOW")
    table = run.series("Wave gauges")
    if table is None:
        raise ValueError("the run wrote no gauges")
    before = [n for n in table.names if table.locations[n][0] < scenario.place - 1.0]
    if not before:
        raise ValueError("no gauge before the weir")
    column = max(before, key=lambda n: table.locations[n][0])
    values = _heights(run, np.asarray(table.columns[column], float))
    last = table.time > 0.75 * table.time[-1]
    value, wanted = float(np.mean(values[last])), scenario.level_before()
    head = wanted - scenario.height
    return Outcome(
        [Measure("Level before the weir, of the head over it", value, wanted, "m",
                 100.0 * (value - wanted) / head, 12.0)],
        [
            Curve("critical flow over the crest", table.time[[0, -1]], np.full(2, wanted), True),
            Curve("REEF3D", table.time, values),
        ],
        y_label="water level [m]",
    )  # fmt: skip


def _stoker_texts(solver: str) -> dict[str, str]:
    """Hydrostatic, as the equations of the exact solution are: with the pressure of the
    vertical motion the bore has waves behind it."""
    texts = _texts(_stoker_case(solver))
    ctrl = ControlFile(CTRL, texts[CTRL])
    ctrl.set("A 220" if solver == "SFLOW" else "A 520", [0])
    return {**texts, CTRL: ctrl.text()}


def _run_up_texts(solver: str) -> dict[str, str]:
    """As the law is derived: long waves (hydrostatic) without friction. With the pressure of
    the vertical motion the run-up is some 5 % lower, with a smooth bed's friction 2 % more."""
    texts = _texts(_run_up_case(solver))
    ctrl = ControlFile(CTRL, texts[CTRL])
    ctrl.set("A 520", [0])
    ctrl.set("A 519", [0])
    return {**texts, CTRL: ctrl.text()}


def _theory(key, title, reference, solvers, case, measure) -> Benchmark:
    given = (_stoker_texts, _run_up_texts)
    files = case if case in given else lambda solver: _texts(case(solver))
    return Benchmark(key, title, reference, solvers, files, measure)


CASES: dict[str, Benchmark] = {
    one.key: one
    for one in (
        _theory(
            "regular_wave",
            "Regular waves along a flume",
            "Stokes' wave theory, three wavelengths after the generation zone",
            ("FNPF", "NHFLOW", "CFD"),
            _regular_wave,
            _measure_wave,
        ),
        _theory(
            "dam_break",
            "Dam break onto water",
            "Stoker (1957): the exact solution of the shallow water equations",
            ("SFLOW", "NHFLOW"),
            _stoker_texts,
            _measure_stoker,
        ),
        _theory(
            "solitary_run_up",
            "Run-up of a solitary wave on a beach",
            "Synolakis (1987), J. Fluid Mech. 185: the law of long waves that do not break "
            "(hydrostatic, no friction)",
            ("NHFLOW",),
            _run_up_texts,
            _measure_run_up,
        ),
        _theory(
            "pile_diffraction",
            "Wave force on a large cylinder",
            "MacCamy and Fuchs (1954): linear diffraction theory",
            ("NHFLOW",),
            _diffraction_case,
            _measure_diffraction,
        ),
        _theory(
            "weir",
            "Level before a broad-crested weir",
            "critical flow over the crest without losses",
            ("SFLOW", "NHFLOW", "CFD"),
            _weir_case,
            _measure_weir,
        ),
    )
}


# ----------------------------------------------------------------------- measurements
def _numbers(path: Path) -> np.ndarray:
    """The rows of numbers of a text file (tab, space, comma or semicolon between them);
    lines of words are left out."""
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = [p for p in re.split(r"[\s,;]+", line.strip()) if p]
        try:
            rows.append([float(p) for p in parts])
        except ValueError:
            continue
    rows = [r for r in rows if len(r) >= 2]
    if not rows:
        raise ValueError(f"{path.name} has no two columns of numbers")
    width = min(len(r) for r in rows)
    table = np.array([r[:width] for r in rows])
    return table[np.argsort(table[:, 0], kind="stable")]


def in_step(time, values, there, wanted, longest: float) -> float:
    """The shift of a measured series (``there``, ``wanted``) that brings it in step with
    the run's, up to ``longest`` either way: measurements have a clock of their own."""
    time, values = np.asarray(time, float), np.asarray(values, float)
    there, wanted = np.asarray(there, float), np.asarray(wanted, float)
    span = there[-1] - there[0]
    first = max(time[0] - there[0], time[-1] - there[-1] - longest)
    # measured from its own start to the run's end, the last full stretch of the run
    base = min(time[-1] - there[-1], max(first, 0.0)) if span <= time[-1] - time[0] else 0.0
    best, least = base, math.inf
    for shift in base + np.linspace(-longest, longest, 401):
        moved = there + shift
        inside = (moved >= time[0]) & (moved <= time[-1])
        if inside.sum() < 0.5 * len(moved):
            continue
        off = float(np.mean((np.interp(moved[inside], time, values) - wanted[inside]) ** 2))
        if off < least:
            best, least = shift, off
    return float(best)


def _measure_data(folder: Path, about: dict) -> Callable[[Run], Outcome]:
    def measure(run: Run) -> Outcome:
        out = Outcome()
        for one in about["compare"]:
            name, unit = str(one.get("name", one["column"])), str(one.get("unit", ""))
            table = run.series(one["series"])
            if table is None or one["column"] not in table.columns:
                raise ValueError(f"the run wrote no {one['series'].lower()}, {one['column']}")
            time = table.time
            values = table.columns[one["column"]] * float(one.get("scale", 1.0))
            good = np.isfinite(values) & (np.abs(values) < 1e15)
            time, values = time[good], values[good]
            data = _numbers(folder / one["data"])
            there, wanted = data[:, 0], data[:, 1] * float(one.get("data_scale", 1.0))
            limit = float(one.get("limit", 15.0))
            period = run.period or 0.5 * (there[-1] - there[0])
            shift = 0.0
            if one.get("shift", True):
                shift = in_step(time, values, there, wanted, 0.5 * period)
                if abs(shift) > 1e-9:
                    out.notes.append(f"{name}: the measurements are moved by {shift:.3g} s")
            there = there + shift
            low, high = max(there[0], time[0]), min(there[-1], time[-1])
            if high - low < 0.5 * (there[-1] - there[0]):
                raise ValueError(f"the run ends at {time[-1]:.4g} s, too early for {one['data']}")
            inside = (time >= low) & (time <= high)
            t, v = time[inside], values[inside]
            if one.get("waves", False):
                mine = zero_crossing(t, v - v.mean(), t[0], t[-1])
                keep = (there >= low) & (there <= high)
                its = zero_crossing(there[keep], wanted[keep] - wanted[keep].mean(), low, high)
                if not mine.n or not its.n:
                    raise ValueError(f"no whole wave in {name.lower()}")
                value, reference = mine.hmean, its.hmean
                text = f"{name}: from trough to crest"
            else:
                value, reference = float(v.max()), float(wanted.max())
                text = f"{name}: the largest"
            out.measures.append(
                Measure(text, value, reference, unit, _relative(value, reference), limit)
            )
            apart = float(np.sqrt(np.mean((np.interp(there, time, values) - wanted) ** 2)))
            out.measures.append(
                Measure(f"{name}: difference over time, of its range", apart, 0.0, unit,
                        100.0 * apart / float(np.ptp(wanted)), float(one.get("shape", limit)))
            )  # fmt: skip
            if not out.y_label:  # (the first is the one that is drawn)
                out.y_label = f"{name} [{unit}]" if unit else name
                out.curves = [
                    Curve("measured", there, wanted, True),
                    Curve("REEF3D", t, v),
                ]
        return out

    return measure


def read_case(folder: str | Path) -> Benchmark:
    """The validation case in a folder (its ``validation.json``, see the module doc);
    ValueError says what is missing."""
    folder = Path(folder).expanduser().resolve()
    try:
        about = json.loads((folder / CASE_FILE).read_text(encoding="utf-8"))
        compare = about["compare"]
        solvers = about["solver"]
        solvers = [solvers] if isinstance(solvers, str) else [str(one) for one in solvers]
        for one in compare:
            if not {"series", "column", "data"} <= set(one):
                raise ValueError(f"{CASE_FILE}: a comparison needs series, column and data")
            if not (folder / one["data"]).is_file():
                raise ValueError(f"{folder.name} has no {one['data']}")
    except OSError:
        raise ValueError(f"{folder} is no validation case (it has no {CASE_FILE})") from None
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"{folder / CASE_FILE} does not read: {error}") from None
    for name in (CTRL, CONTROL):
        if not (folder / name).is_file():
            raise ValueError(f"{folder.name} has no {name}")
    if not compare:
        raise ValueError(f"{CASE_FILE} compares nothing")

    def files(solver: str) -> dict[str, str]:
        out = {}
        for name in (CTRL, CONTROL):  # "ctrl.NHFLOW.txt" before "ctrl.txt"
            own = folder / name.replace(".txt", f".{solver}.txt")
            out[name] = (own if own.is_file() else folder / name).read_text(errors="replace")
        return out

    return Benchmark(
        str(about.get("key", folder.name)),
        str(about.get("title", folder.name)),
        str(about.get("source", "")),
        tuple(solvers),
        files,
        _measure_data(folder, about),
        folder,
    )


def library(own: str | Path | None = None) -> dict[str, Benchmark]:
    """All cases: LAGOON's and those in the folders of ``own`` (that do not read are left
    out)."""
    out = dict(CASES)
    places = [BUILT_IN, *([Path(own).expanduser()] if own else [])]
    for place in places:
        if not place.is_dir():
            continue
        for path in sorted(place.glob(f"*/{CASE_FILE}")):
            try:
                one = read_case(path.parent)
            except ValueError:
                continue
            out.setdefault(one.key, one)
    return out


# ======================================================================== a set of them
def make_suite(
    parent: str | Path, name: str, chosen: list[tuple[Benchmark, str]], processes: int = 1
) -> tuple[Path, list[Path]]:
    """A campaign of validation cases, (case, solver) each a run, in ``parent/name``;
    returns its folder and the runs'. ``processes``: M 10 of all."""
    parent = Path(parent).expanduser()
    folder = parent / name
    if not chosen:
        raise ValueError("no case is chosen")
    if folder.exists() and any(p.name != ".DS_Store" for p in folder.iterdir()):
        raise FileExistsError(f"{folder} is there already: choose another name")
    if not re.fullmatch(r"[\w.+ -]+", name) or name.strip(". ") == "":
        raise ValueError(f"{name!r} is not a name for a folder")
    folder.mkdir(parents=True, exist_ok=True)
    runs, record = [], []
    try:
        for number, (case, solver) in enumerate(chosen, 1):
            run = folder / f"{number:02d}_{case.key}_{solver}"
            run.mkdir()
            if case.folder is not None:
                for path in case.folder.iterdir():
                    if path.is_file() and not re.search(r"\.[A-Z]+\.txt$", path.name):
                        shutil.copy2(path, run / path.name)
            for file, text in case.files(solver).items():
                (run / file).write_text(text, encoding="utf-8")
            for file in (CTRL, CONTROL):
                there = ControlFile.read(run / file)
                there.set("M 10", [processes])
                there.write()
            runs.append(run)
            record.append({"folder": run.name, "values": [case.title, solver], "case": case.key})
        columns = [
            {"key": "validation:case", "label": "Case", "unit": "", "symbol": "case"},
            {"key": "validation:solver", "label": "Solver", "unit": "", "symbol": "solver"},
        ]
        texts = {
            RECORD: {"version": 1, "case": "", "parameters": columns, "runs": record},
            SUITE_FILE: {"version": 1, "runs": {r["folder"]: r["case"] for r in record}},
        }
        for file, data in texts.items():
            (folder / file).write_text(json.dumps(data, indent=1, ensure_ascii=False), "utf-8")
        with open(folder / TABLE, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["run", "Case", "Solver"])
            writer.writerows([r["folder"], *r["values"]] for r in record)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return folder, runs


def is_suite(folder: str | Path) -> bool:
    return (Path(folder) / SUITE_FILE).is_file()


@dataclass
class Checked:
    """A run of a validation: its case, and its outcome or why there is none."""

    run: Path
    key: str
    title: str
    solver: str
    reference: str = ""
    outcome: Outcome | None = None
    why: str = ""
    #: the REEF3D it was run with: version and commit
    version: str = ""

    @property
    def state(self) -> str:
        """ "agrees", "differs", or "" (nothing to say yet)."""
        if self.outcome is None:
            return ""
        return "agrees" if self.outcome.passed else "differs"


def reef3d_version(run: Path) -> str:
    """Version, branch and commit of the REEF3D of a run, from its log."""
    try:
        text = (run / "REEF3D_Log" / "REEF3D_Version.dat").read_text(errors="replace")
    except OSError:
        text = ""
    found = re.findall(r":\s*(\S+)", text)
    if found:
        return " ".join(found[:3])
    for path in sorted((run / "REEF3D_Case").glob("*_run.jsonl")):  # (FNPF, SFLOW)
        try:
            with open(path, encoding="utf-8", errors="replace") as file:
                return str(json.loads(file.readline()).get("reef3d", ""))
        except (OSError, ValueError):
            continue
    return ""


def evaluate(run: str | Path, case: Benchmark, solver: str = "") -> Checked:
    """A run of a case against its reference (its folder's own data, if it has some)."""
    run = Path(run)
    out = Checked(run, case.key, case.title, solver, case.reference, version=reef3d_version(run))
    try:
        code = int((run / "LAGOON_Run" / "exit").read_text().split()[0])
        if code:
            out.why = "the run failed"
            return out
    except (OSError, ValueError, IndexError):
        if not any(run.glob("REEF3D_*")) or (run / "LAGOON_Run" / "run.sh").is_file():
            out.why = "not finished"
            return out
    try:
        with np.errstate(all="ignore"):
            out.outcome = case.measure(Run(run))
    except (OSError, ValueError, KeyError, IndexError, StopIteration, ZeroDivisionError) as error:
        out.why = str(error) or type(error).__name__
    return out


def evaluate_suite(folder: str | Path, own: str | Path | None = None) -> list[Checked]:
    """Every run of a validation, in its order."""
    folder = Path(folder).expanduser()
    try:
        there = json.loads((folder / SUITE_FILE).read_text(encoding="utf-8"))["runs"]
    except (OSError, ValueError, KeyError):
        raise ValueError(f"{folder} is no validation") from None
    known = library(own)
    out = []
    for name, key in there.items():
        run = folder / name
        if not run.is_dir():
            continue
        solver = name.rsplit("_", 1)[-1]
        case = known.get(key)
        if (run / CASE_FILE).is_file():  # its data came along
            try:
                case = read_case(run)
            except ValueError as error:
                out.append(Checked(run, key, key, solver, why=str(error)))
                continue
        if case is None:
            out.append(Checked(run, key, key, solver, why="this case is not in the library"))
            continue
        out.append(evaluate(run, case, solver))
    return out


@dataclass
class Change:
    """A measure of a case in two validations."""

    title: str
    solver: str
    measure: str
    before: Measure
    after: Measure

    @property
    def moved(self) -> float:
        """How much the error moved, in points of %."""
        return self.after.error - self.before.error


def compare_suites(before: list[Checked], after: list[Checked]) -> list[Change]:
    """The measures both validations have, in the order of the later one."""
    first = {(c.key, c.solver, m.name): m for c in before if c.outcome for m in c.outcome.measures}
    return [
        Change(c.title, c.solver, m.name, first[c.key, c.solver, m.name], m)
        for c in after
        if c.outcome
        for m in c.outcome.measures
        if (c.key, c.solver, m.name) in first
    ]


def suites_beside(folder: str | Path) -> list[Path]:
    """The other validations in the same place, the latest first."""
    folder = Path(folder).expanduser().resolve()
    found = [p.parent for p in folder.parent.glob(f"*/{SUITE_FILE}") if p.parent != folder]
    return sorted(found, key=lambda p: (p / SUITE_FILE).stat().st_mtime, reverse=True)


def save_table(checked: list[Checked], path: str | Path) -> Path:
    """The comparison as CSV: a row per measure."""
    path = Path(path).expanduser()
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["case", "solver", "measure", "REEF3D", "reference", "unit", "error [%]",
             "limit [%]", "agrees", "compared with", "REEF3D version"]
        )  # fmt: skip
        for c in checked:
            if c.outcome is None:
                writer.writerow([c.title, c.solver, c.why, *[""] * 6, c.reference, c.version])
                continue
            for m in c.outcome.measures:
                writer.writerow(
                    [c.title, c.solver, m.name, f"{m.value:.6g}", f"{m.reference:.6g}", m.unit,
                     f"{m.error:.3g}", f"{m.limit:g}", "yes" if m.passed else "no",
                     c.reference, c.version]
                )  # fmt: skip
    return path


__all__ = [
    "CASES",
    "Benchmark",
    "Checked",
    "Curve",
    "Measure",
    "Outcome",
    "compare_suites",
    "evaluate",
    "evaluate_suite",
    "is_suite",
    "library",
    "make_suite",
    "read_case",
    "save_table",
    "suites_beside",
]
