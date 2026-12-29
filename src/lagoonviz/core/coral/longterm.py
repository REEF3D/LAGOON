# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Long-term fatigue of a turbine's structure from a scatter diagram of sea states
(no Qt).

A scatter diagram is a list of sea states (:class:`SeaState`: Hs, Tp, the waves'
direction in the model's frame, the mean wind at the hub, how often it occurs),
read from a table (:func:`read_csv`) or binned from a hindcast's hourly series at
the site (:func:`from_series`). For every sea state CORAL runs the builder's model
standalone in its own JONSWAP sea and steady wind (:func:`case_text`,
:func:`write_cases`, :func:`run_cases`: one folder per state and seed, run in
parallel, a folder already run is kept), and the damage of each hot spot over the
counted time becomes damage per year weighted by the state's probability
(:func:`evaluate`):

    D_year = sum_i p_i d_i / T_i * (seconds of a year),   life = 1 / (DFF D_year)

The hot spots: the jacket's brace joints (:func:`~.fatigue.jacket_fatigue`, with
Efthymiou's SCFs) and, for every turbine, plain welded sections of the tower base
and of a monopile at the mudline (:func:`section_fatigue`: the nominal stress
N/A + M/W at 16 points around the tube, an SCF for the girth weld, the D curve
with its thickness correction).

The rotor: an RNA modelled as its rotor operates between cut-in and cut-out and
idles outside (``rotor`` "auto"), or keeps the model's mode; a lumped RNA has no
aerodynamics (said in the notes). The wind blows along the rotor's axis (+x);
the waves come from the scatter diagram's direction.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import subprocess
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from lagoonviz.core.coral.base import reachable
from lagoonviz.core.coral.fatigue import (
    YEAR,
    HotSpot,
    damage,
    equivalent_range,
    rainflow,
    read_output,
)

#: the folder of the runs in the case folder
FOLDER = "CORAL_longterm"
#: the scatter diagram's file in the case folder
SCATTER = "coral_scatter.csv"
MARK = "# lagoon-longterm:"
POINTS = 16


@dataclass
class SeaState:
    """One sea state: Hs (m), Tp (s), the direction the waves travel (deg,
    counter-clockwise from the model's x-axis), the mean wind at the hub (m/s), how
    often it occurs (a fraction of the time)."""

    Hs: float
    Tp: float
    direction: float = 0.0
    U: float = 0.0
    probability: float = 0.0
    gamma: float = 3.3


#: the transient left out of a run that starts settled, and of one that does not (s)
TRANSIENT_SETTLED = 30.0
TRANSIENT_UNSETTLED = 100.0


@dataclass
class Settings:
    """How the sea states are run and counted."""

    #: time counted per run (s), after the transient
    duration: float = 600.0
    transient: float = TRANSIENT_SETTLED
    #: each run starts settled: CORAL's static equilibrium first, with an operating rotor's
    #: mean thrust ("static thrust", CORAL patch 0179), so the transient is short
    settle: bool = True
    #: random seeds per sea state (their damage averaged)
    seeds: int = 1
    #: wave components of each sea (0: CORAL's 200); fewer run faster
    components: int = 0
    #: CORAL runs at once (0: the cores but one)
    cores: int = 0
    #: design fatigue factor (life = 1 / (DFF D_year))
    dff: float = 1.0
    #: "auto": operating between cut-in and cut-out, idling outside; "model": as it is
    rotor: str = "auto"
    cut_in: float = 3.0
    cut_out: float = 25.0
    tower_curve: str = "D-air"
    tower_scf: float = 1.0
    pile_curve: str = "D-seawater-CP"
    pile_scf: float = 1.0


@dataclass
class Scatter:
    states: list[SeaState] = field(default_factory=list)
    settings: Settings = field(default_factory=Settings)
    source: str = ""

    @property
    def total(self) -> float:
        return float(sum(s.probability for s in self.states))

    def normalized(self) -> Scatter:
        """The probabilities scaled to sum to 1."""
        total = self.total
        if total <= 0:
            return self
        states = [SeaState(**{**asdict(s), "probability": s.probability / total})
                  for s in self.states]  # fmt: skip
        return Scatter(states, self.settings, self.source)


# ---------------------------------------------------------------- the table
_NAMES = {
    "Hs": ("hs", "hm0", "swh"),
    "Tp": ("tp", "peak_period"),
    "direction": ("direction", "dir", "mwd", "theta"),
    "U": ("u", "wind", "ws", "u_hub", "uhub"),
    "probability": ("probability", "prob", "p", "frequency"),
    "hours": ("hours", "hours_per_year", "h_year", "occurrence"),
    "gamma": ("gamma",),
}


def read_csv(text: str) -> Scatter:
    """A scatter diagram from a table: columns Hs, Tp and the probability (or the
    hours per year), optionally the direction (deg, travelling, model frame), the
    wind U and gamma; commas, semicolons or blanks between them; '#' comments, and
    the settings LAGOON keeps on a line of their own."""
    settings, source, rows = Settings(), "", []
    for line in text.splitlines():
        if line.startswith(MARK):
            data = json.loads(line[len(MARK) :])
            source = data.pop("source", "")
            settings = Settings(**{k: v for k, v in data.items() if k in Settings.__annotations__})
        elif line.strip() and not line.lstrip().startswith("#"):
            rows.append(line)
    if not rows:
        return Scatter([], settings, source)
    sample = rows[0]
    delimiter = "," if "," in sample else ";" if ";" in sample else None
    split = (lambda r: next(csv.reader([r], delimiter=delimiter))) if delimiter else str.split
    header = [h.strip().lower() for h in split(rows[0])]
    columns: dict[str, int] = {}
    for key, names in _NAMES.items():
        for i, h in enumerate(header):
            if h in names or h == key.lower():
                columns.setdefault(key, i)
    if "Hs" not in columns or "Tp" not in columns:
        raise ValueError("the scatter table needs columns Hs and Tp (and a probability)")
    if "probability" not in columns and "hours" not in columns:
        raise ValueError("the scatter table needs a probability or an hours column")
    states = []
    for r in rows[1:]:
        cells = [c.strip() for c in split(r)]
        try:

            def get(key, default=0.0, cells=cells):
                return float(cells[columns[key]]) if key in columns else default

            p = get("probability") if "probability" in columns else get("hours")
            states.append(
                SeaState(get("Hs"), get("Tp"), get("direction"), get("U"), p, get("gamma", 3.3))
            )
        except (ValueError, IndexError) as error:
            raise ValueError(f"scatter table, row {r!r}: {error}") from None
    scatter = Scatter(states, settings, source)
    if "probability" not in columns:  # hours: their share of the year
        scatter = scatter.normalized()
    return scatter


def write_csv(scatter: Scatter) -> str:
    out = io.StringIO()
    keep = {"source": scatter.source, **asdict(scatter.settings)}
    out.write(MARK + " " + json.dumps(keep) + "\n")
    out.write(
        "# sea states: Hs (m), Tp (s), direction the waves travel (deg, counter-clockwise "
        "from the model's x), wind at the hub U (m/s), probability, JONSWAP gamma\n"
    )
    out.write("Hs,Tp,direction,U,probability,gamma\n")
    for s in scatter.states:
        out.write(f"{s.Hs:g},{s.Tp:g},{s.direction:g},{s.U:g},{s.probability:.6g},{s.gamma:g}\n")
    return out.getvalue()


def from_series(
    hs,
    tp,
    dir_from,
    wind=None,
    to_model: Callable | None = None,
    hs_bin: float = 1.0,
    tp_bin: float = 2.0,
    sectors: int = 8,
    least: float = 0.0,
    source: str = "",
) -> Scatter:
    """A scatter diagram binned from a hindcast's series: Hs in bins of ``hs_bin``,
    Tp of ``tp_bin``, the direction the waves come from (deg, clockwise from north)
    in ``sectors`` sectors (1: all directions together), the wind the mean of the
    hours in each bin; ``to_model(east, north)``: a direction into the model's frame
    (default: east is x, north is y). States less often than ``least`` are left out
    and the rest scaled to sum to 1 (said in ``source``)."""
    hs, tp = np.asarray(hs, float), np.asarray(tp, float)
    dir_from = np.asarray(dir_from, float)
    wind = np.zeros_like(hs) if wind is None else np.asarray(wind, float)
    ok = np.isfinite(hs) & np.isfinite(tp) & (hs > 0) & (tp > 0)
    if sectors > 1:
        ok &= np.isfinite(dir_from)
    hs, tp, dir_from, wind = hs[ok], tp[ok], dir_from[ok], wind[ok]
    n = len(hs)
    if not n:
        raise ValueError("the hindcast has no waves to bin")
    ih = np.floor(hs / hs_bin).astype(int)
    it = np.floor(tp / tp_bin).astype(int)
    width = 360.0 / max(sectors, 1)
    idir = np.floor(((dir_from + width / 2) % 360.0) / width).astype(int) if sectors > 1 else 0 * ih
    keys = np.stack([ih, it, idir], axis=1)
    found, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    states = []
    for k, (a, b, c) in enumerate(found):
        p = counts[k] / n
        if p < least:
            continue
        u = float(np.nanmean(wind[inverse == k])) if np.any(inverse == k) else 0.0
        direction = 0.0
        if sectors > 1:
            frm = c * width  # the sector's middle, where the waves come from
            to = math.radians(frm + 180.0)  # where they travel, clockwise from north
            east, north = math.sin(to), math.cos(to)
            x, y = to_model(east, north) if to_model else (east, north)
            direction = math.degrees(math.atan2(float(y), float(x))) % 360.0
        states.append(
            SeaState(
                round(float((a + 0.5) * hs_bin), 4),
                round(float((b + 0.5) * tp_bin), 4),
                round(float(direction), 2),
                round(u if math.isfinite(u) else 0.0, 3),
                float(p),
            )
        )
    kept = sum(s.probability for s in states)
    note = f"{n} hours binned"
    if kept < 1 - 1e-9:
        note += f"; {100 * (1 - kept):.2g} % of the time in rarer states left out"
    scatter = Scatter(states, Settings(), f"{source}: {note}" if source else note)
    return scatter.normalized()


# ---------------------------------------------------------------- the runs
def seeds_of(settings: Settings) -> list[int]:
    return list(range(1, max(1, int(settings.seeds)) + 1))


def case_name(index: int, seed: int) -> str:
    return f"ss{index + 1:03d}_seed{seed}"


def run_model(model, state: SeaState, settings: Settings, seed: int):
    """The model in the sea state: CORAL's own JONSWAP waves, the wind at the hub,
    the rotor operating or idling, the run's length."""
    m = model.copy()
    m.waves.kind, m.waves.H, m.waves.T = "jonswap", state.Hs, state.Tp
    m.waves.direction, m.waves.gamma, m.waves.seed = state.direction, state.gamma, seed
    m.end = settings.transient + settings.duration
    rotor = getattr(m, "rotor", None)
    if rotor is not None and rotor.modelled:
        rotor.wind = max(state.U, 0.0)
        if settings.rotor == "auto":
            rotor.mode = "operating" if settings.cut_in <= state.U <= settings.cut_out else "idling"
    if hasattr(m, "fatigue"):
        m.fatigue.sensors = True
    return m


def start_line(model) -> str:
    """CORAL's static equilibrium at the start of a run: with an operating rotor its
    aerodynamic loads at the initial speed (the mean thrust: CORAL holds the rotor,
    patch 0179), else gravity, buoyancy and the mean of the other loads."""
    rotor = getattr(model, "rotor", None)
    operating = rotor is not None and rotor.modelled and rotor.mode == "operating"
    return "static thrust" if operating else "static"


def case_text(model, state: SeaState, settings: Settings, seed: int, files: str = "") -> str:
    m = run_model(model, state, settings, seed)
    text = m.text(files=files, extra=[start_line(m)] if settings.settle else None)
    if settings.components > 0:
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if line.startswith("waves jonswap") and " n " not in f" {line} ":
                lines[i] = f"{line} n {int(settings.components)}"
        text = "\n".join(lines) + "\n"
    return text


def write_cases(model, scatter: Scatter, folder, files: str = "") -> list[Path]:
    """One folder per sea state and seed with its coral.txt (and the scatter diagram
    beside them); returns the folders."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / SCATTER).write_text(write_csv(scatter), encoding="utf-8")
    made = []
    for i, state in enumerate(scatter.states):
        for seed in seeds_of(scatter.settings):
            case = folder / case_name(i, seed)
            case.mkdir(exist_ok=True)
            text = case_text(model, state, scatter.settings, seed, reachable(files, case))
            path = case / "coral.txt"
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                path.write_text(text, encoding="utf-8")
                for old in ("done", "log.txt"):
                    (case / old).unlink(missing_ok=True)
            made.append(case)
    (folder / "run_all.sh").write_text(
        "#!/bin/sh\n# the sea states one after another: CORAL in each folder (LAGOON runs "
        'them in parallel)\nfor d in ss*/; do (cd "$d" && [ -f done ] || '
        "(CORAL coral.txt > log.txt 2>&1 && touch done)); done\n",
        encoding="utf-8",
    )
    return made


def is_done(case: Path) -> bool:
    return (case / "done").is_file()


def run_cases(
    cases: list[Path],
    executable,
    cores: int = 0,
    progress: Callable[[float, str], None] | None = None,
    stop: threading.Event | None = None,
) -> list[str]:
    """CORAL in every case folder not yet run, ``cores`` at once; ``progress(fraction,
    text)``; ``stop`` cancels (the runs going on are ended). Returns the problems."""
    from lagoonviz.core.coral.run import find_coral

    program = find_coral(executable)
    if program is None:
        raise ValueError("CORAL was not found ('make coral' in REEF3D's source)")
    todo = [c for c in cases if not is_done(c)]
    cores = cores if cores > 0 else max(1, (os.cpu_count() or 2) - 1)
    problems: list[str] = []
    finished = [len(cases) - len(todo)]
    running: set = set()
    lock = threading.Lock()

    def one(case: Path) -> None:
        if stop is not None and stop.is_set():
            return
        with open(case / "log.txt", "w", encoding="utf-8") as log:
            p = subprocess.Popen([str(program), "coral.txt"], cwd=case, stdout=log, stderr=log)
            with lock:
                running.add(p)
            code = p.wait()
            with lock:
                running.discard(p)
        with lock:
            finished[0] += 1
            if code == 0:
                (case / "done").touch()
            elif not (stop is not None and stop.is_set()):
                tail = (case / "log.txt").read_text(errors="replace").strip().splitlines()[-1:]
                problems.append(f"{case.name}: {tail[0] if tail else f'exit code {code}'}")
            if progress is not None:
                progress(finished[0] / max(len(cases), 1), f"{finished[0]} of {len(cases)} runs")

    if progress is not None:
        progress(finished[0] / max(len(cases), 1), f"{finished[0]} of {len(cases)} runs")
    watcher = None
    if stop is not None:

        def watch():
            stop.wait()
            with lock:
                for p in running:
                    p.terminate()

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
    with ThreadPoolExecutor(max_workers=cores) as pool:
        list(pool.map(one, todo))
    return problems


# ---------------------------------------------------------------- the hot spots
def section_fatigue(columns: dict, prefix: str, D: float, t: float, curve: str, scf: float,
                    label: str, seconds: float) -> list[HotSpot]:  # fmt: skip
    """The damage at 16 points around a tube's section from a beam sensor's loads
    (``<prefix>_Fz`` along the tube, ``_Mx``, ``_My`` across it): the nominal stress
    N/A + M/W times the girth weld's SCF, rainflow, the S-N curve with the
    thickness correction."""
    names = [f"{prefix}_{c}" for c in ("Fz", "Mx", "My")]
    if not all(n in columns for n in names) or D <= 0 or not 0 < t < D / 2:
        return []
    N, Mx, My = (np.asarray(columns[n], float) for n in names)
    Di = D - 2 * t
    A = math.pi / 4 * (D**2 - Di**2)
    W = math.pi / 64 * (D**4 - Di**4) / (D / 2)
    spots = []
    for k in range(POINTS):
        a = 2 * math.pi * k / POINTS
        sigma = scf * (N / A + (Mx * math.sin(a) - My * math.cos(a)) / W)
        r, _m, n = rainflow(sigma)
        spots.append(
            HotSpot(label, "section", k + 1, damage(r, n, curve, t), seconds,
                    equivalent_range(r, n), float(r.max()) if len(r) else 0.0)
        )  # fmt: skip
    return spots


def wall(station, E: float) -> float:
    """A station's wall thickness: its own, or for a tower given as a table of mass and
    stiffness (an OpenFAST import: ElastoDyn has no wall) the tube of its diameter whose
    second moment of area is EI/E, (D^4 - (D - 2t)^4) pi/64 = EI/E; 0 if none fits."""
    if station.t > 0:
        return station.t
    if station.EI <= 0 or station.D <= 0 or E <= 0:
        return 0.0
    rest = station.D**4 - 64.0 * station.EI / (E * math.pi)
    if rest <= 0:
        return 0.0
    return 0.5 * (station.D - rest**0.25)


def sections(model, settings: Settings) -> list[tuple[str, str, float, float, str, float]]:
    """The model's welded sections: (label, sensor prefix, D, t, S-N curve, SCF). A
    tower given as a table takes the wall of its stiffness (:func:`wall`)."""
    found = []
    n = model.name
    E = getattr(getattr(model, "steel", None), "E", 2.1e11)
    tower = sorted(getattr(model, "tower", []) or [], key=lambda s: s.z)
    t_tower = wall(tower[0], E) if tower else 0.0
    if tower and 0 < t_tower < tower[0].D / 2:
        found.append(("tower base", f"{n}_twr", tower[0].D, t_tower, settings.tower_curve,
                      settings.tower_scf))  # fmt: skip
    pile = sorted(getattr(model, "pile", []) or [], key=lambda s: s.z)
    if model.kind == "monopile" and pile and pile[0].t > 0:
        found.append(("monopile at the mudline", f"{n}_mud", pile[0].D, pile[0].t,
                      settings.pile_curve, settings.pile_scf))  # fmt: skip
    return found


def spots_of_run(model, settings: Settings, output) -> tuple[list[HotSpot], float, list[str]]:
    """The hot spots of one run's output (from the end of the transient)."""
    from lagoonviz.core.coral.fatigue import jacket_fatigue

    names, data = read_output(output)
    columns = {name: data[:, i] for i, name in enumerate(names) if i < data.shape[1]}
    t = columns.get("t")
    if t is None:
        raise ValueError(f"{output}: no time column")
    keep = t >= settings.transient
    seconds = float(t[keep][-1] - t[keep][0]) if keep.sum() > 1 else 0.0
    kept = {k: v[keep] for k, v in columns.items()}
    spots: list[HotSpot] = []
    notes: list[str] = []
    for label, prefix, D, th, curve, scf in sections(model, settings):
        found = section_fatigue(kept, prefix, D, th, curve, scf, label, seconds)
        if not found:
            notes.append(f"{label}: no loads {prefix}_Fz/_Mx/_My in the output")
        spots += found
    if model.kind == "jacket":
        j = jacket_fatigue(model, {**kept, "t": kept["t"]}, from_time=-math.inf)
        spots += j.spots
        notes += j.notes[:2]
    return spots, seconds, notes


@dataclass
class LongSpot:
    """A hot spot over the long term."""

    where: str  # "tower base", a joint "jkt_x0_1a.b"
    side: str  # "section", "chord", "brace"
    point: int
    per_year: float  # damage per year (without the DFF)
    #: the damage per year of each sea state (its probability included)
    by_state: list[float] = field(default_factory=list)

    def life(self, dff: float = 1.0) -> float:
        return 1.0 / (dff * self.per_year) if self.per_year > 0 else math.inf


@dataclass
class LongTerm:
    spots: list[LongSpot] = field(default_factory=list)
    #: the sea states counted, their probability sum
    counted: int = 0
    coverage: float = 0.0
    dff: float = 1.0
    notes: list[str] = field(default_factory=list)

    def worst(self, n: int = 10) -> list[LongSpot]:
        return sorted(self.spots, key=lambda s: -s.per_year)[:n]

    def by_place(self) -> dict[str, LongSpot]:
        """Each place's worst point."""
        found: dict[str, LongSpot] = {}
        for s in self.spots:
            key = s.where
            if key not in found or s.per_year > found[key].per_year:
                found[key] = s
        return found


def output_name(model) -> str:
    return f"{model.name}.dat"


def evaluate(model, scatter: Scatter, folder) -> LongTerm:
    """The long-term damage from the runs in ``folder`` (those not run are left out
    and said)."""
    folder = Path(folder)
    settings = scatter.settings
    total: dict[tuple, list[float]] = {}
    result = LongTerm(dff=settings.dff)
    count = len(scatter.states)
    missing = []
    for i, state in enumerate(scatter.states):
        per_second = {}
        runs = 0
        for seed in seeds_of(settings):
            case = folder / case_name(i, seed)
            out = case / output_name(model)
            if not is_done(case) or not out.is_file():
                continue
            spots, seconds, notes = spots_of_run(model, settings, out)
            for note in notes:
                if note not in result.notes:
                    result.notes.append(note)
            if seconds <= 0:
                continue
            runs += 1
            for h in spots:
                key = (h.joint, h.side, h.point)
                per_second[key] = per_second.get(key, 0.0) + h.damage / seconds
        if not runs:
            missing.append(i)
            continue
        result.counted += 1
        result.coverage += state.probability
        for key, d in per_second.items():
            yearly = state.probability * d / runs * YEAR
            total.setdefault(key, [0.0] * count)[i] = yearly
    for (where, side, point), by_state in total.items():
        result.spots.append(LongSpot(where, side, point, float(sum(by_state)), by_state))
    if missing:
        result.notes.insert(0, f"{len(missing)} of {count} sea states not run yet")
    tower = sorted(getattr(model, "tower", []) or [], key=lambda s: s.z)
    if tower and tower[0].t <= 0:
        E = getattr(getattr(model, "steel", None), "E", 2.1e11)
        t = wall(tower[0], E)
        result.notes.append(
            f"tower base: the wall {1000 * t:.1f} mm of the tower table's stiffness at D "
            f"{tower[0].D:g} m"
            if t > 0
            else "tower base: no wall fits the tower table's stiffness at its diameter: left out"
        )
    return result
