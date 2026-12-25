# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""What every scenario shares: LAGOON's rules of thumb, the wave formulas, the grid
and the base class :class:`Scenario` (the facts, the files, the record line)."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import ClassVar

G = 9.81
#: the REEF3D module of A 10 by name
SOLVER_CODES = {"SFLOW": 2, "FNPF": 3, "NHFLOW": 5, "CFD": 6}
#: what each module is for, in a line (the scenario's choice of solver)
SOLVER_USE = {
    "FNPF": "fully nonlinear potential flow: fast, waves that do not break, no structures in them",
    "NHFLOW": "non-hydrostatic shallow water: waves and currents with structures, mild breaking",
    "CFD": "two-phase Navier-Stokes: breaking waves, impacts, flow around structures in detail",
    "SFLOW": "depth-averaged: rivers, long waves and large areas, fast",
}

#: LAGOON's rules of thumb (REEF3D's tutorials and test cases); the checks use them
RULES = {
    # cells per wavelength along x: below "low" the wave loses height on its way
    "cells_per_wavelength": {
        "FNPF": (20, 40),
        "NHFLOW": (20, 40),
        "CFD": (30, 60),
        "SFLOW": (20, 40),
    },
    # irregular waves: cells per peak wavelength (the short waves of the sea need them)
    "cells_per_peak_wavelength": {"FNPF": (40, 60), "NHFLOW": (40, 60), "CFD": (40, 80)},
    # CFD: cells over the wave height (the free surface is two or three cells thick)
    "cells_per_height": (3, 5),
    # layers in z (FNPF, NHFLOW: σ layers)
    "layers": (5, 10),
    # the generation zone and the numerical beach in wavelengths (relaxation)
    "generation_zone": 1.0,
    "beach": (1.0, 2.0),
    # CFD in an open channel: cells over the water depth; NHFLOW: layers
    "cells_per_depth": {"CFD": (10, 20), "NHFLOW": (5, 10)},
    # cells across a pier, a pile, a groyne's thickness
    "cells_per_diameter": (8, 12),
    # cells across a river's bed
    "cells_per_width": (5, 10),
    # how often the water passes through the channel before it is steady
    "flow_throughs": 3.0,
    # the time step's Courant number (N 47) of each module
    "courant": {"FNPF": 1.0, "NHFLOW": 0.5, "CFD": 0.25, "SFLOW": 0.3},
}

#: seconds per cell and time step on one process: REEF3D hans_dev (December 2026) on
#: one core of a cloud machine, the scenarios' 2D cases over 400 steps; a desktop is
#: faster. The first run in a folder gives the real figure (input_check._cost)
COST = {"FNPF": 1.5e-6, "NHFLOW": 2.5e-6, "CFD": 7.5e-6, "SFLOW": 3.0e-6}
#: bytes written per cell of a 3D output and per point of a free surface output
OUTPUT_BYTES = {"volume": 60, "surface": 40}


# ======================================================================== waves
def wavenumber(period: float, depth: float) -> float:
    """k of a wave of ``period`` in water ``depth`` deep: ω² = g k tanh(k d)."""
    omega = 2.0 * math.pi / period
    k = omega * omega / G  # deep water
    k = max(k, omega / math.sqrt(G * depth))  # shallow water bounds it from below
    for _ in range(60):
        t = math.tanh(k * depth)
        f = G * k * t - omega * omega
        df = G * t + G * k * depth * (1.0 - t * t)
        step = f / df
        k -= step
        if abs(step) < 1e-14 * k:
            break
    return k


def wavelength(period: float, depth: float) -> float:
    """L of a wave of ``period`` in water ``depth`` deep (linear dispersion)."""
    return 2.0 * math.pi / wavenumber(period, depth)


def group_velocity(period: float, depth: float) -> float:
    """c_g = c / 2 (1 + 2kd / sinh 2kd)."""
    k = wavenumber(period, depth)
    kd = k * depth
    c = 2.0 * math.pi / period / k
    return 0.5 * c * (1.0 + (2.0 * kd / math.sinh(2.0 * kd) if kd < 350 else 0.0))


def breaking_height(period: float, depth: float) -> float:
    """The highest wave before it breaks (Miche): 0.142 L tanh(kd)."""
    k = wavenumber(period, depth)
    return 0.142 * (2.0 * math.pi / k) * math.tanh(k * depth)


#: REEF3D's regular wave theories (B 92) by name
THEORIES = {
    2: "linear waves",
    4: "2nd-order Stokes waves",
    5: "5th-order Stokes waves",
    8: "5th-order cnoidal waves",
}


def wave_theory(height: float, period: float, depth: float) -> int:
    """The theory of B 92 for a regular wave: cnoidal where the Ursell number
    H L² / d³ is above 26 (long waves in shallow water), else Stokes by steepness:
    linear below H/L 0.01, 2nd order below 0.04, 5th order above."""
    length = wavelength(period, depth)
    ursell = height * length**2 / depth**3
    if ursell > 26.0:
        return 8
    steepness = height / length
    if steepness < 0.01:
        return 2
    if steepness < 0.04:
        return 4
    return 5


def _nice(value: float, digits: int = 2) -> float:
    """A number with two significant digits (cell sizes, times)."""
    if value <= 0:
        return value
    return float(f"{value:.{digits}g}")


def _time(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    if seconds < 2 * 86400:
        return f"{seconds / 3600:.1f} h"
    return f"{seconds / 86400:.1f} days"


def _bytes(n: float) -> str:
    for unit, size in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if n >= size:
            return f"{n / size:.3g} {unit}"
    return f"{n:.0f} B"


@dataclass
class Grid:
    """The grid a scenario makes: the domain, the cells and how they are given."""

    domain: tuple[float, float, float, float, float, float]
    cells: tuple[int, int, int]
    #: CFD: the cell size (B 1, cubes); FNPF and NHFLOW: None (B 2 with layers in z)
    cube: float | None = None
    #: FNPF: the layers drawn together at the free surface (B 103 5)
    stretched: bool = False

    @property
    def count(self) -> int:
        return self.cells[0] * self.cells[1] * self.cells[2]

    @property
    def dx(self) -> float:
        return (self.domain[1] - self.domain[0]) / self.cells[0]


# ======================================================================== scenarios
@dataclass
class Scenario:
    """What every scenario has: the module, the processes, how long to run."""

    solver: str = "NHFLOW"
    #: simulated time [s]; 0: worked out (see :meth:`end_time`)
    duration: float = 0.0
    #: processes (M 10 in both files, mpirun -np)
    processes: int = 1

    #: its name in :data:`SCENARIOS` and in the record line
    key: ClassVar[str] = ""
    title: ClassVar[str] = "Scenario"
    #: a line on it for the dialog
    description: ClassVar[str] = ""
    solvers: ClassVar[tuple[str, ...]] = ()

    # --------------------------------------------------------------- to override
    def grid(self) -> Grid:
        raise NotImplementedError

    def end_time(self) -> float:
        raise NotImplementedError

    def speed(self) -> float:
        """The speed the time step follows: FNPF and NHFLOW the waves' celerity plus
        the flow; CFD the flow plus √(g dx) (as REEF3D's time steps came out)."""
        raise NotImplementedError

    def own_facts(self) -> list[tuple[str, str]]:
        return []

    def own_findings(self) -> list[tuple[str, str]]:
        return []

    def output_interval(self) -> tuple[float, float]:
        """(3D output, free surface output) every … seconds."""
        raise NotImplementedError

    def uses(self, name: str) -> bool:
        """Whether a value counts with the others as they are (the layers in z do not in
        CFD): the dialog greys out what does not."""
        return not (name == "layers" and self.solver in ("CFD", "SFLOW"))

    def data_files(self) -> dict[str, str]:
        """Input files beside control.txt and ctrl.txt (geo.dat), by name."""
        return {}

    def reflection_gauges(self) -> tuple[int, ...] | None:
        """The wave gauges (1, 2, ...) a reflection is taken from: those on the side the
        waves come from; empty: all; None: the gauges are not for that."""
        return ()

    def result_gauges(self) -> tuple[int, ...]:
        """The wave gauges a campaign's results start with; empty: the first three."""
        return ()

    def suggested(self) -> list[tuple[str, dict[str, str]]]:
        """Campaigns that suit it: (name, {parameter: its values as the dialog of all
        combinations takes them})."""
        return []

    def result_formulas(self) -> dict[str, str]:
        """Columns worked out from the others that its campaigns' results start with."""
        return {}

    def control_lines(self) -> list[str]:
        raise NotImplementedError

    def ctrl_lines(self) -> list[str]:
        raise NotImplementedError

    # --------------------------------------------------------------- common
    def courant(self) -> float:
        """The Courant number of the time step (N 47)."""
        return RULES["courant"][self.solver]

    def time_step(self) -> float:
        grid = self.grid()
        size = grid.cube if grid.cube else min(grid.dx, (grid.domain[5] - grid.domain[4]))
        return RULES["courant"][self.solver] * size / max(self.speed(), 1e-9)

    def steps(self) -> int:
        return math.ceil(self.end_time() / self.time_step())

    def output_size(self) -> float:
        grid = self.grid()
        volume_every, surface_every = self.output_interval()
        end = self.end_time()
        volume = grid.count * OUTPUT_BYTES["volume"] * (end / volume_every + 1)
        surface = (
            grid.cells[0] * grid.cells[1] * OUTPUT_BYTES["surface"] * (end / surface_every + 1)
        )
        return volume + surface

    def run_time(self) -> float:
        """Seconds on :attr:`processes` processes, rough (:data:`COST`)."""
        return self.grid().count * self.steps() * COST[self.solver] / max(self.processes, 1)

    def facts(self) -> list[tuple[str, str]]:
        """What the scenario works out, as (name, text) for a table."""
        grid = self.grid()
        nx, ny, nz = grid.cells
        facts = self.own_facts()
        what = "cells" if grid.cube else "cells (x, y, layers in z)"
        facts.append(("Grid", f"{nx} × {ny} × {nz} = {grid.count:,} {what}"))
        if grid.cube:
            facts.append(("Cell size", f"{grid.cube:.3g} m"))
        else:
            facts.append(("Cell size along x", f"{grid.dx:.3g} m"))
        facts.append(
            ("Simulated time", f"{self.end_time():.4g} s in about {self.steps():,} time steps")
        )
        facts.append(("Output", f"about {_bytes(self.output_size())}"))
        on = f"on {self.processes} processes" if self.processes > 1 else "on one process"
        facts.append(("Run time", f"roughly {_time(self.run_time())} {on}"))
        return facts

    def findings(self) -> list[tuple[str, str]]:
        """What is likely not meant, as (level, message): "error", "warning", "note"."""
        found = self.own_findings()
        per_process = self.grid().count / max(self.processes, 1)
        if per_process > 3_000_000:
            found.append(
                ("note", f"{per_process:,.0f} cells per process: more processes run it faster")
            )
        return found

    def files(self) -> dict[str, str]:
        """The texts of control.txt and ctrl.txt; ctrl.txt ends with the scenario itself
        (:meth:`record`)."""
        return {
            "control.txt": "\n".join(self.control_lines()) + "\n",
            "ctrl.txt": "\n".join([*self.ctrl_lines(), self.record()]) + "\n",
        }

    def record(self) -> str:
        """The scenario and its values as a comment line, from which
        :func:`recorded_scenario` makes it again: a campaign varies them."""
        values = (f"{f.name}={getattr(self, f.name)}" for f in fields(self))
        return " ".join([RECORD, self.key, *values])

    def write(self, folder: str | Path, overwrite: bool = False) -> Path:
        """Write control.txt and ctrl.txt (and geo.dat, if it has one) into ``folder``
        (made if needed); an existing file is kept unless ``overwrite``."""
        folder = Path(folder).expanduser()
        folder.mkdir(parents=True, exist_ok=True)
        texts = {**self.files(), **self.data_files()}
        taken = [name for name in texts if (folder / name).exists()]
        if taken and not overwrite:
            raise FileExistsError(f"{folder} has {' and '.join(taken)} already")
        for name, text in texts.items():
            (folder / name).write_text(text)
        return folder

    def with_values(self, **values) -> Scenario:
        return replace(self, **values)

    @classmethod
    def parameters(cls) -> list[str]:
        return [f.name for f in fields(cls)]


def _line(code: str, values, comment: str) -> str:
    text = f"{code} " + " ".join(_fmt(v) for v in values)
    return f"{text:<33} // {comment}"


def _fmt(value) -> str:
    if isinstance(value, int):
        return str(value)
    return f"{value:.6g}"


def _run_control(processes: int) -> list[str]:
    return [
        "// the run",
        _line("M 10", [processes], "processes"),
        _line("M 20", [2], "decomposition: improved rectangular"),
    ]


def _time_lines(scenario: Scenario) -> list[str]:
    return [
        "// time",
        _line("N 41", [scenario.end_time()], "simulated time [s]"),
        _line("N 47", [scenario.courant()], "Courant number of the time step"),
    ]


def _output_lines(scenario: Scenario) -> list[str]:
    volume_every, surface_every = scenario.output_interval()
    lines = ["// output", _line("P 10", [1], "3D output (VTU)")]
    if scenario.solver == "SFLOW":  # its output is the free surface and the bed
        lines[1] = _line("P 10", [1], "output of the free surface and the bed")
        return [*lines, _line("P 182", [surface_every], "output every … s")]
    return [
        *lines,
        _line("P 30", [volume_every], "3D output every … s"),
        _line("P 180", [1], "free surface output"),
        _line("P 182", [surface_every], "free surface output every … s"),
    ]


def _gauge_lines(points, theory: bool = False) -> list[str]:
    lines = [_line("P 51", [_nice(x, 5), _nice(y, 5)], "wave gauge at x, y [m]") for x, y in points]
    if theory:
        lines += [
            _line("P 50", [_nice(x, 5), _nice(y, 5)], "the theory's wave at the gauge")
            for x, y in points
        ]
    return lines


def _sides(side_x0: tuple[int, str], side_x1: tuple[int, str], walls: bool) -> list[str]:
    side = 21 if walls else 3
    side_text = "wall" if walls else "symmetry plane (a wall without friction)"
    return [
        "// the sides of the domain",
        _line("C 11", [side_x0[0]], f"x start: {side_x0[1]}"),
        _line("C 12", [side], f"y end: {side_text}"),
        _line("C 13", [side], f"y start: {side_text}"),
        _line("C 14", [side_x1[0]], f"x end: {side_x1[1]}"),
        _line("C 15", [21], "z start: the bed, a wall"),
        _line("C 16", [3], "z end: the top, open (symmetry plane)"),
    ]


RECORD = "// LAGOON scenario:"
