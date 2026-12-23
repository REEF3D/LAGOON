# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""New cases from a scenario: a wave flume or an open channel (no Qt).

A scenario asks only what a first run needs (the water depth, the wave or the
discharge, the length, how fine), works out the rest (the wavelength, the zones,
the grid, how long to run, what to write) and writes DIVEMesh's ``control.txt``
and REEF3D's ``ctrl.txt`` with a comment on every line::

    flume = WaveFlume(solver="NHFLOW", depth=1.0, height=0.1, period=2.0)
    for name, text in flume.facts():  print(name, text)
    for level, message in flume.findings():  print(level, message)
    flume.write("~/runs/flume")       # control.txt and ctrl.txt

    channel = OpenChannel(solver="CFD", discharge=0.5, width=1.0, depth=0.5)

The numbers it works out:

- waves: the wavelength from the dispersion relation, the wave theory REEF3D uses
  (linear, 2nd- or 5th-order Stokes, cnoidal: by steepness and Ursell number), the
  breaking limit (Miche), the generation zone one and the numerical beach two
  wavelengths long, gauges along the test section, the time for the waves to cross
  it (group velocity) plus ten periods;
- open channels: the mean velocity, the Froude number, the critical depth, the
  head loss along the channel (Manning-Strickler from the roughness ks), the time
  for the water to pass through three times;
- both: the cells (FNPF and NHFLOW: cells per wavelength or along x, layers in z;
  CFD: cubes, cells over the wave height or the depth), the time step, the time
  steps, the size of the output and a rough run time.

The rules of thumb (``RULES``) are LAGOON's, from REEF3D's tutorials and test
cases; :func:`lagoonviz.core.input_check.check_case` checks any case with them.
"""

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
}

#: LAGOON's rules of thumb (REEF3D's tutorials and test cases); the checks use them
RULES = {
    # cells per wavelength along x: below "low" the wave loses height on its way
    "cells_per_wavelength": {"FNPF": (20, 40), "NHFLOW": (20, 40), "CFD": (30, 60)},
    # CFD: cells over the wave height (the free surface is two or three cells thick)
    "cells_per_height": (3, 5),
    # layers in z (FNPF, NHFLOW: σ layers)
    "layers": (5, 10),
    # the generation zone and the numerical beach in wavelengths (relaxation)
    "generation_zone": 1.0,
    "beach": (1.0, 2.0),
    # CFD in an open channel: cells over the water depth; NHFLOW: layers
    "cells_per_depth": {"CFD": (10, 20), "NHFLOW": (5, 10)},
    # how often the water passes through the channel before it is steady
    "flow_throughs": 3.0,
    # the time step's Courant number (N 47) of each module
    "courant": {"FNPF": 1.0, "NHFLOW": 0.5, "CFD": 0.25},
}

#: seconds per cell and time step on one process: REEF3D hans_dev (December 2026) on
#: one core of a cloud machine, the scenarios' 2D cases over 400 steps; a desktop is
#: faster. The first run in a folder gives the real figure (input_check._cost)
COST = {"FNPF": 1.5e-6, "NHFLOW": 2.5e-6, "CFD": 7.5e-6}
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

    title: ClassVar[str] = "Scenario"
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

    def control_lines(self) -> list[str]:
        raise NotImplementedError

    def ctrl_lines(self) -> list[str]:
        raise NotImplementedError

    # --------------------------------------------------------------- common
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
        name = next(n for n, kind in SCENARIOS.items() if kind is type(self))
        values = (f"{f.name}={getattr(self, f.name)}" for f in fields(self))
        return " ".join([RECORD, name, *values])

    def write(self, folder: str | Path, overwrite: bool = False) -> Path:
        """Write control.txt and ctrl.txt into ``folder`` (made if needed); an existing
        file is kept unless ``overwrite``."""
        folder = Path(folder).expanduser()
        folder.mkdir(parents=True, exist_ok=True)
        texts = self.files()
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
    return f"{text:<34}// {comment}"


def _fmt(value) -> str:
    if isinstance(value, int):
        return str(value)
    return f"{value:.6g}"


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


@dataclass
class WaveFlume(Scenario):
    """Regular waves along a flume: a generation zone, the test section, a beach."""

    solver: str = "NHFLOW"
    #: still water depth [m]
    depth: float = 1.0
    #: wave height [m] and period [s]
    height: float = 0.1
    period: float = 2.0
    #: the test section between the generation zone and the beach [wavelengths]
    test_section: float = 4.0
    #: 0: a 2D flume (one cell across); else its width [m]
    width: float = 0.0
    #: cells per wavelength (FNPF, NHFLOW) or over the wave height (CFD); 0: as RULES
    resolution: float = 0.0
    #: FNPF, NHFLOW: layers in z
    layers: int = 10

    title: ClassVar[str] = "Wave flume"
    solvers: ClassVar[tuple[str, ...]] = ("FNPF", "NHFLOW", "CFD")

    # --------------------------------------------------------------- waves
    @property
    def wavelength(self) -> float:
        return wavelength(self.period, self.depth)

    @property
    def theory(self) -> int:
        return wave_theory(self.height, self.period, self.depth)

    def speed(self) -> float:
        k = wavenumber(self.period, self.depth)
        orbital = math.pi * self.height / self.period / max(math.tanh(k * self.depth), 1e-6)
        if self.solver == "CFD":
            return orbital + math.sqrt(G * self.cell_size())
        return self.wavelength / self.period + orbital

    def zones(self) -> tuple[float, float, float]:
        """(generation zone, test section, beach) lengths [m]."""
        length = self.wavelength
        return (
            RULES["generation_zone"] * length,
            self.test_section * length,
            RULES["beach"][1] * length,
        )

    def end_time(self) -> float:
        if self.duration > 0:
            return self.duration
        generation, test, _beach = self.zones()
        travel = (generation + test) / group_velocity(self.period, self.depth)
        return math.ceil(travel + 10.0 * self.period)

    def output_interval(self) -> tuple[float, float]:
        return _nice(self.period / 4.0), _nice(self.period / 20.0)

    # --------------------------------------------------------------- grid
    def cell_size(self) -> float:
        length = self.wavelength
        if self.solver == "CFD":
            per_height = self.resolution or RULES["cells_per_height"][1]
            per_length = RULES["cells_per_wavelength"]["CFD"][1]
            return _nice(min(self.height / per_height, length / per_length))
        per_length = self.resolution or RULES["cells_per_wavelength"][self.solver][1]
        return length / per_length

    def air(self) -> float:
        """CFD: the air above the still water."""
        return _nice(max(3.0 * self.height, 0.5 * self.depth))

    def grid(self) -> Grid:
        generation, test, beach = self.zones()
        length = generation + test + beach
        dx = self.cell_size()
        if self.solver == "CFD":
            nx = max(round(length / dx), 1)
            length = nx * dx
            width = self.width if self.width > 0 else dx
            ny = max(round(width / dx), 1)
            width = ny * dx
            height = self.depth + self.air()
            nz = max(round(height / dx), 1)
            height = nz * dx
            return Grid((0.0, length, 0.0, width, 0.0, height), (nx, ny, nz), cube=dx)
        length = _nice(length, 3)
        nx = max(round(length / dx), 1)
        width = self.width if self.width > 0 else _nice(length / nx)
        ny = max(round(width / (length / nx)), 1) if self.width > 0 else 1
        return Grid(
            (0.0, length, 0.0, width, 0.0, self.depth),
            (nx, ny, max(self.layers, 1)),
            stretched=self.solver == "FNPF",
        )

    # --------------------------------------------------------------- facts
    def own_facts(self) -> list[tuple[str, str]]:
        length = self.wavelength
        kd = 2.0 * math.pi / length * self.depth
        water = "deep" if kd > math.pi else "shallow" if kd < math.pi / 10 else "intermediate"
        generation, test, beach = self.zones()
        grid = self.grid()
        facts = [
            ("Wavelength", f"{length:.3g} m (kd {kd:.2f}: {water} water)"),
            ("Steepness", f"H/L {self.height / length:.3f}"),
            ("Wave theory", f"{THEORIES[self.theory]} (B 92 {self.theory})"),
            (
                "Flume",
                f"{grid.domain[1]:.4g} m: generation zone {generation:.3g} m, test section "
                f"{test:.3g} m, beach {beach:.3g} m",
            ),
            ("Cells per wavelength", f"{length / grid.dx:.0f}"),
        ]
        if self.solver == "CFD":
            facts.append(("Cells over the wave height", f"{self.height / grid.cube:.1f}"))
        facts.append(("Time step", f"about {self.time_step():.3g} s"))
        return facts

    def own_findings(self) -> list[tuple[str, str]]:
        found = []
        limit = breaking_height(self.period, self.depth)
        if self.height >= limit:
            found.append(
                (
                    "error",
                    f"the wave breaks: {self.height:g} m is above the highest wave of this "
                    f"period in {self.depth:g} m of water ({limit:.3g} m). Lower it, or a "
                    "longer period or deeper water",
                )
            )
        elif self.height > 0.8 * limit:
            found.append(
                (
                    "warning",
                    f"the wave is close to breaking ({self.height / limit:.0%} of the highest "
                    f"wave, {limit:.3g} m)"
                    + (": CFD shows the breaking" if self.solver != "CFD" else ""),
                )
            )
        grid = self.grid()
        per_length = self.wavelength / grid.dx
        low, _good = RULES["cells_per_wavelength"][self.solver]
        if per_length < low:
            found.append(
                (
                    "warning",
                    f"{per_length:.0f} cells per wavelength: the wave loses height on its way "
                    f"(at least {low})",
                )
            )
        if self.solver == "CFD":
            per_height = self.height / grid.cube
            low, _good = RULES["cells_per_height"]
            if per_height < low:
                found.append(
                    (
                        "warning",
                        f"{per_height:.1f} cells over the wave height: the free surface is a "
                        f"few cells thick, the wave is smeared (at least {low})",
                    )
                )
        elif self.layers < RULES["layers"][0]:
            found.append(("warning", f"{self.layers} layers in z: at least {RULES['layers'][0]}"))
        if self.height <= 0 or self.period <= 0 or self.depth <= 0:
            found.append(("error", "the depth, the wave height and the period must be above 0"))
        return found

    # --------------------------------------------------------------- files
    def control_lines(self) -> list[str]:
        grid = self.grid()
        xs, xe, ys, ye, zs, ze = grid.domain
        nx, ny, nz = grid.cells
        lines = [
            f"// DIVEMesh input: a wave flume for REEF3D::{self.solver}, made by LAGOON",
            "// x along the flume (the waves come from x = 0), y across, z up from the bed",
            _line("B 10", [xs, xe, ys, ye, zs, ze], "the domain [m]: x, y, z start and end"),
        ]
        if grid.cube:
            lines.append(_line("B 1", [grid.cube], "cell size [m]: cubes"))
        else:
            lines.append(_line("B 2", [nx, ny, nz], "cells along x and y, layers in z"))
        if grid.stretched:
            lines += [
                _line("B 103", [5], "layers drawn together at a height (point focus)"),
                _line("B 113", [2.5], "how strongly"),
                _line("B 116", [self.depth], "at the still water level [m]"),
            ]
        lines += _sides((6, "wave generation"), (7, "numerical beach"), walls=False)
        lines += [
            "// the run",
            _line("M 10", [self.processes], "processes"),
            _line("M 20", [2], "decomposition: improved rectangular"),
        ]
        return lines

    def ctrl_lines(self) -> list[str]:
        grid = self.grid()
        generation, test, beach = self.zones()
        volume_every, surface_every = self.output_interval()
        y = 0.5 * (grid.domain[2] + grid.domain[3])
        gauges = [generation + f * test for f in (0.1, 0.5, 0.9)]
        lines = [
            f"// REEF3D input: a wave flume for REEF3D::{self.solver}, made by LAGOON",
            f"// regular waves: H {self.height:g} m, T {self.period:g} s in {self.depth:g} m of "
            f"water, L {self.wavelength:.3g} m",
            _line("A 10", [SOLVER_CODES[self.solver]], f"REEF3D::{self.solver}"),
            "// the waves",
            _line("B 90", [1], "waves on"),
            _line("B 92", [self.theory], THEORIES[self.theory]),
            _line("B 93", [self.height, self.period], "wave height [m], wave period [s]"),
            _line("B 98", [2], "generation: relaxation zone"),
            _line("B 99", [2 if self.solver == "CFD" else 1], "numerical beach: relaxation zone"),
            _line(
                "B 96",
                [_nice(generation, 3), _nice(beach, 3)],
                "lengths of the generation zone and the beach [m]: 1 and 2 wavelengths",
            ),
            "// the water",
            _line("F 60", [self.depth], "still water level [m]"),
            _line("W 22", [-G], "gravity [m/s²]"),
        ]
        if self.solver == "CFD":
            lines += [
                _line("I 12", [1], "start with the hydrostatic pressure"),
                _line("B 50", [0.0001], "wall roughness ks [m]"),
            ]
        lines += [
            "// time",
            _line("N 41", [self.end_time()], "simulated time [s]"),
            _line("N 47", [RULES["courant"][self.solver]], "Courant number of the time step"),
            "// output",
            _line("P 10", [1], "3D output (VTU)"),
            _line("P 30", [volume_every], "3D output every … s"),
            _line("P 180", [1], "free surface output"),
            _line("P 182", [surface_every], "free surface output every … s"),
        ]
        for x in gauges:
            lines.append(_line("P 51", [_nice(x, 4), _nice(y, 4)], "wave gauge at x, y [m]"))
        for x in gauges:
            lines.append(
                _line("P 50", [_nice(x, 4), _nice(y, 4)], "the theory's wave at the gauge")
            )
        lines += ["// the run", _line("M 10", [self.processes], "processes")]
        return lines


@dataclass
class OpenChannel(Scenario):
    """A straight open channel with a level bed: a discharge in, a water level out."""

    solver: str = "NHFLOW"
    #: discharge [m³/s] through the whole width
    discharge: float = 1.0
    #: channel width [m]
    width: float = 2.0
    #: water depth at the outflow [m]
    depth: float = 1.0
    #: channel length [m]
    length: float = 20.0
    #: bed roughness ks [m] (equivalent sand roughness)
    roughness: float = 0.01
    #: a 2D channel: a vertical slice along it (one cell across, the discharge per
    #: metre of width); False: the whole width with its side walls
    two_d: bool = True
    #: cells over the water depth (CFD) or layers (NHFLOW); 0: as RULES
    resolution: float = 0.0

    title: ClassVar[str] = "Open channel"
    solvers: ClassVar[tuple[str, ...]] = ("NHFLOW", "CFD")

    # --------------------------------------------------------------- flow
    @property
    def velocity(self) -> float:
        return self.discharge / max(self.width * self.depth, 1e-12)

    @property
    def froude(self) -> float:
        return self.velocity / math.sqrt(G * self.depth)

    @property
    def critical_depth(self) -> float:
        q = self.discharge / max(self.width, 1e-12)
        return (q * q / G) ** (1.0 / 3.0)

    def head_loss(self) -> float:
        """The fall of the water level along the channel by bed friction
        (Manning-Strickler, n = ks^1/6 / 26; the side walls too in 3D)."""
        n = max(self.roughness, 1e-6) ** (1.0 / 6.0) / 26.0
        wetted = self.width if self.two_d else self.width + 2.0 * self.depth
        radius = self.width * self.depth / wetted
        slope = (n * self.velocity) ** 2 / radius ** (4.0 / 3.0)
        return slope * self.length

    def speed(self) -> float:
        if self.solver == "CFD":
            return self.velocity + math.sqrt(G * self.grid().cube)
        return self.velocity + math.sqrt(G * self.depth)

    def flow_through(self) -> float:
        return self.length / max(self.velocity, 1e-9)

    def end_time(self) -> float:
        if self.duration > 0:
            return self.duration
        return _nice(RULES["flow_throughs"] * self.flow_through(), 2)

    def output_interval(self) -> tuple[float, float]:
        end = self.end_time()
        return _nice(end / 20.0), _nice(end / 100.0)

    # --------------------------------------------------------------- grid
    def cells_over_depth(self) -> float:
        return self.resolution or RULES["cells_per_depth"][self.solver][1]

    def air(self) -> float:
        return _nice(0.5 * self.depth)

    def grid(self) -> Grid:
        per_depth = self.cells_over_depth()
        if self.solver == "CFD":
            dx = _nice(self.depth / per_depth)
            nx = max(round(self.length / dx), 1)
            ny = 1 if self.two_d else max(round(self.width / dx), 1)
            nz = max(round((self.depth + self.air()) / dx), 1)
            return Grid((0.0, nx * dx, 0.0, ny * dx, 0.0, nz * dx), (nx, ny, nz), cube=dx)
        dx = _nice(max(self.depth / 2.0, self.length / 2000.0))
        nx = max(round(self.length / dx), 1)
        width = _nice(self.length / nx) if self.two_d else self.width
        ny = 1 if self.two_d else max(round(self.width / dx), 1)
        return Grid((0.0, self.length, 0.0, width, 0.0, self.depth), (nx, ny, int(per_depth)))

    def inflow(self) -> float:
        """W 10: the discharge through the domain's inflow face (in 2D the share of
        its one cell of width)."""
        grid = self.grid()
        if self.two_d:
            return self.discharge / self.width * (grid.domain[3] - grid.domain[2])
        return self.discharge

    # --------------------------------------------------------------- facts
    def own_facts(self) -> list[tuple[str, str]]:
        regime = "subcritical" if self.froude < 1 else "supercritical"
        facts = [
            ("Mean velocity", f"{self.velocity:.3g} m/s"),
            ("Froude number", f"{self.froude:.2f} ({regime})"),
            ("Critical depth", f"{self.critical_depth:.3g} m"),
            (
                "Head loss along the channel",
                f"about {1000 * self.head_loss():.3g} mm (the inflow end stands that much higher)",
            ),
            ("Water passes through in", f"{self.flow_through():.3g} s"),
        ]
        grid = self.grid()
        if self.solver == "CFD":
            facts.append(("Cells over the depth", f"{self.depth / grid.cube:.0f}"))
        else:
            facts.append(("Layers over the depth", f"{grid.cells[2]}"))
        if self.two_d:
            facts.append(
                (
                    "Discharge of the slice",
                    f"{self.inflow():.4g} m³/s (W 10: {self.discharge / self.width:.3g} m²/s "
                    f"over {grid.domain[3] - grid.domain[2]:.3g} m)",
                )
            )
        facts.append(("Time step", f"about {self.time_step():.3g} s"))
        return facts

    def own_findings(self) -> list[tuple[str, str]]:
        found = []
        if min(self.discharge, self.width, self.depth, self.length) <= 0:
            found.append(("error", "the discharge, width, depth and length must be above 0"))
            return found
        if self.froude >= 1.0:
            found.append(
                (
                    "warning",
                    f"supercritical flow (Froude {self.froude:.2f}): a water level at the "
                    "outflow does not hold it. Deeper water, a smaller discharge or a wider "
                    "channel make it subcritical",
                )
            )
        elif self.froude > 0.8:
            found.append(
                ("note", f"Froude {self.froude:.2f}: close to critical, the surface may undulate")
            )
        low, _good = RULES["cells_per_depth"][self.solver]
        if self.cells_over_depth() < low:
            found.append(
                (
                    "warning",
                    f"{self.cells_over_depth():.0f} cells over the depth: at least {low} for "
                    "the velocity profile",
                )
            )
        times = RULES["flow_throughs"]
        if 0 < self.duration < times * self.flow_through():
            found.append(
                (
                    "warning",
                    f"{self.duration:g} s is shorter than the water needs to pass through "
                    f"{times:g} times ({times * self.flow_through():.3g} s): the flow will "
                    "not be steady",
                )
            )
        if self.head_loss() > 0.1 * self.depth:
            found.append(
                (
                    "note",
                    f"the water level falls {self.head_loss():.3g} m along the channel by "
                    "friction, a tenth of the depth or more: a level bed holds that less "
                    "well; a shorter channel or a smaller roughness",
                )
            )
        return found

    # --------------------------------------------------------------- files
    def control_lines(self) -> list[str]:
        grid = self.grid()
        xs, xe, ys, ye, zs, ze = grid.domain
        nx, ny, nz = grid.cells
        lines = [
            f"// DIVEMesh input: an open channel for REEF3D::{self.solver}, made by LAGOON",
            "// x along the channel (the water comes in at x = 0), y across, z up from the bed",
            _line("B 10", [xs, xe, ys, ye, zs, ze], "the domain [m]: x, y, z start and end"),
        ]
        if grid.cube:
            lines.append(_line("B 1", [grid.cube], "cell size [m]: cubes"))
        else:
            lines.append(_line("B 2", [nx, ny, nz], "cells along x and y, layers in z"))
        lines += _sides((1, "inflow"), (2, "outflow"), walls=not self.two_d)
        lines += [
            "// the run",
            _line("M 10", [self.processes], "processes"),
            _line("M 20", [2], "decomposition: improved rectangular"),
        ]
        return lines

    def ctrl_lines(self) -> list[str]:
        volume_every, surface_every = self.output_interval()
        lines = [
            f"// REEF3D input: an open channel for REEF3D::{self.solver}, made by LAGOON",
            f"// {self.discharge:g} m³/s in a channel {self.width:g} m wide, {self.depth:g} m "
            f"deep at the outflow: {self.velocity:.3g} m/s, Froude {self.froude:.2f}",
            _line("A 10", [SOLVER_CODES[self.solver]], f"REEF3D::{self.solver}"),
            "// the flow",
            _line("B 60", [1], "open channel: a constant discharge in"),
            _line("W 10", [self.inflow()], "discharge [m³/s] through the inflow face"),
            _line("F 60", [self.depth], "water level to start with [m]"),
            _line("F 62", [self.depth], "water level at the outflow [m]"),
            _line("B 50", [self.roughness], "bed roughness ks [m]"),
        ]
        if self.solver == "CFD":
            lines += [
                _line("B 10", [1], "wall functions on the bed and walls"),
                _line("T 10", [2], "turbulence: k-ω"),
                _line("I 10", [1], "start from the initialized flow"),
            ]
        else:
            lines += [
                _line("A 519", [1 if self.two_d else 2], "friction of the bed (and walls)"),
                _line("A 560", [1], "turbulence: k-ε"),
            ]
        lines += [
            _line("W 22", [-G], "gravity [m/s²]"),
            "// time",
            _line("N 41", [self.end_time()], "simulated time [s]"),
            _line("N 47", [RULES["courant"][self.solver]], "Courant number of the time step"),
            "// output",
            _line("P 10", [1], "3D output (VTU)"),
            _line("P 30", [volume_every], "3D output every … s"),
            _line("P 180", [1], "free surface output"),
            _line("P 182", [surface_every], "free surface output every … s"),
            "// the run",
            _line("M 10", [self.processes], "processes"),
        ]
        return lines


#: the scenarios of File › New case from a scenario, by name
SCENARIOS: dict[str, type[Scenario]] = {"wave_flume": WaveFlume, "open_channel": OpenChannel}


def scenario(name: str, **values) -> Scenario:
    """A scenario by name ("wave_flume", "open_channel") with its values."""
    return SCENARIOS[name](**values)


RECORD = "// LAGOON scenario:"


def recorded_scenario(ctrl_text: str) -> Scenario | None:
    """The scenario a ctrl.txt was made by (its record line), None without one."""
    for line in ctrl_text.splitlines():
        if not line.startswith(RECORD):
            continue
        name, *pairs = line[len(RECORD) :].split() or [""]
        kind = SCENARIOS.get(name)
        if kind is None:
            return None
        types = {f.name: type(f.default) for f in fields(kind)}
        values = {}
        for pair in pairs:
            key, _, text = pair.partition("=")
            if key in types:
                try:
                    values[key] = text == "True" if types[key] is bool else types[key](text)
                except ValueError:
                    return None
        return kind(**values)
    return None


__all__ = [
    "OpenChannel",
    "RULES",
    "SCENARIOS",
    "Scenario",
    "WaveFlume",
    "breaking_height",
    "recorded_scenario",
    "group_velocity",
    "scenario",
    "wave_theory",
    "wavelength",
    "wavenumber",
]
