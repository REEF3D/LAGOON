# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Waves in a flume: regular, irregular and solitary waves, a beach, a pile and a
breakwater (the numbers they work out: :mod:`lagoonviz.core.scenarios`)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

from lagoonviz.core.scenarios.base import (
    RULES,
    SOLVER_CODES,
    THEORIES,
    G,
    Grid,
    Scenario,
    _gauge_lines,
    _line,
    _nice,
    _output_lines,
    _run_control,
    _sides,
    _time_lines,
    breaking_height,
    group_velocity,
    wave_theory,
    wavelength,
    wavenumber,
)

#: a slope that comes out of the water, for FNPF
_FNPF_BEACH = [
    _line("A 343", [1], "the shoreline stays where it is"),
    _line("A 341", [3.0], "waves damped along it, over 3 cells"),
    _line("A 350", [1], "wave breaking: viscosity in the breaking cells"),
    _line("A 351", [3], "breaking found in shallow and deep water"),
    _line("A 352", [3], "and the surface filtered there"),
]
FNPF_SHORELINE = (
    "FNPF keeps the shoreline where it is and damps the waves there: no run-up "
    "(NHFLOW and CFD have it)"
)
FNPF_SOLITARY = (
    "needs a REEF3D later than 24 December 2026: before, FNPF made solitary waves a quarter as high"
)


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

    key: ClassVar[str] = "wave_flume"
    title: ClassVar[str] = "Wave flume"
    description: ClassVar[str] = (
        "Regular waves along a flume: a generation zone, the test section, a numerical "
        "beach. Wave gauges along it."
    )
    #: what the files call it
    what: ClassVar[str] = "a wave flume"
    #: the theory's wave beside each gauge (P 50)
    theory_gauges: ClassVar[bool] = True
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
            ("Wave theory", f"{THEORIES.get(self.theory, '')} (B 92 {self.theory})"),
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
            f"// DIVEMesh input: {self.what} for REEF3D::{self.solver}, made by LAGOON",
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
        lines += _sides((6, "wave generation"), self.end_side(), walls=False)
        lines += self.structure_control()
        return lines + _run_control(self.processes)

    def end_side(self) -> tuple[int, str]:
        return 7, "numerical beach"

    def structure_control(self) -> list[str]:
        """A structure or a slope in control.txt."""
        return []

    def structure_ctrl(self) -> list[str]:
        """A structure, its forces, the refinement around it in ctrl.txt."""
        return []

    def gauges(self) -> list[tuple[float, float]]:
        """The wave gauges: at 10, 50 and 90 % of the test section."""
        grid = self.grid()
        generation, test, _beach = self.zones()
        y = 0.5 * (grid.domain[2] + grid.domain[3])
        return [(_nice(generation + f * test, 4), _nice(y, 4)) for f in (0.1, 0.5, 0.9)]

    def wave_lines(self) -> list[str]:
        """What the waves are, how they are made and taken out."""
        generation, _test, beach = self.zones()
        return [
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
        ]

    def ctrl_lines(self) -> list[str]:
        lines = [
            f"// REEF3D input: {self.what} for REEF3D::{self.solver}, made by LAGOON",
            *self.wave_lines(),
            "// the water",
            _line("F 60", [self.depth], "still water level [m]"),
            _line("W 22", [-G], "gravity [m/s²]"),
        ]
        if self.solver == "CFD":
            lines += [
                _line("I 12", [1], "start with the hydrostatic pressure"),
                _line("B 50", [0.0001], "wall roughness ks [m]"),
            ]
        lines += self.structure_ctrl()
        lines += _time_lines(self) + _output_lines(self)
        lines += _gauge_lines(self.gauges(), theory=self.theory_gauges)
        return [*lines, "// the run", _line("M 10", [self.processes], "processes")]


# ======================================================================== irregular
#: the spectra asked for: name -> (B 85, words)
SPECTRA = {
    "JONSWAP": (2, "JONSWAP: a growing wind sea"),
    "PM": (1, "Pierson-Moskowitz: a fully developed sea"),
}


@dataclass
class IrregularWaves(WaveFlume):
    """A sea state along a flume: a spectrum of significant height Hs and peak period Tp."""

    solver: str = "FNPF"
    depth: float = 10.0
    #: significant wave height Hs [m] and peak period Tp [s]
    height: float = 1.0
    period: float = 6.0
    test_section: float = 3.0
    #: "JONSWAP" or "PM"
    spectrum: str = "JONSWAP"
    #: peak enhancement (JONSWAP)
    gamma: float = 3.3
    #: how many waves (peak periods) to simulate once they have crossed the flume
    waves: float = 100.0
    #: the random phases: the same number gives the same sea on the same machine
    seed: int = 1

    key: ClassVar[str] = "irregular_waves"
    title: ClassVar[str] = "Irregular waves"
    description: ClassVar[str] = (
        "A sea state along a flume: a JONSWAP or Pierson-Moskowitz spectrum with its "
        "significant height and peak period."
    )
    what: ClassVar[str] = "irregular waves in a flume"

    #: the highest wave expected, over Hs
    HIGHEST: ClassVar[float] = 1.86
    COMPONENTS: ClassVar[int] = 200

    def uses(self, name: str) -> bool:
        if name == "gamma":
            return self.spectrum == "JONSWAP"
        return super().uses(name)

    @property
    def theory(self) -> int:
        return 31

    def end_time(self) -> float:
        if self.duration > 0:
            return self.duration
        generation, test, _beach = self.zones()
        travel = (generation + test) / group_velocity(self.period, self.depth)
        return math.ceil(travel + self.waves * self.period)

    def output_interval(self) -> tuple[float, float]:
        # (long runs: the 3D fields once in five periods)
        return _nice(5.0 * self.period), _nice(self.period / 10.0)

    def cell_size(self) -> float:
        length = self.wavelength
        if self.solver == "CFD":
            per_height = self.resolution or RULES["cells_per_height"][1]
            per_length = RULES["cells_per_peak_wavelength"]["CFD"][1]
            return _nice(min(self.height / per_height, length / per_length))
        per_length = self.resolution or RULES["cells_per_peak_wavelength"][self.solver][1]
        return length / per_length

    def air(self) -> float:
        return _nice(max(3.0 * self.height, 0.3 * self.depth))

    def own_facts(self) -> list[tuple[str, str]]:
        facts = super().own_facts()
        named = {name: k for k, (name, _) in enumerate(facts)}
        code, words = SPECTRA.get(self.spectrum, SPECTRA["JONSWAP"])
        facts[named["Wavelength"]] = (
            "Peak wavelength",
            facts[named["Wavelength"]][1],
        )
        facts[named["Steepness"]] = ("Steepness", f"Hs/Lp {self.height / self.wavelength:.3f}")
        facts[named["Wave theory"]] = ("Spectrum", f"{words} (B 85 {code})")
        facts.insert(
            3,
            (
                "Highest wave expected",
                f"about {self.HIGHEST * self.height:.3g} m in 1000 waves",
            ),
        )
        return facts

    def own_findings(self) -> list[tuple[str, str]]:
        found = []
        if min(self.height, self.period, self.depth) <= 0:
            return [("error", "the depth, the wave height and the period must be above 0")]
        if self.spectrum not in SPECTRA:
            found.append(("error", f"{self.spectrum!r} is not one of {', '.join(SPECTRA)}"))
        steepness = self.height / (G * self.period**2 / (2.0 * math.pi))
        if steepness > 0.07:
            found.append(
                (
                    "error",
                    f"no sea is that steep: Hs/L0 {steepness:.3f} (0.06 at most). A lower Hs or "
                    "a longer Tp",
                )
            )
        elif steepness > 0.045 or self.height > 0.4 * self.depth:
            found.append(
                (
                    "note",
                    "the highest waves of this sea break: the run counts on REEF3D's breaking "
                    "model" + ("" if self.solver != "CFD" else " (CFD: on its cells)"),
                )
            )
        if self.height > 0.6 * self.depth:
            found.append(
                (
                    "warning",
                    f"Hs is {self.height / self.depth:.2f} of the depth: such a sea does not "
                    "stand in this water",
                )
            )
        if not self.duration and self.waves < 50:
            found.append(
                ("note", f"{self.waves:g} waves: Hs from so few is uncertain by 10 % and more")
            )
        per_length = self.wavelength / self.grid().dx
        low, _good = RULES["cells_per_peak_wavelength"][self.solver]
        if per_length < low:
            found.append(
                (
                    "warning",
                    f"{per_length:.0f} cells per peak wavelength: the short waves of the sea "
                    f"are lost (at least {low})",
                )
            )
        if self.solver == "CFD":
            per_height = self.height / self.grid().cube
            low, _good = RULES["cells_per_height"]
            if per_height < low:
                found.append(
                    ("warning", f"{per_height:.1f} cells over Hs: at least {low}"),
                )
        elif self.layers < RULES["layers"][0]:
            found.append(("warning", f"{self.layers} layers in z: at least {RULES['layers'][0]}"))
        return found

    def wave_lines(self) -> list[str]:
        generation, _test, beach = self.zones()
        code, words = SPECTRA.get(self.spectrum, SPECTRA["JONSWAP"])
        lines = [
            f"// irregular waves: Hs {self.height:g} m, Tp {self.period:g} s in {self.depth:g} m "
            f"of water, Lp {self.wavelength:.3g} m",
            _line("A 10", [SOLVER_CODES[self.solver]], f"REEF3D::{self.solver}"),
            "// the waves",
            _line("B 90", [1], "waves on"),
            _line("B 92", [31], "irregular waves, 1st order"),
            _line("B 93", [self.height, self.period], "Hs [m], peak period Tp [s]"),
            _line("B 85", [code], f"spectrum: {words}"),
        ]
        if code == 2:
            lines.append(_line("B 88", [self.gamma], "peak enhancement γ"))
        lines += [
            _line("B 84", [2], "components of equal energy"),
            _line("B 86", [self.COMPONENTS], "number of components"),
            _line("B 89", [1], "space-time decomposition: faster with many components"),
            _line("B 139", [self.seed], "seed of the random phases"),
            _line("B 98", [2], "generation: relaxation zone"),
            _line("B 99", [2 if self.solver == "CFD" else 1], "numerical beach: relaxation zone"),
            _line(
                "B 96",
                [_nice(generation, 3), _nice(beach, 3)],
                "lengths of the generation zone and the beach [m]",
            ),
        ]
        if self.solver == "FNPF":
            lines += [
                _line("A 350", [1], "wave breaking: viscosity in the breaking cells"),
                _line("A 351", [3], "breaking found in shallow and deep water"),
            ]
        elif self.solver == "NHFLOW":
            lines += [
                _line("A 550", [1], "wave breaking: viscosity in the breaking cells"),
                _line("A 551", [3], "breaking found in shallow and deep water"),
            ]
        return lines


# ======================================================================== a slope
#: NHFLOW: the thin water running up a smooth slope feels its friction
_SMOOTH_BED = [
    _line("A 519", [1], "friction of the bed"),
    _line("B 50", [0.0001], "bed roughness ks [m]: smooth"),
]


def _slope_lines(start: float, top: float, slope: float, end: float, width: float, cell: float):
    """A slope 1:``slope`` from the bed at x = ``start`` to ``top`` and a level beyond."""
    crest = max(start + slope * top, end)  # (past the domain's end: one wedge)
    y = (_nice(-cell), _nice(width + cell, 4))
    line = _line(
        "S 61",
        [start, crest, *y, 0.0, _nice((crest - start) / slope, 5)],
        f"a wedge along x: 1:{slope:g} from the bed up",
    )
    return ["// the slope", line]


@dataclass
class WavesOnBeach(WaveFlume):
    """Regular waves that shoal, break and run up a plane beach."""

    solver: str = "NHFLOW"
    depth: float = 0.5
    height: float = 0.1
    period: float = 2.5
    #: the level bed between the generation zone and the slope [wavelengths]
    test_section: float = 1.0
    #: the slope of the beach, 1:slope
    slope: float = 20.0

    key: ClassVar[str] = "waves_on_beach"
    title: ClassVar[str] = "Waves on a beach"
    description: ClassVar[str] = (
        "Regular waves over a level bed onto a plane slope: shoaling, breaking and run-up."
    )
    what: ClassVar[str] = "waves on a beach"
    theory_gauges: ClassVar[bool] = False

    #: how high the slope goes above the still water, over the expected run-up
    FREEBOARD: ClassVar[float] = 1.5

    # --------------------------------------------------------------- the slope
    @property
    def iribarren(self) -> float:
        """The surf similarity number: tan β / √(H/L0)."""
        return (1.0 / self.slope) / math.sqrt(self.height / (G * self.period**2 / 2 / math.pi))

    def run_up(self) -> float:
        """The highest run-up expected above the still water (Hunt: H ξ, 3 H at most)."""
        return self.height * min(self.iribarren, 3.0) + 0.5 * self.height

    def top(self) -> float:
        """The height of the slope's upper end above the bed [m]."""
        return _nice(self.depth + self.FREEBOARD * self.run_up(), 3)

    def toe(self) -> float:
        generation, test, _ = self.zones()
        return _nice(generation + test, 4)

    def zones(self) -> tuple[float, float, float]:
        length = self.wavelength
        return (
            RULES["generation_zone"] * length,
            self.test_section * length,
            self.slope * self.top(),
        )

    def end_time(self) -> float:
        if self.duration > 0:
            return self.duration
        generation, test, _ = self.zones()
        speed = group_velocity(self.period, self.depth)
        # (over the slope at half the speed)
        travel = (generation + test) / speed + 2.0 * self.slope * self.depth / speed
        return math.ceil(travel + 15.0 * self.period)

    def air(self) -> float:
        return _nice(max(3.0 * self.height, self.top() - self.depth + self.height))

    def grid(self) -> Grid:
        grid = super().grid()
        if grid.cube:
            return grid
        # σ layers follow the bed: the domain only has to hold the slope
        xs, xe, ys, ye, zs, _ze = grid.domain
        return Grid((xs, xe, ys, ye, zs, self.top()), grid.cells, stretched=False)

    def time_step(self) -> float:
        return RULES["courant"][self.solver] * self.grid().dx / max(self.speed(), 1e-9)

    # --------------------------------------------------------------- facts
    def breaker(self) -> str:
        xi = self.iribarren
        return "spilling" if xi < 0.5 else "plunging" if xi < 3.3 else "surging"

    def own_facts(self) -> list[tuple[str, str]]:
        facts = super().own_facts()
        generation, test, slope = self.zones()
        names = [name for name, _ in facts]
        facts[names.index("Flume")] = (
            "Flume",
            f"{self.grid().domain[1]:.4g} m: generation zone {generation:.3g} m, level bed "
            f"{test:.3g} m, slope {slope:.3g} m up to {self.top() - self.depth:.3g} m above "
            "the still water",
        )
        facts.insert(
            2,
            (
                "Breaking",
                f"{self.breaker()} breakers expected (Iribarren number {self.iribarren:.2f})",
            ),
        )
        facts.insert(3, ("Run-up", f"about {self.run_up():.3g} m expected (Hunt)"))
        return facts

    def own_findings(self) -> list[tuple[str, str]]:
        if min(self.slope, self.height, self.period, self.depth) <= 0:
            return [("error", "the depth, the wave and the slope must be above 0")]
        found = super().own_findings()
        if self.breaker() == "plunging" and self.solver in ("FNPF", "NHFLOW"):
            found.append(
                (
                    "note",
                    f"plunging breakers: {self.solver} takes out their energy, but only CFD "
                    "shows the overturning wave",
                )
            )
        if self.solver == "FNPF":
            found.append(("note", FNPF_SHORELINE))
        if self.slope < 5 and self.solver != "CFD":
            found.append(("warning", f"a slope of 1:{self.slope:g} is steep for {self.solver}"))
        return found

    # --------------------------------------------------------------- files
    def end_side(self) -> tuple[int, str]:
        return 21, "a wall behind the beach"

    def structure_control(self) -> list[str]:
        grid = self.grid()
        return _slope_lines(
            self.toe(), self.top(), self.slope, grid.domain[1], grid.domain[3], grid.dx
        )

    def gauges(self) -> list[tuple[float, float]]:
        """Three before the slope (for the reflection), five on it to the still shoreline."""
        grid = self.grid()
        y = 0.5 * (grid.domain[2] + grid.domain[3])
        toe, length = self.toe(), self.wavelength
        before = [toe - f * length for f in (0.6, 0.47, 0.3)]
        on = [toe + f * self.slope * self.depth for f in (0.25, 0.5, 0.7, 0.85, 0.95)]
        return [(_nice(x, 5), _nice(y, 4)) for x in (*before, *on)]

    def reflection_gauges(self) -> tuple[int, ...]:
        return 1, 2, 3

    def wave_lines(self) -> list[str]:
        generation, _test, _ = self.zones()
        lines = [
            f"// regular waves: H {self.height:g} m, T {self.period:g} s in {self.depth:g} m of "
            f"water, L {self.wavelength:.3g} m, onto a slope of 1:{self.slope:g}",
            _line("A 10", [SOLVER_CODES[self.solver]], f"REEF3D::{self.solver}"),
            "// the waves",
            _line("B 90", [1], "waves on"),
            _line("B 92", [self.theory], THEORIES[self.theory]),
            _line("B 93", [self.height, self.period], "wave height [m], wave period [s]"),
            _line("B 98", [2], "generation: relaxation zone, takes out what the beach reflects"),
            _line("B 99", [0], "no numerical beach: the slope takes the waves"),
            _line("B 96", [_nice(generation, 3), 0.0], "length of the generation zone [m]"),
        ]
        if self.solver == "FNPF":
            lines += _FNPF_BEACH
        elif self.solver == "NHFLOW":
            lines += [
                _line("A 550", [1], "wave breaking: viscosity in the breaking cells"),
                _line("A 551", [1], "breaking found by the rise of the surface"),
                *_SMOOTH_BED,
            ]
        return lines

    def structure_ctrl(self) -> list[str]:
        if self.solver != "NHFLOW":
            return []
        y = _nice(0.5 * self.grid().domain[3], 4)
        return [
            "// the run-up",
            _line("P 133", [y], "the front of the water along x at y [m]"),
            _line("P 134", [y], "the highest run-up there"),
        ]


# ======================================================================== solitary
@dataclass
class SolitaryWave(Scenario):
    """A solitary wave (a tsunami in the flume) along a level bed and up a slope."""

    solver: str = "NHFLOW"
    depth: float = 0.5
    height: float = 0.1
    #: the level bed after the generation zone [lengths of the wave]
    test_section: float = 1.0
    #: the slope at its end, 1:slope; 0: a level flume with a numerical beach
    slope: float = 20.0
    width: float = 0.0
    #: cells over the wave's length (FNPF, NHFLOW, SFLOW) or height (CFD); 0: as RULES
    resolution: float = 0.0
    layers: int = 10

    key: ClassVar[str] = "solitary_wave"
    title: ClassVar[str] = "Solitary wave"
    description: ClassVar[str] = (
        "One long wave, as a tsunami is studied in a flume: along a level bed and up a slope, "
        "or along a level flume."
    )
    solvers: ClassVar[tuple[str, ...]] = ("SFLOW", "FNPF", "NHFLOW", "CFD")

    # --------------------------------------------------------------- the wave
    @property
    def wavelength(self) -> float:
        """The length that holds the wave down to 1 % of its height: 6 / √(3H/4d³)."""
        return 6.0 / math.sqrt(0.75 * self.height / self.depth**3)

    @property
    def celerity(self) -> float:
        return math.sqrt(G * (self.depth + self.height))

    @property
    def breaks(self) -> bool:
        """On the slope (Synolakis 1987): H/d above 0.818 (tan β)^(10/9)."""
        return self.slope > 0 and self.height / self.depth > 0.818 * self.slope ** (-10.0 / 9.0)

    def run_up(self) -> float:
        """Synolakis (1987): 2.831 √cot β (H/d)^5/4, after breaking 0.918 (H/d)^0.606."""
        relative = self.height / self.depth
        if self.breaks:
            return self.depth * 0.918 * relative**0.606
        return self.depth * 2.831 * math.sqrt(max(self.slope, 1.0)) * relative**1.25

    def top(self) -> float:
        return _nice(self.depth + 1.5 * self.run_up(), 3)

    def zones(self) -> tuple[float, float, float]:
        """(generation zone, level bed, slope or beach) [m]."""
        length = self.wavelength
        end = self.slope * self.top() if self.slope > 0 else length
        return length, self.test_section * length, end

    def courant(self) -> float:
        # FNPF at 1 loses some of a high wave's height along the flume
        return 0.5 if self.solver == "FNPF" else super().courant()

    def toe(self) -> float:
        return _nice(self.zones()[0] + self.zones()[1], 4)

    def speed(self) -> float:
        orbital = self.celerity * self.height / self.depth
        if self.solver == "CFD":
            return orbital + math.sqrt(G * self.cell_size())
        return self.celerity + orbital

    def end_time(self) -> float:
        if self.duration > 0:
            return self.duration
        generation, test, end = self.zones()
        # it starts outside the domain, half its length and more away
        start = 4.24 * self.depth / math.sqrt(self.height / self.depth)
        travel = (start + generation + test) / self.celerity
        if self.slope > 0:  # up the slope and back
            travel += 4.0 * self.slope * self.depth / self.celerity
        else:
            travel += end / self.celerity
        return math.ceil(travel)

    def output_interval(self) -> tuple[float, float]:
        time = self.wavelength / self.celerity
        return _nice(time / 8.0), _nice(time / 40.0)

    # --------------------------------------------------------------- grid
    def cell_size(self) -> float:
        length = self.wavelength
        if self.solver == "CFD":
            per_height = self.resolution or RULES["cells_per_height"][1]
            return _nice(min(self.height / per_height, length / 100.0))
        # (its length holds the steep front: twice a regular wave's cells)
        per_length = self.resolution or 2 * RULES["cells_per_wavelength"][self.solver][1]
        return length / per_length

    def grid(self) -> Grid:
        length = sum(self.zones())
        dx = self.cell_size()
        height = max(self.top(), self.depth + 2.0 * self.height)
        if self.solver == "CFD":
            nx = max(round(length / dx), 1)
            ny = max(round(self.width / dx), 1)
            nz = max(math.ceil(max(height, self.depth + 3.0 * self.height) / dx), 1)
            return Grid((0.0, nx * dx, 0.0, ny * dx, 0.0, _nice(nz * dx, 6)), (nx, ny, nz), cube=dx)
        length = _nice(length, 3)
        nx = max(round(length / dx), 1)
        width = self.width if self.width > 0 else _nice(length / nx)
        ny = max(round(width / (length / nx)), 1) if self.width > 0 else 1
        layers = 1 if self.solver == "SFLOW" else max(self.layers, 1)
        return Grid((0.0, length, 0.0, width, 0.0, height), (nx, ny, layers))

    def time_step(self) -> float:
        return self.courant() * self.grid().dx / max(self.speed(), 1e-9)

    # --------------------------------------------------------------- facts
    def own_facts(self) -> list[tuple[str, str]]:
        generation, test, end = self.zones()
        last = "slope" if self.slope > 0 else "beach"
        facts = [
            ("Length of the wave", f"{self.wavelength:.3g} m (to 1 % of its height)"),
            ("Speed of the wave", f"{self.celerity:.3g} m/s"),
            ("Relative height", f"H/d {self.height / self.depth:.2f}"),
            (
                "Flume",
                f"{self.grid().domain[1]:.4g} m: generation zone {generation:.3g} m, level bed "
                f"{test:.3g} m, {last} {end:.3g} m",
            ),
        ]
        if self.slope > 0:
            facts.append(("On the slope", "it breaks" if self.breaks else "it does not break"))
            facts.append(("Run-up", f"about {self.run_up():.3g} m expected (Synolakis)"))
        facts.append(("Time step", f"about {self.time_step():.3g} s"))
        return facts

    def own_findings(self) -> list[tuple[str, str]]:
        if min(self.depth, self.height) <= 0 or self.slope < 0:
            return [("error", "the depth and the wave height must be above 0")]
        found = []
        relative = self.height / self.depth
        if relative >= 0.78:
            found.append(
                ("error", f"H/d {relative:.2f}: a solitary wave breaks above 0.78 of the depth")
            )
        elif relative > 0.5:
            found.append(
                ("warning", f"H/d {relative:.2f}: the wave theory is good up to about 0.4 - 0.5")
            )
        if self.solver == "CFD" and self.height / self.grid().cube < RULES["cells_per_height"][0]:
            found.append(("warning", "fewer than 3 cells over the wave height"))
        if 0 < self.slope < 5 and self.solver != "CFD":
            found.append(("warning", f"a slope of 1:{self.slope:g} is steep for {self.solver}"))
        if self.solver == "FNPF":
            found.append(("note", FNPF_SOLITARY))
            if self.slope > 0:
                found.append(("note", FNPF_SHORELINE))
        return found

    # --------------------------------------------------------------- files
    def control_lines(self) -> list[str]:
        grid = self.grid()
        lines = [
            f"// DIVEMesh input: a solitary wave for REEF3D::{self.solver}, made by LAGOON",
            "// x along the flume (the wave comes from x = 0), y across, z up from the bed",
            _line("B 10", grid.domain, "the domain [m]: x, y, z start and end"),
        ]
        if grid.cube:
            lines.append(_line("B 1", [grid.cube], "cell size [m]: cubes"))
        else:
            lines.append(_line("B 2", grid.cells, "cells along x and y, layers in z"))
        end = (21, "a wall behind the slope") if self.slope > 0 else (7, "numerical beach")
        lines += _sides((6, "wave generation"), end, walls=False)
        if self.slope > 0:
            lines += _slope_lines(
                self.toe(), self.top(), self.slope, grid.domain[1], grid.domain[3], grid.dx
            )
        return lines + _run_control(self.processes)

    def gauges(self) -> list[tuple[float, float]]:
        grid = self.grid()
        y = 0.5 * (grid.domain[2] + grid.domain[3])
        toe = self.toe()
        generation, test, end = self.zones()
        xs = [generation + 0.2 * test, toe]
        if self.slope > 0:
            xs += [toe + f * self.slope * self.depth for f in (0.25, 0.5, 0.75, 0.95)]
        else:
            xs = [generation + f * test for f in (0.1, 0.5, 0.9)]
        return [(_nice(x, 5), _nice(y, 4)) for x in xs]

    def ctrl_lines(self) -> list[str]:
        generation, _test, end = self.zones()
        beach = 0.0 if self.slope > 0 else _nice(end, 3)
        lines = [
            f"// REEF3D input: a solitary wave for REEF3D::{self.solver}, made by LAGOON",
            f"// H {self.height:g} m in {self.depth:g} m of water"
            + (f", up a slope of 1:{self.slope:g}" if self.slope > 0 else ""),
            _line("A 10", [SOLVER_CODES[self.solver]], f"REEF3D::{self.solver}"),
            "// the wave",
            _line("B 90", [1], "waves on"),
            _line("B 92", [10], "solitary wave, 3rd order")
            if self.solver == "FNPF"
            else _line("B 92", [9], "solitary wave, 1st order"),
            _line(
                "B 91",
                [self.height, _nice(self.wavelength, 4)],
                "wave height [m], length that holds the wave [m]",
            ),
            _line("B 98", [2], "generation: relaxation zone"),
            _line("B 99", [0 if self.slope > 0 else {"CFD": 2, "FNPF": 4}.get(self.solver, 1)],
                  "no numerical beach" if self.slope > 0 else "numerical beach"),
            _line("B 96", [_nice(generation, 3), beach], "generation zone and beach [m]"),
            "// the water",
            _line("F 60", [self.depth], "still water level [m]"),
            _line("W 22", [-G], "gravity [m/s²]"),
        ]  # fmt: skip
        if self.solver == "CFD":
            lines += [
                _line("I 12", [1], "start with the hydrostatic pressure"),
                _line("B 50", [0.0001], "wall roughness ks [m]"),
            ]
        elif self.solver == "FNPF":
            if self.slope > 0:
                lines += _FNPF_BEACH
        elif self.solver == "NHFLOW":
            lines += [
                _line("A 550", [1], "wave breaking: viscosity in the breaking cells"),
                *_SMOOTH_BED,
            ]
        elif self.solver == "SFLOW":
            lines += [
                _line("A 220", [2], "non-hydrostatic pressure"),
                _line("A 218", [1], "bed friction (Manning, from the roughness)"),
                _line("B 50", [0.0001], "bed roughness ks [m]: smooth"),
                _line("A 246", [1], "wave breaking: hydrostatic where the wave breaks"),
            ]
        if self.solver == "NHFLOW" and self.slope > 0:
            y = _nice(0.5 * self.grid().domain[3], 4)
            lines += [
                "// the run-up",
                _line("P 133", [y], "the front of the water along x at y [m]"),
                _line("P 134", [y], "the highest run-up there"),
                # (REEF3D's 1 mm takes 4 % off the run-up of a wave of 1 cm)
                _line(
                    "A 544",
                    [_nice(min(0.001, 0.01 * self.height), 2)],
                    "a cell with less water is dry [m]",
                ),
            ]
        lines += _time_lines(self) + _output_lines(self) + _gauge_lines(self.gauges())
        return [*lines, "// the run", _line("M 10", [self.processes], "processes")]


def maccamy_fuchs(height: float, period: float, depth: float, diameter: float) -> float:
    """The largest force of linear waves on a vertical cylinder from the bed through the
    surface, with the waves it sends out (MacCamy and Fuchs 1954) [N]."""
    from scipy.special import jvp, yvp

    k = wavenumber(period, depth)
    ka = 0.5 * k * diameter
    size = 1.0 / math.sqrt(float(jvp(1, ka)) ** 2 + float(yvp(1, ka)) ** 2)
    return 4.0 * 1000.0 * G * 0.5 * height / k**2 * math.tanh(k * depth) * size


# ======================================================================== structures
@dataclass
class WavesOnPile(WaveFlume):
    """Regular waves on a vertical cylinder standing in the flume: the force on it."""

    solver: str = "NHFLOW"
    depth: float = 0.5
    height: float = 0.08
    period: float = 1.5
    test_section: float = 2.0
    #: diameter of the pile [m]
    diameter: float = 0.3

    key: ClassVar[str] = "waves_on_pile"
    title: ClassVar[str] = "Waves on a pile"
    description: ClassVar[str] = (
        "Regular waves on a vertical cylinder from the bed through the surface: the force on "
        "it and the waves around it."
    )
    solvers: ClassVar[tuple[str, ...]] = ("NHFLOW", "CFD")
    what: ClassVar[str] = "waves on a pile"

    def cell_size(self) -> float:
        across = self.diameter / RULES["cells_per_diameter"][1 if self.solver != "CFD" else 0]
        if self.solver == "CFD" and not self.resolution:
            # (3D: the coarse end of the rules, refined around the pile)
            wave = min(
                self.height / (RULES["cells_per_height"][0] + 0.5),
                self.wavelength / RULES["cells_per_wavelength"]["CFD"][1],
            )
            return _nice(min(wave, 2.0 * across))
        return min(super().cell_size(), 2.0 * across)  # (halved around the pile)

    def _width(self) -> float:
        return self.width if self.width > 0 else _nice(8.0 * self.diameter)

    def grid(self) -> Grid:
        wide = self.with_values(width=self._width()) if self.width <= 0 else self
        return WaveFlume.grid(wide)

    def centre(self) -> tuple[float, float]:
        generation, test, _ = self.zones()
        return _nice(generation + 0.5 * test, 4), _nice(0.5 * self.grid().domain[3], 5)

    def refined_box(self) -> list[float]:
        """The box refined around the pile, a diameter of water to each side (CFD: with its
        height; NHFLOW refines along x and y)."""
        x, y = self.centre()
        grid = self.grid()
        reach = (1.5 if self.solver == "CFD" else 1.25) * self.diameter
        return [
            _nice(x - reach, 4),
            _nice(x + reach, 4),
            max(_nice(y - reach, 4), 0.0),
            min(_nice(y + reach, 4), grid.domain[3]),
            0.0,
            _nice(self.depth + 1.5 * self.height, 3),
        ]

    def alone_until(self) -> float:
        """When the waves the pile sends out come back to it from the flume's sides [s]."""
        way = self.centre()[0] + self.grid().domain[3] - self.diameter
        return way / group_velocity(self.period, self.depth)

    def expected_force(self) -> tuple[float, float]:
        """The largest inertia and drag force of Morison's equation with linear waves
        (Cm 2, Cd 1) [N]."""
        k = wavenumber(self.period, self.depth)
        kd = k * self.depth
        rho = 1000.0
        inertia = (
            2.0 * rho * math.pi / 4.0 * self.diameter**2 * G * self.height / 2.0 * math.tanh(kd)
        )
        speed = math.pi * self.height / self.period / math.sinh(min(kd, 300.0))
        squared = (math.sinh(min(2 * kd, 600.0)) / 2.0 + kd) / (2.0 * k)
        drag = 0.5 * rho * self.diameter * speed**2 * squared
        return inertia, drag

    def own_facts(self) -> list[tuple[str, str]]:
        facts = super().own_facts()
        k = wavenumber(self.period, self.depth)
        kc = math.pi * self.height / (self.diameter * max(math.tanh(k * self.depth), 1e-6))
        ratio = self.diameter / self.wavelength
        inertia, drag = self.expected_force()
        x, y = self.centre()
        facts[4:4] = [
            ("Pile", f"at x {x:g} m, y {y:g} m in a flume {self.grid().domain[3]:.3g} m wide"),
            (
                "Size against the waves",
                f"D/L {ratio:.2f}: "
                + ("large, it reflects the waves" if ratio > 0.2 else "slender")
                + f"; KC {kc:.1f}",
            ),
            (
                "Force expected",
                f"about {maccamy_fuchs(self.height, self.period, self.depth, self.diameter):.3g} "
                "N (MacCamy and Fuchs: it sends out waves of its own)"
                if ratio > 0.2
                else f"about {max(inertia, drag):.3g} N (Morison: inertia {inertia:.3g}, drag "
                f"{drag:.3g} N)",
            ),
        ]
        size = self.grid().dx / 2.0
        facts.append(("Cells across the pile", f"{self.diameter / size:.0f}"))
        return facts

    def own_findings(self) -> list[tuple[str, str]]:
        if self.diameter <= 0:
            return [("error", "the diameter must be above 0")]
        found = super().own_findings()
        size = self.grid().dx / 2.0
        low = RULES["cells_per_diameter"][0]
        if self.diameter / size < low:
            found.append(
                (
                    "warning",
                    f"{self.diameter / size:.0f} cells across the pile: at least {low} for the "
                    "force on it",
                )
            )
        if self.diameter > 0.2 * self.grid().domain[3]:
            found.append(
                (
                    "warning",
                    "the pile takes more than a fifth of the flume's width: the sides send its "
                    "waves back",
                )
            )
        if self.diameter > 0.2 * self.wavelength:
            found.append(
                (
                    "note",
                    f"after about {self.alone_until():.2g} s the waves the pile sends out are back "
                    "from the sides: from then on the force is that of a row of piles",
                )
            )
        if self.test_section * self.wavelength < 6.0 * self.diameter:
            found.append(("warning", "the test section is short for this pile (6 diameters)"))
        return found

    def structure_control(self) -> list[str]:
        if self.solver != "CFD":
            return []
        x, y = self.centre()
        return [
            "// the pile",
            _line("S 33", [x, y, self.diameter / 2.0], "centre x, y, radius [m]"),
        ]

    def structure_ctrl(self) -> list[str]:
        x, y = self.centre()
        r = self.diameter / 2.0
        top = self.grid().domain[5] if self.solver == "CFD" else self.depth + 3.0 * self.height
        lines = ["// the pile"]
        if self.solver == "NHFLOW":
            lines.append(
                _line("A 584", [x, y, 0.0, _nice(top, 3), r], "centre x, y, z from, to, radius [m]")
            )
        edge = r + 2.0 * self.grid().dx
        lines.append(
            _line(
                "P 81",
                [
                    _nice(x - edge, 5),
                    _nice(x + edge, 5),
                    _nice(y - edge, 5),
                    _nice(y + edge, 5),
                    0.0,
                    _nice(top, 3),
                ],
                "the box in which the force on it is taken [m]",
            )
        )
        lines.append(_line("G 1", [1], "one refined level around it"))
        if self.solver == "CFD":
            lines.append(_line("G 15", self.refined_box(), "the refined box [m]"))
        else:
            lines.append(_line("G 10", self.refined_box()[:4], "the refined area [m]"))
        return lines

    def gauges(self) -> list[tuple[float, float]]:
        """Two before the pile, one beside it, one behind."""
        x, y = self.centre()
        generation, test, _ = self.zones()
        d = self.diameter
        points = [
            (generation + 0.1 * test, y),
            (x - 1.5 * d, y),
            (x, y + 1.5 * d),
            (x + 1.5 * d, y),
        ]
        return [(_nice(a, 5), _nice(b, 5)) for a, b in points]

    def reflection_gauges(self) -> tuple[int, ...] | None:
        return None

    def result_gauges(self) -> tuple[int, ...]:
        return 2, 3, 4


@dataclass
class WavesOnBreakwater(WaveFlume):
    """Regular waves on a rubble mound: what it reflects, lets through and over it."""

    solver: str = "NHFLOW"
    depth: float = 0.5
    height: float = 0.08
    period: float = 1.8
    test_section: float = 3.0
    #: the crest above the still water [m] (below 0: submerged) and its width [m]
    freeboard: float = 0.15
    crest: float = 0.3
    #: its faces, 1:slope
    slope: float = 1.5
    #: the stones: porosity and mean diameter [m]
    porosity: float = 0.4
    stone: float = 0.05

    key: ClassVar[str] = "waves_on_breakwater"
    title: ClassVar[str] = "Waves on a breakwater"
    description: ClassVar[str] = (
        "Regular waves on a porous rubble mound: reflection before it, transmission behind it."
    )
    solvers: ClassVar[tuple[str, ...]] = ("NHFLOW", "CFD")
    what: ClassVar[str] = "waves on a rubble mound breakwater"
    theory_gauges: ClassVar[bool] = False

    @property
    def crest_level(self) -> float:
        return self.depth + self.freeboard

    def corners(self) -> tuple[float, float, float, float]:
        """x of the toe, the crest's start and end, the heel [m]."""
        generation, test, _ = self.zones()
        half = 0.5 * self.crest + self.slope * self.crest_level
        middle = generation + 0.6 * test
        run = self.slope * self.crest_level
        return tuple(  # type: ignore[return-value]
            _nice(v, 5)
            for v in (middle - half, middle - half + run, middle + half - run, middle + half)
        )

    def air(self) -> float:
        return _nice(max(3.0 * self.height, 0.5 * self.depth, self.freeboard + 2.0 * self.height))

    def cell_size(self) -> float:
        # (the crest and the faces need cells too)
        return min(super().cell_size(), max(self.crest, 0.5 * self.crest_level) / 5.0)

    def own_facts(self) -> list[tuple[str, str]]:
        facts = super().own_facts()
        toe, _a, _b, heel = self.corners()
        facts[4:4] = [
            (
                "Breakwater",
                f"x {toe:g} to {heel:g} m, crest {self.crest_level:.3g} m above the bed "
                f"({abs(self.freeboard):.3g} m "
                f"{'above' if self.freeboard >= 0 else 'below'} the still water)",
            ),
            ("Relative freeboard", f"Rc/H {self.freeboard / self.height:.1f}"),
        ]
        return facts

    def own_findings(self) -> list[tuple[str, str]]:
        if min(self.crest, self.stone) <= 0 or self.slope < 0 or self.crest_level <= 0:
            return [("error", "the crest's width and height and the stones must be above 0")]
        found = super().own_findings()
        if not 0.2 <= self.porosity <= 0.7:
            found.append(
                ("warning", f"a porosity of {self.porosity:g}: rubble mounds have 0.35 - 0.5")
            )
        toe, _a, _b, heel = self.corners()
        generation, test, _ = self.zones()
        if toe < generation + 0.45 * self.wavelength or heel > generation + test:
            found.append(
                (
                    "error",
                    "the breakwater does not fit the test section with half a wavelength "
                    "before it: a longer test section or a smaller breakwater",
                )
            )
        return found

    def structure_ctrl(self) -> list[str]:
        toe, start, end, heel = self.corners()
        top = self.crest_level
        grid = self.grid()
        y = (-grid.dx, _nice(grid.domain[3] + grid.dx))
        material = (self.porosity, self.stone, 500.0, 2.0)
        lines = ["// the breakwater, porous: porosity, stones d50 [m], α, β (Forchheimer)"]
        if self.solver == "CFD":
            box, wedge, on_line = "B 270", "B 281", material
        else:
            box, wedge, on_line = "B 210", "B 217", ()
            lines.append(_line("B 201", material, "the material"))
        lines.append(_line(box, [start, end, *y, 0.0, top, *on_line], "the core below the crest"))
        if self.slope > 0:
            lines += [
                _line(wedge, [toe, start, *y, 0.0, top, *on_line], "the face to the sea"),
                _line(wedge, [end, heel, *y, top, 0.0, *on_line], "the face behind"),
            ]
        return lines

    def gauges(self) -> list[tuple[float, float]]:
        """Three before the breakwater (for the reflection), two behind it."""
        grid = self.grid()
        y = _nice(0.5 * grid.domain[3], 4)
        toe, _a, _b, heel = self.corners()
        length = self.wavelength
        before = [toe - f * length for f in (0.45, 0.35, 0.2)]
        generation, test, _ = self.zones()
        rest = max(generation + test - heel, 0.1 * length)
        return [(_nice(x, 5), y) for x in (*before, heel + 0.4 * rest, heel + 0.8 * rest)]

    def reflection_gauges(self) -> tuple[int, ...]:
        return 1, 2, 3

    def result_gauges(self) -> tuple[int, ...]:
        return 1, 5  # before and behind it

    def suggested(self) -> list[tuple[str, dict[str, str]]]:
        crests = ", ".join(f"{_nice(f * self.height, 3):g}" for f in (-0.5, 0.0, 0.5, 1.0, 1.5))
        periods = ", ".join(f"{_nice(f * self.period, 3):g}" for f in (0.7, 0.85, 1.0, 1.2, 1.5))
        return [
            ("Transmission over the crest height", {"Crest above the water": crests}),
            ("Reflection over the wave period", {"Wave period": periods}),
        ]

    def result_formulas(self) -> dict[str, str]:
        return {"Kt": "H_P5 / H"}
