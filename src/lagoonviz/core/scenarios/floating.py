# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Floating bodies and scour: a box let go in still water, a moored box in waves, the
scour around a bridge pier (no Qt)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

from lagoonviz.core.scenarios.base import (
    RULES,
    SOLVER_CODES,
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
    wavelength,
    wavenumber,
)
from lagoonviz.core.scenarios.flow import ChannelPier
from lagoonviz.core.scenarios.waves import WaveFlume

RHO = 1000.0
#: a run with a floating body takes so many times the work of one without
BODY_WORK = 3.0


def added_mass(length: float) -> float:
    """The water a wide box takes along in heave, per metre of its width [kg/m]: that of
    a flat plate, half a cylinder of water."""
    return RHO * math.pi / 8.0 * length**2


def _box_findings(length: float, draft: float, box_height: float, depth: float):
    if min(length, draft, box_height, depth) <= 0:
        return [("error", "the box and the depth must be above 0")]
    if draft >= box_height:
        return [("error", "the box sinks: a draft below its height")]
    if draft >= 0.8 * depth:
        return [("error", "the box is nearly on the bed: deeper water or a smaller draft")]
    return []


def _metacentre(length: float, draft: float, box_height: float) -> float:
    """GM of a box of even density [m]."""
    return length**2 / (12.0 * draft) + 0.5 * draft - 0.5 * box_height


# ======================================================================== a decay test
@dataclass
class DecayTest(Scenario):
    """A box lifted or turned in still water and let go."""

    solver: str = "CFD"
    #: water depth [m]
    depth: float = 1.0
    #: the box: length along x, draft and height [m]
    length: float = 0.5
    draft: float = 0.15
    box_height: float = 0.3
    #: "heave" or "pitch", and how far it is out of place: [m], or degrees
    motion: str = "heave"
    offset: float = 0.05
    #: cells over the draft; 0: as RULES
    resolution: float = 0.0
    #: FNPF, NHFLOW: layers in z
    layers: int = 16

    key: ClassVar[str] = "decay_test"
    title: ClassVar[str] = "Decay test of a floating box"
    description: ClassVar[str] = (
        "A box lifted (heave) or turned (pitch) in still water and let go: its natural period "
        "and its damping. A vertical slice."
    )
    solvers: ClassVar[tuple[str, ...]] = ("FNPF", "NHFLOW", "CFD")

    CELLS: ClassVar[dict[str, int]] = {"CFD": 10, "NHFLOW": 6, "FNPF": 6}

    # --------------------------------------------------------------- the motion
    @property
    def natural_period(self) -> float:
        """Expected, with the added mass of a flat plate: a few parts in ten sure [s]."""
        if self.motion == "pitch":
            gm = max(_metacentre(self.length, self.draft, self.box_height), 1e-6)
            inertia = (self.length**2 + self.box_height**2) / 12.0
            taken = self.length**4 * math.pi / 256.0 / (self.length * self.draft)
            return 2.0 * math.pi * math.sqrt((inertia + taken) / (G * gm))
        mass = RHO * self.length * self.draft + added_mass(self.length)
        return 2.0 * math.pi * math.sqrt(mass / (RHO * G * self.length))

    @property
    def wavelength(self) -> float:
        """Of the waves it sends out [m]."""
        return wavelength(self.natural_period, self.depth)

    def speed(self) -> float:
        if self.solver == "CFD":
            moving = 2.0 * math.pi * self._amplitude() / self.natural_period
            return moving + math.sqrt(G * self.grid().cube)
        return self.wavelength / self.natural_period

    def run_time(self) -> float:
        return BODY_WORK * super().run_time()

    def _amplitude(self) -> float:
        if self.motion == "pitch":
            return 0.5 * self.length * math.radians(abs(self.offset))
        return abs(self.offset)

    def end_time(self) -> float:
        return self.duration if self.duration > 0 else _nice(10.0 * self.natural_period, 3)

    def output_interval(self) -> tuple[float, float]:
        return _nice(self.natural_period / 10.0), _nice(self.natural_period / 20.0)

    # --------------------------------------------------------------- grid
    def zone(self) -> float:
        """The zone at either end that takes the waves out [m]."""
        return _nice(1.5 * self.wavelength)

    def grid(self) -> Grid:
        across = self.resolution or self.CELLS[self.solver]
        dx = _nice(self.draft / across)
        half = 0.5 * self.length + 1.5 * self.wavelength + self.zone()
        nx = 2 * max(round(half / dx), 1)
        length = _nice(nx * dx, 6)
        if self.solver == "CFD":
            top = self.depth + (self.box_height - self.draft) + 4.0 * self._amplitude() + 5 * dx
            nz = max(round(top / dx), 1)
            return Grid((0.0, length, 0.0, dx, 0.0, _nice(nz * dx, 6)), (nx, 1, nz), cube=dx)
        return Grid(
            (0.0, length, 0.0, dx, 0.0, self.depth),
            (nx, 1, max(self.layers, 1)),
            stretched=self.solver == "FNPF",
        )

    def time_step(self) -> float:
        return RULES["courant"][self.solver] * self.grid().dx / max(self.speed(), 1e-9)

    # --------------------------------------------------------------- facts
    def own_facts(self) -> list[tuple[str, str]]:
        gm = _metacentre(self.length, self.draft, self.box_height)
        out = f"{abs(self.offset):.3g} " + ("degrees" if self.motion == "pitch" else "m")
        return [
            ("Natural period", f"about {self.natural_period:.3g} s in {self.motion} expected"),
            ("Let go", f"{out} out of place"),
            ("Density of the box", f"{RHO * self.draft / self.box_height:.0f} kg/m³"),
            ("Metacentric height", f"{gm:.3g} m"),
            ("Waves it sends out", f"about {self.wavelength:.3g} m long"),
            ("Cells over the draft", f"{self.draft / self.grid().dx:.0f}"),
            ("Time step", f"about {self.time_step():.3g} s"),
        ]

    def own_findings(self) -> list[tuple[str, str]]:
        found = _box_findings(self.length, self.draft, self.box_height, self.depth)
        if found:
            return found
        if self.offset == 0:
            return [("error", "the box is not out of place: nothing will move")]
        if _metacentre(self.length, self.draft, self.box_height) <= 0:
            found.append(
                (
                    "error" if self.motion == "pitch" else "warning",
                    "the box is not stable, it turns over: wider, or less high",
                )
            )
        if self.motion == "heave" and abs(self.offset) >= self.draft:
            found.append(("warning", "it is lifted out of the water: it slams when it comes back"))
        if self.solver == "FNPF" and self._amplitude() > 0.4 * self.draft:
            found.append(
                ("warning", "a large motion for FNPF: below 0.4 of the draft, or NHFLOW and CFD")
            )
        if self.solver == "FNPF":
            found.append(("note", "FNPF has no friction: the damping is that of the waves alone"))
        if self.draft / self.grid().dx < 5:
            found.append(("warning", "fewer than 5 cells over the draft"))
        return found

    # --------------------------------------------------------------- files
    def _centre(self) -> float:
        return _nice(0.5 * self.grid().domain[1], 6)

    def control_lines(self) -> list[str]:
        grid = self.grid()
        lines = [
            f"// DIVEMesh input: a decay test for REEF3D::{self.solver}, made by LAGOON",
            "// a slice of still water; the box floats in the middle",
            _line("B 10", grid.domain, "the domain [m]: x, y, z start and end"),
            _line("B 1", [grid.cube], "cell size [m]: cubes")
            if grid.cube
            else _line("B 2", grid.cells, "cells along x and y, layers in z"),
        ]
        if grid.stretched:
            lines += _stretched(self.depth)
        lines += _sides((6, "waves taken out"), (7, "waves taken out"), walls=False)
        return lines + _run_control(self.processes)

    def ctrl_lines(self) -> list[str]:
        grid = self.grid()
        x, half = self._centre(), 0.5 * self.length
        low = self.depth - self.draft + (self.offset if self.motion == "heave" else 0.0)
        box = [x - half, x + half, 0.0, grid.domain[3], low, low + self.box_height]
        pitch = self.motion == "pitch"
        zone = self.zone()
        lines = [
            f"// REEF3D input: a decay test for REEF3D::{self.solver}, made by LAGOON",
            _line("A 10", [SOLVER_CODES[self.solver]], f"REEF3D::{self.solver}"),
            "// no waves come in: zones at both ends take out those the box makes",
            _line("B 90", [1], "wave zones on"),
            _line("B 92", [2], "linear waves"),
            _line("B 93", [0.0, _nice(self.natural_period, 3)], "wave height 0 [m], period [s]"),
            _line("B 98", [2], "a relaxation zone at x start"),
            _line("B 99", [2 if self.solver == "CFD" else 1], "and one at x end"),
            _line("B 96", [zone, zone], "their lengths [m]"),
            "// the water",
            _line("F 60", [self.depth], "still water level [m]"),
            _line("W 1", [RHO], "density of the water [kg/m³]"),
            _line("W 22", [-G], "gravity [m/s²]"),
        ]
        if self.solver == "CFD":
            lines.append(_line("I 12", [1], "start with the hydrostatic pressure"))
        lines += [
            "// the box",
            _line("X 10", [1], "a floating body, moved by the water"),
            _line("X 11", [0, 0, int(not pitch), 0, int(pitch), 0],
                  "free in: surge, sway, heave, roll, pitch, yaw"),
            _line("X 21", [_nice(RHO * self.draft / self.box_height, 5)], "its density [kg/m³]"),
            _line("X 110", [_nice(v, 6) for v in box], "the box [m]: x, y, z start and end"),
        ]  # fmt: skip
        if pitch:
            lines.append(_line("X 101", [0.0, self.offset, 0.0], "turned at the start [degrees]"))
        lines += _time_lines(self) + _output_lines(self)
        y = 0.5 * grid.domain[3]
        lines += _gauge_lines([(x - half - 0.5 * self.wavelength, y), (x + half + zone, y)])
        return [*lines, "// the run", _line("M 10", [self.processes], "processes")]

    def reflection_gauges(self) -> tuple[int, ...] | None:
        return None

    def suggested(self) -> list[tuple[str, dict[str, str]]]:
        if self.motion == "pitch":
            return [("Three starting angles", {"Out of place": "2, 5, 10"})]
        d = self.draft
        heights = ", ".join(f"{share * d:.3g}" for share in (0.1, 0.25, 0.4))
        return [("Three starting heights", {"Out of place": heights})]


def _stretched(level: float) -> list[str]:
    return [
        _line("B 103", [5], "layers drawn together at a height (point focus)"),
        _line("B 113", [2.5], "how strongly"),
        _line("B 116", [level], "at the still water level [m]"),
    ]


# ======================================================================== a moored box
@dataclass
class FloatingBox(WaveFlume):
    """A moored floating box (a breakwater, a pontoon) in regular waves."""

    solver: str = "FNPF"
    depth: float = 1.0
    height: float = 0.04
    period: float = 2.2
    test_section: float = 3.0
    #: the box: length along the flume, draft and height [m]
    length: float = 0.5
    draft: float = 0.15
    box_height: float = 0.3
    #: the mooring: the natural period of the surge on its springs [s]
    surge_period: float = 12.0
    layers: int = 12

    key: ClassVar[str] = "floating_box"
    title: ClassVar[str] = "Moored floating box in waves"
    description: ClassVar[str] = (
        "A pontoon on soft springs in regular waves: how it surges, heaves and pitches, what "
        "it reflects and lets through. Over the wave period: its response curve."
    )
    solvers: ClassVar[tuple[str, ...]] = ("FNPF", "NHFLOW", "CFD")
    what: ClassVar[str] = "a moored floating box in waves"
    theory_gauges: ClassVar[bool] = False

    CELLS: ClassVar[dict[str, int]] = {"CFD": 8, "NHFLOW": 5, "FNPF": 5}

    @property
    def heave_period(self) -> float:
        return DecayTest(
            depth=self.depth, length=self.length, draft=self.draft, box_height=self.box_height
        ).natural_period

    @property
    def pitch_period(self) -> float:
        return DecayTest(
            depth=self.depth, length=self.length, draft=self.draft, box_height=self.box_height,
            motion="pitch",
        ).natural_period  # fmt: skip

    def run_time(self) -> float:
        return BODY_WORK * super().run_time()

    def stiffness(self) -> float:
        """Of the mooring along x, per metre of width [N/m²]."""
        mass = RHO * self.length * self.draft
        return 1.5 * mass * (2.0 * math.pi / self.surge_period) ** 2

    def cell_size(self) -> float:
        across = self.draft / self.CELLS[self.solver]
        if self.solver == "CFD" and not self.resolution:
            low = RULES["cells_per_height"][0] + 0.5
            return _nice(min(self.height / low, across))
        return min(super().cell_size(), across)

    def air(self) -> float:
        return _nice(max(3.0 * self.height, self.box_height - self.draft + 2.0 * self.height))

    def centre(self) -> float:
        generation, test, _ = self.zones()
        return _nice(generation + 0.55 * test, 4)

    # --------------------------------------------------------------- facts
    def own_facts(self) -> list[tuple[str, str]]:
        facts = super().own_facts()
        k = wavenumber(self.period, self.depth)
        facts[4:4] = [
            (
                "Box",
                f"{self.length:g} m long, draft {self.draft:g} m, "
                f"{RHO * self.draft / self.box_height:.0f} kg/m³, at x {self.centre():g} m",
            ),
            ("Length against the waves", f"B/L {self.length / self.wavelength:.2f}"),
            (
                "Natural periods",
                f"about {self.heave_period:.3g} s in heave, {self.pitch_period:.3g} s in pitch",
            ),
            ("Slope of the waves", f"{math.degrees(0.5 * k * self.height):.2g}° at most"),
            ("Mooring", f"springs of {self.stiffness():.3g} N/m per metre of width in all"),
        ]
        facts.append(("Cells over the draft", f"{self.draft / self.grid().dx:.0f}"))
        return facts

    def own_findings(self) -> list[tuple[str, str]]:
        found = _box_findings(self.length, self.draft, self.box_height, self.depth)
        if found:
            return found
        found = super().own_findings()
        if _metacentre(self.length, self.draft, self.box_height) <= 0:
            found.append(("error", "the box is not stable, it turns over: wider, or less high"))
        if self.box_height - self.draft < self.height:
            found.append(("warning", "less freeboard than the wave height: water comes over it"))
        if self.surge_period < 4.0 * self.period:
            found.append(
                (
                    "warning",
                    "a stiff mooring: its natural period at least 4 times the waves', or it "
                    "takes part in the motion",
                )
            )
        for name, own in (("heave", self.heave_period), ("pitch", self.pitch_period)):
            if abs(self.period / own - 1.0) < 0.12:
                found.append(
                    (
                        "note",
                        f"the waves are near the natural period in {name} ({own:.3g} s): large "
                        "motions that take long to settle",
                    )
                )
        if self.solver == "FNPF" and self.height > 0.5 * self.draft:
            found.append(("warning", "high waves for FNPF at this draft: NHFLOW or CFD"))
        if self.length > 0.3 * self.test_section * self.wavelength:
            found.append(("error", "the box does not fit the test section: a longer one"))
        return found

    # --------------------------------------------------------------- files
    def structure_ctrl(self) -> list[str]:
        grid = self.grid()
        x, half, width = self.centre(), 0.5 * self.length, grid.domain[3]
        low = self.depth - self.draft
        y = _nice(0.5 * width, 5)
        k = _nice(0.5 * self.stiffness() * width, 3)
        reach = _nice(0.8 * self.wavelength)
        pull = _nice(k * 5.0 * self.height, 3)
        ends = ((x - half - reach, x - half), (x + half + reach, x + half))
        box = [x - half, x + half, 0.0, width, low, low + self.box_height]
        return [
            _line("W 1", [RHO], "density of the water [kg/m³]"),
            "// the box",
            _line("X 10", [1], "a floating body, moved by the water"),
            _line("X 11", [1, 0, 1, 0, 1, 0], "free in: surge, sway, heave, roll, pitch, yaw"),
            _line("X 21", [_nice(RHO * self.draft / self.box_height, 5)], "its density [kg/m³]"),
            _line("X 110", [_nice(v, 6) for v in box], "the box [m]: x, y, z start and end"),
            "// its mooring: a spring to either side at the water level",
            _line("X 310", [4], "springs"),
            *(
                _line("X 312", [_nice(a, 6), _nice(b, 6), y, y, self.depth, self.depth, k, pull],
                      "x, y, z from, to [m], N/m, pull at rest [N]")
                for a, b in ends
            ),
        ]  # fmt: skip

    def gauges(self) -> list[tuple[float, float]]:
        """Three before the box (for the reflection), two behind it."""
        y = _nice(0.5 * self.grid().domain[3], 4)
        generation, test, _ = self.zones()
        front, back = self.centre() - 0.5 * self.length, self.centre() + 0.5 * self.length
        rest = generation + test - back
        before = [front - f * self.wavelength for f in (1.0, 0.87, 0.7)]
        return [(_nice(x, 5), y) for x in (*before, back + 0.6 * rest, back + 0.9 * rest)]

    def reflection_gauges(self) -> tuple[int, ...]:
        return 1, 2, 3

    def result_gauges(self) -> tuple[int, ...]:
        return (5,)

    def suggested(self) -> list[tuple[str, dict[str, str]]]:
        own = self.heave_period
        low, high = _nice(0.7 * own), _nice(2.0 * own)
        return [
            ("Response curve over the wave period", {"Wave period": f"9 from {low:g} to {high:g}"})
        ]

    def result_formulas(self) -> dict[str, str]:
        """The response per wave amplitude; pitch per wave slope."""
        return {
            "RAO_heave": "2 * heave / H",
            "RAO_surge": "2 * surge / H",
            "RAO_pitch": "pitch * pi / 180 / (pi * H / L)",
        }


# ======================================================================== scour
@dataclass
class PierScour(ChannelPier):
    """The scour hole a flow digs around a round pier in a sand bed."""

    solver: str = "CFD"
    discharge: float = 0.18
    width: float = 2.0
    depth: float = 0.3
    length: float = 4.5
    diameter: float = 0.2
    #: the sand: median grain [mm]
    grain: float = 0.97
    #: how long the bed is let change [hours]
    hours: float = 2.0

    key: ClassVar[str] = "pier_scour"
    title: ClassVar[str] = "Scour around a pier"
    description: ClassVar[str] = (
        "A round bridge pier in a sand bed: the hole the flow digs around it over some hours."
    )
    what: ClassVar[str] = "the scour around a pier"
    solvers: ClassVar[tuple[str, ...]] = ("NHFLOW", "CFD")

    #: density of the grains [kg/m³]
    SAND: ClassVar[float] = 2650.0
    #: the longest time step of the bed [s]
    BED_STEP: ClassVar[float] = 5.0

    def uses(self, name: str) -> bool:
        return name != "roughness" and super().uses(name)

    def cells_over_depth(self) -> float:
        # (long runs in 3D: the coarse end of the rules)
        return self.resolution or {"CFD": 12.0, "NHFLOW": 8.0}[self.solver]

    # --------------------------------------------------------------- the sand
    @property
    def _d50(self) -> float:
        return 1e-3 * self.grain

    @property
    def bed_roughness(self) -> float:
        return 3.0 * self._d50

    @property
    def shields(self) -> float:
        """Of the flow before the pier (log law over the depth)."""
        friction = self.velocity / (2.5 * math.log(12.0 * self.depth / self.bed_roughness))
        return friction**2 / ((self.SAND / RHO - 1.0) * G * self._d50)

    @property
    def critical_shields(self) -> float:
        """Soulsby (1997) after Shields."""
        size = self._d50 * ((self.SAND / RHO - 1.0) * G / 1.0e-12) ** (1.0 / 3.0)
        return 0.3 / (1.0 + 1.2 * size) + 0.055 * (1.0 - math.exp(-0.02 * size))

    @property
    def expected_scour(self) -> float:
        """The depth of the hole in the end, HEC-18 for a round pier [m]."""
        return 2.0 * 1.1 * self.diameter * (self.depth / self.diameter) ** 0.35 * self.froude**0.43

    # --------------------------------------------------------------- time
    def spin_up(self) -> float:
        """The flow settles before the bed is let go [s]."""
        return _nice(1.0 * self.flow_through())

    def end_time(self) -> float:
        """The flow's time: the bed's runs ahead of it, up to BED_STEP per ten steps."""
        if self.duration > 0:
            return self.duration
        updates = 3600.0 * self.hours / (0.4 * self.BED_STEP)
        return _nice(self.spin_up() + 10.0 * updates * self.time_step(), 3)

    # --------------------------------------------------------------- facts
    def own_facts(self) -> list[tuple[str, str]]:
        facts = super().own_facts()
        ratio = self.shields / self.critical_shields
        moving = "the whole bed moves" if ratio > 1 else "only the bed at the pier moves"
        facts[4:4] = [
            (
                "Bed",
                f"Shields number {self.shields:.3f}, {self.critical_shields:.3f} moves the sand: "
                f"{moving}",
            ),
            (
                "Scour in the end",
                f"about {self.expected_scour:.2g} m, {self.expected_scour / self.diameter:.1f} "
                "diameters (HEC-18, on the safe side)",
            ),
            ("Time of the bed", f"{self.hours:g} h, ahead of the flow's"),
        ]
        return facts

    def own_findings(self) -> list[tuple[str, str]]:
        if min(self.grain, self.hours) <= 0:
            return [("error", "the grain and the hours must be above 0")]
        found = super().own_findings()
        ratio = self.shields / self.critical_shields
        if ratio < 0.4:
            found.append(
                ("warning", "a slow flow for this sand: below 0.4 of what moves it there is no "
                 "scour at the pier either")
            )  # fmt: skip
        if ratio > 8:
            found.append(("warning", "a fast flow for this sand: much of it goes in suspension"))
        if self.solver == "NHFLOW":
            found.append(
                (
                    "note",
                    "NHFLOW has the flow around the pier with few layers: the horseshoe vortex, "
                    "and so the hole's depth, is CFD's",
                )
            )
        return found

    # --------------------------------------------------------------- files
    def _sand_depth(self) -> float:
        return 1.3 * self.expected_scour

    def grid(self) -> Grid:
        grid = super().grid()
        if not grid.cube:
            return grid
        below = max(math.ceil(self._sand_depth() / grid.cube), 1)  # the sand under z = 0
        nx, ny, nz = grid.cells
        xs, xe, ys, ye, _zs, ze = grid.domain
        return Grid((xs, xe, ys, ye, -below * grid.cube, ze), (nx, ny, nz + below), grid.cube)

    def structure_control(self) -> list[str]:
        x, y = self.place, _nice(0.5 * self.width, 5)
        return [
            "// the pier",
            _line("S 33", [x, y, self.diameter / 2.0], "centre x, y, radius [m]"),
        ]

    def ctrl_lines(self) -> list[str]:
        lines = super().ctrl_lines()
        rough = next(k for k, text in enumerate(lines) if text.startswith("B 50 "))
        lines[rough] = _line("B 50", [self.bed_roughness], "roughness ks [m]: 3 grains")
        return lines

    def structure_ctrl(self) -> list[str]:
        x, y, d = self.place, _nice(0.5 * self.width, 5), self.diameter
        cfd = self.solver == "CFD"
        lines = [
            *self.settled_start(),
            "// the sand bed",
            _line("S 10", [1], "sediment transport"),
            _line("S 11", [3 if cfd else 2],
                  "bed load: " + ("Engelund and Fredsøe" if cfd else "Meyer-Peter and Müller")),
            _line("S 20", [self._d50], "median grain d50 [m]"),
            _line("S 21", [3.0], "roughness of the bed in grains"),
            _line("S 22", [self.SAND], "density of the grains [kg/m³]"),
            _line("S 24", [0.4], "pores in the bed, their share"),
            _line("S 30", [_nice(self.critical_shields, 3)], "critical Shields number"),
            _line("S 16", [4 if cfd else 1],
                  "bed shear stress from the " + ("turbulence" if cfd else "velocity (log law)")),
            _line("S 80", [4], "sand on a slope moves more easily (Fredsøe)"),
            _line("S 81", [32.0], "angle of repose [degrees]"),
            _line("S 82", [5.0], "and how much it varies"),
            _line("S 90", [1], "steeper sand slides"),
            _line("S 91", [10], "in at most so many steps"),
            "// the bed's time",
            _line("S 41", [2], "the bed moves once the flow has settled"),
            _line("S 45", [self.spin_up()], "from this time on [s]"),
            _line("S 42", [1], "then every so many time steps of the flow"),
            _line("S 44", [10], "here"),
            _line("S 13", [self.BED_STEP], "by at most so much time of the bed [s]"),
            _line("S 14", [0.3], "or a Courant number of the bed"),
            _line("S 19", [_nice(3600.0 * self.hours, 5)], "the bed's time to run [s]: the end"),
            _line("S 50", [1], "the bed is fixed at the inflow"),
            _line("S 73", [0.0, _nice(0.5 * self.place), 0.0, 0.0, 0.0],
                  "no transport at x 0, growing over so many m (z, m, angle, x, y)"),
        ]  # fmt: skip
        if cfd:
            lines.append(_line("S 57", [0.0], "the sand's surface at the start, z [m]"))
        reach = 0.5 * d + 2.0 * self.grid().dx
        lines += [
            "// what is written of the bed",
            _line("P 122", [1], "the deepest scour over time"),
            *(
                _line("P 121", [_nice(a, 5), _nice(b, 5)], "bed level at x, y [m]")
                for a, b in ((x - reach, y), (x, y + reach), (x + reach, y), (x + 3 * d, y))
            ),
        ]
        last = self.length - 2.0 * self.grid().dx
        points = [(max(x - 3 * d, 0.3 * x), y), (min(x + 5 * d, last), y)]
        return [*lines, *_gauge_lines(points)]

    def suggested(self) -> list[tuple[str, dict[str, str]]]:
        q = self.discharge
        return [("Three discharges", {"Discharge": f"{0.8 * q:.3g}, {q:.3g}, {1.2 * q:.3g}"})]


__all__ = ["DecayTest", "FloatingBox", "PierScour", "added_mass"]
