# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Flow: an open channel, a pier, a weir or a groyne in it, a river reach, a dam break
(the numbers they work out: :mod:`lagoonviz.core.scenarios`)."""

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
)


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

    key: ClassVar[str] = "open_channel"
    title: ClassVar[str] = "Open channel"
    description: ClassVar[str] = (
        "A straight channel with a level bed: a discharge comes in, a water level holds it "
        "at the outflow."
    )
    what: ClassVar[str] = "an open channel"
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
            f"// DIVEMesh input: {self.what} for REEF3D::{self.solver}, made by LAGOON",
            "// x along the channel (the water comes in at x = 0), y across, z up from the bed",
            _line("B 10", [xs, xe, ys, ye, zs, ze], "the domain [m]: x, y, z start and end"),
        ]
        if grid.cube:
            lines.append(_line("B 1", [grid.cube], "cell size [m]: cubes"))
        else:
            lines.append(_line("B 2", [nx, ny, nz], "cells along x and y, layers in z"))
        lines += _sides((1, "inflow"), (2, "outflow"), walls=not self.two_d)
        lines += self.structure_control()
        return lines + _run_control(self.processes)

    def structure_control(self) -> list[str]:
        """A structure in control.txt."""
        return []

    def structure_ctrl(self) -> list[str]:
        """A structure, its forces and gauges in ctrl.txt."""
        return []

    def ctrl_lines(self) -> list[str]:
        lines = [
            f"// REEF3D input: {self.what} for REEF3D::{self.solver}, made by LAGOON",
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
        elif self.solver == "SFLOW":
            lines += [
                _line("A 218", [1], "bed friction (Manning, from the roughness)"),
                _line("A 260", [1], "turbulence: k-ε"),
            ]
        else:
            lines += [
                _line("A 519", [1 if self.two_d else 2], "friction of the bed (and walls)"),
                _line("A 560", [1], "turbulence: k-ε"),
            ]
        lines.append(_line("W 22", [-G], "gravity [m/s²]"))
        lines += self.structure_ctrl() + _time_lines(self) + _output_lines(self)
        return [*lines, "// the run", _line("M 10", [self.processes], "processes")]


# ======================================================================== in a channel
@dataclass
class ChannelStructure(OpenChannel):
    """A structure in an open channel (the pier, the weir and the groyne share this)."""

    solver: str = "NHFLOW"
    two_d: bool = False

    solvers: ClassVar[tuple[str, ...]] = ("SFLOW", "NHFLOW", "CFD")

    @property
    def place(self) -> float:
        """x of the structure: a third of the way down the channel."""
        return _nice(self.length / 3.0, 3)

    def fine(self) -> float:
        """The cell size the structure needs [m]."""
        return self.depth

    def grid(self) -> Grid:
        per_depth = self.cells_over_depth()
        if self.solver == "CFD":
            dx = _nice(min(self.depth / per_depth, self.fine()))
            nx = max(round(self.length / dx), 1)
            ny = 1 if self.two_d else max(round(self.width / dx), 1)
            nz = max(round((self.level_before() + self.air()) / dx), 1)
            return Grid((0.0, nx * dx, 0.0, ny * dx, 0.0, nz * dx), (nx, ny, nz), cube=dx)
        dx = _nice(min(self.depth / 2.0, self.fine()))
        nx = max(round(self.length / dx), 1)
        width = _nice(self.length / nx) if self.two_d else self.width
        ny = 1 if self.two_d else max(round(self.width / dx), 1)
        layers = 1 if self.solver == "SFLOW" else int(per_depth)
        top = self.level_before() + self.air()
        return Grid((0.0, self.length, 0.0, width, 0.0, top), (nx, ny, layers))

    def cells_over_depth(self) -> float:
        return self.resolution or RULES["cells_per_depth"].get(self.solver, (1, 1))[1]

    def level_before(self) -> float:
        """The water level upstream of the structure [m]."""
        return self.depth

    def time_step(self) -> float:
        return RULES["courant"][self.solver] * self.grid().dx / max(self.speed(), 1e-9)

    def settled_start(self) -> list[str]:
        """Start with the flow around the structure (CFD: I 10 does)."""
        if self.solver == "CFD":
            return []
        return [_line("I 11", [1], "start with potential flow around it")]

    def own_findings(self) -> list[tuple[str, str]]:
        if self.solver != "SFLOW":
            return super().own_findings()
        return OpenChannel.own_findings(self.with_values(solver="NHFLOW", resolution=10))

    def own_facts(self) -> list[tuple[str, str]]:
        facts = super().own_facts()
        if self.solver == "SFLOW":  # one layer: no cells over the depth
            facts = [f for f in facts if not f[0].endswith("over the depth")]
        return facts


@dataclass
class ChannelPier(ChannelStructure):
    """A round pier in the middle of a channel."""

    discharge: float = 0.4
    width: float = 2.0
    depth: float = 0.4
    length: float = 8.0
    roughness: float = 0.001
    #: diameter of the pier [m]
    diameter: float = 0.3

    key: ClassVar[str] = "channel_pier"
    title: ClassVar[str] = "Channel with a pier"
    description: ClassVar[str] = (
        "A round bridge pier in the middle of a channel: the water level before it, its wake "
        "and the force on it."
    )
    what: ClassVar[str] = "a pier in an open channel"

    def fine(self) -> float:
        rule = RULES["cells_per_diameter"][0 if self.solver == "CFD" else 1]
        return self.diameter / rule

    @property
    def reynolds(self) -> float:
        return self.velocity * self.diameter / 1.0e-6

    def own_facts(self) -> list[tuple[str, str]]:
        facts = super().own_facts()
        blocked = self.diameter / self.width
        speed = self.velocity / max(1.0 - blocked, 1e-6)
        force = 0.5 * 1000.0 * 1.0 * self.diameter * self.depth * self.velocity**2
        facts[3:3] = [
            (
                "Pier",
                f"at x {self.place:g} m, takes {blocked:.0%} of the width: {speed:.3g} m/s "
                "beside it",
            ),
            ("Reynolds number of the pier", f"{self.reynolds:.2g}"),
            ("Force expected", f"about {force:.3g} N (drag coefficient 1)"),
            ("Wake", f"sheds a vortex about every {self.diameter / (0.2 * self.velocity):.3g} s"),
        ]
        facts.append(("Cells across the pier", f"{self.diameter / self.grid().dx:.0f}"))
        return facts

    def own_findings(self) -> list[tuple[str, str]]:
        if min(self.diameter, self.discharge) <= 0:
            return [("error", "the diameter and the discharge must be above 0")]
        if self.diameter >= 0.9 * self.width:
            return [("error", "the pier closes the channel: a smaller one or a wider channel")]
        found = super().own_findings()
        beside = self.velocity / (1.0 - self.diameter / self.width) / math.sqrt(G * self.depth)
        if beside >= 1.0 > self.froude:
            found.append(
                (
                    "warning",
                    f"critical flow beside the pier (Froude {beside:.2f}): it holds the water "
                    "back, the level before it rises",
                )
            )
        if self.length - self.place < 8.0 * self.diameter:
            found.append(("warning", "less than 8 diameters behind the pier: a longer channel"))
        across = self.diameter / self.grid().dx
        if across < 0.9 * RULES["cells_per_diameter"][0]:
            found.append(("warning", f"{across:.0f} cells across the pier: at least 8"))
        return found

    def structure_control(self) -> list[str]:
        if self.solver == "NHFLOW":
            return []
        x, y = self.place, _nice(0.5 * self.width, 5)
        return [
            "// the pier",
            _line("S 33", [x, y, self.diameter / 2.0], "centre x, y, radius [m]"),
        ]

    def structure_ctrl(self) -> list[str]:
        x, y, r = self.place, _nice(0.5 * self.width, 5), self.diameter / 2.0
        d, lines = self.diameter, self.settled_start()
        top = _nice(self.grid().domain[5], 3)
        if self.solver == "NHFLOW":
            lines += [
                "// the pier",
                _line("A 584", [x, y, 0.0, top, r], "centre x, y, z from, to, radius [m]"),
            ]
        if self.solver != "SFLOW":
            e = r + 2.0 * self.grid().dx
            box = [_nice(v, 5) for v in (x - e, x + e, y - e, y + e)]
            lines.append(_line("P 81", [*box, 0.0, top], "the box of the force on it [m]"))
        points = [(x - 3 * d, y), (x - 0.7 * d, y), (x, y + 0.75 * d), (x + d, y), (x + 5 * d, y)]
        return [*lines, *_gauge_lines(points)]


@dataclass
class ChannelWeir(ChannelStructure):
    """A broad-crested weir across a channel."""

    discharge: float = 0.2
    width: float = 1.0
    depth: float = 0.35
    length: float = 10.0
    roughness: float = 0.001
    two_d: bool = True
    #: the weir's height above the bed and its crest's length along the flow [m]
    height: float = 0.3
    crest: float = 0.8
    #: its faces, 1:slope (0: upright)
    slope: float = 2.0

    key: ClassVar[str] = "channel_weir"
    title: ClassVar[str] = "Channel with a weir"
    description: ClassVar[str] = (
        "A broad-crested weir across a channel: the water level it holds before it, critical "
        "flow over it, the jump behind it."
    )
    what: ClassVar[str] = "a weir in an open channel"

    @property
    def head(self) -> float:
        """The energy head over the crest: 1.5 critical depths [m]."""
        return 1.5 * self.critical_depth

    @property
    def drowned(self) -> bool:
        """The tailwater holds the water back: above the crest by more than about 0.8 of
        the head."""
        return self.depth > self.height + 0.8 * self.head

    def level_before(self) -> float:
        energy = self.height + self.head
        if self.drowned:
            return max(energy, self.depth)
        q = self.discharge / max(self.width, 1e-9)
        level = energy
        for _ in range(30):  # the energy head less the velocity head there
            level = energy - (q / level) ** 2 / (2.0 * G)
        return level

    def fine(self) -> float:
        cells = 12.0 if self.solver != "CFD" else 10.0
        return min(self.critical_depth, self.height, self.crest) / (cells / 2.0)

    def speed(self) -> float:
        fast = math.sqrt(2.0 * G * (self.height + self.head))  # below the weir
        if self.solver == "CFD":
            return fast + math.sqrt(G * self.grid().cube)
        return fast + math.sqrt(G * self.depth)

    def flow_through(self) -> float:
        # (the pool before the weir is the slow part)
        q = self.discharge / max(self.width, 1e-9)
        return (self.place * self.level_before() + (self.length - self.place) * self.depth) / q

    def end_time(self) -> float:
        if self.duration > 0:
            return self.duration
        # (it starts with the water held before the weir: half the usual time settles it)
        return _nice(0.5 * RULES["flow_throughs"] * self.flow_through(), 2)

    def own_facts(self) -> list[tuple[str, str]]:
        facts = super().own_facts()
        start, a, b, end = self.corners()
        facts[3:3] = [
            ("Weir", f"x {start:g} to {end:g} m, {self.height:g} m high"),
            (
                "Water level before it",
                f"about {self.level_before():.3g} m ({self.head:.3g} m of head over the crest)",
            ),
            (
                "Over the crest",
                "drowned: the tailwater holds it back"
                if self.drowned
                else f"free flow, critical: {self.critical_depth:.3g} m deep",
            ),
        ]
        return [f for f in facts if f[0] != "Head loss along the channel"]

    def own_findings(self) -> list[tuple[str, str]]:
        if min(self.height, self.crest, self.discharge) <= 0 or self.slope < 0:
            return [("error", "the weir's height and crest and the discharge must be above 0")]
        found = super().own_findings()
        start, _a, _b, end = self.corners()
        if start < 3.0 * self.level_before() or end > self.length - 5.0 * self.depth:
            found.append(
                ("warning", "little room before or behind the weir: a longer channel is better")
            )
        if self.crest < 2.0 * self.head:
            found.append(
                ("note", "the crest is short for its head (under 2): not quite broad-crested")
            )
        if self.solver == "SFLOW":
            found.append(
                ("note", "SFLOW is depth-averaged: the level before the weir is right, the jet not")
            )
        if self.slope < 1 and self.solver != "CFD":
            found.append(
                ("warning", f"upright faces are hard on {self.solver}: 1:1 or gentler, or CFD")
            )
        return found

    def corners(self) -> tuple[float, float, float, float]:
        run = self.slope * self.height
        a = self.place
        return a - run, a, _nice(a + self.crest, 5), _nice(a + self.crest + run, 5)

    def structure_control(self) -> list[str]:
        start, a, b, end = self.corners()
        grid = self.grid()
        y = (_nice(-grid.dx), _nice(grid.domain[3] + grid.dx, 5))
        lines = ["// the weir", _line("S 10", [a, b, *y, 0.0, self.height], "below the crest")]
        if self.slope > 0:
            lines += [
                _line("S 61", [_nice(start, 5), a, *y, 0.0, self.height], "the face upstream"),
                _line("S 61", [b, end, *y, self.height, 0.0], "the face downstream"),
            ]
        return lines

    def structure_ctrl(self) -> list[str]:
        start, a, b, end = self.corners()
        grid = self.grid()
        far = grid.domain[1] + grid.dx
        y = _nice(0.5 * grid.domain[3], 4)
        level = _nice(self.level_before(), 4)
        middle = _nice(0.5 * (a + b), 5)
        points = [(0.5 * start, y), (0.9 * start, y), (middle, y), (0.5 * (end + self.length), y)]
        return [
            _line(
                "F 72",
                [-far, middle, -far, far, level],
                "start with the water held before the weir: x, y from, to, level [m]",
            ),
            *_gauge_lines(points),
        ]


@dataclass
class ChannelGroyne(ChannelStructure):
    """A groyne from one bank into a channel."""

    solver: str = "SFLOW"
    discharge: float = 1.0
    width: float = 4.0
    depth: float = 0.5
    length: float = 30.0
    roughness: float = 0.01
    #: how far it reaches into the channel and its thickness along the flow [m]
    reach: float = 1.0
    thickness: float = 0.3

    key: ClassVar[str] = "channel_groyne"
    title: ClassVar[str] = "Channel with a groyne"
    description: ClassVar[str] = (
        "A groyne (or an abutment) from one bank into a channel: the contraction beside it, "
        "the recirculation behind it."
    )
    what: ClassVar[str] = "a groyne in an open channel"

    def fine(self) -> float:
        return min(self.reach / 8.0, self.thickness / 3.0)

    def own_facts(self) -> list[tuple[str, str]]:
        facts = super().own_facts()
        left = 1.0 - self.reach / self.width
        facts[3:3] = [
            (
                "Groyne",
                f"at x {self.place:g} m, closes {self.reach / self.width:.0%} of the width: "
                f"{self.velocity / left:.3g} m/s beside it",
            ),
            ("Recirculation behind it", f"about {10 * self.reach:.3g} m long (10 to 12 lengths)"),
        ]
        return facts

    def own_findings(self) -> list[tuple[str, str]]:
        if min(self.reach, self.thickness, self.discharge) <= 0:
            return [("error", "the groyne's sizes and the discharge must be above 0")]
        if self.reach >= 0.9 * self.width:
            return [("error", "the groyne closes the channel: a shorter one")]
        found = super().own_findings()
        if self.length - self.place < 12.0 * self.reach:
            found.append(
                (
                    "warning",
                    "the recirculation behind the groyne reaches the outflow: a channel of "
                    f"{_nice(18.0 * self.reach):g} m or more",
                )
            )
        if self.velocity / (1.0 - self.reach / self.width) >= math.sqrt(G * self.depth):
            found.append(("warning", "critical flow beside the groyne: it holds the water back"))
        return found

    def structure_control(self) -> list[str]:
        grid = self.grid()
        x0 = self.place
        box = [x0, x0 + self.thickness, _nice(-grid.dx), self.reach, _nice(-grid.dx)]
        top = _nice(grid.domain[5] + grid.dx, 4)
        return ["// the groyne, from the bank at y = 0", _line("S 10", [*box, top], "a box [m]")]

    def structure_ctrl(self) -> list[str]:
        x, b, w = self.place, self.reach, self.width
        points = [(x - 3 * b, 0.5 * w), (x, 0.5 * (b + w)), (x + 3 * b, 0.4 * b)]
        points += [(x + 3 * b, 0.5 * (b + w)), (x + 12 * b, 0.5 * w)]
        gauges = _gauge_lines([(min(a, 0.95 * self.length), y) for a, y in points])
        return [*self.settled_start(), *gauges]


# ======================================================================== a river
@dataclass
class RiverReach(Scenario):
    """A reach of a meandering river with its valley floor: a channel of trapezoidal
    section that falls along x, given to DIVEMesh as points (geo.dat)."""

    solver: str = "SFLOW"
    #: discharge [m³/s]
    discharge: float = 60.0
    #: width of the river's bed and height of its banks (1:2) [m]
    width: float = 20.0
    bank: float = 4.0
    #: the valley's fall along x [m/m]
    slope: float = 0.001
    #: bed roughness ks [m]
    roughness: float = 0.05
    #: length of the reach along the valley, one bend's wavelength and its swing [m]
    length: float = 1000.0
    bend: float = 400.0
    swing: float = 40.0
    #: cells across the bed; 0: as RULES
    resolution: float = 0.0
    layers: int = 5

    key: ClassVar[str] = "river_reach"
    title: ClassVar[str] = "River reach"
    description: ClassVar[str] = (
        "A meandering river in its valley: a discharge, a sloping bed with banks, normal depth. "
        "For a real river: Map and River corridor in the set-up."
    )
    solvers: ClassVar[tuple[str, ...]] = ("SFLOW", "NHFLOW")

    #: the banks, 1:BANK
    BANK: ClassVar[float] = 2.0

    # --------------------------------------------------------------- the river
    def centre_line(self, x: float) -> float:
        """How far the river is off the valley's axis at x: bends, straight at both ends."""
        if self.swing <= 0 or self.bend <= 0:
            return 0.0
        end = 0.15 * self.length
        ease = min(1.0, max(0.0, min(x, self.length - x) / end - 0.3) / 0.7)
        ease = ease * ease * (3.0 - 2.0 * ease)
        return self.swing * ease * math.sin(2.0 * math.pi * x / self.bend)

    def sinuosity(self) -> float:
        """The river's length over the valley's."""
        n = 1000
        xs = [self.length * i / n for i in range(n + 1)]
        ys = [self.centre_line(x) for x in xs]
        long = sum(math.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i]) for i in range(n))
        return long / self.length

    def normal_depth(self) -> float:
        """The depth at which the fall drives the discharge (Manning-Strickler)."""
        # n as SFLOW takes it from ks (ks^1/6 / 20); NHFLOW's log law: / 26
        n = self.roughness ** (1.0 / 6.0) / (20.0 if self.solver == "SFLOW" else 26.0)
        fall = self.slope / self.sinuosity()
        low, high = 1e-4, 1000.0
        for _ in range(80):
            h = 0.5 * (low + high)
            area = (self.width + self.BANK * h) * h
            wetted = self.width + 2.0 * h * math.hypot(1.0, self.BANK)
            if area * (area / wetted) ** (2.0 / 3.0) * math.sqrt(fall) / n < self.discharge:
                low = h
            else:
                high = h
        return h

    def velocity(self) -> float:
        h = self.normal_depth()
        return self.discharge / ((self.width + self.BANK * h) * h)

    def froude(self) -> float:
        h = self.normal_depth()
        mean = (self.width + self.BANK * h) * h / (self.width + 2.0 * self.BANK * h)
        return self.velocity() / math.sqrt(G * mean)

    def half_width(self) -> float:
        """Half the valley shown: the bends, the banks and some floor beyond."""
        return _nice(self.swing + 0.5 * self.width + self.BANK * self.bank + self.width, 3)

    def bed(self, x: float, y: float) -> float:
        """The ground's height at a point; the bed at the outflow is at 0."""
        level = self.slope * (self.length - x)
        middle = self.half_width() + self.centre_line(x)
        # across the river, not along y: the bends lean
        d = 1.0
        lean = (self.centre_line(x + d) - self.centre_line(x - d)) / (2.0 * d)
        off = abs(y - middle) / math.hypot(1.0, lean) - 0.5 * self.width
        return level + min(max(off, 0.0) / self.BANK, self.bank)

    def speed(self) -> float:
        return 1.5 * self.velocity() + math.sqrt(G * self.normal_depth())

    def flow_through(self) -> float:
        return self.length * self.sinuosity() / max(self.velocity(), 1e-9)

    def end_time(self) -> float:
        if self.duration > 0:
            return self.duration
        return _nice(2.0 * self.flow_through(), 2)

    def output_interval(self) -> tuple[float, float]:
        end = self.end_time()
        return _nice(end / 20.0), _nice(end / 50.0)

    # --------------------------------------------------------------- grid
    def cell_size(self) -> float:
        return _nice(self.width / (self.resolution or RULES["cells_per_width"][1]))

    def grid(self) -> Grid:
        dx = self.cell_size()
        wide = 2.0 * self.half_width()
        nx, ny = max(round(self.length / dx), 1), max(round(wide / dx), 1)
        layers = 1 if self.solver == "SFLOW" else max(self.layers, 1)
        top = _nice(self.slope * self.length + self.bank + 1.0, 3)
        return Grid((0.0, self.length, 0.0, wide, 0.0, top), (nx, ny, layers))

    def time_step(self) -> float:
        return RULES["courant"][self.solver] * self.grid().dx / max(self.speed(), 1e-9)

    # --------------------------------------------------------------- facts
    def own_facts(self) -> list[tuple[str, str]]:
        h = self.normal_depth()
        return [
            ("Normal depth", f"{h:.3g} m, {self.bank - h:.3g} m below the banks"),
            ("Mean velocity", f"{self.velocity():.3g} m/s"),
            ("Froude number", f"{self.froude():.2f}"),
            (
                "River",
                f"{self.length * self.sinuosity():.4g} m along its bends (sinuosity "
                f"{self.sinuosity():.2f}), falls {self.slope * self.length:.3g} m",
            ),
            ("Water passes through in", f"{self.flow_through():.3g} s"),
            ("Cells across the bed", f"{self.width / self.grid().dx:.0f}"),
            ("Time step", f"about {self.time_step():.3g} s"),
        ]

    def own_findings(self) -> list[tuple[str, str]]:
        if min(self.discharge, self.width, self.bank, self.slope, self.roughness, self.length) <= 0:
            return [("error", "all but the bends must be above 0")]
        found = []
        h = self.normal_depth()
        if h >= self.bank:
            found.append(
                (
                    "warning",
                    f"the river floods its banks: {h:.3g} m deep between banks of "
                    f"{self.bank:g} m. The valley floor is flooded, the outflow level is a guess",
                )
            )
        if self.froude() >= 1:
            found.append(
                (
                    "warning",
                    f"supercritical flow (Froude {self.froude():.2f}): the water level at the "
                    "outflow does not hold it. A gentler slope or a rougher bed",
                )
            )
        across = self.width / self.grid().dx
        low, _ = RULES["cells_per_width"]
        if across < 0.95 * low:
            found.append(("warning", f"{across:.0f} cells across the bed: at least {low}"))
        if self.swing > 0 and self.bend < 4.0 * self.width:
            found.append(("warning", "bends this tight (under 4 widths) cut into each other"))
        return found

    # --------------------------------------------------------------- files
    def data_files(self) -> dict[str, str]:
        grid = self.grid()
        nx, ny, _ = grid.cells
        # points at every node and one cell beyond the sides, for DIVEMesh's interpolation
        step_x, step_y = self.length / nx, grid.domain[3] / ny
        rows = []
        for i in range(-1, nx + 2):
            x = i * step_x
            for j in range(-1, ny + 2):
                y = j * step_y
                rows.append(f"{x:.6g} {y:.6g} {self.bed(x, y):.5g}")
        return {"geo.dat": "\n".join(rows) + "\n"}

    def control_lines(self) -> list[str]:
        grid = self.grid()
        return [
            f"// DIVEMesh input: a river reach for REEF3D::{self.solver}, made by LAGOON",
            "// x down the valley (the river comes in at x = 0), y across, z up from the bed at "
            "the outflow",
            _line("B 10", grid.domain, "the domain [m]: x, y, z start and end"),
            _line("B 2", grid.cells, "cells along x and y, layers in z"),
            *_sides((1, "inflow"), (2, "outflow"), walls=True),
            "// the ground",
            _line("G 10", [1], "from the points of geo.dat"),
            *_run_control(self.processes),
        ]

    def gauges(self) -> list[tuple[float, float]]:
        middle = self.half_width()
        xs = [f * self.length for f in (0.05, 0.25, 0.5, 0.75, 0.95)]
        return [(_nice(x, 5), _nice(middle + self.centre_line(x), 5)) for x in xs]

    def ctrl_lines(self) -> list[str]:
        h = _nice(self.normal_depth(), 4)
        grid = self.grid()
        lines = [
            f"// REEF3D input: a river reach for REEF3D::{self.solver}, made by LAGOON",
            f"// {self.discharge:g} m³/s, {h:g} m deep, {self.velocity():.3g} m/s",
            _line("A 10", [SOLVER_CODES[self.solver]], f"REEF3D::{self.solver}"),
            "// the flow",
            _line("B 60", [1], "a constant discharge in"),
            _line("W 10", [self.discharge], "discharge [m³/s]"),
            _line("F 60", [h], "water level to start with [m]: at the outflow"),
            _line("F 62", [h], "water level at the outflow [m]: normal depth"),
            _line("B 50", [self.roughness], "bed roughness ks [m]"),
        ]
        # the river's own fall to start with: levels in strips across it
        strips = max(min(math.ceil(self.slope * self.length / (0.1 * h)), 40), 1)
        step, far = self.length / strips, _nice(grid.domain[3] + grid.dx, 4)
        for i in range(strips):
            level = self.slope * (self.length - (i + 0.5) * step) + h
            x0 = -grid.dx if i == 0 else i * step
            x1 = self.length + grid.dx if i == strips - 1 else (i + 1) * step
            lines.append(
                _line("F 72", [_nice(x0, 6), _nice(x1, 6), -grid.dx, far, _nice(level, 5)],
                      "water level to start with from x to x")
            )  # fmt: skip
        lines.append(_line("I 11", [1], "start with potential flow along the river"))
        if self.solver == "SFLOW":
            lines += [
                _line("A 220", [0], "hydrostatic pressure"),
                _line("A 218", [1], "bed friction (Manning, from the roughness)"),
                _line("A 260", [1], "turbulence: k-ε"),
            ]
        else:
            lines += [
                _line("A 520", [0], "hydrostatic pressure"),
                _line("A 519", [1], "friction of the bed"),
                _line("A 560", [1], "turbulence: k-ε"),
            ]
        lines.append(_line("W 22", [-G], "gravity [m/s²]"))
        lines += _time_lines(self) + _output_lines(self) + _gauge_lines(self.gauges())
        return [*lines, "// the run", _line("M 10", [self.processes], "processes")]


# ======================================================================== a dam break
@dataclass
class DamBreak(Scenario):
    """A column of water let go in a closed tank."""

    solver: str = "CFD"
    #: height and length of the column of water [m]
    column: float = 0.3
    column_length: float = 0.15
    #: length of the tank [m]
    length: float = 0.6
    #: 0: a 2D slice; else the tank's width [m]
    width: float = 0.0
    #: water in the rest of the tank [m]
    tailwater: float = 0.0
    #: side of a square block standing in the water's way (needs a width); 0: none [m]
    block: float = 0.0
    #: cells over the column's height; 0: as many as usual
    resolution: float = 0.0

    key: ClassVar[str] = "dam_break"
    title: ClassVar[str] = "Dam break"
    description: ClassVar[str] = (
        "A column of water let go in a closed tank: the front along the floor, the run-up at "
        "the wall, the impact on a block. The quickest first run."
    )
    solvers: ClassVar[tuple[str, ...]] = ("SFLOW", "NHFLOW", "CFD")

    CELLS: ClassVar[dict[str, int]] = {"CFD": 40, "NHFLOW": 30, "SFLOW": 30}

    def uses(self, name: str) -> bool:
        return self.width > 0 if name == "block" else super().uses(name)

    def speed(self) -> float:
        front = 2.0 * math.sqrt(G * self.column)
        if self.solver == "CFD":
            return front + math.sqrt(G * self.grid().cube)
        return front

    def end_time(self) -> float:
        if self.duration > 0:
            return self.duration
        # there and back three times at √(g h/2)
        return _nice(6.0 * self.length / math.sqrt(0.5 * G * self.column), 2)

    def output_interval(self) -> tuple[float, float]:
        time = math.sqrt(self.column / G)
        return _nice(time / 8.0), _nice(time / 16.0)

    def grid(self) -> Grid:
        dx = _nice(self.column / (self.resolution or self.CELLS[self.solver]))
        nx = max(round(self.length / dx), 1)
        ny = max(round(self.width / dx), 1)
        width = ny * dx if self.width > 0 else dx
        height = 2.0 * self.column
        if self.solver == "CFD":
            nz = max(round(height / dx), 1)
            return Grid((0.0, _nice(nx * dx, 6), 0.0, _nice(width, 6), 0.0, _nice(nz * dx, 6)),
                        (nx, ny, nz), cube=dx)  # fmt: skip
        layers = 1 if self.solver == "SFLOW" else 5
        return Grid((0.0, self.length, 0.0, _nice(width, 6), 0.0, height), (nx, ny, layers))

    def courant(self) -> float:
        # CFD: the splash at the wall ran away now and then at 0.25 (REEF3D December 2026);
        # 0.1 is that of REEF3D's tutorial
        return 0.1 if self.solver == "CFD" else super().courant()

    def time_step(self) -> float:
        return self.courant() * self.grid().dx / max(self.speed(), 1e-9)

    def own_facts(self) -> list[tuple[str, str]]:
        front = 2.0 * math.sqrt(G * self.column)
        gap = self.length - self.column_length
        facts = [
            ("Front of the water", f"about {front:.3g} m/s at most (2 √(g h))"),
            ("Reaches the wall after", f"about {gap / (0.75 * front):.3g} s"),
            ("Water", f"{self.column * self.column_length:.3g} m² in the slice"),
            ("Cells over the column", f"{self.column / self.grid().dx:.0f}"),
        ]
        if self.block > 0 and self.width > 0:
            x0, x1, y0, y1 = self.block_box()
            facts.append(("Block", f"x {x0:g} to {x1:g} m, y {y0:g} to {y1:g} m"))
        facts.append(("Time step", f"about {self.time_step():.3g} s"))
        return facts

    def own_findings(self) -> list[tuple[str, str]]:
        if min(self.column, self.column_length, self.length) <= 0:
            return [("error", "the column of water and the tank must be above 0")]
        if self.column_length >= self.length:
            return [("error", "the column of water fills the tank: a longer tank")]
        if self.tailwater >= self.column:
            return [("error", "the water in the rest of the tank is as high as the column")]
        found = []
        if self.solver != "CFD":
            found.append(
                (
                    "note",
                    f"{self.solver} has one water level at each place: the wave along the floor, "
                    "not the splash at the wall (CFD)",
                )
            )
        if self.block > 0 and self.width > 0:
            x0, _x1, y0, _y1 = self.block_box()
            if x0 <= self.column_length or y0 <= 0:
                found.append(("error", "the block does not fit between the water and the wall"))
            elif self.block / self.grid().dx < 4:
                found.append(("warning", "fewer than 4 cells across the block"))
        if self.column / self.grid().dx < 15:
            found.append(("warning", "fewer than 15 cells over the column of water"))
        return found

    def block_box(self) -> tuple[float, float, float, float]:
        x = self.column_length + 0.6 * (self.length - self.column_length)
        y = 0.5 * self.width
        half = 0.5 * self.block
        return tuple(_nice(v, 5) for v in (x - half, x + half, y - half, y + half))  # type: ignore

    def control_lines(self) -> list[str]:
        grid = self.grid()
        side = 21 if self.width > 0 else 3
        words = "wall" if self.width > 0 else "symmetry plane (a wall without friction)"
        lines = [
            f"// DIVEMesh input: a dam break for REEF3D::{self.solver}, made by LAGOON",
            "// x along the tank (the water stands at x = 0), y across, z up from the floor",
            _line("B 10", grid.domain, "the domain [m]: x, y, z start and end"),
            _line("B 1", [grid.cube], "cell size [m]: cubes")
            if grid.cube
            else _line("B 2", grid.cells, "cells along x and y, layers in z"),
            "// the sides of the domain",
            _line("C 11", [21], "x start: wall"),
            _line("C 12", [side], f"y end: {words}"),
            _line("C 13", [side], f"y start: {words}"),
            _line("C 14", [21], "x end: wall"),
            _line("C 15", [21], "z start: the floor, a wall"),
            _line("C 16", [3], "z end: the top, open (symmetry plane)"),
        ]
        if self.block > 0 and self.width > 0:
            top = _nice(grid.domain[5] + grid.dx, 4)
            lines += [
                "// the block",
                _line("S 10", [*self.block_box(), _nice(-grid.dx), top], "a box [m]"),
            ]
        return lines + _run_control(self.processes)

    def ctrl_lines(self) -> list[str]:
        grid = self.grid()
        far = _nice(grid.domain[3] + grid.dx, 4)
        lines = [
            f"// REEF3D input: a dam break for REEF3D::{self.solver}, made by LAGOON",
            f"// {self.column:g} m of water over {self.column_length:g} m",
            _line("A 10", [SOLVER_CODES[self.solver]], f"REEF3D::{self.solver}"),
            "// the water",
            _line("F 60", [self.tailwater], "water level in the tank [m]"),
            _line(
                "F 72",
                [-grid.dx, self.column_length, -grid.dx, far, self.column],
                "the column of water: x, y from, to, level [m]",
            ),
            _line("W 22", [-G], "gravity [m/s²]"),
        ]
        # (not I 12 2: the first step finds the same pressure without it, and before 24 December
        # 2026 REEF3D ran away there with a block)
        lines += _time_lines(self) + _output_lines(self)
        y = 0.5 * grid.domain[3] if self.block <= 0 or self.width <= 0 else 0.15 * grid.domain[3]
        rest = self.length - self.column_length
        points = [(0.5 * self.column_length, y)]
        points += [(self.column_length + f * rest, y) for f in (0.33, 0.67)]
        points.append((self.length - 1.5 * grid.dx, y))
        lines += _gauge_lines(points)
        if self.block > 0 and self.width > 0 and self.solver == "CFD":
            x0, x1, y0, y1 = self.block_box()
            e = 2.0 * grid.dx
            box = [_nice(v, 5) for v in (x0 - e, x1 + e, y0 - e, y1 + e)]
            lines.append(_line("P 81", [*box, 0.0, grid.domain[5]], "the force on the block"))
        return [*lines, "// the run", _line("M 10", [self.processes], "processes")]
