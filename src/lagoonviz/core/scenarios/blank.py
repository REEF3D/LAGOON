# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A case to build on: a tank of still water, nothing else in it (no Qt)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

from lagoonviz.core.scenarios.base import (
    SOLVER_CODES,
    G,
    Grid,
    Scenario,
    _gauge_lines,
    _line,
    _nice,
    _output_lines,
    _run_control,
    _time_lines,
)


@dataclass
class EmptyTank(Scenario):
    """Still water between walls: the domain, the grid and the water level of a case; waves,
    flow, structures and bodies are added in the set-up."""

    solver: str = "NHFLOW"
    #: length and width of the domain [m]; width 0: a 2D slice
    length: float = 10.0
    width: float = 0.0
    depth: float = 0.5
    #: CFD: the air above the water [m]; 0: as high as the water is deep
    air: float = 0.0
    #: cell size [m]; 0: worked out from the depth
    cell: float = 0.0
    layers: int = 10

    key: ClassVar[str] = "empty_tank"
    title: ClassVar[str] = "Empty case"
    description: ClassVar[str] = (
        "Still water in a tank, to build your own case on. It runs as it is; add waves, a flow, "
        "a bed, structures or bodies in the Guided tab."
    )
    solvers: ClassVar[tuple[str, ...]] = ("SFLOW", "FNPF", "NHFLOW", "CFD")

    #: cells over the water depth, along x and y
    CELLS: ClassVar[dict[str, int]] = {"CFD": 20, "NHFLOW": 10, "FNPF": 10, "SFLOW": 5}

    def uses(self, name: str) -> bool:
        return self.solver == "CFD" if name == "air" else super().uses(name)

    def cell_size(self) -> float:
        return self.cell or _nice(self.depth / self.CELLS[self.solver])

    def grid(self) -> Grid:
        dx = self.cell_size()
        nx = max(round(self.length / dx), 1)
        ny = max(round(self.width / dx), 1)
        if self.solver == "CFD":
            nz = max(math.ceil((self.depth + (self.air or self.depth)) / dx - 1e-9), 1)
            ends = (_nice(n * dx, 8) for n in (nx, ny, nz))
            length, width, height = ends
            return Grid((0.0, length, 0.0, width, 0.0, height), (nx, ny, nz), cube=dx)
        width = self.width if self.width > 0 else _nice(self.length / nx, 6)
        layers = 1 if self.solver == "SFLOW" else max(self.layers, 1)
        return Grid((0.0, self.length, 0.0, width, 0.0, self.depth), (nx, ny, layers))

    def speed(self) -> float:
        waves = math.sqrt(G * self.depth)
        return waves + math.sqrt(G * self.cell_size()) if self.solver == "CFD" else waves

    def time_step(self) -> float:
        return self.courant() * self.grid().dx / max(self.speed(), 1e-9)

    def end_time(self) -> float:
        # a long wave there and back
        return self.duration or _nice(2.0 * self.length / math.sqrt(G * self.depth), 2)

    def output_interval(self) -> tuple[float, float]:
        return _nice(self.end_time() / 20.0), _nice(self.end_time() / 100.0)

    def own_facts(self) -> list[tuple[str, str]]:
        x0, x1, y0, y1, z0, z1 = self.grid().domain
        across = f", {y1 - y0:.4g} m wide" if self.width > 0 else ", a 2D slice"
        facts = [("Domain", f"{x1 - x0:.6g} m long{across}, {z1 - z0:.4g} m high")]
        if self.solver == "CFD":
            facts.append(("Cells over the depth", f"{self.depth / self.grid().dx:.0f}"))
        facts.append(("Time step", f"about {self.time_step():.3g} s"))
        return facts

    def own_findings(self) -> list[tuple[str, str]]:
        if min(self.length, self.depth) <= 0:
            return [("error", "the length and the water depth must be above 0")]
        if self.cell_size() > self.length or (0 < self.width < self.cell_size()):
            return [("error", "a cell is larger than the domain")]
        found = []
        if self.solver == "CFD" and self.depth / self.cell_size() < 4:
            found.append(("warning", "fewer than 4 cells over the water depth"))
        found.append(("note", "nothing moves yet: the next step is the Guided tab"))
        return found

    def control_lines(self) -> list[str]:
        grid = self.grid()
        side, words = (21, "wall") if self.width > 0 else (3, "symmetry plane (a 2D slice)")
        return [
            f"// DIVEMesh input: a tank of still water for REEF3D::{self.solver}, made by LAGOON",
            "// x along the tank, y across, z up from the bed",
            _line("B 10", grid.domain, "the domain [m]: x, y, z start and end"),
            _line("B 1", [grid.cube], "cell size [m]: cubes")
            if grid.cube
            else _line("B 2", grid.cells, "cells along x and y, layers in z"),
            *(
                [
                    _line("B 103", [5], "layers drawn together at a height (point focus)"),
                    _line("B 113", [2.5], "how strongly"),
                    _line("B 116", [self.depth], "at the still water level [m]"),
                ]
                if self.solver == "FNPF"
                else []
            ),
            "// the sides of the domain",
            _line("C 11", [21], "x start: wall"),
            _line("C 12", [side], f"y end: {words}"),
            _line("C 13", [side], f"y start: {words}"),
            _line("C 14", [21], "x end: wall"),
            _line("C 15", [21], "z start: the bed, a wall"),
            _line("C 16", [3], "z end: the top, open (symmetry plane)"),
            *_run_control(self.processes),
        ]

    def ctrl_lines(self) -> list[str]:
        grid = self.grid()
        middle = (0.5 * grid.domain[1], 0.5 * grid.domain[3])
        return [
            f"// REEF3D input: a tank of still water for REEF3D::{self.solver}, made by LAGOON",
            _line("A 10", [SOLVER_CODES[self.solver]], f"REEF3D::{self.solver}"),
            "// the water",
            _line("F 60", [self.depth], "still water level [m]"),
            _line("W 22", [-G], "gravity [m/s²]"),
            *(
                [_line("I 12", [1], "start with the hydrostatic pressure")]
                if self.solver == "CFD"
                else []
            ),
            *_time_lines(self),
            *_output_lines(self),
            *_gauge_lines([middle]),
            "// the run",
            _line("M 10", [self.processes], "processes"),
        ]


__all__ = ["EmptyTank"]
