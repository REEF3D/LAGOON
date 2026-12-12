# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A wave energy converter as a REEF3D::CORAL model (no Qt): a point absorber.

:class:`Wec` in CORAL's frame (z = 0 at the still water, the float's axis at
x = y = 0):

- the float, a vertical cylinder of diameter D and draft; its mass from its
  displacement less the tether's pretension (or given), its inertia;
- its hydrodynamics from CORAL's panel solver (the cylinder itself, no file) or a
  database (CORAL's file, WAMIT's files);
- its motion: heave only (a prismatic joint on the seabed) or free (six degrees of
  freedom, held by the tether);
- the power take-off in the joint (or along the tether): a damper c and a spring
  k, or tuned to a wave period (passive: the optimal damping; reactive: the
  spring cancels the float's stiffness and mass); a tension-only tether to the
  seabed with its pretension; quadratic drag in heave;
- the waves from the REEF3D case or CORAL's own.

The example is CORAL's validation 01: the 1:20 lab point absorber (D 0.3 m, draft
0.15 m, 1 m of fresh water, PTO 40 N s/m).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from lagoonviz.core.coral.base import Finding, Model, register
from lagoonviz.core.coral.floating import WAMIT_EXTENSIONS, hydro_source
from lagoonviz.core.coral.monopile import Waves, box_edges, ring, tube, wave_lines

MOTIONS = {"heave": "heave only (a prismatic joint)", "free": "free (six degrees of freedom)"}
TUNING = {
    "": "as given (c, k)",
    "passive": "passive, tuned to T",
    "reactive": "reactive, tuned to T",
}
HYDRO = {
    "panel": "CORAL's panel solver (the cylinder)",
    "file": "CORAL's database file",
    "wamit": "WAMIT files (.1, .3, .hst)",
}


@register("Wave energy converter (point absorber)")
@dataclass
class Wec(Model):
    kind: ClassVar[str] = "wec"
    name: str = "wec"
    x: float = 0.0
    y: float = 0.0
    swl: float | None = None
    water_depth: float = 1.0
    rho: float = 1000.0
    D: float = 0.3
    draft: float = 0.15
    #: the float's mass (kg; 0: its displacement less the pretension) and inertia
    mass: float = 0.0
    Ixx: float = 0.05
    Iyy: float = 0.05
    Izz: float = 0.04
    database: str = "panel"
    path: str = ""
    ulen: float = 1.0
    w_min: float = 1.0
    w_max: float = 12.0
    n_w: int = 30
    memory: float = 10.0
    motion: str = "heave"
    pto_c: float = 40.0
    pto_k: float = 0.0
    tuning: str = ""
    tune_T: float = 1.0
    #: the force limit (N; 0: none)
    F_max: float = 0.0
    tether_k: float = 150.0
    pretension: float = 15.0
    #: quadratic drag in heave (Cd on the waterplane)
    Cd: float = 0.0
    waves: Waves = field(default_factory=lambda: Waves("regular", 0.04, 1.0))
    dt: float = 0.005
    end: float = 60.0
    output_dt: float = 0.01
    source: str = ""

    @classmethod
    def example(cls) -> Wec:
        return cls(source="example: CORAL's validation 01 (1:20 lab point absorber)")

    # -------------------------------------------------------------- facts
    @property
    def volume(self) -> float:
        return math.pi / 4 * self.D**2 * self.draft

    @property
    def float_mass(self) -> float:
        if self.mass > 0:
            return self.mass
        return self.rho * self.volume - (self.pretension / 9.81 if self.tether_k > 0 else 0.0)

    def masses(self) -> dict[str, float]:
        return {"float": self.float_mass, "displacement": self.rho * self.volume}

    def files(self) -> list[str]:
        return [self.path] if self.path and self.database != "panel" else []

    def expand(self, name: str) -> list[str]:
        if self.database == "wamit":
            return [name + ext for ext in WAMIT_EXTENSIONS]
        return [name]

    def relocate(self, moved: dict[str, str]) -> Wec:
        model = self.copy()
        model.path = moved.get(model.path, model.path)
        return model

    def fit_depth(self, depth: float) -> list[str]:
        self.water_depth = depth
        return []

    def check(self) -> list[Finding]:
        found: list[Finding] = []

        def add(level, where, message):
            found.append(Finding(level, where, message))

        if self.D <= 0 or self.draft <= 0:
            add("error", "float", "The float needs its diameter and draft")
        if self.draft >= self.water_depth:
            add("error", "float", "The float's draft reaches the seabed")
        if self.float_mass <= 0:
            add("error", "float", "The pretension is larger than the float's buoyancy")
        if self.database != "panel" and not self.path:
            add("error", "hydro", "The float's database is missing")
        if self.motion == "free" and self.tether_k <= 0:
            add("warning", "tether", "A free float without a tether drifts away")
        if self.tuning and self.tune_T <= 0:
            add("error", "pto", "Tuning needs the wave period T")
        if self.tuning and self.database != "panel" and self.database != "file":
            add("note", "pto", "Tuned from a table of the database")
        return found

    # ------------------------------------------------------------ coral.txt
    def text(
        self,
        f1: float | None = None,
        extra: list[str] | None = None,
        standalone: bool = False,
        files: str = "",
    ) -> str:
        n = self.name
        body = f"{n}_float"
        zc = -self.draft / 2
        lines = [
            "# REEF3D::CORAL model of a point absorber, made by LAGOON's CORAL builder;",
            self.mark_line(),
            "# Changes made here by hand are lost when the builder saves the model again.",
        ]
        if self.source:
            lines.append(f"# from {self.source}")
        lines += [
            "gravity 0 0 -9.81",
            f"rho {self.rho:g}",
            f"waves depth {self.water_depth:g}",
            f"time dt {self.dt:g} end {self.end:g} rho_inf 0.8",
            f"output dt {self.output_dt:g} file {n}.dat",
            f"body {body} mass {self.float_mass:.10g} inertia {self.Ixx:g} {self.Iyy:g} "
            f"{self.Izz:g} "
            f"cog 0 0 {zc:g}",
        ]
        if self.database == "panel":
            source = (
                f"panel cylinder {self.D / 2:g} {self.draft:g} 32 8 6 frequencies {self.w_min:g} "
                f"{self.w_max:g} {self.n_w} headings 0 lid"
            )
        else:
            source = hydro_source(self, files)
        hydro = f"hydro {n}_h {source} bodies {body} memory {self.memory:g} 0.002"
        if self.waves.kind == "reef3d" and not standalone:
            hydro += " excitation fluid"
        lines.append(hydro)
        pto = f"{n}_pto"
        if self.motion == "heave":
            lines.append(f"joint {n}_heave prismatic ground {body} point 0 0 {zc:g} axis 0 0 1")
            where = f"joint {n}_heave"
        else:
            where = f"a ground 0 0 {-self.water_depth:g} b {body} 0 0 {-self.draft:g}"
        line = f"pto {pto} {where}"
        if self.tuning:
            line += f" tune {self.tuning} T {self.tune_T:g} hydro {n}_h mode 3"
        else:
            line += f" c {self.pto_c:g}" + (f" k {self.pto_k:g}" if self.pto_k else "")
        if self.F_max > 0:
            line += f" F_max {self.F_max:g}"
        lines.append(line)
        if self.tether_k > 0:
            lines.append(
                f"spring {n}_tether a ground 0 0 {-self.water_depth:g} "
                f"b {body} 0 0 {-self.draft:g} "
                f"k {self.tether_k:g} T0 {self.pretension:g} tension_only"
            )
        if self.Cd > 0:
            lines.append(
                f"drag {n}_drag body {body} Cd {self.Cd:g} area {math.pi / 4 * self.D**2:g} "
                "axis 0 0 1 "
                f"rho {self.rho:g}"
            )
        lines += [w for w in wave_lines(self, standalone) if not w.startswith("waves depth")]
        lines += extra or []
        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------- drawing
    def outline(self, rings: int = 16) -> np.ndarray:
        ox, oy, oz = self.x, self.y, self.still_water
        segs = tube((ox, oy, oz - self.draft), (ox, oy, oz + 0.3 * self.draft), self.D, rings)
        segs += ring((ox, oy, oz), self.D, n=rings)
        segs.append(((ox, oy, oz - self.water_depth), (ox, oy, oz - self.draft)))
        size = 0.15 * self.D
        segs += box_edges(
            (ox - size, ox + size),
            (oy - size, oy + size),
            (oz - self.water_depth, oz - self.water_depth + size),
        )
        return np.asarray(segs, float).reshape(-1, 2, 3)
