# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A floating wind turbine as a REEF3D::CORAL model (no Qt).

:class:`Floating` in CORAL's frame (z = 0 at the still water, the platform's
reference point at x = y = 0, x downwind):

- the platform (:class:`Hull`): its mass, centre of mass and inertia, its
  hydrodynamic database (WAMIT's .1, .3, .hst, or CORAL's own), the displaced
  volume, quadratic drag (HydroDyn's AddBQuad diagonal) and linear damping;
- the mooring lines (:class:`Moorings`): one line type (chain or wire: diameter,
  mass per length, EA, drag and added mass), each line from its anchor to its
  fairlead with its unstretched length; quasi-static catenaries or dynamic lines;
- the tower on the platform (stations as the monopile's), the RNA as one body or
  its parts with the rotor (parked, idling, operating; :class:`~.monopile.Rotor`);
- the waves: from the REEF3D case (the excitation from the waves sampled at the
  platform, ``excitation fluid``) or CORAL's own.

``from_openfast`` (in :mod:`.importers`) fills it from ElastoDyn, HydroDyn,
SeaState and MoorDyn (the IEA 15 MW on the VolturnUS-S).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import numpy as np

from lagoonviz.core.coral.base import Finding, register, where
from lagoonviz.core.coral.monopile import (
    GRAVITY,
    RHO_WATER,
    Rna,
    Rotor,
    Station,
    Steel,
    Turbine,
    Waves,
    ring,
    rna_body,
    rna_outline,
    rotor_findings,
    rotor_lines,
    tower_drag_lines,
    tower_lines,
    tube,
    wave_lines,
)

HYDRO_KINDS = {
    "wamit": "WAMIT files (.1, .3, .hst)",
    "file": "CORAL's database file",
    "panel": "CORAL's panel solver (a mesh, or a cylinder)",
}
LINE_KINDS = {"quasi_static": "quasi-static catenaries", "dynamic": "dynamic lines (lumped mass)"}
WAMIT_EXTENSIONS = (".1", ".3", ".hst")


@dataclass
class Hull:
    mass: float = 0.0
    #: the centre of mass below the still water (z, m) and the inertia about it
    cog_z: float = 0.0
    Ixx: float = 0.0
    Iyy: float = 0.0
    Izz: float = 0.0
    database: str = "wamit"
    #: the WAMIT files' root (without .1), CORAL's database file, or the panel
    #: solver's mesh (.gdf, .stl, .dat; none: a vertical cylinder of panel_R, panel_draft)
    path: str = ""
    panel_R: float = 0.0
    panel_draft: float = 0.0
    #: the panel solver's frequencies (rad/s)
    w_min: float = 0.1
    w_max: float = 2.0
    n_w: int = 20
    ulen: float = 1.0
    volume: float = 0.0
    #: radiation memory (s)
    memory: float = 60.0
    #: quadratic drag (N/(m/s)^2, N m/(rad/s)^2) and linear damping of the six modes
    drag: list[float] = field(default_factory=lambda: [0.0] * 6)
    damping: list[float] = field(default_factory=lambda: [0.0] * 6)


@dataclass
class LineType:
    d: float = 0.333
    mass: float = 685.0
    EA: float = 3.27e9
    #: axial damping (N s; negative: the ratio of critical, MoorDyn's -zeta)
    BA: float = -1.0
    Cdn: float = 2.0
    Can: float = 0.82
    Cdt: float = 0.4
    Cat: float = 0.27


@dataclass
class Line:
    """A line from its anchor (on the seabed) to its fairlead on the platform."""

    ax: float = 0.0
    ay: float = 0.0
    az: float = 0.0
    fx: float = 0.0
    fy: float = 0.0
    fz: float = 0.0
    L: float = 0.0


@dataclass
class Moorings:
    kind: str = "quasi_static"
    nseg: int = 20
    type: LineType = field(default_factory=LineType)
    lines: list[Line] = field(default_factory=list)
    #: seabed stiffness and damping of dynamic lines (Pa/m, Pa s/m)
    kb: float = 3.0e6
    cb: float = 3.0e5


@register("Floating wind turbine")
@dataclass
class Floating(Turbine):
    kind: ClassVar[str] = "floating"
    name: str = "fowt"
    x: float = 0.0
    y: float = 0.0
    swl: float | None = None
    water_depth: float = 200.0
    hull: Hull = field(default_factory=Hull)
    moorings: Moorings = field(default_factory=Moorings)
    tower: list[Station] = field(default_factory=list)
    steel: Steel = field(default_factory=Steel)
    outfitting: float = 1.0
    rna: Rna = field(default_factory=Rna)
    rotor: Rotor = field(default_factory=Rotor)
    waves: Waves = field(default_factory=Waves)
    #: the tower's damping (%) at its first bending mode on the platform (f_tower, Hz)
    damping: float = 1.0
    f_tower: float = 0.5
    dt: float = 0.02
    end: float = 600.0
    output_dt: float = 0.1
    element: float = 6.5
    source: str = ""

    @classmethod
    def example(cls) -> Floating:
        """A spar of 120 m draft in 320 m of water (OC3-Hywind-like: a cylinder of
        4.7 m radius for CORAL's panel solver) with three catenaries and a 5 MW-class
        tower and RNA."""
        lines = []
        for a in (180.0, 60.0, -60.0):
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
            lines.append(Line(853.87 * c, 853.87 * s, -320.0, 5.2 * c, 5.2 * s, -70.0, 902.2))
        return cls(
            water_depth=320.0,
            hull=Hull(
                mass=7466330.0,
                cog_z=-89.9155,
                Ixx=4229230000.0,
                Iyy=4229230000.0,
                Izz=164230000.0,
                database="panel",
                panel_R=4.7,
                panel_draft=120.0,
                volume=math.pi * 4.7**2 * 120.0,
                damping=[100000.0, 100000.0, 130000.0, 0.0, 0.0, 13000000.0],
            ),
            moorings=Moorings("quasi_static", 20, LineType(0.09, 77.7066, 384243000.0), lines),
            tower=[Station(10.0, 6.5, 0.027), Station(87.6, 3.87, 0.019)],
            steel=Steel(2.1e11, 8.08e10, 8500.0),
            rna=Rna(350000.0, -0.4, 1.97, 4.4e7, 2.4e7, 2.4e7),
            source="example: a spar of 120 m draft (OC3-Hywind-like) from the panel solver",
        )

    # --------------------------------------------------------------- files
    def files(self) -> list[str]:
        return ([self.hull.path] if self.hull.path else []) + self.rotor.files()

    def check_time(self) -> float:
        """Seconds CORAL's check takes at least (the panel solver)."""
        return 30.0 if self.hull.database == "panel" else 5.0

    def expand(self, name: str) -> list[str]:
        if name == self.hull.path and self.hull.database == "wamit":
            return [name + ext for ext in WAMIT_EXTENSIONS]
        return [name]

    def relocate(self, moved: dict[str, str]) -> Floating:
        model = self.copy()
        model.hull.path = moved.get(model.hull.path, model.hull.path)
        model.rotor.relocate(moved)
        return model

    def fit_depth(self, depth: float) -> list[str]:
        """The anchors on the seabed follow it (their depth below the still water)."""
        notes = []
        moved = [ln for ln in self.moorings.lines if abs(ln.az + self.water_depth) < 1e-3]
        for ln in moved:
            ln.az = -depth
        if moved:
            notes.append(f"{len(moved)} anchors moved to the seabed at z = {-depth:g} m")
        self.water_depth = depth
        return notes

    # --------------------------------------------------------------- facts
    def masses(self) -> dict[str, float]:
        tower = 0.0
        stations = sorted(self.tower, key=lambda s: s.z)
        for a, b in zip(stations, stations[1:], strict=False):
            tower += 0.5 * (_mass(self, a) + _mass(self, b)) * (b.z - a.z)
        found = {
            "platform": self.hull.mass,
            "tower": tower,
            "RNA": self.rna_lumped().mass,
        }
        found["total"] = sum(found.values())
        found["buoyancy"] = RHO_WATER * self.hull.volume
        lines = self.moorings
        found["mooring lines"] = sum(ln.L for ln in lines.lines) * lines.type.mass
        return found

    def check(self) -> list[Finding]:
        found: list[Finding] = []

        def add(level, where_, message):
            found.append(Finding(level, where_, message))

        h = self.hull
        if h.mass <= 0:
            add("error", "platform", "The platform needs its mass")
        if not h.path and not (h.database == "panel" and h.panel_R > 0 and h.panel_draft > 0):
            add(
                "error",
                "platform",
                "The platform needs its hydrodynamics: import the turbine's OpenFAST files, or "
                "give the WAMIT root, CORAL's database or a mesh for the panel solver",
            )
        elif h.database == "wamit" and Path(h.path).is_absolute():
            missing = [p for p in self.expand(h.path) if not Path(p).is_file()]
            if missing:
                add("error", "platform", f"{len(missing)} of the WAMIT files are not there")
        if h.volume <= 0:
            add("warning", "platform", "No displaced volume: the buoyancy comes from the database")
        masses = self.masses()
        if h.volume > 0 and abs(masses["buoyancy"] - masses["total"]) > 0.15 * masses["buoyancy"]:
            add(
                "note",
                "platform",
                f"Buoyancy {masses['buoyancy'] / 1000:,.0f} t, mass "
                f"{masses['total'] / 1000:,.0f} t: "
                "the moorings take the difference",
            )
        if not self.moorings.lines:
            add("warning", "moorings", "No mooring lines: the platform drifts")
        for k, ln in enumerate(self.moorings.lines):
            span = math.dist((ln.ax, ln.ay, ln.az), (ln.fx, ln.fy, ln.fz))
            if ln.L <= 0:
                add("error", "moorings", f"Line {k + 1} needs its length")
            elif ln.L < span:
                add(
                    "error",
                    "moorings",
                    f"Line {k + 1} is shorter ({ln.L:g} m) than its span ({span:.1f} m)",
                )
            if ln.az < -self.water_depth - 1e-3:
                add("error", "moorings", f"Line {k + 1}'s anchor lies below the seabed")
        if len(self.tower) < 2:
            add("error", "tower", "The tower needs two stations at least")
        if self.rna_lumped().mass <= 0:
            add("warning", "rna", "The RNA has no mass")
        found += rotor_findings(self)
        if self.dt <= 0 or self.dt > 0.1:
            add("warning", "time", f"CORAL's time step {self.dt:g} s is large; 0.02 s is usual")
        return found

    # ----------------------------------------------------------- coral.txt
    def text(
        self,
        f1: float | None = None,
        extra: list[str] | None = None,
        standalone: bool = False,
        files: str = "",
    ) -> str:
        n = self.name
        h, m = self.hull, self.moorings
        ptfm = f"{n}_ptfm"
        beta = (self.damping / 100.0) / (math.pi * max(self.f_tower, 1e-3))
        lines = [
            "# REEF3D::CORAL model of a floating wind turbine, made by LAGOON's CORAL builder;",
            self.mark_line(),
            "# Changes made here by hand are lost when the builder saves the model again.",
        ]
        if self.source:
            lines.append(f"# from {self.source}")
        lines += [
            f"rho {RHO_WATER:g}",
            f"gravity 0 0 {-GRAVITY:g}",
            f"waves depth {self.water_depth:g}",
            f"time dt {self.dt:g} end {self.end:g}",
            f"output dt {self.output_dt:g} file {n}.dat",
            f"body {ptfm} mass {h.mass:g} cog 0 0 {h.cog_z:g} inertia {max(h.Ixx, 1):g} "
            f"{max(h.Iyy, 1):g} {max(h.Izz, 1):g}",
        ]
        source = hydro_source(h, files)
        if source:
            hydro = f"hydro {n}_h {source} bodies {ptfm} memory {h.memory:g} 0.05"
            if h.database == "panel":
                hydro += f" frequencies {h.w_min:g} {h.w_max:g} {h.n_w} headings 0 lid"
            if h.volume > 0:
                hydro += f" volume 1 {h.volume:g}"
            hydro += "".join(f" damping {i + 1} {b:g}" for i, b in enumerate(h.damping) if b)
            if self.waves.kind == "reef3d" and not standalone:
                hydro += " excitation fluid"
            lines.append(hydro)
        if any(h.drag):
            lines.append(
                f"drag {n}_q body {ptfm} point 0 0 0 Q " + " ".join(f"{q:g}" for q in h.drag)
            )
        t = m.type
        if m.lines:
            lines.append(
                f"line_type {n}_line d {t.d:g} mass {t.mass:g} EA {t.EA:g} BA {t.BA:g} "
                f"Cdn {t.Cdn:g} Can {t.Can:g} Cdt {t.Cdt:g} Cat {t.Cat:g} kb {m.kb:g} cb {m.cb:g}"
            )
        for k, ln in enumerate(m.lines):
            ends = f"a ground {ln.ax:g} {ln.ay:g} {ln.az:g} b {ptfm} {ln.fx:g} {ln.fy:g} {ln.fz:g}"
            if m.kind == "dynamic":
                lines.append(
                    f"mooring {n}_m{k + 1} dynamic {ends} type {n}_line L {ln.L:g} nseg {m.nseg}"
                )
            else:
                lines.append(
                    f"mooring {n}_m{k + 1} quasi_static {ends} L {ln.L:g} d {t.d:g} "
                    f"mass {t.mass:g} EA {t.EA:g}"
                )
        top = self.tower_top
        rna, body, spinning = rna_body(self, top, standalone)
        lines += body
        tower, first = tower_lines(self, ptfm, rna, beta)
        lines += tower
        if spinning:
            lines += rotor_lines(
                self.rotor, n, rna, files, sorted(self.tower, key=lambda s: s.z), tower_body=ptfm
            )
            lines += tower_drag_lines(self, lines)
        if first:
            lines.append(f"beam_sensor {n}_twr element {first}.e0")
        waves = wave_lines(self, standalone)
        lines += [w for w in waves if not w.startswith("waves depth")]
        lines += extra or []
        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------ drawing
    def outline(self, rings: int = 12) -> np.ndarray:
        ox, oy, oz = self.x, self.y, self.still_water
        segs: list = []
        lines = self.moorings.lines
        radius = max((math.hypot(ln.fx, ln.fy) for ln in lines), default=10.0)
        draft = min((ln.fz for ln in lines), default=-10.0)
        segs += ring((ox, oy, oz), 2 * radius, n=24)  # the platform's waterline
        segs += ring((ox, oy, oz + draft), 2 * radius, n=24)
        for ln in lines:
            segs.append(
                ((ox + ln.ax, oy + ln.ay, oz + ln.az), (ox + ln.fx, oy + ln.fy, oz + ln.fz))
            )
        tower = sorted(self.tower, key=lambda s: s.z)
        for a, b in zip(tower, tower[1:], strict=False):
            segs += tube(
                (ox, oy, oz + a.z), (ox, oy, oz + b.z), 0.5 * ((a.D or 1) + (b.D or 1)), rings
            )
        if tower:
            segs += rna_outline(self, ox, oy, oz + self.tower_top)
        return np.asarray(segs, float).reshape(-1, 2, 3)


def hydro_source(h, files: str) -> str:
    """The database part of a hydro line (of a hull-like: database, path, ulen,
    panel_R, panel_draft)."""
    if h.database == "wamit" and h.path:
        return f"wamit {where(files, h.path)} ulen {h.ulen:g}"
    if h.database == "file" and h.path:
        return f"file {where(files, h.path)}"
    if h.database == "panel":
        if h.path:
            return f"panel {where(files, h.path)}"
        if h.panel_R > 0 and h.panel_draft > 0:
            return f"panel cylinder {h.panel_R:g} {h.panel_draft:g} 32 12 8"
    return ""


def _mass(model, s: Station) -> float:
    if s.tabled:
        return s.m
    t = min(s.t, s.D / 2)
    return model.steel.rho * model.outfitting * math.pi / 4 * (s.D**2 - (s.D - 2 * t) ** 2)
