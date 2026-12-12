# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Boats moored in their berths as a REEF3D::CORAL model (no Qt): a harbour or
marina in the waves of a REEF3D case (the Schilksee boats, ``mk_boats_case.py``).

:class:`Boats` in CORAL's frame (the case's x, y; z = 0 at the still water):

- hull types (:class:`HullType`): each one's hydrodynamic database (CORAL's panel
  solver made it from the hull, ``.db``; placed at each berth, turned by its
  heading), length, beam, mass, centre of mass (along the hull and its height)
  and inertia, a quadratic damping of one mode (roll: the bilge keels' and the
  hull's viscous roll damping);
- the boats (:class:`Boat`): their hull type, where (x, y) and heading;
- the ropes (:class:`Rope`): from a point on the boat (along, across, height in
  the boat's axes) to a point on the ground (a pile's, or a pontoon's cleat that
  floats on the water); EA, slack, damping and breaking load as for all ropes;
- the excitation from the waves sampled at each boat (``excitation fluid``), or
  CORAL's own waves.

:func:`from_berths` makes one from the Schilksee tables (hulls.csv, berths.csv).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import numpy as np

from lagoonviz.core.coral.base import Finding, Model, register, where
from lagoonviz.core.coral.monopile import Waves, wave_lines


@dataclass
class HullType:
    name: str = "hull"
    #: CORAL's hydrodynamic database of the hull (its frame: the hull's)
    db: str = ""
    L: float = 10.0
    B: float = 3.4
    mass: float = 9422.0
    #: the centre of mass along the hull (from the database's origin) and its height
    cx: float = 0.0
    cz: float = 0.0
    Ixx: float = 11271.0
    Iyy: float = 58886.0
    Izz: float = 63691.0
    #: quadratic damping of one mode (1 surge .. 6 yaw; 0: none)
    drag_mode: int = 4
    drag: float = 2.0e4


@dataclass
class Boat:
    name: str = "b1"
    hull: str = "hull"
    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0


@dataclass
class Rope:
    boat: str = "b1"
    #: on the boat: along, across (to port), height above the still water (m)
    lx: float = 0.0
    ly: float = 0.0
    lz: float = 0.9
    #: on the ground (x, y, height above the still water)
    gx: float = 0.0
    gy: float = 0.0
    gz: float = 0.5
    #: a pontoon's cleat: rides on the water
    floating: bool = False


@register("Moored boats")
@dataclass
class Boats(Model):
    kind: ClassVar[str] = "boats"
    name: str = "boats"
    x: float = 0.0
    y: float = 0.0
    swl: float | None = None
    water_depth: float = 4.0
    rho: float = 1025.0
    hulls: list[HullType] = field(default_factory=list)
    boats: list[Boat] = field(default_factory=list)
    ropes: list[Rope] = field(default_factory=list)
    #: the ropes: stiffness EA (N), slack (m), damping (ratio of critical with the
    #: boat's mass), breaking load (N; 0: none)
    EA: float = 2.0e5
    slack: float = 0.3
    zeta: float = 0.02
    break_load: float = 0.0
    memory: float = 20.0
    #: the excitation's kernels up to this frequency (rad/s; the grid's waves)
    kernel_wmax: float = 2.5
    #: the statistics from this time (s)
    stats_from: float = 200.0
    waves: Waves = field(default_factory=Waves)
    dt: float = 0.05
    end: float = 1500.0
    output_dt: float = 0.5
    source: str = ""

    @classmethod
    def example(cls) -> Boats:
        """One 10 m yacht at a pontoon: bow lines to the pontoon's cleats (they
        float), stern lines to two piles; its database is to be given (the panel
        solver's .db of the hull)."""
        hull = HullType()
        boat = Boat("b1", "hull", 0.0, 0.0, 90.0)
        ropes = [
            Rope("b1", 5.0, 1.5, 0.9, -1.2, 7.5, 0.5, True),
            Rope("b1", 5.0, -1.5, 0.9, 1.2, 7.5, 0.5, True),
            Rope("b1", -5.0, 1.5, 0.9, -2.5, -7.0, 1.0, False),
            Rope("b1", -5.0, -1.5, 0.9, 2.5, -7.0, 1.0, False),
        ]
        return cls(
            hulls=[hull], boats=[boat], ropes=ropes, source="example: a 10 m yacht at a pontoon"
        )

    # -------------------------------------------------------------- helpers
    def hull_of(self, boat: Boat) -> HullType | None:
        return next((h for h in self.hulls if h.name == boat.hull), None)

    def boat_named(self, name: str) -> Boat | None:
        return next((b for b in self.boats if b.name == name), None)

    @staticmethod
    def place(boat: Boat, lx: float, ly: float) -> tuple[float, float]:
        c, s = math.cos(math.radians(boat.heading)), math.sin(math.radians(boat.heading))
        return (boat.x + c * lx - s * ly, boat.y + s * lx + c * ly)

    def files(self) -> list[str]:
        return [h.db for h in self.hulls if h.db]

    def relocate(self, moved: dict[str, str]) -> Boats:
        model = self.copy()
        for h in model.hulls:
            h.db = moved.get(h.db, h.db)
        return model

    def masses(self) -> dict[str, float]:
        found = {}
        for b in self.boats:
            h = self.hull_of(b)
            found[b.name] = h.mass if h else 0.0
        return {"boats": sum(found.values()), "ropes": float(len(self.ropes))}

    # ----------------------------------------------------------------- check
    def check(self) -> list[Finding]:
        found: list[Finding] = []

        def add(level, where_, message):
            found.append(Finding(level, where_, message))

        names = [b.name for b in self.boats]
        if not self.boats:
            add("warning", "boats", "No boats")
        if len(set(names)) != len(names):
            add("error", "boats", "Two boats have the same name")
        for h in self.hulls:
            if not h.db:
                add("error", "hulls", f"Hull {h.name}: its hydrodynamic database is missing")
            elif Path(h.db).is_absolute() and not Path(h.db).is_file():
                add("error", "hulls", f"Hull {h.name}: {h.db} is not there")
        for b in self.boats:
            if self.hull_of(b) is None:
                add("error", "boats", f"Boat {b.name}: no hull type {b.hull!r}")
        for k, r in enumerate(self.ropes):
            if self.boat_named(r.boat) is None:
                add("error", "ropes", f"Rope {k + 1}: no boat {r.boat!r}")
        if self.EA <= 0:
            add("error", "ropes", "The ropes need their stiffness EA")
        return found

    # ------------------------------------------------------------ coral.txt
    def text(
        self,
        f1: float | None = None,
        extra: list[str] | None = None,
        standalone: bool = False,
        files: str = "",
    ) -> str:
        lines = [
            "# REEF3D::CORAL model of boats moored in their berths, made by LAGOON's CORAL "
            "builder;",
            self.mark_line(),
            "# Changes made here by hand are lost when the builder saves the model again.",
        ]
        if self.source:
            lines.append(f"# from {self.source}")
        brk = f" break_tension {self.break_load:g}" if self.break_load > 0 else ""
        lines += [
            f"# ropes: EA {self.EA / 1e3:g} kN, slack {self.slack:g} m, "
            + (f"break at {self.break_load / 1e3:g} kN" if brk else "no break"),
            f"rho {self.rho:g}",
            "gravity 0 0 -9.81",
            f"waves depth {self.water_depth:g}",
            f"time dt {self.dt:g} end {self.end:g}",
            f"output dt {self.output_dt:g} file {self.name}.dat only b*_x b*_y b*_z b*_roll "
            "b*_pitch b*_yaw *_tension *_broken",
            f"statistics {self.name}_stats.txt from {self.stats_from:g} only b*_x b*_y b*_z "
            "b*_roll "
            "b*_pitch b*_yaw *_tension *_broken *_float_z",
        ]
        fluid = self.waves.kind == "reef3d" and not standalone
        for b in self.boats:
            h = self.hull_of(b)
            if h is None:
                continue
            cg = self.place(b, h.cx, 0.0)
            lines.append(
                f"body {b.name} mass {h.mass:g} cog {cg[0]:.4f} {cg[1]:.4f} {h.cz:g} inertia "
                f"{h.Ixx:g} {h.Iyy:g} {h.Izz:g} rpy 0 0 {b.heading:.4f}"
            )
            hydro = (
                f"hydro h{b.name} file {where(files, h.db)} at {b.x:.4f} {b.y:.4f} 0 "
                f"rotz {b.heading:.4f} bodies {b.name} memory {self.memory:g} 0.05"
            )
            if h.drag_mode and h.drag:
                hydro += f" drag {h.drag_mode} {h.drag:g}"
            if fluid:
                hydro += f" excitation fluid kernel_wmax {self.kernel_wmax:g}"
            lines.append(hydro)
        count: dict[str, int] = {}
        for r in self.ropes:
            b = self.boat_named(r.boat)
            h = self.hull_of(b) if b else None
            if b is None or h is None:
                continue
            count[b.name] = count.get(b.name, 0) + 1
            ax, ay = self.place(b, r.lx, r.ly)
            length = math.dist((ax, ay, r.lz), (r.gx, r.gy, r.gz)) + self.slack
            k = self.EA / length
            c = 2 * self.zeta * math.sqrt(k * h.mass)
            lines.append(
                f"spring {b.name}_r{count[b.name]} a {b.name} {ax:.4f} {ay:.4f} {r.lz:g} b ground "
                f"{r.gx:.4f} {r.gy:.4f} {r.gz:g} k {k:.1f} c {c:.1f} L0 {length:.4f} tension_only"
                + brk
                + (" float" if r.floating else "")
            )
        lines += [w for w in wave_lines(self, standalone) if not w.startswith("waves depth")]
        lines += extra or []
        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------- drawing
    def outline(self, rings: int = 0) -> np.ndarray:
        oz = self.still_water
        segs: list = []
        for b in self.boats:
            h = self.hull_of(b)
            if h is None:
                continue
            L, B = h.L, h.B
            outline = [
                (L / 2, 0),
                (0.25 * L, B / 2),
                (-L / 2, B / 2),
                (-L / 2, -B / 2),
                (0.25 * L, -B / 2),
            ]
            p = [self.place(b, *q) for q in outline]
            for i in range(len(p)):
                a, c = p[i], p[(i + 1) % len(p)]
                segs.append(((a[0], a[1], oz + 0.9), (c[0], c[1], oz + 0.9)))
        for r in self.ropes:
            b = self.boat_named(r.boat)
            if b is None:
                continue
            ax, ay = self.place(b, r.lx, r.ly)
            segs.append(((ax, ay, oz + r.lz), (r.gx, r.gy, oz + r.gz)))
        return np.asarray(segs, float).reshape(-1, 2, 3)


def from_berths(folder: str | Path, model: Boats | None = None) -> tuple[Boats, list[str]]:
    """Boats from the Schilksee tables of a folder: hulls.csv (id, L, B, file.stl,
    ..., mass, cx, ..., cz, Ixx, Iyy, Izz) and berths.csv (boat, hull, x, y, ...,
    heading, ..., bow, the pontoon's two cleats and the two piles), the hull
    databases <file>.db next to them."""
    folder = Path(folder).expanduser()
    if folder.is_file():
        folder = folder.parent
    hulls_csv, berths_csv = folder / "hulls.csv", folder / "berths.csv"
    if not hulls_csv.is_file() or not berths_csv.is_file():
        raise ValueError(f"{folder} has no hulls.csv and berths.csv")
    model = (model or Boats()).copy()
    notes = []
    types: dict[int, HullType] = {}
    for line in hulls_csv.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        h = line.strip().split(",")
        stem = h[3][:-4] if h[3].lower().endswith(".stl") else h[3]
        db = folder / f"{stem}.db"
        types[int(h[0])] = HullType(
            stem,
            str(db) if db.is_file() else "",
            float(h[1]),
            float(h[2]),
            float(h[5]),
            float(h[6]),
            float(h[9]),
            float(h[10]),
            float(h[11]),
            float(h[12]),
        )
        if not db.is_file():
            notes.append(f"{stem}.db not found: give the hull's database")
    model.hulls = list(types.values())
    model.boats, model.ropes = [], []
    for line in berths_csv.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        b = line.strip().split(",")
        i, h = int(b[0]), types[int(b[1])]
        boat = Boat(f"b{i}", h.name, float(b[2]), float(b[3]), float(b[5]))
        model.boats.append(boat)
        bow = 1 if int(b[7]) == 1 else -1
        ends = [
            ((float(b[8]), float(b[9])), 0.5, bow, True),
            ((float(b[10]), float(b[11])), 0.5, bow, True),
            ((float(b[12]), float(b[13])), 1.0, -bow, False),
            ((float(b[14]), float(b[15])), 1.0, -bow, False),
        ]
        for r, (g, zg, e, floating) in enumerate(ends):
            # the deck's corner on the side of this end's partner across
            corners = [(e * h.L / 2, q * 0.45 * h.B) for q in (1, -1)]
            other = ends[r ^ 1][0]
            spots = [Boats.place(boat, *c) for c in corners]
            d = [math.dist(s, g) for s in spots]
            d2 = [math.dist(s, other) for s in spots]
            pick = corners[0] if d[0] + d2[1] <= d[1] + d2[0] else corners[1]
            model.ropes.append(Rope(boat.name, pick[0], pick[1], 0.9, g[0], g[1], zg, floating))
    model.source = f"berths: {berths_csv}"
    notes.insert(
        0, f"{len(model.boats)} boats of {len(model.hulls)} hull types, {len(model.ropes)} ropes"
    )
    return model, notes
