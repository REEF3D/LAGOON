# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A wind turbine on a monopile as a REEF3D::CORAL model (no Qt).

:class:`Monopile` holds what describes the structure, in CORAL's frame (z = 0 at
the still water, the seabed at z = -water depth, the pile's axis at x = y = 0,
x downwind):

- the pile and the tower as stations from the bottom up (:class:`Station`):
  height z, outer diameter D and wall thickness t of a steel tube, or, for a tower
  from ElastoDyn, its mass per length m and bending stiffness EI;
- the transition piece's mass at the top of the pile;
- the rotor-nacelle assembly (:class:`Rna`) as one rigid body (parked rotor);
- the foundation (:class:`Foundation`): clamped at the seabed, linear springs, or
  API p-y, t-z and Q-z curves of sand or clay along the embedded pile;
- the wave loads (:class:`Loads`): Morison's equation or a slender-body model for
  steep waves (Rainey, Kristiansen-Faltinsen), drag and added mass, the water
  inside the pile, slamming of breaking waves;
- the structural damping as a ratio of critical damping in the first mode;
- the waves: from the REEF3D case (Z 40 1; the pile stands at ``x``, ``y`` of the
  case) or CORAL's own (regular or JONSWAP), for a model run on its own.

``text()`` writes coral.txt; its second line keeps the description as JSON, so
``Monopile.from_text`` reads a file the builder wrote back::

    model = Monopile.example()
    model.water_depth = 34.0
    Path("coral.txt").write_text(model.text())
    for finding in model.check():
        print(finding.level, finding.message)
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields

import numpy as np

#: the header line that keeps the description (its JSON follows)
MARK = "# lagoon-coral-builder:"
VERSION = 1
#: stations closer than this (m) are a step of the section, not a piece of pile
#: (windIO and SubDyn give a step as two stations 1 mm apart)
STEP = 0.01
#: sea water density (kg/m3), gravity (m/s2)
RHO_WATER, GRAVITY = 1025.0, 9.81
#: the wave-load models of CORAL's morison command, with what they mean
LOAD_MODELS = {
    "morison": "Morison's equation (linear waves' kinematics at the strip)",
    "lagrangian": "Morison with the particle acceleration",
    "extended": "Morison with the particle acceleration and the axial divergence",
    "rainey": "Rainey's slender-body model, with the point force at the surface",
    "kf": "Kristiansen and Faltinsen's model, with the scattering force at z = 0",
}
SLAM_MODELS = {
    "": "none",
    "wo": "Wienke and Oumeraci",
    "goda": "Goda (von Karman)",
    "cw": "Campbell and Weynberg (DNV)",
}
FOUNDATIONS = {
    "clamped": "clamped at the seabed",
    "linear": "linear springs along the embedded pile",
    "sand": "sand: API p-y, t-z and Q-z curves",
    "clay": "clay: API p-y, t-z and Q-z curves",
}
WAVES = {
    "reef3d": "from the REEF3D case (Z 40 1)",
    "regular": "CORAL's own: regular waves",
    "jonswap": "CORAL's own: JONSWAP sea",
    "none": "none (still water)",
}


@dataclass
class Finding:
    level: str  # "error", "warning" or "note"
    where: str  # "pile", "tower", "rna", ...
    message: str


@dataclass
class Station:
    """A point of the pile or the tower: a steel tube (D, t) or, with m and EI, a
    table of the tower's mass per length (kg/m) and bending stiffness (N m2)."""

    z: float
    D: float
    t: float = 0.0
    m: float = 0.0
    EI: float = 0.0

    @property
    def tabled(self) -> bool:
        return self.m > 0 and self.EI > 0


@dataclass
class Steel:
    E: float = 2.1e11
    G: float = 8.08e10
    rho: float = 7850.0


@dataclass
class Rna:
    """The rotor-nacelle assembly as one rigid body: its mass, the centre of mass
    from the tower top (dx downwind, dz up) and its inertia about the centre of mass
    (x along the shaft, z up)."""

    mass: float = 0.0
    dx: float = 0.0
    dz: float = 0.0
    Ixx: float = 0.0
    Iyy: float = 0.0
    Izz: float = 0.0


@dataclass
class Foundation:
    kind: str = "clamped"
    #: linear: horizontal modulus (N/m2, the spring per metre of pile per metre of
    #: deflection), constant with depth; the same along the pile (t-z), kh D at the toe
    kh: float = 5.0e7
    #: sand: friction angle (deg), initial modulus (N/m3), submerged unit weight (N/m3)
    phi: float = 35.0
    k: float = 2.2e7
    gamma: float = 10000.0
    #: clay: undrained shear strength at the top and at the toe (Pa), eps50
    su: float = 50e3
    su_bottom: float = 150e3
    eps50: float = 0.01


@dataclass
class Loads:
    model: str = "morison"
    Cd: float = 1.0
    Ca: float = 1.0
    #: strips per beam element
    strips: int = 2
    #: the water inside the pile (below z = 0) moves with it
    flooded: bool = True
    #: a 2D REEF3D case (one cell across): the fluid's gradients in its plane
    plane: bool = False
    slam: str = ""
    #: the wave period of the slamming's celerity (s)
    slam_period: float = 10.0


@dataclass
class Waves:
    kind: str = "reef3d"
    #: regular: H, T; jonswap: Hs (H), Tp (T), gamma
    H: float = 2.0
    T: float = 10.0
    gamma: float = 3.3
    direction: float = 0.0
    seed: int = 1


@dataclass
class Monopile:
    name: str = "owt"
    #: the pile's axis in the REEF3D case (m), and the still water's height there
    #: (F 60; None: the water depth, a bed at z = 0)
    x: float = 0.0
    y: float = 0.0
    swl: float | None = None
    water_depth: float = 30.0
    pile: list[Station] = field(default_factory=list)
    tower: list[Station] = field(default_factory=list)
    steel: Steel = field(default_factory=Steel)
    #: multiplies the steel's density of the tower's tubes (flanges, platforms, bolts)
    outfitting: float = 1.0
    #: transition piece's mass (kg), at the top of the pile
    tp_mass: float = 0.0
    rna: Rna = field(default_factory=Rna)
    foundation: Foundation = field(default_factory=Foundation)
    loads: Loads = field(default_factory=Loads)
    waves: Waves = field(default_factory=Waves)
    #: structural damping (% of critical) in the first fore-aft mode
    damping: float = 1.0
    #: CORAL's time step and the end of the run (s)
    dt: float = 0.005
    end: float = 100.0
    output_dt: float = 0.05
    #: the beam elements' length at most (m)
    element: float = 2.0
    #: where the description came from ("OpenFAST: IEA-22-280-RWT_ElastoDyn.dat")
    source: str = ""

    # ------------------------------------------------------------------ examples
    @classmethod
    def example(cls) -> Monopile:
        """A 3.6 MW-class turbine on a 6 m pile in 23.5 m of water (CORAL's
        validation of ringing): tower 10 m to 88 m, 350 t RNA, first mode 0.29 Hz."""
        return cls(
            water_depth=23.5,
            pile=[Station(-23.5, 6.0, 0.06), Station(10.0, 6.0, 0.06)],
            tower=[Station(10.0, 6.0, 0.030), Station(88.0, 4.0, 0.020)],
            steel=Steel(2.1e11, 8.08e10, 7850.0),
            outfitting=8500.0 / 7850.0,
            rna=Rna(350000.0, 0.0, 0.0, 1.5e7, 3.0e7, 3.0e7),
            source="example: 3.6 MW-class turbine on a 6 m monopile",
        )

    # ------------------------------------------------------------- JSON and back
    def to_dict(self) -> dict:
        return {"version": VERSION, **asdict(self)}

    @classmethod
    def from_dict(cls, data: dict) -> Monopile:
        data = dict(data)
        data.pop("version", None)
        known = {f.name for f in fields(cls)}
        nested = {
            "steel": Steel,
            "rna": Rna,
            "foundation": Foundation,
            "loads": Loads,
            "waves": Waves,
        }
        values = {}
        for key, value in data.items():
            if key not in known:
                continue
            if key in ("pile", "tower"):
                value = [_make(Station, s) for s in value]
            elif key in nested:
                value = _make(nested[key], value)
            values[key] = value
        return cls(**values)

    @classmethod
    def from_text(cls, text: str) -> Monopile | None:
        """The description a coral.txt of the builder keeps (None: the file was not
        written by the builder)."""
        for line in text.splitlines()[:5]:
            if line.startswith(MARK):
                return cls.from_dict(json.loads(line[len(MARK) :]))
        return None

    def copy(self) -> Monopile:
        return Monopile.from_dict(self.to_dict())

    # --------------------------------------------------------------- geometry
    @property
    def still_water(self) -> float:
        """The still water's height in the REEF3D case (CORAL's z = 0 there)."""
        return self.water_depth if self.swl is None else self.swl

    @property
    def seabed(self) -> float:
        return -self.water_depth

    @property
    def pile_top(self) -> float:
        return self.pile[-1].z if self.pile else 0.0

    @property
    def tower_top(self) -> float:
        return self.tower[-1].z if self.tower else self.pile_top

    @property
    def embedded(self) -> float:
        """The length of pile below the seabed (0 when clamped there)."""
        if self.foundation.kind == "clamped" or not self.pile:
            return 0.0
        return max(0.0, self.seabed - self.pile[0].z)

    def pile_stations(self) -> list[Station]:
        """The pile's stations as CORAL gets them: clamped, from the seabed up (cut
        there); on soil, with a station at the seabed."""
        stations = sorted(self.pile, key=lambda s: s.z)
        if not stations:
            return []
        cut = self.seabed
        inside = _cut_below(stations, cut) if self.foundation.kind == "clamped" else stations
        if self.foundation.kind != "clamped":
            inside = _insert(inside, cut)
        return _refine(_snap(inside), self.element)

    def tower_stations(self) -> list[Station]:
        """The tower's stations as CORAL gets them (a tapered tube with a station at
        each element: CORAL interpolates a member's EI linearly between its two
        sections, which over a long taper is too stiff)."""
        return _refine(_snap(sorted(self.tower, key=lambda s: s.z)), self.element)

    def segments(self, parts=None) -> list[tuple[str, Station, Station]]:
        """The pieces between stations: ("pile" or "tower", bottom, top). ``parts``:
        the stations of the pile and the tower (default: ``pile_stations()``,
        ``tower_stations()``)."""
        found = []
        if parts is None:
            parts = (("pile", self.pile_stations()), ("tower", self.tower_stations()))
        for part, stations in parts:
            for a, b in zip(stations, stations[1:], strict=False):
                if b.z - a.z > STEP:
                    found.append((part, a, b))
        return found

    # ------------------------------------------------------------- properties
    def section(self, s: Station, part: str) -> dict:
        """Mass per length (kg/m), EI (N m2), EA (N), GJ, the inner diameter (m)."""
        if s.tabled:
            E, rho = self.steel.E, self.steel.rho
            return {
                "m": s.m,
                "EI": s.EI,
                "EA": E * s.m / rho,
                "GJ": s.EI / 1.3,  # a tube: GJ = 2 G I = EI G/(E/2) = EI/1.3 for steel
                "Di": 0.0,
            }
        D, t = s.D, min(s.t, s.D / 2)
        Di = D - 2 * t
        A = math.pi / 4 * (D**2 - Di**2)
        inertia = math.pi / 64 * (D**4 - Di**4)
        density = self.steel.rho * (self.outfitting if part == "tower" else 1.0)
        return {
            "m": density * A,
            "EI": self.steel.E * inertia,
            "EA": self.steel.E * A,
            "GJ": self.steel.G * 2 * inertia,
            "Di": Di,
        }

    def masses(self) -> dict[str, float]:
        """Masses (kg): the pile above and below the seabed, the tower, the
        transition piece, the RNA, the total."""
        found = {"pile": 0.0, "pile below the seabed": 0.0, "tower": 0.0}
        for part, a, b in self.segments():
            m = 0.5 * (self.section(a, part)["m"] + self.section(b, part)["m"]) * (b.z - a.z)
            if part == "pile" and b.z <= self.seabed + 1e-9:
                found["pile below the seabed"] += m
            else:
                found[part] += m
        found = {k: float(v) for k, v in found.items()}
        found["transition piece"] = self.tp_mass
        found["RNA"] = self.rna.mass
        found["total"] = sum(found.values())
        return found

    def beta(self, f1: float | None) -> float:
        """CORAL's stiffness-proportional damping (s) that gives the damping ratio
        in the first mode of frequency f1: zeta = pi f beta."""
        if not f1 or f1 <= 0:
            return 0.0
        return (self.damping / 100.0) / (math.pi * f1)

    # ------------------------------------------------------------------ checks
    def check(self) -> list[Finding]:
        found: list[Finding] = []

        def add(level, where, message):
            found.append(Finding(level, where, message))

        if self.water_depth <= 0:
            add("error", "water", "The water depth must be positive")
        if len(self.pile) < 2:
            add("error", "pile", "The pile needs two stations at least (bottom and top)")
        if len(self.tower) < 2:
            add("error", "tower", "The tower needs two stations at least (base and top)")
        for part, stations in (("pile", self.pile), ("tower", self.tower)):
            for k, s in enumerate(stations):
                if s.tabled:
                    continue
                if s.D <= 0:
                    add("error", part, f"Station {k + 1}: the diameter must be positive")
                elif s.t <= 0 or s.t >= s.D / 2:
                    add(
                        "error",
                        part,
                        f"Station {k + 1}: the wall must be thicker than 0 and thinner than D/2",
                    )
            zs = [s.z for s in stations]
            if any(b < a for a, b in zip(zs, zs[1:], strict=False)):
                add("error", part, "The stations must go up: none lower than the one before")
        if len(self.pile) >= 2 and len(self.tower) >= 2:
            if self.pile[0].z > self.seabed + 1e-6:
                add(
                    "error",
                    "pile",
                    f"The pile starts at z = {self.pile[0].z:g} m, above the seabed "
                    f"({self.seabed:g} m)",
                )
            if self.pile_top <= 0:
                add("error", "pile", "The pile's top must be above the still water (z = 0)")
            if abs(self.tower[0].z - self.pile_top) > 1e-3:
                add(
                    "error",
                    "tower",
                    f"The tower's base (z = {self.tower[0].z:g} m) must be at the pile's top "
                    f"({self.pile_top:g} m)",
                )
            if self.foundation.kind == "clamped" and self.pile[0].z < self.seabed - 1e-6:
                add(
                    "note",
                    "foundation",
                    f"Clamped at the seabed: the pile's {self.seabed - self.pile[0].z:.1f} m "
                    "below it are left out",
                )
            if self.foundation.kind != "clamped" and self.embedded <= 0:
                add(
                    "error",
                    "foundation",
                    "On soil the pile must reach below the seabed (its embedded length)",
                )
        if self.rna.mass <= 0:
            add("warning", "rna", "The RNA has no mass: the tower top is free")
        if self.loads.model not in LOAD_MODELS:
            add("error", "loads", f"Unknown wave-load model {self.loads.model!r}")
        if self.loads.slam and self.loads.slam not in SLAM_MODELS:
            add("error", "loads", f"Unknown slamming model {self.loads.slam!r}")
        if self.loads.slam and self.waves.kind == "reef3d":
            add(
                "note",
                "loads",
                "Slamming starts at REEF3D's breaking flag at the pile: FNPF's breaking "
                "(A 350) must be on",
            )
        if self.dt <= 0 or self.dt > 0.05:
            add(
                "warning",
                "time",
                f"CORAL's time step {self.dt:g} s is large; 0.005 s is usual for a turbine",
            )
        if not 0 <= self.damping <= 10:
            add(
                "warning",
                "damping",
                f"{self.damping:g} % damping is unusual for a steel tower (0.5 - 2 %)",
            )
        return found

    # -------------------------------------------------------------- coral.txt
    def text(
        self, f1: float | None = None, extra: list[str] | None = None, standalone: bool = False
    ) -> str:
        """The coral.txt of the model. ``f1``: the first frequency for the damping
        (default: the estimate of :mod:`.estimate`); ``extra``: lines at the end;
        ``standalone``: without the coupling to REEF3D (CORAL on its own, in still
        water: the check of :mod:`.run`)."""
        if f1 is None:
            from lagoonviz.core.coral.estimate import estimate

            f1 = estimate(self).frequencies[0] if not _errors(self) else 0.0
        n = self.name
        beta = self.beta(f1)
        lines = [
            "# REEF3D::CORAL model of a wind turbine on a monopile, made by LAGOON's CORAL "
            "builder;",
            MARK + " " + json.dumps(self.to_dict(), separators=(",", ":")),
            "# Changes made here by hand are lost when the builder saves the model again.",
        ]
        if self.source:
            lines.append(f"# from {self.source}")
        lines.append(
            f"# water depth {self.water_depth:g} m, pile top {self.pile_top:g} m, tower top "
            f"{self.tower_top:g} m, damping {self.damping:g} % at f1 {f1:.4g} Hz "
            f"(beta {beta:.4g} s)"
        )
        lines += [
            f"rho {RHO_WATER:g}",
            f"gravity 0 0 {-GRAVITY:g}",
            f"time dt {self.dt:g} end {self.end:g}",
            f"output dt {self.output_dt:g} file {n}.dat",
        ]
        # sections: one per station of each part
        sec_names = {}
        parts = (("pile", self.pile_stations()), ("tower", self.tower_stations()))
        for part, stations in parts:
            for k, s in enumerate(stations):
                name = f"{n}_{part[0]}s{k}"
                sec_names[(part, id(s))] = name
                lines.append(self._section_line(name, s, part))
        rna = f"{n}_rna"
        top = self.tower_top
        if self.rna.mass > 0:
            r = self.rna
            lines.append(
                f"body {rna} mass {r.mass:g} cog {r.dx:g} 0 {top + r.dz:g} inertia "
                f"{max(r.Ixx, 1.0):g} {max(r.Iyy, 1.0):g} {max(r.Izz, 1.0):g}"
            )
        # members: the pile from the bottom up, then the tower; the RNA on the tower's top
        segments = self.segments(parts)
        members = []
        for i, (part, a, b) in enumerate(segments):
            k = sum(1 for p, _, _ in segments[:i] if p == part)
            name = f"{n}_{part}{k}"
            ne = max(1, math.ceil((b.z - a.z) / max(self.element, 0.1) - 1e-9))
            ends = ""
            if i == 0 and self.foundation.kind == "clamped":
                ends += " end1 ground"
            if i == len(segments) - 1 and self.rna.mass > 0:
                ends += f" end2 {rna}"
            s1, s2 = sec_names[(part, id(a))], sec_names[(part, id(b))]
            second = (
                f" section2 {s2}"
                if self._section_line("x", a, part) != self._section_line("x", b, part)
                else ""
            )
            lines.append(
                f"member {name} p1 0 0 {a.z:.6g} p2 0 0 {b.z:.6g} n {ne} section {s1}{second} "
                f"orient 1 0 0{ends} beta {beta:.6g}"
            )
            members.append((name, part, a, b, ne))
        # the transition piece on the pile's top node
        pile_members = [m for m in members if m[1] == "pile"]
        if self.tp_mass > 0 and pile_members:
            last = pile_members[-1]
            lines.append(f"point_mass {last[0]}:{last[4]} mass {self.tp_mass:g}")
        # the soil
        if self.foundation.kind != "clamped":
            lines += self._soil_lines(pile_members)
        # wave loads on the pile above the seabed
        wet = [m for m in pile_members if m[3].z > self.seabed + 1e-6]
        L = self.loads  # in still water too: the added mass, the water inside, buoyancy
        for name, _part, a, _b, _ne in wet:
            flooded = ""
            if L.flooded and a.z < 0 and not a.tabled:
                flooded = f" flooded {a.D - 2 * a.t:.6g}"
            lines.append(
                f"morison {name}_w member {name} Cd {L.Cd:g} Ca {L.Ca:g} n {max(1, L.strips)}"
                f"{flooded} model {L.model}"
                + (" plane" if L.plane and self.waves.kind == "reef3d" and not standalone else "")
            )
        if L.slam and self.waves.kind != "none" and not standalone:
            for name, _part, _a, b, _ne in wet:
                if b.z > 0:
                    lines.append(
                        f"slam {name}_s member {name} model {L.slam} period {L.slam_period:g} n 8"
                    )
        # load sensors: at the seabed and the tower's base
        above = [m for m in pile_members if m[2].z >= self.seabed - 1e-6]
        if above:
            lines.append(f"beam_sensor {n}_mud element {above[0][0]}.e0")
        towers = [m for m in members if m[1] == "tower"]
        if towers:
            lines.append(f"beam_sensor {n}_twr element {towers[0][0]}.e0")
        # the waves
        w = self.waves
        if standalone:
            lines.append("# standalone: in still water, without the coupling to REEF3D")
        elif w.kind == "reef3d":
            lines += [
                "fluid_kinematics order 2",
                f"fluid_coupling origin {self.x:g} {self.y:g} {self.still_water:g}",
            ]
        elif w.kind == "regular":
            lines += [
                f"waves regular H {w.H:g} T {w.T:g} direction {w.direction:g}",
                f"waves depth {self.water_depth:g}",
                "waves ramp 10",
            ]
        elif w.kind == "jonswap":
            lines += [
                f"waves jonswap Hs {w.H:g} Tp {w.T:g} gamma {w.gamma:g} seed {w.seed} "
                f"direction {w.direction:g}",
                f"waves depth {self.water_depth:g}",
                "waves ramp 10",
            ]
        lines += extra or []
        return "\n".join(lines) + "\n"

    def _section_line(self, name: str, s: Station, part: str) -> str:
        st = self.steel
        if s.tabled:
            p = self.section(s, part)
            # the radius of gyration of an equivalent thin tube: EI/m = E R^2/(2 rho)
            R = math.sqrt(2 * st.rho * s.EI / (st.E * s.m))
            D = s.D if s.D > 0 else 2 * R
            return (
                f"section {name} EA {p['EA']:.6e} EIy {s.EI:.6e} EIz {s.EI:.6e} GJ {p['GJ']:.6e} "
                f"m {s.m:.6e} rIx {R:.4f} rIy {R / math.sqrt(2):.4f} rIz {R / math.sqrt(2):.4f} "
                f"D {D:.4f}"
            )
        rho = st.rho * (self.outfitting if part == "tower" else 1.0)
        return f"section {name} tube D {s.D:g} t {s.t:.6g} E {st.E:g} G {st.G:g} rho {rho:g}"

    def _soil_lines(self, pile_members) -> list[str]:
        f, n = self.foundation, self.name
        soil = f"{n}_soil"
        depth = self.embedded
        lines = [f"soil {soil} mudline {self.seabed:g}"]
        if f.kind == "linear":
            D = self.pile_stations()[0].D
            lines.append(
                f"soil_layer {soil} linear top 0 bottom {depth:g} kh {f.kh:g} kv {f.kh:g} "
                f"kq {f.kh * D:g}"
            )
        elif f.kind == "sand":
            lines.append(
                f"soil_layer {soil} sand top 0 bottom {depth:g} phi {f.phi:g} k {f.k:g} "
                f"gamma {f.gamma:g}"
            )
        else:
            lines.append(
                f"soil_layer {soil} clay top 0 bottom {depth:g} su {f.su:g} "
                f"su_bottom {f.su_bottom:g} "
                f"gamma {f.gamma:g} eps50 {f.eps50:g}"
            )
        for name, _part, a, _b, _ne in pile_members:
            if a.z < self.seabed - 1e-6:
                kinds = " linear" if f.kind == "linear" else ""
                lines.append(f"pile {name} soil {soil} D {a.D:g}{kinds}")
        return lines

    # ----------------------------------------------------------- the drawing
    def outline(self, rings: int = 12) -> np.ndarray:
        """Line segments (n, 2, 3) that draw the pile and the tower as tubes in the
        REEF3D case (rings at the stations, four lines along), and the RNA as a box."""
        segs = []
        ox, oy, oz = self.x, self.y, self.still_water

        def ring(z, D):
            a = np.linspace(0, 2 * np.pi, rings + 1)
            p = np.column_stack(
                [ox + D / 2 * np.cos(a), oy + D / 2 * np.sin(a), np.full(a.size, oz + z)]
            )
            return list(zip(p[:-1], p[1:], strict=True))

        for _part, stations in (
            ("pile", sorted(self.pile, key=lambda s: s.z)),
            ("tower", self.tower_stations()),
        ):
            for s in stations:
                D = s.D if s.D > 0 else 1.0
                segs += ring(s.z, D)
            for a, b in zip(stations, stations[1:], strict=False):
                for ang in (0, 0.5 * np.pi, np.pi, 1.5 * np.pi):
                    ca, sa = np.cos(ang), np.sin(ang)
                    Da, Db = (a.D or 1.0) / 2, (b.D or 1.0) / 2
                    segs.append(
                        (
                            (ox + Da * ca, oy + Da * sa, oz + a.z),
                            (ox + Db * ca, oy + Db * sa, oz + b.z),
                        )
                    )
        if self.rna.mass > 0 and self.tower:
            top = self.tower_top
            size = max(self.tower_stations()[-1].D, 2.0)
            cx, cz = ox + self.rna.dx, oz + top + self.rna.dz
            xs = (cx - size, cx + size)
            ys = (oy - size / 2, oy + size / 2)
            zs = (cz - size / 2, cz + size / 2)
            c = [(x, y, z) for z in zs for y in ys for x in xs]
            for i, j in (
                (0, 1),
                (2, 3),
                (4, 5),
                (6, 7),
                (0, 2),
                (1, 3),
                (4, 6),
                (5, 7),
                (0, 4),
                (1, 5),
                (2, 6),
                (3, 7),
            ):
                segs.append((c[i], c[j]))
        return np.asarray(segs, float).reshape(-1, 2, 3)


# ---------------------------------------------------------------------- helpers
def _make(kind, value):
    if isinstance(value, kind):
        return value
    known = {f.name for f in fields(kind)}
    return kind(**{k: v for k, v in dict(value).items() if k in known})


def _errors(model: Monopile) -> bool:
    return any(f.level == "error" for f in model.check())


def interpolate(a: Station, b: Station, z: float) -> Station:
    """The station at z between a and b (linear in D, t, m, EI)."""
    w = (z - a.z) / (b.z - a.z) if b.z != a.z else 0.0
    return Station(
        z,
        a.D + w * (b.D - a.D),
        a.t + w * (b.t - a.t),
        a.m + w * (b.m - a.m),
        a.EI + w * (b.EI - a.EI),
    )


def _cut_below(stations: list[Station], z: float) -> list[Station]:
    """The stations above z, with one at z."""
    if stations[0].z >= z - 1e-9:
        return stations
    kept = [s for s in stations if s.z > z + 1e-9]
    below = [s for s in stations if s.z <= z + 1e-9]
    if not kept:
        return below[-1:]
    return [interpolate(below[-1], kept[0], z), *kept]


def _snap(stations: list[Station]) -> list[Station]:
    """Copies of the stations, each closer than STEP to the one below moved onto it:
    a step of the section at one height, so the members meet."""
    out: list[Station] = []
    for s in stations:
        s = Station(s.z, s.D, s.t, s.m, s.EI)
        if out and s.z - out[-1].z <= STEP:
            s.z = out[-1].z
        out.append(s)
    return out


def _refine(stations: list[Station], element: float) -> list[Station]:
    """Stations every ``element`` metres along a tapered tube (D or t changing)."""
    out = stations[:1]
    for a, b in zip(stations, stations[1:], strict=False):
        if not (a.tabled or b.tabled) and (abs(a.D - b.D) > 1e-9 or abs(a.t - b.t) > 1e-9):
            n = max(1, math.ceil((b.z - a.z) / max(element, 0.1) - 1e-9))
            out += [interpolate(a, b, a.z + (b.z - a.z) * k / n) for k in range(1, n)]
        out.append(b)
    return out


def _insert(stations: list[Station], z: float) -> list[Station]:
    """The stations with one at z (when z lies between two of them)."""
    if any(abs(s.z - z) < 1e-6 for s in stations) or not (stations[0].z < z < stations[-1].z):
        return stations
    out = []
    for a, b in zip(stations, stations[1:], strict=False):
        out.append(a)
        if a.z < z < b.z:
            out.append(interpolate(a, b, z))
    out.append(stations[-1])
    return out
