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

import math
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from lagoonviz.core.coral.base import (
    FILES_FOLDER,
    MARK,
    VERSION,
    Finding,
    Model,
    is_absolute,
    register,
    where,
)

__all__ = ["FILES_FOLDER", "MARK", "VERSION", "Finding", "Monopile", "Rna", "Rotor", "Station"]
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
ROTOR_MODES = {
    "parked": "parked: the RNA as one rigid body",
    "idling": "idling: blades feathered (90°), no generator torque",
    "operating": "operating: the controller's torque and pitch, in the wind",
}
WAVES = {
    "reef3d": "from the REEF3D case (Z 40 1)",
    "regular": "CORAL's own: regular waves",
    "jonswap": "CORAL's own: JONSWAP sea",
    "none": "none (still water)",
}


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
class Rotor:
    """The rotor and the nacelle of an RNA modelled as such (idling or operating):
    the nacelle (with the yaw bearing) as a rigid body, the rotor's hub turning on
    it, its blades from AeroDyn's blade file and polars (the aerodynamics) and
    ElastoDyn's blade file (the mass), the controller. Lengths as ElastoDyn's: the
    apex ``overhang`` along the shaft from the yaw axis (negative: upwind), the shaft
    ``shaft_height`` above the tower's top at the yaw axis, ``tilt`` the shaft's
    (ElastoDyn's ShftTilt, negative: the nose up), ``precone`` (negative: the tips
    upwind). Files relative to the case folder, or where an import found them
    (absolute; the session copies them into the case's ``coral_files``)."""

    mode: str = "parked"
    nacelle_mass: float = 0.0
    nacelle_dx: float = 0.0
    nacelle_dz: float = 0.0
    #: about the nacelle's centre of mass (kg m2, the same about every axis)
    nacelle_I: float = 0.0
    overhang: float = 0.0
    shaft_height: float = 0.0
    tilt: float = 0.0
    precone: float = 0.0
    hub_cm: float = 0.0
    R_hub: float = 0.0
    R_tip: float = 0.0
    blades: int = 3
    hub_mass: float = 0.0
    #: about the shaft (kg m2)
    hub_inertia: float = 0.0
    #: one blade: mass (kg), first and second moment about the apex (kg m, kg m2)
    blade_mass: float = 0.0
    blade_first: float = 0.0
    blade_second: float = 0.0
    #: the generator's inertia on the high-speed shaft (kg m2), the gearbox ratio
    gen_inertia: float = 0.0
    gearbox: float = 1.0
    blade: str = ""
    airfoils: list[str] = field(default_factory=list)
    structure: str = ""
    #: flexible blades: beam elements per blade (0: rigid)
    blade_elements: int = 0
    #: the generator's efficiency (electrical over mechanical power)
    efficiency: float = 1.0
    #: the controller: rated electrical power (W), rated rotor speed (rpm), the
    #: torque law's K (N m s2; 0: tuned) and the pitch loop's gains (0: tuned)
    P_rated: float = 0.0
    rpm_rated: float = 0.0
    K: float = 0.0
    KP: float = 0.0
    KI: float = 0.0
    #: the pitch at which the gains are halved (rad; 0: tuned, 1000: no schedule)
    theta_K: float = 0.0
    #: a floater's compensation in the pitch loop (the platform's pitch velocity)
    floating: bool = False
    #: the wind at the hub (m/s), its shear exponent
    wind: float = 0.0
    shear: float = 0.14
    #: the wind's drag on the tower: its drag coefficient (AeroDyn's TwrCd; 0: none)
    tower_cd: float = 1.0
    #: the blade element momentum's options, as AeroDyn's: the skewed wake (Skew_Mod), its
    #: correction times the tip and hub loss (BEM_Mod 2; False: BEM_Mod 1), the drag in the
    #: induction (AIDrag, TIDrag), the tip and hub loss (TipLoss, HubLoss), the tangential
    #: induction (TanInd)
    skew: bool = True
    skew_loss: bool = True
    drag_induction: bool = True
    tip_loss: bool = True
    hub_loss: bool = True
    tangential: bool = True

    def bem_flags(self) -> str:
        """CORAL's rotor flags for the options switched off (" no_skew ..." or "")."""
        flags = [
            ("no_skew", not self.skew),
            ("skew_no_loss", self.skew and not self.skew_loss),
            ("no_drag_induction", not self.drag_induction),
            ("no_tip_loss", not self.tip_loss),
            ("no_hub_loss", not self.hub_loss),
            ("no_tangential", not self.tangential),
        ]
        return "".join(f" {name}" for name, off in flags if off)

    @property
    def modelled(self) -> bool:
        """The rotor's files are there (an import from OpenFAST)."""
        return bool(self.blade and self.airfoils and self.structure)

    def files(self) -> list[str]:
        return [f for f in (self.blade, *self.airfoils, self.structure) if f]

    def outside(self) -> list[str]:
        """The rotor's files not yet in the case (absolute paths)."""
        return [f for f in self.files() if is_absolute(f)]

    def relocate(self, moved: dict[str, str]) -> None:
        self.blade = moved.get(self.blade, self.blade)
        self.structure = moved.get(self.structure, self.structure)
        self.airfoils = [moved.get(a, a) for a in self.airfoils]

    @property
    def axis(self) -> tuple[float, float]:
        """The shaft's direction downwind (x, z)."""
        t = math.radians(self.tilt)
        return (math.cos(t), math.sin(t))

    @property
    def apex(self) -> tuple[float, float]:
        """The rotor's apex (x, z) from the tower's top."""
        ax, az = self.axis
        return (self.overhang * ax, self.shaft_height + self.overhang * az)

    def lumped(self) -> Rna:
        """The nacelle, the hub and the blades as one rigid body."""
        ax, az = self.axis
        apex = self.apex
        parts = [(self.nacelle_mass, self.nacelle_dx, self.nacelle_dz, *(self.nacelle_I,) * 3)]
        if self.hub_mass > 0:
            J = self.hub_inertia
            hx, hz = apex[0] + self.hub_cm * ax, apex[1] + self.hub_cm * az
            parts.append((self.hub_mass, hx, hz, J, J / 2, J / 2))
        if self.blade_mass > 0:
            shift = self.blade_first / self.blade_mass * math.sin(math.radians(self.precone))
            J = self.blades * self.blade_second
            bx, bz = apex[0] + shift * ax, apex[1] + shift * az
            parts.append((self.blades * self.blade_mass, bx, bz, J, J / 2, J / 2))
        mass = sum(p[0] for p in parts)
        if mass <= 0:
            return Rna()
        cx = sum(p[0] * p[1] for p in parts) / mass
        cz = sum(p[0] * p[2] for p in parts) / mass
        Ixx = sum(p[3] + p[0] * (p[2] - cz) ** 2 for p in parts)
        Iyy = sum(p[4] + p[0] * ((p[1] - cx) ** 2 + (p[2] - cz) ** 2) for p in parts)
        Izz = sum(p[5] + p[0] * (p[1] - cx) ** 2 for p in parts)
        return Rna(mass, cx, cz, Ixx, Iyy, Izz)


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
    #: the buoyancy as the water's pressure on the pile's wall (CORAL's wall_pressure,
    #: patches 0231 and 0233): the pile stands in the soil, so the water does not lift
    #: it, and the water inside stands on the soil plug (as HydroDyn); off: CORAL's
    #: rho g A per metre upwards, which lifts the pile by its steel's volume (by its
    #: whole volume when not flooded)
    wall_pressure: bool = True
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


class Turbine(Model):
    """Mixed into the turbines (monopile, floating, jacket): the RNA as one body or
    as its parts with the rotor, and the rotor's files."""

    # ------------------------------------------------------------------ files
    def files(self) -> list[str]:
        return self.rotor.files()

    def relocate(self, moved: dict[str, str]):
        model = self.copy()
        model.rotor.relocate(moved)
        return model

    def rna_lumped(self) -> Rna:
        """The RNA as one rigid body: from the rotor's parts when it has them (an
        import from OpenFAST), else as given."""
        r = self.rotor
        if r.nacelle_mass > 0 and (r.blade_mass > 0 or r.hub_mass > 0):
            return r.lumped()
        return self.rna

    @property
    def spinning(self) -> bool:
        """The rotor is modelled as such (idling or operating), not lumped."""
        return self.rotor.mode in ("idling", "operating") and self.rotor.modelled

    @property
    def tower_top(self) -> float:
        return max(s.z for s in self.tower) if self.tower else 0.0


@register("Wind turbine on a monopile")
@dataclass
class Monopile(Turbine):
    kind: ClassVar[str] = "monopile"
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
    rotor: Rotor = field(default_factory=Rotor)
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

    def fit_depth(self, depth: float) -> list[str]:
        self.water_depth = depth
        if self.pile and self.pile[0].z > self.seabed:
            z = self.pile[0].z
            self.pile[0].z = self.seabed
            return [f"the pile extended from z = {z:g} m down to the seabed"]
        return []

    # --------------------------------------------------------------- geometry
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
        found["RNA"] = self.rna_lumped().mass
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
        if self.rna_lumped().mass <= 0:
            add("warning", "rna", "The RNA has no mass: the tower top is free")
        found += rotor_findings(self)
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
        self,
        f1: float | None = None,
        extra: list[str] | None = None,
        standalone: bool = False,
        files: str = "",
    ) -> str:
        """The coral.txt of the model. ``f1``: the first frequency for the damping
        (default: the estimate of :mod:`.estimate`); ``extra``: lines at the end;
        ``standalone``: without the coupling to REEF3D and with the RNA as one body
        (CORAL on its own, in still water: the check of :mod:`.run`); ``files``: the
        folder the rotor's files are relative to (default: coral.txt's)."""
        if f1 is None:
            from lagoonviz.core.coral.estimate import estimate

            f1 = estimate(self).frequencies[0] if not _errors(self) else 0.0
        n = self.name
        beta = self.beta(f1)
        lines = [
            "# REEF3D::CORAL model of a wind turbine on a monopile, made by LAGOON's CORAL "
            "builder;",
            self.mark_line(),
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
        top = self.tower_top
        spinning = self.spinning and not standalone
        if spinning:
            rna = f"{n}_nac"
            r = self.rotor
            inertia = max(r.nacelle_I, 1.0)
            lines.append(
                f"body {rna} mass {r.nacelle_mass:g} cog {r.nacelle_dx:g} 0 "
                f"{top + r.nacelle_dz:g} inertia {inertia:g} {inertia:g} {inertia:g}"
            )
        else:
            rna = f"{n}_rna"
            r = self.rna_lumped()
            if r.mass > 0:
                lines.append(
                    f"body {rna} mass {r.mass:g} cog {r.dx:g} 0 {top + r.dz:g} inertia "
                    f"{max(r.Ixx, 1.0):g} {max(r.Iyy, 1.0):g} {max(r.Izz, 1.0):g}"
                )
        has_rna = spinning or self.rna_lumped().mass > 0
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
            if i == len(segments) - 1 and has_rna:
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
            wall = f" wall_pressure seabed {self.seabed:g}" if L.wall_pressure else ""
            lines.append(
                f"morison {name}_w member {name} Cd {L.Cd:g} Ca {L.Ca:g} n {max(1, L.strips)}"
                f"{flooded}{wall} model {L.model}"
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
        # the rotor and its controller, the wind
        if spinning:
            lines += self._rotor_lines(rna, files)
            lines += tower_drag_lines(self, lines)
        # the waves
        lines += wave_lines(self, standalone)
        lines += extra or []
        return "\n".join(lines) + "\n"

    def _rotor_lines(self, nacelle: str, files: str) -> list[str]:
        return rotor_lines(self.rotor, self.name, nacelle, files, self.tower_stations())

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
        lumped = self.rna_lumped()
        if self.rotor.R_tip > 0 and self.tower:
            r = self.rotor
            ax, az = r.axis
            hx, hz = r.apex
            hub = np.array([ox + hx, oy, oz + self.tower_top + hz])
            normal = np.array([ax, 0.0, az])
            up = np.cross(normal, [0.0, 1.0, 0.0])
            side = np.array([0.0, 1.0, 0.0])
            for k in range(max(r.blades, 1)):
                a = 2 * np.pi * k / max(r.blades, 1)
                direction = np.cos(a) * up + np.sin(a) * side
                segs.append((hub + r.R_hub * direction, hub + r.R_tip * direction))
        if lumped.mass > 0 and self.tower:
            top = self.tower_top
            size = max(self.tower_stations()[-1].D, 2.0)
            cx, cz = ox + lumped.dx, oz + top + lumped.dz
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


def rotor_findings(model) -> list[Finding]:
    """What is wrong with a turbine's rotor (idling or operating)."""
    found: list[Finding] = []

    def add(level, where, message):
        found.append(Finding(level, where, message))

    r = model.rotor
    if r.mode not in ROTOR_MODES:
        add("error", "rotor", f"Unknown rotor mode {r.mode!r}")
    elif r.mode != "parked":
        if not r.modelled:
            add(
                "error",
                "rotor",
                "An idling or operating rotor needs its blades and polars: import the "
                "turbine's OpenFAST files",
            )
        if r.mode == "operating" and (r.P_rated <= 0 or r.rpm_rated <= 0):
            add("error", "rotor", "The controller needs the rated power and rotor speed")
        if r.mode == "operating" and r.wind <= 0:
            add("warning", "rotor", "An operating rotor without wind slows down")
        if r.modelled and r.outside():
            add("note", "rotor", f"The rotor's files go into the case's {FILES_FOLDER}/")
    return found


# ---------------------------------------------------- shared by the turbines
def rotor_lines(
    r: Rotor, n: str, nacelle: str, files: str, tower: list[Station], tower_body: str = ""
) -> list[str]:
    """The rotor on the nacelle, its controller and the wind (idling or operating);
    ``tower``: its stations (the tower's shadow), ``tower_body``: what the tower
    stands on when it moves (a floater)."""
    top = tower[-1].z
    ax, az = r.axis
    hx, hz = r.apex
    D_base, D_top = tower[0].D or 1.0, tower[-1].D or 1.0
    rot = f"{n}_rot"
    lines = [
        f"rotor {rot} hub {hx:.6g} 0 {top + hz:.6g} axis {ax:.6f} 0 {az:.6f} "
        f"precone {r.precone:g} blades {r.blades} tower 0 0 {tower[0].z:g} 0 0 {top:g} "
        f"{D_base:g} {D_top:g}"
        + (f" tower_body {tower_body}" if tower_body else "")
        + f" R_hub {r.R_hub:g} blade {where(files, r.blade)} \\",
        f"   airfoils {len(r.airfoils)} " + " ".join(where(files, a) for a in r.airfoils) + " \\",
        f"   structure {where(files, r.structure)} hub_mass {r.hub_mass:g} "
        f"hub_inertia {max(r.hub_inertia, 1.0):g} nacelle {nacelle} "
        f"gen_inertia {r.gen_inertia:g}"
        + (f" gearbox {r.gearbox:g}" if r.gearbox != 1 else "")
        + (f" efficiency {r.efficiency:g}" if r.efficiency != 1 else "")
        + (f" blade_elements {r.blade_elements}" if r.blade_elements > 0 else "")
        + r.bem_flags()
        + " \\",
    ]
    if r.mode == "idling":
        lines.append("   rpm 0.5 pitch 90 generator none")
    else:
        lines.append(f"   rpm {r.rpm_rated:g}")
        gains = "".join(
            f" {key} {value:g}"
            for key, value in (("K", r.K), ("KP", r.KP), ("KI", r.KI), ("theta_K", r.theta_K))
            if value
        )
        lines.append(
            f"controller {n}_ctl rotor {rot} tune P_electrical {r.P_rated:g} "
            f"rpm_rated {r.rpm_rated:g}{gains}" + (" floating" if r.floating else "")
        )
    if r.wind > 0:
        lines.append(f"wind steady U {r.wind:g} shear {r.shear:g} z_ref {top + hz:.6g}")
    return lines


def tower_drag_lines(model, lines: list[str]) -> list[str]:
    """The wind's drag on the tower (CORAL's ``wind_drag``, as AeroDyn's TwrAero): on its
    members (``<name>_tower<i>`` in ``lines``), the diameter from its stations and the
    rotor's ``tower_cd``; none without wind, without a drag coefficient or diameters."""
    r = model.rotor
    stations = [s for s in sorted(model.tower, key=lambda s: s.z) if s.D > 0]
    prefix = f"member {model.name}_tower"
    members = [line.split()[1] for line in lines if line.startswith(prefix)]
    if r.wind <= 0 or r.tower_cd <= 0 or not members or not stations:
        return []
    table = " ".join(f"{s.z:.6g} {s.D:.6g} {r.tower_cd:g}" for s in stations)
    return [
        f"wind_drag {model.name}_twrdrag "
        + " ".join(f"member {m}" for m in members)
        + f" table {len(stations)} {table}"
    ]


def rna_body(model, top: float, standalone: bool) -> tuple[str, list[str], bool]:
    """The body on the tower's top: the nacelle of a spinning rotor, else the RNA as
    one body. Returns its name, its line, and whether the rotor spins."""
    n = model.name
    spinning = model.spinning and not standalone
    if spinning:
        r = model.rotor
        inertia = max(r.nacelle_I, 1.0)
        return (
            f"{n}_nac",
            [
                f"body {n}_nac mass {r.nacelle_mass:g} cog {r.nacelle_dx:g} 0 "
                f"{top + r.nacelle_dz:g} inertia {inertia:g} {inertia:g} {inertia:g}"
            ],
            True,
        )
    r = model.rna_lumped()
    if r.mass <= 0:
        return "", [], False
    return (
        f"{n}_rna",
        [
            f"body {n}_rna mass {r.mass:g} cog {r.dx:g} 0 {top + r.dz:g} inertia "
            f"{max(r.Ixx, 1.0):g} {max(r.Iyy, 1.0):g} {max(r.Izz, 1.0):g}"
        ],
        False,
    )


def wave_lines(model, standalone: bool) -> list[str]:
    """The waves: REEF3D's (fluid_kinematics, fluid_coupling at the model's place) or
    CORAL's own; none standalone (CORAL's check, in still water)."""
    w = model.waves
    if standalone:
        return ["# standalone: in still water, without the coupling to REEF3D"]
    if w.kind == "reef3d":
        return [
            "fluid_kinematics order 2",
            f"fluid_coupling origin {model.x:g} {model.y:g} {model.still_water:g}",
        ]
    if w.kind == "regular":
        return [
            f"waves regular H {w.H:g} T {w.T:g} direction {w.direction:g}",
            f"waves depth {model.water_depth:g}",
            "waves ramp 10",
        ]
    if w.kind == "jonswap":
        return [
            f"waves jonswap Hs {w.H:g} Tp {w.T:g} gamma {w.gamma:g} seed {w.seed} "
            f"direction {w.direction:g}",
            f"waves depth {model.water_depth:g}",
            "waves ramp 10",
        ]
    return []


def section_line(steel: Steel, outfitting: float, name: str, s: Station) -> str:
    """A tower's section: a steel tube, or ElastoDyn's table (an equivalent thin
    tube's radius of gyration: EI/m = E R^2/(2 rho))."""
    if s.tabled:
        R = math.sqrt(2 * steel.rho * s.EI / (steel.E * s.m))
        D = s.D if s.D > 0 else 2 * R
        return (
            f"section {name} EA {steel.E * s.m / steel.rho:.6e} EIy {s.EI:.6e} EIz {s.EI:.6e} "
            f"GJ {s.EI / 1.3:.6e} m {s.m:.6e} rIx {R:.4f} rIy {R / math.sqrt(2):.4f} "
            f"rIz {R / math.sqrt(2):.4f} D {D:.4f}"
        )
    rho = steel.rho * outfitting
    return f"section {name} tube D {s.D:g} t {s.t:.6g} E {steel.E:g} G {steel.G:g} rho {rho:g}"


def tower_lines(model, base_body: str, top_body: str, beta: float) -> tuple[list[str], str]:
    """A tower on a body (a floater, a jacket's transition piece): its sections and
    members from its stations, the first on ``base_body``, the last carrying
    ``top_body``. Returns the lines and the first member's name."""
    n = model.name
    stations = _refine(_snap(sorted(model.tower, key=lambda s: s.z)), model.element)
    lines = []
    for k, s in enumerate(stations):
        lines.append(section_line(model.steel, model.outfitting, f"{n}_ts{k}", s))
    pieces = [
        (k, a, b)
        for k, (a, b) in enumerate(zip(stations, stations[1:], strict=False))
        if b.z - a.z > STEP
    ]
    first = ""
    for i, (k, a, b) in enumerate(pieces):
        name = f"{n}_tower{i}"
        first = first or name
        ne = max(1, math.ceil((b.z - a.z) / max(model.element, 0.1) - 1e-9))
        same = section_line(model.steel, 1, "x", a) == section_line(model.steel, 1, "x", b)
        ends = (f" end1 {base_body}" if i == 0 and base_body else "") + (
            f" end2 {top_body}" if i == len(pieces) - 1 and top_body else ""
        )
        lines.append(
            f"member {name} p1 0 0 {a.z:.6g} p2 0 0 {b.z:.6g} n {ne} section {n}_ts{k}"
            + ("" if same else f" section2 {n}_ts{k + 1}")
            + f" orient 1 0 0{ends} beta {beta:.6g}"
        )
    return lines, first


def rna_outline(model, ox: float, oy: float, top: float) -> list:
    """The RNA as a box and the blades as lines, in the case's coordinates (``top``:
    the tower's top there)."""
    segs = []
    lumped = model.rna_lumped()
    tower = sorted(model.tower, key=lambda s: s.z)
    if model.rotor.R_tip > 0 and tower:
        r = model.rotor
        ax, az = r.axis
        hx, hz = r.apex
        hub = np.array([ox + hx, oy, top + hz])
        up = np.cross(np.array([ax, 0.0, az]), [0.0, 1.0, 0.0])
        side = np.array([0.0, 1.0, 0.0])
        for k in range(max(r.blades, 1)):
            a = 2 * np.pi * k / max(r.blades, 1)
            direction = np.cos(a) * up + np.sin(a) * side
            segs.append((hub + r.R_hub * direction, hub + r.R_tip * direction))
    if lumped.mass > 0 and tower:
        size = max(tower[-1].D, 2.0)
        segs += box_edges(
            (ox + lumped.dx - size, ox + lumped.dx + size),
            (oy - size / 2, oy + size / 2),
            (top + lumped.dz - size / 2, top + lumped.dz + size / 2),
        )
    return segs


def box_edges(xs, ys, zs) -> list:
    c = [(x, y, z) for z in zs for y in ys for x in xs]
    pairs = (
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
    )
    return [(c[i], c[j]) for i, j in pairs]


def ring(centre, D: float, normal=(0.0, 0.0, 1.0), n: int = 12) -> list:
    """A circle of diameter D about ``centre`` across ``normal``, as segments."""
    normal = np.asarray(normal, float)
    normal /= np.linalg.norm(normal)
    helper = np.array([1.0, 0, 0]) if abs(normal[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(normal, helper)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    a = np.linspace(0, 2 * np.pi, n + 1)
    p = np.asarray(centre, float) + D / 2 * (np.outer(np.cos(a), u) + np.outer(np.sin(a), v))
    return list(zip(p[:-1], p[1:], strict=True))


def tube(p1, p2, D: float, n: int = 12) -> list:
    """A tube from p1 to p2: rings at its ends and four lines along."""
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    axis = p2 - p1
    if np.linalg.norm(axis) == 0:
        return []
    segs = ring(p1, D, axis, n) + ring(p2, D, axis, n)
    first = ring(p1, D, axis, 4)
    for a, _b in first:
        segs.append((a, a + axis))
    return segs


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
