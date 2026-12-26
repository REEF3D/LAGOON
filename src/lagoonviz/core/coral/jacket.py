# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A wind turbine on a jacket as a REEF3D::CORAL model (no Qt).

:class:`Jacket` in CORAL's frame (z = 0 at the still water, the seabed at
z = -water depth, the jacket's axis at x = y = 0):

- the legs (three or four, more) leaning in from their footprint on the seabed
  (``base_radius``) to their top (``top_radius``), clamped at the seabed, tubes of
  D and t; the bays between ``levels`` (heights from the seabed up to the legs'
  top) with X braces on every face (the two diagonals share their middle node);
- the transition piece as a rigid body on the legs' tops, the tower on it, the RNA
  as one body or with its rotor (:class:`~.monopile.Rotor`);
- Morison's loads on all members (Cd, Ca, buoyancy); the jacket as frame members or
  as one Craig-Bampton superelement (``superelement`` modes > 0: a fraction of the
  bodies, validation 04: the same first frequencies within 0.25 %; its joints'
  forces with CORAL's static correction of the modes left out, patch 0173: 10 modes
  within 10 % of the full frame's damage, as frame members of the same mesh);
- the joints' fatigue: member sensors at both ends of every brace, their section
  forces in CORAL's output; :func:`~.fatigue.jacket_fatigue` turns a run into the
  hot-spot stresses, rainflow cycles and damage of every joint;
- the waves from the REEF3D case or CORAL's own;
- or the jacket given member by member (``frame``: an import of OpenFAST's SubDyn
  and HydroDyn files, :func:`~.importers.from_openfast`): any tubes between joints,
  clamped at the reaction joints, the interface joints on the transition piece, the
  marine growth and the water in filled members as mass of the sections, Morison's
  coefficients per member; the joints' sensors at every brace end on a chord (a
  thicker member going through the node).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from lagoonviz.core.coral.base import Finding, register
from lagoonviz.core.coral.efthymiou import gap as joint_gap
from lagoonviz.core.coral.fatigue import SN_CURVES, Scf
from lagoonviz.core.coral.monopile import (
    GRAVITY,
    RHO_WATER,
    Rna,
    Rotor,
    Station,
    Steel,
    Turbine,
    Waves,
    rna_body,
    rna_outline,
    rotor_findings,
    rotor_lines,
    tower_drag_lines,
    tower_lines,
    tube,
    wave_lines,
)


@dataclass
class JacketLoads:
    Cd: float = 1.0
    Ca: float = 1.0
    strips: int = 2
    plane: bool = False
    #: HydroDyn's conventions (an import from OpenFAST sets them): the waves' dynamic
    #: pressure on the members' end faces (CORAL's ``end_pressure``, HydroDyn's AxCp), the
    #: loads only up to the still water level (``wet_to_swl``, SeaState's WaveStMod 0), no
    #: buoyancy on members that reach into the soil (``no_buoyancy``; HydroDyn's grouted
    #: pile stubs)
    end_pressure: bool = False
    wet_to_swl: bool = False
    soil_buoyancy: bool = True


@dataclass
class Member:
    """A member of a jacket given member by member (``Jacket.frame``): a circular
    tube from p1 to p2 (CORAL's frame, z = 0 at the still water), its ends on the
    ground (clamped, "ground"), on the transition piece ("tp") or on the nodes it
    shares with other members (""); the marine growth on it (thickness m, density
    kg/m³), whether water fills it (the water's mass in the section, below the
    still water), Morison's coefficients (None: the jacket's)."""

    name: str = "m1"
    p1: list[float] = field(default_factory=lambda: [0.0, 0.0, -1.0])
    p2: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    D: float = 1.0
    t: float = 0.02
    E: float = 2.1e11
    G: float = 8.08e10
    rho: float = 7850.0
    end1: str = ""
    end2: str = ""
    growth: float = 0.0
    growth_rho: float = 1100.0
    filled: bool = False
    Cd: float | None = None
    Ca: float | None = None

    @property
    def length(self) -> float:
        return math.dist(self.p1, self.p2)

    def extra_mass(self, fill_rho: float) -> tuple[float, float]:
        """The marine growth's and the inner water's mass per length (kg/m)."""
        g = self.growth_rho * math.pi / 4 * ((self.D + 2 * self.growth) ** 2 - self.D**2)
        w = fill_rho * math.pi / 4 * (self.D - 2 * self.t) ** 2 if self.filled else 0.0
        return g, w


def cowper(D: float, t: float, nu: float) -> float:
    """Cowper's shear factor of a hollow circle (Timoshenko, as SubDyn)."""
    m = (D - 2 * t) / D
    return (
        6 * (1 + nu) * (1 + m * m) ** 2 / ((7 + 6 * nu) * (1 + m * m) ** 2 + (20 + 12 * nu) * m * m)
    )


def member_section(name: str, m: Member, fill_rho: float) -> str:
    """CORAL's section of a member: the tube's stiffness, its mass with the marine
    growth's and the inner water's (and their rotary inertia)."""
    Di = m.D - 2 * m.t
    A = math.pi / 4 * (m.D**2 - Di**2)
    I = math.pi / 64 * (m.D**4 - Di**4)  # noqa: E741
    GA = cowper(m.D, m.t, m.E / (2 * m.G) - 1) * m.G * A
    g, w = m.extra_mass(fill_rho)
    Do = m.D + 2 * m.growth
    rI = (
        m.rho * I
        + m.growth_rho * math.pi / 64 * (Do**4 - m.D**4)
        + (fill_rho * math.pi / 64 * Di**4 if m.filled else 0.0)
    )
    return (
        f"section {name} EA {m.E * A:.8g} EIy {m.E * I:.8g} EIz {m.E * I:.8g} GJ {2 * m.G * I:.8g} "
        f"m {m.rho * A + g + w:.8g} GAy {GA:.8g} GAz {GA:.8g} rIx {2 * rI:.8g} rIy {rI:.8g} "
        f"rIz {rI:.8g} D {m.D:g}"
    )


def member_orient(p1, p2) -> np.ndarray:
    """The orientation vector CORAL's member takes (z, x for a near-vertical one)."""
    d = np.asarray(p2, float) - np.asarray(p1, float)
    vertical = abs(d[2]) > 0.9 * np.linalg.norm(d)
    return np.array([1.0, 0.0, 0.0]) if vertical else np.array([0.0, 0.0, 1.0])


@dataclass
class FatigueSettings:
    """The joints' fatigue: member sensors at both ends of every brace, the SCFs
    (``scf`` "efthymiou": from each joint's geometry and classification, DNV-RP-C203
    App. B, with the chord-end fixity C and the chord length, 0: the distance
    between the neighbouring nodes on the leg; "given": ``chord`` and ``brace`` for
    every joint), the S-N curve, the start of the counting (s)."""

    sensors: bool = True
    curve: str = "T-seawater-CP"
    scf: str = "efthymiou"
    fixity: float = 0.7
    chord_length: float = 0.0
    chord: Scf = field(default_factory=lambda: Scf(2.5, 5.0, 2.0, 4.0))
    brace: Scf = field(default_factory=lambda: Scf(2.0, 3.0, 1.8, 2.5))
    from_time: float = 100.0


@register("Wind turbine on a jacket")
@dataclass
class Jacket(Turbine):
    kind: ClassVar[str] = "jacket"
    name: str = "jkt"
    x: float = 0.0
    y: float = 0.0
    swl: float | None = None
    water_depth: float = 50.0
    legs: int = 4
    #: the legs' distance from the axis at the seabed and at their top (m)
    base_radius: float = 8.485
    top_radius: float = 5.657
    #: the bays' levels (z, m) from the seabed up to the legs' top
    levels: list[float] = field(default_factory=lambda: [-50.0, -35.0, -20.0, -5.0, 10.0, 16.0])
    leg_D: float = 1.2
    leg_t: float = 0.05
    brace_D: float = 0.8
    brace_t: float = 0.02
    #: X braces in the bays from the seabed up to this many (the last bay often has none)
    braced_bays: int = 4
    #: elements per leg piece and per brace (even: the diagonals of an X meet at a node)
    n_leg: int = 4
    n_brace: int = 4
    #: Craig-Bampton modes of the jacket as one superelement (0: frame members; for the
    #: joints' fatigue 10 modes do, with CORAL's static correction, patch 0173)
    superelement: int = 0
    #: the jacket member by member (an import of SubDyn), instead of legs, levels and bays
    frame: list[Member] = field(default_factory=list)
    #: elements per member of ``frame`` (SubDyn's NDiv)
    frame_n: int = 2
    #: the density of the water in filled members
    fill_rho: float = 1025.0
    tp_mass: float = 666000.0
    tp_z: float = 18.0
    tp_Ixx: float = 1.0e8
    tp_Iyy: float = 1.0e8
    tp_Izz: float = 1.6e8
    tower: list[Station] = field(default_factory=list)
    steel: Steel = field(default_factory=Steel)
    outfitting: float = 1.0
    rna: Rna = field(default_factory=Rna)
    rotor: Rotor = field(default_factory=Rotor)
    loads: JacketLoads = field(default_factory=JacketLoads)
    fatigue: FatigueSettings = field(default_factory=FatigueSettings)
    waves: Waves = field(default_factory=Waves)
    damping: float = 1.0
    #: the frequency (Hz) of the damping (the first fore-aft mode)
    f_ref: float = 0.35
    dt: float = 0.01
    end: float = 600.0
    output_dt: float = 0.05
    element: float = 4.25
    source: str = ""

    @classmethod
    def example(cls) -> Jacket:
        """CORAL's validation 04: a four-legged jacket of OC4-like size in 50 m of
        water, a 666 t transition piece, a 5 MW-class tower and a 350 t RNA (first
        mode 0.357 Hz)."""
        tower = [
            Station(20.0 + 67.6 * k / 16, 6.0 - 2.13 * k / 16, 0.0351 - 0.0104 * k / 16)
            for k in (0, 16)
        ]
        return cls(
            tower=tower,
            steel=Steel(2.1e11, 8.08e10, 7850.0),
            outfitting=8500.0 / 7850.0,
            rna=Rna(350000.0, 0.0, 0.0, 1.0, 1.0, 1.0),
            source="example: CORAL's validation 04 (OC4-like jacket)",
        )

    def fit_depth(self, depth: float) -> list[str]:
        """The jacket's foot on the seabed: its lowest level follows (a jacket given
        member by member stays as it is)."""
        self.water_depth = depth
        if self.frame:
            foot = min(min(m.p1[2], m.p2[2]) for m in self.frame)
            if abs(foot + depth) > 0.5:
                return [f"the jacket's members reach z = {foot:g} m, the seabed is at {-depth:g} m"]
            return []
        if self.levels and abs(self.levels[0] + depth) > 1e-6:
            old = self.levels[0]
            self.levels[0] = -depth
            return [f"the jacket's foot moved from z = {old:g} m to the seabed"]
        return []

    # ------------------------------------------------------------ geometry
    def corner(self, i: int, z: float) -> tuple[float, float, float]:
        z0, z1 = self.levels[0], self.levels[-1]
        f = (z - z0) / (z1 - z0) if z1 != z0 else 0.0
        r = self.base_radius + (self.top_radius - self.base_radius) * f
        a = 2 * math.pi * i / self.legs + (math.pi / 4 if self.legs == 4 else 0.0)
        return (r * math.cos(a), r * math.sin(a), z)

    def members(self) -> list[tuple[str, tuple, tuple, int, str, str, str]]:
        """(name, p1, p2, elements, section, end1, end2) of the legs and braces."""
        n, out = self.name, []
        if self.frame:
            names = self.frame_sections()
            for m in self.frame:
                ends = [
                    "ground" if e == "ground" else (f"{n}_tp" if e == "tp" else "")
                    for e in (m.end1, m.end2)
                ]
                out.append(
                    (
                        f"{n}_{m.name}",
                        tuple(m.p1),
                        tuple(m.p2),
                        self.frame_n,
                        names[self._section_key(m)][0],
                        *ends,
                    )
                )
            return out
        top = len(self.levels) - 2
        for i in range(self.legs):
            for k in range(len(self.levels) - 1):
                out.append(
                    (
                        f"{n}_leg{i}_{k}",
                        self.corner(i, self.levels[k]),
                        self.corner(i, self.levels[k + 1]),
                        self.n_leg,
                        f"{n}_leg",
                        "ground" if k == 0 else "",
                        f"{n}_tp" if k == top else "",
                    )
                )
        for i in range(self.legs):
            j = (i + 1) % self.legs
            for k in range(min(self.braced_bays, len(self.levels) - 1)):
                for tag, a, b in (("a", i, j), ("b", j, i)):
                    out.append(
                        (
                            f"{n}_x{i}_{k}{tag}",
                            self.corner(a, self.levels[k]),
                            self.corner(b, self.levels[k + 1]),
                            self.n_brace,
                            f"{n}_brace",
                            "ground" if k == 0 else "",
                            "",
                        )
                    )
        return out

    # ---------------------------------------------- a jacket member by member
    @staticmethod
    def _section_key(m: Member) -> tuple:
        return (m.D, m.t, m.E, m.G, m.rho, m.growth, m.growth_rho, m.filled)

    def frame_sections(self) -> dict[tuple, tuple[str, str]]:
        """The sections of ``frame``: key -> (name, CORAL's line)."""
        out: dict[tuple, tuple[str, str]] = {}
        for m in self.frame:
            key = self._section_key(m)
            if key not in out:
                name = f"{self.name}_p{len(out) + 1}"
                out[key] = (name, member_section(name, m, self.fill_rho))
        return out

    def _frame_joints(self) -> dict[str, dict]:
        """The brace ends on a chord of ``frame``: at a node where two members go
        straight through (the chord: the thickest such pair), every thinner member
        ending there is a brace. Per brace end: the member and end, its axes, the
        plane of brace and chord, theta, the chord length L (between the next nodes
        along the chord where other members meet it), the dimensions (D, T, d, t)."""

        def key(p):
            return tuple(round(float(c), 3) for c in p)

        nodes: dict[tuple, list[tuple[int, str]]] = {}
        for i, m in enumerate(self.frame):
            for end, p, e in (("a", m.p1, m.end1), ("b", m.p2, m.end2)):
                if not e:
                    nodes.setdefault(key(p), []).append((i, end))

        def away(i, end):
            m = self.frame[i]
            here, there = (m.p1, m.p2) if end == "a" else (m.p2, m.p1)
            d = np.asarray(there, float) - np.asarray(here, float)
            return d / np.linalg.norm(d), there

        def walk(i, end):
            """the far end of the chord from a node along member i (through nodes
            where only the chord continues)"""
            while True:
                m = self.frame[i]
                far = m.p2 if end == "a" else m.p1
                far_end = "b" if end == "a" else "a"
                if m.end2 if end == "a" else m.end1:
                    return far
                at = nodes.get(key(far), [])
                rest = [(j, e) for j, e in at if (j, e) != (i, far_end)]
                if len(rest) != 1:
                    return far
                d0, _ = away(i, far_end)
                d1, _ = away(*rest[0])
                if float(np.dot(d0, d1)) > -0.98:
                    return far
                i, end = rest[0]

        n, info = self.name, {}
        for here, at in nodes.items():
            if len(at) < 3:
                continue
            dirs = {ie: away(*ie)[0] for ie in at}
            chord, best = None, 0.0
            for a in range(len(at)):
                for b in range(a + 1, len(at)):
                    if float(np.dot(dirs[at[a]], dirs[at[b]])) < -0.98:
                        D = min(self.frame[at[a][0]].D, self.frame[at[b][0]].D)
                        if D > best:
                            chord, best = (at[a], at[b]), D
            if chord is None:
                continue
            axis = dirs[chord[0]]
            T = min(self.frame[chord[0][0]].t, self.frame[chord[1][0]].t)
            L = math.dist(walk(*chord[0]), walk(*chord[1]))
            if self.fatigue.chord_length > 0:
                L = self.fatigue.chord_length
            here_s = []
            for i, end in at:
                m = self.frame[i]
                if (i, end) in chord or m.D >= 0.99 * best:
                    continue
                ex = np.asarray(m.p2, float) - np.asarray(m.p1, float)
                ex /= np.linalg.norm(ex)
                o = member_orient(m.p1, m.p2)
                ey = o - o.dot(ex) * ex
                ey /= np.linalg.norm(ey)
                ez = np.cross(ex, ey)
                normal = np.cross(ex, axis)
                normal /= np.linalg.norm(normal)
                across = np.cross(normal, ex)
                theta = math.acos(min(1.0, abs(float(np.dot(dirs[(i, end)], axis)))))
                sensor = f"{n}_s{m.name}_{end}"
                info[sensor] = {
                    "member": (f"{n}_{m.name}", end),
                    "axes": (ey, ez),
                    "plane": (normal, across),
                    "theta": theta,
                    "away": dirs[(i, end)],
                    "L": L,
                    "dims": (best, T, m.D, m.t),
                    "node": here,
                }
                here_s.append(sensor)
            for s_ in here_s:
                me = info[s_]
                others = [
                    o
                    for o in here_s
                    if o != s_ and abs(float(np.dot(info[o]["plane"][0], me["plane"][0]))) > 0.9
                ]
                me["neighbours"] = others
                D, _T, d, _t = me["dims"]
                me["gaps"] = [
                    joint_gap(D, d, me["theta"], info[o]["dims"][2], info[o]["theta"])
                    for o in others
                ]
        return info

    def dims(self, sensor: str) -> tuple[float, float, float, float]:
        """(D, T, d, t) of the chord and the brace at a brace end's joint."""
        if self.frame:
            return self._frame_joints()[sensor]["dims"]
        return (self.leg_D, self.leg_t, self.brace_D, self.brace_t)

    def leg_axis(self, i: int) -> np.ndarray:
        a = np.asarray(self.corner(i, self.levels[0]))
        b = np.asarray(self.corner(i, self.levels[-1]))
        return (b - a) / np.linalg.norm(b - a)

    def sensors(self):
        """The braces' end sensors: (name, (member, end), (e_y, e_z) of the brace's
        axes, (normal, across) of the plane of brace and leg at that end)."""
        n = self.name
        if self.frame:
            for sensor, j in self._frame_joints().items():
                yield sensor, j["member"], j["axes"], j["plane"]
            return
        for i in range(self.legs):
            j = (i + 1) % self.legs
            for k in range(min(self.braced_bays, len(self.levels) - 1)):
                for tag, a, b in (("a", i, j), ("b", j, i)):
                    member = f"{n}_x{i}_{k}{tag}"
                    p1 = np.asarray(self.corner(a, self.levels[k]))
                    p2 = np.asarray(self.corner(b, self.levels[k + 1]))
                    ex = (p2 - p1) / np.linalg.norm(p2 - p1)
                    up = np.array([0.0, 0.0, 1.0])
                    ey = up - up.dot(ex) * ex
                    ey /= np.linalg.norm(ey)
                    ez = np.cross(ex, ey)
                    for end, leg in (("a", a), ("b", b)):
                        normal = np.cross(ex, self.leg_axis(leg))
                        normal /= np.linalg.norm(normal)
                        across = np.cross(normal, ex)
                        sensor = f"{n}_s{member[len(n) + 1 :]}_{end}"  # jkt_sx0_1a_b
                        yield sensor, (member, end), (ey, ez), (normal, across)

    def joints(self) -> dict[str, dict]:
        """Each brace end's joint on its leg: the leg and level, the angle theta
        between brace and leg (rad), its unit vector away from the leg, the chord
        length L (m) and the other braces' sensors at that node in the same plane
        (the face), with the gap to them (m)."""
        if self.frame:
            return self._frame_joints()
        info: dict[str, dict] = {}
        nodes: dict[tuple[int, int, int], list[str]] = {}
        nlev = len(self.levels)
        for sensor, (member, end), _axes, _plane in self.sensors():
            i, k, tag = self._brace_of(member)
            j = (i + 1) % self.legs
            a, b = (i, j) if tag == "a" else (j, i)
            leg, level = (a, k) if end == "a" else (b, k + 1)
            other = (b, k + 1) if end == "a" else (a, k)
            here = np.asarray(self.corner(leg, self.levels[level]))
            away = np.asarray(self.corner(*other[:1], self.levels[other[1]])) - here
            away /= np.linalg.norm(away)
            axis = self.leg_axis(leg)
            theta = math.acos(min(1.0, abs(float(np.dot(away, axis)))))
            near = [m for m in (level - 1, level + 1) if 0 <= m < nlev]
            ends = [np.asarray(self.corner(leg, self.levels[m])) for m in near]
            if len(ends) == 2:
                L = float(np.linalg.norm(ends[1] - ends[0]))
            else:
                L = 2 * float(np.linalg.norm(ends[0] - here))
            if self.fatigue.chord_length > 0:
                L = self.fatigue.chord_length
            info[sensor] = {"leg": leg, "level": level, "theta": theta, "away": away, "L": L}
            nodes.setdefault((i, leg, level), []).append(sensor)
        for together in nodes.values():
            for s in together:
                others = [o for o in together if o != s]
                info[s]["neighbours"] = others
                info[s]["gaps"] = [
                    joint_gap(
                        self.leg_D, self.brace_D, info[s]["theta"], self.brace_D, info[o]["theta"]
                    )
                    for o in others
                ]
        return info

    def _brace_of(self, member: str) -> tuple[int, int, str]:
        """(face i, bay k, diagonal a or b) of a brace member jkt_x<i>_<k><tag>."""
        rest = member[len(self.name) + 2 :]
        i, kt = rest.split("_")
        return int(i), int(kt[:-1]), kt[-1]

    # ---------------------------------------------------------------- facts
    def masses(self) -> dict[str, float]:
        def tube_mass(D, t, length):
            return self.steel.rho * math.pi / 4 * (D**2 - (D - 2 * t) ** 2) * length

        legs = braces = 0.0
        if self.frame:
            steel = growth = water = 0.0
            for m in self.frame:
                steel += tube_mass(m.D, m.t, m.length) * m.rho / self.steel.rho
                g, w = m.extra_mass(self.fill_rho)
                growth += g * m.length
                water += w * m.length
            found = {"jacket": steel, "marine growth": growth, "water inside": water}
        for _name, p1, p2, _ne, section, _e1, _e2 in [] if self.frame else self.members():
            length = math.dist(p1, p2)
            if section.endswith("leg"):
                legs += tube_mass(self.leg_D, self.leg_t, length)
            else:
                braces += tube_mass(self.brace_D, self.brace_t, length)
        tower = 0.0
        stations = sorted(self.tower, key=lambda s: s.z)
        for a, b in zip(stations, stations[1:], strict=False):
            ma = a.m if a.tabled else tube_mass(a.D, a.t, 1.0) * self.outfitting
            mb = b.m if b.tabled else tube_mass(b.D, b.t, 1.0) * self.outfitting
            tower += 0.5 * (ma + mb) * (b.z - a.z)
        if not self.frame:
            found = {"legs": legs, "braces": braces}
        found |= {
            "transition piece": self.tp_mass,
            "tower": tower,
            "RNA": self.rna_lumped().mass,
        }
        found["total"] = sum(found.values())
        return found

    def check(self) -> list[Finding]:
        found: list[Finding] = []

        def add(level, where, message):
            found.append(Finding(level, where, message))

        if self.frame:
            ends = [e for m in self.frame for e in (m.end1, m.end2)]
            if "ground" not in ends:
                add("error", "jacket", "No member is clamped to the ground")
            if "tp" not in ends:
                add("error", "jacket", "No member ends on the transition piece")
            bad = [m.name for m in self.frame if m.D <= 0 or not 0 < m.t <= m.D / 2]
            if bad:
                add("error", "jacket", "Tubes need D > 0 and 0 < t <= D/2: " + ", ".join(bad[:5]))
            if self.frame_n < 1:
                add("error", "jacket", "Members need one element at least")
            feet = [min(m.p1[2], m.p2[2]) for m in self.frame if "ground" in (m.end1, m.end2)]
            if feet and abs(min(feet) + self.water_depth) > 0.5:
                add(
                    "warning",
                    "jacket",
                    f"The jacket stands on z = {min(feet):g} m, the seabed is at "
                    f"{-self.water_depth:g} m (the members are kept as imported)",
                )
        elif self.legs < 3:
            add("error", "jacket", "A jacket needs three legs at least")
        if self.frame:
            pass
        elif len(self.levels) < 2 or any(
            b <= a for a, b in zip(self.levels, self.levels[1:], strict=False)
        ):
            add("error", "jacket", "The levels must go up from the seabed, two at least")
        elif abs(self.levels[0] + self.water_depth) > 1e-3:
            add("error", "jacket", f"The lowest level ({self.levels[0]:g} m) must be the seabed")
        if self.levels and not self.frame and self.tp_z < self.levels[-1]:
            add("error", "jacket", "The transition piece must sit on the legs' top or above")
        for what, D, t in (
            ("legs", self.leg_D, self.leg_t),
            ("braces", self.brace_D, self.brace_t),
        ):
            if D <= 0 or not 0 < t < D / 2:
                add("error", "jacket", f"The {what}' tubes need D > 0 and 0 < t < D/2")
        if self.fatigue.scf not in ("efthymiou", "given"):
            add("error", "fatigue", f"SCFs {self.fatigue.scf!r}: efthymiou or given")
        elif self.fatigue.scf == "efthymiou" and not 0.5 <= self.fatigue.fixity <= 1.0:
            add("error", "fatigue", "The chord-end fixity C must be 0.5 - 1 (typically 0.7)")
        if self.fatigue.curve not in SN_CURVES:
            add("error", "fatigue", f"Unknown S-N curve {self.fatigue.curve!r}")
        if self.n_brace % 2 and not self.frame:
            add(
                "warning",
                "jacket",
                "An odd number of brace elements: the diagonals of an X do not meet",
            )
        if len(self.tower) < 2:
            add("error", "tower", "The tower needs two stations at least")
        elif min(s.z for s in self.tower) < self.tp_z:
            add("error", "tower", "The tower's base must be on the transition piece or above")
        if self.rna_lumped().mass <= 0:
            add("warning", "rna", "The RNA has no mass")
        found += rotor_findings(self)
        return found

    # ------------------------------------------------------------ coral.txt
    def text(
        self,
        f1: float | None = None,
        extra: list[str] | None = None,
        standalone: bool = False,
        files: str = "",
    ) -> str:
        n, st = self.name, self.steel
        beta = (self.damping / 100.0) / (math.pi * max(self.f_ref, 1e-3))
        lines = [
            "# REEF3D::CORAL model of a wind turbine on a jacket, made by LAGOON's CORAL builder;",
            self.mark_line(),
            "# Changes made here by hand are lost when the builder saves the model again.",
        ]
        if self.source:
            lines.append(f"# from {self.source}")
        lines += [
            f"rho {RHO_WATER:g}",
            f"gravity 0 0 {-GRAVITY:g}",
            f"time dt {self.dt:g} end {self.end:g}",
            f"output dt {self.output_dt:g} file {n}.dat only {n}_tp_ {n}_rna_ {n}_nac_ {n}_twr_ "
            f"{n}_s {n}_rot_ {n}_ctl_",
        ]
        if self.frame:
            lines += [line for _name, line in self.frame_sections().values()]
        else:
            lines += [
                f"section {n}_leg tube D {self.leg_D:g} t {self.leg_t:g} E {st.E:g} "
                f"G {st.G:g} rho {st.rho:g}",
                f"section {n}_brace tube D {self.brace_D:g} t {self.brace_t:g} E {st.E:g} "
                f"G {st.G:g} rho {st.rho:g}",
            ]
        lines += [
            f"body {n}_tp mass {self.tp_mass:g} cog 0 0 {self.tp_z:g} "
            f"inertia {max(self.tp_Ixx, 1):g} "
            f"{max(self.tp_Iyy, 1):g} {max(self.tp_Izz, 1):g}",
        ]
        members = self.members()

        def orient(p1, p2):
            if not self.frame:
                return "0 0 1"
            return " ".join(f"{c:g}" for c in member_orient(p1, p2))

        for name, p1, p2, ne, section, e1, e2 in members:
            ends = (f" end1 {e1}" if e1 else "") + (f" end2 {e2}" if e2 else "")
            damp = "" if self.superelement > 0 else f" beta {beta:.6g}"
            lines.append(
                f"member {name} p1 {p1[0]:.6g} {p1[1]:.6g} {p1[2]:.6g} p2 {p2[0]:.6g} {p2[1]:.6g} "
                f"{p2[2]:.6g} n {ne} section {section} orient {orient(p1, p2)}{ends}{damp}"
            )
        if self.superelement > 0:
            lines.append(
                f"superelement {n}_se members "
                + " ".join(m[0] for m in members)
                + f" modes {self.superelement} zeta {self.damping / 100:g} beta {beta:.6g}"
            )
        top = self.tower_top
        rna, body, spinning = rna_body(self, top, standalone)
        lines += body
        tower, first = tower_lines(self, f"{n}_tp", rna, beta)
        lines += tower
        if spinning:
            lines += rotor_lines(self.rotor, n, rna, files, sorted(self.tower, key=lambda s: s.z))
            lines += tower_drag_lines(self, lines)
        L = self.loads
        given = {f"{n}_{m.name}": m for m in self.frame}
        for name, p1, p2, *_ in members:
            m = given.get(name)
            if m is not None:
                if min(p1[2], p2[2]) >= 0.0:
                    continue
                Cd = L.Cd if m.Cd is None else m.Cd
                Ca = L.Ca if m.Ca is None else m.Ca
                D = f" D {m.D + 2 * m.growth:g}" if m.growth > 0 else ""
            else:
                Cd, Ca, D = L.Cd, L.Ca, ""
            if min(p1[2], p2[2]) < 0.6 * self.water_depth:
                in_soil = min(p1[2], p2[2]) < -self.water_depth
                lines.append(
                    f"morison {name}_w member {name}{D} Cd {Cd:g} Ca {Ca:g} n {max(1, L.strips)}"
                    + (
                        " plane"
                        if L.plane and self.waves.kind == "reef3d" and not standalone
                        else ""
                    )
                    + (" no_buoyancy" if in_soil and not L.soil_buoyancy else "")
                    + (" end_pressure" if L.end_pressure else "")
                    + (" wet_to_swl" if L.wet_to_swl else "")
                )
        if first:
            lines.append(f"beam_sensor {n}_twr element {first}.e0")
        if self.fatigue.sensors and not standalone:
            for sensor, (member, end), _axes, _plane in self.sensors():
                lines.append(f"member_sensor {sensor} member {member} end {end}")
        lines += wave_lines(self, standalone)
        lines += extra or []
        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------- drawing
    def outline(self, rings: int = 8) -> np.ndarray:
        ox, oy, oz = self.x, self.y, self.still_water
        segs: list = []
        thin = min((m.D for m in self.frame), default=0.0)
        for k, (_name, p1, p2, _ne, section, _e1, _e2) in enumerate(self.members()):
            a = (ox + p1[0], oy + p1[1], oz + p1[2])
            b = (ox + p2[0], oy + p2[1], oz + p2[2])
            if self.frame:
                D = self.frame[k].D
                if D > 1.01 * thin:
                    segs += tube(a, b, D, rings)
                else:
                    segs.append((a, b))
            elif section.endswith("leg"):
                segs += tube(a, b, self.leg_D, rings)
            else:
                segs.append((a, b))
        tower = sorted(self.tower, key=lambda s: s.z)
        for a, b in zip(tower, tower[1:], strict=False):
            segs += tube(
                (ox, oy, oz + a.z), (ox, oy, oz + b.z), 0.5 * ((a.D or 1) + (b.D or 1)), 12
            )
        if tower:
            segs += rna_outline(self, ox, oy, oz + self.tower_top)
        return np.asarray(segs, float).reshape(-1, 2, 3)
