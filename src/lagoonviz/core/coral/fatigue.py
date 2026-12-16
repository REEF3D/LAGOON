# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Fatigue of a jacket's tubular joints from one CORAL run (no Qt).

CORAL's ``member_sensor`` gives the section forces of a brace at its ends (N, the
shears, the torsion, the bending moments, in the brace's axes). From them, per
brace end (a joint):

1. the nominal stresses of the brace: axial sigma_x = N/A and the bending in and
   out of the plane of brace and leg, sigma_mip, sigma_mop = M/W (the moment
   vector split along the normal of that plane and across it);
2. the hot-spot stresses at the eight points around the brace-chord intersection
   (DNVGL-RP-C203 eq. 3.3.1: the axial stress interpolated between crown and
   saddle, the bending stresses varying as the sine around the brace) with the
   joint's stress concentration factors, on the chord side and on the brace side;
3. rainflow counting of each hot-spot stress (ASTM E1049, half cycles kept);
4. the damage by Miner's rule with an S-N curve of DNVGL-RP-C203 (2016): T for
   tubular joints, D for other welds, in air or in seawater with cathodic
   protection, with the thickness correction (t/t_ref)^k for walls thicker than
   t_ref (16 mm for tubular joints, 25 mm otherwise); and the damage-equivalent
   stress range for 10^7 cycles.

The SCFs (per joint side: axial at the crown and the saddle, in-plane and
out-of-plane bending) come from Efthymiou's equations for each joint's geometry
(DNV-RP-C203 2005, App. B; :mod:`.efthymiou`): the brace's axial force classified
at every time as K (balanced by the other brace at the node, same side of the leg),
X (by braces on the other side) and Y (the rest), the axial SCFs mixed by those
fractions; or they are given, the same for every joint (``scf`` "given": from a
finite-element model of the joint, say). The hot-spot stresses take the brace's
nominal stresses only (not the chord's own).

    found = jacket_fatigue(model, "REEF3D_CORAL/jkt.dat")
    for hs in found.worst(5):
        hs.joint, hs.side, hs.point, hs.damage, hs.life_years
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: S-N curves of DNVGL-RP-C203 (2016), Tables 2-1 to 2-3: (m1, log a1, m2, log a2,
#: cycles where the slope changes, thickness exponent k, reference thickness (m))
SN_CURVES = {
    "T-air": (3.0, 12.48, 5.0, 16.13, 1.0e7, 0.25, 0.016),
    "T-seawater-CP": (3.0, 12.18, 5.0, 16.13, 1.8e6, 0.25, 0.016),
    "T-free-corrosion": (3.0, 12.03, 3.0, 12.03, 1.0e30, 0.25, 0.016),
    "D-air": (3.0, 12.164, 5.0, 15.606, 1.0e7, 0.20, 0.025),
    "D-seawater-CP": (3.0, 11.764, 5.0, 15.606, 1.0e6, 0.20, 0.025),
}
SN_TITLES = {
    "T-seawater-CP": "T, seawater with cathodic protection (tubular joints)",
    "T-air": "T, in air (tubular joints)",
    "T-free-corrosion": "T, seawater, free corrosion",
    "D-seawater-CP": "D, seawater with cathodic protection",
    "D-air": "D, in air",
}
YEAR = 365.25 * 24 * 3600.0


@dataclass
class Scf:
    """A joint side's stress concentration factors: axial at the crown and the
    saddle, in-plane and out-of-plane bending."""

    AC: float = 2.5
    AS: float = 4.0
    MIP: float = 2.0
    MOP: float = 3.5


# ---------------------------------------------------------------- rainflow
def turning_points(x: np.ndarray) -> np.ndarray:
    """The series' peaks and valleys (its ends kept)."""
    x = np.asarray(x, float)
    if len(x) < 3:
        return x
    x = x[np.r_[True, np.diff(x) != 0]]  # flat steps: repeated values dropped first
    if len(x) < 3:
        return x
    d = np.diff(x)
    keep = np.r_[True, d[1:] * d[:-1] < 0, True]
    return x[keep]


def rainflow(x) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rainflow counting (ASTM E1049-85, the four-point rule with the residue as
    half cycles): ranges, means and counts (1 or 0.5)."""
    stack: list[float] = []
    ranges, means, counts = [], [], []
    for p in turning_points(x):
        stack.append(float(p))
        while len(stack) >= 3:
            X = abs(stack[-1] - stack[-2])
            Y = abs(stack[-2] - stack[-3])
            if X < Y:
                break
            if len(stack) == 3:
                ranges.append(Y)
                means.append(0.5 * (stack[-2] + stack[-3]))
                counts.append(0.5)
                stack.pop(0)
            else:
                ranges.append(Y)
                means.append(0.5 * (stack[-2] + stack[-3]))
                counts.append(1.0)
                last = stack.pop()
                stack.pop()
                stack.pop()
                stack.append(last)
    for a, b in zip(stack, stack[1:], strict=False):
        ranges.append(abs(b - a))
        means.append(0.5 * (a + b))
        counts.append(0.5)
    return np.asarray(ranges), np.asarray(means), np.asarray(counts)


# ------------------------------------------------------------ S-N, damage
def cycles_to_failure(stress_range, curve: str = "T-seawater-CP", t: float = 0.0) -> np.ndarray:
    """N of the S-N curve for stress ranges (Pa), the wall t (m) thicker than
    t_ref with the thickness correction."""
    m1, la1, m2, la2, n_switch, k, t_ref = SN_CURVES[curve]
    s = np.asarray(stress_range, float) / 1.0e6  # MPa
    if t > t_ref:
        s = s * (t / t_ref) ** k
    s = np.maximum(s, 1e-12)
    n1 = 10 ** (la1 - m1 * np.log10(s))
    n2 = 10 ** (la2 - m2 * np.log10(s))
    return np.where(n1 <= n_switch, n1, n2)


def damage(ranges, counts, curve: str = "T-seawater-CP", t: float = 0.0) -> float:
    """Miner's sum of the counted cycles."""
    if len(ranges) == 0:
        return 0.0
    return float(np.sum(np.asarray(counts) / cycles_to_failure(ranges, curve, t)))


def equivalent_range(ranges, counts, m: float = 3.0, n_eq: float = 1.0e7) -> float:
    """The stress range of n_eq cycles with the same damage on a curve of slope m."""
    if len(ranges) == 0:
        return 0.0
    return float((np.sum(np.asarray(counts) * np.asarray(ranges) ** m) / n_eq) ** (1.0 / m))


# --------------------------------------------------------------- hot spots
def hot_spots(sx, smip, smop, scf: Scf) -> np.ndarray:
    """The hot-spot stresses at the eight points around the intersection
    (DNVGL-RP-C203 eq. 3.3.1; point 1 the crown, 3 the saddle, every 45 deg): rows
    the points, columns the samples."""
    sx, smip, smop = (np.asarray(a, float) for a in (sx, smip, smop))
    ax = 0.5 * (scf.AC + scf.AS) * sx
    c = 0.5 * math.sqrt(2.0)
    return np.vstack(
        [
            scf.AC * sx - scf.MIP * smip,
            ax - c * scf.MIP * smip + c * scf.MOP * smop,
            scf.AS * sx + scf.MOP * smop,
            ax + c * scf.MIP * smip + c * scf.MOP * smop,
            scf.AC * sx + scf.MIP * smip,
            ax + c * scf.MIP * smip - c * scf.MOP * smop,
            scf.AS * sx - scf.MOP * smop,
            ax - c * scf.MIP * smip - c * scf.MOP * smop,
        ]
    )


def tube_properties(D: float, t: float) -> tuple[float, float]:
    """Area and section modulus of a tube."""
    Di = D - 2 * t
    A = math.pi / 4 * (D**2 - Di**2)
    I = math.pi / 64 * (D**4 - Di**4)  # noqa: E741
    return A, I / (D / 2)


# --------------------------------------------------------------- the jacket
@dataclass
class HotSpot:
    joint: str  # the brace end: "jkt_x0_1a.b" (member, end)
    side: str  # "chord" or "brace"
    point: int  # 1 .. 8 around the intersection
    damage: float  # over the time counted
    seconds: float  # the time counted
    equivalent: float  # stress range of 1e7 cycles (Pa), slope 3
    largest: float  # the largest range (Pa)

    @property
    def per_year(self) -> float:
        return self.damage * YEAR / self.seconds if self.seconds > 0 else 0.0

    @property
    def life_years(self) -> float:
        return 1.0 / self.per_year if self.per_year > 0 else math.inf


@dataclass
class JointInfo:
    """A joint's SCFs and classification: the K, X, Y fractions of its axial load
    (time-mean, weighted by the load), the SCFs of the chord and the brace side
    (axial ones at those mean fractions), the geometry, the parameters outside the
    equations' validity."""

    joint: str
    K: float
    X: float
    Y: float
    chord: Scf
    brace: Scf
    beta: float = 0.0
    tau: float = 0.0
    gamma: float = 0.0
    alpha: float = 0.0
    theta_deg: float = 0.0
    zeta: float = 0.0
    outside: list[str] = field(default_factory=list)


@dataclass
class JacketFatigue:
    spots: list[HotSpot] = field(default_factory=list)
    seconds: float = 0.0
    notes: list[str] = field(default_factory=list)
    joints: dict[str, JointInfo] = field(default_factory=dict)

    def worst(self, n: int = 10) -> list[HotSpot]:
        return sorted(self.spots, key=lambda h: -h.damage)[:n]

    def by_joint(self) -> dict[str, HotSpot]:
        """Each joint's worst hot spot."""
        found: dict[str, HotSpot] = {}
        for h in self.spots:
            if h.joint not in found or h.damage > found[h.joint].damage:
                found[h.joint] = h
        return found


def read_output(path: str | Path) -> tuple[list[str], np.ndarray]:
    """CORAL's output file: the columns' names (its last comment line) and the
    numbers (rows the times)."""
    path = Path(path)
    names: list[str] = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#"):
                names = line.lstrip("#").split()
            else:
                break
    data = np.loadtxt(path, comments="#", ndmin=2)
    return names, data


def jacket_fatigue(
    model, output: str | Path | dict, from_time: float | None = None
) -> JacketFatigue:
    """The damage at every brace end with a member sensor of a jacket model
    (``model.fatigue``: the SCFs, Efthymiou's or given, the S-N curve, the time from
    which to count), from CORAL's output file (or a dict name -> series, with
    "t")."""
    from lagoonviz.core.coral import efthymiou as ef

    f = model.fatigue
    start = f.from_time if from_time is None else from_time
    if isinstance(output, dict):
        columns = {k: np.asarray(v, float) for k, v in output.items()}
    else:
        names, data = read_output(output)
        columns = {name: data[:, i] for i, name in enumerate(names) if i < data.shape[1]}
    t = columns.get("t")
    if t is None:
        raise ValueError("the output has no time column t")
    keep = t >= start
    seconds = float(t[keep][-1] - t[keep][0]) if keep.sum() > 1 else 0.0
    result = JacketFatigue(seconds=seconds)
    given = f.scf == "given"
    # (a jacket given member by member: the tubes of each joint its own)
    joints = model.joints() if (not given or getattr(model, "frame", None)) else {}
    outside_all = set()
    for sensor, (member, end), axes, plane in model.sensors():
        dims = joints.get(sensor, {}).get("dims")
        _D, T_chord, d_brace, t_brace = dims or (
            model.leg_D,
            model.leg_t,
            model.brace_D,
            model.brace_t,
        )
        A, W = tube_properties(d_brace, t_brace)
        cols = [f"{sensor}_{c}" for c in ("N", "My", "Mz")]
        if not all(c in columns for c in cols):
            result.notes.append(f"{sensor}: not in the output")
            continue
        N, My, Mz = (columns[c][keep] for c in cols)
        if given:
            chord_scf, brace_scf = f.chord, f.brace
        else:
            chord_scf, brace_scf, info = _efthymiou_scfs(
                ef, model, sensor, f"{member}.{end}", joints, columns, keep, N
            )
            result.joints[info.joint] = info
            outside_all.update(info.outside)
        ey, ez = axes
        # the moment vector My e_y + Mz e_z about the plane's normal (in-plane) and across
        normal, across = plane
        mip = My * float(np.dot(ey, normal)) + Mz * float(np.dot(ez, normal))
        mop = My * float(np.dot(ey, across)) + Mz * float(np.dot(ez, across))
        sx, smip, smop = N / A, mip / W, mop / W
        for side, scf, t_wall in (
            ("chord", chord_scf, T_chord),
            ("brace", brace_scf, t_brace),
        ):
            for k, sigma in enumerate(hot_spots(sx, smip, smop, scf)):
                r, _m, n = rainflow(sigma)
                result.spots.append(
                    HotSpot(
                        f"{member}.{end}",
                        side,
                        k + 1,
                        damage(r, n, f.curve, t_wall),
                        seconds,
                        equivalent_range(r, n),
                        float(r.max()) if len(r) else 0.0,
                    )
                )
    if not result.spots:
        result.notes.append(
            "no member sensors in the output: switch on the joints' sensors and run"
        )
    if outside_all:
        result.notes.append(
            "Efthymiou's equations outside their validity at some joints (evaluated as they "
            "are): " + "; ".join(sorted(outside_all))
        )
    return result


def _efthymiou_scfs(ef, model, sensor, joint, joints, columns, keep, N):
    """A brace end's SCFs from Efthymiou's equations: the axial ones mixed at every
    time by the K / X / Y fractions of its axial force (arrays), the bending ones of
    a K joint when another brace meets the leg there in the same plane, else of a
    T/Y joint."""
    f = model.fatigue
    here = joints[sensor]
    D, T, d, t = here.get("dims") or (model.leg_D, model.leg_t, model.brace_D, model.brace_t)
    neighbours = [o for o in here["neighbours"] if f"{o}_N" in columns]
    gaps = dict(zip(here["neighbours"], here["gaps"], strict=False))
    zeta_g = gaps[neighbours[0]] if neighbours else 0.0
    g = ef.Geometry.of(D, T, d, t, here["L"], here["theta"], zeta_g, f.fixity)
    y_chord, y_brace = ef.ty(g)
    x_chord, x_brace = ef.x(g)
    own = N * math.sin(here["theta"])
    same = [columns[f"{o}_N"][keep] * math.sin(joints[o]["theta"]) for o in neighbours]
    fk, fx, fy = ef.classify(own, same, [])
    outside = ef.outside(g, k_joint=bool(neighbours))
    if neighbours:
        other = joints[neighbours[0]]
        go = ef.Geometry.of(D, T, d, t, other["L"], other["theta"], zeta_g, f.fixity)
        k_chord, k_brace = ef.k(g, go)
        bend = (k_chord, k_brace)
    else:
        k_chord, k_brace = y_chord, y_brace
        bend = (y_chord, y_brace)
    sides = []
    for k_s, x_s, y_s, b_s in zip(
        (k_chord, k_brace), (x_chord, x_brace), (y_chord, y_brace), bend, strict=True
    ):
        sides.append(
            Scf(
                AC=fk * k_s.AC + fx * x_s.AC + fy * y_s.AC,
                AS=fk * k_s.AS + fx * x_s.AS + fy * y_s.AS,
                MIP=b_s.MIP,
                MOP=b_s.MOP,
            )
        )
    weight = np.abs(own)
    total = float(weight.sum())

    def mean(a):
        return float((a * weight).sum() / total) if total > 0 else float(np.mean(a))

    mk, mx, my = mean(fk), mean(fx), mean(fy)
    shown = []
    for k_s, x_s, y_s, b_s in zip(
        (k_chord, k_brace), (x_chord, x_brace), (y_chord, y_brace), bend, strict=True
    ):
        shown.append(
            Scf(
                AC=mk * k_s.AC + mx * x_s.AC + my * y_s.AC,
                AS=mk * k_s.AS + mx * x_s.AS + my * y_s.AS,
                MIP=b_s.MIP,
                MOP=b_s.MOP,
            )
        )
    info = JointInfo(
        joint,
        mk,
        mx,
        my,
        shown[0],
        shown[1],
        g.beta,
        g.tau,
        g.gamma,
        g.alpha,
        math.degrees(g.theta),
        g.zeta,
        outside,
    )
    return sides[0], sides[1], info
