# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Stress concentration factors of simple tubular joints from Efthymiou's
equations, as DNV-RP-C203 (August 2005) Appendix B gives them (no Qt).

Tables B-1 (T/Y joints, the general chord-end fixity C), B-2 (X joints, balanced),
B-3 (K joints, gap). Every function takes a joint's geometry (:class:`Geometry`,
Figure B-2) and returns the SCFs of the chord side and of the brace side as
:class:`~.fatigue.Scf` (axial at the crown and the saddle, in-plane and
out-of-plane bending). Equation numbers in the comments are those of the RP.

Joint classification (App. B.1, Figure B-1) splits a brace's axial force into the
parts balanced by braces in the same plane on the same side of the chord (K), on
the other side (X), and the rest, carried by the chord as beam shear (Y):
:func:`classify`. The hot-spot stress of the axial load then takes the SCF mixed
by those fractions.

Validity (App. B): 0.2 <= beta <= 1, 0.2 <= tau <= 1, 8 <= gamma <= 32,
4 <= alpha <= 40, 20 deg <= theta <= 90 deg, -0.6 beta / sin(theta) <= zeta <= 1;
:func:`outside` lists the parameters outside it (the equations are evaluated as
they are).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from lagoonviz.core.coral.fatigue import Scf


@dataclass
class Geometry:
    """A brace on a chord (Figure B-2): beta = d/D, tau = t/T, gamma = D/(2T),
    alpha = 2L/D, theta the angle between brace and chord (rad), zeta = g/D the gap
    to the neighbouring brace of a K joint, C the chord-end fixity (0.5 .. 1)."""

    beta: float
    tau: float
    gamma: float
    alpha: float
    theta: float
    zeta: float = 0.0
    C: float = 0.7

    @classmethod
    def of(cls, D, T, d, t, L, theta, g=0.0, C=0.7) -> Geometry:
        return cls(d / D, t / T, D / (2 * T), 2 * L / D, theta, g / D, C)


def outside(g: Geometry, k_joint: bool = False) -> list[str]:
    """The parameters outside the equations' validity range."""
    found = []
    for name, value, lo, hi in (
        ("beta", g.beta, 0.2, 1.0),
        ("tau", g.tau, 0.2, 1.0),
        ("gamma", g.gamma, 8.0, 32.0),
        ("alpha", g.alpha, 4.0, 40.0),
        ("theta", math.degrees(g.theta), 20.0, 90.0),
    ):
        if not lo - 1e-9 <= value <= hi + 1e-9:
            found.append(f"{name} {value:.3g} (valid {lo:g} - {hi:g})")
    if k_joint:
        lo = -0.6 * g.beta / math.sin(g.theta)
        if not lo - 1e-9 <= g.zeta <= 1.0 + 1e-9:
            found.append(f"zeta {g.zeta:.3g} (valid {lo:.3g} - 1)")
    return found


# ---------------------------------------------------------------- the factors
def F1(g: Geometry) -> float:
    """Short chord correction, fixed chord ends (alpha < 12)."""
    b, gm, a = g.beta, g.gamma, g.alpha
    if a >= 12:
        return 1.0
    return 1 - (0.83 * b - 0.56 * b**2 - 0.02) * gm**0.23 * math.exp(-0.21 * gm**-1.16 * a**2.5)


def F2(g: Geometry) -> float:
    """Short chord correction, general / pinned chord ends (alpha < 12)."""
    b, gm, a = g.beta, g.gamma, g.alpha
    if a >= 12:
        return 1.0
    return 1 - (1.43 * b - 0.97 * b**2 - 0.03) * gm**0.04 * math.exp(-0.71 * gm**-1.38 * a**2.5)


def F3(g: Geometry) -> float:
    """Short chord correction of out-of-plane bending (alpha < 12)."""
    b, gm, a = g.beta, g.gamma, g.alpha
    if a >= 12:
        return 1.0
    return 1 - 0.55 * b**1.8 * gm**0.16 * math.exp(-0.49 * gm**-0.89 * a**1.8)


def F4(g: Geometry) -> float:
    """Short chord correction of a K joint's out-of-plane bending (alpha < 12)."""
    b, gm, a = g.beta, g.gamma, g.alpha
    if a >= 12:
        return 1.0
    return 1 - 1.07 * b**1.88 * math.exp(-0.16 * gm**-1.06 * a**2.4)


# ------------------------------------------------------------ the equations
def eq1(g):  # T/Y chord saddle, axial, chord ends fixed
    b, t, gm, s = g.beta, g.tau, g.gamma, math.sin(g.theta)
    return gm * t**1.1 * (1.11 - 3 * (b - 0.52) ** 2) * s**1.6


def eq3(g):  # T/Y brace saddle, axial
    b, t, gm, a, s = g.beta, g.tau, g.gamma, g.alpha, math.sin(g.theta)
    return 1.3 + gm * t**0.52 * a**0.1 * (0.187 - 1.25 * b**1.1 * (b - 0.96)) * s ** (
        2.7 - 0.01 * a
    )


def eq5(g):  # T/Y chord saddle, axial, general fixity
    b, t, a = g.beta, g.tau, g.alpha
    C1 = 2 * (g.C - 0.5)
    return eq1(g) + C1 * (0.8 * a - 6) * t * b**2 * (1 - b**2) ** 0.5 * math.sin(2 * g.theta) ** 2


def eq6(g):  # T/Y chord crown, axial, general fixity
    b, t, gm, a, s = g.beta, g.tau, g.gamma, g.alpha, math.sin(g.theta)
    C2 = g.C / 2
    return gm**0.2 * t * (2.65 + 5 * (b - 0.65) ** 2) + t * b * (C2 * a - 3) * s


def eq7(g):  # T/Y brace crown, axial, general fixity
    b, t, gm, a = g.beta, g.tau, g.gamma, g.alpha
    C3 = g.C / 5
    return 3 + gm**1.2 * (0.12 * math.exp(-4 * b) + 0.011 * b**2 - 0.045) + b * t * (C3 * a - 1.2)


def eq8(g):  # chord crown, in-plane bending
    b, t, gm, s = g.beta, g.tau, g.gamma, math.sin(g.theta)
    return 1.45 * b * t**0.85 * gm ** (1 - 0.68 * b) * s**0.7


def eq9(g):  # brace crown, in-plane bending
    b, t, gm, s = g.beta, g.tau, g.gamma, math.sin(g.theta)
    return 1 + 0.65 * b * t**0.4 * gm ** (1.09 - 0.77 * b) * s ** (0.06 * gm - 1.16)


def eq10(g):  # T/Y chord saddle, out-of-plane bending
    b, t, gm, s = g.beta, g.tau, g.gamma, math.sin(g.theta)
    return gm * t * b * (1.7 - 1.05 * b**3) * s**1.6


def _brace_opb(g):  # the brace saddle's factor on the chord's (eqs. 11, 17, 24)
    b, t, gm = g.beta, g.tau, g.gamma
    return t**-0.54 * gm**-0.05 * (0.99 - 0.47 * b + 0.08 * b**4)


def eq12(g):  # X chord saddle, balanced axial
    b, t, gm, s = g.beta, g.tau, g.gamma, math.sin(g.theta)
    return 3.87 * gm * t * b * (1.10 - b**1.8) * s**1.7


def eq13(g):  # X chord crown, balanced axial
    b, t, gm, s = g.beta, g.tau, g.gamma, math.sin(g.theta)
    return gm**0.2 * t * (2.65 + 5 * (b - 0.65) ** 2) - 3 * t * b * s


def eq14(g):  # X brace saddle, balanced axial
    b, t, gm, s = g.beta, g.tau, g.gamma, math.sin(g.theta)
    return 1 + 1.9 * gm * t**0.5 * b**0.9 * (1.09 - b**1.7) * s**2.5


def eq15(g):  # X brace crown, balanced axial
    b, gm = g.beta, g.gamma
    return 3 + gm**1.2 * (0.12 * math.exp(-4 * b) + 0.011 * b**2 - 0.045)


def eq16(g):  # X chord saddle, balanced out-of-plane bending
    b, t, gm, s = g.beta, g.tau, g.gamma, math.sin(g.theta)
    return gm * t * b * (1.56 - 1.34 * b**4) * s**1.6


def eq20(g, other: Geometry):  # K chord, balanced axial (gap joint)
    b, t, gm, s = g.beta, g.tau, g.gamma, math.sin(g.theta)
    s2 = math.sin(other.theta)
    smax, smin = max(s, s2), min(s, s2)
    bmax, bmin = max(b, other.beta), min(b, other.beta)
    return (
        t**0.9
        * gm**0.5
        * (0.67 - b**2 + 1.16 * b)
        * s
        * (smax / smin) ** 0.30
        * (bmax / bmin) ** 0.30
        * (1.64 + 0.29 * b**-0.38 * math.atan(8 * g.zeta))
    )


def eq21(g, other: Geometry, C: float = 0.0):  # K brace, balanced axial (C 0: gap)
    b, t, gm, s = g.beta, g.tau, g.gamma, math.sin(g.theta)
    th_max, th_min = max(g.theta, other.theta), min(g.theta, other.theta)
    return (
        1
        + (1.97 - 1.57 * b**0.25) * t**-0.14 * s**0.7 * eq20(g, other)
        + math.sin(th_max + th_min) ** 1.8
        * (0.131 - 0.084 * math.atan(14 * g.zeta + 4.2 * b))
        * C
        * b**1.5
        * gm**0.5
        * t**-1.22
    )


def eq23(g, other: Geometry):  # K chord saddle by brace A, unbalanced out-of-plane bending
    x = 1 + g.zeta * math.sin(g.theta) / g.beta
    bmax = max(g.beta, other.beta)
    gm = g.gamma
    return eq10(g) * (1 - 0.08 * (other.beta * gm) ** 0.5 * math.exp(-0.8 * x)) + eq10(other) * (
        1 - 0.08 * (g.beta * gm) ** 0.5 * math.exp(-0.8 * x)
    ) * (2.05 * bmax**0.5 * math.exp(-1.3 * x))


# ---------------------------------------------------------------- the joints
def ty(g: Geometry) -> tuple[Scf, Scf]:
    """T/Y joint, general chord-end fixity (Table B-1: eqs. 5, 6, 3, 7, 8 - 11; the
    saddles' short chord corrections F2 and F3)."""
    f2, f3 = F2(g), F3(g)
    opb = eq10(g) * f3
    chord = Scf(AC=eq6(g), AS=eq5(g) * f2, MIP=eq8(g), MOP=opb)
    brace = Scf(AC=eq7(g), AS=eq3(g) * f2, MIP=eq9(g), MOP=_brace_opb(g) * opb)
    return chord, brace


def x(g: Geometry) -> tuple[Scf, Scf]:
    """X joint, balanced axial load and out-of-plane bending (Table B-2: eqs. 12 -
    17, 8, 9; the saddles' short chord corrections F2 and F3)."""
    f2, f3 = F2(g), F3(g)
    opb = eq16(g) * f3
    chord = Scf(AC=eq13(g), AS=eq12(g) * f2, MIP=eq8(g), MOP=opb)
    brace = Scf(AC=eq15(g), AS=eq14(g) * f2, MIP=eq9(g), MOP=_brace_opb(g) * opb)
    return chord, brace


def k(g: Geometry, other: Geometry) -> tuple[Scf, Scf]:
    """K gap joint, brace g with its neighbour other (Table B-3: balanced axial
    eqs. 20, 21 at crown and saddle alike, in-plane bending eqs. 8, 9, unbalanced
    out-of-plane bending eqs. 23, 24 with F4)."""
    ax_c, ax_b = eq20(g, other), eq21(g, other)
    opb = eq23(g, other) * F4(g)
    chord = Scf(AC=ax_c, AS=ax_c, MIP=eq8(g), MOP=opb)
    brace = Scf(AC=ax_b, AS=ax_b, MIP=eq9(g), MOP=_brace_opb(g) * opb)
    return chord, brace


def gap(D: float, d_a: float, theta_a: float, d_b: float, theta_b: float) -> float:
    """The gap between two braces on the same side of a chord whose axes meet on
    the chord's axis (no eccentricity); negative: they overlap."""
    return (
        D / 2 * (1 / math.tan(theta_a) + 1 / math.tan(theta_b))
        - d_a / (2 * math.sin(theta_a))
        - d_b / (2 * math.sin(theta_b))
    )


# ------------------------------------------------------------ classification
def classify(own, same_side, other_side) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The K, X and Y fractions of a brace's axial force (Figure B-1): own is the
    force the brace puts on the chord across it (its axial force times the sine of
    its angle, positive pulling away), same_side and other_side the same of the
    other braces in its plane. Forces of the other sign balance it: on its side of
    the chord as a K joint, through the chord as an X joint; the rest is Y. Works on
    numbers or arrays (a time series)."""
    own = np.asarray(own, float)

    def balancing(forces):
        total = np.zeros_like(own)
        for f in forces:
            f = np.asarray(f, float)
            total = total + np.where(np.sign(f) == -np.sign(own), np.abs(f), 0.0)
        return total

    k_force, x_force = balancing(same_side), balancing(other_side)
    size = np.abs(own)
    available = k_force + x_force
    with np.errstate(divide="ignore", invalid="ignore"):
        balanced = np.where(size > 0, np.minimum(1.0, available / size), 0.0)
        share_k = np.where(available > 0, k_force / available, 0.0)
    fk = balanced * share_k
    fx = balanced * (1 - share_k)
    return fk, fx, 1 - fk - fx


def mixed(parts: list[tuple[np.ndarray, Scf]]) -> Scf:
    """The axial SCFs mixed by the fractions; the bending ones of the first part."""
    first = parts[0][1]
    ac = sum(f * s.AC for f, s in parts)
    as_ = sum(f * s.AS for f, s in parts)
    return Scf(AC=ac, AS=as_, MIP=first.MIP, MOP=first.MOP)
