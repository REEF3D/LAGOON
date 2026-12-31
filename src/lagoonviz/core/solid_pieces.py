# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""What the solid builder's templates share (``core.solid_templates`` and
``core.solid_structures``): a piece, the checks, the standard ogee crest, noses of piers,
and the room a case has for a structure. NumPy only."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Piece:
    """A piece of a template: a part's name, operation, shape, values and the rest."""

    name: str
    operation: str
    shape: str
    values: dict
    options: dict


def piece(name: str, operation: str, shape: str, /, turn=None, copies=1, step=None, **values):
    options: dict = {}
    if turn is not None and any(turn):
        options["turn"] = tuple(turn)
    if copies > 1:
        options |= {"copies": copies, "step": tuple(step)}
    return Piece(name, operation, shape, values, options)


def box(name, operation, x, y, z, **options):
    return piece(
        name,
        operation,
        "box",
        **{"x1": x[0], "x2": x[1], "y1": y[0], "y2": y[1], "z1": z[0], "z2": z[1]},
        **options,
    )


def want(true: bool, text: str) -> None:
    if not true:
        raise ValueError(text)


def rounded(points) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for x, z in points:
        p = (round(float(x), 9), round(float(z), 9))
        if not out or p != out[-1]:
            out.append(p)
    return out


def nose(kind: str, x1: float, x2: float, y1: float, t: float) -> list[tuple[float, float]]:
    """A pier's plan between x1 and x2, t thick from y1: its nose upstream."""
    half = 0.5 * t
    want(x2 - x1 > half, "the piers must be longer than half their thickness")
    if kind == "square":
        start = [(x1, y1 + t), (x1, y1)]
    elif kind == "pointed":
        start = [(x1 + half, y1 + t), (x1, y1 + half), (x1 + half, y1)]
    else:
        angle = np.linspace(0.5 * math.pi, 1.5 * math.pi, 25)
        x, y = x1 + half + half * np.cos(angle), y1 + half + half * np.sin(angle)
        start = list(zip(x.tolist(), y.tolist(), strict=True))
    return rounded([*start, (x2, y1), (x2, y1 + t)])


# ------------------------------------------------------------------ the ogee crest
#: the standard crest (WES) for a deep approach and a vertical face, in design heads: the
#: three arcs before the crest, each (centre x, centre z, radius, x where it begins), the
#: first one upright; and K and n of xⁿ = K Hⁿ⁻¹ y behind it
ARCS = (
    (-0.2418, -0.1360, 0.04, -0.2818),
    (-0.105, -0.219, 0.2, -0.276),
    (0.0, -0.5, 0.5, -0.175),
)
CREST_K, CREST_N = 2.0, 1.85
#: the crest's upright face: how far before the crest, and how far below it that begins
FACE = (0.2818, 0.1360)
#: corners of a long curve
CURVE = 32


def crest_curve(foot: float, crest: float, head: float, slope: float):
    """An ogee weir from the foot of its upright face to where its slope begins, (along
    the flow from the crest, level), and that x, or None when the floor comes before."""
    want(head > 0, "the design head must be larger than 0")
    want(
        crest - foot > FACE[1] * head,
        f"the crest must be more than {FACE[1] * head:.4g} m above the foot",
    )
    want(slope > 0, "the slope behind the crest must be larger than 0")
    high = crest - foot
    points = [(-FACE[0] * head, foot)]
    ends = [arc[3] for arc in ARCS[1:]] + [0.0]
    for (cx, cz, r, begin), end in zip(ARCS, ends, strict=True):
        a, b = (math.acos(max(-1.0, min(1.0, (x - cx) / r))) for x in (begin, end))
        for t in np.linspace(a, b, 9)[: None if end == 0.0 else -1]:
            points.append(((cx + r * math.cos(t)) * head, crest + (cz + r * math.sin(t)) * head))
    points[-1] = (0.0, crest)
    # y = xⁿ / (K Hⁿ⁻¹): as steep as the slope at x_t
    n, k = CREST_N, CREST_K * head ** (CREST_N - 1.0)
    xt = (k / (n * slope)) ** (1.0 / (n - 1.0))
    xe = min(xt, (k * high) ** (1.0 / n))  # (the floor may come before)
    x = xe * np.linspace(0.0, 1.0, CURVE + 1)[1:]
    points += list(zip(x.tolist(), (crest - x**n / k).tolist(), strict=True))
    if high - xe**n / k <= 1e-9 * high:
        points[-1] = (points[-1][0], foot)
        return points, None
    return points, xe


def ogee_profile(foot: float, crest: float, head: float, slope: float, toe: float):
    """The cross-section of an ogee weir, (along the flow from the crest axis, level): the
    vertical face, the arcs up to the crest, the curve of the falling nappe down to where
    it is as steep as the slope (``slope`` across per one down), the slope, and an arc of
    radius ``toe`` that turns it into the floor."""
    want(toe >= 0, "the radius at the toe cannot be negative")
    points, xe = crest_curve(foot, crest, head, slope)
    if xe is None:
        return rounded(points)
    left = points[-1][1] - foot
    end = xe + slope * left
    if toe > 0:
        angle = math.atan(1.0 / slope)
        size = math.hypot(slope, 1.0)
        reach = toe * math.tan(0.5 * angle)  # from the corner to where the arc begins
        want(
            reach <= left * size,
            f"the radius at the toe is at most {left * size / math.tan(0.5 * angle):.4g} m here",
        )
        turn = angle * np.linspace(1.0, 0.0, CURVE // 2 + 1)
        points += list(
            zip(end + reach - toe * np.sin(turn), foot + toe * (1.0 - np.cos(turn)), strict=True)
        )
    else:
        points.append((end, foot))
    return rounded(points)


@dataclass(frozen=True)
class Room:
    """What the usual sizes of a template go by: the domain, the still water, and the plan
    it is to have (xa, xb, ya, yb; ``given``: drawn, not chosen by the domain)."""

    x0: float
    x1: float
    z0: float
    water: float
    #: how high a structure that stands out of the water reaches
    top: float
    xa: float
    xb: float
    ya: float
    yb: float
    given: bool
    two_d: bool

    @property
    def deep(self) -> float:
        return self.water - self.z0

    @property
    def wide(self) -> float:
        return self.yb - self.ya

    @property
    def middle(self) -> tuple[float, float]:
        return 0.5 * (self.xa + self.xb), 0.5 * (self.ya + self.yb)
