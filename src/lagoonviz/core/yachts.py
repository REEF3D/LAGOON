# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The yachts of :mod:`lagoonviz.core.craft`: a sailing cruiser and a motor yacht of 12 m, no
make in particular, each in a few colours and in two versions, one to be seen from near and
one with little more than her outline for the many far off.

Hulls, roofs and covers are smooth bodies drawn through sections (:func:`_loft`); what a boat
has on deck stands on them: cockpit, wheels, winches, hatches, rigging, rails, fenders. NumPy
only; colours are linear light.
"""

from __future__ import annotations

import numpy as np

from lagoonviz.core.scenery import Builder, Solids

LONG, BEAM = 12.0, 3.8
_WHITE, _TEAK, _ALU = (0.74, 0.74, 0.72), (0.33, 0.215, 0.120), (0.52, 0.53, 0.54)
_WIRE, _BLACK, _GLASS = (0.30, 0.31, 0.32), (0.020, 0.021, 0.023), (0.012, 0.016, 0.020)
_ROPE = (0.42, 0.41, 0.37)
#: hull, stripe, canvas, paint under water of the drawn ones (4 and 5: with an engine only)
_COLOURS = (
    (_WHITE, (0.03, 0.07, 0.20), (0.030, 0.055, 0.150), (0.03, 0.04, 0.09)),
    (_WHITE, (0.30, 0.03, 0.03), (0.230, 0.030, 0.035), (0.16, 0.03, 0.03)),
    ((0.018, 0.034, 0.090), (0.62, 0.62, 0.60), (0.46, 0.43, 0.36), (0.15, 0.03, 0.03)),
    ((0.72, 0.71, 0.66), (0.04, 0.14, 0.10), (0.035, 0.120, 0.085), (0.02, 0.02, 0.025)),
    (_WHITE, (0.04, 0.05, 0.07), (0.060, 0.065, 0.075), (0.03, 0.04, 0.09)),
    ((0.030, 0.034, 0.042), (0.62, 0.62, 0.60), (0.070, 0.072, 0.078), (0.15, 0.03, 0.03)),
    (_WHITE, (0.33, 0.34, 0.35), (0.180, 0.185, 0.195), (0.02, 0.02, 0.025)),
    ((0.25, 0.022, 0.022), (0.62, 0.62, 0.60), (0.48, 0.45, 0.39), (0.02, 0.02, 0.025)),
    ((0.30, 0.32, 0.34), (0.03, 0.05, 0.10), (0.035, 0.038, 0.045), (0.03, 0.04, 0.09)),
    (_WHITE, (0.05, 0.15, 0.30), (0.060, 0.190, 0.330), (0.03, 0.04, 0.09)),
)


# ======================================================================== shapes
def _loft(b: Builder, p, colour, detail: str, outward=None, closed: bool = False) -> None:
    """A smooth surface through points (rows, columns, 3); its normals away from ``outward``
    (a point of each row, or None: the row's middle). ``colour``: one, or one a column strip."""
    p = np.asarray(p, float)
    along = np.gradient(p, axis=0)
    if closed:  # around: the first and the last column are the same
        ring = np.concatenate([p[:, -2:-1], p, p[:, 1:2]], axis=1)
        across = 0.5 * (ring[:, 2:] - ring[:, :-2])
    else:
        across = np.gradient(p, axis=1)
    n = np.cross(along, across)
    size = np.linalg.norm(n, axis=-1, keepdims=True)
    middle = p.mean(axis=1, keepdims=True) if outward is None else np.asarray(outward, float)
    out = p - np.broadcast_to(middle, p.shape)
    n = np.where(size > 1e-9, n / np.maximum(size, 1e-9), out)
    n = np.where((n * out).sum(-1, keepdims=True) < 0, -n, n)
    size = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where(size > 1e-4, n / np.maximum(size, 1e-9), (0.0, 0.0, 1.0))  # (a tip)
    colours = colour if isinstance(colour, list) else None
    for k in range(p.shape[1] - 1):
        q, m = p[:, k : k + 2], n[:, k : k + 2]
        corners = [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)]
        last = len(p) - 1
        points = np.stack([q[i : last + i, j] for i, j in corners], 1).reshape(-1, 3, 3)
        normals = np.stack([m[i : last + i, j] for i, j in corners], 1).reshape(-1, 3, 3)
        flat = np.linalg.norm(
            np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1
        )
        keep = flat > 1e-9
        if keep.any():
            one = colours[k] if colours else colour
            b.add(points[keep], one, detail, normals[keep])


def _shell(x, half, low, high, n: int, square: float = 0.45):
    """Points of a roof over sections at ``x``: ``half`` as wide, from ``low`` to ``high``, its
    corners round (``square`` 1: an ellipse, near 0: a box)."""
    t = np.linspace(0.0, np.pi, n)
    c, s = np.cos(t), np.sin(t)
    y = np.sign(c) * np.abs(c) ** square
    z = np.abs(s) ** square
    given = (np.asarray(v, float) for v in (x, half, low, high))
    x, half, low, high = (np.broadcast_to(v, np.shape(x)) for v in given)
    return np.stack(
        [np.repeat(x[:, None], n, 1), half[:, None] * y, low[:, None] + (high - low)[:, None] * z],
        -1,
    )


def _wire(b: Builder, points, r: float, colour, sides: int = 4, detail: str = "metal") -> None:
    points = [np.asarray(p, float) for p in points]
    for p, q in zip(points[:-1], points[1:], strict=True):
        b.tube(p, q, r, colour, sides, detail=detail)


def _smooth(x, a: float, c: float):
    t = np.clip((np.asarray(x, float) - a) / (c - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ======================================================================== hulls
class _Lines:
    """The lines of a hull: half its breadth and the deck's height along her, 0 at the stern to
    1 at the bow."""

    def __init__(self, sails: bool) -> None:
        self.sails = sails

    def half(self, s):
        s = np.asarray(s, float)
        aft = 1 - (0.17 if self.sails else 0.06) * ((0.42 - np.minimum(s, 0.42)) / 0.42) ** 2
        ahead = np.clip((s - 0.42) / 0.58, 0, 1)
        return 0.5 * BEAM * aft * (1 - ahead ** (2.5 if self.sails else 3.0)) + 0.02

    def deck(self, s):
        s = np.asarray(s, float)
        if self.sails:
            return 1.10 + 0.24 * s**2
        return 1.12 + 0.70 * _smooth(s, 0.15, 1.0)

    def x(self, s):
        return (np.asarray(s, float) - 0.5) * LONG

    def s(self, x):
        return np.asarray(x, float) / LONG + 0.5


def _hull(b: Builder, lines: _Lines, colours, near: bool) -> np.ndarray:
    """The hull's sides and stern; returns the edge of her deck (stations, 3) to port."""
    hull, stripe, _, bottom = colours
    s = np.unique(
        np.r_[np.linspace(0, 0.8, 17 if near else 6), np.linspace(0.8, 1, 13 if near else 5)]
    )
    half, deck = lines.half(s), lines.deck(s)
    line = half * (0.90 - 0.42 * _smooth(s, 0.45, 1.0))  # on the water, finer ahead
    draught = 0.42 * np.sin(np.pi * np.clip(0.10 + 0.90 * s, 0, 1)) ** 0.7 + 0.03
    up = np.array([0.0, 0.045, 0.10, 0.155, 0.35, 0.60, 0.86, 0.895, 1.0]) if near else np.array(
        [0.0, 0.10, 0.155, 0.60, 1.0]
    )  # fmt: skip
    down = np.array([-1.0, -0.8, -0.4]) if near else np.array([-0.9])
    rows = []
    for v in down:
        rows.append((line * np.sqrt(max(1 - v * v, 0.0)), draught * v))
    for v in up:
        rows.append((line + (half - line) * v**0.75, deck * v))
    y, z = (np.stack([row[k] for row in rows], 1) for k in (0, 1))
    # the bow nearly upright, the stern leaning in
    x = np.repeat(lines.x(s)[:, None], y.shape[1], 1)
    x -= _smooth(s, 0.86, 1.0)[:, None] * 0.30 * (1 - np.clip(z / deck[:, None], -0.6, 1))
    x += (1 - _smooth(s, 0.0, 0.08))[:, None] * 0.35 * np.clip(z / deck[:, None], 0, 1)
    port = np.stack([x, y, z], -1)
    n = len(down)
    paint = [bottom] * n
    if near:
        paint += [bottom, stripe, stripe, hull, hull, hull, stripe, hull]
        paint[n + 2] = hull
    else:
        paint += [stripe, hull, hull, hull]
    # (at the bow the sides face ahead as much as outwards)
    aft = lines.x(s) - 2.5 * _smooth(s, 0.8, 1.0)
    inner = np.stack([np.repeat(aft[:, None], y.shape[1], 1), 0 * y, 0 * z + 0.4], -1)
    for side in (1, -1):
        _loft(b, port * (1, side, 1), [np.array(c) for c in paint], "gelcoat", inner * (1, side, 1))
    bow = port[-1]
    for k in range(len(bow) - 1):  # the stem: a narrow round edge
        nose = (bow[k] + (0.025, 0, 0)) * (1, 0, 1), (bow[k + 1] + (0.025, 0, 0)) * (1, 0, 1)
        for side in (1, -1):
            b.quad(bow[k] * (1, side, 1), nose[0], nose[1], bow[k + 1] * (1, side, 1), paint[k],
                   "gelcoat")  # fmt: skip
    stern = port[0]
    for k in range(len(stern) - 1):
        b.quad(stern[k] * (1, -1, 1), stern[k], stern[k + 1], stern[k + 1] * (1, -1, 1),
               paint[k], "gelcoat")  # fmt: skip
    return port[:, -1]


def _deck(b: Builder, edge, well, colour, detail: str) -> None:
    """The deck between her edges, a little higher amidships, open over the cockpit ``well``
    (x from, x to, half as wide; None: none)."""
    x, y, z = edge.T
    if well is not None:
        more = np.array([v for v in well[:2] if x[0] < v < x[-1]])
        at = np.unique(np.r_[x, more])
        y, z = np.interp(at, x, y), np.interp(at, x, z)
        x = at
    for i in range(len(x) - 1):
        middle = 0.5 * (x[i] + x[i + 1])
        cuts = [(-1.0, 0.0), (0.0, 1.0)]
        if well is not None and well[0] < middle < well[1]:
            cuts = [(-1.0, -well[2]), (well[2], 1.0)]
        for low, high in cuts:
            p = []
            for k, v in ((i, low), (i + 1, low), (i + 1, high), (i, high)):
                w = v * y[k] if abs(v) in (0.0, 1.0) else v
                camber = 0.07 * (1 - (w / max(y[k], 1e-6)) ** 2)
                p.append((x[k], w, z[k] + camber))
            b.quad(*p, colour, detail)


# ======================================================================== on deck
def _rails(b: Builder, lines: _Lines, s, near: bool) -> None:
    """Stanchions with two wires, a pulpit at the bow and one at the stern."""
    x, y, z = lines.x(s), lines.half(s) * 0.95, lines.deck(s) + 0.02
    for side in (-1, 1):
        p = np.stack([x, side * y, z], 1)
        for q in p:
            b.tube(q, q + (0, 0, 0.62), 0.013, _ALU, 5 if near else 3, detail="metal")
        for up in (0.32, 0.61) if near else (0.61,):
            _wire(b, p + (0, 0, up), 0.0045 if near else 0.008, _WIRE, 3)
    if not near:
        return
    for up, r in ((0.63, 0.014), (0.34, 0.012)):  # around the bow, open at the stern
        t = np.linspace(-1, 1, 9)
        q = np.abs(t)
        ahead = lines.x(0.905) + (lines.x(1.0) - lines.x(0.905) + 0.05) * (1 - q**2.2)
        ring = np.stack([ahead, t * lines.half(0.905) * 0.95, lines.deck(0.95) + up + 0 * t], 1)
        _wire(b, ring, r, _ALU, 5)
    for side in (-1, 1):
        w = side * lines.half(0.02) * 0.93
        ring = [(lines.x(0.10), w, 1.72), (lines.x(0.025), w, 1.72),
                (lines.x(0.02), 0.45 * w, 1.72), (lines.x(0.02), 0.45 * w, 1.12)]  # fmt: skip
        _wire(b, ring, 0.014, _ALU, 5)


def _fenders(b: Builder, lines: _Lines, colour, seed: int) -> None:
    r = np.random.default_rng(seed)
    for side in (-1, 1):
        for s in (0.30, 0.50, 0.68):
            s = s + r.uniform(-0.03, 0.03)
            x, y, z = float(lines.x(s)), float(lines.half(s)) + 0.115, float(lines.deck(s))
            top = z - 0.42 + r.uniform(-0.08, 0.05)
            t = np.linspace(0, np.pi, 7)
            around = np.linspace(0, 2 * np.pi, 9)
            wide = 0.105 * np.sin(t).clip(1e-3) ** 0.45
            high = top - 0.30 + 0.32 * np.cos(t)
            wide, level = wide[:, None], np.repeat(high[:, None], 9, 1)
            p = [x + wide * np.cos(around), side * y + wide * np.sin(around), level]
            p = np.stack(p, -1)
            _loft(b, p, colour, "gelcoat", closed=True)
            _wire(
                b, [(x, side * y, top), (x, side * (y - 0.13), z + 0.35)], 0.006, _ROPE, 3, "canvas"
            )


def _wheel(b: Builder, x: float, y: float, z: float) -> None:
    t = np.linspace(0, 2 * np.pi, 17)
    ring = np.stack([np.full(17, x), y + 0.40 * np.cos(t), z + 0.78 + 0.40 * np.sin(t)], 1)
    _wire(b, ring, 0.016, _BLACK, 5, "canvas")
    for k in range(0, 16, 4):
        b.tube((x, y, z + 0.78), ring[k], 0.008, _ALU, 4, detail="metal")
    b.tube((x + 0.12, y, z), (x + 0.10, y, z + 0.92), 0.075, _WHITE, 8, 0.055, detail="gelcoat")


def _winch(b: Builder, x: float, y: float, z: float) -> None:
    b.tube((x, y, z), (x, y, z + 0.07), 0.075, _ALU, 9, 0.060, detail="metal")
    b.tube((x, y, z + 0.07), (x, y, z + 0.16), 0.050, _ALU, 9, 0.062, detail="metal")


def _hatch(b: Builder, x: float, z: float, wide: float) -> None:
    b.box(x - wide / 2, x + wide / 2, -wide / 2, wide / 2, z, z + 0.035, _ALU, "metal")
    w = wide / 2 - 0.035
    b.quad((x - w, -w, z + 0.04), (x + w, -w, z + 0.04), (x + w, w, z + 0.04), (x - w, w, z + 0.04),
           _GLASS, "glass")  # fmt: skip


def sailing(which: int, near: bool = True) -> Solids:
    """A cruiser with one mast, her sails stowed."""
    b = Builder(40 + which)
    lines, colours = _Lines(True), _COLOURS[which % len(_COLOURS)]
    canvas = np.array(colours[2])
    r = np.random.default_rng(70 + which)
    edge = _hull(b, lines, colours, near)
    well = (-5.3, -1.55, 0.98)
    wood = which % 3 != 1
    _deck(b, edge, well, _TEAK if wood else _WHITE, "teak" if wood else "gelcoat")
    if near:
        for side in (-1, 1):  # the toe rail
            _wire(b, edge * (1, side, 1) + (0, -0.02 * side, 0.02), 0.022, _ALU, 4)
    deck = 1.14
    # the cockpit: seats to both sides of a well, a table, coamings round
    x0, x1, w = well
    floor, seat = deck - 0.52, deck - 0.06
    b.box(x0, x1, -0.40, 0.40, floor - 0.02, floor, _TEAK, "teak")
    for side in (-1, 1):
        y = sorted((side * 0.40, side * w))
        b.box(x0, x1, y[0], y[1], floor, seat, _WHITE, "gelcoat")
        b.box(x0 + 0.1, x1 - 0.05, y[0] + 0.03, y[1] - 0.03, seat, seat + 0.015, _TEAK, "teak")
        x = np.linspace(x0 + 0.9, x1 + 0.1, 7)
        high = deck + 0.26 * _smooth(x, x0 + 0.9, x0 + 1.9)
        p = _shell(x, 0.13, deck - 0.05, high + 0.02, 7, 0.6) + (0, side * (w + 0.12), 0)
        _loft(
            b,
            p,
            _WHITE,
            "gelcoat",
            np.stack([x, 0 * x + side * (w + 0.12), 0 * x + deck], 1)[:, None],
        )
    b.quad(
        (x0, -w, floor),
        (x0, w, floor),
        (x0, w, deck + 0.05),
        (x0, -w, deck + 0.05),
        _WHITE,
        "gelcoat",
    )
    b.quad(
        (x1, -w, floor),
        (x1, w, floor),
        (x1, w, deck + 0.5),
        (x1, -w, deck + 0.5),
        _WHITE,
        "gelcoat",
    )
    # the coachroof with long windows, the way below
    x = np.linspace(-1.55, 3.35, 15 if near else 6)
    t = (x + 1.55) / 4.9
    half = np.minimum(1.18 - 0.62 * t**1.6, 0.80 * np.interp(x, edge[:, 0], edge[:, 1]))
    high = deck + 0.50 - 0.10 * t - 0.40 * _smooth(t, 0.66, 1.0) + 0.02
    roof = _shell(x, half, deck - 0.02, high, 15 if near else 7, 0.42)
    middle = np.stack([x, 0 * x, 0 * x + deck - 0.3], 1)[:, None]
    _loft(b, roof, _WHITE, "gelcoat", middle)
    x = np.linspace(-1.05, 2.25, 9 if near else 4)
    t = (x + 1.55) / 4.9
    half = np.minimum(1.18 - 0.62 * t**1.6, 0.80 * np.interp(x, edge[:, 0], edge[:, 1])) + 0.012
    tall = (deck + 0.50 - 0.10 * t - 0.40 * _smooth(t, 0.66, 1.0) + 0.02) - deck
    for side in (-1, 1):
        rows = []
        for share in (0.34, 0.80):
            v = share * (1.0 - 0.10 * (share > 0.5) * t)
            y = half * (1 - np.clip(v, 0, 0.98) ** (2 / 0.42)) ** (0.42 / 2)
            rows.append(np.stack([x, side * y, deck - 0.02 + v * tall], 1))
        _loft(b, np.stack(rows, 1), _GLASS, "glass", np.stack([x, 0 * x, 0 * x + deck], 1)[:, None])
    # mast, spreaders, boom, the sail in its cover
    foot, top = (
        np.array([0.95, 0.0, deck + 0.42]),
        np.array([0.70, 0.0, 17.0 + r.uniform(-1.2, 1.0)]),
    )
    b.tube(foot, top, 0.082, _ALU, 9 if near else 5, 0.055, detail="metal")
    knees = []
    for h, wide in ((0.36, 1.05), (0.67, 0.82)):
        at = foot + h * (top - foot)
        for side in (-1, 1):
            tip = at + (-0.28, side * wide, 0.06)
            b.tube(at, tip, 0.026, _ALU, 5, 0.016, detail="metal")
            knees.append(tip)
    boom_end = np.array([-3.55, 0.0, deck + 1.32])
    boom = np.array([0.86, 0.0, deck + 1.18])
    b.tube(boom, boom_end, 0.062, _ALU, 8 if near else 4, detail="metal")
    u = np.linspace(0, 1, 13 if near else 5)
    line = boom + u[:, None] * (boom_end + (0.25, 0, 0) - boom)
    tall = 0.50 - 0.27 * u + 0.018 * np.sin(23 * u + which) * near
    wide = 0.165 - 0.05 * u + 0.012 * np.sin(31 * u) * near
    a = np.linspace(0, 2 * np.pi, 11 if near else 6)
    sack = np.stack([np.repeat(line[:, :1], len(a), 1), wide[:, None] * np.sin(a),
                     line[:, 2:] + 0.03 + tall[:, None] * (0.5 - 0.5 * np.cos(a))], -1)  # fmt: skip
    _loft(b, sack, canvas, "canvas", closed=True)
    # the fore sail rolled on its stay, mostly in the cover's colour
    bow, head = np.array([5.72, 0.0, 1.42]), top - (0.0, 0.0, 1.0)
    u = np.linspace(0, 1, 22 if near else 4)
    line = bow + u[:, None] * (head - bow)
    wide = 0.030 + 0.050 * np.sin(np.pi * np.clip(0.12 + 0.80 * u, 0, 1)) * (1 - 0.35 * u)
    rolled = canvas if which % 5 in (0, 1, 3) else np.array((0.54, 0.53, 0.48))
    for k in range(len(u) - 1):
        lump = 1.0 + 0.07 * np.sin(2.1 * k + which)
        b.tube(line[k], line[k + 1], wide[k], rolled * lump, 8 if near else 4, wide[k + 1],
               detail="canvas")  # fmt: skip
    # the wires that hold her mast
    thin = 0.0045 if near else 0.008
    split = np.array([-4.3, 0.0, 4.2])
    _wire(b, [top, split], thin, _WIRE, 3)
    chains = 0.93 * np.interp(0.45, edge[:, 0], edge[:, 1])
    for side in (-1, 1):
        _wire(b, [split, (-5.75, side * 1.25, 1.12)], thin, _WIRE, 3)
        chain = (0.42, side * chains, 1.18)
        low, high = knees[(side + 1) // 2], knees[2 + (side + 1) // 2]
        _wire(b, [chain, low, high, foot + 0.985 * (top - foot)], thin, _WIRE, 3)
        _wire(b, [chain, foot + 0.36 * (top - foot)], thin, _WIRE, 3)
        if near:
            _wire(b, [low, foot + 0.66 * (top - foot)], thin, _WIRE, 3)
            _wire(b, [boom + 0.55 * (boom_end - boom) + (0, 0, 0.15), foot + 0.60 * (top - foot)],
                  0.003, _ROPE, 3)  # fmt: skip
    _rails(b, lines, np.array([0.10, 0.23, 0.36, 0.50, 0.64, 0.78, 0.905]) if near else
           np.array([0.10, 0.36, 0.64, 0.905]), near)  # fmt: skip
    # the spray hood over the way below
    x = np.linspace(-2.25, -0.95, 7 if near else 3)
    t = (x + 2.25) / 1.30
    high = deck + 1.22 - 0.10 * t - 0.62 * t**2.2
    hood = _shell(x, 1.10 - 0.05 * t, deck + 0.22, high, 13 if near else 7, 0.62)
    _loft(b, hood, canvas, "canvas", np.stack([x, 0 * x, 0 * x + deck + 0.2], 1)[:, None])
    if not near:
        return b.solids()
    x = np.linspace(-1.42, -1.05, 4)
    t = (x + 2.25) / 1.30
    pane = _shell(
        x, 1.115 - 0.05 * t, deck + 0.22, deck + 1.235 - 0.10 * t - 0.62 * t**2.2, 13, 0.62
    )
    for part in (pane[:, 3:6], pane[:, 7:10]):
        _loft(b, part, _GLASS, "glass", np.stack([x, 0 * x, 0 * x + deck], 1)[:, None])
    for side in (-1, 1):
        _wheel(b, -4.35, side * 0.62, floor)
        _winch(b, -2.2, side * (w + 0.13), deck + 0.27)
        _winch(b, -3.3, side * (w + 0.13), deck + 0.27)
        b.box(
            -3.0,
            -2.5,
            side * 0.02 - 0.15,
            side * 0.02 + 0.15,
            floor + 0.62,
            floor + 0.66,
            _TEAK,
            "teak",
        )
    b.box(-2.85, -2.65, -0.06, 0.06, floor, floor + 0.62, _WHITE, "gelcoat")
    _hatch(b, 1.75, deck + 0.44, 0.50)
    _hatch(b, 4.15, float(lines.deck(0.85)) + 0.05, 0.52)
    b.box(-1.5, -0.55, -0.34, 0.34, deck + 0.50, deck + 0.545, _GLASS, "glass")
    # lines, a vane on the mast's top, the anchor, a pennant
    _wire(b, [boom_end + (0.55, 0, 0), (-3.05, 0, deck + 0.1)], 0.010, _ROPE, 4, "canvas")
    _wire(b, [foot + (0, 0, 0.35), (-1.0, 0.30, deck + 0.56)], 0.007, _ROPE, 3, "canvas")
    _wire(b, [top, top + (0, 0, 0.42)], 0.006, _BLACK, 3)
    b.quad(
        top + (-0.22, 0, 0.34),
        top + (0.12, 0, 0.36),
        top + (0.12, 0, 0.38),
        top + (-0.22, 0, 0.44),
        _BLACK,
    )
    _wire(b, [(5.35, 0, 1.38), (6.06, 0, 1.36), (6.14, 0, 1.12), (5.92, 0, 0.92)], 0.026, _ALU, 5)
    if which % 3 == 0:  # a pennant at the stern
        staff = np.array([-5.72, 0.75, 1.15])
        b.tube(staff, staff + (-0.35, 0, 1.25), 0.011, _TEAK, 5)
        u = np.linspace(0, 1, 7)
        middle = 2.20 - 0.10 * u
        tall = 0.17 * (1 - 0.92 * u)
        x, y = -6.05 - 0.62 * u, 0.75 + 0.07 * np.sin(6 * u + 1) * u
        for low, high, colour in ((-1, -0.1, colours[1]), (-0.1, 1, (0.62, 0.62, 0.60))):
            p = [np.stack([x, y, middle + v * tall], 1) for v in (low, high)]
            for i in range(6):
                b.quad(p[0][i], p[0][i + 1], p[1][i + 1], p[1][i], colour, "canvas")
    if which % 2 == 0:  # a dome of a radar
        at = foot + 0.42 * (top - foot) + (0.30, 0, 0)
        b.tube(at, at + (0, 0, 0.16), 0.23, _WHITE, 12, 0.21, detail="gelcoat")
    _fenders(b, lines, (0.62, 0.62, 0.60) if which % 3 else (0.03, 0.05, 0.13), which)
    return b.solids()


def motor(which: int, near: bool = True) -> Solids:
    """A motor yacht with a saloon and a steering place on its roof."""
    b = Builder(40 + which)
    lines, colours = _Lines(False), _COLOURS[which % len(_COLOURS)]
    edge = _hull(b, lines, colours, near)
    deck = 1.16
    well = (-5.4, -3.35, 1.45)
    _deck(b, edge, well, _TEAK, "teak")
    floor = deck - 0.45
    b.box(*well[:2], -well[2], well[2], floor - 0.02, floor, _TEAK, "teak")
    for side in (-1, 1):
        w, rim = side * well[2], deck + 0.05
        b.quad((well[0], w, floor), (well[1], w, floor), (well[1], w, rim), (well[0], w, rim),
               _WHITE, "gelcoat")  # fmt: skip
    b.box(
        well[0] - 0.1, well[0] + 0.5, -1.3, 1.3, floor, floor + 0.42, (0.50, 0.48, 0.43), "canvas"
    )

    def house(
        x0: float, x1: float, w0: float, w1: float, low: float, tall: float, lean: float, band
    ):
        x = np.linspace(x0, x1, 15 if near else 6)
        t = (x - x0) / (x1 - x0)
        half = w0 + (w1 - w0) * t**1.5
        high = low + tall * (1 - _smooth(t, 1 - lean, 1.0) * 0.97) + 0.01
        middle = np.stack([x, 0 * x, 0 * x + low - 0.2], 1)[:, None]
        _loft(b, _shell(x, half, low, high, 15 if near else 7, 0.30), _WHITE, "gelcoat", middle)
        if near:
            b.quad(
                (x0, -w0, low),
                (x0, w0, low),
                (x0, w0, high[0]),
                (x0, -w0, high[0]),
                _GLASS,
                "glass",
            )
        keep = t < 1 - 0.55 * lean
        shell = _shell(x[keep], half[keep] + 0.014, low, low + (high[keep] - low), 41, 0.30)
        level = (shell[..., 2] - low) / np.maximum(high[keep] - low, 1e-6)[:, None]
        for side in (0, 1):
            ring = shell[:, :20] if side == 0 else shell[:, :20:-1]
            share = level[:, :20] if side == 0 else level[:, :20:-1]
            rows = [np.argmin(np.abs(share[0] - v)) for v in band]
            if rows[1] > rows[0]:
                part = ring[1:, rows[0] : rows[1] + 1]
                if len(part) > 1:
                    _loft(b, part, _GLASS, "glass", middle[keep][1:])
        # the wind screen
        ahead = np.linspace(1 - 0.85 * lean, 1 - 0.25 * lean, 5)
        xs = x0 + (x1 - x0) * ahead
        wide = w0 + (w1 - w0) * ahead**1.5
        top = low + tall * (1 - _smooth(ahead, 1 - lean, 1.0) * 0.97) + 0.03
        front = np.stack(
            [np.stack([xs, v * wide * 0.72, top], 1) for v in np.linspace(-1, 1, 7)], 1
        )
        _loft(b, front, _GLASS, "glass", np.stack([xs, 0 * xs, 0 * xs + low - 1.0], 1)[:, None])

    house(-3.35, 3.0, 1.42, 0.80, deck, 1.02, 0.42, (0.42, 0.90))
    house(-2.2, 1.15, 1.12, 0.92, deck + 0.98, 0.42, 0.45, (0.95, 0.96))
    b.box(-3.6, 0.2, -1.40, 1.40, deck + 0.98, deck + 1.04, _WHITE, "gelcoat", True)
    for side in (-1, 1):  # an arch with the antennas, a canopy between
        _wire(
            b,
            [(-3.3, side * 1.25, deck + 1.0), (-2.9, side * 1.15, deck + 2.35)],
            0.05,
            _WHITE,
            6,
            "gelcoat",
        )
        _wire(b, [(0.1, side * 1.05, deck + 1.3), (-0.1, side * 1.10, deck + 2.35)], 0.022, _ALU, 5)
    x = np.linspace(-3.1, 0.15, 6)
    p = _shell(x, 1.22, deck + 2.30, deck + 2.46, 9, 0.7)
    _loft(b, p, np.array(colours[2]), "canvas", np.stack([x, 0 * x, 0 * x + deck], 1)[:, None])
    if near:
        b.tube(
            (-2.95, 0, deck + 2.45),
            (-2.95, 0, deck + 2.62),
            0.26,
            _WHITE,
            12,
            0.22,
            detail="gelcoat",
        )
        for y in (-0.9, 0.9):
            _wire(b, [(-3.0, y, deck + 2.4), (-3.35, y, deck + 4.3)], 0.008, _WHITE, 4, "gelcoat")
        for y in (-0.55, 0.55):
            b.box(
                -1.5,
                -0.95,
                y - 0.25,
                y + 0.25,
                deck + 1.04,
                deck + 1.55,
                (0.52, 0.50, 0.45),
                "canvas",
            )
        for side in (-1, 1):  # port lights in the hull
            for x in (-0.6, 1.0, 2.5):
                s = float(lines.s(x))
                y = float(lines.half(s)) * (0.97 if x < 2 else 0.93) + 0.012
                z = float(lines.deck(s)) * 0.72
                u, w = x - 0.42, x + 0.42
                b.quad((u, side * y, z - 0.09), (w, side * (y - 0.03), z - 0.07),
                       (w, side * (y - 0.01), z + 0.09), (u, side * (y + 0.015), z + 0.09),
                       _GLASS, "glass")  # fmt: skip
        _fenders(b, lines, (0.03, 0.05, 0.13), which)
        _hatch(b, 4.0, float(lines.deck(lines.s(4.0))) + 0.05, 0.55)
    _rails(
        b,
        lines,
        np.array([0.45, 0.56, 0.67, 0.78, 0.905]) if near else np.array([0.45, 0.78]),
        near,
    )
    return b.solids()
