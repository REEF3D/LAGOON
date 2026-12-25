# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""People, cars and flotsam for the Sea and Harbour looks, as triangles in metres: they show
how large things are. Drawn, not computed; none of them is in the run.

Each stands at the origin with its front along x and z up. NumPy only.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from lagoonviz.core.scenery import Builder, Solids

#: how people are dressed: jacket, trousers, hair or cap, skin (linear light)
LOOKS = (
    ((0.300, 0.050, 0.042), (0.030, 0.040, 0.075), (0.045, 0.028, 0.018), (0.46, 0.27, 0.19)),
    ((0.040, 0.075, 0.140), (0.050, 0.048, 0.045), (0.28, 0.17, 0.065), (0.50, 0.31, 0.23)),
    ((0.480, 0.330, 0.060), (0.028, 0.032, 0.045), (0.030, 0.030, 0.032), (0.33, 0.18, 0.11)),
    ((0.060, 0.115, 0.070), (0.150, 0.120, 0.080), (0.060, 0.035, 0.020), (0.48, 0.29, 0.21)),
    ((0.42, 0.42, 0.40), (0.045, 0.065, 0.110), (0.17, 0.08, 0.030), (0.50, 0.32, 0.24)),
    ((0.045, 0.045, 0.050), (0.070, 0.068, 0.066), (0.40, 0.39, 0.37), (0.14, 0.070, 0.042)),
)
#: ways to stand, and pictures of a stride (two steps, so long [m])
STANDS, STRIDES, STRIDE = 2, 12, 1.42
#: how fast people walk [m/s]
WALKS = 1.3

#: the cars' shapes: (x, top) from the front to the back, half the width, and their paints
_CARS = {
    "hatchback": (
        [
            (2.02, 0.62),
            (1.92, 0.76),
            (1.05, 0.93),
            (0.35, 1.40),
            (-0.30, 1.47),
            (-1.25, 1.42),
            (-1.80, 1.02),
            (-1.95, 0.80),
            (-2.00, 0.55),
        ],
        0.88,
    ),  # fmt: skip
    "estate": (
        [
            (2.30, 0.60),
            (2.20, 0.74),
            (1.20, 0.92),
            (0.45, 1.39),
            (-0.30, 1.46),
            (-1.75, 1.42),
            (-2.15, 1.00),
            (-2.28, 0.80),
            (-2.32, 0.55),
        ],
        0.91,
    ),  # fmt: skip
    "van": (
        [
            (2.50, 0.75),
            (2.42, 1.00),
            (1.85, 1.22),
            (1.15, 1.92),
            (0.60, 1.98),
            (-2.30, 1.98),
            (-2.46, 1.60),
            (-2.50, 0.90),
            (-2.52, 0.60),
        ],
        0.98,
    ),  # fmt: skip
}
CARS = tuple(_CARS)
PAINTS = (
    (0.52, 0.53, 0.53),
    (0.20, 0.21, 0.225),
    (0.022, 0.024, 0.028),
    (0.28, 0.022, 0.020),
    (0.030, 0.075, 0.180),
)
#: what floats about: how deep it lies in the water, and how high its middle is on land [m]
FLOTSAM = {
    "plank": (0.03, 0.03),
    "branch": (0.06, 0.05),
    "log": (0.12, 0.13),
    "crate": (0.14, 0.0),
    "pallet": (0.07, 0.0),
    "barrel": (0.10, 0.29),
    "bin": (0.16, 0.28),
}


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _loft(b: Builder, middles, wide, deep, colour, detail="canvas", sides: int = 8, across=None):
    """A round body through ``middles`` (n, 3), so ``wide`` (across) and ``deep`` there."""
    p = np.asarray(middles, float)
    way = _unit(np.gradient(p, axis=0))
    u = np.asarray((0.0, 1.0, 0.0) if across is None else across, float)
    u = _unit(u - (way @ u)[:, None] * way)
    v = np.cross(way, u)
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    wide, deep = (
        np.broadcast_to(np.asarray(w, float), len(p))[:, None, None] for w in (wide, deep)
    )
    c, s = np.cos(a)[None, :, None], np.sin(a)[None, :, None]
    ring = p[:, None] + wide * c * u[:, None] + deep * s * v[:, None]
    n = _unit(c * u[:, None] / np.maximum(wide, 1e-3) + s * v[:, None] / np.maximum(deep, 1e-3))
    e = np.roll(np.arange(sides), -1)
    for shape, out in ((ring, n),):
        one = np.stack([shape[:-1], shape[:-1][:, e], shape[1:][:, e]], 2).reshape(-1, 3, 3)
        two = np.stack([shape[:-1], shape[1:][:, e], shape[1:]], 2).reshape(-1, 3, 3)
        n1 = np.stack([out[:-1], out[:-1][:, e], out[1:][:, e]], 2).reshape(-1, 3, 3)
        n2 = np.stack([out[:-1], out[1:][:, e], out[1:]], 2).reshape(-1, 3, 3)
        b.add(np.concatenate([one, two]), colour, detail, np.concatenate([n1, n2]))
    for k, sign in ((0, -1.0), (-1, 1.0)):  # its ends
        fan = np.stack([np.broadcast_to(p[k], (sides, 3)), ring[k], ring[k][e]], 1)
        b.add(fan, colour, detail, np.broadcast_to(sign * way[k], fan.shape))


def _ball(b: Builder, middle, r, colour, detail="canvas", sides: int = 9, low=-1.0, high=1.0):
    """An ellipsoid of half axes ``r``, or its part from ``low`` to ``high`` (of 1)."""
    t = np.linspace(np.arcsin(low), np.arcsin(high), 7)
    p = np.zeros((len(t), 3)) + middle
    p[:, 2] += r[2] * np.sin(t)
    w = np.maximum(np.cos(t), 0.02)
    _loft(b, p, r[1] * w, r[0] * w, colour, detail, sides)


@lru_cache(maxsize=256)
def person(look: int, way: int) -> Solids:
    """Someone 1.75 m tall. ``way``: 0 to STANDS - 1 stands, from there on the pictures of a
    stride (:data:`STRIDES`)."""
    jacket, trousers, hair, skin = LOOKS[look % len(LOOKS)]
    b = Builder()
    walks = way >= STANDS
    phase = 2 * np.pi * (way - STANDS) / STRIDES if walks else 0.0
    thigh, shin = 0.42, 0.42
    feet, legs = [], []
    for side in (1, -1):
        f = phase + (0 if side > 0 else np.pi)
        if walks:
            hip = 0.44 * np.sin(f) + 0.04
            knee = 0.10 + 0.85 * max(np.cos(f), 0.0) ** 1.4  # bent while it swings forward
        else:
            hip, knee = (0.03, 0.05) if side > 0 or way == 0 else (0.14, 0.24)
        a = np.array([0.0, 0.085 * side, 0.90])
        k = a + thigh * np.array([np.sin(hip), 0.012 * side, -np.cos(hip)])
        e = k + shin * np.array([np.sin(hip - knee), 0.0, -np.cos(hip - knee)])
        legs.append((a, k, e, hip - knee))
        feet.append(e[2])
    drop = min(feet) - 0.075
    for (a, k, e, turned), side in zip(legs, (1, -1), strict=True):
        a, k, e = (q - (0, 0, drop) for q in (a, k, e))
        line = [a, 0.5 * (a + k), k, 0.45 * k + 0.55 * e, e]
        _loft(b, line, [0.088, 0.078, 0.060, 0.056, 0.047], [0.092, 0.084, 0.062, 0.062, 0.047],
              trousers)  # fmt: skip
        tip = 0.5 * min(turned, 0.0) if walks else 0.0
        toe = e + 0.17 * np.array([np.cos(tip), 0.10 * side, 0.7 * np.sin(tip)]) - (0, 0, 0.040)
        heel = e - (0.07, 0, 0.035)
        _loft(b, [heel, 0.5 * (heel + toe), toe], [0.038, 0.047, 0.036], [0.040, 0.038, 0.022],
              (0.035, 0.032, 0.030), sides=6)  # fmt: skip
    up = np.array([0.0, 0.0, -drop])
    lean = 0.05 if walks else 0.0
    z = np.array([0.80, 0.90, 1.05, 1.22, 1.36, 1.44, 1.48])
    trunk = np.stack([lean * (z - 0.8), 0 * z, z], 1) + up
    _loft(b, trunk, [0.165, 0.175, 0.165, 0.185, 0.200, 0.150, 0.06],
          [0.105, 0.118, 0.112, 0.122, 0.112, 0.085, 0.05], jacket, sides=10)  # fmt: skip
    top = trunk[-1]
    _loft(b, [top - (0, 0, 0.02), top + (0.012, 0, 0.09)], 0.052, 0.052, skin, sides=7)
    head = top + (0.022, 0, 0.165)
    _ball(b, head, (0.098, 0.078, 0.118), skin)
    _ball(b, head + (-0.014, 0, 0.012), (0.102, 0.088, 0.122), hair, low=-0.15)
    for side in (1, -1):
        f = phase + (np.pi if side > 0 else 0)
        swing, bend = (0.42 * np.sin(f), 0.42) if walks else (0.02, 0.12)
        if way == 1 and side > 0:  # points at something
            swing, bend = 1.45, 0.05
        s = np.array([lean * 0.6, 0.200 * side, 1.395]) + up
        el = s + 0.29 * np.array([np.sin(swing), 0.13 * side, -np.cos(swing)])
        w = el + 0.25 * np.array([np.sin(swing + bend), -0.04 * side, -np.cos(swing + bend)])
        _loft(b, [s + (0, -0.03 * side, 0.02), s, 0.5 * (s + el), el, w],
              [0.050, 0.060, 0.053, 0.046, 0.036], [0.055, 0.064, 0.055, 0.047, 0.036],
              jacket, sides=7)  # fmt: skip
        _ball(b, w + 0.055 * _unit(w - el), (0.040, 0.030, 0.050), skin, sides=6)
    return b.solids()


@lru_cache(maxsize=32)
def car(shape: str, paint: int) -> Solids:
    """A parked car, its wheels on the ground."""
    line, half = _CARS[shape]
    colour = PAINTS[paint % len(PAINTS)]
    b = Builder()
    line = np.array(line)
    x, top = line.T
    belt = 0.90 if shape != "van" else 1.12
    rows = []
    for k, (at, high) in enumerate(line):
        narrow = 0.90 if k in (0, len(line) - 1) else 0.97 if k in (1, len(line) - 2) else 1.0
        w = half * narrow
        low = min(belt, high - 0.03)
        cabin = max(high - belt, 0.0)
        y = np.array([0.90, 0.99, 1.0, 0.985, 0.985 - 0.20 * min(cabin / 0.55, 1.0),
                      0.80 - 0.10 * min(cabin / 0.55, 1.0), 0.0]) * w  # fmt: skip
        z = np.array([0.20, 0.32, 0.55 * low + 0.1, low, max(high - 0.045, low + 0.005),
                      high - 0.008, high + 0.012])  # fmt: skip
        half_ring = np.stack([np.full(7, at), y, z], 1)
        rows.append(np.concatenate([half_ring, half_ring[-2::-1] * (1, -1, 1)]))
    p = np.array(rows)  # (stations, 13, 3)
    du, dv = np.gradient(p, axis=0), np.gradient(p, axis=1)
    n = _unit(np.cross(dv, du))
    n *= np.sign((n * (p - (0, 0, 0.6))).sum(-1, keepdims=True) + 1e-9)
    kinds: dict = {"body": ([], []), "glass": ([], [])}
    for i in range(len(p) - 1):
        steep = abs(top[i + 1] - top[i]) > 0.38 * abs(x[i + 1] - x[i])
        cabin = max(top[i], top[i + 1]) > belt + 0.2
        for j in range(12):
            side, over = j in (3, 8), j in (4, 5, 6, 7)
            glass = cabin and ((side and (shape != "van" or i < 4)) or (over and steep and i < 6))
            glass = glass and (min(top[i], top[i + 1]) > belt - 0.12)
            quad = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            faces, normals = kinds["glass" if glass else "body"]
            for t in ((0, 1, 2), (0, 2, 3)):
                faces.append([p[quad[q]] for q in t])
                normals.append([n[quad[q]] for q in t])
    b.add(np.array(kinds["body"][0]), colour, "gelcoat", np.array(kinds["body"][1]))
    b.add(np.array(kinds["glass"][0]), (0.018, 0.022, 0.025), "glass", np.array(kinds["glass"][1]))
    for end in (0, -1):  # front and back
        ring = p[end]
        c = ring.mean(0)
        b.add([(c, ring[k], ring[k + 1]) for k in range(12)], colour, "gelcoat")
        b.add([(c, ring[-1], ring[0])], colour, "gelcoat")
    b.box(-x[0] + 0.12, x[0] - 0.12, -0.86 * half, 0.86 * half, 0.17, 0.32, (0.012, 0.012, 0.013),
          bottom=True)  # fmt: skip
    axle = 0.62 * x[0]
    for at in (axle, -axle):
        for side in (1, -1):
            y0, y1 = side * (half - 0.20), side * (half + 0.012)
            b.tube((at, y0, 0.31), (at, y1, 0.31), 0.31, (0.014, 0.014, 0.015), 16)
            b.tube((at, y1, 0.31), (at, y1 + 0.006 * side, 0.31), 0.20, (0.30, 0.31, 0.32), 12)
    for side in (1, -1):
        y0, y1 = sorted((side * 0.56 * half, side * 0.88 * half))
        b.box(x[0] - 0.10, x[0] + 0.012, y0, y1, 0.56, 0.68, (0.62, 0.63, 0.62), "glass", True)
        b.box(x[-1] - 0.012, x[-1] + 0.12, y0, y1, 0.70, 0.86, (0.22, 0.010, 0.008), "glass", True)
    for at in (x[0] + 0.004, x[-1] - 0.004):
        b.box(at - 0.012, at + 0.012, -0.26, 0.26, 0.42, 0.53, (0.55, 0.55, 0.52), bottom=True)
    return b.solids()


@lru_cache(maxsize=16)
def flotsam(what: str) -> Solids:
    """One of :data:`FLOTSAM`, lying in the water with its long side along x: z is 0 where
    the water comes to."""
    b = Builder(41)
    r = b.random
    wood, pale = (0.165, 0.115, 0.070), (0.30, 0.225, 0.140)
    if what == "plank":
        b.box(-1.25, 1.25, -0.10, 0.10, -0.03, 0.018, pale, "boards", True)
        b.box(-0.9, 0.7, 0.13, 0.27, -0.028, 0.014, wood, "boards", True)
    elif what == "branch":
        x = np.linspace(-1.5, 1.4, 8)
        line = np.stack([x, 0.16 * np.sin(1.7 * x), 0.05 * np.sin(2.6 * x)], 1)
        _loft(b, line, np.linspace(0.060, 0.016, 8), np.linspace(0.060, 0.016, 8), wood, "bark", 6)
        for k in range(9):
            q = line[2 + k % 6]
            tip = q + r.uniform(0.35, 0.8) * _unit(
                (0.8, r.choice((-1, 1)) * 0.8, r.normal(0.1, 0.3))
            )
            _loft(b, [q, 0.5 * (q + tip) + (0, 0, 0.03), tip], [0.018, 0.013, 0.006],
                  [0.018, 0.013, 0.006], wood, "bark", 5)  # fmt: skip
    elif what == "log":
        x = np.linspace(-1.7, 1.7, 7)
        line = np.stack([x, 0.05 * np.sin(1.3 * x), 0 * x - 0.02], 1)
        _loft(b, line, 0.15 - 0.02 * x, 0.15 - 0.02 * x, wood, "bark", 10)
    elif what == "crate":
        b.box(-0.38, 0.38, -0.27, 0.27, -0.14, 0.27, pale, "boards", True)
        for z in (-0.06, 0.09, 0.22):
            b.box(-0.39, 0.39, -0.28, 0.28, z, z + 0.012, wood, "boards", True)
    elif what == "pallet":
        for y in np.linspace(-0.36, 0.36, 7):
            b.box(-0.6, 0.6, y - 0.045, y + 0.045, 0.045, 0.067, pale, "boards", True)
        for x in (-0.55, 0.0, 0.55):
            b.box(x - 0.05, x + 0.05, -0.4, 0.4, -0.05, 0.045, wood, "boards", True)
    elif what == "barrel":
        blue = (0.022, 0.085, 0.26)
        x = np.array([-0.44, -0.43, -0.15, 0.15, 0.43, 0.44])
        w = np.array([0.24, 0.285, 0.292, 0.292, 0.285, 0.24])
        _loft(b, np.stack([x, 0 * x, 0 * x + 0.17], 1), w, w, blue, "plain", 16)
    elif what == "bin":  # on its side
        green = (0.030, 0.070, 0.045)
        x = np.array([-0.50, -0.48, 0.45, 0.47])
        w = np.array([0.20, 0.23, 0.29, 0.29])
        _loft(b, np.stack([x, 0 * x, 0 * x + 0.10], 1), w * 1.1, w * 1.1, green, "plain", 4,
              across=(0, 1, 1))  # fmt: skip
        b.box(0.46, 0.52, -0.31, 0.31, -0.20, 0.42, green, "plain", True)
    else:
        raise ValueError(f"unknown flotsam {what!r}: {', '.join(FLOTSAM)}")
    return b.solids()


def frames(places, turn, scale=1.0) -> np.ndarray:
    """(n, 4, 4) of things at ``places`` (n, 3), turned about the vertical."""
    places, turn = np.asarray(places, float).reshape(-1, 3), np.asarray(turn, float)
    scale = np.broadcast_to(np.asarray(scale, float), len(places))
    out = np.zeros((len(places), 4, 4), np.float32)
    out[:, 0, 0] = out[:, 1, 1] = np.cos(turn) * scale
    out[:, 1, 0] = np.sin(turn) * scale
    out[:, 0, 1] = -out[:, 1, 0]
    out[:, 2, 2], out[:, 3, 3] = scale, 1.0
    out[:, :3, 3] = places
    return out
