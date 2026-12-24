# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Yachts, wind turbines and fish cages in place of plain bodies, for the Harbour and Sea looks.

As the ships of :mod:`lagoonviz.core.scenery`: drawn over what REEF3D computed, moving as it
says, none of it in the run. A body becomes

* a **yacht**, sailing or motor, if it is a small slender hull; hers are its length, beam and
  place, and whether she has a mast;
* a **wind turbine** if it stands or floats in the water and carries nothing: the size of the
  rotor follows from that of the pile or floater (:func:`rotor_of`);
* a **fish cage** if it is a ring that floats: its pipes, rail, bird net and bridles.

NumPy only; colours are linear light.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lagoonviz.core.scenery import FLOOD, RED, WHITE, Builder, Solids, find_ships, pieces_of, rigid

#: what bodies can be drawn as here (and LAGOON's kayak, moved by a file, as itself)
KINDS = ("sailing yachts", "wind turbines", "fish cages")
#: yachts are so long [m]
YACHT_LENGTH = (4.0, 45.0)
#: the drawn yacht that all are scaled from [m]
LONG, BEAM = 12.0, 3.8
_GELCOAT, _TEAK, _ALU = (0.80, 0.80, 0.78), (0.36, 0.25, 0.15), (0.50, 0.51, 0.52)
_WIRE = (0.20, 0.21, 0.22)
#: hull, stripe, canvas of the drawn ones
_BOATS = (
    ((0.80, 0.80, 0.78), (0.03, 0.07, 0.20), (0.03, 0.06, 0.17)),
    ((0.80, 0.80, 0.77), (0.32, 0.03, 0.03), (0.26, 0.03, 0.04)),
    ((0.025, 0.045, 0.11), (0.70, 0.70, 0.68), (0.55, 0.52, 0.44)),
    ((0.80, 0.79, 0.74), (0.05, 0.16, 0.12), (0.04, 0.14, 0.10)),
)


@dataclass
class Thing:
    """A body found: its triangles, what is drawn away with them, and its rigid motion."""

    triangles: np.ndarray
    cargo: np.ndarray
    frame: np.ndarray  # (4, 4) from its frame to the world at the output it was found
    points: np.ndarray  # corners of the mesh that follow it, and
    at: np.ndarray  # where these are in its frame
    size: np.ndarray  # as wide in x and y, and as high

    def moved(self, points: np.ndarray) -> np.ndarray:
        """Its frame (4, 4) when the body mesh's points are these."""
        return rigid(self.at, np.asarray(points, float)[self.points])


# ======================================================================== yachts
def find_yachts(points, triangles, level: float):
    """The small hulls among the bodies, and for each its drawn boat: (hulls, which)."""
    hulls = find_ships(points, triangles, level, YACHT_LENGTH[0], (1.9, 9.0))
    hulls = [hull for hull in hulls if hull.length <= YACHT_LENGTH[1]]
    p, t = np.asarray(points, float), np.asarray(triangles)
    which = []
    for k, hull in enumerate(hulls):
        top = p[t[hull.cargo].ravel(), 2].max() if len(hull.cargo) else -np.inf
        sails = top - level > 0.55 * hull.length
        which.append(k % 4 if sails or not len(hull.cargo) else 4 + k % 2)
    return hulls, np.array(which, int)


def scaled(hull) -> np.ndarray:
    """(4, 4) from the drawn boat's frame to a hull's own."""
    s = hull.length / LONG
    return np.diag([s, hull.beam / BEAM, s, 1.0])


def yacht(which: int = 0) -> Solids:
    """A boat of :data:`LONG` by :data:`BEAM`, amidships on the water line, x to the bow: 0 to 3
    sail, 4 and 5 have an engine only."""
    b = Builder(40 + which)
    sails = which < 4
    hull, stripe, canvas = _BOATS[which % 4]
    _boat_hull(b, hull, stripe, fine=sails)
    if sails:
        _sailing(b, canvas)
    else:
        _motor(b, stripe)
    return b.solids()


def _half(s, fine: bool) -> np.ndarray:
    """Half the breadth at the deck along the boat, 0 at the stern to 1 at the bow."""
    s = np.asarray(s, float)
    aft = 0.5 * BEAM * (1 - (0.26 if fine else 0.08) * ((0.45 - np.minimum(s, 0.45)) / 0.45) ** 2)
    ahead = np.clip((s - 0.45) / 0.55, 0, 1)
    return aft * (1 - ahead ** (2.3 if fine else 2.8))


def _sheer(s, fine: bool) -> np.ndarray:
    """The deck's height over the water."""
    s = np.asarray(s, float)
    return (1.02 + 0.32 * s**2) if fine else (1.05 + 0.75 * s**2)


def _boat_hull(b: Builder, hull, stripe, fine: bool) -> None:
    s = np.unique(np.r_[np.linspace(0, 1, 25), 0.97, 0.985])
    rows = np.array([-0.45, -0.12, 0.06, 0.16, 0.45, 0.80, 1.0])
    # rake: the bow leans ahead, the stern slopes
    x = (s[:, None] - 0.5) * LONG - np.where(s > 0.8, (s - 0.8) / 0.2, 0)[:, None] * 0.75 * (
        1 - np.clip(rows, 0, 1)
    )
    high = _sheer(s, fine)[:, None] * rows
    full = np.interp(rows, [-0.45, 0.0, 0.45, 1.0], [0.0, 0.72, 0.93, 1.0])
    y = _half(s, fine)[:, None] * full
    left = np.stack([x, y, high], -1)
    colors = [stripe if k in (1, 2) else hull for k in range(len(rows) - 1)]
    colors[0] = (0.03, 0.05, 0.10)
    for side in (1, -1):
        p = left * (1, side, 1)
        n = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1))
        n *= np.where(n[..., 1:2] * side < 0, -1, 1)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
        for k, color in enumerate(colors):
            q, m = p[:, k : k + 2], n[:, k : k + 2]
            corners = [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)]
            points = np.stack([q[i : len(s) - 1 + i, j] for i, j in corners], 1)
            normals = np.stack([m[i : len(s) - 1 + i, j] for i, j in corners], 1)
            b.add(points.reshape(-1, 3, 3), color, "plain", normals.reshape(-1, 3, 3))
    # transom and deck
    a = left[0]
    for k in range(len(rows) - 1):
        b.quad(a[k] * (1, -1, 1), a[k], a[k + 1], a[k + 1] * (1, -1, 1), colors[k], "plain")
    top = left[:, -1]
    for i in range(len(s) - 1):
        color = _TEAK if fine and s[i] < 0.93 else _GELCOAT
        b.quad(top[i] * (1, -1, 1), top[i + 1] * (1, -1, 1), top[i + 1], top[i], color, "plain")
    # toe rail
    for i in range(len(s) - 1):
        for side in (1, -1):
            b.beam(top[i] * (1, side, 1), top[i + 1] * (1, side, 1), 0.05, 0.07, _ALU)


def _house(b: Builder, x0, x1, w0, w1, z0, z1, color, slope: float = 0.35, glass=True) -> None:
    """A coachroof: sloping sides, a front that leans back, long windows."""
    low = [(x0, -w0, z0), (x1, -w1, z0), (x1, w1, z0), (x0, w0, z0)]
    c = 0.80
    high = [(x0, -w0 * c, z1), (x1 - slope, -w1 * c, z1 - 0.06), (x1 - slope, w1 * c, z1 - 0.06),
            (x0, w0 * c, z1)]  # fmt: skip
    low, high = np.array(low, float), np.array(high, float)
    for k in range(4):
        j = (k + 1) % 4
        b.quad(low[k], low[j], high[j], high[k], color, "plain")
        if glass and k != 3:
            out = np.cross(low[j] - low[k], high[k] - low[k])
            out *= 0.012 / np.linalg.norm(out)

            def at(u, v, k=k, j=j, out=out):
                a, e = low[k] + u * (low[j] - low[k]), high[k] + u * (high[j] - high[k])
                return a + v * (e - a) + out

            b.quad(at(0.12, 0.35), at(0.88, 0.35), at(0.88, 0.78), at(0.12, 0.78),
                   (0.03, 0.04, 0.05), "glass")  # fmt: skip
    b.quad(*high, color, "plain")


def _sailing(b: Builder, canvas) -> None:
    deck = 1.12
    _house(b, -1.4, 3.1, 1.05, 0.62, deck, deck + 0.46, _GELCOAT, 0.9)
    b.box(-4.6, -1.5, -0.85, 0.85, deck - 0.04, deck + 0.02, (0.20, 0.16, 0.11), "plain")  # cockpit
    for side in (-1, 1):  # coamings
        b.box(-4.7, -1.4, side * 1.02 - 0.09, side * 1.02 + 0.09, deck, deck + 0.24, _GELCOAT,
              "plain")  # fmt: skip
    # the spray hood, the wheel
    for k in range(5):
        a, e = np.pi * k / 5, np.pi * (k + 1) / 5
        p = [(-1.0, 1.0 * np.cos(v), deck + 0.42 + 0.62 * np.sin(v)) for v in (a, e)]
        q = [(-1.95, 1.05 * np.cos(v), deck + 0.40 + 0.80 * np.sin(v)) for v in (a, e)]
        b.quad(q[0], q[1], p[1], p[0], canvas, "plain")
    t = np.linspace(0, 2 * np.pi, 13)
    ring = np.stack([np.full(13, -3.7), 0.48 * np.cos(t), deck + 0.72 + 0.48 * np.sin(t)], 1)
    for i in range(12):
        b.tube(ring[i], ring[i + 1], 0.022, _ALU, 5)
    b.tube((-3.62, 0, deck), (-3.62, 0, deck + 0.75), 0.06, _GELCOAT, 6)
    # mast, spreaders, boom with the sail under its cover
    foot, top = np.array([1.15, 0, deck + 0.4]), np.array([0.95, 0, 17.2])
    b.tube(foot, top, 0.085, _ALU, 8, 0.055)
    for h, w in ((0.40, 1.05), (0.70, 0.80)):
        at = foot + h * (top - foot)
        for side in (-1, 1):
            b.tube(at, at + (-0.15, side * w, 0.05), 0.03, _ALU, 5)
    boom = np.array([-3.4, 0, deck + 1.45])
    b.tube((1.0, 0, deck + 1.35), boom, 0.075, _ALU, 7)
    b.tube((0.95, 0, deck + 1.62), boom + (0.2, 0, 0.16), 0.20, canvas, 9, 0.13)
    # the rolled fore sail and the wires
    bow, stern = (0.485 * LONG, 0, 1.36), (-0.485 * LONG, 0, 1.05)
    b.tube(bow, top - (0, 0, 1.1), 0.085, (0.72, 0.71, 0.67), 7, 0.045)
    b.tube(stern, top, 0.014, _WIRE, 4)
    for side in (-1, 1):
        chain = np.array([0.7, side * 0.46 * BEAM, 1.12])
        for h, w in ((0.98, 1.05), (0.68, 0.0)):
            at = foot + h * (top - foot)
            if w:
                knee = foot + 0.40 * (top - foot) + (-0.15, side * w, 0.05)
                b.tube(chain, knee, 0.014, _WIRE, 4)
                b.tube(knee, at, 0.014, _WIRE, 4)
            else:
                b.tube(chain, at, 0.012, _WIRE, 4)
    _rail(b, True, np.linspace(0.03, 0.985, 11))


def _rail(b: Builder, fine: bool, s) -> None:
    """Stanchions and the wires between them."""
    x, y, z = (s - 0.5) * LONG, _half(s, fine) * 0.96, _sheer(s, fine)
    for side in (-1, 1):
        p = np.stack([x, side * y, z], 1)
        for q in p:
            b.tube(q, q + (0, 0, 0.62), 0.016, _WIRE, 4)
        for up in (0.32, 0.62):
            for i in range(len(p) - 1):
                b.tube(p[i] + (0, 0, up), p[i + 1] + (0, 0, up), 0.011, _WIRE, 4)


def _motor(b: Builder, stripe) -> None:
    deck = 1.15
    _house(b, -3.2, 2.9, 1.45, 0.85, deck, deck + 0.95, _GELCOAT, 1.5)
    _house(b, -2.6, 0.6, 1.10, 0.90, deck + 0.9, deck + 1.75, _GELCOAT, 1.0)
    b.box(-5.4, -3.3, -1.45, 1.45, deck - 0.05, deck + 0.02, _TEAK, "plain")
    b.box(-3.0, 0.1, -1.15, 1.15, deck + 1.78, deck + 1.88, stripe, "plain", True)
    b.tube((-2.4, 0, deck + 1.8), (-2.7, 0, deck + 3.2), 0.05, _GELCOAT, 6)
    b.box(-2.9, -2.3, -0.5, 0.5, deck + 2.6, deck + 2.75, _GELCOAT, "plain", True)
    _rail(b, False, np.linspace(0.45, 0.985, 8))


# ======================================================================== wind turbines
def clusters(p: np.ndarray, t: np.ndarray) -> list[np.ndarray]:
    """The bodies of a mesh as the triangles of each: pieces whose boxes touch are one."""
    pieces = pieces_of(p, t)
    boxes = [(p[t[own].ravel()].min(0), p[t[own].ravel()].max(0)) for own in pieces]
    near = 1e-3 * max(float(np.ptp(p, axis=0).max()), 1e-9)
    owner = list(range(len(pieces)))

    def root(k: int) -> int:
        while owner[k] != k:
            k = owner[k]
        return k

    if len(pieces) <= 600:
        for i, (a, b) in enumerate(boxes):
            for j in range(i):
                c, d = boxes[j]
                if (a <= d + near).all() and (c <= b + near).all():
                    owner[root(i)] = root(j)
    groups: dict = {}
    for k, own in enumerate(pieces):
        groups.setdefault(root(k), []).append(own)
    return [np.concatenate(v) for v in groups.values()]


def _thing(p, t, own, frame) -> Thing:
    index = np.unique(t[own])
    some = index[np.unique(np.linspace(0, len(index) - 1, 400).astype(int))]
    back = np.linalg.inv(frame)
    at = p[some] @ back[:3, :3].T + back[:3, 3]
    none = np.zeros(0, int)
    return Thing(none, none, frame, some, at, np.ptp(p[index], axis=0))


def find_towers(points, triangles, level: float) -> list[Thing]:
    """What can carry a wind turbine: bodies through the water's surface; the frame of each
    on the top of what stands highest near its middle."""
    p, t = np.asarray(points, float), np.asarray(triangles)
    out = []
    for own in clusters(p, t):
        q = p[np.unique(t[own])]
        low, high = q.min(0), q.max(0)
        if not low[2] < level < high[2]:
            continue
        middle = 0.5 * (low[:2] + high[:2])
        wide = float((high - low)[:2].max())
        top = q[q[:, 2] > high[2] - 0.02 * (high[2] - low[2]) - 1e-6]
        # of several columns as high the one nearest to the middle
        columns = clusters_of(top, 0.12 * wide)
        column = min(columns, key=lambda c: np.hypot(*(c.mean(0) - middle)))
        frame = np.eye(4)
        frame[:2, 3] = 0.5 * (column[:, :2].min(0) + column[:, :2].max(0))
        frame[2, 3] = high[2]
        out.append(_thing(p, t, own, frame))
    return out


def clusters_of(points: np.ndarray, reach: float) -> list[np.ndarray]:
    """Points seen from above, in groups with gaps of more than ``reach`` between them."""
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    some = np.unique(np.round(points[:, :2] / max(0.2 * reach, 1e-9)), axis=0) * 0.2 * reach
    links = cKDTree(some).sparse_distance_matrix(cKDTree(some), max(reach, 1e-9))
    n, which = connected_components(links, directed=False)
    return [some[which == k] for k in range(n)]


#: the largest rotor drawn [m]
MOST_ROTOR = 290.0


def rotor_of(thing: Thing) -> float:
    """The diameter [m] of the rotor a pile or floater of this size carries, after built and
    reference ones: a monopile of 10 m has 240 m, a floater 90 m wide too."""
    wide, high = float(thing.size[:2].max()), float(thing.size[2])
    return min(24.0 * wide if high > 1.7 * wide else 2.65 * wide, MOST_ROTOR)


def turbine(rotor: float) -> tuple[Solids, Solids, np.ndarray]:
    """(tower and nacelle, rotor, hub): on a base at 0, facing -x; the rotor in its own frame
    about the x axis, which goes at ``hub``."""
    b, s = Builder(5), rotor / 240.0
    grey, high = (0.60, 0.61, 0.61), 0.60 * rotor
    # a yellow foot with its platform, the tower in rings
    b.tube((0, 0, -0.2 * s), (0, 0, 7 * s), 4.95 * s, (0.62, 0.42, 0.02), 40)
    b.tube((0, 0, 7 * s), (0, 0, 7.5 * s), 7.4 * s, (0.30, 0.31, 0.32), 32)
    for a in np.linspace(0, 2 * np.pi, 25)[:-1]:
        at = np.array([7.2 * s * np.cos(a), 7.2 * s * np.sin(a), 7.5 * s])
        e = np.array([7.2 * s * np.cos(a + 0.262), 7.2 * s * np.sin(a + 0.262), 7.5 * s])
        b.tube(at, at + (0, 0, 1.2 * s), 0.05 * s, _WIRE, 4)
        b.tube(at + (0, 0, 1.2 * s), e + (0, 0, 1.2 * s), 0.05 * s, _WIRE, 4)
    levels = np.linspace(7.5 * s, high - 3.6 * s, 7)
    radii = np.linspace(4.7, 3.2, 7) * s
    for k in range(6):
        b.tube((0, 0, levels[k]), (0, 0, levels[k + 1]), radii[k], grey, 40, radii[k + 1])
        b.tube((0, 0, levels[k] - 0.05 * s), (0, 0, levels[k] + 0.12 * s), 1.012 * radii[k],
               (0.5, 0.51, 0.51), 40)  # fmt: skip
    b.box(
        -3.6 * s, 14.5 * s, -4.1 * s, 4.1 * s, high - 3.9 * s, high + 4.4 * s, grey, "plain", True
    )
    b.box(8 * s, 14.2 * s, -3.6 * s, 3.6 * s, high + 4.4 * s, high + 6.0 * s, (0.4, 0.41, 0.42))
    b.lamp((6 * s, 0, high + 7.0 * s), RED, 7.0 * max(s, 0.3))
    b.lamp((0, -5.2 * s, 9.5 * s), FLOOD, 4.0 * max(s, 0.3))
    hub = np.array([-8.2 * s, 0.0, high])
    b.tube((-7.4 * s, 0, high), (-3.6 * s, 0, high), 2.4 * s, grey, 24, 3.4 * s)
    return b.solids(), _rotor(rotor, s), hub


def _rotor(rotor: float, s: float) -> Solids:
    b = Builder(6)
    white, radius = (0.66, 0.67, 0.67), 0.5 * rotor
    # the hub's cap
    u = np.linspace(0, np.pi / 2, 7)
    for k in range(6):
        a, e = ((s * (1.6 - 5.2 * np.cos(v)), 0, 0) for v in (u[k], u[k + 1]))
        wide = max(3.2 * s * np.sin(u[k]), 0.02)
        b.tube(a, e, wide, white, 24, 3.2 * s * np.sin(u[k + 1]))
    # one blade along z: chord, thickness and twist over its length
    r = np.array([0.02, 0.05, 0.10, 0.16, 0.22, 0.30, 0.45, 0.60, 0.75, 0.88, 0.96, 0.995, 1.0])
    chord = np.array([5.2, 5.2, 5.4, 6.2, 6.6, 6.1, 4.9, 3.8, 2.9, 2.1, 1.5, 0.6, 0.15]) * s
    thick = np.array([1.0, 1.0, 0.8, 0.5, 0.36, 0.30, 0.25, 0.22, 0.20, 0.19, 0.18, 0.2, 0.3])
    twist = np.radians([15, 15, 14, 12, 10, 8, 5, 3, 1.5, 0.5, 0, 0, 0])
    v = np.linspace(0, 2 * np.pi, 17)
    c, h = np.cos(v), np.sin(v)
    rings = []
    for k in range(len(r)):
        flat = 0.5 * chord[k]
        y = flat * c + 0.20 * chord[k] * (1 - thick[k])  # (round at the root, a wing further out)
        x = 0.5 * chord[k] * thick[k] * h * (1 - 0.45 * (1 - thick[k]) * (c + 1) / 2)
        q = np.stack([x * np.cos(twist[k]) - y * np.sin(twist[k]),
                      x * np.sin(twist[k]) + y * np.cos(twist[k])], 1)  # fmt: skip
        bend = -0.02 * radius * r[k] ** 2  # bent to the wind before it is loaded
        rings.append(np.column_stack([q[:, 0] + bend, q[:, 1], np.full(17, r[k] * radius)]))
    blade = np.array(rings)
    n = np.cross(np.gradient(blade, axis=1), np.gradient(blade, axis=0))
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    corners = [(0, 0), (0, 1), (1, 1), (0, 0), (1, 1), (1, 0)]
    m, w = len(r) - 1, 16
    pts = np.stack([blade[i : m + i, j : w + j].reshape(-1, 3) for i, j in corners], 1)
    nrm = np.stack([n[i : m + i, j : w + j].reshape(-1, 3) for i, j in corners], 1)
    outer = pts[..., 2].mean(1) > 0.965 * radius
    for k in range(3):
        a = 2 * np.pi * k / 3
        turn = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        b.add(pts[~outer] @ turn.T, white, "plain", nrm[~outer] @ turn.T)
        b.add(pts[outer] @ turn.T, (0.45, 0.05, 0.03), "plain", nrm[outer] @ turn.T)
    return b.solids()


def turned(rotor: float, time: float, start: float = 0.0) -> float:
    """The rotor's angle [radians] at a time [s]: its tips go at 80 m/s."""
    return float((start + 2 * 80.0 / rotor * time) % (2 * np.pi))


# ======================================================================== fish cages
def find_cages(points, triangles, level: float) -> list[Thing]:
    """The floating rings among bodies; the frame of each in its middle on the water."""
    p, t = np.asarray(points, float), np.asarray(triangles)
    out = []
    for own in clusters(p, t):
        q = p[np.unique(t[own])]
        low, high = q.min(0), q.max(0)
        wide = high - low
        if not low[2] < level + 0.1 * wide[2] or high[2] < level or wide[0] < 3.0:
            continue
        middle = 0.5 * (low + high)
        away = np.hypot(*(q[:, :2] - middle[:2]).T)
        if not 0.8 < wide[0] / wide[1] < 1.25 or away.min() < 0.35 * wide[0]:
            continue  # no ring
        frame = np.eye(4)
        frame[:3, 3] = middle[0], middle[1], middle[2]
        thing = _thing(p, t, own, frame)
        thing.triangles = own
        out.append(thing)
    return out


def cage(wide: float) -> Solids:
    """A fish cage's floating collar, ``wide`` [m] across: two pipes, brackets with a rail, the
    bird net on its pole, buoys around, a lamp."""
    b = Builder(9)
    r, black = 0.5 * wide, (0.022, 0.023, 0.026)
    pipe = float(np.clip(0.0055 * wide, 0.08, 0.28))
    n = int(np.clip(round(np.pi * wide / 0.9), 48, 220))
    a = np.linspace(0, 2 * np.pi, n + 1)

    def ring(radius: float, z: float, thick: float, color, sides: int = 8) -> None:
        q = np.stack([radius * np.cos(a), radius * np.sin(a), np.full(n + 1, z)], 1)
        for i in range(n):
            b.tube(q[i], q[i + 1], thick, color, sides)

    inner = r - 3.2 * pipe - 0.35
    ring(r - pipe, 0, pipe, black)
    ring(inner, 0, pipe, black)
    ring(inner + 0.1, 1.05, 0.45 * pipe, black, 6)
    posts = int(np.clip(round(np.pi * wide / 2.4), 16, 90))
    turn = np.linspace(0, 2 * np.pi, posts + 1)[:-1]
    for v in turn:
        e = np.array([np.cos(v), np.sin(v), 0])
        b.beam(e * (inner - pipe), e * (r + 0.2 * pipe), 0.42, 2.5 * pipe, (0.05, 0.05, 0.055))
        b.tube(e * (inner + 0.1), e * (inner + 0.1) + (0, 0, 1.05), 0.6 * pipe, black, 6)
    # the bird net: a pole in the middle, lines to the rail and rings of net on them
    peak = np.array([0, 0, 1.05 + 0.105 * wide])
    b.tube((0, 0, -0.3), peak, 0.09, (0.6, 0.5, 0.1), 7)
    for v in np.linspace(0, 2 * np.pi, 25)[:-1]:
        e = np.array([np.cos(v), np.sin(v), 0]) * (inner + 0.1)
        way = np.array([peak * (1 - w) + (e + (0, 0, 1.05)) * w - (0, 0, 0.16 * wide * w * (1 - w))
                        for w in np.linspace(0, 1, 7)])  # fmt: skip
        for i in range(6):
            b.tube(way[i], way[i + 1], 0.018, (0.16, 0.18, 0.20), 4)
    for w in np.linspace(0.18, 0.86, 6):
        z = peak[2] * (1 - w) + 1.05 * w - 0.16 * wide * w * (1 - w)
        q = np.stack([w * inner * np.cos(a[::4]), w * inner * np.sin(a[::4]),
                      np.full(len(a[::4]), z)], 1)  # fmt: skip
        for i in range(len(q) - 1):
            b.tube(q[i], q[i + 1], 0.014, (0.16, 0.18, 0.20), 4)
    for v in np.linspace(0, 2 * np.pi, 9)[:-1] + np.pi / 8:  # the bridles' buoys
        e = np.array([np.cos(v), np.sin(v), 0]) * (r + 0.11 * wide)
        size = float(np.clip(0.014 * wide, 0.25, 0.8))
        _buoy(b, e, size)
    b.lamp(peak + (0, 0, 0.3), (1.0, 0.75, 0.2), 2.5)
    return b.solids()


def _buoy(b: Builder, at, size: float) -> None:
    u = np.linspace(0, np.pi, 8)
    for k in range(7):
        low, high = (at - np.array([0, 0, size * np.cos(v)]) for v in (u[k], u[k + 1]))
        wide, end = (max(size * np.sin(v), 1e-3) for v in (u[k], u[k + 1]))
        b.tube(low, high, wide, (0.62, 0.20, 0.015), 14, end)
    b.tube(at + (0, 0, size), at + (0, 0, 1.3 * size), 0.12 * size, WHITE, 6)


# ======================================================================== a kayak
#: a slalom kayak: half its length and breadth [m]
KAYAK = (1.75, 0.30)


def _kayak_lines(x):
    """Half the breadth, the bottom and the deck of the kayak along x."""
    q = np.clip(np.abs(np.asarray(x, float)) / KAYAK[0], 0.0, 1.0)
    half = KAYAK[1] * (1 - q**2.1) + 0.006
    return half, -0.105 + 0.125 * q**2.4, 0.125 - 0.10 * q**1.15 + 0.02 * (x > 0) * q**3


def kayak() -> Solids:
    """A slalom kayak with its paddler: x to the bow, y to port, z up from the water line.
    The paddler sits still, the paddle held level."""
    b = Builder(11)
    hull, seam, skin = (0.72, 0.045, 0.03), (0.82, 0.82, 0.80), (0.42, 0.22, 0.14)
    vest, dark, helmet = (0.80, 0.33, 0.02), (0.02, 0.022, 0.028), (0.80, 0.80, 0.78)
    x = KAYAK[0] * np.sin(np.linspace(-np.pi / 2, np.pi / 2, 41))
    half, low, high = _kayak_lines(x)
    # round the section, from the keel over the edge to the middle of the deck
    y = np.array([0.0, 0.45, 0.80, 0.97, 1.0, 0.86, 0.50, 0.0])
    z = np.array([0.0, 0.05, 0.22, 0.50, 0.62, 0.84, 0.97, 1.0])
    for side in (1, -1):
        p = np.stack(
            [
                np.repeat(x[:, None], len(y), 1),
                side * half[:, None] * y,
                low[:, None] + (high - low)[:, None] * z,
            ],
            -1,
        )
        n = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1))
        outward = np.stack([0 * p[..., 0], p[..., 1], p[..., 2] - 0.02], -1)
        n *= np.where((n * outward).sum(-1, keepdims=True) < 0, -1, 1)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
        corners = [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)]
        for k in range(len(y) - 1):
            q, m = p[:, k : k + 2], n[:, k : k + 2]
            points = np.stack([q[i : len(x) - 1 + i, j] for i, j in corners], 1)
            normals = np.stack([m[i : len(x) - 1 + i, j] for i, j in corners], 1)
            b.add(points, seam if k in (3, 4) else hull, "plain", normals)
    # spray deck, trunk, shoulders, head
    _round(b, (-0.12, 0, 0.13), (0.36, 0.22, 0.05), dark)
    _round(b, (-0.14, 0, 0.35), (0.14, 0.20, 0.27), vest)
    _round(b, (-0.13, 0, 0.55), (0.105, 0.225, 0.10), dark)
    b.tube((-0.12, 0, 0.58), (-0.10, 0, 0.68), 0.055, skin)
    _round(b, (-0.075, 0, 0.745), (0.095, 0.075, 0.115), skin)
    _round(b, (-0.092, 0, 0.785), (0.125, 0.105, 0.105), helmet)
    # arms to the paddle, held before the chest
    shaft = np.array([0.36, 0.0, 0.43])
    for side in (1, -1):
        shoulder, elbow = np.array([-0.12, side * 0.20, 0.57]), np.array([0.04, side * 0.36, 0.38])
        hand = shaft + (0, side * 0.33, 0)
        b.tube(shoulder, elbow, 0.055, dark, end=0.042)
        _round(b, elbow, (0.045, 0.045, 0.045), dark)
        b.tube(elbow, hand, 0.042, skin, end=0.030)
        _round(b, hand, (0.045, 0.045, 0.042), skin)
        blade = shaft + (0, side * 0.82, 0)
        _round(b, blade, (0.10, 0.22, 0.012), seam)
    b.tube(shaft - (0, 0.80, 0), shaft + (0, 0.80, 0), 0.015, dark)
    return b.solids()


def _round(b: Builder, at, radii, color, around: int = 14, up: int = 9) -> None:
    """An ellipsoid."""
    s = np.linspace(0, 2 * np.pi, around + 1)
    t = np.linspace(-np.pi / 2, np.pi / 2, up)
    unit = np.stack(
        [
            np.cos(t)[:, None] * np.cos(s),
            np.cos(t)[:, None] * np.sin(s),
            np.sin(t)[:, None] + 0 * s,
        ],
        -1,
    )
    radii = np.asarray(radii, float)
    p, n = np.asarray(at, float) + unit * radii, unit / radii
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    corners = [(0, 0), (0, 1), (1, 1), (0, 0), (1, 1), (1, 0)]
    points, normals = (
        np.stack([v[i : up - 1 + i, j : around + j] for i, j in corners], 2).reshape(-1, 3, 3)
        for v in (p, n)
    )
    b.add(points, color, "plain", normals)


def kayak_shape() -> tuple[np.ndarray, np.ndarray]:
    """The kayak as a plain mesh (points, triangles), for the looks that draw it so."""
    points = np.concatenate([solid.points for solid in kayak().values()]).reshape(-1, 3)
    return points.astype(np.float64), np.arange(len(points)).reshape(-1, 3)


def whole(rest: np.ndarray, triangles: np.ndarray) -> list[Thing]:
    """All of a mesh as one thing, its points known at rest in its own frame."""
    some = np.unique(np.linspace(0, len(rest) - 1, 60).astype(int))
    size = np.ptp(rest, axis=0)
    none = np.zeros(0, np.int64)
    return [Thing(np.arange(len(triangles)), none, np.eye(4), some, np.asarray(rest)[some], size)]
