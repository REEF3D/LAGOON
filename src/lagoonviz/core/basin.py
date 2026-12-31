# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The hall of the Wave basin look: a basin with a painted floor let into the floor of a
hydraulics laboratory, with a wave maker, a railing, windows on one long side and lamps under
the ceiling. Nothing of it is computed; it is made as large as the domain asks for, so that a
run at full scale looks like the model of it that stands in a laboratory.

Lengths are in the hall's own unit (:attr:`Hall.unit`): 1 m for a domain as long as a basin is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lagoonviz.core.scenery import Builder, Solids

#: a domain this long [m] is a basin as it is; shorter and longer ones are drawn to scale
SHORTEST, LONGEST = 5.0, 45.0
#: the hall round the basin: how far its walls stand off at the low and the high x and at the
#: sides, and how high the ceiling is over the still water
BEFORE, BEHIND, BESIDE, CEILING = 6.0, 6.4, 4.35, 5.2
#: the floor over the still water, and the basin's depth where the run has no bed
DECK, DEPTH = 0.25, 0.6
#: what stands round it is no higher than this over that floor
TALLEST = 2.0
#: how thick the basin's walls are, and the wave maker's boards
WALL, BOARD = 0.12, 0.06

YELLOW, DECK_GREY, BLACK = (0.85, 0.55, 0.03), (0.47, 0.475, 0.465), (0.10, 0.10, 0.11)
BLUE, GREY, PADDLE = (0.16, 0.24, 0.36), (0.30, 0.31, 0.32), (0.82, 0.84, 0.85)
STRIPE = (0.75, 0.52, 0.05)


@dataclass(frozen=True)
class Hall:
    """Where the hall stands, in the model's coordinates [m]."""

    low: tuple[float, float]  # the basin's corner
    size: tuple[float, float]
    level: float  # the still water
    floor: float  # the basin's floor
    deck: float  # the floor round it
    unit: float
    top: float  # of what stands in the basin, where it is tall

    @property
    def middle(self) -> tuple[float, float]:
        return self.low[0] + 0.5 * self.size[0], self.low[1] + 0.5 * self.size[1]

    @property
    def half(self) -> tuple[float, float]:
        """Half the basin's length and width [units]."""
        return 0.5 * self.size[0] / self.unit, 0.5 * self.size[1] / self.unit

    @property
    def ceiling(self) -> float:
        """How high it is over the still water [units]."""
        return max(CEILING, (self.top - self.level) / self.unit + 0.9)

    @property
    def walls(self) -> tuple[float, float, float, float]:
        """Where they stand, from the basin's middle [units]: x, x, y, y."""
        x, y = self.half
        return -x - BEFORE, x + BEHIND, -y - BESIDE, y + BESIDE

    @property
    def decks(self) -> float:
        """The floor over the still water [units]."""
        return (self.deck - self.level) / self.unit

    @property
    def deep(self) -> float:
        """The basin's floor under the still water [units]."""
        return (self.level - self.floor) / self.unit

    def out(self, points) -> np.ndarray:
        """Points in the hall's units (from the basin's middle and the still water) in the
        model's coordinates."""
        return np.asarray(points, float) * self.unit + np.array([*self.middle, self.level])


def hall(low, high, level: float, floor: float | None = None, waves: float = 0.0) -> Hall:
    """The hall round results within ``low`` and ``high`` (x, y, z) with the still water at
    ``level``; ``floor``: the lowest of the bed (None: there is none); ``waves``: how high
    they are in the run: the floor round the basin stays dry."""
    low, high = np.asarray(low, float), np.asarray(high, float)
    size = np.maximum(high[:2] - low[:2], 1e-6)
    long = float(size.max())
    unit = max(long / LONGEST, min(long / SHORTEST, 1.0))
    size = np.maximum(size, 1e-3 * long)
    if floor is None or not floor < level - 1e-3 * unit:
        floor = min(level - DEPTH * unit, float(low[2]))
    deck = level + max(DECK * unit, 0.85 * float(waves))
    # (what stands under the ceiling as it is does not count: it may heave)
    tall = np.ceil((float(high[2]) - level) / unit) if np.isfinite(high[2]) else 0.0
    top = level + tall * unit if tall > CEILING - 0.9 else deck
    return Hall(
        (float(low[0]), float(low[1])),
        (float(size[0]), float(size[1])),
        float(level),
        float(floor),
        float(deck),
        float(unit),
        max(top, deck),
    )


def as_before(before: Hall | None, now: Hall) -> Hall:
    """The hall of the picture before, where the one now is as good as that: the water level
    that is taken from a surface moves a little with its waves, the hall does not."""
    if before is None or (before.low, before.size, before.unit) != (now.low, now.size, now.unit):
        return now
    a, b = (np.array([h.level, h.floor, h.deck, h.top]) for h in (before, now))
    return before if np.abs(a - b).max() < 0.05 * now.unit else now


# ======================================================================== what stands there
def shell(hall: Hall) -> dict[str, np.ndarray]:
    """The ceiling and the walls as (2, 3, 3) triangles each, facing into the hall."""
    x0, x1, y0, y1 = hall.walls
    z0, z1 = hall.decks, hall.ceiling
    quads = {
        "ceiling": ((x0, y0, z1), (x0, y1, z1), (x1, y1, z1), (x1, y0, z1)),
        "x low": ((x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)),
        "x high": ((x1, y1, z0), (x1, y0, z0), (x1, y0, z1), (x1, y1, z1)),
        "y low": ((x1, y0, z0), (x0, y0, z0), (x0, y0, z1), (x1, y0, z1)),
        "y high": ((x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)),
    }
    return {
        name: hall.out([(a, b, c), (a, c, d)]).astype(np.float32)
        for name, (a, b, c, d) in quads.items()
    }


def _made(b: Builder, hall: Hall) -> Solids:
    """What was built in the hall's units, where it stands."""
    solids = b.solids()
    for solid in solids.values():
        solid.points = hall.out(solid.points).astype(np.float32)
    return solids


def floors(hall: Hall, rim=None, maker: bool = False) -> Solids:
    """The floor round the basin with a yellow line along its sides, the basin's walls and
    its floor. ``rim(points)``: how high the bed stands at places (n, 2) along the domain's
    sides [m]: where it is higher than the floor the wall goes up with it; ``maker``: room is
    left for the wave maker."""
    b = Builder()
    x0, x1, y0, y1 = hall.walls
    hx, hy = hall.half
    z, deep = hall.decks, hall.deep
    a = -hx - (BOARD + 0.02 if maker else 0.0)  # the basin's end
    for u0, u1, v0, v1 in (
        (x0, a, y0, y1),
        (hx, x1, y0, y1),
        (a, hx, y0, -hy),
        (a, hx, hy, y1),
    ):
        b.quad((u0, v0, z), (u1, v0, z), (u1, v1, z), (u0, v1, z), GREY, "screed")
    for side in (-1, 1):
        v = side * (hy + 0.08)
        b.quad(*((u, w, z + 0.003) for u, w in _corners(a, hx, v - 0.04, v + 0.04)), STRIPE)
    bottom = -deep - 0.01
    b.quad(*((u, w, bottom) for u, w in _corners(a, hx, -hy, hy)), GREY, "tiles")
    e = 2e-3
    for p, q in (
        ((a - e, -hy), (a - e, hy)),
        ((hx + e, hy), (hx + e, -hy)),
        ((hx, -hy - e), (a, -hy - e)),
        ((a, hy + e), (hx, hy + e)),
    ):
        b.quad((*p, bottom), (*q, bottom), (*q, z), (*p, z), GREY, "basin wall")
    # (the hall stands on something: from outside one does not see under its floor)
    under = min(bottom, z - 0.2) - 0.05
    ends = _corners(x0, x1, y0, y1)
    for p, q in zip(ends, (*ends[1:], ends[0]), strict=True):
        b.quad((*p, under), (*q, under), (*q, z), (*p, z), GREY, "screed")
    if rim is not None:
        _kerb(b, hall, rim)
    return _made(b, hall)


def _corners(x0, x1, y0, y1):
    return (x0, y0), (x1, y0), (x1, y1), (x0, y1)


def _kerb(b: Builder, hall: Hall, rim) -> None:
    """The model's edge where its bed is higher than the hall's floor."""
    hx, hy = hall.half
    z = hall.decks
    for p, q, out in (
        ((-hx, -hy), (-hx, hy), (-1, 0)),
        ((hx, -hy), (hx, hy), (1, 0)),
        ((-hx, -hy), (hx, -hy), (0, -1)),
        ((-hx, hy), (hx, hy), (0, 1)),
    ):
        p, q, out = (np.array(v, float) for v in (p, q, out))
        n = int(np.clip(np.linalg.norm(q - p) / 0.25, 8, 200))
        at = p + np.linspace(0, 1, n + 1)[:, None] * (q - p)
        high = np.asarray(rim(hall.out(np.c_[at, np.zeros(n + 1)])[:, :2]), float)
        high = np.nan_to_num((high - hall.level) / hall.unit, nan=-np.inf) + 0.03
        some = np.maximum(high[:-1], high[1:]) > z
        tops = np.maximum(high, z)
        for k in np.flatnonzero(some):
            c, d = at[k], at[k + 1]
            e, f = c + WALL * out, d + WALL * out
            tc, td = tops[k], tops[k + 1]
            b.quad((*e, z), (*f, z), (*f, td), (*e, tc), GREY, "tiles")
            b.quad((*c, tc), (*d, td), (*f, td), (*e, tc), GREY, "tiles")
        for corner, top in ((at[0], tops[0]), (at[-1], tops[-1])):
            if top > z:  # (it goes round the corner)
                u, v = corner
                u, v = sorted((u, u + np.sign(u) * WALL)), sorted((v, v + np.sign(v) * WALL))
                b.box(*u, *v, z, top, GREY, "tiles")


def wave_maker(hall: Hall) -> Solids:
    """The boards of a wave maker side by side at the low x."""
    b = Builder()
    hx, hy = hall.half
    n = int(np.clip(round(2 * hy), 1, 60))
    edges = np.linspace(-hy, hy, n + 1)
    gap = min(0.006, 0.05 * hy / n)
    top = max(hall.decks - 0.05, 0.5 * hall.decks)
    low = np.stack([np.full(n, -hx - BOARD - 0.01), edges[:-1] + gap, np.full(n, -hall.deep)], 1)
    high = np.stack([np.full(n, -hx - 0.01), edges[1:] - gap, np.full(n, top)], 1)
    b.boxes(low, high, PADDLE)
    return _made(b, hall)


def furniture(hall: Hall) -> Solids:
    """The railing before the windows, a desk with the measuring computer, cabinets."""
    b = Builder()
    x0, x1, _, y1 = hall.walls
    hx, hy = hall.half
    z = hall.decks
    y = hy + 0.6
    a, e = x0 + 1.0, x1 - 1.0
    for up in (0.55, 1.05):
        b.tube((a, y, z + up), (e, y, z + up), 0.022, YELLOW, 10)
    for x in np.linspace(a, e, int(round((e - a) / 1.5)) + 1):
        b.tube((x, y, z), (x, y, z + 1.06), 0.02, YELLOW, 10)
    desk = max(-3.2, x0 + 1.5)
    b.box(desk, desk + 1.8, y1 - 1.9, y1 - 1.1, z + 0.70, z + 0.75, DECK_GREY, bottom=True)
    for x in (desk + 0.03, desk + 1.72):
        b.box(x, x + 0.05, y1 - 1.87, y1 - 1.13, z, z + 0.70, GREY)
    b.box(desk + 0.5, desk + 1.1, y1 - 1.5, y1 - 1.45, z + 0.79, z + 1.11, BLACK, bottom=True)
    b.box(desk + 1.25, desk + 1.6, y1 - 1.5, y1 - 1.2, z + 0.75, z + 0.87, BLUE)
    # along the windows and at the end, again and again in a long hall
    for x in np.arange(desk + 6.2, x1 - 3.5, 12.0):
        b.box(x, x + 1.6, y1 - 1.3, y1 - 0.2, z, z + 1.95, BLUE)
        b.box(x + 2.0, x + 3.0, y1 - 1.1, y1 - 0.2, z, z + 1.05, GREY)
    b.box(x1 - 2.0, x1 - 0.2, -hy, -hy + min(3.0, hy), z, z + 1.35, GREY)
    b.box(x1 - 1.6, x1 - 0.2, 0.15 * hy, 0.15 * hy + min(3.0, 0.7 * hy), z, z + 1.85, BLUE)
    return _made(b, hall)


def beams(hall: Hall) -> Solids:
    """The beams under the ceiling."""
    b = Builder()
    x0, x1, y0, y1 = hall.walls
    top = hall.ceiling
    for x in np.arange(x0 + 2.2, x1 - 0.5, 4.8):
        b.box(x - 0.12, x + 0.12, y0, y1, top - 0.45, top, GREY, bottom=True)
    return _made(b, hall)


#: more gauges than this are not dressed as such: they would stand like a fence
GAUGES_MOST = 120


def gauges(hall: Hall, places, floor, colors) -> Solids:
    """Wave gauges on their stands at ``places`` (n, 2) [m], each on the bed at ``floor`` (n)
    [m]: two thin rods in the water, the head over it in its colour of the plots (n, 3)."""
    b = Builder()
    at = (np.asarray(places, float) - hall.middle) / hall.unit
    foot = (np.asarray(floor, float) - hall.level) / hall.unit
    top = hall.decks - 0.08
    steel = (0.50, 0.52, 0.54)
    for (x, y), z, color in zip(at, foot, np.asarray(colors, float), strict=True):
        z = min(float(z), -0.02) if np.isfinite(z) else -hall.deep
        mid = 0.5 * z
        b.box(x - 0.07, x + 0.07, y - 0.07, y + 0.07, z, z + 0.015, steel)
        b.tube((x, y, z), (x, y, mid), 0.012, steel)
        for d in (-0.008, 0.008):
            b.tube((x, y + d, mid), (x, y + d, top), 0.0025, steel, 6)
        b.tube((x, y, top), (x, y, top + 0.17), 0.008, steel)
        b.box(x - 0.02, x + 0.02, y - 0.03, y + 0.03, top - 0.01, top + 0.015, BLACK, bottom=True)
        b.box(x - 0.03, x + 0.03, y - 0.03, y + 0.03, top + 0.17, top + 0.25, color, bottom=True)
    return _made(b, hall)
