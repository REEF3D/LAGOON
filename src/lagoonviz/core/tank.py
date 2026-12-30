# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A numerical wave tank as its input files describe it, for the analysis of its waves
(:mod:`lagoonviz.core.nwt`): where the waves run undisturbed, how deep it is there,
which way they go and on what current (no Qt)::

    tank = read_tank(read_setup("~/runs/flume"), y=0.05)
    tank.section                     # between the generation zone and the beach
    tank.reaches[0]                  # its first part of even depth with nothing in it
    tank.things                      # what stands in the water: [Thing(name, start, end)]

The zones are those of B 96, B 107, B 108 and B 520/B 521; the bed comes from geo.dat
and the solids of control.txt; bodies (X), direct forcing (A 58x) and porous structures
(B 2xx) are things in the water. A gauge behind one of them, or over another depth,
does not see the same incident and reflected wave as one in front of it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

#: the depth of a reach is even within this share of it
EVEN = 0.02
#: places along the tank the bed is looked at
SAMPLES = 801


@dataclass(frozen=True)
class Thing:
    """Something in the water: a body, a structure, a pile."""

    name: str
    start: float
    end: float


@dataclass(frozen=True)
class Reach:
    """A part of the tank of even depth with nothing in the water."""

    start: float
    end: float
    depth: float

    def holds(self, x: float) -> bool:
        slack = 1e-3 * max(self.end - self.start, 1e-9)
        return self.start - slack <= x <= self.end + slack


@dataclass
class Tank:
    #: from where to where the waves are neither made nor damped; None: not known
    section: tuple[float, float] | None = None
    #: the whole tank along x
    length: tuple[float, float] | None = None
    #: the water depth where the waves are made (0: not known)
    depth: float = 0.0
    #: along the section, from where the waves come from on
    reaches: list[Reach] = field(default_factory=list)
    things: list[Thing] = field(default_factory=list)
    #: 1: the waves run along x, -1: against it
    direction: int = 1
    #: the angle between the waves and the x-axis [deg], 0 to 90
    oblique: float = 0.0
    #: a sea with a directional spreading (B 130)
    short_crested: bool = False
    #: the current along x [m/s] (B 510 / B 514)
    current: float = 0.0
    #: there may be a current the files do not give (an inflow, a ship's frame)
    moving: bool = False
    flat: bool = True
    #: the depth along the section: (x, depth), None when the files do not say it
    bed: tuple[np.ndarray, np.ndarray] | None = None

    def depth_at(self, x: float) -> float:
        return float(np.interp(x, *self.bed)) if self.bed is not None else self.depth

    def why(self, reach: Reach) -> str:
        """What ends a reach, in words."""
        ends = [t for t in self.things if abs(t.start - reach.end) < 0.02 * self.span]
        if self.direction < 0:
            ends = [t for t in self.things if abs(t.end - reach.start) < 0.02 * self.span]
        if ends:
            return f"in front of the {ends[0].name} at x = {ends[0].start:.4g} m"
        return f"where the water is {reach.depth:.3g} m deep"

    @property
    def span(self) -> float:
        low, high = self.section or self.length or (0.0, 1.0)
        return max(high - low, 1e-9)


# ======================================================================== the zones
def tank_section(setup) -> tuple[float, float] | None:
    """Between the generation zone and the numerical beach along x (B 96; B 108 and
    B 107, B 520 with B 521, where they say where the zones are); None without a
    domain."""
    if setup.domain is None:
        return None
    xs, xe = float(setup.domain[0]), float(setup.domain[1])
    middle = 0.5 * (xs + xe)
    ctrl = setup.ctrl
    zones = ctrl.values("B 96") or [0.0, 0.0]
    low, high = xs, xe
    if ctrl.int("B 98", 0) in (1, 2, 6) and "B 108" not in ctrl:
        low = xs + max(zones[0], 0.0)
    if ctrl.int("B 99", 0) in (1, 2, 6) and "B 107" not in ctrl and len(zones) > 1:
        high = xe - max(zones[1], 0.0)
    for code in ("B 108", "B 107"):
        for values in ctrl.all(code):
            if len(values) < 5 or abs(values[0] - values[1]) > 1e-6 * max(xe - xs, 1.0):
                continue  # (a zone along a side: not across the waves)
            x, reach = values[0], abs(values[4])
            if x < middle:
                low = max(low, x + reach)
            else:
                high = min(high, x - reach)
    # zones along the domain's edges: method 1 makes waves, 2 is a beach
    methods = {int(v[0]): int(v[1]) for v in ctrl.all("B 520") if len(v) > 1}
    for values in ctrl.all("B 521"):
        if len(values) < 5 or methods.get(int(values[0])) not in (1, 2) or values[4] <= 0:
            continue
        if int(values[1]) == 1:
            low = max(low, xs + values[4])
        elif int(values[1]) == 2:
            high = min(high, xe - values[4])
    return (low, high) if high > low else (xs, xe)


def _current(ctrl) -> float:
    """The constant current along x of the background of the waves (B 510, B 514)."""
    modes = {int(v[0]) for v in ctrl.all("B 510") if len(v) > 1}
    for values in ctrl.all("B 514"):
        if len(values) > 2 and int(values[0]) in modes and values[2]:
            return float(values[2])
    return 0.0


# ======================================================================== the bed
def _columns(points, triangles, x: np.ndarray, y: float) -> list[list[float]]:
    """The heights at which a vertical line at each (x, y) goes through a closed mesh."""
    corner = np.asarray(points, float)[np.asarray(triangles, int)]  # (t, 3, 3)
    near = (corner[:, :, 1].min(axis=1) <= y) & (corner[:, :, 1].max(axis=1) >= y)
    corner = corner[near]
    hits: list[list[float]] = [[] for _ in x]
    a, b, c = corner[:, 0], corner[:, 1], corner[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    keep = np.abs(area) > 1e-14
    a, b, c, area = a[keep], b[keep], c[keep], area[keep]
    order = np.sort(x)
    place = np.argsort(x)
    low = np.minimum(np.minimum(a[:, 0], b[:, 0]), c[:, 0])
    high = np.maximum(np.maximum(a[:, 0], b[:, 0]), c[:, 0])
    first, last = np.searchsorted(order, low), np.searchsorted(order, high)
    for t in range(len(a)):
        for i in range(first[t], last[t]):
            px, k = order[i], place[i]
            u = ((b[t, 0] - px) * (c[t, 1] - y) - (c[t, 0] - px) * (b[t, 1] - y)) / area[t]
            v = ((c[t, 0] - px) * (a[t, 1] - y) - (a[t, 0] - px) * (c[t, 1] - y)) / area[t]
            w = 1.0 - u - v
            if u >= 0 and v >= 0 and w >= 0:
                hits[k].append(float(u * a[t, 2] + v * b[t, 2] + w * c[t, 2]))
    return [sorted(h) for h in hits]


def bed_along(setup, x: np.ndarray, y: float) -> np.ndarray:
    """The bed's height at places along the tank: geo.dat's (the nearest point), the
    domain's bottom without one, raised by the solids that stand on it."""
    from lagoonviz.core.data.setup import GEO, reads_geo_dat

    xs, xe, ys, ye, zs, ze = setup.domain
    bed = np.full(x.size, float(zs))
    if (setup.path / GEO).is_file() and reads_geo_dat(setup.path, setup.control):
        from scipy.spatial import cKDTree

        points = setup.geo_points()
        if len(points):
            _far, near = cKDTree(points[:, :2]).query(np.column_stack([x, np.full(x.size, y)]))
            bed = points[near, 2].astype(float)
    solid = setup.solid_mesh() if setup.control else None
    if solid is not None:
        # (off the edges of boxes that end where the gauges stand)
        beside = min(max(y + 0.0137 * (ye - ys), ys + 1e-6), ye - 1e-6)
        for k, heights in enumerate(_columns(*solid, x + 1e-7 * (xe - xs), beside)):
            heights = _apart(heights, 1e-6 * max(ze - zs, 1e-9))
            for foot, top in zip(heights[::2], heights[1::2], strict=False):
                if foot <= bed[k] + 1e-3 * max(ze - zs, 1e-9):
                    bed[k] = max(bed[k], top)
    return bed


def _apart(heights: list[float], near: float) -> list[float]:
    """Heights without repeats (a line through the edge two triangles share)."""
    out: list[float] = []
    for height in heights:
        if not out or height - out[-1] > near:
            out.append(height)
    return out


# ======================================================================== all of it
def _things(setup, two_d: bool) -> list[Thing]:
    """What stands in the water: bodies, structures, and solids that do not reach
    across the tank (piles); those that do are its bed."""
    names = {"bodies": "floating body", "structures": "structure"}
    ys, ye = setup.domain[2], setup.domain[3]
    out = []
    for mark in setup.marks():
        if mark.quiet:
            continue
        solid = mark.code.startswith("S ") or mark.code == "solid.stl"
        if mark.group not in names and not solid:
            continue
        parts = [p.reshape(-1, 3) for p in (mark.segments, mark.points) if len(p)]
        if not parts:
            continue
        points = np.concatenate(parts)
        if not np.isfinite(points).all():
            continue
        low, high = points.min(axis=0), points.max(axis=0)
        if solid and (two_d or high[1] - low[1] > 0.9 * (ye - ys)):
            continue
        name = "solid" if solid else names[mark.group]
        out.append(Thing(name, float(low[0]), float(high[0])))
    return sorted(set(out), key=lambda t: t.start)


def _reaches(x: np.ndarray, depth: np.ndarray, things: list[Thing]) -> list[Reach]:
    free = np.isfinite(depth) & (depth > 0)
    for thing in things:
        free &= (x < thing.start) | (x > thing.end)
    out, k = [], 0
    while k < x.size:
        if not free[k]:
            k += 1
            continue
        low = high = depth[k]
        end = k
        while end + 1 < x.size and free[end + 1]:
            low, high = min(low, depth[end + 1]), max(high, depth[end + 1])
            if high - low > EVEN * high:
                break
            end += 1
        if end > k:
            mean = float(np.mean(depth[k : end + 1]))
            out.append(Reach(float(x[k]), float(x[end]), mean))
        k = end + 1
    # (a slope falls into many short pieces)
    span = float(x[-1] - x[0])
    return [r for r in out if r.end - r.start > 0.04 * span]


def read_tank(setup, y: float | None = None) -> Tank:
    """The tank of a case's set-up (:func:`lagoonviz.core.data.setup.read_setup`),
    along the line at ``y`` (the gauges')."""
    ctrl = setup.ctrl
    tank = Tank(section=tank_section(setup), current=_current(ctrl))
    modes = [int(v[1]) for v in ctrl.all("B 510") if len(v) > 1]
    tank.moving = bool(tank.current or any(modes) or ctrl.int("B 60", 0) > 0)
    angle = (ctrl.values("B 105") or [0.0])[0]
    if ctrl.int("B 130", 0) > 0:
        angle = angle or (ctrl.values("B 131") or [0.0])[0]
        tank.short_crested = True
    along = math.cos(math.radians(angle))
    tank.direction = -1 if along < 0 else 1
    tank.oblique = math.degrees(math.acos(min(abs(along), 1.0)))
    if tank.direction < 0:
        tank.current = -tank.current  # along the waves
    given, level = ctrl.value("B 94"), ctrl.value("F 60")
    if setup.domain is None:
        tank.depth = float(given or level or 0.0)
        return tank
    xs, xe, ys, ye, zs, _ze = (float(v) for v in setup.domain)
    tank.length = (xs, xe)
    if given and given > 0:
        tank.depth = float(given)
    elif level is not None:
        tank.depth = max(float(level) - zs, 0.0)
    if level is None or tank.section is None:
        return tank
    low, high = tank.section
    x = np.linspace(low, high, SAMPLES)
    y = 0.5 * (ys + ye) if y is None else min(max(y, ys), ye)
    try:
        two_d = setup.cells is not None and setup.cells[1] == 1
        tank.things = [t for t in _things(setup, two_d) if t.end > low and t.start < high]
        depth = float(level) - bed_along(setup, x, y)
    except (OSError, ValueError, IndexError, KeyError, ImportError):
        return tank  # (the files do not say it: as if it were flat and empty)
    tank.bed = (x, depth)
    wet = depth[depth > 0]
    if not wet.size:
        return tank
    tank.flat = bool(np.ptp(depth) <= EVEN * wet.max())
    tank.reaches = _reaches(x, depth, tank.things)
    if tank.direction < 0:
        tank.reaches.reverse()
    if tank.reaches and not (given and given > 0):
        tank.depth = tank.reaches[0].depth
    return tank


__all__ = ["Reach", "Tank", "Thing", "bed_along", "read_tank", "tank_section"]
