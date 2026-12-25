# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Where people are and cars stand in the Sea and Harbour looks: on beaches, quays and in
streets, never where the run's water comes to. Drawn, not computed.

Made from the bed's points alone, so a case has the same people in the same places every
time; where those that walk are follows from the time. NumPy and SciPy only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lagoonviz.core import buildings, figures

#: none where the water of the run comes closer to the ground than this [m]
CLEAR = 0.25
#: people keep to ground no steeper than this, cars to
STEEP, CAR_STEEP = 0.22, 0.09
#: at most so many of them (at 100 %)
MOST_PEOPLE, MOST_CARS = 160, 90
#: a wall: ground that is so much higher [m] within so far [m] of a place
WALL, BESIDE = 2.4, 9.0


@dataclass
class People:
    """``at`` and ``to`` (n, 3): the ends of each one's way (the same: he stands); ``look``
    and ``turn``; ``start``: where on the way at time 0 [m]."""

    at: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    to: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    look: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    turn: np.ndarray = field(default_factory=lambda: np.zeros(0))
    start: np.ndarray = field(default_factory=lambda: np.zeros(0))
    size: np.ndarray = field(default_factory=lambda: np.ones(0))

    def __len__(self) -> int:
        return len(self.at)

    def now(self, time: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(places, turns, ways to stand or stride: lagoonviz.core.figures.person)."""
        way = self.to - self.at
        long = np.linalg.norm(way, axis=1)
        walks = long > 0.1
        gone = self.start + figures.WALKS * float(time)
        there = np.mod(gone, 2 * np.maximum(long, 1e-9))
        back = there > long
        share = np.where(back, 2 * long - there, there) / np.maximum(long, 1e-9)
        places = self.at + np.where(walks, share, 0.0)[:, None] * way
        heading = np.arctan2(way[:, 1], way[:, 0]) + np.pi * back
        turns = np.where(walks, heading, self.turn)
        stride = np.floor(np.mod(gone / figures.STRIDE, 1.0) * figures.STRIDES).astype(int)
        stands = (self.look * 7 + np.round(self.turn * 10).astype(int)) % 5 == 0
        return places, turns, np.where(walks, figures.STANDS + stride, stands.astype(int))


@dataclass
class Ground:
    """The ground of a run as points (n, 3), with what is known of each."""

    points: np.ndarray
    slope: np.ndarray
    dry: np.ndarray  # stays dry, with room to spare
    sea: np.ndarray  # how far to where water is or comes to [m]
    wall: np.ndarray  # (n, 2) to the nearest foot of a wall, NaN: none near
    cell: float


def as_it_is(heights, level: float, stretched: float) -> np.ndarray:
    """Heights drawn ``stretched`` times about the ``level`` (the vertical exaggeration), as
    they are. The other way round with one over it."""
    heights = np.asarray(heights, float)
    return level + (heights - level) / stretched if stretched != 1.0 else heights


def ground_of(bed, highest, level: float = -np.inf, keep_off=None) -> Ground | None:
    """``bed`` (n, 3); ``highest`` (n): how high the water comes there in the run (-inf:
    never); ``level``: of the still water."""
    from scipy.spatial import cKDTree

    bed = np.asarray(bed, float)
    ok = np.isfinite(bed).all(axis=1)
    p, high = bed[ok], np.asarray(highest, float)[ok]
    if len(p) < 50:
        return None
    if len(p) > 400000:
        some = np.random.default_rng(3).permutation(len(p))[:400000]
        p, high = p[some], high[some]
    size = np.ptp(p[:, :2], axis=0)
    cell = float(np.sqrt(max(size.prod(), 1e-9) / len(p)))
    dry = p[:, 2] > high + CLEAR
    if not dry.any():
        return None
    tree = cKDTree(p[:, :2])
    # the plane through the points around each
    _, near = tree.query(p[:, :2], k=9, workers=-1)
    d = p[near] - p[:, None]
    xx, yy, xy = (np.einsum("ij,ij->i", d[..., a], d[..., b]) for a, b in ((0, 0), (1, 1), (0, 1)))
    xz, yz = (np.einsum("ij,ij->i", d[..., a], d[..., 2]) for a in (0, 1))
    det = np.maximum(xx * yy - xy**2, 1e-12)
    slope = np.hypot((xz * yy - yz * xy) / det, (yz * xx - xz * xy) / det)
    slope = np.maximum(slope, np.abs(d[..., 2]).max(axis=1) / (2.5 * cell))
    wet = ~dry
    sea = np.full(len(p), np.inf)
    if wet.any():
        sea = cKDTree(p[wet, :2]).query(p[:, :2], workers=-1)[0]
    # a roof is ground too, but stands high over what is beside it: not for people
    k = int(np.clip(np.pi * BESIDE**2 / cell**2, 9, 120))
    away, near = tree.query(p[:, :2], k=k, distance_upper_bound=BESIDE, workers=-1)
    z = np.append(p[:, 2], np.nan)[np.where(np.isfinite(away), near, len(p))]
    rise = z - p[:, 2:3]
    with np.errstate(invalid="ignore"):
        beside = rise > WALL
    first = np.where(beside, away, np.inf)
    j = first.argmin(axis=1)
    rows = np.arange(len(p))
    wall = np.where(
        np.isfinite(first[rows, j])[:, None], p[np.minimum(near[rows, j], len(p) - 1), :2], np.nan
    )
    dry &= ~_roofs(p, level, cell)
    if keep_off is not None and len(keep_off):
        dry &= cKDTree(np.asarray(keep_off)[:, :2]).query(p[:, :2], workers=-1)[0] > 1.5
    # (nor right at the edge of the domain)
    edge = np.minimum(p[:, :2] - p[:, :2].min(0), p[:, :2].max(0) - p[:, :2]).min(axis=1)
    dry &= edge > 1.5 * cell
    return Ground(p, slope, dry, sea, wall, cell)


def _roofs(p, level: float, cell: float) -> np.ndarray:
    """Which points (n, 3) are roofs of buildings in the bed."""
    made = buildings.raised(p, level, cell)
    if made is None or not made.count:
        return np.zeros(len(p), bool)
    ij = np.round((p[:, :2] - made.low) / made.step).astype(int)
    ij = np.clip(ij, 0, np.array(made.parts.shape) - 1)
    return made.parts[ij[:, 0], ij[:, 1]] > 0


def _way(ground: Ground, tree, good, at, r, long: float) -> np.ndarray:
    """Where someone who starts at ``at`` walks to: about along the shore or the street."""
    best = at
    a = r.uniform(0, 2 * np.pi)
    level = None
    for k in range(8):
        turn = a + k * np.pi / 4
        way = np.array([np.cos(turn), np.sin(turn)])
        steps = at[:2] + way * np.linspace(0, long, 12)[1:, None]
        away, near = tree.query(steps)
        fine = good[near] & (away < 1.2 * ground.cell)
        n = len(steps) if fine.all() else int(np.argmin(fine))
        if n < 4:
            continue
        end = ground.points[near[n - 1]]
        climbs = abs(end[2] - at[2]) / max(np.hypot(*(end - at)[:2]), 1.0)
        score = np.hypot(*(end - at)[:2]) * (1.0 - min(6.0 * climbs, 0.9))
        # (straight on: its ends and its middle on one line, or he would walk in the air)
        middle = ground.points[near[n // 2]]
        line = at[2] + (end[2] - at[2]) * (n // 2 + 1) / n
        if abs(middle[2] - line) > 0.10:
            continue
        if level is None or score > level:
            best, level = end, score
    return best


def people(ground: Ground | None, much: float = 1.0, seed: int = 11) -> People:
    """People on the ground: more by the water, alone and in groups, some of them walking."""
    if ground is None or much <= 0:
        return People()
    from scipy.spatial import cKDTree

    r = np.random.default_rng(seed)
    good = ground.dry & (ground.slope < STEEP) & (ground.sea > 1.0)
    likely = good * (0.06 + np.exp(-(((ground.sea - 5.0) / 22.0) ** 2)))
    likely = likely * np.where(np.isfinite(ground.sea), 1.0, 0.5)
    if likely.sum() <= 0:
        return People()
    area = float(likely.sum() * ground.cell**2)
    n = int(round(np.clip(area / 170.0, 3, MOST_PEOPLE) * much))
    order = r.choice(len(likely), size=min(n, int((likely > 0).sum())), replace=False,
                     p=likely / likely.sum())  # fmt: skip
    tree = cKDTree(ground.points[:, :2])
    out: list = []
    for k in order:
        if len(out) >= n:
            break
        at = ground.points[k]
        kind = r.random()
        if kind < 0.5:  # one or two who walk
            to = _way(ground, tree, good, at, r, float(r.uniform(25, 60)))
            long = float(np.hypot(*(to - at)[:2]))
            if long < 6:
                to = at
            start, side = float(r.uniform(0, 2 * max(long, 1))), np.zeros(3)
            for i in range(1 + (r.random() < 0.45)):
                if i and long >= 6:
                    d = (to - at)[:2] / long
                    side[:2] = 0.75 * np.array([-d[1], d[0]])
                elif i:
                    side[:2] = r.normal(0, 0.8, 2)
                out.append((at + side, to + side, start + 0.35 * i, r.uniform(0, 2 * np.pi)))
        else:  # some who stand together
            m = 1 + int(r.integers(1, 4)) if kind < 0.85 else 1
            a0 = r.uniform(0, 2 * np.pi)
            for i in range(m):
                a = a0 + 2 * np.pi * i / m
                off = (0.55 + 0.1 * m) * np.array([np.cos(a), np.sin(a), 0.0]) * (m > 1)
                out.append((at + off, at + off, 0.0, a + np.pi + r.normal(0, 0.3)))
    out = out[:n]
    if not out:
        return People()
    at, to, start, turn = (np.array(v, float) for v in zip(*out, strict=True))
    look = r.integers(0, len(figures.LOOKS), len(at))
    return People(at, to, look, turn, start, r.uniform(0.93, 1.06, len(at)))


def cars(ground: Ground | None, much: float = 1.0, seed: int = 12, beside=None, streets=None):
    """(places (n, 3), turns, kinds, paints) of parked cars: along the walls of the run's
    buildings, or at the kerbs of drawn ``streets`` between them, and by the houses at
    ``beside`` (m, 3)."""
    r = np.random.default_rng(seed)
    places, turns = [], []
    if ground is not None and much > 0 and streets is not None and len(streets.middle):
        places, turns = _at_the_kerb(ground, streets, much)
    elif ground is not None and much > 0:
        away = np.hypot(*(ground.points[:, :2] - ground.wall).T)
        good = ground.dry & (ground.slope < CAR_STEEP) & (ground.sea > 4.0)
        with np.errstate(invalid="ignore"):
            # (a building's drawn wall stands a cell off the bed's high points)
            good &= (away > 1.1 + 0.95 * ground.cell) & (away < 5.0 + 0.95 * ground.cell)
        spots = r.permutation(np.flatnonzero(good))
        n = int(round(min(len(spots) * ground.cell**2 / 130.0, MOST_CARS) * much))
        for k in spots:
            if len(places) >= n:
                break
            at = ground.points[k]
            if places and np.hypot(*(np.array(places)[:, :2] - at[:2]).T).min() < 5.6:
                continue
            d = at[:2] - ground.wall[k]
            places.append(at)  # along the wall
            turns.append(np.arctan2(d[1], d[0]) + 0.5 * np.pi + np.pi * (r.random() < 0.5))
    for x, y, z in np.zeros((0, 3)) if beside is None else beside:
        if len(places) < 3 * MOST_CARS and r.random() < 0.6 * much:
            places.append((x, y, z))
            turns.append(r.uniform(0, 2 * np.pi))
    m = len(places)
    kinds = r.choice(len(figures.CARS), m, p=(0.45, 0.35, 0.20))
    paints = r.integers(0, len(figures.PAINTS), m)
    return np.array(places, float).reshape(-1, 3), np.array(turns, float), kinds, paints


def _at_the_kerb(ground: Ground, streets, much: float) -> tuple[list, list]:
    """(places, turns) of cars parked in the streets, where these stay dry."""
    from scipy.spatial import cKDTree

    from lagoonviz.core.streets import parking

    at, ways = parking(streets)
    if not len(at):
        return [], []
    away, near = cKDTree(ground.points[:, :2]).query(at)
    good = (away < 1.5 * ground.cell) & ground.dry[near] & (ground.slope[near] < 2 * CAR_STEEP)
    most = int(round(min(good.sum() * 0.16, MOST_CARS) * much))
    places, turns = [], []
    for k in np.flatnonzero(good):
        if len(places) >= most:
            break
        if places and np.hypot(*(np.array(places)[:, :2] - at[k]).T).min() < 5.9:
            continue
        places.append((*at[k], ground.points[near[k], 2]))
        turns.append(ways[k])
    return places, turns


def on_quay(start, end, top: float, much: float = 1.0, seed: int = 31) -> People:
    """People at work on a drawn quay, between its edge and the cranes' legs."""
    a, b = np.asarray(start, float)[:2], np.asarray(end, float)[:2]
    long = float(np.hypot(*(b - a)))
    n = int(round(np.clip(long / 28.0, 2, 24) * much))
    if n <= 0 or long < 8:
        return People()
    r = np.random.default_rng(seed)
    d = (b - a) / long
    land = np.array([-d[1], d[0]])
    x, y = r.uniform(3, long - 3, n), r.uniform(7.0, 24.0, n)
    far = np.where(r.random(n) < 0.6, r.uniform(15, 45, n) * r.choice((-1, 1), n), 0.0)
    ends = np.clip(x + far, 3, long - 3)
    at, to = (
        np.column_stack([a + d * v[:, None] + land * y[:, None], np.full(n, float(top) + 0.06)])
        for v in (x, ends)
    )
    look = r.integers(0, len(figures.LOOKS), n)
    look[r.random(n) < 0.5] = 2  # (in yellow)
    turn, start_ = r.uniform(0, 2 * np.pi, n), r.uniform(0, 60, n)
    return People(at, to, look, turn, start_, r.uniform(0.95, 1.06, n))


def together(some) -> People:
    """Several lots of people as one."""
    some = [p for p in some if len(p)]
    if not some:
        return People()
    names = ("at", "to", "look", "turn", "start", "size")
    return People(*(np.concatenate([getattr(p, name) for p in some]) for name in names))
