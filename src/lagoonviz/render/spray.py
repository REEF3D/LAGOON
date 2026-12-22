# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The Sea look's spray: water thrown up where a crest breaks, where waves hit a wall, a
pile or stones, and at a moving hull's bow.

Where it starts and how fast comes from the results, by the same places as the foam
(:mod:`lagoonviz.render.foam_layer`): the crest's own speed, or the water's speed into the
wall. From there every drop flies its own way, under gravity and slowed by the air, a
closed formula of its age: a time has one picture, and nothing has to be computed from
output to output. The height follows from the speed (v^2 / 2g), so a flume's spray is as
small as its waves. How much there is and how it looks is drawn, not computed.

Two kinds are drawn, as small pictures that face the camera (:class:`SprayView`):
**drops**, a splash of many, and **mist**, soft and slower to fall.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

G = 9.81
DROPS, MIST = 0, 1
#: at most so many pictures of a kind at a time
MOST = 9000
#: water thrown less high than this share of the grid's cells is not drawn: nobody sees it
LEAST = 0.04


@dataclass
class Sources:
    """Places that throw water between two outputs: where (n, 3), how fast up [m/s], the
    level velocity (n, 2) it starts with, the length of edge each stands for [m], and how
    the places themselves move (n, 2)."""

    at: np.ndarray
    up: np.ndarray
    along: np.ndarray
    long: np.ndarray
    moves: np.ndarray

    @staticmethod
    def none() -> Sources:
        return Sources(*(np.zeros(s) for s in ((0, 3), 0, (0, 2), 0, (0, 2))))

    @staticmethod
    def together(parts: list[Sources]) -> Sources:
        if not parts:
            return Sources.none()
        names = ("at", "up", "along", "long", "moves")
        return Sources(*(np.concatenate([getattr(p, n) for p in parts]) for n in names))

    def __len__(self) -> int:
        return len(self.up)


@dataclass
class Thrown:
    """Drops thrown between two outputs: each with its birth [s], start, first velocity,
    size [m], turn, and kind."""

    birth: np.ndarray
    start: np.ndarray
    velocity: np.ndarray
    size: np.ndarray
    turn: np.ndarray
    kind: np.ndarray
    rise: np.ndarray = field(default=None)  # its own time scale: up / g


@dataclass
class Spray:
    """The spray at a time: per picture its middle, size, opacity, turn and kind."""

    at: np.ndarray
    size: np.ndarray
    opacity: np.ndarray
    turn: np.ndarray
    kind: np.ndarray

    def __len__(self) -> int:
        return len(self.size)


def longest(up: float) -> float:
    """How long [s] water thrown up this fast is seen (mist longer than drops)."""
    return 3.6 * max(float(up), 0.0) / G


def slowest(cell: float) -> float:
    """The slowest throw [m/s] that is drawn on a grid with cells of this size [m]."""
    return float(np.sqrt(2 * G * LEAST * max(cell, 0.0)))


def throw(sources: Sources, t0: float, t1: float, seed: int, amount: float = 1.0) -> Thrown:
    """What the sources throw from t0 to t1. The same ``seed`` throws the same."""
    rng = np.random.default_rng(seed)
    index = np.flatnonzero(sources.up > 0)
    up, long = sources.up[index], sources.long[index]
    # it goes up in jets: each place has its strong moments and its weak ones
    beat = 0.45 * float(np.median(up)) / G if len(up) else 1.0
    beats = int(np.clip(np.ceil((t1 - t0) / max(beat, 1e-6)), 1, 64))
    jets = 0.40 + 0.60 * rng.random((len(up), beats)) ** 1.5
    parts = []
    for kind, many in ((DROPS, 30.0), (MIST, 16.0)):
        # as many as hide each other as much at any scale: one for its size along the
        # edge, some to a flight
        flight = up / G
        size = (0.32 if kind == DROPS else 0.55) * up * up / (2 * G)
        due = amount * many * long / np.maximum(size, 1e-9) * (t1 - t0) / np.maximum(flight, 1e-9)
        n = np.floor(due + rng.random(len(due))).astype(np.int64)
        total = int(n.sum())
        if total > 4 * MOST:  # thinner everywhere rather than cut off somewhere
            n = np.floor(due * (4 * MOST / total) + rng.random(len(due))).astype(np.int64)
        i = np.repeat(np.arange(len(up)), n)
        m = len(i)
        s = index[i]
        birth = t0 + (t1 - t0) * rng.random(m)
        # most of it low, a little flies as high as it can
        moment = np.minimum(((birth - t0) / max(t1 - t0, 1e-9) * beats).astype(int), beats - 1)
        share = (0.45 + 0.55 * rng.random(m)) * jets[i, moment]
        if kind == MIST:
            share *= 0.9
        aside = rng.normal(0.0, 0.16, (m, 2)) * up[i, None]
        velocity = np.column_stack([sources.along[s] + aside, up[i] * share])
        start = sources.at[s].copy()
        start[:, :2] += rng.normal(0.0, 0.35, (m, 2)) * long[i, None]
        # (where the place was at the birth: it is given for the middle of the time)
        start[:, :2] += sources.moves[s] * (birth - 0.5 * (t0 + t1))[:, None]
        parts.append(
            Thrown(
                birth,
                start,
                velocity,
                size[i] * rng.uniform(0.6, 1.3, m) * (0.4 + 0.6 * share),
                rng.uniform(0, 2 * np.pi, m),
                np.full(m, kind),
                flight[i] * share,
            )
        )
    names = ("birth", "start", "velocity", "size", "turn", "kind", "rise")
    return Thrown(*(np.concatenate([getattr(p, n) for p in parts]) for n in names))


def fly(thrown: list[Thrown], time: float) -> Spray:
    """Where all that is still in the air is at a time."""
    out = []
    for t in thrown:
        age = time - t.birth
        # drops fall back in about two rises, mist hangs on
        life = np.where(t.kind == DROPS, 2.3, 3.6) * t.rise
        on = (age >= 0) & (age < life)
        if not on.any():
            continue
        age, kind = age[on], t.kind[on]
        rise, part = np.maximum(t.rise[on], 1e-6), age / life[on]
        drag = np.where(kind == DROPS, 0.35, 1.7) / rise
        ends = np.zeros((len(age), 3))
        # as fast as it falls in the end: mist, fine as it is, sinks slowly
        ends[:, 2] = np.where(kind == DROPS, -G / drag, -0.22 * G * rise)
        slowed = ((1 - np.exp(-drag * age)) / drag)[:, None]
        at = t.start[on] + ends * age[:, None] + (t.velocity[on] - ends) * slowed
        size = t.size[on] * np.where(kind == DROPS, 0.55 + 0.9 * part, 0.5 + 1.5 * part)
        opacity = np.where(
            kind == DROPS,
            0.95 * np.clip(6 * part, 0, 1) * (1 - part) ** 0.8,
            0.50 * np.clip(5 * part, 0, 1) * (1 - part) ** 1.4,
        )
        over = at[:, 2] > t.start[on][:, 2] - 0.4 * size  # not under the water again
        out.append(Spray(at[over], size[over], opacity[over], t.turn[on][over], kind[over]))
    if not out:
        return Spray(np.zeros((0, 3)), *(np.zeros(0) for _ in range(4)))
    names = ("at", "size", "opacity", "turn", "kind")
    made = Spray(*(np.concatenate([getattr(s, n) for s in out]) for n in names))
    chosen = []
    for kind in (DROPS, MIST):
        of = np.flatnonzero(made.kind == kind)
        if len(of) > MOST:  # every so-manieth, the same ones as long as they fly
            of = of[np.argsort(made.turn[of], kind="stable")[:MOST]]
        chosen.append(of)
    keep = np.concatenate(chosen)
    return Spray(*(getattr(made, n)[keep] for n in names))


# ======================================================================== drawing
def _pictures(n: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """(drops, mist): the opacity of a splash of drops and of a wisp of mist, (n, n)."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(5)
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / n * 2 - 1
    r = np.hypot(x, y)
    round_off = np.clip((1 - r) / 0.45, 0, 1)
    round_off = round_off * round_off * (3 - 2 * round_off)
    noise = sum(
        gaussian_filter(rng.standard_normal((n, n)), s, mode="wrap") * s for s in (3, 7, 14)
    )
    noise = (noise - noise.min()) / np.ptp(noise)
    mist = np.clip(1.7 * (noise - 0.25), 0, 1) * round_off
    # drops: many small, few large, in the wisps of another veil (evenly around the middle
    # they looked like a dandelion)
    veil = np.clip(1.6 * (np.rot90(noise) - 0.24), 0, 1) * round_off
    drops = np.zeros((n, n), np.float32)
    for at in rng.choice(n * n, 520, p=(veil / veil.sum()).ravel()):
        cx, cy = x.flat[at] + rng.normal(0, 0.03), y.flat[at] + rng.normal(0, 0.03)
        radius = 0.009 + 0.026 * rng.random() ** 5
        spot = np.clip((radius - np.hypot(x - cx, y - cy)) * n / 2 + 0.7, 0, 1)
        drops = np.maximum(drops, spot * rng.uniform(0.5, 1.0))
    drops = np.maximum(drops, 0.34 * veil)
    return drops.astype(np.float32), mist.astype(np.float32)


class SprayView:
    """The spray in a scene: two clouds of points drawn as pictures."""

    def __init__(self) -> None:
        import pygfx as gfx

        self.group = gfx.Group(name="spray")
        self.group.render_order = 20  # over the water
        self._clouds = []
        for picture in _pictures():
            rgba = np.ones((*picture.shape, 4), np.uint8) * 255
            rgba[..., 3] = np.round(255 * picture)
            texture = gfx.Texture(rgba, dim=2, generate_mipmaps=True, colorspace="physical")
            material = gfx.PointsSpriteMaterial(
                sprite=texture,
                size_mode="vertex",
                size_space="world",
                color_mode="vertex",
                rotation_mode="vertex",
                alpha_mode="blend",
                depth_write=False,
                pick_write=False,
            )
            cloud = gfx.Points(self._geometry(1), material)
            cloud.visible = False
            self.group.add(cloud)
            self._clouds.append(cloud)
        self._spray: Spray | None = None

    @staticmethod
    def _geometry(n: int):
        import pygfx as gfx

        return gfx.Geometry(
            positions=np.zeros((n, 3), np.float32),
            sizes=np.zeros(n, np.float32),
            rotations=np.zeros(n, np.float32),
            colors=np.zeros((n, 4), np.float32),
        )

    @property
    def shown(self) -> int:
        return len(self._spray) if self._spray is not None else 0

    def set(self, spray: Spray | None, amount: float = 1.0) -> None:
        """Show a time's spray (None: none), ``amount`` times as dense."""
        self._spray = spray
        for kind, cloud in enumerate(self._clouds):
            of = np.flatnonzero(spray.kind == kind) if spray is not None else ()
            cloud.visible = bool(len(of))
            if not len(of):
                continue
            if cloud.geometry.positions.nitems < len(of):  # room for some more, too
                cloud.geometry = self._geometry(int(1.5 * len(of)) + 64)
            g = cloud.geometry
            n = len(of)
            g.positions.data[:n] = spray.at[of]
            g.sizes.data[:n] = spray.size[of]
            g.rotations.data[:n] = spray.turn[of]
            g.colors.data[:n, 3] = np.minimum(spray.opacity[of] * amount, 1.0)
            for buffer in (g.positions, g.sizes, g.rotations):
                buffer.draw_range = (0, n)
                buffer.update_full()

    def light(self, colour) -> None:
        """The light on it, red, green and blue (sRGB)."""
        for cloud in self._clouds:
            if cloud.visible:
                colors = cloud.geometry.colors
                colors.data[:, :3] = np.clip(np.asarray(colour, np.float32), 0.0, 1.0)
                colors.update_full()
