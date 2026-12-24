# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A helicopter's turning rotor and its jet, drawn from what CORAL computed
(:mod:`lagoonviz.core.coral.rotors`).

A rotor turns some 50 degrees from picture to picture, and its jet is air: neither is seen
in the results. Both are **drawn, not computed**, by the numbers of the run:

- the **blades** as they are smeared while a shutter is open for half the time from picture
  to picture, in the disc's place and attitude;
- the **jet** by the water it carries: spray blown outwards along a wet deck, from under
  the disc as far as the deck reaches, and thrown up from the sea where the jet misses the
  deck. The channel ``_outwash`` is its speed (and, by its square, how much there is),
  ``_on_deck`` how it is shared between deck and sea; the wind takes it along.

A piece of the spray flies by its age alone, from the rotor's place when it was born: the
same time gives the same picture, played forwards, backwards or as a film. The pieces are
those of the Sea look's spray (:mod:`lagoonviz.render.spray`), in its light.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from lagoonviz.core.coral.rotors import HeliRotor
from lagoonviz.render.spray import DROPS, MIST, Spray

#: pieces are born every so many seconds, and none is seen longer than this [s]
SLOT, LIFE = 0.05, 2.8
#: the outwash [m/s] that blows as much spray as is drawn at most
STRONG = 24.0
#: per slot: (streaks, mist) on a deck, (streaks, mist, drops) on the sea
ON_DECK, ON_SEA = (150, 20), (150, 26, 70)
#: blades are drawn from this share of the radius on; the shutter is open for this share of
#: the time between two pictures, at least this long [s]
ROOT, OPEN, SHORTEST = 0.10, 0.17, 0.004
#: the colour of blades (linear) and how much the whole disc shades
BLADE, DISC = (0.012, 0.013, 0.015), 0.035
#: the blades from above, in the daylight, and their painted tips
LIT, TIP = (0.035, 0.037, 0.040), (0.62, 0.40, 0.03)


def _across(shaft: np.ndarray, ahead: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors in the plane across a shaft: forward, and to the left of it."""
    one = ahead - shaft * float(ahead @ shaft)
    one = one / max(float(np.linalg.norm(one)), 1e-12)
    return one, np.cross(shaft, one)


# ======================================================================== the blades
def blades(rotor: HeliRotor, time: float, step: float | None = None, eye=None):
    """The rotor at a time as it is seen: (points (n, 3), triangles, colours (n, 4)): a
    sector per blade, as wide as it sweeps while the shutter is open and as faint as that
    makes it, over a disc hardly seen. ``step``: the time from picture to picture [s];
    ``eye``: where they are seen from: dark from below, in the light from above."""
    now = rotor.at(time)
    hub, shaft = now.hub[0], now.shaft[0]
    one, left = _across(shaft, now.ahead[0])
    r = rotor.radius * np.linspace(ROOT, 1.0, 9)
    swept = min(rotor.speed * max(OPEN * (step or 0.0), SHORTEST), 2 * np.pi / rotor.blades)
    wide = rotor.chord / r  # the angle a blade covers itself
    foot, top = 0.5 * (swept + wide), 0.5 * np.abs(swept - wide)
    height = np.minimum(wide / swept, 1.0) * 0.92
    angles, alphas, radii = [], [], []
    for b in range(rotor.blades):
        middle = rotor.speed * time + 2 * np.pi * b / rotor.blades
        angles.append(middle + np.stack([-foot, -top, top, foot], axis=1))
        alphas.append(np.outer(height, [0.0, 1.0, 1.0, 0.0]))
        radii.append(np.repeat(r[:, None], 4, axis=1))
    n = 72
    around = np.linspace(0, 2 * np.pi, n + 1)
    angles.append(np.tile(around, (3, 1)))
    radii.append(np.outer(rotor.radius * np.array([ROOT, 0.96, 1.0]), np.ones(n + 1)))
    alphas.append(np.outer([DISC, DISC, 0.0], np.ones(n + 1)))
    above = 0.0
    if eye is not None:
        way = np.asarray(eye, float) - hub
        above = float(_smooth(0.5 + 6.0 * (way @ shaft) / max(np.linalg.norm(way), 1e-9)))
    shade = np.asarray(BLADE) * (1 - above) + np.asarray(LIT) * above
    points, triangles, colours, offset = [], [], [], 0
    for angle, radius, alpha in zip(angles, radii, alphas, strict=True):
        rows, columns = angle.shape
        # coned upwards a little, as blades under load are, or as CORAL computed them
        rise = 0.05 * radius
        if now.flap is not None:
            up, forward, over = now.flap[0]
            rise = np.sin(up - forward * np.cos(angle) - over * np.sin(angle)) * radius
        points.append(
            hub
            + (radius * np.cos(angle))[..., None] * one
            + (radius * np.sin(angle))[..., None] * left
            + rise[..., None] * shaft
        )
        i = np.arange((rows - 1) * columns).reshape(rows - 1, columns)[:, :-1].ravel() + offset
        triangles.append(np.stack([i, i + 1, i + columns], axis=1))
        triangles.append(np.stack([i + 1, i + columns + 1, i + columns], axis=1))
        colour = np.empty((rows * columns, 4))
        colour[:, :3], colour[:, 3] = shade, alpha.ravel()
        if columns == 4:  # a blade, with its painted tip
            tip = np.repeat(r > 0.93 * rotor.radius, columns)
            colour[tip, :3] = np.multiply(TIP, 0.35 + 0.65 * above)
        colours.append(colour)
        offset += rows * columns
    return (
        np.concatenate([p.reshape(-1, 3) for p in points]).astype(np.float32),
        np.concatenate(triangles).astype(np.uint32),
        np.concatenate(colours).astype(np.float32),
    )


# ======================================================================== the jet
def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@dataclass(frozen=True)
class _Sort:
    """A sort of piece: its kind (spray.py), born between so many radii from the jet's
    middle, seen for so long [s], from one size to another [m], how dense, its streak (the
    way flown in this time [s]) and whether it falls."""

    kind: int
    out: tuple[float, float]
    life: float
    size: tuple[float, float]
    dense: float
    streak: float = 0.0
    falls: float = 0.0


#: what is seen of the jet on a deck and on the sea: streaks of water that run off along it,
#: the mist they turn into, and drops thrown up
DECK_SORTS = (
    _Sort(DROPS, (0.35, 1.15), 0.60, (0.014, 0.024), 0.055, 0.035),
    _Sort(MIST, (0.55, 1.35), 1.8, (1.0, 3.8), 0.075),
)
SEA_SORTS = (
    _Sort(DROPS, (0.60, 1.50), 0.70, (0.030, 0.045), 0.15, 0.055),
    _Sort(MIST, (0.75, 1.60), 2.7, (1.6, 6.0), 0.07),
    _Sort(DROPS, (0.75, 1.50), 0.95, (0.05, 0.03), 0.70, 0.02, 6.0),
)


def _blown(rng, n: int, number: int, sort: _Sort) -> dict:
    """The numbers of ``n`` pieces of a slot: always as many are drawn, so that a piece
    stays the same whatever else changes."""
    low, high = sort.out
    return dict(
        sort=np.full(n, number),
        born=rng.random(n) * SLOT,
        angle=rng.uniform(0, 2 * np.pi, n),
        out=low + (high - low) * rng.random(n) ** 0.7,
        fast=rng.uniform(0.35, 0.75, n),
        up=rng.random(n),
        big=rng.uniform(0.6, 1.4, n),
        life=sort.life * rng.uniform(0.6, 1.0, n),
        seed=rng.random(n),
        chance=rng.random(n),
    )


def _together(parts: list[dict]) -> dict:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def wash(
    rotor: HeliRotor, time: float, sea: Callable[[np.ndarray], np.ndarray] | None = None
) -> Spray:
    """The spray a rotor's jet blows off its deck and the sea, at a time. ``sea``: the
    height of the water at places (n, 2); None: no sea there."""
    span = rotor.span()
    if span is None:
        return Spray.none()
    first, last = int(np.floor((time - LIFE) / SLOT)), int(np.floor(time / SLOT))
    slots = [k for k in range(first, last + 1) if span[0] <= k * SLOT <= span[1]]
    if not slots:
        return Spray.none()
    states = rotor.at(np.array(slots) * SLOT)
    name = zlib.crc32(rotor.name.encode())
    strength = np.minimum(states.outwash / STRONG, 1.3) ** 2
    parts = []
    for i, k in enumerate(slots):
        if strength[i] < 0.02:
            continue
        rng = np.random.default_rng([name, k + 2**31])
        for made in (
            _off_deck(rotor, states, i, strength[i], time - k * SLOT, rng),
            _off_sea(rotor, states, i, strength[i], time - k * SLOT, rng, sea),
        ):
            if made is not None and len(made):
                parts.append(made)
    return Spray.together(parts)


def _flown(p: dict, sorts, age, start, outwards, speed, normal, rise, wind) -> Spray:
    """Pieces at their age: they start along ``outwards``, slow down as the jet spreads,
    rise, and go with the wind more and more."""
    tau = 0.8
    slowed = np.exp(-age / tau)
    part = age / p["life"]
    way = speed * tau * (1 - slowed)
    drift = np.zeros_like(start)
    drift[:, :2] = wind * (age - tau * (1 - slowed))[:, None]
    at = start + outwards * way[:, None] + drift
    at += normal * (rise * tau * (1 - np.exp(-age / tau)))[:, None]
    velocity = outwards * (speed * slowed)[:, None] + normal * (rise * slowed)[:, None]
    velocity[:, :2] += wind * (1 - slowed)[:, None]
    kind, first, last, dense, streak, falls = (
        np.array(v, float)[p["sort"]]
        for v in zip(*((s.kind, *s.size, s.dense, s.streak, s.falls) for s in sorts), strict=True)
    )
    at[:, 2] -= 0.5 * falls * age**2
    velocity[:, 2] -= falls * age
    size = p["big"] * (first + (last - first) * np.sqrt(np.clip(part, 0, 1)))
    seen = _smooth(part / 0.12) * np.clip(1 - part, 0, 1) ** 1.2
    return Spray(
        at,
        velocity * streak[:, None],
        size,
        dense * seen,
        np.clip(0.25 + 0.75 * part, 0, 1),
        p["seed"],
        kind,
        start[:, 2],
    )


def _alive(p: dict, age: float, share: float) -> tuple[dict, np.ndarray]:
    ages = age - p["born"]
    kept = (ages >= 0) & (ages < p["life"]) & (p["chance"] < share)
    return {k: v[kept] for k, v in p.items()}, ages[kept]


def _under(hub, shaft, place, normal) -> tuple[np.ndarray, float] | None:
    """Where the shaft's line meets a plane under the rotor, and how far below it is."""
    down = float(shaft @ normal)
    far = float((hub - place) @ normal)
    if down < 0.3 or far <= 0:
        return None
    return hub - shaft * (far / down), far


def _off_deck(rotor, states, i, strength, age, rng) -> Spray | None:
    sorts = DECK_SORTS
    p = _together([_blown(rng, ON_DECK[j], j, sort) for j, sort in enumerate(sorts)])
    if states.middle is None or states.on_deck[i] < 0.02:
        return None
    p, ages = _alive(p, age, min(strength, 1.0))
    if not len(ages):
        return None
    middle, normal, along = states.middle[i], states.normal[i], states.along[i]
    across = np.cross(normal, along)
    met = _under(states.hub[i], states.shaft[i], middle, normal)
    if met is None or met[1] > 6 * rotor.radius:
        return None
    outwards = np.cos(p["angle"])[:, None] * along + np.sin(p["angle"])[:, None] * across
    start = met[0] + outwards * (rotor.radius * p["out"])[:, None]
    x, y = (start - middle) @ along, (start - middle) @ across
    on = (np.abs(x) < 0.5 * rotor.deck.size[0]) & (np.abs(y) < 0.5 * rotor.deck.size[1])
    if not on.any():
        return None
    p, ages, outwards, start = {k: v[on] for k, v in p.items()}, ages[on], outwards[on], start[on]
    start = start + normal * (0.05 + 0.25 * p["up"])[:, None]
    speed = states.outwash[i] * p["fast"]
    rise = 0.3 + 1.1 * p["up"]
    return _flown(p, sorts, ages, start, outwards, speed, normal, rise, rotor.wind)


def _off_sea(rotor, states, i, strength, age, rng, sea) -> Spray | None:
    sorts = SEA_SORTS
    p = _together([_blown(rng, ON_SEA[j], j, sort) for j, sort in enumerate(sorts)])
    share = 1.0 - float(states.on_deck[i])
    if sea is None or share < 0.02:
        return None
    up = np.array([0.0, 0.0, 1.0])
    hub, shaft = states.hub[i], states.shaft[i]
    level = float(sea(hub[None, :2])[0])
    met = _under(hub, shaft, np.array([hub[0], hub[1], level]), up)
    if met is None:
        return None
    near = min(4 * rotor.radius / max(met[1], 1e-9), 1.0) ** 4  # too high: it spreads out
    p, ages = _alive(p, age, min(strength * near, 1.0))
    if not len(ages):
        return None
    outwards = np.stack([np.cos(p["angle"]), np.sin(p["angle"]), np.zeros(len(ages))], axis=1)
    start = met[0] + outwards * (rotor.radius * p["out"])[:, None]
    if states.middle is not None and rotor.deck.body in rotor.cogs:  # not where the ship is
        across = np.cross(states.normal[i], states.along[i])
        off = np.abs((start - states.middle[i]) @ across) > 0.5 * rotor.deck.size[1] + 1.2
        if not off.any():
            return None
        p = {k: v[off] for k, v in p.items()}
        ages, outwards, start = ages[off], outwards[off], start[off]
    start[:, 2] = sea(start[:, :2]) + 0.05
    speed = states.outwash[i] * p["fast"]
    rise = np.array([[0.3, 1.2], [0.6, 3.0], [1.0, 4.5]])[p["sort"]]  # streaks lie low
    rise = rise[:, 0] + rise[:, 1] * p["up"] ** 1.5
    return _flown(p, sorts, ages, start, outwards, speed, up, rise, rotor.wind)


# ======================================================================== in the scene
class RotorView:
    """The rotors of a scene and their wash."""

    def __init__(self) -> None:
        import pygfx as gfx

        from lagoonviz.render.spray import SprayView

        self.group = gfx.Group(name="rotors")
        self._mesh = None
        self.wash = SprayView()
        self.group.add(self.wash.group)

    @property
    def shown(self) -> bool:
        return self._mesh is not None and self._mesh.visible

    def set(
        self, rotors: list[HeliRotor], time, step=None, sea=None, wet=False, sun=None, eye=None
    ) -> None:
        """Show the rotors at a time; ``wet``: with their wash, over the ``sea``, lit from
        the ``sun``'s direction, seen from ``eye``."""
        import pygfx as gfx

        there = []
        for rotor in rotors:
            span = rotor.span()
            if span is not None and span[0] - 1e-6 <= time <= span[1] + 1e-6:
                there.append(rotor)
        blown = Spray.together([wash(r, time, sea) for r in there]) if wet else None
        # thin as it is, the light goes through it: it does not lie in its own shadow
        lit = None
        if blown is not None and sun is not None:
            one = np.ones(len(blown), np.float32)
            lit = tuple(float(v) for v in sun), (0.8 * one, one)
        self.wash.set(blown, 1.0, lit)
        if not there:
            if self._mesh is not None:
                self._mesh.visible = False
            return
        points, triangles, colours, offset = [], [], [], 0
        for rotor in there:
            p, t, c = blades(rotor, time, step, eye)
            points.append(p)
            triangles.append(t + offset)
            colours.append(c)
            offset += len(p)
        points, colours = np.concatenate(points), np.concatenate(colours)
        if self._mesh is None or self._mesh.geometry.positions.nitems != len(points):
            if self._mesh is not None:
                self.group.remove(self._mesh)
            geometry = gfx.Geometry(
                positions=points, indices=np.concatenate(triangles), colors=colours
            )
            material = gfx.MeshBasicMaterial(
                color_mode="vertex",
                side="both",
                alpha_mode="blend",
                depth_write=False,
                pick_write=False,
            )
            self._mesh = gfx.Mesh(geometry, material)
            self._mesh.render_order = 19  # over the water, under the spray
            self.group.add(self._mesh)
        else:
            for name, data in (("positions", points), ("colors", colours)):
                buffer = getattr(self._mesh.geometry, name)
                buffer.data[:] = data
                buffer.update_full()
        self._mesh.visible = True
