# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The Sea look's spray: water thrown up where a crest breaks, where waves hit a wall, a
pile or stones, and at a moving hull's bow.

Where it starts and how fast comes from the results, by the same places as the foam
(:mod:`lagoonviz.render.foam_layer`): the crest's own height and speed, or the water's
speed into the wall. From there it is drawn, not computed, after what such a jet does:

- it leaves as a **sheet**: water thrown up side by side and one after the other flies
  together (:func:`_together`), so the sheet has fingers, not a cloud's round heaps; it
  thins out and tears on its way;
- **drops** fly on ahead of it and out of its edges, each on its own path, seen as streaks
  along it as a camera sees them;
- **mist** stays behind, soft, and sinks slowly.

It is seen at one output after the other, in the window and in films. Where these are far
apart for a throw, its clock runs slower (:func:`slowed`): it grows, hangs and falls over
some pictures instead of flashing up in one.

Every piece flies a closed formula of its age, under gravity and slowed by the air: a time
has one picture, and nothing has to be computed from output to output. Heights follow from
the speed (v^2 / 2g), so a flume's spray is as small as its waves.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import lru_cache

import numpy as np

G = 9.81
SHEET, DROPS, MIST = 0, 1, 2
KINDS = (SHEET, DROPS, MIST)
#: at most so many pieces of a kind at a time
MOST = {SHEET: 16000, DROPS: 120000, MIST: 4000}
#: water thrown less high than this share of the grid's cells is not drawn: nobody sees it
LEAST = 0.04
#: how long the shutter is open, in times a throw takes to its top: the drops' streaks
SHUTTER = 0.045
#: over how many outputs, at least about, a throw is seen; its clock runs no slower for it
#: than this many times (outputs farther apart than waves say nothing of a throw anyway)
SEEN, SLOWEST = 5.0, 4.0
#: a place goes on throwing, weaker and weaker, for at most so many outputs
AFTER = 4.0
#: and each piece comes in full over so many outputs
COMES = 0.5


class _Pieces:
    """Arrays of one length that belong together (a dataclass of them)."""

    @classmethod
    def together(cls, parts: list):
        parts = [p for p in parts if len(p)]
        if not parts:
            return cls.none()
        return cls(*(np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(cls)))

    @classmethod
    def none(cls):
        return cls(*(np.zeros((0, *f.metadata.get("shape", ()))) for f in fields(cls)))

    def __len__(self) -> int:
        return len(getattr(self, fields(self)[0].name))

    def __getitem__(self, chosen):
        return type(self)(*(getattr(self, f.name)[chosen] for f in fields(self)))


@dataclass
class Sources(_Pieces):
    """Places that throw water at an output: where (n, 3), how fast up [m/s], the level
    velocity (n, 2) it starts with, the length of edge each stands for [m], and how the
    places themselves move (n, 2)."""

    at: np.ndarray
    up: np.ndarray
    along: np.ndarray
    long: np.ndarray
    moves: np.ndarray

    @classmethod
    def none(cls):
        return cls(*(np.zeros(s) for s in ((0, 3), 0, (0, 2), 0, (0, 2))))


@dataclass
class Thrown(_Pieces):
    """Pieces thrown between two outputs: each with its birth [s], start, first velocity,
    size [m], a number of its own (0..1), its kind, the time [s] to its own top and that of
    the strongest throw at its place, how many times finer it is than by the height, how
    many times slower its clock runs, how long it is seen and how long it takes to
    come in full [s], and how the place it came from moves."""

    birth: np.ndarray
    start: np.ndarray
    velocity: np.ndarray
    size: np.ndarray
    seed: np.ndarray
    kind: np.ndarray
    rise: np.ndarray
    scale: np.ndarray
    fine: np.ndarray
    slow: np.ndarray
    life: np.ndarray
    comes: np.ndarray
    moves: np.ndarray

    @classmethod
    def none(cls):
        return cls(*(np.zeros(s) for s in (0, (0, 3), (0, 3), 0, 0, 0, 0, 0, 0, 0, 0, 0, (0, 2))))


@dataclass
class Spray(_Pieces):
    """The spray at a time: per piece its middle, its streak (the way it flies while the
    shutter is open, n x 3), size, opacity, how torn it is (0..1), its number, kind, and
    the height of the water it came from."""

    at: np.ndarray
    streak: np.ndarray
    size: np.ndarray
    opacity: np.ndarray
    torn: np.ndarray
    seed: np.ndarray
    kind: np.ndarray
    base: np.ndarray

    @classmethod
    def none(cls):
        return cls(*(np.zeros(s) for s in ((0, 3), (0, 3), 0, 0, 0, 0, 0, 0)))


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def slowed(up, step: float):
    """How many times slower the clock of water thrown up this fast runs where a picture
    is shown every ``step`` seconds."""
    flight = 2.0 * np.maximum(up, 1e-6) / G
    return np.minimum(np.hypot(1.0, SEEN * step / flight), SLOWEST)


def seen(up, step: float) -> np.ndarray:
    """How much there is of water thrown up this fast in a film with a picture every ``step``
    seconds: all of it while :func:`slowed` keeps it there from picture to picture, nothing
    where each picture would have other drops, a flicker all over the water."""
    flight = 2.0 * np.maximum(up, 1e-6) / G
    needed = np.maximum(SEEN * step / flight, 1e-9)
    return 1.0 - _smooth(np.log(np.maximum(needed / SLOWEST, 1e-9)) / np.log(3.0))


def longest(up: float, step: float = 0.0) -> float:
    """How long [s] water thrown up at most this fast is seen (mist the longest)."""
    up = max(float(up), 0.0)
    if not up:
        return 0.0
    return min(2.7 * np.hypot(up / G, 0.5 * SEEN * step), 2.7 * SLOWEST * up / G) + AFTER * step


def slowest(cell: float) -> float:
    """The slowest throw [m/s] that is drawn on a grid with cells of this size [m]."""
    return float(np.sqrt(2 * G * LEAST * max(cell, 0.0)))


# ======================================================================== the throw
@lru_cache(maxsize=1)
def _waves() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The waves that make up :func:`_together`, for cells of 1 m: per octave and field
    their wave numbers, frequencies and phases."""
    rng = np.random.default_rng(21)
    length = np.repeat(0.5 * 2.0 ** np.arange(6), 4)
    angle = rng.uniform(0, 2 * np.pi, (3, len(length)))
    k = 2 * np.pi / length * rng.uniform(0.8, 1.25, (3, len(length)))
    slow = 0.9 * np.sqrt(G * k) * rng.choice([-1.0, 1.0], k.shape)
    phase = rng.uniform(0, 2 * np.pi, k.shape)
    return np.stack([k * np.cos(angle), k * np.sin(angle)]), slow, phase


def _together(xy: np.ndarray, time: np.ndarray, cell: float) -> np.ndarray:
    """(3, n) smooth fields in place and time, of all sizes from half a grid cell to some
    cells, about -1..1: what is thrown side by side and one after the other flies alike."""
    k, slow, phase = _waves()
    x, t = xy / cell, np.asarray(time) / np.sqrt(cell)
    out = np.empty((3, len(x)))
    whole = 2 * np.pi
    for f in range(3):
        turn = np.column_stack([x, t]) @ np.stack([k[0, f], k[1, f], slow[f]]) + phase[f]
        turn -= whole * np.floor(turn / whole)  # (small: single precision does for its sine)
        out[f] = np.sin(turn.astype(np.float32)).sum(axis=1)
    return out / np.sqrt(0.5 * k.shape[2]) * 0.6


#: per kind: pieces to its size (drops: to the throw's height) along the edge and to a
#: flight, size in throw heights, scatter of its velocity in the throw's
_MANY = {SHEET: 85.0, DROPS: 16000.0, MIST: 24.0}
_SIZE = {SHEET: 0.15, DROPS: 0.0042, MIST: 0.60}
_SCATTER = {SHEET: 0.045, DROPS: 0.075, MIST: 0.07}


def throw(
    now: Sources,
    t0: float,
    t1: float,
    seed: int | list[int],
    cell: float = 1.0,
    before: Sources | None = None,
    span: tuple[float, float] | None = None,
    fine: float = 1.0,
    step: float = 0.0,
) -> Thrown:
    """What is thrown from t0 to t1: by the places ``before`` (as at t0) less and less, by
    those ``now`` (as at t1) more and more. The same ``seed`` throws the same. ``span``:
    the times of ``before`` and ``now`` where t0 to t1 is only a part of it. ``fine``: so
    many times smaller the drops are than such a throw's, and the more of them, as far as
    :data:`MOST` allows. ``step``: the time from picture to picture [s]."""
    first, last = span or (t0, t1)
    rng = np.random.default_rng(seed)
    if before is None:
        turns = [(now, last, lambda at: np.ones(len(at)))]
    else:
        turns = [(before, first, lambda at: 1 - at), (now, last, lambda at: at)]
    parts = []
    for places, its_time, part in turns:
        places = places[places.up > 0]
        if not len(places) or not t1 > t0:
            continue
        slow = slowed(places.up, step)
        flight = places.up / G * slow
        height = places.up**2 / (2 * G)
        for kind in KINDS:
            unit = height if kind == DROPS else _SIZE[kind] * height
            # (a wave throws for a part of the slower flight only: more at a time)
            due = _MANY[kind] * places.long / unit * (t1 - t0) / flight * np.sqrt(slow)
            # too many: first those of the low throws go, which are hardly seen
            most = (
                (0.8 if kind == DROPS else 1.5)
                * MOST[kind]
                * float(np.sqrt(slow.mean()))
                * (t1 - t0)
                / max(float(np.quantile(flight, 0.9)), t1 - t0)
            )
            if due.sum() > most:
                due = due * np.minimum(height / np.quantile(height, 0.95), 1.0) ** 2
            room = most / max(due.sum(), 1e-9)
            finer = float(np.clip(room ** (2 / 3), 1.0, fine)) if kind == DROPS else 1.0
            due = due * min(room, finer**1.5)
            i = np.repeat(np.arange(len(due)), np.floor(due + rng.random(len(due))).astype(int))
            birth = t0 + (t1 - t0) * rng.random(len(i))
            kept = rng.random(len(i)) < part((birth - first) / (last - first))
            parts.append(
                _pieces(rng, places[i[kept]], kind, birth[kept], its_time, cell, finer, step)
            )
    return Thrown.together(parts)


def _pieces(rng, places: Sources, kind: int, birth, its_time, cell, fine, step) -> Thrown:
    """Pieces of a kind thrown one from each of the places (some times the same place)."""
    n = len(places)
    if not n:
        return Thrown.none()
    # not all at once: it goes on after the first throw, weaker and weaker
    after = np.minimum(rng.gamma(2.0, 0.7, n), AFTER)
    birth = birth + step * after
    up = places.up * (1 - 0.2 * after / AFTER if step > 0 else 1.0)
    height = up**2 / (2 * G)
    start = places.at.copy()
    start[:, :2] += rng.uniform(-0.6, 0.6, (n, 2)) * places.long[:, None]
    start[:, :2] += places.moves * (birth - its_time)[:, None]
    # (the fingers change by the same slower clock, of a throw as high as a cell)
    pace = float(slowed(np.sqrt(2 * G * cell), step))
    strong, *aside = _together(start[:, :2] - places.moves * birth[:, None], birth / pace, cell)
    jet = np.clip(0.58 + 0.30 * strong, 0.12, 1.0)
    own = rng.random(n)
    if kind == SHEET:  # a column from its foot to its top
        share = jet * (0.25 + 0.75 * own**0.85)
    elif kind == DROPS:  # with it, and some ahead of it
        share = jet * (0.45 + 0.60 * own) + 0.10 * rng.exponential(0.9, n) * jet
    else:
        share = jet * (0.30 + 0.45 * own)
    share = np.minimum(share, 1.0)
    velocity = np.empty((n, 3))
    velocity[:, :2] = (
        places.along
        + 0.13 * (up * share)[:, None] * np.stack(aside, axis=1)
        + rng.normal(0, _SCATTER[kind], (n, 2)) * up[:, None]
    )
    velocity[:, 2] = up * share * (1 + rng.normal(0, 0.04, n).clip(-0.1, 0.0))
    size = _SIZE[kind] * height
    if kind == DROPS:  # many fine ones, few large
        size = size / fine * np.minimum(np.exp(rng.normal(-0.35, 0.5, n)), 2.6)
    else:
        size = size * rng.uniform(0.6, 1.35, n) * (0.45 + 0.55 * share)
    rise = velocity[:, 2] / G
    one = np.ones(n)
    slow = slowed(places.up, step)
    life = 2.6 * up / G if kind == MIST else {SHEET: 1.2, DROPS: 2.4}[kind] * rise
    return Thrown(
        birth,
        start,
        velocity,
        size,
        rng.random(n),
        kind * one,
        rise,
        up / G,
        fine * one,
        slow,
        np.maximum(life, 1e-6) * slow,
        np.maximum(0.05 * np.maximum(life, 1e-6) * slow, COMES * step),
        places.moves,
    )


def fly(thrown: list[Thrown], time: float, step: float = 0.0) -> Spray:
    """Where all that is still in the air is at a time; ``step``: from picture to picture of
    a film [s] (:func:`seen`)."""
    flying = []
    for t in thrown:
        whole = time - t.birth
        flying.append(t[(whole >= 0) & (whole < t.life)])
    flying = Thrown.together(flying)
    there = seen(G * flying.rise, step) if step > 0 and len(flying) else None
    if there is not None and there.min() < 1.0:
        flying, there = flying[there > 0.02], there[there > 0.02]
    parts = []
    for kind in KINDS:
        of = flying.kind == kind
        n = int(of.sum())
        if not n:
            continue
        # too many: always the same ones as long as they fly
        chosen = of & (flying.seed * n < MOST[kind])
        f = flying[chosen]
        if not len(f):
            continue
        whole = time - f.birth
        age, rise, part = whole / f.slow, np.maximum(f.rise, 1e-6), whole / f.life
        # the air slows fine drops more than large ones, and mist most
        if kind == DROPS:
            drag = np.clip(
                0.30 * _SIZE[DROPS] * (G * f.scale**2 / 2) / (f.fine * f.size), 0.08, 1.4
            )
            drag = drag / f.scale
        else:
            drag = {SHEET: 0.25, MIST: 1.7}[kind] / rise
        ends = np.zeros((len(f), 3))
        ends[:, 2] = -0.13 * G * rise if kind == MIST else -G / drag
        slowed = np.exp(-drag * age)[:, None]
        at = f.start + ends * age[:, None] + (f.velocity - ends) * (1 - slowed) / drag[:, None]
        at[:, :2] += f.moves * (whole - age)[:, None]  # (it stays with a hull)
        velocity = ends + (f.velocity - ends) * slowed
        streak = velocity * (SHUTTER * f.scale)[:, None]
        fade_in = _smooth(whole / f.comes)
        if kind == SHEET:
            size, opacity = f.size * (0.6 + 1.5 * part), 0.95 * fade_in * (1 - part**1.3)
            streak = streak * 1.6
        elif kind == DROPS:
            streak = streak / f.fine[:, None]
            size, opacity = f.size, 0.9 * fade_in * (1 - part) ** 0.6
        else:
            size, opacity = f.size * (0.5 + 1.6 * part), 0.26 * np.sin(np.pi * part**0.6)
        if there is not None:
            opacity = opacity * there[chosen]
        over = at[:, 2] > f.start[:, 2] - 0.3 * size  # not under the water again
        made = Spray(at, streak, size, opacity, part, f.seed, f.kind, f.start[:, 2])[over]
        parts.append(_torn_alone(made) if kind == SHEET and len(made) else made)
    return Spray.together(parts)


# ======================================================================== light
class _Cloud:
    """How much water is where in the air: the pieces' cover on a grid of cells, fixed in
    place and read smoothly, so nothing flickers as they fly through it."""

    def __init__(self, spray: Spray, cell: float) -> None:
        self.cell = cell
        self.low = np.floor(spray.at.min(axis=0) / cell).astype(np.int64) - 8
        high = np.ceil(spray.at.max(axis=0) / cell).astype(np.int64) + 8
        self.span = high - self.low + 1
        keys, weights = self._corners(spray.at)
        self.keys, at = np.unique(keys, return_inverse=True)
        cover = 0.55 * spray.opacity * (1 - 0.7 * spray.torn) * spray.size**2 / cell**2
        self.thick = np.bincount(at.ravel(), (weights * cover).ravel())

    def _corners(self, points):
        """(8, n) the cells around points, and how much each counts."""
        x = points / self.cell - 0.5
        whole = np.floor(x).astype(np.int64)
        part = x - whole
        keys, weights = [], []
        for corner in range(8):
            up = np.array([corner >> a & 1 for a in range(3)])
            i = np.clip(whole + up - self.low, 0, self.span - 1)
            keys.append((i[:, 2] * self.span[1] + i[:, 1]) * self.span[0] + i[:, 0])
            weights.append(np.where(up, part, 1 - part).prod(axis=1))
        return np.stack(keys), np.stack(weights)

    def near(self, points) -> np.ndarray:
        """As :meth:`at`, not smoothly: for the many drops."""
        i = np.floor(points / self.cell).astype(np.int64) - self.low
        i = np.clip(i, 0, self.span - 1)
        keys = (i[:, 2] * self.span[1] + i[:, 1]) * self.span[0] + i[:, 0]
        j = np.minimum(np.searchsorted(self.keys, keys), len(self.keys) - 1)
        return np.where(self.keys[j] == keys, self.thick[j], 0.0)

    def at(self, points) -> np.ndarray:
        keys, weights = self._corners(points)
        j = np.minimum(np.searchsorted(self.keys, keys), len(self.keys) - 1)
        return (np.where(self.keys[j] == keys, self.thick[j], 0.0) * weights).sum(axis=0)

    def through(self, points, direction, steps: int, smooth: bool = True) -> np.ndarray:
        """The share of light from a direction that comes through to points (white water
        passes it on: it is never dark inside)."""
        way = np.asarray(direction, float) * self.cell
        at = self.at if smooth else self.near
        depth = sum(at(points + k * way) for k in range(1, steps + 1))
        return 0.55 + 0.45 * np.exp(-0.30 * depth)


def _cell(spray: Spray, wide: float) -> float:
    """A grid's cell for these pieces [m]: a power of two, so that it hardly ever changes."""
    return 2.0 ** np.round(np.log2(max(wide * float(np.quantile(spray.size, 0.7)), 1e-6)))


def _torn_alone(sheet: Spray) -> Spray:
    """A sheet is one only where there is much water side by side: a piece on its own is
    torn to threads. (Between two sizes of cells, so that it never changes at once.)"""
    wide = np.log2(max(float(np.quantile(sheet.size, 0.7)), 1e-6))
    small = np.floor(wide)
    crowd = (1 - wide + small) * _Cloud(sheet, 2.0**small).at(sheet.at)
    crowd += (wide - small) * _Cloud(sheet, 2.0 ** (small + 1)).at(sheet.at)
    crowd = np.clip((crowd - 0.12) / 0.75, 0.0, 1.0)
    sheet.torn = 1 - (1 - sheet.torn) * (0.25 + 0.75 * crowd)
    sheet.opacity = sheet.opacity * (0.15 + 0.85 * crowd)
    return sheet


def shade(spray: Spray, sun) -> tuple[np.ndarray, np.ndarray]:
    """(sun, sky): the share of the sun's and of the sky's light that reaches each piece
    through the others: a plume is bright on its sunny side and greyer inside."""
    solid = spray.kind != DROPS
    if not solid.any():
        return np.ones(len(spray)), np.ones(len(spray))
    cloud = _Cloud(spray[solid], _cell(spray[solid], 1.1))
    light = np.ones((2, len(spray)))
    for of, smooth in ((solid, True), (~solid, False)):
        light[0, of] = cloud.through(spray.at[of], sun, 4, smooth)
        light[1, of] = cloud.through(spray.at[of], (0.0, 0.0, 1.0), 3, smooth)
    return light[0], light[1]


# ======================================================================== drawing
@lru_cache(maxsize=1)
def _noise(n: int = 256) -> np.ndarray:
    """(n, n, 4) uint8, a tile: billows, their slopes in x and y, and threads along x."""
    rng = np.random.default_rng(9)
    kx = np.fft.fftfreq(n)[None, :] * n
    ky = np.fft.fftfreq(n)[:, None] * n

    def field(stretch: float, power: float, low: float):
        k = np.hypot(kx * stretch, ky)
        k[0, 0] = 1e9
        spectrum = np.fft.fft2(rng.standard_normal((n, n))) * k**-power * (k > low)
        made = np.real(np.fft.ifft2(spectrum))
        order = np.empty(n * n)
        order[np.argsort(made, axis=None)] = np.linspace(0, 1, n * n)
        return order.reshape(n, n)

    billows = field(1.0, 1.75, 2.0)
    threads = 0.55 * field(5.0, 1.5, 3.0) + 0.45 * field(2.5, 1.2, 8.0)
    threads = (threads - threads.min()) / np.ptp(threads)
    dy, dx = (np.roll(billows, -1, a) - np.roll(billows, 1, a) for a in (0, 1))
    slopes = [np.clip(0.5 + 4.0 * d, 0, 1) for d in (dx, dy)]
    return np.round(255 * np.stack([billows, *slopes, threads], axis=-1)).astype(np.uint8)


_SHADER = """
{$ include 'pygfx.std.wgsl' $}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> Varyings {
    let piece = i32(index) / 6;
    var corners = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0));
    let uv = corners[i32(index) % 6];
    let look = load_s_looks(piece);      // size, opacity, sun, sky
    let streak = load_s_streaks(piece);  // the way flown while the shutter is open; torn
    let more = load_s_more(piece);       // its number, the water's height
    let centre = u_stdinfo.cam_transform * vec4<f32>(load_s_positions(piece), 1.0);
    let flown = (u_stdinfo.cam_transform * vec4<f32>(streak.xyz, 0.0)).xy;
    let far = length(flown);
    let turn = 6.2831853 * more.x;
    var axis = vec2<f32>(cos(turn), sin(turn));
    $$ if kind != 2
    if (far > 1e-9) { axis = flown / far; }
    $$ endif
    let depth = select(-centre.z, 1.0, is_orthographic());
    // a pixel here [m]: nothing is drawn thinner, but fainter
    let pixel = 2.0 * depth / (u_stdinfo.projection_transform[1][1] * u_stdinfo.physical_size.y);
    let wide = max(look.x, {{ thinnest }} * pixel);
    var fade = min(look.x / wide, 1.0);
    $$ if kind == 2
    let long = wide;
    $$ else
    let long = wide + far;
    $$ endif
    let p = uv * 0.5 * vec2<f32>(long, wide);
    let at = centre.xyz + vec3<f32>(axis * p.x + vec2<f32>(-axis.y, axis.x) * p.y, 0.0);
    var varyings: Varyings;
    var place = u_stdinfo.projection_transform * vec4<f32>(at, 1.0);
    if (look.x <= 0.0 || depth <= 0.0) { place = vec4<f32>(2.0, 2.0, 2.0, 1.0); }
    varyings.position = vec4<f32>(place);
    varyings.world_pos = vec3<f32>((u_stdinfo.cam_transform_inv * vec4<f32>(at, 1.0)).xyz);
    varyings.uv = vec2<f32>(uv);
    varyings.p = vec2<f32>(p / wide);
    varyings.half_long = f32(0.5 * long / wide);
    varyings.axis = vec2<f32>(axis);
    varyings.look = vec4<f32>(look.x, look.y * fade, look.z, look.w);
    varyings.torn = f32(streak.w);
    varyings.more = vec2<f32>(more.x, more.y);
    return varyings;
}

@fragment
fn fs_main(varyings: Varyings) -> FragmentOutput {
    let look = varyings.look;
    let view = normalize(varyings.world_pos - u_stdinfo.cam_transform_inv[3].xyz);
    let sun = u_material.sun_direction.xyz;
    // seen against the sun the light comes through
    let ahead = max(dot(view, sun), 0.0);
    var alpha = 0.0;
    var round_light = 0.95;
    $$ if kind == 1
    // a drop: a streak with round ends
    let from_line = length(varyings.p - vec2<f32>(clamp(varyings.p.x,
        -varyings.half_long + 0.5, varyings.half_long - 0.5), 0.0));
    alpha = 1.0 - smoothstep(0.18, 0.5, from_line);
    $$ else
    let r = length(varyings.uv);
    if (r >= 1.0) { discard; }
    let own = vec2<f32>(varyings.more.x * 61.7, varyings.more.x * 17.3);
    let billow = textureSample(t_noise, s_noise, varyings.p * {{ grain }} + own);
    let soft = 1.0 - r * r;
    $$ if kind == 0
    // the sheet: threads along its flight, torn open more and more
    let threads = textureSample(t_noise, s_noise,
        varyings.p * vec2<f32>(0.10, 0.42) + own.yx).a;
    let water = (0.75 * threads + 0.60 * billow.r) * (0.15 + 0.85 * soft) + 0.10 * soft;
    let gone = mix(0.18, 0.80, varyings.torn);
    alpha = smoothstep(gone, gone + 0.30, water);
    $$ else
    alpha = smoothstep(0.10, 0.95, billow.r * soft + 0.25 * soft) * soft;
    $$ endif
    // round, with the billows' own hills on it: light from the sun's side
    let bump = (billow.yz - 0.5) * 1.6;
    let flat_n = varyings.axis * varyings.uv.x + vec2<f32>(-varyings.axis.y, varyings.axis.x)
        * varyings.uv.y;
    let n = normalize(vec3<f32>(0.75 * flat_n - bump, sqrt(max(1.0 - 0.5 * r * r, 0.05))));
    let sun_seen = (u_stdinfo.cam_transform * vec4<f32>(sun, 0.0)).xyz;
    round_light = 0.66 + 0.42 * clamp(0.35 + 0.75 * dot(n, sun_seen), 0.0, 1.0);
    // no hard cut where it meets the water it came from
    alpha *= smoothstep(-0.25, 0.30, (varyings.world_pos.z - varyings.more.y) / look.x);
    $$ endif
    alpha = clamp(alpha * look.y * u_material.amount, 0.0, 1.0);
    if (alpha <= 0.004) { discard; }
    let lit = u_material.sun.rgb * look.z * (round_light + 0.9 * pow(ahead, 5.0));
    let color = lit + u_material.sky.rgb * (0.35 + 0.65 * look.w);
    var out: FragmentOutput;
    out.color = vec4<f32>(min(color, vec3<f32>(1.0)), alpha);
    return out;
}
"""


@lru_cache(maxsize=1)
def _material():
    """The spray's material (made when first used: pygfx is only imported then)."""
    import pygfx as gfx
    import wgpu
    from pygfx.renderers.wgpu import (
        BaseShader,
        Binding,
        GfxSampler,
        GfxTextureView,
        register_wgpu_render_function,
    )

    class SprayMaterial(gfx.Material):
        """One kind of piece (:data:`KINDS`)."""

        uniform_type = dict(
            gfx.Material.uniform_type,
            sun_direction="4xf4",
            sun="4xf4",
            sky="4xf4",
            amount="f4",
        )

        def __init__(self, kind: int, noise, **kwargs):
            super().__init__(**kwargs)
            self.kind, self.noise = kind, noise
            self.set(sun_direction=(0, 0, 1, 0), sun=(1, 1, 1, 1), sky=(1, 1, 1, 1), amount=1.0)

        def set(self, **values) -> None:
            for name, value in values.items():
                self.uniform_buffer.data[name] = value
            self.uniform_buffer.update_full()

    @register_wgpu_render_function(gfx.Points, SprayMaterial)
    class SprayShader(BaseShader):
        type = "render"

        def __init__(self, wobject):
            super().__init__(wobject)
            self["kind"] = wobject.material.kind
            self["thinnest"] = {SHEET: 2.0, DROPS: 1.3, MIST: 2.0}[wobject.material.kind]
            self["grain"] = {SHEET: 0.35, DROPS: 1.0, MIST: 0.30}[wobject.material.kind]

        def get_bindings(self, wobject, shared, scene):
            g, material = wobject.geometry, wobject.material
            uniform, storage = "buffer/uniform", "buffer/read_only_storage"
            bindings = [
                Binding("u_stdinfo", uniform, shared.uniform_buffer),
                Binding("u_wobject", uniform, wobject.uniform_buffer),
                Binding("u_material", uniform, material.uniform_buffer),
                Binding("s_positions", storage, g.positions, "VERTEX"),
                Binding("s_streaks", storage, g.streaks, "VERTEX"),
                Binding("s_looks", storage, g.looks, "VERTEX"),
                Binding("s_more", storage, g.more, "VERTEX"),
            ]
            if material.kind != DROPS:
                bindings += [
                    Binding(
                        "s_noise", "sampler/filtering", GfxSampler("linear", "repeat"), "FRAGMENT"
                    ),
                    Binding("t_noise", "texture/auto", GfxTextureView(material.noise), "FRAGMENT"),
                ]
            bindings = dict(enumerate(bindings))
            self.define_bindings(0, bindings)
            return {0: bindings}

        def get_pipeline_info(self, wobject, shared):
            return {
                "primitive_topology": wgpu.PrimitiveTopology.triangle_list,
                "cull_mode": wgpu.CullMode.none,
            }

        def get_render_info(self, wobject, shared):
            offset, size = wobject.geometry.positions.draw_range
            return {"indices": (6 * size, 1, 6 * offset, 0)}

        def get_code(self):
            return _SHADER

    return SprayMaterial


class SprayView:
    """The spray in a scene: mist, the sheet and the drops, drawn in this order."""

    def __init__(self) -> None:
        import pygfx as gfx

        self.group = gfx.Group(name="spray")
        noise = gfx.Texture(_noise(), dim=2, generate_mipmaps=True, colorspace="physical")
        self._clouds = {}
        for order, kind in enumerate((MIST, SHEET, DROPS)):
            material = _material()(
                kind, noise, alpha_mode="blend", depth_write=False, pick_write=False
            )
            cloud = gfx.Points(self._geometry(1), material)
            cloud.render_order = 20 + order  # over the water
            cloud.visible = False
            self.group.add(cloud)
            self._clouds[kind] = cloud
        self._spray: Spray | None = None
        self._lit: tuple | None = None
        self._shaded: tuple | None = None

    @staticmethod
    def _geometry(n: int):
        import pygfx as gfx

        return gfx.Geometry(
            positions=np.zeros((n, 3), np.float32),
            streaks=np.zeros((n, 4), np.float32),
            looks=np.zeros((n, 4), np.float32),
            more=np.zeros((n, 2), np.float32),
        )

    @property
    def shown(self) -> int:
        return len(self._spray) if self._spray is not None else 0

    def set(self, spray: Spray | None, amount: float = 1.0, shaded=None) -> None:
        """Show a time's spray (None: none), ``amount`` times as dense. ``shaded``: what
        :func:`shade` made of it for a direction already, (direction, (sun, sky))."""
        self._spray, self._lit, self._shaded = spray, None, shaded
        for kind, cloud in self._clouds.items():
            of = np.flatnonzero(spray.kind == kind) if spray is not None else ()
            n = len(of)
            cloud.visible = n > 0
            if not n:
                continue
            cloud.material.set(amount=amount)
            if cloud.geometry.positions.nitems < n:  # room for some more, too
                cloud.geometry = self._geometry(int(1.5 * n) + 64)
            g = cloud.geometry
            g.positions.data[:n] = spray.at[of]
            g.streaks.data[:n] = np.column_stack([spray.streak[of], spray.torn[of]])
            g.looks.data[:n, 0], g.looks.data[:n, 1] = spray.size[of], spray.opacity[of]
            g.more.data[:n] = np.column_stack([spray.seed[of], spray.base[of]])
            for buffer in (g.positions, g.streaks, g.more):
                buffer.draw_range = (0, n)
                buffer.update_full()

    def light(self, direction, sun, sky) -> None:
        """The light on it: towards the sun, and the sun's and the sky's red, green and
        blue (linear), together 1 on white in full light."""
        if not self.shown:
            return
        direction = tuple(float(v) for v in direction)
        if self._lit != direction:  # (moving the camera changes nothing in it)
            self._lit = direction
            if self._shaded is not None and self._shaded[0] == direction:
                for_sun, for_sky = self._shaded[1]
            else:
                for_sun, for_sky = shade(self._spray, direction)
            for kind, cloud in self._clouds.items():
                of = np.flatnonzero(self._spray.kind == kind)
                if len(of):
                    looks = cloud.geometry.looks
                    looks.data[: len(of), 2], looks.data[: len(of), 3] = for_sun[of], for_sky[of]
                    looks.update_full()
        for cloud in self._clouds.values():
            cloud.material.set(sun_direction=(*direction, 0.0), sun=(*sun, 1.0), sky=(*sky, 1.0))
