# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The overturning crest of a steep breaking wave, drawn on the free surface.

A run with one height at a place (NHFLOW, FNPF, SFLOW) shows a wave that breaks as a steep
front. Where that is steep and high enough (:func:`overturns`), water here leaves the top of the
front a little faster than the wave goes, falls freely, tears, and lands on the front, which is
hollowed under it (:func:`lips`). Where, when, how high and which way come from the results; the
throw is ballistic with a speed that goes with the wave's height; how thick the sheet is and
where it tears are made by noise. Drawn, not computed: no loads and no air under it are in the
results. NumPy and SciPy only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lagoonviz.core.rollers import Front, noise, period

G = 9.81
#: a front throws none below the first slope, all it can from the second on
STEEP = (0.20, 0.32)
#: cells larger than this share of the waves' height widen a front by so many times what they
#: are larger
SHARP, WIDENED = 0.25, 1.5
#: and none below the first height, all from the second on, in shares of the waves' height
HIGH = (0.28, 0.48)
#: and must go on: its speed over that of a long wave as high as the waves are
GOES = (0.20, 0.45)
#: the water leaves so much faster than the crest, ahead and up, in sqrt(g height)
AHEAD, UP = 0.60, 0.07
#: it is in the air for so many times as long as it falls from the crest to the trough
FALLS = 1.2
#: how thick the sheet is where it leaves, in heights
THICK = 0.115
#: the front under it: how far ahead it is hollowed, in heights
HOLLOW = 1.5
#: a grid smears a front: the crest that throws stands up where the computed one has come down
#: by so much of its height
SMEARED = 0.30
#: how smooth the water is taken to find the lines of its fronts, in the waves' heights
RIDGE = 0.22
#: places from where the water leaves to where it lands
STEPS = 16
#: and so many more for what has come down: white water stays there as long, and fades
STAYS = 11
#: noise in the sheets: its size along the crest (in the waves' heights), how long it lives (in
#: periods), a seed. Where there is one; how far it is thrown; its thickness, fingers; its holes
LUMPS = ((2.4, 3.0, 9.1), (0.75, 0.35, 2.3), (0.28, 0.16, 5.7), (0.55, 0.30, 13.9))
#: a crest goes on throwing over pauses this long, and starts and ends over so long, in the
#: longest time that water is in the air
PAUSE, SOFT = 0.5, 0.22
#: less than this share of it is nothing
LEAST = 0.02
#: no more corners along the crests in a picture
MOST = 6000


def _smooth(a: float, b: float, x):
    t = np.clip((np.asarray(x) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def air_time(height):
    """How long the water of a crest ``height`` over its trough is in the air [s]."""
    return FALLS * np.sqrt(2.0 * np.maximum(height, 1e-9) / G)


def _longest(waves: float) -> float:
    return float(air_time(1.3 * waves))


def reach(waves: float) -> tuple[float, float]:
    """How long before and after a time outputs count for its sheets [s]."""
    long = _longest(waves)
    return (1.0 + STAYS / (STEPS - 1) + PAUSE + SOFT) * long, (PAUSE + SOFT) * long


@dataclass
class Thrown:
    """How far the water throws itself over at an output: ``field`` (rows, columns, 3) over the
    part ``box`` (two slices) of a canvas, 0 to 1, and which way the crests go [m/s]."""

    box: tuple[slice, slice]
    field: np.ndarray

    def over(self, box) -> np.ndarray:
        """The field over another part of the canvas."""
        out = np.zeros((*(s.stop - s.start for s in box), 3), np.float32)
        both = [
            slice(max(a.start, b.start), min(a.stop, b.stop))
            for a, b in zip(self.box, box, strict=True)
        ]
        if all(s.stop > s.start for s in both):
            into, of = (
                tuple(
                    slice(s.start - b.start, s.stop - b.start)
                    for s, b in zip(both, part, strict=True)
                )
                for part in (box, self.box)
            )
            out[into] = self.field[of]
        return out


@dataclass
class Lips:
    """The sheets of water: a closed mesh, and for each corner how far on its way it is (0
    leaving, 1 landing), when it left the crest [s], how much there is of it (0 to 1), how torn it
    is; where it left (x, y, from the canvas' corner) and the crest's speed (x, y). And what they
    do to the water: over the canvas (rows, columns, 2) how much higher it stands [m] and how bare
    its front is of foam; and ``landing`` (rows, columns, 3), as a
    :class:`~lagoonviz.core.rollers.Front` has it: white water where they come down."""

    points: np.ndarray
    normals: np.ndarray
    triangles: np.ndarray
    sheet: np.ndarray
    ride: np.ndarray
    form: np.ndarray
    landing: np.ndarray


# ======================================================================== where
def _ways(field: np.ndarray, cell: float, waves: float) -> tuple[np.ndarray, np.ndarray]:
    """(unit vectors (rows, columns, 2) the crests go, how fast [m/s]) of a front's ``field``:
    where none is, as the nearest ones do; smoothed."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    there = field[..., 0] > 0.02
    ways = field[..., 1:]
    if there.any():
        near = distance_transform_edt(~there, return_distances=False, return_indices=True)
        ways = ways[tuple(near)]
    wide = max(0.8 * waves / cell, 1.0)
    ways = np.stack([gaussian_filter(ways[..., k], wide, truncate=3.0) for k in (0, 1)], -1)
    speed = np.linalg.norm(ways, axis=-1)
    return ways / np.maximum(speed, 1e-9)[..., None], speed


def _slopes(z: np.ndarray, ways: np.ndarray, cell: float, wide: float) -> np.ndarray:
    """How steeply the water falls ahead of the crests, smoothed over ``wide`` [m]."""
    from scipy.ndimage import gaussian_filter

    dy, dx = np.gradient(gaussian_filter(z, max(wide / cell, 0.5)), cell)
    return -(ways[..., 0] * dx + ways[..., 1] * dy)


def _sharpened(steep: np.ndarray, high: np.ndarray, waves: float, finest: float) -> np.ndarray:
    """The slopes of fronts ``high`` as a finer grid would have them: large cells draw a front
    out over so many metres more."""
    out = WIDENED * max(finest - SHARP * waves, 0.0)
    long = high / np.maximum(steep, 1e-6)
    return np.where(steep > 0, high / np.maximum(np.maximum(long - out, 0.5 * long), 1e-9), steep)


def _box(much: np.ndarray, room: int):
    """The part of a canvas where something is, and ``room`` cells around it."""
    rows, columns = np.nonzero(much)
    if not len(rows):
        return None
    return tuple(
        slice(max(int(i.min()) - room, 0), min(int(i.max()) + room + 1, n))
        for i, n in zip((rows, columns), much.shape, strict=True)
    )


def filled(z: np.ndarray) -> np.ndarray:
    """Heights without holes: dry places (NaN) have those of the water beside them."""
    from scipy.ndimage import distance_transform_edt

    dry = ~np.isfinite(z)
    if not dry.any() or dry.all():
        return np.nan_to_num(z)
    at = distance_transform_edt(dry, return_distances=False, return_indices=True)
    return z[tuple(at)]


def overturns(z: np.ndarray, front: Front | None, waves: float, finest: float) -> Thrown | None:
    """How far the water throws itself over at an output with the heights ``z`` over the canvas
    (NaN: dry): where it breaks, on a front that is steep and high enough; None: nowhere.
    ``finest``: the size of the run's cells."""
    from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

    if front is None or not waves > 0:
        return None
    cell = front.size[0] / z.shape[1]
    reach = int(np.ceil(1.2 * waves / cell))
    box = _box(front.field[..., 0] > 0.05, 2 * reach + 3)
    if box is None:
        return None
    field = front.field[box]
    dry = ~np.isfinite(z[box])
    here = filled(z[box])
    ways, speed = _ways(field, cell, waves)
    size = 2 * reach + 1
    high = maximum_filter(here, size) - minimum_filter(here, size)
    steep = _sharpened(_slopes(here, ways, cell, 0.7 * finest), high, waves, finest)
    steep = maximum_filter(steep, 3)
    much = field[..., 0] * _smooth(*STEEP, steep) * _smooth(*HIGH, high / waves)
    much *= _smooth(*GOES, speed / np.sqrt(G * waves))
    much[maximum_filter(dry, 3)] = 0.0
    much = np.clip(1.3 * gaussian_filter(much, max(0.6 * finest / cell, 0.6)), 0.0, 1.0)
    much[dry] = 0.0
    if much.max() < 0.02:
        return None
    inner = _box(much > 0.01, 2)
    field = np.concatenate([much[..., None], speed[..., None] * ways], -1)[inner]
    box = tuple(slice(a.start + b.start, a.start + b.stop) for a, b in zip(box, inner, strict=True))
    return Thrown(box, field.astype(np.float16))


# ======================================================================== the crests
def _at(field: np.ndarray, low, cell: float, xy: np.ndarray) -> np.ndarray:
    """A field over a canvas at places (..., 2)."""
    from scipy.ndimage import map_coordinates

    at = ((xy - np.asarray(low)) / cell - 0.5).astype(np.float32)
    return map_coordinates(field, [at[..., 1], at[..., 0]], order=1, mode="nearest")


def _lines(slope, ways, there, low, cell: float, step: float, gap: float):
    """The lines along which fronts are steepest, as (n, 2) places ``step`` apart; whole over
    places shorter than ``gap`` where it cannot be told, or they would come apart there in one
    picture and be whole again in the next."""
    import contourpy

    dy, dx = np.gradient(slope, cell)
    over = ways[..., 0] * dx + ways[..., 1] * dy  # (0 where it is steepest, falling ahead)
    x = low[0] + cell * (np.arange(slope.shape[1]) + 0.5)
    y = low[1] + cell * (np.arange(slope.shape[0]) + 0.5)
    lines = contourpy.contour_generator(
        x, y, np.ma.array(over, mask=~there), line_type="Separate"
    ).lines(0.0)
    dy, dx = np.gradient(over, cell)
    bends = ways[..., 0] * dx + ways[..., 1] * dy
    out = []
    for line in lines:
        ok = _at(bends, low, cell, line) < 0
        way = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        ends = np.flatnonzero(np.diff(np.concatenate([[False], ok, [False]]).astype(int)))
        runs: list = []
        for a, b in ends.reshape(-1, 2):
            if runs and way[a] - way[runs[-1][1] - 1] < gap:
                runs[-1][1] = b
            else:
                runs.append([a, b])
        for a, b in runs:
            one = line[a:b]
            if len(one) < 3:
                continue
            far = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(one, axis=0), axis=1))])
            if far[-1] < 5.0 * step:
                continue
            at = np.linspace(0.0, far[-1], int(far[-1] / step) + 1)
            out.append(np.stack([np.interp(at, far, one[:, k]) for k in (0, 1)], 1))
    return out


def _along(values: np.ndarray, wide: float) -> np.ndarray:
    """Values smoothed along a line (the first axis), ``wide`` in its places."""
    from scipy.ndimage import gaussian_filter1d

    return gaussian_filter1d(values, wide, axis=0, mode="nearest") if wide > 0.3 else values


def slipping(xy, crest, time, size: float, again: float, live: float, seed: float = 0.0):
    """Noise of 0 to 1 in what a crest throws: ``size`` wide along it, another one after some
    ``live`` seconds. ``time``: when the water left, at ``xy``. (Two of it in turn, as
    :func:`lagoonviz.core.rollers.riding` has it.)"""
    out = 0.0
    for half in (0.0, 0.5):
        beat = np.asarray(time) / again + half
        turn = np.floor(beat)
        share = beat - turn
        q = (xy - ((share - 0.5) * again)[..., None] * crest) / size
        out = out + (1.0 - abs(2.0 * share - 1.0)) * noise(
            q[..., 0] + 5.3 * (turn % 512) + seed,
            q[..., 1] - 3.7 * (turn % 512),
            share * again / live + 17.0 * half + 40.0,
        )
    return out


@dataclass
class _Crest:
    """A line along a front: where the water leaves (the front's top), the way ahead, the speed
    of the crest, its height and that of the trough, how much is thrown at the outputs."""

    at: np.ndarray
    ahead: np.ndarray
    crest: np.ndarray
    top: np.ndarray
    foot: np.ndarray
    much: np.ndarray  # (outputs, n)


def _crests(z, low, ways, speed, thrown, time: float, waves: float, cell: float, finest: float):
    """The fronts that throw water, from the heights ``z`` over a canvas and the way they go."""
    from scipy.ndimage import maximum_filter

    slope = _slopes(z, ways, cell, max(0.7 * finest, RIDGE * waves))
    soon = np.max([field for _, field in thrown], axis=0)
    # (thrown a little behind: the crest has gone on)
    gone = min(float(speed[soon > 0.02].max(initial=0.0)) * _longest(waves), 3.0 * waves)
    room = int(np.ceil((0.5 * waves + gone) / cell)) + 1
    there = (maximum_filter(soon, 2 * room + 1) > 0.02) & (slope > 0.4 * STEEP[0])
    if not there.any():
        return []
    there = maximum_filter(there, 3)
    step = float(np.clip(0.07 * waves, 0.15 * finest, 0.5 * finest))
    found = []
    lines = _lines(slope, ways, there, low, cell, step, 1.5 * waves)
    total = sum(map(len, lines))
    if total > MOST:
        step *= total / MOST
        lines = _lines(slope, ways, there, low, cell, step, 1.5 * waves)
    behind, before = int(np.ceil(1.1 * waves / cell * 2)), int(np.ceil(1.5 * waves / cell * 2))
    offsets = 0.5 * cell * np.arange(-behind, before + 1)
    for line in lines:
        wide = 0.35 * waves / step
        line = _along(line, 0.5 * wide)
        way = np.stack([_at(ways[..., k], low, cell, line) for k in (0, 1)], 1)
        run = np.gradient(line, axis=0)
        ahead = np.stack([run[:, 1], -run[:, 0]], 1)
        ahead *= np.where((ahead * way).sum(1) < 0, -1.0, 1.0)[:, None]
        ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-9)
        ahead = _along(ahead, 2.0 * wide)
        ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-9)
        # the profile through the front: its top behind, its foot ahead
        lies = _at(z, low, cell, line[:, None] + offsets[None, :, None] * ahead[:, None])
        top = _along(lies[:, : behind + 1].max(axis=1), wide)
        foot = _along(lies[:, behind:].min(axis=1), wide)
        high = np.maximum(top - foot, 1e-6)
        over = lies[:, : behind + 1] >= (top - SMEARED * high)[:, None]
        last = behind - np.argmax(over[:, ::-1], axis=1)
        last = np.where(over.any(axis=1), last, behind)
        here = np.arange(len(line))
        a, b = lies[here, last], lies[here, np.minimum(last + 1, lies.shape[1] - 1)]
        part = np.clip((a - (top - SMEARED * high)) / np.maximum(a - b, 1e-6), 0.0, 1.0)
        # (a step on the front of a higher one is no crest of its own)
        more = 0.5 * waves * np.arange(2, 7)
        higher = _at(z, low, cell, line[:, None] - more[None, :, None] * ahead[:, None])
        own = _smooth(0.45, 0.20, (higher.max(axis=1) - top) / high)
        off = _along(offsets[last] + part * 0.5 * cell, wide)
        at = line + off[:, None] * ahead
        fast = _along(_at(speed, low, cell, line), wide)
        crest = way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9) * fast[:, None]
        much = np.stack(
            [
                np.maximum(
                    _at(field, low, cell, line + (own - time) * crest),
                    _at(field, low, cell, at + (own - time) * crest),
                )
                for own, field in thrown
            ]
        )
        much = much * _along(own, wide)
        if much.max() > 0.02:
            found.append(_Crest(at, ahead, crest, top, foot, much))
    return found


def _lasting(much: np.ndarray, times: np.ndarray, waves: float) -> np.ndarray:
    """How much is thrown at the outputs (outputs, n) without short pauses, for which the results
    call a crest unbroken that goes on breaking, and starting and ending softly."""
    apart = times[None] - times[:, None]
    pause, soft = PAUSE * _longest(waves), SOFT * _longest(waves)
    near = np.abs(apart) <= pause
    before = np.stack([much[near[j] & (apart[j] <= 0)].max(axis=0) for j in range(len(times))])
    after = np.stack([much[near[j] & (apart[j] >= 0)].max(axis=0) for j in range(len(times))])
    share = np.maximum(1.0 - np.abs(apart) / soft, 0.0)
    return (share / share.sum(axis=1, keepdims=True)) @ np.minimum(before, after)


def _thrown_at(much: np.ndarray, times: np.ndarray, when: np.ndarray) -> np.ndarray:
    """How much was thrown at the times ``when`` (steps, n): between the outputs' ``times``."""
    if len(times) == 1:
        return np.broadcast_to(much[0], when.shape)
    k = np.clip(np.searchsorted(times, when, side="right") - 1, 0, len(times) - 2)
    share = np.clip((when - times[k]) / np.maximum(times[k + 1] - times[k], 1e-9), 0.0, 1.0)
    n = np.arange(when.shape[1])[None]
    return (1.0 - share) * much[k, n] + share * much[k + 1, n]


# ======================================================================== the sheets
def _front_under(d, top, foot):
    """The height of a front hollowed under its sheet, ``d`` ahead of where this leaves."""
    share = np.clip(d / (HOLLOW * np.maximum(top - foot, 1e-9)), 0.0, 1.0)
    return foot + (top - foot) * (1.0 - share) ** 3


def _hollow(shape, low, cell: float, z, crests: list, bend: list, waves: float):
    """(rows, columns, 2): the front under the sheets hollowed, standing up at its top; and how
    bare of foam it is there."""
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree

    form = np.zeros((*shape, 2), np.float32)
    at = np.concatenate([c.at for c in crests])
    ahead = np.concatenate([c.ahead for c in crests])
    top, foot = (np.concatenate([getattr(c, k) for c in crests]) for k in ("top", "foot"))
    much = np.concatenate(bend)
    keep = much > 0.02
    if not keep.any():
        return form
    at, ahead, top, foot, much = (v[keep] for v in (at, ahead, top, foot, much))
    high = top - foot
    far = 1.6 * HOLLOW * float(high.max())
    ij = (at - low) / cell
    c0, r0 = np.maximum(np.floor(ij.min(axis=0) - far / cell), 0).astype(int)
    c1, r1 = np.minimum(np.ceil(ij.max(axis=0) + far / cell) + 1, shape[::-1]).astype(int)
    if c1 <= c0 or r1 <= r0:
        return form
    x = low[0] + cell * (np.arange(c0, c1) + 0.5)
    y = low[1] + cell * (np.arange(r0, r1) + 0.5)
    xy = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
    away, k = cKDTree(at).query(xy, distance_upper_bound=far, workers=-1)
    near = np.flatnonzero(np.isfinite(away))
    k = k[near]
    d = ((xy[near] - at[k]) * ahead[k]).sum(1)
    aside = np.sqrt(np.maximum(away[near] ** 2 - d * d, 0.0))  # (past the end of a line)
    h, long = high[k], HOLLOW * high[k]
    wanted = _front_under(d, top[k], foot[k])
    own = z[r0:r1, c0:c1].reshape(-1)[near]
    much = much[k] * _smooth(0.45, 0.05, aside / h)
    change = np.where(d < 0, np.maximum(top[k] - own, 0.0), wanted - own)
    change = np.minimum(change, 1.1 * SMEARED * h)
    change *= np.where(d < 0, _smooth(-1.8, -0.8, d / h), _smooth(1.6, 0.9, d / long)) * much
    made = np.zeros((len(xy), 2), np.float32)
    made[near, 0] = change
    made[near, 1] = much * _smooth(-0.15, 0.10, d / h) * _smooth(1.0, 0.55, d / long)
    made = made.reshape(r1 - r0, c1 - c0, 2)
    # (one line's end beside another's: no steps)
    form[r0:r1, c0:c1] = gaussian_filter(made, (0.6, 0.6, 0))
    return form


def _ends(line: np.ndarray, wide: float) -> np.ndarray:
    """1 along a line, falling to 0 towards both of its ends."""
    far = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    return _smooth(0.0, wide, np.minimum(far, far[-1] - far))


def _each(crests: list):
    """The crests, each with the places it has in all of them after another."""
    first = 0
    for c in crests:
        yield c, slice(first, first + len(c.at))
        first += len(c.at)


def lips(z, low, size, thrown: list, waves: float, time: float, finest: float):
    """The :class:`Lips` at a ``time`` [s], None where there are none. ``z``: the heights of the
    water drawn, over the canvas from ``low`` of ``size``; ``thrown``: [(time,
    :func:`overturns`)] of all outputs since the water in the air left; ``waves``: their height
    in the run [m]; ``finest``: the size of the run's cells [m]."""
    if not waves > 0 or all(one is None for _, one in thrown):
        return None
    thrown = sorted(thrown, key=lambda one: one[0])
    cell = size[0] / z.shape[1]
    # the part of the canvas with all of them, and as far as the crests have gone since
    room = int(np.ceil(4.5 * waves / cell)) + 3
    boxes = [one.box for _, one in thrown if one is not None]
    box = tuple(
        slice(max(min(b[d].start for b in boxes) - room, 0),
              min(max(b[d].stop for b in boxes) + room, z.shape[d]))
        for d in (0, 1)
    )  # fmt: skip
    whole, corner = z.shape, np.asarray(low, float)
    low = corner + cell * np.array([box[1].start, box[0].start])
    here = filled(z[box])
    # which way they go: as it was where the most was thrown
    shape = here.shape
    nothing = np.zeros((*shape, 3), np.float32)
    parts = [(own, nothing if one is None else one.over(box)) for own, one in thrown]
    most = np.argmax([field[..., 0] for _, field in parts], axis=0)
    ways = np.take_along_axis(
        np.stack([field for _, field in parts]), most[None, ..., None], axis=0
    )[0]
    ways, speed = _ways(ways, cell, waves)
    parts = [(own, field[..., 0]) for own, field in parts]
    crests = _crests(here, low, ways, speed, parts, time, waves, cell, finest)
    times, again = np.array([own for own, _ in thrown]), period(waves)
    tau = np.arange(STEPS + STAYS)[:, None] / (STEPS - 1)
    if not crests:
        return None
    # (all at once: the noise takes the most time)
    ends = np.cumsum([len(c.at) for c in crests])[:-1]
    at, crest = (np.concatenate([getattr(c, k) for c in crests]) for k in ("at", "crest"))
    high = np.concatenate([np.maximum(c.top - c.foot, 0.15 * waves) for c in crests])
    age = tau * np.minimum(air_time(high), _longest(waves))
    left = time - age
    launch = at[None] - corner - age[..., None] * crest[None]
    patches, lumps, fine, torn = (
        slipping(launch[:rows], crest[None], left[:rows], size * waves, again, live * again, seed)
        for (size, live, seed), rows in zip(LUMPS, (None, STEPS, STEPS, STEPS), strict=True)
    )
    on = np.concatenate(
        [_thrown_at(_lasting(c.much, times, waves), times, left[:, i]) for c, i in _each(crests)],
        axis=1,
    )
    on = _smooth(0.10, 0.60, 1.15 * on * _smooth(0.24, 0.52, patches))
    on = on * np.concatenate([_ends(c.at, 0.7 * waves) for c in crests])
    flights, bend = [], []
    age, left, launch, on, late = age[:STEPS], left[:STEPS], launch[:STEPS], on[:STEPS], on
    fields = (age, left, launch, on, late, 2.0 * lumps - 1.0, 2.0 * fine - 1.0, torn)
    for i, one in enumerate(zip(*(np.split(f, ends, axis=1) for f in fields), strict=True)):
        flights.append((np.split(high, ends)[i], *one))
        wide = 0.4 * waves / max(float(np.linalg.norm(crests[i].at[1] - crests[i].at[0])), 1e-9)
        now = (one[3] * np.linspace(1.0, 0.4, STEPS)[:, None]).max(axis=0)
        bend.append(np.clip(1.15 * _along(now, wide), 0.0, 1.0))
    if max(b.max() for b in bend) < 0.02:
        return None
    form = _hollow(here.shape, low, cell, here, crests, bend, waves)
    bent = here + form[..., 0]
    landing = np.zeros(here.shape, np.float32)
    made = [
        _sheet(c, *way, bent, low, cell, waves, again, landing)
        for c, way in zip(crests, flights, strict=True)
    ]
    made = [one for one in made if one is not None]
    out_form = np.zeros((*whole, 2), np.float32)
    out_form[box] = form
    out_landing = np.zeros((*whole, 3), np.float32)
    out_landing[box] = np.concatenate(
        [_splashes(landing, cell, waves)[..., None], speed[..., None] * ways], -1
    )
    if not made:
        none = np.zeros((0, 3), np.float32)
        four = np.zeros((0, 4), np.float32)
        return Lips(none, none, np.zeros((0, 3), np.uint32), four, four, out_form, out_landing)
    first = np.cumsum([0] + [len(one[0]) for one in made[:-1]])
    points, sheet, ride = (np.concatenate([one[k] for one in made]) for k in (0, 2, 3))
    triangles = np.concatenate([one[1] + k for one, k in zip(made, first, strict=True)])
    used, index = np.unique(triangles, return_inverse=True)
    points, triangles = points[used], index.reshape(-1, 3)
    return Lips(
        points.astype(np.float32),
        _normals(points, triangles),
        triangles.astype(np.uint32),
        sheet[used].astype(np.float32),
        ride[used].astype(np.float32),
        out_form,
        out_landing,
    )


def _mark(landing: np.ndarray, low, cell: float, at: np.ndarray, much: np.ndarray) -> None:
    """Add ``much`` at places, shared among the four cells round each: what goes over them
    does not jump from one to the next."""
    q = (at - np.asarray(low)) / cell - 0.5
    corner = np.floor(q).astype(int)
    part = q - corner
    for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):
        x, y = (corner + (i, j)).T
        ok = (x >= 0) & (y >= 0) & (x < landing.shape[1]) & (y < landing.shape[0])
        share = abs(1 - i - part[:, 0]) * abs(1 - j - part[:, 1])
        np.add.at(landing, (y[ok], x[ok]), (share * much)[ok].astype(np.float32))


def _splashes(landing: np.ndarray, cell: float, waves: float) -> np.ndarray:
    """White water round the places where the sheets come down: of a line of them, whole."""
    from scipy.ndimage import gaussian_filter

    if not landing.any():
        return landing
    wide = max(0.18 * waves / cell, 0.7)
    return np.clip(gaussian_filter(landing, wide) * 1.3 * np.sqrt(2.0 * np.pi) * wide, 0.0, 1.0)


def _crossing(values: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Where between the rows ``k`` - 1 and ``k`` the values of each column go through 0."""
    n = np.arange(values.shape[1])
    a, b = values[np.maximum(k - 1, 0), n], values[k, n]
    share = np.clip(a / np.where(a == b, 1.0, a - b), 0.0, 1.0)
    return np.maximum(k - 1, 0) + np.where(k > 0, share, 0.0)


def _sheet(
    c, high, age, left, launch, on, late, lumps, fine, torn, water, low, cell, waves, again, landing
):
    """(points, triangles, sheet, ride) of what one crest throws; where it lands is marked in
    ``landing``, for as long as white water stays there (``late``: as ``on``, and what left
    before)."""
    from scipy.ndimage import binary_opening

    # thrown ahead and up, and falling (as the crest sees it)
    quick = np.sqrt(G * np.minimum(high, 1.3 * waves))
    far = AHEAD * quick * (1.0 + 0.30 * lumps + 0.18 * fine) * age
    out = far * (0.20 + 0.80 * on)
    # (from the top, or where the water does stand up less, at a line's end)
    top = np.minimum(c.top - 0.03 * high, _at(water, low, cell, c.at) + 0.02 * high)
    up = top + UP * quick * (1.0 + 0.8 * fine) * age - 0.5 * G * age**2
    at = c.at[None] + out[..., None] * c.ahead[None]
    tau = np.linspace(0.0, 1.0, STEPS)[:, None]
    thick = THICK * high * (1.0 - 0.72 * tau) * (1.0 + 0.45 * fine) * _smooth(0.0, 0.9, on)
    thick = np.maximum(thick, 0.004 * high)
    # a sheet begins where the last water left and ends with the first, or where it comes down:
    # its places lie evenly between, or its edge would go in jumps from one to the next
    over = up - _at(water, low, cell, at) + 0.04 * high
    over[:3] = np.maximum(over[:3], 0.01 * high)  # (steep as a wall where it leaves)
    under, some = over < 0, on > LEAST
    lands = under.any(axis=0)
    last = STEPS - 1 - np.argmax(some[::-1], axis=0)
    end = np.where(last < STEPS - 1, _crossing(on - LEAST, np.minimum(last + 1, STEPS - 1)), last)
    down = np.where(lands, _crossing(over, np.argmax(under, axis=0)), STEPS)
    begin = _crossing(on - LEAST, np.argmax(some, axis=0))
    # white water where all of it comes down in its hollow, also when no more is on its way
    fell = up - _front_under(far, c.top, c.foot)
    fell[:3] = np.maximum(fell[:3], 0.01 * high)
    fell[-1] = np.minimum(fell[-1], -1e-6 * high)  # (at the latest then)
    ends = _crossing(fell, np.argmax(fell < 0, axis=0))
    since = np.arange(len(late))[:, None] - ends[None]
    white = np.clip(since + 1.0, 0.0, 1.0) * np.clip(1.0 - since / STAYS, 0.0, 1.0)
    white = (late * white).max(axis=0)
    k = np.minimum(ends.astype(int), STEPS - 2)
    part, n = ends - k, np.arange(len(k))
    comes = c.at + ((1.0 - part) * far[k, n] + part * far[k + 1, n])[:, None] * c.ahead
    _mark(landing, low, cell, comes, white * float(np.linalg.norm(c.at[1] - c.at[0])) / cell)
    end = np.minimum(end, down + 0.2)
    there = some.any(axis=0) & (end - begin > 0.1)
    there = binary_opening(there, np.ones(5, bool))
    if not there.any():
        return None
    rows = np.clip(begin + (end - begin) * tau, 0.0, STEPS - 1.0)
    k = np.minimum(rows.astype(int), STEPS - 2)
    part, column = rows - k, np.arange(rows.shape[1])[None]

    def evenly(field):
        """A field at the sheet's own places."""
        far = part[..., None] if field.ndim == 3 else part
        return (1.0 - far) * field[k, column] + far * field[k + 1, column]

    at, up, thick, on, torn, left, launch = (
        evenly(np.broadcast_to(f, (STEPS, rows.shape[1], *f.shape[2:])))
        for f in (at, up, thick, on, torn, left, launch)
    )
    # one more place behind the crest: it grows out of the water
    back = c.at - 0.40 * high[:, None] * c.ahead
    root = np.minimum(_at(water, low, cell, back), c.top) - 0.015 * high
    at = np.concatenate([back[None], at])
    up = np.concatenate([root[None], up])
    thick = np.concatenate([0.02 * high[None], thick])
    on = np.concatenate([on[:1], on])
    torn = np.concatenate([torn[:1], torn])
    left = np.concatenate([left[:1], left])
    launch = np.concatenate([launch[:1], launch])
    m, n = up.shape
    # how far each place is on the way of the whole sheet (one just thrown is no more than a lip)
    rel = np.concatenate([np.zeros((1, n)), np.clip(rows / np.maximum(end, 3.0), 0.0, 1.0)])
    # (one that no longer hangs on its crest is torn and white all over)
    loose = _along(_smooth(0.0, 0.30, np.where(there, begin, 0.0) / STEPS), 3.0)
    rel = np.maximum(rel, loose[None])
    there = np.broadcast_to(there, (m, n))
    # across the sheet: from its shape in the plane of the throw
    run = np.gradient((at * c.ahead[None]).sum(-1), axis=0)
    fall = np.gradient(up, axis=0)
    size = np.hypot(run, fall) + 1e-9
    flat, upright = -fall / size, run / size
    faces = []
    for share in (0.35, -0.65):
        moved = np.empty((m, n, 3))
        moved[..., :2] = at + (flat * thick * share)[..., None] * c.ahead[None]
        moved[..., 2] = up + upright * thick * share
        faces.append(moved.reshape(-1, 3))
    q = there[:-1, :-1] & there[1:, :-1] & there[:-1, 1:] & there[1:, 1:]
    a, b = np.nonzero(q)
    if not len(a):
        return None
    index = np.arange(m * n).reshape(m, n)
    i, j, k, o = index[a, b], index[a + 1, b], index[a + 1, b + 1], index[a, b + 1]
    upper = np.concatenate([np.stack([i, j, k], 1), np.stack([i, k, o], 1)])
    lower = upper[:, [0, 2, 1]] + m * n
    # the rim closes the two faces
    pad = np.zeros((m + 1, n + 1), bool)
    pad[1:m, 1:n] = q
    rim = [
        (index[a + 1, b], index[a + 1, b + 1], ~pad[a + 2, b + 1]),
        (index[a, b], index[a + 1, b], ~pad[a + 1, b]),
        (index[a + 1, b + 1], index[a, b + 1], ~pad[a + 1, b + 2]),
        (index[a, b + 1], index[a, b], ~pad[a, b + 1]),
    ]
    e0, e1 = (np.concatenate([edge[s][edge[2]] for edge in rim]) for s in (0, 1))
    closing = np.concatenate(
        [np.stack([e0, e0 + m * n, e1 + m * n], 1), np.stack([e0, e1 + m * n, e1], 1)]
    )
    sheet = np.stack([rel, left % (512.0 * again), on, torn], -1).reshape(-1, 4)
    ride = np.concatenate([launch, np.broadcast_to(c.crest[None], launch.shape)], -1).reshape(-1, 4)
    return (
        np.concatenate(faces),
        np.concatenate([upper, lower, closing]),
        np.concatenate([sheet, sheet]),
        np.concatenate([ride, ride]),
    )


def _normals(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    a, b, c = (points[triangles[:, k]] for k in range(3))
    own = np.cross(b - a, c - a)
    out = np.zeros_like(points)
    for k in range(3):
        for d in range(3):
            out[:, d] += np.bincount(triangles[:, k], own[:, d], len(points))
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    return out.astype(np.float32)
