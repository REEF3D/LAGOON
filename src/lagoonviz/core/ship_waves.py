# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The waves a moving ship draws behind her, from linear theory, for the Sea and Harbour looks.

A shallow-water or coarse run has the long waves round a ship (the drawdown, the surge) but
not the short ones that follow her: at 8 knots they are 11 m long, two cells of a 5 m grid.
Those alone are made up here, from what is known of the ship in the results: her lines at the
water, her draught, her speed and the depth.

A hull that moves at a steady speed U pushes the water aside at her bow and lets it in again at
her stern; linear theory gives the waves that stand still in her frame for that. With the
volume taken by the hull as M(x, y) (1 inside her water line) down to her draught T::

    zeta = D^2 M P / (D^2 + g k tanh(k h)),   D = -i kx U + damping
    P = int_-T^0 cosh(k (z + h)) / cosh(k h) dz

for each wave number, the damping so small that it only says which side the waves are on
(behind her) and lets them fade over the length of the map. What the grid resolves is left
out (:func:`unresolved`): the results have it. The stern counts for less than the bow, as the
water beside a real hull has slowed down by then (:data:`STERN`).

Straight course and steady speed are assumed; waves are not thrown back by quays. The picture
of the water gets the slopes, the surface keeps its heights. NumPy and SciPy only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

G = 9.81
#: what counts of the inflow at the stern against that at the bow
STERN = 0.35
#: below this Froude number (speed over sqrt(g length)) linear theory has more waves than ships
#: have: less of them, in proportion
FULL = 0.16
#: waves shorter than so many cells are not in the results, longer than twice as many are
CELLS = 7.0
#: a ship is at least so long [m] and moves at least so fast [m/s] to get waves
SHORTEST, SLOWEST = 5.0, 0.6
#: the map: points along and across, and the least points on a wave length
_ALONG, _ACROSS, _PER_WAVE = 2048, 1024, 9.0
#: no steeper than so (rms of the steepest hundredth): real waves break
STEEPEST = 0.30


@dataclass(frozen=True)
class Moving:
    """A ship on her way: where amidships is, where she heads, how fast, how far she has
    come since the run's start, her lines and the depth under her keel's water."""

    name: str
    at: tuple[float, float]
    ahead: tuple[float, float]
    speed: float
    gone: float
    length: float
    draft: float
    depth: float
    x: np.ndarray = field(repr=False, compare=False)
    half: np.ndarray = field(repr=False, compare=False)

    def key(self) -> tuple:
        """What the pattern of her waves depends on, as finely as shows."""
        fine = round(math.log(max(self.speed, 1e-3)) / 0.02)
        deep = round(math.log(max(self.depth, 1e-3)) / 0.10)
        return (self.name, round(self.length, 1), round(self.draft, 1), fine, deep)


def wave_length(speed: float, depth: float = math.inf) -> float:
    """The length [m] of the waves that keep up with a ship, right behind her; inf where none
    can (faster than sqrt(g h))."""
    if not math.isfinite(depth):
        return 2 * math.pi * speed**2 / G
    if speed**2 >= 0.999 * G * depth:
        return math.inf
    k = G / speed**2
    for _ in range(60):  # U^2 k = g tanh(k h)
        k = 0.5 * (k + G / speed**2 * math.tanh(k * depth))
    return 2 * math.pi / k


def unresolved(k: np.ndarray, cell: float) -> np.ndarray:
    """The share of waves of number ``k`` that a grid of ``cell`` metres does not have."""
    if cell <= 0:
        return np.ones_like(k)
    cells = 2 * np.pi / np.maximum(k, 1e-9) / cell
    t = np.clip((2.0 * CELLS - cells) / CELLS, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def pattern(ship: Moving, cell: float = 0.0):
    """(box, slopes): the waves of ``ship`` in her own frame (x ahead, amidships at 0): the box
    as x, y of its first point, length and width [m]; slopes (ny, nx, 2) of the surface along x
    and y. None where the grid (``cell``) has all of them."""
    from scipy.fft import fft2, ifft2

    main = wave_length(ship.speed, ship.depth)
    if not math.isfinite(main):
        main = 2 * math.pi * ship.speed**2 / G
    if unresolved(np.array([2 * np.pi / main]), cell)[0] <= 0.02:
        return None
    long = max(3.4 * ship.length, ship.length + 18.0 * main)
    long = min(long, main / _PER_WAVE * _ALONG)
    step = long / _ALONG
    x0 = 0.56 * ship.length - long  # (the bow close to the map's end)
    y0 = -0.5 * step * _ACROSS
    x, y = x0 + step * np.arange(_ALONG), y0 + step * np.arange(_ACROSS)
    # the hull's water plane, its edges as soft as the grid
    half = np.interp(x, ship.x, ship.half, left=0.0, right=0.0)
    inside = np.clip((half[None] - np.abs(y)[:, None]) / step + 0.5, 0.0, 1.0)
    # the way the flow enters at the bow and leaves at the stern
    push = np.diff(inside, axis=1, append=0.0) / step  # d/dx: below 0 at the bow
    push = np.where(push > 0, STERN * push, push).astype(np.float32)
    kx = 2 * np.pi * np.fft.fftfreq(_ALONG, step)[None].astype(np.float32)
    ky = 2 * np.pi * np.fft.fftfreq(_ACROSS, step)[:, None].astype(np.float32)
    k = np.maximum(np.hypot(kx, ky), 1e-6)
    h, draft = min(ship.depth, 1e4), min(ship.draft, 0.98 * ship.depth)
    # int_-T^0 cosh(k (z + h)) / cosh(k h) dz
    kh, kt = np.minimum(k * h, 40.0), k * draft
    below = np.exp(-np.minimum(kt, 60.0))  # sinh(k (h - T)) / cosh(k h)
    share = np.tanh(kh) - (below - np.exp(-np.minimum(2 * kh - kt, 60.0))) / (1 + np.exp(-2 * kh))
    share = np.clip(share, 0.0, 1.0) / k
    fade = 2.2 * ship.speed / long  # e^-2.2 over the map
    d = fade - 1j * kx * ship.speed
    # (the push is U times the slope of the hull: D M without the damping)
    source = -ship.speed * fft2(push, workers=-1)
    zeta = d * source * share / (d * d + G * k * np.tanh(kh))
    # and no finer than drawn
    zeta *= unresolved(k, cell) * np.exp(-((k * step * 0.62) ** 4))
    sx, sy = (np.real(ifft2(1j * q * zeta, workers=-1)).astype(np.float32) for q in (kx, ky))
    slopes = np.stack([sx, sy], -1)
    # let in at the map's ends, so that what comes round does not show
    ends = np.clip(np.minimum(x - x[0], 0.10 * long) / (0.10 * long), 0, 1)
    sides = np.clip(np.minimum(y - y[0], y[-1] - y) / (0.12 * step * _ACROSS), 0, 1)
    slopes *= (ends[None] * sides[:, None])[..., None].astype(np.float32)
    # none ahead of her: what is left there came round the map's ends
    reach = float(ship.half.max()) + 0.42 * np.maximum(0.5 * ship.length - x, 0.0) + 0.3 * main
    edge = np.clip((reach[None] - np.abs(y)[:, None]) / (0.35 * reach[None]), 0.0, 1.0)
    slopes *= (edge * (x[None] < 0.5 * ship.length + 0.6 * main))[..., None].astype(np.float32)
    slopes *= min(ship.speed / math.sqrt(G * ship.length) / FULL, 1.0)
    size = np.hypot(slopes[..., 0], slopes[..., 1])
    top = float(np.quantile(size[::4, ::4], 0.99))
    if top > STEEPEST:
        slopes *= STEEPEST / top
    slopes /= np.sqrt(1.0 + (size[..., None] * min(STEEPEST / max(top, 1e-9), 1.0) / 0.5) ** 2)
    return (float(x0), float(y0), float(long), float(step * _ACROSS)), slopes


# ======================================================================== the ships of a run
class Ships:
    """The moving ships among a session's floating bodies, by the outputs of its run."""

    def __init__(self, session) -> None:
        self.session = session
        self._found: dict = {}  # item -> (triangles, [Hull])
        self._frames: dict = {}  # (item, output) -> [(x, y, ahead x, ahead y)]
        self._outputs: dict = {}  # item -> (the timeline's size, its own times)
        self._bed: dict = {}

    def signature(self) -> tuple:
        """What this was made for: another session's bodies need another one."""
        return tuple(self._items())

    def _items(self) -> list[str]:
        return [
            i
            for i in self.session.data.data_items()
            if self.session.scene.get(i).kind in ("body", "moving") and self.session.data.shown(i)
        ]

    def at(self, time: float, level: float) -> list[Moving]:
        """The ships under way at a time, in water whose still level is ``level``."""
        out = []
        if not self.session.data.time_in_seconds():
            return out
        for item in self._items():
            try:
                out += self._of(item, float(time), level)
            except (OSError, ValueError, KeyError):
                continue
        return out

    def _of(self, item: str, time: float, level: float) -> list[Moving]:
        times = self._times(item)
        if len(times) < 2:
            return []
        k = int(np.clip(np.searchsorted(times, time, side="right") - 1, 0, len(times) - 2))
        a, b = self._places(item, times[k], level), self._places(item, times[k + 1], level)
        first = self._places(item, times[0], level)
        if not a or not b or not first:
            return []
        share = float(np.clip((time - times[k]) / max(times[k + 1] - times[k], 1e-9), 0, 1))
        out = []
        for j, hull in enumerate(self._found[item][1]):
            way = b[j][:2] - a[j][:2]
            speed = float(np.hypot(*way)) / max(times[k + 1] - times[k], 1e-9)
            ahead = (1 - share) * a[j][2:] + share * b[j][2:]
            ahead /= max(float(np.hypot(*ahead)), 1e-9)
            # (a ship that moves astern or drifts sideways draws no such waves)
            if speed < SLOWEST or float(way @ ahead) < 0.9 * float(np.hypot(*way)):
                continue
            at = a[j][:2] + share * way
            out.append(
                Moving(
                    f"{item} {j}",
                    tuple(map(float, at)),
                    tuple(map(float, ahead)),
                    speed,
                    float(np.hypot(*(at - first[j][:2]))),
                    hull.length,
                    hull.draft,
                    self._depth(at, hull, level),
                    hull.x,
                    hull.half,
                )
            )
        return out

    def _times(self, item: str) -> np.ndarray:
        """When the item has an output of its own: the timeline has those of all cases."""
        times = np.asarray(self.session.data.timeline()[0], float)
        size = len(times), float(times[-1]) if len(times) else 0.0
        kept = self._outputs.get(item)
        if kept is None or kept[0] != size:
            index = [self.session.data.frame_index(item, float(t)) for t in times]
            own = [
                t for k, t in enumerate(times)
                if index[k] is not None and (k == 0 or index[k] != index[k - 1])
            ]  # fmt: skip
            kept = self._outputs[item] = (size, np.array(own))
        return kept[1]

    def _places(self, item: str, time: float, level: float) -> list[np.ndarray]:
        from lagoonviz.core.scenery import find_ships

        data = self.session.data
        key = data.frame_key(item, float(time))
        if key is None:
            return []
        if (item, key) in self._frames:
            return self._frames[item, key]
        mesh = data.load_key(key)
        if mesh is None or not mesh.n_points or not len(mesh.triangles):
            return []
        points = np.asarray(data.placed(item, mesh.points), float)
        found = self._found.get(item)
        if found is None or found[0] != (len(points), len(mesh.triangles)):
            ships = find_ships(points, mesh.triangles, level, SHORTEST)
            found = self._found[item] = ((len(points), len(mesh.triangles)), ships)
        frames = [hull.moved(points) for hull in found[1]]
        places = [np.array([*f[:2, 3], *f[:2, 0]]) for f in frames]
        if len(self._frames) > 4000:
            self._frames.clear()
        self._frames[item, key] = places
        return places

    def _depth(self, at, hull, level: float) -> float:
        """The depth where a ship is, from the bed around her."""
        near = []
        data = self.session.data
        for item in data.data_items():
            if self.session.scene.get(item).kind != "bathymetry":
                continue
            if item not in self._bed:
                key = data.frame_key(item, float(self.session.scene.time))
                mesh = data.load_key(key) if key is not None else None
                points = None
                if mesh is not None and mesh.n_points:
                    points = np.asarray(data.placed(item, mesh.points), float)
                    points = points[:: max(len(points) // 200000, 1)]
                self._bed[item] = points
            points = self._bed[item]
            if points is not None:
                far = np.abs(points[:, :2] - np.asarray(at)).max(axis=1)
                near.append(points[far < 0.7 * hull.length, 2])
        z = np.concatenate(near) if near else np.zeros(0)
        z = z[np.isfinite(z) & (z < level)]
        if not len(z):
            return math.inf
        return max(float(level - np.median(z)), 1.05 * hull.draft)
