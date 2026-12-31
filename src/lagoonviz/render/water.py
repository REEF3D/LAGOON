# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The sea as LAGOON's own 3D view draws it in the Sea look, on the GPU and without
Blender: the water of the REEF3D::CORAL films (sailing yacht, marine operations).

The surface itself (its shape and its normals) is REEF3D's. What this adds is light,
and small ripples:

* the sky mirrored in the water, more of it the flatter the view (Fresnel), broken up
  by the ripples, with the sun's glitter;
* the water's own colour: dark from above, green-blue where light comes through the
  crests, and the bed and hulls under water seen through it, the fainter the longer
  the way through the water;
* bodies, structures and land mirrored in it (drawn once more from under the surface);
* white water where REEF3D's waves break and hulls and structures pass through the water
  (:mod:`lagoonviz.render.foam_layer` says where and how much; here it gets its looks);
* the sea beyond the domain, out to the horizon: the waves at the edge die out into
  the still water level, as the path traced coast has it.

The **ripples** are drawn, not computed: short waves below what the grid resolves, a
random wind sea (:class:`Ripples`) as slopes in a texture that tiles. They only tilt
the light, the surface keeps its heights. Their size follows the grid (a flume gets
millimetres, a coast metres), and they move with the time of the data, so a film looks
the same however its frames are made. Where ripples are smaller than a pixel, what is
lost of their slopes makes the water rougher instead, so nothing flickers far off.

The NumPy part (:class:`Ripples`, :class:`SeaAround`, :func:`mirror_matrices`) has no
pygfx; the rest makes the pygfx objects, on the first use.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from lagoonviz.core import basin as hall
from lagoonviz.core import curved
from lagoonviz.render import basin, open_sky

#: the ripples' tile: texels across, grid cells across, and at most this many metres
RIPPLE_TEXELS = 256
RIPPLE_CELLS = 24.0
RIPPLE_TILE_MOST = 60.0
RIVER_TILE_MOST = 26.0
#: a film shows a picture for this long [s]; what is only drawn moves no further in one that
#: runs faster than nature
PICTURE = 0.04
#: the ripples' slope (root mean square) at sea: a fresh breeze, as in the yacht film
RIPPLE_SLOPE = 0.15
#: the colours of the water: light from inside it (crests, shallows); the deep water is
#: this many times darker, and bluer
DEEP_SHADE = np.array([0.36, 0.29, 0.46])
#: how much of red, green and blue light is lost over the look's absorption length
ABSORB = np.array([1.9, 0.85, 0.75])
#: the same in a river full of silt: the blue goes first
RIVER_ABSORB = np.array([1.15, 1.0, 1.6])
#: muddy water: its colour, and how far one sees into it at 100 % [m]
MUD, MUD_CLEAR = (0.150, 0.105, 0.060), 0.12
#: the absorption length: this share of the water's depth, at most so many metres
CLEAR_SHARE = 0.35
CLEAR_MOST = 5.0
#: the haze over the sea: half thick after this many domain sizes, never nearer [m]
HAZE_EXTENTS = 25.0
#: how far one sees at least where the land has mountains: half as clear after 0.7 of it [m]
MOUNTAIN_HAZE = 15000.0
#: the sea reaches this many domain sizes out
REACH = 400.0
#: how much lighter and darker the slopes of the waves are seen from above: about so much
#: for the waves' own mean slope, whatever it is (a long swell shows, too), within limits
RELIEF = 0.42
RELIEF_LIMITS = (2.0, 9.0)
#: the foam's pattern: texels across its tile, and the tile's share of the ripples', at
#: most so many metres
FOAM_TEXELS = 512
FOAM_SHARE = 0.35
FOAM_TILE_MOST = 12.0
#: the sea around with waves of its own (those of the run's wave theory): how far out [domain
#: sizes], how wide its cells are there, as a share of the way out, and at least [m]
WAVES_OUT = 5.0
WAVES_CELL = 0.045
#: the whitecaps' tile [m], its texels, and the share of the sea they cover (with their foam)
#: in a wind of 16 m/s (Monahan and O'Muircheartaigh 1980: 5 %)
CAPS_TILE, CAPS_TEXELS = 260.0, 768
CAPS_COVER = 0.05
#: a height under the water that says "nothing there"
NOTHING = -3.0e4


# ======================================================================== ripples
def ripple_tile(cell: float) -> float:
    """The size [m] of the ripples' tile over a grid of cells ``cell`` wide: waves up to
    a few cells long, those the grid cannot carry."""
    return float(np.clip(RIPPLE_CELLS * max(float(cell), 1e-9), 1e-6, RIPPLE_TILE_MOST))


def ripple_slope(tile: float) -> float:
    """The ripples' slope (root mean square) for a tile: the sea's, less in a flume,
    where no wind blows."""
    return RIPPLE_SLOPE * float(np.clip((tile / 17.0) ** 0.25, 0.35, 1.0))


def relief_gain(normals: np.ndarray, more: float = 0.0) -> float:
    """How strongly slopes turned to the sun are lit, from the slopes of the surface and
    ``more`` that is drawn on it."""
    n = np.asarray(normals)[:: max(len(normals) // 20000, 1), :2]
    slope = float(np.sqrt(np.nanmean(np.sum(n * n, axis=1)))) if len(n) else 0.0
    return float(np.clip(RELIEF / max(math.hypot(slope, more), 1e-6), *RELIEF_LIMITS))


def ripple_time(time: float, interval: float | None, tile: float) -> float:
    """The ripples' own time at the time ``time`` of the data. Outputs ``interval``
    apart by more than ripples keep their shape would make them jump from frame to
    frame: then they run slower, by a fixed factor, so a time has one picture; as fast
    as ripples are for who looks on, in a film at its usual rate."""
    keep = min(0.08 * math.sqrt(max(tile, 1e-9) / 9.81), PICTURE)
    if interval is None or not interval > keep:
        return float(time)
    return float(time) * keep / float(interval)


def film_time(time: float, interval: float | None, most: float = PICTURE) -> float:
    """The own time of whitecaps and the wash at a shore: in films with pictures more than
    ``most`` seconds apart they go slower instead of flickering, by a fixed factor."""
    if interval is None or not interval > most:
        return float(time)
    return float(time) * most / float(interval)


class Ripples:
    """A random wind sea of short waves on a tile, travelling along x (REEF3D's usual
    wave direction): slopes with a root mean square of 1, at any time."""

    def __init__(self, size: int = RIPPLE_TEXELS, seed: int = 5) -> None:
        self.size = int(size)
        rng = np.random.default_rng(seed)
        i = np.fft.fftfreq(self.size, 1.0 / self.size)
        kx, ky = np.meshgrid(i, i)  # waves to a tile along x (columns) and y (rows)
        k = np.hypot(kx, ky)
        # from a few waves to a tile up to those of four texels, tapered at both ends
        low, high = 4.6, 0.47 * self.size
        taper = _smooth(low, 7.0, k) * (1.0 - _smooth(0.29 * self.size, high, k))
        along = np.divide(kx, k, out=np.zeros_like(k), where=k > 0)
        spread = np.where(along > 0, along**2 + 0.06, 0.05)
        amplitude = np.sqrt(spread) * np.divide(1.0, k**2, out=np.zeros_like(k), where=k > 0)
        noise = rng.normal(size=k.shape) + 1j * rng.normal(size=k.shape)
        self.heights = noise * amplitude * taper
        self.kx, self.ky, self.k = kx, ky, k
        # the slope's variance does not change in time: a real field is half of e + e*
        variance = 0.5 * float((np.abs(self.heights) ** 2 * k**2).sum())
        self.heights /= math.sqrt(variance)

    def slopes(self, time: float, tile: float) -> np.ndarray:
        """(n, n, 4) float32: slope in x, slope in y, and their squares' sum and 1; for a
        tile of ``tile`` metres at ``time`` (rows along y). Deep water waves:
        omega^2 = g k."""
        omega = np.sqrt(9.81 * 2.0 * np.pi * self.k / tile)
        e = self.heights * np.exp(-1j * np.mod(omega * time, 2.0 * np.pi))
        n2 = self.size**2
        sx = (np.fft.ifft2(1j * self.kx * e) * n2).real
        sy = (np.fft.ifft2(1j * self.ky * e) * n2).real
        out = np.ones((self.size, self.size, 4), np.float32)
        out[..., 0], out[..., 1] = sx, sy
        out[..., 2] = sx * sx + sy * sy
        return out


class Whitecaps:
    """Short waves that break in the wind, on a tile: how much white lies where, at any time.
    Drawn, as the ripples are: the grid does not carry these waves. The wind blows along x.

    A cap breaks for a second or two: its crest, some metres wide and bent back at its ends,
    runs with the wind and leaves a patch of foam that thins out over some seconds. Each place
    in a list of caps breaks again and again, somewhere else each time, so a time has one
    picture. Along the wind lie faint streaks of old foam."""

    def __init__(self, tile: float = CAPS_TILE, texels: int = CAPS_TEXELS, seed: int = 3) -> None:
        self.tile, self.texels = float(tile), int(texels)
        self.cell = self.tile / self.texels
        rng = np.random.default_rng(seed)
        self._seed = seed
        self._period = 14.0  # from one breaking of a place in the list to its next
        self._count = 900
        self._offset = rng.random(self._count) * self._period
        self._numbers: dict = {}  # place in the list -> (turn, its cap's numbers)
        # streaks: long, narrow, wandering a little
        k = np.fft.fftfreq(self.texels, 1.0 / self.texels)
        kx, ky = np.meshgrid(k, k)
        band = np.exp(-((kx / 5.0) ** 2)) * np.where(np.abs(ky) > 9, 1.0, 0.0)
        band *= np.exp(-((ky / 75.0) ** 2))
        field_ = np.fft.ifft2(np.fft.fft2(rng.normal(size=kx.shape)) * band).real
        rough = np.fft.ifft2(
            np.fft.fft2(rng.normal(size=kx.shape))
            * np.where(np.hypot(kx, ky) > 3, np.maximum(np.hypot(kx, ky), 1.0) ** -1.3, 0.0)
        ).real
        field_ = field_ / field_.std() + 0.9 * rough / rough.std()
        self.streaks = np.clip((field_ - 1.25) / 2.6, 0.0, 1.0).astype(np.float32)
        # torn edges: every place takes its white from somewhere by, and has holes

        def noise(low: float, power: float) -> np.ndarray:
            size = np.hypot(kx, ky)
            shape = np.where(size > low, np.maximum(size, 1.0) ** -power, 0.0)
            made = np.fft.ifft2(np.fft.fft2(rng.normal(size=kx.shape)) * shape).real
            return made / made.std()

        y, x = np.mgrid[0 : self.texels, 0 : self.texels]
        reach = 1.15 / self.cell
        self._from = np.stack([y + 1.5 * reach * noise(28, 1.9), x + reach * noise(28, 1.9)])
        self._holes = np.clip(0.5 + 0.30 * noise(40, 1.1), 0.0, 1.0).astype(np.float32)

    def _cap(self, number: int, turn: int):
        """A cap's own numbers: x, y, half its width, speed, how long it breaks, how long its
        foam lasts, its bend, a phase for its ragged edge."""
        rng = np.random.default_rng((self._seed, number, turn & 0xFFFFFFFF))
        a = rng.random(8)
        wide = 1.0 * (1.0 - 0.975 * a[2]) ** -0.60  # many small ones, few large ones
        size = min(wide / 2.2, 2.0)
        return (
            a[0] * self.tile, a[1] * self.tile, wide, 1.9 + 1.7 * size**0.6 + a[3],
            0.7 + 0.7 * size * (0.7 + 0.6 * a[4]), 1.9 + 2.6 * size * (0.6 + 0.8 * a[5]),
            0.10 + 0.25 * a[6], 6.283 * a[7],
        )  # fmt: skip

    def density(self, time: float) -> np.ndarray:
        """(n, n) float32, rows along y: 0 open water to 1 fresh white water."""
        n, h = self.texels, self.cell
        out = np.zeros((n, n), np.float32)
        for i in range(self._count):
            turn, age = divmod(time + self._offset[i], self._period)
            if self._numbers.get(i, (None,))[0] != turn:
                self._numbers[i] = turn, self._cap(i, int(turn))
            x, y, wide, speed, breaks, lasts, bend, phase = self._numbers[i][1]
            if age > breaks + 3.2 * lasts:
                continue
            run = speed * breaks  # as far as it runs
            i0, i1 = int((x - bend * wide - 0.8) / h) - 1, int((x + run + 0.6) / h) + 2
            j0, j1 = int((y - wide) / h) - 1, int((y + wide) / h) + 2
            u = np.arange(i0, i1) * h - x
            v = (np.arange(j0, j1) * h - y)[:, None] / wide
            ragged = 0.16 * np.sin(5.1 * v * wide / 1.7 + phase) + 0.10 * np.sin(
                13.7 * v * wide / 1.7 + 2.3 * phase
            )
            # when the crest passes a place: later, and for less long, towards its ends
            late = (u + bend * wide * v * v + ragged) / speed
            opens = 0.30 * breaks * np.abs(v)
            since = age - np.maximum(late, 0.0)
            there = (since > 0) & (late > opens - 0.25) & (late < breaks - opens * 1.2)
            foam = np.where(since < 0.28, 1.0, 0.86 * np.exp(-(since - 0.28) / lasts))
            foam = foam * there * np.clip(4.0 * (1.0 - np.abs(v)), 0.0, 1.0)
            rows, columns = np.arange(j0, j1) % n, np.arange(i0, i1) % n
            at = np.ix_(rows, columns)
            out[at] = np.maximum(out[at], foam)
        from scipy.ndimage import map_coordinates

        out = map_coordinates(out, self._from, order=1, mode="grid-wrap")
        out *= np.clip(1.25 - 0.85 * self._holes * (1.35 - out), 0.0, 1.0)
        return np.maximum(out, 0.42 * self.streaks)


def _even(values: np.ndarray) -> np.ndarray:
    """Values turned into their rank, 0 to 1: every share of them equally often, so a
    threshold at 1 - d covers just the share d."""
    order = np.empty(values.size, np.float32)
    order[np.argsort(values, axis=None, kind="stable")] = np.linspace(0, 1, values.size)
    return order.reshape(values.shape)


@lru_cache(maxsize=2)
def foam_pattern(size: int = FOAM_TEXELS, seed: int = 11) -> np.ndarray:
    """(n, n, 4) the foam's two patterns, tiling, each evenly spread from 0 to 1: patches
    of fresh foam (first channel), and the lace that old foam thins into, threads between
    round holes (second)."""
    from scipy.spatial import cKDTree

    from lagoonviz.render.cinematic import _tileable_noise

    rng = np.random.default_rng(seed)
    patches = sum(
        weight * _tileable_noise(size, cells, rng)
        for cells, weight in ((5, 1.0), (11, 0.7), (23, 0.5), (47, 0.38), (96, 0.28), (190, 0.2))
    )
    y, x = np.mgrid[0:size, 0:size] / size
    # threads: where the two nearest of scattered points are as far away
    lace = np.zeros((size, size))
    for count, weight in ((420, 1.0), (1900, 0.55)):
        points = rng.random((count, 2))
        warp = 0.35 / math.sqrt(count)
        wx = x + warp * (_tileable_noise(size, 24, rng) - 0.5) * 2
        wy = y + warp * (_tileable_noise(size, 24, rng) - 0.5) * 2
        near, _ = cKDTree(points, boxsize=1.0).query(
            np.stack([wx.ravel() % 1.0, wy.ravel() % 1.0], 1), k=2, workers=-1
        )
        gap = (near[:, 1] - near[:, 0]).reshape(size, size) * math.sqrt(count)
        lace += weight * np.exp(-((gap / 0.22) ** 2))
    lace = lace + 0.5 * _even(patches)
    out = np.ones((size, size, 4), np.float32)
    out[..., 0], out[..., 1] = _even(patches), _even(lace)
    return out


def _smooth(a: float, b: float, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ======================================================================== the sea around
def cell_size(
    positions: np.ndarray, triangles: np.ndarray, share: float = 0.5, most: int = 4000
) -> float:
    """The size of a surface's cells seen from above, from the sides of some of its
    triangles: the middle one, or that which ``share`` of them stay under."""
    t = np.asarray(triangles).reshape(-1, 3)
    if not len(t):
        return 1.0
    t = t[:: max(len(t) // most, 1)]
    p = np.asarray(positions, np.float64)[:, :2][t]
    edges = np.linalg.norm(p - np.roll(p, 1, axis=1), axis=2)
    edges = np.sort(edges, axis=1)[:, 1]  # the middle one: a cell's side, not a sliver's
    edges = edges[np.isfinite(edges) & (edges > 0)]
    return float(np.quantile(edges, share)) if len(edges) else 1.0


class SeaAround:
    """The sea around a free surface out to the horizon, frame after frame: rings of
    corners out from its outer edge, the edge's waves dying out into the still water
    level (the geometry of the path traced coast, :mod:`lagoonviz.render.pathtrace`)."""

    def __init__(self) -> None:
        self._triangles: np.ndarray | None = None
        self._edge: np.ndarray | None = None  # x, y of the edge the rings were made for
        self._loop: np.ndarray | None = None
        self._rings = self._distances = self._faces = None
        self._extent = 1.0
        self._waves = None  # the waves out there: what they are, and at the rings
        self._sea = None
        #: the outline has no single clear edge: the flat sea, made once, and the
        #: corners of the surface's edge then, with the way out of it
        self._flat: tuple | None = None
        self._rim: np.ndarray | None = None
        self._out: np.ndarray | None = None
        self._cell = 1.0

    def __call__(
        self,
        positions,
        triangles,
        normals,
        level: float,
        bed=None,
        waves=None,
        whole=None,
        wet=None,
    ):
        """(positions, triangles, normals) of the sea around the surface, its inner edge
        on the surface's outer one; a flat sea around the surface and the ``bed`` (its
        points) where that edge is no single loop (a coast, rivers); None for nothing.
        ``waves``: (the run's :class:`~lagoonviz.core.data.sea_waves.SeaWaves`, the time):
        the sea out there has the waves of the run's wave theory, not none.
        ``whole``: the surface's triangles on dry land too, ``wet`` which points have water:
        the shore inside the domain is no edge of it."""
        from lagoonviz.render.pathtrace import (
            outward_rings,
            rim_loop,
            ring_distances,
            ring_triangles,
        )

        p = np.asarray(positions, np.float64)
        if self._flat is not None and self._flat[0] == (len(positions), level):
            return self._run_out(p, normals, level, wet)
        if triangles is not self._triangles:
            self._triangles = triangles
            self._loop = rim_loop(p, triangles)
            self._edge = None
        loop = self._loop
        if loop is None or _folds_in(p[loop, :2]):
            return self._flat_sea(p, triangles, normals, level, bed, whole, wet)
        xy = p[loop, :2]
        kind = waves[0] if waves is not None else None
        if self._edge is None or not np.array_equal(self._edge, xy) or self._waves is not kind:
            self._edge, self._waves, self._sea = xy, kind, None
            self._extent = max(float(np.ptp(xy, axis=0).max()), 1e-6)
            step = float(np.median(np.linalg.norm(np.roll(xy, -1, 0) - xy, axis=1)))
            self._step = step
            self._distances = ring_distances(step, REACH * self._extent, 1.3)
            if kind is not None:
                self._distances = _wave_rings(step, self._extent)
            self._rings = outward_rings(xy, self._distances, self._extent)
            if kind is not None:
                self._rings = _evenly_along(self._rings, xy, self._distances / (10 * step))
            m = len(loop)
            self._faces = ring_triangles(np.arange(m), m, len(self._distances)).astype(np.uint32)
        d = self._distances
        decay = np.exp(-d / max(3 * self._step, 0.2 * self._extent))[:, None]
        z = level + (p[loop, 2] - level)[None, :] * decay
        if waves is not None:
            return self._with_waves(p[loop], np.asarray(normals, np.float64)[loop], level, waves[1])
        rings = np.concatenate([self._rings, z[..., None]], axis=2)
        grid = np.concatenate([p[loop][None], rings])
        n = _ring_normals(grid)
        n[0] = np.asarray(normals, np.float64)[loop]  # no crease along the edge
        return (
            grid.reshape(-1, 3).astype(np.float32),
            self._faces,
            n.reshape(-1, 3).astype(np.float32),
        )

    def _with_waves(self, edge: np.ndarray, edge_normals: np.ndarray, level: float, time: float):
        """The rings in the waves of the theory; what the surface's edge differs from them
        by dies out over a few cells."""
        from lagoonviz.core.data.sea_waves import Sea

        k, m = len(self._distances) + 1, len(edge)
        if self._sea is None:
            grid = np.concatenate([edge[None, :, :2], self._rings])
            gaps = np.diff(self._distances, prepend=0.0, append=self._distances[-1])
            around = np.linalg.norm(np.roll(grid, -1, axis=1) - grid, axis=2)
            wide = np.maximum(np.concatenate([[gaps[0]], gaps[1:]])[:, None], around)
            self._sea = Sea(self._waves, grid.reshape(-1, 2), wide.reshape(-1))
            self._xy = grid
        eta, sx, sy = self._sea.at(time).reshape(3, k, m).astype(np.float64)
        d = np.concatenate([[0.0], self._distances])[:, None]
        # past the last waves: still water out to the horizon
        fade = 1.0 - _smooth(0.55 * WAVES_OUT * self._extent, WAVES_OUT * self._extent, d)
        near = np.exp(-d / max(6 * self._step, 0.03 * self._extent))
        nz = np.maximum(edge_normals[:, 2], 0.2)
        z = level + eta * fade + (edge[:, 2] - level - eta[0]) * near
        slope_x = sx * fade + (-edge_normals[:, 0] / nz - sx[0]) * near
        slope_y = sy * fade + (-edge_normals[:, 1] / nz - sy[0]) * near
        n = np.stack([-slope_x, -slope_y, np.ones_like(slope_x)], -1)
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        return (
            np.concatenate([self._xy, z[..., None]], axis=2).reshape(-1, 3).astype(np.float32),
            self._faces,
            n.reshape(-1, 3).astype(np.float32),
        )

    def _flat_sea(self, p: np.ndarray, triangles, normals, level: float, bed, whole, wet):
        points = p[np.unique(np.asarray(triangles))]
        if bed is not None:
            points = np.concatenate([points, np.asarray(bed, np.float64)])
        if not len(points):
            return None
        extent = max(float(np.nanmax(np.ptp(points[:, :2], axis=0))), 1e-6)
        cell = cell_size(p, triangles, share=0.99)
        q, faces = flat_sea(points, cell, level, REACH * extent)
        up = np.tile(np.array([0.0, 0.0, 1.0], np.float32), (len(q), 1))
        edges, self._out = _rim(p, triangles if whole is None else whole)
        self._rim = np.unique(edges)
        a, b = np.searchsorted(self._rim, edges).T
        m = len(self._rim)
        strips = [faces]
        for k in range(len(_RUN_OUT) - 1):
            i, o = len(q) + k * m, len(q) + (k + 1) * m
            strips += [np.stack([a + i, a + o, b + o], 1), np.stack([a + i, b + o, b + i], 1)]
        self._cell = cell
        self._flat = ((len(p), level), (q, np.concatenate(strips).astype(np.uint32), up))
        return self._run_out(p, normals, level, wet)

    def _run_out(self, p: np.ndarray, normals, level: float, wet=None):
        """The flat sea and, where a crest or a trough leaves the domain, its slope down or up
        to it: no gap between them (over a trough one would look under the flat sea)."""
        q, faces, up = self._flat[1]
        top = np.nan_to_num(p[self._rim], nan=level)
        if wet is not None:  # nothing runs out over dry land
            top[~wet[self._rim], 2] = level
        n = np.nan_to_num(np.asarray(normals, np.float64)[self._rim])
        high = top[:, 2] - level
        wide = np.minimum(5.0 * np.abs(high), 6.0 * self._cell)
        points, slopes = [q], [up]
        for s in _RUN_OUT:
            ring = top.copy()
            ring[:, :2] += self._out * (wide * s)[:, None]
            ring[:, 2] -= high * s * s * (3 - 2 * s)
            tilt = high / np.maximum(wide, 1e-9) * 6 * s * (1 - s)
            down = np.column_stack([self._out * tilt[:, None], np.ones(len(top))])
            down /= np.linalg.norm(down, axis=1, keepdims=True)
            points.append(ring)
            slopes.append((1 - s) * n + s * down)
        return (
            np.concatenate(points).astype(np.float32),
            faces,
            np.concatenate(slopes).astype(np.float32),
        )


def _evenly_along(rings: np.ndarray, loop: np.ndarray, share) -> np.ndarray:
    """Rings (k, m, 2) with their corners moved along them until they lie as evenly as
    those of the ``loop`` they go out from (``share`` >= 1: all the way): past a corner of
    the loop there are none otherwise, and no waves could show there."""

    def places(p: np.ndarray) -> np.ndarray:
        steps = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
        return np.concatenate([[0.0], np.cumsum(steps)]) / max(float(steps.sum()), 1e-30)

    wanted, out = places(loop)[:-1], np.empty_like(rings)
    for i, ring in enumerate(rings):
        own = places(ring)
        w = min(float(share[i]), 1.0)
        at = (1 - w) * own[:-1] + w * wanted
        closed = np.concatenate([ring, ring[:1]])
        out[i] = np.stack([np.interp(at, own, closed[:, c]) for c in (0, 1)], 1)
    return out


def _wave_rings(step: float, extent: float) -> np.ndarray:
    """Distances of the rings that carry waves, close enough to show them, and past them a
    few out to the horizon."""
    from lagoonviz.render.pathtrace import ring_distances

    out, d = [], 0.0
    while d < WAVES_OUT * extent:
        d += max(step, WAVES_CELL * d)
        out.append(d)
    rest = ring_distances(out[-1] - out[-2], REACH * extent - d, 1.6)
    return np.concatenate([out, d + rest])


#: a crest's way out of the domain into the flat sea: its rings, as shares of the way
_RUN_OUT = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def _rim(p: np.ndarray, triangles) -> tuple[np.ndarray, np.ndarray]:
    """The edges (two corners each) that belong to one triangle only, the surface on
    their left; and which way is out at each of their corners (sorted), level."""
    t = np.asarray(triangles, np.int64).reshape(-1, 3)
    edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    inner = np.concatenate([t[:, 2], t[:, 0], t[:, 1]])
    key = edges.min(axis=1) * len(p) + edges.max(axis=1)
    _, first, count = np.unique(key, return_index=True, return_counts=True)
    keep = first[count == 1]
    edges, inner = edges[keep], inner[keep]
    along = p[edges[:, 1], :2] - p[edges[:, 0], :2]
    out = np.column_stack([along[:, 1], -along[:, 0]])
    turned = np.einsum("ij,ij->i", out, p[inner, :2] - p[edges[:, 0], :2]) > 0
    out[turned] *= -1
    edges[turned] = edges[turned][:, ::-1]
    corners = np.unique(edges)
    total = np.zeros((len(corners), 2))
    for k in (0, 1):
        np.add.at(total, np.searchsorted(corners, edges[:, k]), np.nan_to_num(out))
    return edges, total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-300)


def _folds_in(xy: np.ndarray) -> bool:
    """An outline with bays (a coast, a harbour): rings going out from it would cross and
    lie over the domain. Its area against that of its convex hull, and how deep a bay goes
    in: a long shallow one along a coast is little area, and its rings cross all the same."""
    from scipy.spatial import ConvexHull, QhullError

    x, y = xy[:, 0], xy[:, 1]
    area = 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))
    try:
        hull = ConvexHull(xy)
    except (QhullError, ValueError):
        return True
    if area < 0.985 * hull.volume:  # (in 2D: its area)
        return True
    # (how far inside each corner lies: its distance to the nearest side of the hull)
    inside = -(xy @ hull.equations[:, :2].T + hull.equations[:, 2]).max(axis=1)
    return float(inside.max()) > BAY_DEPTH * float(np.ptp(xy, axis=0).max())


#: a bay is deep past this share of the domain's extent
BAY_DEPTH = 0.01

#: the flat sea around a footprint: at most so many squares across it
FOOTPRINT_CELLS = 384


def flat_sea(points: np.ndarray, cell: float, level: float, reach: float):
    """The sea around a domain of any outline (a coast, rivers, blocks of grids), flat at
    the still water level: squares wherever none of the domain's ``points`` lie, and a
    ring from there out to ``reach``. ``cell``: the size of the domain's large cells.
    Returns positions and triangles, facing up."""
    from scipy import ndimage

    from lagoonviz.render.pathtrace import ocean_ring

    p = np.asarray(points, np.float64)[:, :2]
    p = p[np.isfinite(p).all(axis=1)]
    low, high = p.min(axis=0), p.max(axis=0)
    size = max(float((high - low).max()) / FOOTPRINT_CELLS, 1.5 * float(cell), 1e-9)
    low = low - 3 * size
    n = np.ceil((high - low) / size).astype(int) + 3
    i, j = ((p - low) / size).astype(int).T
    covered = np.zeros(n, bool)
    covered[i, j] = True
    covered = ndimage.binary_closing(covered, iterations=1)
    covered = ndimage.binary_fill_holes(covered)
    # a square less all around, so the sea starts under the domain's edge: no gap
    open_ = ~ndimage.binary_erosion(covered, structure=np.ones((3, 3)))
    a, b = np.nonzero(open_)
    corner = np.arange((n[0] + 1) * (n[1] + 1)).reshape(n[0] + 1, n[1] + 1)
    c0, c1, c2, c3 = corner[a, b], corner[a + 1, b], corner[a + 1, b + 1], corner[a, b + 1]
    x, y = np.meshgrid(*(low[k] + size * np.arange(n[k] + 1) for k in (0, 1)), indexing="ij")
    positions = np.stack([x.ravel(), y.ravel(), np.full(x.size, float(level))], 1)
    ring, faces = ocean_ring(low, low + size * n, level, reach)
    triangles = np.concatenate(
        [np.stack([c0, c1, c2], 1), np.stack([c0, c2, c3], 1), faces.astype(int) + len(positions)]
    )
    return np.concatenate([positions, ring]).astype(np.float32), triangles.astype(np.uint32)


def _ring_normals(grid: np.ndarray) -> np.ndarray:
    """Normals (up) of a grid of rings (k, m, 3), closed along m."""
    along = np.roll(grid, -1, axis=1) - np.roll(grid, 1, axis=1)
    out = np.empty_like(grid)
    out[1:-1] = grid[2:] - grid[:-2]
    out[0], out[-1] = grid[1] - grid[0], grid[-1] - grid[-2]
    n = np.cross(out, along)
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-300)
    return np.where(n[..., 2:3] < 0, -n, n)


# ======================================================================== mirror
def mirror_matrices(world: np.ndarray, projection: np.ndarray, level: float):
    """The camera that sees what the water mirrors: ``world`` (4 x 4, camera to world)
    turned over at z = ``level``, and ``projection`` with its near plane laid into the
    water (Lengyel's oblique near plane, depth 0 to 1), so nothing under water shows.
    Its picture belongs to a point of the water where that point projects to."""
    m = np.asarray(world, np.float64).copy()
    m[2, :3] *= -1.0
    m[2, 3] = 2.0 * level - m[2, 3]
    m[:3, 1] *= -1.0  # the camera's up turned back: right-handed again
    return m, _cut_off(m, projection, (0.0, 0.0, 1.0, -level))  # what is over the water is kept


def _cut_off(world: np.ndarray, projection: np.ndarray, plane) -> np.ndarray:
    """The ``projection`` of a camera with its near plane laid into a ``plane`` (its normal, to
    the side that is kept, and offset); the camera is on the other side."""
    c = np.asarray(world, np.float64).T @ np.asarray(plane, np.float64)  # in the camera's frame
    p = np.asarray(projection, np.float64).copy()
    corner = np.linalg.inv(p) @ np.array([_sign(c[0]), _sign(c[1]), 1.0, 1.0])
    reach = float(c @ corner)
    if abs(reach) > 1e-12:
        p[2] = c * (float(p[3] @ corner) / reach)
    return p


def _sign(x: float) -> float:
    return -1.0 if x < 0 else 1.0


# ======================================================================== shader
_VERTEX = """
{$ include 'pygfx.std.wgsl' $}
$$ if use_colormap is defined
    {$ include 'pygfx.colormap.wgsl' $}
$$ endif
{{ light_definitions }}
$$ if receive_shadow
    {$ include 'pygfx.light_shadow.wgsl' $}
$$ endif

struct VertexInput { @builtin(vertex_index) vertex_index : u32, };

// the wind's waves (lagoonviz.core.wind_waves): how much of them gets to a place
fn wind_share(p: vec2<f32>) -> f32 {
    let box = u_material.shelter_box;
    if (box.z <= 0.0) { return 1.0; }
    let at = clamp((p - box.xy) / box.zw, vec2<f32>(0.0), vec2<f32>(1.0));
    let here = textureSampleLevel(t_shelter, s_shelter, at, 0.0);
    return here.r * smoothstep(0.2, 2.0, here.g / max(u_material.wind_waves.x, 1.0e-6));
}
// their height, slopes and the squares of these: the tile twice, turned a little either way,
// so that it is not seen to repeat
fn wind_sea(p: vec2<f32>, level: f32) -> vec4<f32> {
    let w = u_material.wind;
    let q = vec2<f32>(dot(p, w), w.x * p.y - w.y * p.x) / u_material.wind_waves.y;
    let turn = mat2x2<f32>(0.985, 0.174, -0.174, 0.985);
    let a = textureSampleLevel(t_wind, s_wind, turn * q, level);
    let b = textureSampleLevel(t_wind, s_wind, q * turn + vec2<f32>(0.37, 0.61), level);
    let own = transpose(turn) * a.yz + turn * b.yz;
    let s = vec2<f32>(w.x * own.x - w.y * own.y, w.y * own.x + w.x * own.y);
    return vec4<f32>(0.707 * (a.x + b.x), 0.707 * s, 0.5 * (a.w + b.w));
}

// what an overturning crest does to the water: how much higher it stands, how bare it is
fn formed(p: vec2<f32>) -> vec2<f32> {
    let at = (p - u_material.foam_box.xy) / u_material.foam_box.zw;
    if (any(at < vec2<f32>(0.0)) || any(at > vec2<f32>(1.0))) { return vec2<f32>(0.0); }
    return textureSampleLevel(t_form, s_form, at, 0.0).rg;
}

fn slope_of(n: vec3<f32>) -> vec2<f32> {
    let up = select(max(n.z, 0.05), min(n.z, -0.05), n.z < 0.0);
    return -n.xy / up;
}
// the height a third of the way from a corner to another one
fn third(a: vec3<f32>, b: vec3<f32>, slope: vec2<f32>) -> f32 {
    let way = b.xy - a.xy;
    let most = CURVED_MOST * length(way);
    let line = (b.z - a.z) / 3.0;
    return a.z + line + clamp(dot(slope, way) / 3.0 - line, -most, most);
}
fn curved(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, ga: vec2<f32>, gb: vec2<f32>,
          gc: vec2<f32>, s: vec3<f32>) -> f32 {
    let ab = third(a, b, ga);
    let ba = third(b, a, gb);
    let bc = third(b, c, gb);
    let cb = third(c, b, gc);
    let ca = third(c, a, gc);
    let ac = third(a, c, ga);
    let middle = 0.25 * (ab + ba + bc + cb + ca + ac) - (a.z + b.z + c.z) / 6.0;
    let q = s * s;
    return dot(vec3<f32>(a.z, b.z, c.z), q * s) + 6.0 * middle * s.x * s.y * s.z
        + 3.0 * (ab * q.x * s.y + ba * q.y * s.x + bc * q.y * s.z + cb * q.z * s.y
        + ca * q.z * s.x + ac * q.x * s.z);
}

@vertex
fn vs_main(in: VertexInput) -> Varyings {
    let index = i32(in.vertex_index);
    let small = index / 3;
    let sub_index = index % 3;
    // each triangle in parts, curved as the slopes at its corners say (lagoonviz.core.curved)
    let parts = max(i32(u_material.parts), 1);
    let face_index = small / (parts * parts);
    let own = small - face_index * parts * parts;
    let row = i32(floor(sqrt(f32(own) + 0.25)));
    let at_ = own - row * row;
    var corner = vec2<i32>(row, at_ / 2);
    if (at_ % 2 == 0) {
        if (sub_index > 0) { corner += vec2<i32>(1, sub_index - 1); }
    } else {
        if (sub_index == 1) { corner += vec2<i32>(1, 1); }
        if (sub_index == 2) { corner += vec2<i32>(0, 1); }
    }
    let part = vec3<f32>(f32(parts - corner.x), f32(corner.x - corner.y), f32(corner.y))
        / f32(parts);
    let vii = vec3<i32>(load_s_indices(face_index));
    let pa = load_s_positions(vii.x);
    let pb = load_s_positions(vii.y);
    let pc = load_s_positions(vii.z);
    let na = load_s_normals(vii.x);
    let nb = load_s_normals(vii.y);
    let nc = load_s_normals(vii.z);
    var place = pa * part.x + pb * part.y + pc * part.z;
    if (parts > 1) {
        place.z = curved(pa, pb, pc, slope_of(na), slope_of(nb), slope_of(nc), part);
    } else if (sub_index == 0) { place = pa; } else if (sub_index == 1) { place = pb; }
    else { place = pc; }
    var world_pos = u_wobject.world_transform * vec4<f32>(place, 1.0);
    if (u_material.form > 0.0) { world_pos.z += formed(world_pos.xy).x; }
    if (u_material.wind_waves.x > 0.0) {
        // (only those that the mesh can show; none at the domain's sides, where it ends)
        let box = u_material.foam_box;
        let in_ = min(world_pos.xy - box.xy, box.xy + box.zw - world_pos.xy);
        let edge = smoothstep(0.0, 0.12 * u_material.wind_waves.y, min(in_.x, in_.y));
        if (edge > 0.0) {
            world_pos.z += edge * wind_share(world_pos.xy)
                * wind_sea(world_pos.xy, u_material.wind_waves.z).x;
        }
    }
    var varyings: Varyings;
    varyings.world_pos = vec3<f32>(world_pos.xyz / world_pos.w);
    let ndc = u_stdinfo.projection_transform * u_stdinfo.cam_transform * world_pos;
    varyings.position = vec4<f32>(ndc);
    let normal_matrix = transpose(u_wobject.world_transform_inv);
    let turned = na * part.x + nb * part.y + nc * part.z;
    varyings.normal = vec3<f32>((normal_matrix * vec4<f32>(turned, 0.0)).xyz);
    $$ if use_map
    varyings.texcoord = f32(load_s_texcoords(vii.x)) * part.x
        + f32(load_s_texcoords(vii.y)) * part.y + f32(load_s_texcoords(vii.z)) * part.z;
    $$ endif
    $$ if lip is defined
    varyings.sheet = vec4<f32>(load_s_sheet(vii[sub_index]));
    varyings.ride = vec4<f32>(load_s_ride(vii[sub_index]));
    $$ endif
    varyings.pick_id = u32(u_wobject.global_id);
    varyings.pick_idx = u32(face_index);
    varyings.pick_coords = vec3<f32>(part);
    return varyings;
}
"""

_FRAGMENT = """
// where the picture of what lies under water, taken ``wide`` times as wide as the view, has
// a place of the view (both 0 to 1)
fn below_uv(uv: vec2<f32>, wide: f32) -> vec2<f32> {
    if (wide <= 1.0) { return uv; }
    return (uv - 0.5) / wide + 0.5;
}
// a place as projected, on that picture; it ends somewhere: what lies past that is pulled in
fn below_on(at: vec4<f32>, screen: vec2<f32>, wide: f32) -> vec2<f32> {
    let shift = below_uv(at.xy / at.w * vec2<f32>(0.5, -0.5) + 0.5, wide) - screen;
    let left = select(screen, 1.0 - screen, shift > vec2<f32>(0.0));
    let over = abs(shift) / max(left, vec2<f32>(1e-4));
    let most = max(over.x, over.y);
    return min(screen + shift / pow(1.0 + pow(most, 6.0), 0.16667), vec2<f32>(0.9995));
}
// how deep under the water at ``p`` the ray ``down_ray`` (1 deep) meets what the picture of all
// under it shows, and whether it does: over a bed alone by trying where that one's depth has it,
// from ``start`` on; past things, or where that comes to no end, step by step down to ``whole``
fn bed_past(p: vec3<f32>, view: mat4x4<f32>, screen: vec2<f32>, size: vec2<f32>, wide: f32,
        level: f32, top: f32, d: f32) -> f32 {
    let at = below_on(view * vec4<f32>(p, 1.0), screen, wide);
    let there = textureLoad(t_below, vec2<i32>(at * size), 0).a;
    return select(-1.0e6, d - (top - level - there), there > -2.9e4);
}
fn bed_met(p: vec3<f32>, down_ray: vec3<f32>, view: mat4x4<f32>, screen: vec2<f32>,
        size: vec2<f32>, level: f32, wide: f32, whole: f32, start: f32, things: bool)
        -> vec2<f32> {
    let step_ = whole / 12.0;
    if (!things) {
        var d = min(start, whole);
        for (var k = 0; k < 4; k++) {
            let past = bed_past(p + down_ray * d, view, screen, size, wide, level, p.z, d);
            if (past < -9.0e5) { break; }
            if (abs(past) < 0.06 * step_) { return vec2<f32>(d, 1.0); }
            d = clamp(d - past, 0.0, whole);
        }
    }
    var was = -1.0;
    for (var k = 1; k <= 12; k++) {
        var far = step_ * f32(k);
        let past = bed_past(p + down_ray * far, view, screen, size, wide, level, p.z, far);
        if (past >= 0.0 && (was < 0.0 || k == 12)) {
            // it is past something: met it, or went by behind it
            var near_ = far - step_;
            var off = past;
            for (var i = 0; i < 5; i++) {
                let d = 0.5 * (near_ + far);
                let by = bed_past(p + down_ray * d, view, screen, size, wide, level, p.z, d);
                if (by >= 0.0) { far = d; off = by; } else { near_ = d; }
            }
            if (off < 0.2 * step_) { return vec2<f32>(far, 1.0); }
        }
        was = past;
    }
    return vec2<f32>(whole, 0.0);
}
// what a ray from the water meets, followed up through the picture from under the water (its
// alpha: how high what it shows is over the level, as the ray's start is ``over`` it), from
// ``low`` to ``top`` over its start: the colour, and whether there is something
fn mirror_height(at: vec3<f32>, view: mat4x4<f32>) -> vec3<f32> {
    let c = view * vec4<f32>(at, 1.0);
    let uv = c.xy / c.w * vec2<f32>(0.5, -0.5) + 0.5;
    if (c.w <= 0.0 || any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) {
        return vec3<f32>(uv, -3.0e4);
    }
    let size = vec2<f32>(textureDimensions(t_mirror));
    return vec3<f32>(uv, textureLoad(t_mirror, vec2<i32>(uv * size), 0).a);
}
fn mirror_met(p: vec3<f32>, r: vec3<f32>, view: mat4x4<f32>, over: f32, low: f32, top: f32,
        steps: i32) -> vec4<f32> {
    let grows = pow(max(top / low, 1.001), 1.0 / f32(steps - 1));
    var h = low;
    var under_ = 0.0;
    var was = -1.0;
    for (var k = 0; k < steps; k++) {
        let there = mirror_height(p + r * (h / r.z), view).z;
        let past = select(-1.0, over + h - there, there > -2.9e4);
        if (past >= 0.0 && was < 0.0) {
            var a = under_;
            var b = h;
            var off = past;
            for (var i = 0; i < 6; i++) {
                let c = 0.5 * (a + b);
                let seen = mirror_height(p + r * (c / r.z), view).z;
                let by = select(-1.0, over + c - seen, seen > -2.9e4);
                if (by >= 0.0) { b = c; off = by; } else { a = c; }
            }
            if (off < 0.06 * h + 0.2 * low) { return mirror_at(p + r * (b / r.z), view); }
        }
        was = past;
        under_ = h;
        h *= grows;
    }
    return vec4<f32>(0.0);
}
fn mirror_at(at: vec3<f32>, view: mat4x4<f32>) -> vec4<f32> {
    let on = mirror_height(at, view).xy;
    let size = vec2<f32>(textureDimensions(t_mirror));
    return vec4<f32>(textureLoad(t_mirror, vec2<i32>(on * size), 0).rgb, 1.0);
}
// in a hall one knows where to look: at what stands in the water (within ``things``, up to
// ``top``), then the basin's wall, then what stands behind it. ``deck``: the floor there
fn hall_met(p: vec3<f32>, r: vec3<f32>, view: mat4x4<f32>, level: f32, hall: vec4<f32>,
        walls: vec4<f32>, deck: f32, things: vec4<f32>, top: f32) -> vec4<f32> {
    let unit = hall.w;
    let low = 0.02 * unit;
    let over = p.z - level;
    let way = select(r.xy, vec2<f32>(1.0e-6), abs(r.xy) < vec2<f32>(1.0e-6));
    // (heights over the level stand for the way along the ray)
    let rise = r.z / way;
    let one = (things.xy - p.xy) * rise;
    let two = (things.zw - p.xy) * rise;
    let enter = max(max(min(one.x, two.x), min(one.y, two.y)), 0.0);
    let leave = min(max(one.x, two.x), max(one.y, two.y));
    if (things.z > things.x && leave > enter && enter < top) {
        let last = max(min(leave, top), 1.5 * low);
        let met = mirror_met(p, r, view, over, max(enter, low), last, 14);
        if (met.a > 0.0) { return met; }
    }
    let half_ = vec2<f32>(0.5 * (walls.y - walls.x) - BASIN_X, walls.w - BASIN_Y) * unit;
    let sides = (hall.xy + sign(way) * half_ - p.xy) * rise;
    let out_ = max(min(sides.x, sides.y), 0.0);
    if (over + out_ < deck * unit) {
        let on = p + r * (out_ / r.z);
        let there = mirror_height(on, view).z;
        if (abs(there - over - out_) < 0.1 * unit) { return mirror_at(on, view); }
        return mirror_met(p, r, view, over, low, 1.6 * deck * unit, 8);
    }
    let tall = (deck + THINGS_TOP) * unit;
    if (out_ < tall) { return mirror_met(p, r, view, over, max(out_, low), tall, 8); }
    return vec4<f32>(0.0);
}
// the slopes of the waves behind a ship (x, y) and what of them a pixel does not show (z):
// ``at``: amidships and where she heads, ``box``: of the map in her frame
fn ship_waves(map: texture_2d<f32>, how: sampler, p: vec2<f32>, at: vec4<f32>, box: vec4<f32>,
              gone: f32, foot: f32) -> vec3<f32> {
    let d = p - at.xy;
    let own = vec2<f32>(dot(d, at.zw), at.z * d.y - at.w * d.x);
    let uv = (own - box.xy) / box.zw;
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) { return vec3<f32>(0.0); }
    let texel = box.z / f32(textureDimensions(map).x);
    let seen = textureSampleLevel(map, how, uv, max(log2(max(foot / texel, 1.0)), 0.0));
    // since the start they have come half as far as she (their energy goes at half her speed)
    let there = 1.0 - smoothstep(0.35 * gone, 0.6 * gone, -own.x);
    let turned = vec2<f32>(at.z * seen.x - at.w * seen.y, at.w * seen.x + at.z * seen.y);
    return vec3<f32>(turned, max(seen.z - dot(seen.xy, seen.xy), 0.0)) * there;
}
// the foam's pattern at two places, the second counting for ``part``: as even as at one of
// them, or its white would come and go as the two take turns
// the slopes of the rings that drops make on the water, and in z how white they splash
fn rain_rings(p: vec2<f32>, time: f32, foot: f32, much: f32) -> vec3<f32> {
    var out = vec3<f32>(0.0);
    for (var k = 0; k < 3; k++) {
        let size = 0.42 + 0.17 * f32(k);
        let seen = 1.0 - smoothstep(0.10, 0.35, foot / size);
        if (seen <= 0.0) { continue; }
        let q = p / size + vec2<f32>(3.1, 7.7) * f32(k);
        let cell = floor(q);
        let own = hash2(cell + 13.0 * f32(k));
        let run = time * 1.55 + own * 17.0;
        let turn = floor(run);
        let age = run - turn;
        let which = hash2(cell + vec2<f32>(turn * 0.71, turn * 1.37));
        if (which > 0.75 * min(much, 1.3)) { continue; }
        let at = 0.5 + 0.24 * vec2<f32>(cos(which * 61.0), sin(which * 97.0));
        let d = (q - cell - at) * size;
        let r = max(length(d), 1e-4);
        let front = r - 0.30 * age * size / 0.42;
        let wave = sin(front * 95.0) * exp(-front * front * 1500.0) * (1.0 - age) * (1.0 - age);
        out += seen * vec3<f32>(d / r * wave * 0.55,
            (1.0 - smoothstep(0.010, 0.022, r)) * (1.0 - smoothstep(0.05, 0.16, age)));
    }
    return out;
}
// short crests that break in a storm, x along the wind: white at the front, torn behind
fn whitecaps(p: vec2<f32>, time: f32, own: f32, share: f32) -> f32 {
    let q = p / vec2<f32>(15.0, 11.0);
    let cell = floor(q);
    let run = time / 4.5 + 9.0 * hash2(cell + own);
    let turn = floor(run);
    let age = run - turn;
    let of_it = cell + own + vec2<f32>(turn * 0.71, turn * 1.37);
    if (hash2(of_it) > share) { return 0.0; }
    let size = 0.55 + 0.45 * hash2(of_it + 5.0);
    let at = (q - cell) * vec2<f32>(15.0, 11.0);
    let c = (at.y - 5.5 - 1.5 * (hash2(of_it + 9.0) - 0.5)) / (3.4 * size);
    // the crest is bent, its ends lag; what it left stays behind
    let torn = 1.3 * (value_noise(p * 0.9 + turn) - 0.5) + 0.7 * (value_noise(p * 2.6) - 0.5);
    let a = at.x - 8.5 - 3.5 * age + 1.6 * c * c * size + torn;
    let front = (1.0 - smoothstep(0.0, 0.5, a));
    let white = 0.92 * exp(min(a, 0.0) / (0.55 * size)) * (1.0 - smoothstep(0.35, 0.8, age))
        + 0.52 * exp(min(a, 0.0) / (2.6 * size));
    return front * white * (1.0 - smoothstep(0.45, 1.0, abs(c)))
        * smoothstep(0.0, 0.12, age) * (1.0 - smoothstep(0.55, 1.0, age));
}
fn foam_two(a: vec2<f32>, b: vec2<f32>, level: f32, part: f32) -> vec2<f32> {
    let one = textureSampleLevel(t_pattern, s_pattern, a, level).rg - 0.5;
    let two = textureSampleLevel(t_pattern, s_pattern, b, level).rg - 0.5;
    let same = exp(-150.0 * dot(b - a, b - a));
    let whole = sqrt(1.0 - 2.0 * (1.0 - same) * part * (1.0 - part));
    return clamp(0.5 + mix(one, two, part) / whole, vec2<f32>(0.0), vec2<f32>(1.0));
}
// the white water on a surface cut from a volume, on one of the planes it is laid on: how much
// of it is covered, how high it stands and the slope of that. Where it is thick, heaps of
// bubbles; where it thins out, webs of three sizes that grow faint before they tear
fn cut_foam(q0: vec2<f32>, q1: vec2<f32>, part: f32, fine: f32, last: f32, thick: f32)
    -> vec4<f32> {
    let turn = mat2x2<f32>(0.80, 0.60, -0.60, 0.80);
    let b0 = (turn * q0) * 2.9 + 0.37;
    let b1 = (turn * q1) * 2.9 + 0.37;
    let c0 = (q0 * turn) * 8.3 + 0.11;
    let c1 = (q1 * turn) * 8.3 + 0.11;
    let lb = clamp(fine + 1.54, 0.0, last);
    let lc = clamp(fine + 3.05, 0.0, last);
    let a = foam_two(q0, q1, fine, part);
    let b = foam_two(b0, b1, lb, part);
    let c = foam_two(c0, c1, lc, part);
    let high = 0.44 * a.r + 0.34 * b.r + 0.22 * c.r;
    let heaps = smoothstep(0.98 - 0.92 * thick - 0.24, 0.98 - 0.92 * thick + 0.22, high);
    // (finer than a pixel a web is an even veil of as much white)
    let webs = max(max(smoothstep(0.52, 0.98, a.g) * (0.45 + 0.75 * b.r),
        0.80 * smoothstep(0.50, 0.98, b.g) * (0.35 + 0.90 * c.r)),
        0.42 * smoothstep(0.45, 0.95, c.g));
    let web = min(webs, 1.0) * smoothstep(0.03, 0.55, thick) * (0.35 + 0.65 * a.r);
    let film = 0.22 * thick * (0.3 + 0.7 * c.r);
    let cover = 1.0 - (1.0 - heaps) * (1.0 - web) * (1.0 - film);
    let e = 0.006;
    let sx = foam_two(q0 + vec2<f32>(e, 0.0), q1 + vec2<f32>(e, 0.0), fine, part).r - a.r;
    let sy = foam_two(q0 + vec2<f32>(0.0, e), q1 + vec2<f32>(0.0, e), fine, part).r - a.r;
    let fx = foam_two(b0 + turn * vec2<f32>(e, 0.0), b1 + turn * vec2<f32>(e, 0.0), lb, part).r;
    let fy = foam_two(b0 + turn * vec2<f32>(0.0, e), b1 + turn * vec2<f32>(0.0, e), lb, part).r;
    return vec4<f32>(cover, high, vec2<f32>(sx + 0.8 * (fx - b.r), sy + 0.8 * (fy - b.r)));
}

// how much more or less light the ripples throw on the bed under them: they bend the sun's
// rays together or apart (``deep``: how far below them it lies)
fn ripple_focus(at: vec2<f32>, tile: f32, slope: f32, deep: f32, foot: f32) -> f32 {
    let size = f32(textureDimensions(t_ripples).x);
    var bent = 0.0;
    var fine = 1.0;
    let turn = mat2x2<f32>(0.8, -0.6, 0.6, 0.8);
    var q = at / tile;
    for (var k = 0; k < 2; k++) {
        let e = max(foot * fine / tile, 1.0 / size);
        let level = clamp(log2(e * size), 0.0, log2(size));
        let dx = textureSampleLevel(t_ripples, s_ripples, q + vec2<f32>(e, 0.0), level).x
            - textureSampleLevel(t_ripples, s_ripples, q - vec2<f32>(e, 0.0), level).x;
        let dy = textureSampleLevel(t_ripples, s_ripples, q + vec2<f32>(0.0, e), level).y
            - textureSampleLevel(t_ripples, s_ripples, q - vec2<f32>(0.0, e), level).y;
        bent += (dx + dy) / (2.0 * e * tile / fine) * select(0.6, 1.0, k == 0);
        q = (turn * q) * 2.7 + vec2<f32>(0.29, 0.18);
        fine = 2.7;
    }
    return exp(clamp(0.25 * deep * slope * bent, -0.7, 1.3));
}

fn hash2(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(0.1031, 0.1030));
    let r = q + dot(q, q.yx + 33.33);
    return fract((r.x + r.y) * r.x);
}
fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    var f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash2(i), hash2(i + vec2<f32>(1.0, 0.0)), f.x),
               mix(hash2(i + vec2<f32>(0.0, 1.0)), hash2(i + vec2<f32>(1.0, 1.0)), f.x), f.y);
}
// soft heaps of water of all sizes about one: how high (0 to 1) and the slope
fn billows(p: vec2<f32>) -> vec3<f32> {
    let cell = floor(p);
    var out = vec3<f32>(0.0);
    for (var k = 0; k < 9; k++) {
        let c = cell + vec2<f32>(f32(k % 3) - 1.0, f32(k / 3) - 1.0);
        let a = hash2(c + 17.3);
        let b = hash2(c.yx * 1.31 + 45.1);
        let r = 0.60 + 0.45 * hash2(c + 91.7);
        let d = p - c - vec2<f32>(0.5) - 0.90 * (vec2<f32>(a, b) - 0.5);
        let h = max(1.0 - dot(d, d) / (r * r), 0.0);
        let high = 0.35 + 0.65 * hash2(c.yx + 7.9);
        out += high * vec3<f32>(h * h, -4.0 * h * d / (r * r));
    }
    // (many together are no higher than one: 1 - exp)
    let left = exp(-1.5 * out.x);
    return vec3<f32>(1.0 - left, 1.5 * left * out.yz);
}
// white water that tumbles down a breaking crest: how high its billows stand (0 to 1), their
// slope, and how wide its tongues reach out; ``waves``: their height [m], ``crest``: its speed
fn tumbling(p: vec2<f32>, crest: vec2<f32>, waves: f32, time: f32, foot: f32) -> vec4<f32> {
    let period = 0.4 + 1.1 * sqrt(waves);
    let size = 0.34 * waves;
    var out = vec4<f32>(0.0);
    for (var half = 0; half < 2; half++) {
        let beat = time / period + 0.5 * f32(half);
        let turn = floor(beat);
        let share = beat - turn;
        // (mostly one of the two is seen: both together would blur)
        let much = smoothstep(0.25, 0.75, 1.0 - abs(2.0 * share - 1.0));
        var q = (p - (share - 0.5) * period * crest) / size + 7.0 * vec2<f32>(turn % 61.0,
            turn % 53.0);
        // torn about by the eddies
        q += 0.55 * (vec2<f32>(value_noise(q * 1.1), value_noise(q.yx * 1.1 + 31.0)) - 0.5)
            + 0.22 * (vec2<f32>(value_noise(q * 3.7), value_noise(q.yx * 3.7 + 17.0)) - 0.5);
        var made = vec4<f32>(0.0);
        var scale = 1.0;
        var part = 0.32;
        for (var k = 0; k < 5; k++) {
            // (each seen while it is larger than some pixels, then even)
            let seen = 1.0 - smoothstep(0.16, 0.50, foot * scale / size);
            var one = vec3<f32>(0.55, 0.0, 0.0);
            if (seen > 0.0) {
                let turned = f32(k) * 1.9;
                let c = cos(turned);
                let s = sin(turned);
                let b = billows(mat2x2<f32>(c, s, -s, c) * q * scale + f32(k) * 13.7);
                one = mix(one, vec3<f32>(b.x, c * b.y + s * b.z, c * b.z - s * b.y), seen);
            }
            made += vec4<f32>(0.78 * part * one.x, 0.50 * part * one.yz, 0.0);
            scale *= 2.3;
            part *= 0.84;
        }
        made.w = value_noise(q * 0.36) * 0.65 + 0.35 * value_noise(q * 0.9 + 3.0);
        out += much * made;
    }
    return out;
}
// noise in the water a crest throws, at three sizes: it left at ``at`` and a ``time``, the crest
// goes with ``crest``; two of it in turn, as above. Long along the way of the water
fn thrown_noise(at: vec2<f32>, crest: vec2<f32>, time: f32, waves: f32, period: f32, foot: f32)
    -> vec3<f32> {
    var out = vec3<f32>(0.0);
    for (var half = 0; half < 2; half++) {
        let beat = time / period + 0.5 * f32(half);
        let turn = floor(beat);
        let share = beat - turn;
        let much = smoothstep(0.25, 0.75, 1.0 - abs(2.0 * share - 1.0));
        let q = (at - (share - 0.5) * period * 0.78 * crest) / waves
            + 7.0 * vec2<f32>(turn % 61.0, turn % 53.0);
        let fine = 1.0 - smoothstep(0.15, 0.6, foot * 14.0 / waves);
        out += much * vec3<f32>(value_noise(q * 2.3), value_noise(q * 5.9 + 17.0),
            mix(0.5, 0.6 * value_noise(q * 15.0 + 31.0) + 0.4 * value_noise(q * 37.0 + 5.0), fine));
    }
    return out;
}
// the look's surroundings in a world direction, blurred for rough water
fn sky(d: vec3<f32>, blur: f32) -> vec3<f32> {
    return srgb2physical(textureSampleLevel(t_sky, s_sky, vec3<f32>(-d.x, d.y, d.z), blur).rgb);
}

@fragment
fn fs_main(varyings: Varyings, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    {$ include 'pygfx.clipping_planes.wgsl' $}
    let m = u_material;
    let p = varyings.world_pos;
    let eye = u_stdinfo.cam_transform_inv[3].xyz;
    let parallel = is_orthographic();
    let away = p - eye;
    let distance = length(away);
    let v = select(normalize(-away), normalize(u_stdinfo.cam_transform_inv[2].xyz), parallel);
    // the surface's normal faces up; a wave that folds over keeps its own side
    var n0 = normalize(varyings.normal) * m.faces;
    var wind_lost = 0.0;
    var bare = 0.0;
    if (m.form > 0.0) {
        let e = m.foam_box.z / f32(textureDimensions(t_form).x);
        let here = formed(p.xy);
        let dx = formed(p.xy + vec2<f32>(e, 0.0)).x - formed(p.xy - vec2<f32>(e, 0.0)).x;
        let dy = formed(p.xy + vec2<f32>(0.0, e)).x - formed(p.xy - vec2<f32>(0.0, e)).x;
        n0 = normalize(n0 / max(abs(n0.z), 0.05) - vec3<f32>(dx, dy, 0.0) / (2.0 * e));
        bare = here.y;
    }
    if (m.wind_waves.x > 0.0) {
        let wide = f32(textureDimensions(t_wind).x);
        let flat_ = select(distance * m.pixel_angle, m.pixel_size, parallel)
            / max(abs(dot(n0, v)), 0.06) * 0.55;
        let fine = clamp(log2(max(flat_ * wide / m.wind_waves.y, 1.0)), 0.0, log2(wide));
        let share = wind_share(p.xy);
        let sea = wind_sea(p.xy, fine);
        n0 = normalize(n0 + vec3<f32>(-share * sea.yz, 0.0) * n0.z);
        wind_lost = share * share * max(sea.w - dot(sea.yz, sea.yz), 0.0);
    }
    let under_water = eye.z < m.level - 0.5 * m.wave_height && !parallel;
    // CFD's, over water: a jet or a drop is a thin sheet, glass from either side
    if (m.cut > 0.5 && !under_water && dot(n0, v) < 0.0 && !(n0.z > 0.0 && v.z > 0.0)) {
        n0 = -n0;
    }
    $$ if lip is defined
    n0 *= sign(dot(n0, v) + 1.0e-6);  // (a sheet: water from either side)
    $$ endif
    // (the heap of a roller leans over: its underside is foam too, not the deep from below)
    if (m.roller > 0.0 && dot(n0, v) < 0.0) { n0 = -n0; }
    let above = dot(n0, v) >= select(0.0, 0.15, under_water) || (n0.z > 0.0 && v.z > 0.0);

    // ripples: two layers of the tile, the second finer and turned; as fine as a pixel
    // shows them (foot: a pixel on the water), the rest of their slope is roughness
    let grazing = max(abs(dot(n0, v)), 0.06);
    let foot = select(distance * m.pixel_angle, m.pixel_size, parallel) / grazing * 0.55;
    let texels = f32(textureDimensions(t_ripples).x);
    let last = log2(texels);
    let q1 = p.xy / m.ripple_tile;
    let turn = mat2x2<f32>(0.8, -0.6, 0.6, 0.8);
    let q2 = (turn * q1) * 2.7 + vec2<f32>(0.29, 0.18);
    let level1 = clamp(log2(max(foot * texels / m.ripple_tile, 1.0)), 0.0, last);
    let level2 = clamp(log2(max(foot * 2.7 * texels / m.ripple_tile, 1.0)), 0.0, last);
    var slope = vec2<f32>(0.0);
    var lost = 0.0;
    // near by the small ones make the picture, far off the long ones
    let close = select(1.0 - smoothstep(12.0, 160.0, distance), 0.0, parallel);
    if (m.ripple_slope > 0.0) {
        let r1 = textureSampleLevel(t_ripples, s_ripples, q1, level1);
        let r2 = textureSampleLevel(t_ripples, s_ripples, q2, level2);
        // seen from near, a third one finer still: the small sharp ripples on the others
        let turn3 = mat2x2<f32>(0.28, 0.96, -0.96, 0.28);
        let q3 = (turn3 * q1) * 8.3 + vec2<f32>(0.61, 0.47);
        let level3 = clamp(log2(max(foot * 8.3 * texels / m.ripple_tile, 1.0)), 0.0, last);
        let r3 = textureSampleLevel(t_ripples, s_ripples, q3, level3);
        // and from very near a fourth: what the breeze draws on all of them
        let turn4 = mat2x2<f32>(0.90, 0.44, -0.44, 0.90);
        let q4 = (turn4 * q1) * 23.0 + vec2<f32>(0.13, 0.77);
        let level4 = clamp(log2(max(foot * 23.0 * texels / m.ripple_tile, 1.0)), 0.0, last);
        let r4 = textureSampleLevel(t_ripples, s_ripples, q4, level4);
        let gust = 0.65 + 0.7 * value_noise(p.xy / m.ripple_tile * vec2<f32>(0.51, 0.37));
        let strength = m.ripple_slope * gust;
        let share = mix(vec4<f32>(1.0, 0.42, 0.34, 0.20), vec4<f32>(0.42, 0.50, 0.62, 0.62), close);
        slope = strength * (share.x * r1.xy + share.y * (transpose(turn) * r2.xy)
            + share.z * (transpose(turn3) * r3.xy) + share.w * (transpose(turn4) * r4.xy));
        lost = strength * strength * dot(share * share, max(vec4<f32>(
            r1.z - dot(r1.xy, r1.xy), r2.z - dot(r2.xy, r2.xy),
            r3.z - dot(r3.xy, r3.xy), r4.z - dot(r4.xy, r4.xy)), vec4<f32>(0.0)));
    }
    // the waves of ships under way that the grid does not have
    var wake = vec3<f32>(0.0);
    if (m.wake_gone.x > 0.0 && m.roller <= 0.0) {
        wake += ship_waves(t_wake0, s_wake0, p.xy, m.wake_at0, m.wake_box0, m.wake_gone.x, foot);
    }
    if (m.wake_gone.y > 0.0 && m.roller <= 0.0) {
        wake += ship_waves(t_wake1, s_wake1, p.xy, m.wake_at1, m.wake_box1, m.wake_gone.y, foot);
    }
    slope += wake.xy;
    lost += wake.z + wind_lost;
    var splash = 0.0;
    if (m.weather.x > 0.0) {
        // near by one sees the rings, farther off the water is dull with them
        let rings = rain_rings(p.xy, m.weather.z, foot, m.weather.x);
        slope += rings.xy;
        splash = rings.z;
        lost += 0.010 * min(m.weather.x, 1.0) * smoothstep(0.02, 0.10, foot);
    }
    let rough = clamp(sqrt(lost) / 0.2, 0.0, 1.0);

    let side = select(-1.0, 1.0, n0.z >= 0.0);
    var n = normalize(n0 + side * vec3<f32>(-slope, 0.0) * abs(n0.z));
    if (!above) { n = -n; }
    var nv = dot(n, v);
    if (nv < 0.02) { n = normalize(n + v * (0.03 - nv)); nv = max(dot(n, v), 0.02); }

    // a metre on the water, as a share of the view's height
    let per_metre = 1.0 / select(distance * m.view_pixel, m.view_pixel, parallel)
        / u_stdinfo.physical_size.y;

    // the sun, and what stands in its light
    let sun = normalize(m.sun_direction.xyz);
    var lit = 1.0;
    $$ if receive_shadow and num_dir_lights > 0
    for (var i = 0; i < {{num_dir_lights}}; i++) {
        let light = u_directional_lights[i];
        if (light.cast_shadow != 0) {
            let coords = light.light_view_proj_matrix * vec4<f32>(p, 1.0);
            let bias = light.shadow_bias;
            lit *= get_shadow(u_shadow_map_dir_light, u_shadow_sampler, i, coords, bias);
        }
    }
    $$ endif
    let lit_near = lit;  // (a variable's colours are lit without the shadows of land and clouds)
    lit *= solid_open(p.xy, p.z).x;

    // white water: how much lies here, and its pattern: patches where it is fresh, lace
    // where it is old; finer than a pixel it is an even veil of as much white
    var foam = 0.0;
    var foam_light = 0.0;
    var thick = 0.0;
    var small_caps = 0.0;  // white by whitecaps, not by the breaking waves of the results
    var washed = 0.0;
    var creased = 0.0;
    var strong = 0.0;  // how strongly it breaks here
    var on_below = varyings.position.xy;
    if (m.below_wide > 1.0) {
        on_below = below_uv(on_below / u_stdinfo.physical_size, m.below_wide)
            * vec2<f32>(textureDimensions(t_below));
    }
    let bed = textureLoad(t_below, vec2<i32>(on_below), 0).a;
    let down = p.z - m.level - bed;
    let falls = length(vec2<f32>(dpdx(down), dpdy(down)))
        / max(length(vec4<f32>(dpdx(p.xy), dpdy(p.xy))), 1e-6);
    if (m.wash.x > 0.0 && above) {
        // where the sea beyond the results meets rock: it runs up and drains off
        if (m.has_below > 0.5 && bed > -2.9e4 && down > -0.5) {
            let slow = value_noise(p.xy / 19.0);
            let run = 0.5 + 0.5 * sin(m.wash.y + 9.0 * slow + 2.0 * down);
            let reach = m.wash.x * (0.10 + 1.3 * value_noise(p.xy / 7.3 + 3.1) * (0.4 + 0.8 * run));
            // (not on a bank that is as shallow far out)
            washed = 0.55 * (1.0 - smoothstep(0.15 * reach, reach, down))
                * (1.0 - smoothstep(4.0, 9.0, down / max(falls, 0.01)));
        }
    }
    if (m.weather.y > 0.0 && above) {
        // a storm: streaks of foam along the wind and short crests that break, drawn
        let along = dot(p.xy, m.wind);
        let across = m.wind.x * p.y - m.wind.y * p.x;
        let bends = 5.0 * (value_noise(vec2<f32>(along / 60.0, across / 45.0)) - 0.5);
        let lanes = value_noise(vec2<f32>((across + bends) / 5.5, along / 120.0 + 7.0));
        let lanes2 = value_noise(vec2<f32>((across + 1.7 * bends) / 2.1, along / 46.0 + 3.0));
        let streaks = smoothstep(0.62, 0.95, 0.62 * lanes + 0.38 * lanes2);
        let way = vec2<f32>(along, across + bends);
        let caps = max(whitecaps(way, m.weather.z, 1.0, 0.30),
            whitecaps(way * 1.31 + 400.0, m.weather.z * 1.2, 2.0, 0.34));
        washed = max(washed, m.weather.y * max(0.38 * streaks, caps)
            * smoothstep(0.4, 2.0, down));
    }
    if ((m.foam_amount > 0.0 || washed > 0.0) && above) {
        let at = (p.xy - m.foam_box.xy) / m.foam_box.zw;
        var inside = all(at >= vec2<f32>(0.0)) && all(at <= vec2<f32>(1.0));
        var lies = textureSampleLevel(t_foam, s_foam, at, 0.0);
        if (!inside && m.foam_out > 0.0) {
            // past the domain's side: as on its other side, torn and soon gone, no straight end
            let back = clamp(at, vec2<f32>(0.0), vec2<f32>(1.0));
            let off = length((at - back) * m.foam_box.zw);
            lies = textureSampleLevel(t_foam, s_foam, 2.0 * back - at, 0.0);
            let torn = m.foam_out * (0.35 + 1.1 * value_noise(p.xy * 2.2 / m.foam_out));
            lies *= 1.0 - smoothstep(0.0, torn, off);
            inside = off < torn;
        }
        thick = select(0.0, lies.r, inside && m.foam_amount > 0.0) * (1.0 - 0.85 * bare);
        strong = select(0.0, lies.a, inside && m.roller <= 0.0);
        if (m.caps_amount > 0.0) {
            // whitecaps: the tile twice, turned a little and shifted, in turn by patches, so
            // that it is not seen to repeat; more of them on the crests of the long waves
            let c1 = p.xy / m.caps_tile;
            let c2 = mat2x2<f32>(0.976, 0.216, -0.216, 0.976) * c1 * 0.93 + vec2<f32>(0.37, 0.61);
            let wide = f32(textureDimensions(t_caps).x);
            let blur = clamp(log2(max(foot * wide / m.caps_tile, 1.0)), 0.0, log2(wide));
            let one_ = textureSampleLevel(t_caps, s_ripples, c1, blur).r;
            let two_ = textureSampleLevel(t_caps, s_ripples, c2, blur).r;
            let turns = smoothstep(0.42, 0.58, value_noise(p.xy / m.caps_tile * 3.1 + 7.7));
            let up = clamp((p.z - m.level) / m.wave_height + 0.5, 0.0, 1.4);
            let gusts = 0.55 + 0.9 * value_noise(p.xy / m.caps_tile * 1.7 + 3.3);
            let caps = mix(one_, two_, turns) * m.caps_amount * gusts * mix(0.55, 1.25, up);
            small_caps = smoothstep(0.6, 1.2, caps / max(thick * m.foam_amount, 0.01));
            thick = max(thick, caps / max(m.foam_amount, 0.01));
        }
        let size = f32(textureDimensions(t_pattern).x);
        let fine = clamp(log2(max(foot * size / m.foam_tile, 1.0)), 0.0, log2(size));
        let coarse = clamp(log2(max(foot * 0.23 * size / m.foam_tile, 1.0)), 0.0, log2(size));
        // the pattern drifts with the water: two of it, each carried for a period and then
        // taken anew while the other one shows, not everywhere at the same time
        let place = p.xy / m.foam_tile;
        // (slowly from place to place: where it changes the pattern runs faster or slower)
        let phase = m.foam_drift.x + 0.16 * (sin(0.42 * place.x + 0.27 * place.y)
            + sin(0.35 * place.y - 0.23 * place.x + 2.0) + sin(0.19 * place.x + 0.12 * place.y));
        let ways = fract(vec2<f32>(phase, phase + 0.5));
        let turns = floor(vec2<f32>(phase, phase + 0.5));
        let carried = select(vec2<f32>(0.0), lies.gb, inside) * m.foam_drift.y / m.foam_tile;
        // (each time from a little further on, or a steady stream would show a loop)
        let from_ = 0.8 * (fract(turns * 0.618) - 0.5);
        let q0 = place - (ways.x - 0.5 + from_.x) * carried;
        let q1 = place - (ways.y - 0.5 + from_.y) * carried;
        let part = abs(2.0 * ways.x - 1.0);
        let broad = foam_two(turn * q0 * 0.23, turn * q1 * 0.23, coarse, part).r;
        thick = max(thick * m.foam_amount, washed);
        if (m.has_below > 0.5 && bed > -2.9e4 && inside) {
            // the tongue that runs up a beach carries foam at its edge, the faster the more
            let shallow = clamp(0.10 * m.wave_height, 0.02, 0.22);
            let runs = smoothstep(0.25, 1.3, length(lies.gb) / sqrt(max(m.wave_height, 0.05)));
            let edge = (1.0 - smoothstep(0.15 * shallow, shallow, down))
                * (1.0 - smoothstep(2.0, 5.0, down / max(falls, 0.004)));
            thick = max(thick, min(m.foam_amount, 1.2) * 0.62 * edge * (0.35 + 0.65 * runs)
                * (0.55 + 0.9 * value_noise(p.xy / 1.9)));
        }
        thick = clamp(thick * (0.55 + 0.9 * broad), 0.0, 1.0);
        if (m.roller > 0.0) { thick = 0.95; }
        if (thick > 0.01 && m.cut > 0.5 && m.roller <= 0.0) {
            // CFD's: seen from above, from ahead and from the side, by how it stands
            let last_ = log2(size);
            var by = pow(abs(n0), vec3<f32>(4.0));
            by /= by.x + by.y + by.z;
            by *= step(vec3<f32>(0.06), by);
            by /= by.x + by.y + by.z;
            let least = foot * grazing * 1.4;
            let flat_ = clamp(log2(max(least * size / m.foam_tile, 1.0)), 0.0, last_);
            let s0 = (ways.x - 0.5 + from_.x) * carried;
            let s1 = (ways.y - 0.5 + from_.y) * carried;
            let up = p.z / m.foam_tile;
            var made = vec4<f32>(0.0);
            var tilt = vec3<f32>(0.0);
            if (by.z > 0.0) {
                let one = cut_foam(q0, q1, part, mix(flat_, fine, 0.6), last_, thick);
                made += by.z * one;
                tilt += by.z * vec3<f32>(one.zw, 0.0);
            }
            if (by.x > 0.0) {
                let w = vec2<f32>(place.y + 0.31, up);
                let one = cut_foam(w - vec2<f32>(s0.y, 0.0), w - vec2<f32>(s1.y, 0.0), part,
                    mix(flat_, fine, 0.6), last_, thick);
                made += by.x * one;
                tilt += by.x * vec3<f32>(0.0, one.zw);
            }
            if (by.y > 0.0) {
                let w = vec2<f32>(place.x + 0.73, up);
                let one = cut_foam(w - vec2<f32>(s0.x, 0.0), w - vec2<f32>(s1.x, 0.0), part,
                    mix(flat_, fine, 0.6), last_, thick);
                made += by.y * one;
                tilt += by.y * vec3<f32>(one.z, 0.0, one.w);
            }
            foam = made.x * smoothstep(0.0, 0.10, thick);
            // light goes about in it before it leaves: soft, blue in its hollows
            let turned = dot(normalize(n0 - 5.0 * tilt), sun);
            let facing = clamp(0.5 + 0.55 * turned, 0.0, 1.05);
            let open_ = smoothstep(0.20, 0.72, made.y);
            foam_light = mix(0.60, 1.0, open_) * (0.40 + 0.62 * mix(0.45, 1.0, lit) * facing);
            creased = 0.9 * (1.0 - open_);
        } else if (thick > 0.01) {
            let one = foam_two(q0, q1, fine, part);
            let fresh = smoothstep(0.30, 0.75, thick);
            // (the threads of old foam need a wide patch to show in)
            let value = mix(one.g, one.r, max(fresh, 0.75 * small_caps));
            let soft = 0.13 + 0.40 * clamp((fine - 1.0) / 5.0, 0.0, 1.0);
            foam = smoothstep(1.0 - thick - soft, 1.0 - thick + soft, value)
                * smoothstep(0.02, 0.12, thick);
            // old foam is a thin film, full of holes from near: the water shows through
            let small = clamp(fine + 2.1, 0.0, log2(size));
            let holes = foam_two(q0 * 4.3, q1 * 4.3, small, part).r;
            foam *= mix(0.45 + 0.5 * holes, 1.0, fresh * fresh);
            // its relief: bubbles heaped up, lit from the side
            let e = 1.5 / size;
            let dx = foam_two(q0 + vec2<f32>(e, 0.0), q1 + vec2<f32>(e, 0.0), fine, part).r;
            let dy = foam_two(q0 + vec2<f32>(0.0, e), q1 + vec2<f32>(0.0, e), fine, part).r;
            let tilt = vec3<f32>(one.r - dx, one.r - dy, 0.0) * 2.2 * (1.0 - soft);
            let turned = dot(normalize(n0 + tilt), sun) / max(sun.z, 0.25);
            foam_light = 0.50 + 0.44 * lit * clamp(turned, 0.0, 1.35);
            // near by the bubbles themselves, and streaks down a steep front
            let nearest = clamp(fine + 3.3, 0.0, log2(size));
            let bubbles = foam_two(q0 * 9.7, q1 * 9.7, nearest, part);
            let sharp = 1.0 - smoothstep(4.0, 8.0, nearest);
            foam_light *= 1.0 + sharp * (0.34 * (bubbles.r - 0.5) - 0.10 * bubbles.g);
            if (m.roller > 0.0) {
                // the front's strength and the way it goes: where the wakes are else
                let front = textureSampleLevel(t_wake0, s_wake0, at, 0.0);
                let made = tumbling(p.xy - m.foam_box.xy, front.gb, m.roller, m.weather.z,
                    0.6 * foot);
                // it ends in round tongues, not in shreds
                let left = front.r * min(m.foam_amount, 1.0) * (0.62 + 0.76 * made.w)
                    - 0.08 - 0.42 * (1.0 - made.x);
                if (left < 0.0) { discard; }
                foam = 1.0;
                let tilt_ = normalize(n0 + vec3<f32>(-made.yz, 0.0) * 1.5);
                // light goes about in it before it leaves: bright away from the sun too, dark
                // only in the creases, where little of the sky is seen
                let facing = clamp(0.5 + 0.62 * dot(tilt_, sun), 0.0, 1.12);
                let open_ = smoothstep(0.20, 0.56, made.x);
                let specks = smoothstep(0.35, 0.80, bubbles.r);
                foam_light = mix(0.58, 1.0, open_) * (0.50 + 0.14 * clamp(tilt_.z, 0.0, 1.0)
                    + 0.46 * lit * facing) * (1.0 + sharp * 0.26 * (specks - 0.5));
                creased = 0.8 * (1.0 - open_);
            }
        }
    }

    $$ if lip is defined
    let sheet = varyings.sheet;
    let torn = thrown_noise(varyings.ride.xy, varyings.ride.zw, sheet.y, m.lip.x, m.lip.y, foot);
    // it tears towards its edge and where little is thrown
    let whole = 0.40 * sheet.w + 0.24 * torn.x + 0.20 * torn.y + 0.16 * torn.z;
    if (whole < 0.60 * smoothstep(0.40, 1.02, sheet.x) + 0.62 * (1.0 - sheet.z)) { discard; }
    // glass where it leaves the crest, white as it falls; at its root as the water it is of
    let own = smoothstep(0.02, 0.22, sheet.x);
    let old = smoothstep(0.10, 0.95, sheet.x);
    let limit = 0.78 - 0.44 * old;
    let sharp = 0.05 + 0.10 * smoothstep(0.05, 0.6, foot * 14.0 / m.lip.x);
    let white = m.lip.z * smoothstep(limit - sharp, limit + sharp,
        0.38 * torn.y + 0.30 * torn.x + 0.32 * torn.z);
    let bright = (0.52 + 0.44 * lit * clamp(dot(n0, sun) / max(sun.z, 0.25), 0.0, 1.35))
        * (0.58 + 0.60 * torn.z + 0.24 * torn.y);
    foam_light = mix(foam_light, bright, max(own, step(foam, 0.02)));
    foam = mix(foam, white, own);
    $$ endif

    // what is mirrored: the sky, and over it bodies and land
    var r = reflect(-v, n);
    if (r.z < 0.02) { r.z = 0.02 + (0.02 - r.z) * 0.3; }
    // ripples finer than those drawn spread the sky in them by some 10 degrees: no clouds
    // with sharp outlines (the picture's level 6), nor the dark below the horizon
    let small_ones = clamp(m.ripple_slope / 0.04, 0.0, 1.0) * (1.0 - 0.6 * m.still);
    r = normalize(r + vec3<f32>(0.0, 0.0, 0.10 * max(small_ones, rough)));
    var mirrored = vec3<f32>(0.0);
    let indoor = m.hall.w > 0.0;
    if (!indoor) { mirrored = sky(r, max(1.0 + 3.0 * rough, 6.0 * small_ones)); }
    if (indoor) {
        // the hall itself, its windows and lamps where they are
        let soft = 0.0016 + 0.9 * rough + 1.5 * select(m.pixel_angle, 0.0, parallel) / grazing;
        mirrored = hall_seen((p - m.hall.xyz) / m.hall.w, r, m.hall_walls, m.hall_room, soft,
            m.hall_even);
        if (m.has_mirror > 0.5) {
            // and what stands before it, where the mirrored ray meets it
            let met = hall_met(p, r, m.mirror, m.level, m.hall, m.hall_walls, m.hall_room.x,
                m.stands, m.mirror_height);
            mirrored = mix(mirrored, met.rgb, met.a);
        }
    } else if (m.has_mirror > 0.5) {
        let at = m.mirror * vec4<f32>(p.xy, m.level, 1.0);
        let uv = at.xy / at.w * vec2<f32>(0.5, -0.5) + 0.5;
        // the ripples throw the picture about by as much as what stands there is high
        let tilt = (n.xy - n0.xy * 0.4) * min(2.0 * m.mirror_height * per_metre, 0.25);
        // the camera's own right and up on the water
        let right = u_stdinfo.cam_transform_inv[0].xy;
        let ahead = -normalize(v.xy + vec2<f32>(1e-6, 0.0));
        let shift = vec2<f32>(dot(tilt, right), 1.8 * dot(tilt, ahead));
        let spread = 0.004 + 0.02 * rough;
        var seen = vec4<f32>(0.0);
        for (var k = -2; k <= 2; k++) {
            let a = uv + shift + vec2<f32>(0.0, f32(k) * spread);  // (clamped by the sampler)
            seen += 0.2 * textureSampleLevel(t_mirror, s_mirror, a, 0.0);
        }
        // thrown far, what the picture shows there is another place's: the sky instead
        seen *= 1.0 - smoothstep(0.02, 0.08, length(shift));
        if (m.lamps > 0.0) {
            // lamps draw long streaks: a slope towards or away from the eye mirrors what
            // stands higher or lower, by twice its angle
            var bright = vec3<f32>(0.0);
            let slant = clamp(dot(n.xy - n0.xy, ahead) * 2.0 * m.mirror_view, -0.3, 0.3);
            let across = clamp(dot(n.xy - n0.xy, right) * 0.25 * m.mirror_view, -0.02, 0.02);
            for (var k = -3; k <= 3; k++) {
                let a = uv + vec2<f32>(across, slant + f32(k) * (0.006 + 0.03 * rough));
                let c = textureSampleLevel(t_mirror, s_mirror, a, 0.0).rgb;
                bright = max(bright, c * (1.0 - 0.2 * abs(f32(k))));
            }
            let much = max(bright.r, max(bright.g, bright.b));
            seen += vec4<f32>(bright * smoothstep(0.12, 0.7, much) * 1.6 * m.lamps, 0.0);
        }
        mirrored = mirrored * (1.0 - seen.a) + seen.rgb;
    }

    // the water's own colour: dark and blue, green where the crests let light through
    let crest = clamp(0.5 + (p.z - m.level) / m.wave_height, 0.0, 1.3);
    let flat_v = normalize(vec2<f32>(-v.x, -v.y) + vec2<f32>(1e-6, 0.0));
    let flat_s = normalize(sun.xy + vec2<f32>(1e-6, 0.0));
    let behind = pow(max(dot(flat_v, flat_s), 0.0), 2.0) * (1.0 - abs(v.z));
    let light = 0.35 + 0.65 * lit;
    // seen from above there is little sky in the water and the waves show by the light in
    // it: a slope turned to the sun takes in more of it than one turned away
    let relief_seen = m.relief * (1.0 - 0.6 * m.still);
    let slope_seen = relief_seen * n0.xy + 1.3 * (n.xy - n0.xy) * (1.0 - rough);
    let relief = clamp(1.0 + side * dot(slope_seen, flat_s), 0.38, 2.2);
    var body = m.deep.rgb * (0.45 + 0.30 * lit) * mix(1.0, relief, 0.75)
        + m.scatter.rgb * relief
        * ((0.04 + 0.50 * crest * crest) * (0.45 + 0.55 * behind) * light + 0.03);

    // under a high sun one looks into a harbour's water: green, not black. (The sea keeps its
    // colour whatever the sun's height: darker and bluer at noon it had lost its feel.)
    let noon = smoothstep(0.45, 0.95, sun.z) * m.sun_color.g;
    body *= mix(vec3<f32>(1.0), vec3<f32>(0.95, 1.50, 1.45), noon * abs(v.z) * m.still);
    body *= m.daylight.rgb;

    // a crest about to break is thin: the light behind it shines through, green
    let leans = smoothstep(0.10, 0.34, 1.0 - abs(n0.z)) * smoothstep(0.55, 1.05, crest);
    body += m.scatter.rgb * m.daylight.rgb * leans * (0.30 + 1.5 * behind) * light;

    // air beaten into it makes it pale and green
    let air = mix(vec3<f32>(0.02, 0.05, 0.05), vec3<f32>(0.03), m.still);
    let pale = m.scatter.rgb * (0.55 + 0.75 * lit) + air * m.daylight.rgb;
    let milky = select(0.6 * thick, 0.85 * smoothstep(0.0, 0.8, thick), m.cut > 0.5);
    body = mix(body, pale, milky);

    $$ if lip is defined
    // a thin sheet: more light comes through the farther it is
    let thin = smoothstep(0.05, 0.80, sheet.x);
    body = mix(body, m.scatter.rgb * m.daylight.rgb * mix(0.40, 1.15, thin)
        * (0.45 + 0.35 * lit * max(dot(n0, sun), 0.0) + 1.1 * behind * light), own);
    // from below it mirrors the front under it, not the sky
    let below = reflect(-v, n).z;
    mirrored = mix(mirrored, 0.5 * m.scatter.rgb * m.daylight.rgb,
        own * (1.0 - smoothstep(-0.15, 0.05, below)));
    $$ endif

    var line = 0.0;
    $$ if use_map
    // coloured by a variable: its colours, lit as a matt surface under a thin gloss
    $$ if use_colormap is defined
    let shown = sample_colormap(varyings.texcoord);
    $$ else
    let shown = u_material.color;
    $$ endif
    let matt = 0.52 + 0.50 * max(dot(n, sun), 0.0) * lit_near;
    // (after sunset a tint is as dark as the water it is on; at 100 % the colours are given)
    let hour = select(1.0 - 0.72 * m.lamps, 1.0, m.tint > 0.999);
    body = mix(body, srgb2physical(shown.rgb) * matt * hour, m.tint);
    // its contour lines, a pixel or so wide; none where they would run together
    let along = (varyings.texcoord - m.lines.y) * m.lines.x;
    let step_ = max(fwidth(along), 1e-6);
    let off = abs(fract(along - 0.5) - 0.5) / step_;
    line = select(0.0, 1.0 - smoothstep(0.5, 1.5, off), m.lines.x > 0.0)
        * (1.0 - smoothstep(0.22, 0.45, step_));
    $$ endif

    // what lies under it, seen through it
    if (m.has_below > 0.5 && above) {
        let size = vec2<f32>(textureDimensions(t_below));  // the picture's: the view's
        let screen = on_below / size;
        let straight = textureLoad(t_below, vec2<i32>(screen * size), 0);
        let depth0 = max(p.z - m.level - straight.a, 0.0);
        // light bends at the surface: the picture under water shifts with the ripples
        let bend = (n.xy - n0.xy) * 0.25 * min(depth0, 1.0 / m.absorb.a) * per_metre;
        let bent = clamp(screen + vec2<f32>(bend.x, -bend.y), vec2<f32>(0.0), vec2<f32>(0.999));
        var under = textureLoad(t_below, vec2<i32>(bent * size), 0);
        // not past the edge of what is there, nor onto what stands over the water
        if (p.z - m.level - under.a < 0.0 || under.a < -2.9e4 || straight.a < -2.9e4) {
            under = straight;
        }
        let down = max(p.z - m.level - under.a, 0.0);
        let inside = refract(-v, n, 0.752);
        let path = down / max(-inside.z, 0.35);
        var clear = exp(-m.absorb.rgb * (path + 0.6 * down));
        $$ if use_map
        clear *= 1.0 - m.tint;
        $$ endif
        // the item's opacity: how clear the water is (it never becomes a film in the air)
        clear = pow(clear, vec3<f32>(max(u_material.opacity, 0.05)));
        if (under.a < -2.9e4) { clear = vec3<f32>(0.0); }
        if (m.bed_box.z > 0.0) {
            // the bed of a narrow domain in the open sea ends at its sides: it goes over into
            // the deep before them, or it would be a slab in the water
            let hit = (p.xy - v.xy * down / max(v.z, 0.05) - m.bed_box.xy) / m.bed_box.zw;
            let far = min(hit, 1.0 - hit) * m.bed_box.zw;
            let reach = min(1.2 * m.wave_height, 0.35 * min(m.bed_box.z, m.bed_box.w));
            let deep = smoothstep(0.2, 1.0, down * m.absorb.a);
            clear *= mix(1.0, 0.16 * smoothstep(0.0, reach, min(far.x, far.y)), deep);
            clear *= 1.0 - 0.8 * milky;
        }
        // (the bed in the light the water is in: the view stops down for a high sun)
        let same = mix(1.0, m.sun_color.a, smoothstep(0.0, 1.5, down));
        under = vec4<f32>(under.rgb * same, under.a);
        // the ripples' net of light on a harbour's shallow bed
        let net = m.still * noon * lit * smoothstep(0.05, 0.4, down)
            * (1.0 - smoothstep(3.0, 7.0, down));
        if (net > 0.01 && !indoor) {
            let where_ = p.xy + inside.xy * path;
            let focus = ripple_focus(where_, m.ripple_tile, m.ripple_slope, clamp(down, 0.3, 2.5),
                foot);
            under = vec4<f32>(under.rgb * mix(1.0, focus, 0.85 * net), under.a);
        }
        body = body * (1.0 - clear) + under.rgb * clear;
        if (indoor) {
            // clear water: the floor where the bent ray meets it, not where the straight one does
            // (followed down through the picture of what is under water)
            let view_ = u_stdinfo.projection_transform * u_stdinfo.cam_transform;
            let down_ray = inside / max(-inside.z, 0.2);
            let whole = 1.02 * m.hall_room.w * m.hall.w + max(p.z - m.level, 0.0);
            // (where nothing stands in the water at once; else along the ray step by step)
            let ends = p.xy + down_ray.xy * whole;
            let by_things = all(max(p.xy, ends) > m.things.xy)
                && all(min(p.xy, ends) < m.things.zw);
            let on_bed = bed_met(p, down_ray, view_, screen, size, m.level, m.below_wide, whole,
                select(whole, depth0, straight.a > -2.9e4), by_things);
            let deep_ = on_bed.x;
            let found = on_bed.y > 0.5;
            let met = below_on(view_ * vec4<f32>(p + down_ray * deep_, 1.0), screen,
                m.below_wide);
            // (hidden there behind something: the floor as it is straight ahead)
            let shown_at = select(screen, met, found || straight.a < -2.9e4);
            let seen = textureSampleLevel(t_below, s_below, shown_at, 0.0).rgb;
            let way = deep_ / max(-inside.z, 0.35) / m.hall.w * max(u_material.opacity, 0.05);
            var through = exp(-vec3<f32>(WATER_ABSORB) * way);
            let glows = vec3<f32>(WATER_SCATTER)
                * vec3<f32>(1.0 - through.r, vec2<f32>(1.0 - exp(-0.20 * way)));
            var tinted = seen * through + glows;
            $$ if use_map
            tinted = mix(tinted, srgb2physical(shown.rgb) * matt, m.tint);
            $$ endif
            body = mix(tinted, pale, milky);
        }
    }

    // (a small wave's far side, seen flatly, is behind the wave before it: not all mirror)
    let seen_at = mix(nv, clamp(dot(n0, v), 0.05, 1.0), 0.55 * close);
    var fresnel = (0.03 + 0.97 * pow(1.0 - seen_at, 5.0)) * (1.0 - 0.35 * rough);
    $$ if use_map
    // softly coloured: the colours show through the mirror images too
    fresnel *= select(1.0 - 0.5 * m.tint, 1.0, m.tint > 0.999);
    $$ endif
    var color = vec3<f32>(0.0);
    if (above) {
        color = body * (1.0 - fresnel) + mirrored * fresnel;
        // the sun's glitter (GGX), broader where the ripples are finer than a pixel
        let h = normalize(v + sun);
        let nh = max(dot(n, h), 0.0);
        // (from high up a sun overhead only leaves scattered specks: spread over the waves)
        let far = noon * smoothstep(0.10, 0.60, foot);
        let alpha = 0.055 + 0.20 * rough + 0.14 * far;
        let a2 = alpha * alpha;
        let dn = nh * nh * (a2 - 1.0) + 1.0;
        let facing = 0.02 + 0.98 * pow(1.0 - max(dot(v, h), 0.0), 5.0);
        let glint = a2 / (PI * dn * dn) * facing * 0.25 / max(nv, 0.08)
            * max(dot(n, sun), 0.0) / max(sun.z, 0.1);
        var shine = lit * min(glint * 1.5, 5.0) * (1.0 - 0.45 * rough) * (1.0 - 0.6 * far);
        if (indoor) { shine = 0.0; }  // (daylight from windows, which it mirrors)
        $$ if use_map
        shine *= 1.0 - 0.7 * m.tint;  // its colours stay readable
        $$ endif
        shine *= 1.0 - foam;
        var froth = mix(vec3<f32>(0.93, 0.955, 0.97), vec3<f32>(0.60, 0.50, 0.37), m.mud);
        froth *= mix(vec3<f32>(1.0), vec3<f32>(0.88, 0.955, 0.97), creased);
        // (the white water ahead of it throws a little shadow at its foot)
        color *= 1.0 - 0.38 * smoothstep(0.02, 0.22, strong) * (1.0 - foam);
        color = mix(color, froth * m.daylight.rgb * foam_light, 0.94 * foam);
        color = mix(color, vec3<f32>(0.85) * m.daylight.rgb, 0.7 * splash * (1.0 - foam));
        color += m.sun_color.rgb * shine;
        if (m.has_below > 0.5 && bed > -2.9e4) {
            // the film at its very edge runs between the grains: no straight line
            let film = 0.035 * clamp(m.wave_height, 0.05, 1.2) * (1.0 - 0.7 * foam);
            var grain = 0.0;
            if (down < 1.7 * film) {
                let at = p.xy * 1.3;
                grain = 0.65 * value_noise(at) + 0.35 * value_noise(at * 4.7 + 3.0);
            }
            let here = smoothstep(film * (1.5 * grain - 0.25), film * (1.5 * grain + 0.15), down);
            if (here < 1.0 && falls < 0.7) {
                let size = vec2<f32>(textureDimensions(t_below));
                let seen = textureLoad(t_below,
                    vec2<i32>(on_below / size * size), 0).rgb;
                color = mix(seen, color, here);
            }
        }
        color = mix(color, vec3<f32>(0.92, 0.94, 0.95) * m.daylight.rgb, 0.8 * line);
        // bright light runs into white softly
        let soft = 1.0 - exp(-(color - 0.55) / 0.45) * 0.45;
        color = select(color, soft, color > vec3<f32>(0.55));
        // haze: far off the sea takes the colour of the sky over the horizon
        if (!parallel && !indoor) {
            let haze = 1.0 - exp(-distance / m.haze);
            let air = sky(normalize(vec3<f32>(-v.xy, 0.015)), 3.0);
            color = mix(color, air * mix(0.94, 1.0, m.still), haze);
        }
    } else {
        // from under water: the sky through Snell's window, the deep around it
        let out = refract(-v, n, 1.33);
        let passes = 1.0 - 1.77 * (1.0 - nv * nv);
        color = m.scatter.rgb * 0.8 + m.deep.rgb;
        if (passes > 0.0) { color = mix(color, sky(out, 1.0), 0.85 * (1.0 - fresnel)); }
    }

    var out_: FragmentOutput;
    out_.color = vec4<f32>(color, 1.0);
    $$ if write_pick
    out_.pick = (
        pick_pack(varyings.pick_id, 20) +
        pick_pack(varyings.pick_idx, 26) +
        pick_pack(u32(varyings.pick_coords.x * 511.0), 9) +
        pick_pack(u32(varyings.pick_coords.y * 511.0), 9)
    );
    $$ endif
    return out_;
}
"""

#: a picture taken for the water: the colours, and in alpha how much of the pixel is
#: covered (the mirror) or the height of what is seen over the still water (below)
_CAPTURE = """
    @fragment
    fn fs_main(varyings: Varyings) -> @location(0) vec4<f32> {
        let at = vec2i(varyings.position.xy);
        let color = textureLoad(colorTex, at, 0);
        if (u_effect.heights < 0.5) { return color; }
        let d = textureLoad(depthTex, at, 0);
        if (color.a <= 0.0 || d >= 1.0) { return vec4<f32>(0.0, 0.0, 0.0, -3.0e4); }
        let c = varyings.texCoord;
        let ndc = vec4<f32>(c.x * 2.0 - 1.0, 1.0 - c.y * 2.0, d, 1.0);
        let z = dot(u_effect.row_z, ndc) / dot(u_effect.row_w, ndc);
        return vec4<f32>(color.rgb, z);
    }
"""


for _name, _value in (
    ("WATER_ABSORB", basin.ABSORB),
    ("WATER_SCATTER", basin.SCATTER),
    ("BASIN_X", (0.5 * (hall.BEFORE + hall.BEHIND),)),
    ("BASIN_Y", (hall.BESIDE,)),
    ("THINGS_TOP", (hall.TALLEST,)),
):
    _FRAGMENT = _FRAGMENT.replace(_name, ", ".join(f"{v}" for v in _value))


@lru_cache(maxsize=1)
def water_classes():
    """(WaterMaterial, CapturePass), made and registered with pygfx on the first use."""
    import pygfx as gfx
    import wgpu
    from pygfx.renderers.wgpu import (
        Binding,
        EffectPass,
        GfxSampler,
        GfxTextureView,
        register_wgpu_render_function,
    )
    from pygfx.renderers.wgpu.shaders.meshshader import MeshShader

    class WaterMaterial(gfx.MeshBasicMaterial):
        """The sea: the sky, the ripples and the two pictures as textures, the rest as
        uniforms (:meth:`set`)."""

        uniform_type = dict(
            gfx.MeshBasicMaterial.uniform_type,
            mirror="4x4xf4",
            deep="4xf4",
            scatter="4xf4",
            absorb="4xf4",
            sun_direction="4xf4",
            sun_color="4xf4",  # and how much brighter its light is than the view's on the bed
            daylight="4xf4",  # the light in the water and on the foam (1: the look's own)
            level="f4",
            wave_height="f4",
            ripple_tile="f4",
            ripple_slope="f4",
            haze="f4",
            mirror_view="f4",  # the mirror picture's height over a radian of the view
            lamps="f4",  # how strongly lamps are lit: after sunset
            still="f4",  # 1: a river's water: mirror images long and clear
            mirror_height="f4",
            relief="f4",
            foam_box="4xf4",
            foam_amount="f4",
            foam_out="f4",  # how far it runs out over the sea around [m] (0: not at all)
            foam_tile="f4",
            foam_drift="2xf4",  # the pattern's phase, and how long it is carried along [s]
            caps_amount="f4",
            caps_tile="f4",
            pixel_angle="f4",
            pixel_size="f4",
            view_pixel="f4",
            wake_at0="4xf4",  # two ships under way: amidships and where she heads
            wake_at1="4xf4",
            wake_box0="4xf4",  # the maps of their waves in their frames
            wake_box1="4xf4",
            wake_gone="2xf4",  # how far they have come (0: none)
            has_mirror="f4",
            has_below="f4",
            below_wide="f4",  # its picture is so many times as wide as the view
            tint="f4",  # coloured by a variable: how much of its colour (1: all)
            lines="2xf4",  # its contour lines: how many over the colour range, the first
            weather="4xf4",  # rain, storm, the time [s]
            wind="2xf4",  # where to it blows
            mud="f4",  # how brown with it
            roller="f4",  # white water heaped on a breaking crest: the waves' height [m]
            faces="f4",  # 1: its normals point out of the water, -1: into it (CFD's)
            cut="f4",  # 1: a surface cut from a volume, which folds over
            bed_box="4xf4",  # a domain in the open sea: its corner and size (size 0: none)
            wind_waves="4xf4",  # their height [m], tile [m], the tile's level a mesh shows
            parts="f4",  # each triangle in so many a side, curved
            form="f4",  # 1: overturning crests change the water's surface
            lip="4xf4",  # a sheet of water they throw: the waves' height, a period, its foam
            shelter_box="4xf4",  # the map of where they get to (size 0: everywhere)
            hall="4xf4",  # of a wave basin: its middle, the still water, its unit (else 0)
            hall_walls="4xf4",  # lagoonviz.render.basin.WGSL
            hall_room="4xf4",
            hall_even="f4",  # how far its light is spread
            things="4xf4",  # the box (x, y, x, y) of what is in its water
            stands="4xf4",  # and that of what stands over it, the bed's land too
            wash="2xf4",  # white where it meets rock: down to this depth [m], its phase
            **open_sky.UNIFORMS,
        )

        def __init__(self, sky, ripples, mirror, below, foam, pattern, caps, wind=None, **kwargs):
            super().__init__(side="both", **kwargs)
            self._store.sky = sky
            self._store.ripples = ripples
            self._store.mirror_picture = mirror
            self._store.below_picture = below
            self._store.foam = foam
            self._store.pattern = pattern
            self._store.wake0 = self._store.wake1 = foam
            self._store.caps = caps
            self._store.wind = self._store.shelter = foam if wind is None else wind
            self._store.form = foam
            self._store.parts = 1
            self.uniform_buffer.data["parts"] = 1.0
            self.uniform_buffer.data["form"] = 0.0
            self.uniform_buffer.data["lip"] = 0.0
            self.uniform_buffer.data["wind_waves"] = 0.0
            self.uniform_buffer.data["shelter_box"] = 0.0
            open_sky.nothing(self)
            self.uniform_buffer.data["wash"] = 0.0
            self.uniform_buffer.data["hall"] = 0.0
            self.uniform_buffer.data["below_wide"] = 1.0
            self.uniform_buffer.data["faces"] = 1.0
            self.uniform_buffer.data["foam_out"] = 0.0
            self.uniform_buffer.data["cut"] = 0.0
            self.uniform_buffer.data["bed_box"] = 0.0
            self.uniform_buffer.data["roller"] = self.uniform_buffer.data["mud"] = 0.0
            self.uniform_buffer.data["weather"] = 0.0

        @property
        def surroundings(self):
            """The cube map the water mirrors (``env_map`` of a physical material)."""
            return self._store.sky

        @surroundings.setter
        def surroundings(self, value) -> None:
            self._store.sky = value

        def pictures(self, mirror, below, foam) -> None:
            """The textures of the mirror image, of what lies under water, of the foam."""
            if self._store.foam is not foam:
                self._store.foam = foam
            if self._store.mirror_picture is not mirror:
                self._store.mirror_picture = mirror
            if self._store.below_picture is not below:
                self._store.below_picture = below

        @property
        def parts(self) -> int:
            """In how many parts a side each triangle is drawn (:mod:`lagoonviz.core.curved`)."""
            return self._store.parts

        @parts.setter
        def parts(self, value: int) -> None:
            if value != self._store.parts:
                self._store.parts = int(value)
                self.uniform_buffer.data["parts"] = float(value)
                self.uniform_buffer.update_full()

        def winds(self, wind, shelter, form) -> None:
            """The wind's waves, where they get to, and what overturning crests do."""
            for name, texture in (("wind", wind), ("shelter", shelter), ("form", form)):
                if getattr(self._store, name) is not texture:
                    setattr(self._store, name, texture)

        def wakes(self, *textures) -> None:
            """The maps of the waves of two ships."""
            for name, texture in zip(("wake0", "wake1"), textures, strict=True):
                if getattr(self._store, name) is not texture:
                    setattr(self._store, name, texture)

        def set(self, **values) -> None:
            data = self.uniform_buffer.data
            for name, value in values.items():
                data[name] = value
            self.uniform_buffer.update_full()

    @register_wgpu_render_function(gfx.Mesh, WaterMaterial)
    class WaterShader(MeshShader):
        def get_bindings(self, wobject, shared, scene):
            result = super().get_bindings(wobject, shared, scene)
            store = wobject.material._store
            bindings = []
            for name, texture, view, wrap in (
                ("sky", store.sky, "cube", "clamp-to-edge"),
                ("ripples", store.ripples, "2d", "repeat"),
                ("mirror", store.mirror_picture, "2d", "clamp-to-edge"),
                ("below", store.below_picture, "2d", "clamp-to-edge"),
                ("foam", store.foam, "2d", "clamp-to-edge"),
                ("pattern", store.pattern, "2d", "repeat"),
                ("wake0", store.wake0, "2d", "clamp-to-edge"),
                ("wake1", store.wake1, "2d", "clamp-to-edge"),
            ):
                texture = getattr(texture, "texture", texture)  # a TextureMap's own
                bindings.append(
                    Binding(
                        f"s_{name}", "sampler/filtering", GfxSampler("linear", wrap), "FRAGMENT"
                    )
                )
                bindings.append(
                    Binding(
                        f"t_{name}",
                        "texture/auto",
                        GfxTextureView(texture, view_dim=view),
                        "FRAGMENT",
                    )
                )
            # (sampled as the ripples are)
            caps = GfxTextureView(store.caps, view_dim="2d")
            bindings.append(Binding("t_caps", "texture/auto", caps, "FRAGMENT"))
            # (these move the surface itself, too)
            both = wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT
            for name, wrap in (
                ("wind", "repeat"),
                ("shelter", "clamp-to-edge"),
                ("form", "clamp-to-edge"),
            ):
                view = GfxTextureView(getattr(store, name), view_dim="2d")
                sampler = GfxSampler("linear", wrap)
                bindings.append(Binding(f"s_{name}", "sampler/filtering", sampler, both))
                bindings.append(Binding(f"t_{name}", "texture/auto", view, both))
            sheet = getattr(wobject.geometry, "sheet", None)
            if sheet is not None:  # an overturning crest
                self["lip"] = True
                for name, buffer in (("s_sheet", sheet), ("s_ride", wobject.geometry.ride)):
                    bindings.append(Binding(name, "buffer/read_only_storage", buffer, "VERTEX"))
            bindings = dict(enumerate(bindings))
            bindings.update(open_sky.bindings(wobject.material, len(bindings)))
            self.define_bindings(2, bindings)
            result[2] = bindings
            return result

        def get_render_info(self, wobject, shared):
            info = super().get_render_info(wobject, shared)
            size, instances, offset, first = info["indices"]
            each = wobject.material.parts**2
            return {**info, "indices": (each * size, instances, each * offset, first)}

        def get_code(self):
            return _VERTEX.replace("CURVED_MOST", f"{curved.MOST:.4f}") + _FRAGMENT.replace(
                "@fragment", open_sky.WGSL + basin.WGSL + "\n@fragment", 1
            )

    class CapturePass(EffectPass):
        """Puts a picture of the scene into a texture of the water's."""

        USES_DEPTH = True
        uniform_type = dict(EffectPass.uniform_type, row_z="4xf4", row_w="4xf4", heights="f4")
        wgsl = _CAPTURE

        def __init__(self):
            super().__init__()
            self.view = None

        def render(self, command_encoder, color_tex, depth_tex, target_tex):
            # into the water's own texture (half floats), not the renderer's
            super().render(command_encoder, color_tex, depth_tex, self.view)

    return WaterMaterial, CapturePass


@lru_cache(maxsize=1)
def available() -> bool:
    """This pygfx has what the water needs (else the Sea look draws smooth water, as the
    other cinematic looks do)."""
    try:
        water_classes()
        return True
    except (ImportError, AttributeError, TypeError):
        return False


def is_water_material(material) -> bool:
    return available() and isinstance(material, water_classes()[0])


class _Picture:
    """A picture of the scene for the water: a renderer without a window, and the
    texture (half floats) its colours and heights go to."""

    def __init__(self, size: tuple[int, int]) -> None:
        import pygfx as gfx
        import wgpu
        from pygfx.renderers.wgpu import GfxTextureView
        from pygfx.renderers.wgpu.engine.update import ensure_wgpu_object

        self.size = size
        usage = wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING
        # the renderer writes its result here too; the water does not use it
        target = gfx.Texture(dim=2, size=(*size, 1), format="rgba8unorm", usage=usage)
        self.texture = gfx.Texture(
            dim=2, size=(*size, 1), format="rgba16float", colorspace="physical", usage=usage
        )
        self.renderer = gfx.WgpuRenderer(
            target, pixel_ratio=1, ppaa="none", pixel_filter="nearest", enable_events=False
        )
        self.effect = water_classes()[1]()
        self.effect.view = ensure_wgpu_object(GfxTextureView(self.texture))
        self.renderer.effect_passes = (self.effect,)

    def take(self, scene, camera, level: float | None = None) -> None:
        """The scene from ``camera``; ``level``: with the heights over it in alpha."""
        data = self.effect._uniform_data
        data["heights"] = 0.0 if level is None else 1.0
        if level is not None:
            back = np.asarray(camera.world.matrix, np.float64) @ np.linalg.inv(
                np.asarray(camera.projection_matrix, np.float64)
            )
            data["row_z"] = back[2] - level * back[3]
            data["row_w"] = back[3]
        self.renderer.render(scene, camera)


class WaterView:
    """What the water of a scene shares: the ripples' texture, the two pictures and the
    settings of the frame. The scene renderer keeps one and calls :meth:`prepare`
    before every draw."""

    def __init__(self) -> None:
        import pygfx as gfx

        self.ripples = Ripples()
        self.texture = gfx.Texture(
            np.zeros((RIPPLE_TEXELS, RIPPLE_TEXELS, 4), np.float16),
            dim=2,
            colorspace="physical",
            generate_mipmaps=True,
        )
        empty = np.zeros((1, 1, 4), np.float16)
        self.no_picture = gfx.Texture(empty, dim=2, colorspace="physical")
        self.pattern = gfx.Texture(
            foam_pattern().astype(np.float16), dim=2, colorspace="physical", generate_mipmaps=True
        )
        self._wakes: dict = {}  # pattern -> its texture
        self.whitecaps: Whitecaps | None = None  # made when they are wanted
        self.caps = gfx.Texture(
            np.zeros((CAPS_TEXELS, CAPS_TEXELS, 1), np.float16),
            dim=2,
            colorspace="physical",
            generate_mipmaps=True,
        )
        self._caps_made: float | None = None
        self.foam = self.no_picture  # how much lies where (set_foam)
        self.foam_box = (0.0, 0.0, 1.0, 1.0)
        self.foam_drift = (0.0, 0.0)
        self.has_foam = False
        self.front = self.no_picture  # where it breaks right now, and which way
        self.wet = self.no_picture  # what the water made wet
        self.wet_box = (0.0, 0.0, 0.0, 0.0)
        self.waves = 0.0  # their height in the run [m]
        self.wind_waves = None  # lagoonviz.core.wind_waves.WindWaves, made when wanted
        self.wind = self.shelter = self.no_picture
        self.form = self.no_picture  # what overturning crests do to the surface
        self.formed = False
        self.shelter_box = (0.0, 0.0, 0.0, 0.0)
        self._wind_made: tuple | None = None
        self._sheltered = None
        self.wet_level = 0.0  # the still water level its heights count from
        self.below: _Picture | None = None
        self.mirror: _Picture | None = None
        self._mirror_camera, self._wide_camera = _mirror_camera(), _mirror_camera()
        self._made: tuple | None = None

    def material(self, sky, **kwargs):
        none = self.no_picture
        return water_classes()[0](
            sky, self.texture, none, none, none, self.pattern, self.caps, **kwargs
        )

    def set_foam(self, picture) -> None:
        """The white water on the surface (:class:`~lagoonviz.render.foam_layer.FoamPicture`),
        None for none."""
        import pygfx as gfx

        self._set_wet(picture)
        self._set_shelter(picture)
        if picture is not None:
            self.foam_box = (*picture.low, *picture.size)
        self.has_foam = picture is not None and bool(picture.density.any())
        if not self.has_foam:
            return
        self.foam_box = (*picture.low, *picture.size)
        self.foam_drift = (math.fmod(picture.phase, 1024.0), picture.period)
        density, flow = picture.density, picture.flow
        self._set_front(picture)
        new = self.foam is self.no_picture or self.foam.data.shape[:2] != density.shape
        texels = np.zeros((*density.shape, 4), np.float16) if new else self.foam.data
        texels[..., 0] = density
        texels[..., 1:3] = 0.0 if flow is None else flow
        texels[..., 3] = 0.0 if picture.front is None else picture.front.field[..., 0]
        if new:
            self.foam = gfx.Texture(texels, dim=2, colorspace="physical")
        else:
            self.foam.update_full()

    def _set_front(self, picture) -> None:
        """Where it breaks and the way the crests go, for the rollers' billows."""
        if picture.front is not None:
            self.set_front(picture.front.field)

    def set_front(self, field: np.ndarray) -> None:
        """(rows, columns, 3) how strongly it breaks, and the crests' speed in x and y."""
        import pygfx as gfx

        new = self.front is self.no_picture or self.front.data.shape[:2] != field.shape[:2]
        texels = np.zeros((*field.shape[:2], 4), np.float16) if new else self.front.data
        texels[..., :3] = field
        if new:
            self.front = gfx.Texture(texels, dim=2, colorspace="physical")
        else:
            self.front.update_full()

    def set_form(self, form: np.ndarray | None) -> None:
        """What overturning crests do to the surface (:class:`lagoonviz.core.lips.Lips`)."""
        import pygfx as gfx

        self.formed = form is not None
        if form is None:
            return
        new = self.form is self.no_picture or self.form.data.shape[:2] != form.shape[:2]
        texels = np.zeros((*form.shape[:2], 4), np.float16) if new else self.form.data
        texels[..., :2] = form
        if new:
            self.form = gfx.Texture(texels, dim=2, colorspace="physical")
        else:
            self.form.update_full()

    def _set_wet(self, picture) -> None:
        import pygfx as gfx

        if picture is not None:  # (the foam's size goes by it, whether shores get wet or not)
            self.waves = picture.waves
        if picture is None or picture.wet is None:
            self.wet_box = (0.0, 0.0, 0.0, 0.0)
            return
        self.wet_box, wet = (*picture.low, *picture.size), picture.wet
        new = self.wet is self.no_picture or self.wet.data.shape[:2] != wet.shape[:2]
        texels = np.zeros((*wet.shape[:2], 4), np.float16) if new else self.wet.data
        texels[..., 0] = wet[..., 0]
        # (over the still water: half floats are too coarse for heights over the sea of 1000 m)
        texels[..., 1] = np.clip(wet[..., 1] - self.wet_level, -3.0e4, 3.0e4)
        texels[..., 2] = picture.density
        texels[..., 3] = -3.0e4
        if picture.silt is not None:
            texels[..., 3] = np.clip(picture.silt - self.wet_level, -3.0e4, 3.0e4)
        if new:
            self.wet = gfx.Texture(texels, dim=2, colorspace="physical")
        else:
            self.wet.update_full()

    def wakes(self, ships: list) -> tuple[tuple, dict]:
        """(textures, uniforms) of the waves of ``ships``: up to two of (what the map was made
        for, (box, slopes) of :func:`lagoonviz.core.ship_waves.pattern`, the ship)."""
        import pygfx as gfx

        textures, values = [self.no_picture, self.no_picture], {"wake_gone": (0.0, 0.0)}
        used, gone = {}, [0.0, 0.0]
        for k, (key, (box, slopes), ship) in enumerate(ships[:2]):
            made = self._wakes.get(key)
            if made is None:
                texels = np.zeros((*slopes.shape[:2], 4), np.float16)
                texels[..., :2] = slopes
                texels[..., 2] = (slopes**2).sum(-1)
                made = gfx.Texture(texels, dim=2, colorspace="physical", generate_mipmaps=True)
            used[key] = textures[k] = made
            gone[k] = max(ship.gone, 1e-3)
            values[f"wake_at{k}"] = (*ship.at, *ship.ahead)
            values[f"wake_box{k}"] = box
        self._wakes = used
        values["wake_gone"] = tuple(gone)
        return tuple(textures), values

    def set_ripples(self, time: float, tile: float) -> None:
        """The ripples at ``time`` on a tile of ``tile`` metres."""
        key = (round(float(time), 6), float(tile))
        if key == self._made:
            return
        self._made = key
        self.texture.data[...] = self.ripples.slopes(time, tile)
        self.texture.update_full()

    def set_wind_waves(self, height: float, time: float, interval, cell: float) -> tuple:
        """The wind's waves of a significant ``height`` at a ``time``, for a surface of cells
        ``cell`` wide: the water's uniform for them (zeros: none)."""
        from lagoonviz.core.wind_waves import WindWaves, own_time

        if not height > 0:
            return (0.0, 0.0, 0.0, 0.0)
        import pygfx as gfx

        waves = self.wind_waves
        if waves is None or waves.height != height:
            waves = self.wind_waves = WindWaves(height)
            self._wind_made = None
        made = height, own_time(time, interval, height)
        if made != self._wind_made:
            self._wind_made = made
            texels = waves.at(made[1]).astype(np.float16)
            if self.wind is self.no_picture:
                self.wind = gfx.Texture(texels, dim=2, colorspace="physical", generate_mipmaps=True)
            else:
                self.wind.data[...] = texels
                self.wind.update_full()
        texel = waves.size / waves.texels
        return (height, waves.size, max(math.log2(max(1.5 * cell / texel, 1.0)), 0.0), 0.0)

    def _set_shelter(self, picture) -> None:
        import pygfx as gfx

        map_ = picture.shelter if picture is not None else None
        if map_ is self._sheltered:
            return
        self._sheltered = map_
        if map_ is None:
            self.shelter, self.shelter_box = self.no_picture, (0.0, 0.0, 0.0, 0.0)
            return
        texels = np.zeros((*map_.shape[:2], 4), np.float16)
        texels[..., :2] = np.minimum(map_, 1.0e4)
        self.shelter = gfx.Texture(texels, dim=2, colorspace="physical")
        self.shelter_box = (*picture.low, *picture.size)

    def set_whitecaps(self, time: float) -> None:
        """The whitecaps at ``time``."""
        if self._caps_made == time:
            return
        self._caps_made = time
        if self.whitecaps is None:
            self.whitecaps = Whitecaps()
        self.caps.data[..., 0] = self.whitecaps.density(time)
        self.caps.update_full()

    @staticmethod
    def _picture(kept: _Picture | None, size: tuple[int, int]) -> _Picture:
        return kept if kept is not None and kept.size == size else _Picture(size)

    def prepare(
        self,
        renderer,
        camera,
        scene,
        level: float,
        mirrors: bool,
        shows: bool,
        solids=(),
        wide: float = 1.0,
        under: float = 0.0,
        heights: bool = False,
        most: float | None = None,
    ) -> dict:
        """Take the pictures the water needs for the next draw of ``scene`` (its water,
        lines and background hidden by the caller). ``mirrors``: something stands over
        the water; ``shows``: something lies under it; ``solids``: the materials of what
        does (:mod:`lagoonviz.render.solids`); ``wide``: how much more than the view the picture of
        that shows, for water one sees far aside in, and only up to ``under`` over the level;
        ``heights``: the mirror image in full and with the heights in it; ``most``: so many
        pixels are enough for a picture as wide as the view (the window's, whose pixels are
        small). Returns the water's uniforms."""
        width, height = (max(int(v), 1) for v in renderer.physical_size)
        camera.set_view_size(*renderer.logical_size)
        projection = np.asarray(camera.projection_matrix, np.float64)
        parallel = projection[3, 2] == 0.0
        # what a pixel shows, for the ripples' detail: pictures drawn at twice their pixels
        # may have twice as much of it as those drawn at once (it would flicker there)
        drawn = min(max(2.0 / float(getattr(renderer, "pixel_scale", 2.0) or 2.0), 1.0), 2.0)
        pixel = 2.0 / (abs(projection[1, 1]) * height) * drawn
        values: dict = {
            "has_below": 0.0,
            "has_mirror": 0.0,
            "pixel_angle": pixel,
            "pixel_size": pixel,
            "view_pixel": pixel / drawn,
            "below_wide": 1.0,
        }
        fine = 1.0 if most is None else min(math.sqrt(most / (width * height)), 1.0)
        if shows:
            size, sight = (width, height), camera
            if most is not None or (wide > 1.0 and not parallel):
                more = fine * (0.5 * (1.0 + wide) if not parallel else 1.0)
                size = (max(round(more * width), 1), max(round(more * height), 1))
            if wide > 1.0 and not parallel:
                seen = projection.copy()
                seen[:2] /= wide
                top = level + under
                if camera.world.position[2] > top:  # (what stands over it would hide some)
                    seen = _cut_off(camera.world.matrix, seen, (0.0, 0.0, -1.0, top))
                self._wide_camera.place(camera.world.matrix, seen)
                sight, values["below_wide"] = self._wide_camera, wide
            self.below = self._picture(self.below, size)
            for material in solids:
                material.set(sunk=1.0)
            try:
                self.below.take(scene, sight, level)
            finally:
                for material in solids:
                    material.set(sunk=0.0)
            values["has_below"] = 1.0
        eye = float(camera.world.position[2])
        if mirrors and not parallel and eye > level:
            size = (max(width // 2, 1), max(height // 2, 1))
            if heights:
                size = (max(round(fine * width), 1), max(round(fine * height), 1))
            self.mirror = self._picture(self.mirror, size)
            world, oblique = mirror_matrices(camera.world.matrix, projection, level)
            self._mirror_camera.place(world, oblique)
            self.mirror.take(scene, self._mirror_camera, level if heights else None)
            values["has_mirror"] = 1.0
            values["mirror_view"] = 0.5 * abs(projection[1, 1])
            values["mirror"] = (oblique @ np.linalg.inv(world)).T
        return values

    @property
    def pictures(self) -> tuple:
        return (
            self.mirror.texture if self.mirror is not None else self.no_picture,
            self.below.texture if self.below is not None else self.no_picture,
            self.foam,
        )


def _mirror_camera():
    import pygfx as gfx

    class MirrorCamera(gfx.Camera):
        """A camera with a projection given to it."""

        def __init__(self) -> None:
            self._projection = np.eye(4)
            super().__init__()

        def place(self, world: np.ndarray, projection: np.ndarray) -> None:
            self.local.matrix = world
            self._projection = np.array(projection)
            self.flag_update()

        def _update_projection_matrix(self) -> np.ndarray:
            matrix = self._projection.copy()
            matrix.flags.writeable = False
            return matrix

    return MirrorCamera()


def water_colours(color: str) -> tuple[np.ndarray, np.ndarray]:
    """(deep, scatter) physical colours of water of the look's colour ``color``."""
    from lagoonviz.render.cinematic import _rgb, physical

    light = np.asarray(physical((*_rgb(color), 1.0))[:3])
    return light * DEEP_SHADE, light
