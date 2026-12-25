# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The sky of the Sea look: the light of the air by the sun's height, and clouds.

The **air** scatters the sun's light once on its way to the eye (Rayleigh on the air
itself, Mie on haze, ozone taking some of the yellow; a spherical earth), plus an even
share for the light scattered more often. So the sky is blue overhead and pale at the
horizon by day, and turns warm around a low sun. How the sky looks depends on two angles
only, so it is computed on a small table and looked up.

The **clouds** are a layer seen in perspective, a tile of noise: where they are thick
their base is darker, their edges towards the sun are bright, and they take the colour of
the sun's light at its height. How much of the sky they cover is the sky's own setting
(:data:`SKIES`), as is how much of the sun comes through.

NumPy and SciPy only; colours are sRGB values as a picture shows them (exposed as a
camera would: a low sun's sky is darker, but not by as much as in nature).

After sunset there are two more skies: **evening**, with the sun just gone where it is set
to be, its glow over the horizon there; and **night**, with the moon in the sun's place,
stars, and the glow of a town on the haze. :attr:`Sky.lamps` says how strongly lamps are lit.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class Sky:
    """A kind of sky: how much of it clouds cover, how thick they are, the haze in the
    air (1: clean) and the share of the sun's direct light that reaches the sea; after
    sunset the sun's height [radians] whatever it is set to, how bright the picture of the
    sky and its light are then, and how strongly lamps are lit (0: day)."""

    cover: float
    thick: float
    haze: float
    sun: float
    height: float | None = None
    dark: float = 1.0
    light: float = 1.0
    lamps: float = 0.0
    moon: bool = False
    #: clouds with a body (lagoonviz.render.cloudscape), where a GPU is there to make them
    heaped: bool = False
    #: how far the sun is gone (0: day, 1: only its glow is left)
    gone: float = 0.0
    #: how far the clouds are out of its glow, in the shadow of the earth
    shade: float = 0.0


#: by the names of :data:`lagoonviz.core.looks.SKIES`
SKIES = {
    "clear": Sky(cover=0.0, thick=0.0, haze=0.8, sun=1.0),
    "fair": Sky(cover=0.30, thick=0.9, haze=1.0, sun=1.0),
    "cloudy": Sky(cover=0.62, thick=1.5, haze=1.3, sun=0.75),
    "rough": Sky(cover=0.68, thick=1.6, haze=1.5, sun=1.15, heaped=True),
    "overcast": Sky(cover=1.0, thick=2.2, haze=2.0, sun=0.06),
    "hazy": Sky(cover=0.12, thick=0.5, haze=5.0, sun=0.7),
    "storm": Sky(cover=1.0, thick=2.9, haze=2.6, sun=0.03, dark=0.70, light=0.66),
    "evening": Sky(0.30, 0.55, 1.6, 0.0, height=-0.035, dark=0.70, light=2.2, lamps=0.75, gone=1.0),
    "night": Sky(0.22, 0.6, 1.4, 0.10, dark=0.042, light=0.34, lamps=1.0, moon=True),
}
#: the moon's light and that of a town on the haze and on the clouds from below, against
#: the sky's own colour at night (linear); and the colour of the sky away from the glow when
#: the sun is gone, against that of the light the air scatters once
MOONLIGHT, TOWN = np.array([0.70, 0.86, 1.18]), np.array([1.0, 0.56, 0.24])
AFTERGLOW = np.array([0.62, 0.92, 1.34])


#: the sun's heights [degrees]: under a weather's sky it is day above the first, its glow
#: alone is left at the second, night begins at the third and is there at the fourth
DUSK = (1.0, -2.5, -6.0, -13.0)


def _smooth(x: float) -> float:
    x = min(max(float(x), 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def _height_of(sun) -> float:
    """The sun's height over the horizon in degrees."""
    flat = float(np.hypot(sun[0], sun[1]))
    return float(np.degrees(np.arctan2(float(sun[2]), flat)))


def hours(name: str, sun) -> list[tuple[Sky, np.ndarray, float]]:
    """What a sky is made of with the ``sun`` as high as it is: (kind of sky, where its light
    comes from, share). One by day; with the sun going down under a weather's sky its glow
    comes, then the night with a full moon, across from the sun."""
    kind = SKIES[name]
    sun = np.asarray(sun, float) / max(float(np.linalg.norm(sun)), 1e-12)
    height = _height_of(sun)
    if kind.lamps or height >= DUSK[0]:  # (evening and night are what they are)
        return [(kind, sun, 1.0)]
    gone = _smooth((DUSK[0] - height) / (DUSK[0] - DUSK[1]))
    night = _smooth((DUSK[2] - height) / (DUSK[2] - DUSK[3]))
    evening = SKIES["evening"]
    fading = np.exp(min(height - DUSK[1], 0.0) / 9.0)
    out = []
    if night < 1:
        dusk = replace(
            kind,
            haze=kind.haze * (1.0 + 0.4 * gone),
            sun=kind.sun * (1.0 - _smooth((0.6 - height) / 1.4)),
            height=float(np.radians(max(height, -5.7))),
            dark=(1.0 + (evening.dark - 1.0) * gone) * fading,
            light=(1.0 + (evening.light - 1.0) * gone) * fading**0.5,
            shade=_smooth((-1.8 - height) / 3.2),
            lamps=0.85 * _smooth((DUSK[0] - height) / 5.0),
            gone=gone,
        )
        out.append((dusk, sun, 1.0 - night))
    if night > 0:
        dark = SKIES["night"]
        moonlit = replace(
            dark,
            dark=1.35 * dark.dark,
            light=1.35 * dark.light,
            cover=kind.cover,
            thick=kind.thick * 0.8,
            haze=dark.haze * max(kind.haze, 1.0),
            sun=dark.sun * kind.sun,
            heaped=kind.heaped,
        )
        out.append((moonlit, moon_at(sun), night))
    return out


def moon_at(sun) -> np.ndarray:
    """Where the full moon stands: across from the sun, over the horizon."""
    moon = -np.asarray(sun, float)
    moon[2] = max(moon[2], 0.14)
    return moon / np.linalg.norm(moon)


def light_from(name: str, sun) -> np.ndarray:
    """Where the light on the scene comes from: the sun, not lower than it can shine, or at
    night the moon."""
    if SKIES[name].lamps:
        return np.asarray(sun, float)
    kind, way, _ = max(hours(name, sun), key=lambda one: one[2])
    way = np.array(way, float)
    if way[2] < 0.03:
        way[2] = 0.03
    return way / np.linalg.norm(way)


def lamps(name: str, sun=(0.0, 0.0, 1.0)) -> float:
    """How strongly lamps are lit under a sky: 0 by day, 1 at night."""
    return float(sum(kind.lamps * share for kind, _, share in hours(name, sun)))


def _where(sun, kind: Sky) -> np.ndarray:
    """The unit vector towards the sun: as set, but as high as the hour says."""
    sun = np.asarray(sun, float) / max(float(np.linalg.norm(sun)), 1e-12)
    if kind.height is None:
        return sun
    flat = max(float(np.hypot(sun[0], sun[1])), 1e-9)
    c, s = np.cos(kind.height), np.sin(kind.height)
    return np.array([sun[0] / flat * c, sun[1] / flat * c, s])


# ======================================================================== the air
#: scattering of the air [1/m] at the ground for red, green and blue, and how fast it
#: thins out with height [m]; the same for haze; ozone's absorption around 25 km
RAYLEIGH, RAYLEIGH_HEIGHT = np.array([5.8e-6, 13.5e-6, 33.1e-6]), 8000.0
MIE, MIE_HEIGHT, MIE_G = 5.0e-6, 1200.0, 0.76
OZONE = np.array([0.65e-6, 1.88e-6, 0.085e-6])
EARTH, TOP = 6.371e6, 6.451e6

#: the table: heights above the horizon (finer near it) and angles from the sun's side
_HEIGHTS, _SIDES = 72, 49


def _densities(height):
    return (
        np.exp(-height / RAYLEIGH_HEIGHT),
        np.exp(-height / MIE_HEIGHT),
        np.clip(1.0 - np.abs(height - 25e3) / 15e3, 0.0, None),
    )


def _depth(start, direction, steps: int):
    """Air, haze and ozone (each as metres at full density) from points ``start`` along
    ``direction`` to the top of the atmosphere; huge where the earth is in the way."""
    b = np.einsum("...i,...i", start, direction)
    c = np.einsum("...i,...i", start, start)
    far = -b + np.sqrt(np.maximum(b * b - c + TOP**2, 0.0))
    # denser steps near the start, where the air is
    edge = np.linspace(0.0, 1.0, steps + 1) ** 2
    t, dt = 0.5 * (edge[1:] + edge[:-1]), np.diff(edge)
    points = start[..., None, :] + direction[..., None, :] * (far[..., None] * t)[..., None]
    height = np.linalg.norm(points, axis=-1) - EARTH
    total = [np.sum(d * dt, axis=-1) * far for d in _densities(np.maximum(height, 0.0))]
    blocked = (b < 0) & (c - b * b < EARTH**2)
    return [np.where(blocked, 1e9, x) for x in total]


def _through(depths, haze: float):
    """The share of red, green and blue left after such a way."""
    air, dust, ozone = (d[..., None] for d in depths)
    return np.exp(-(air * RAYLEIGH + dust * MIE * haze * 1.1 + ozone * OZONE))


def _towards(elevation, side=0.0):
    e, a = np.broadcast_arrays(np.asarray(elevation, float), np.asarray(side, float))
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)


def sunlight(elevation: float, haze: float = 1.0) -> np.ndarray:
    """What the air leaves of the sun's red, green and blue at a height [radians]."""
    eye = np.array([0.0, 0.0, EARTH + 2.0])
    # (the sun is half a degree wide and refraction lifts it: some light at 0 degrees)
    height = max(float(elevation), 0.0) + 0.012
    return _through(_depth(eye, _towards(height), 48), haze)


@lru_cache(maxsize=32)
def _air_table(elevation: float, haze: float) -> np.ndarray:
    """(_HEIGHTS, _SIDES, 3) light of the clear sky with the sun at ``elevation``."""
    up = (np.linspace(0.0, 1.0, _HEIGHTS) ** 2) * np.pi / 2
    side = np.linspace(0.0, np.pi, _SIDES)
    d = _towards(up[:, None], side[None, :])
    sun = _towards(max(elevation, -0.10))
    eye = np.array([0.0, 0.0, EARTH + 2.0])
    b = d @ eye
    far = -b + np.sqrt(b * b - eye @ eye + TOP**2)
    edge = np.linspace(0.0, 1.0, 29) ** 2
    t, dt = 0.5 * (edge[1:] + edge[:-1]), np.diff(edge)
    way = far[..., None] * t
    points = eye + d[..., None, :] * way[..., None]
    height = np.maximum(np.linalg.norm(points, axis=-1) - EARTH, 0.0)
    air, dust, ozone = _densities(height)
    step = far[..., None] * dt
    so_far = [np.cumsum(x * step, axis=-1) - 0.5 * x * step for x in (air, dust, ozone)]
    lit = _through(_depth(points, np.broadcast_to(sun, points.shape), 10), haze)
    seen = _through(so_far, haze)
    mu = d @ sun
    g = MIE_G
    rayleigh = 3 / (16 * np.pi) * (1 + mu * mu)
    mie = 3 / (8 * np.pi) * (1 - g * g) * (1 + mu * mu)
    mie = mie / ((2 + g * g) * (1 + g * g - 2 * g * mu) ** 1.5)
    once = rayleigh[..., None] * RAYLEIGH * np.sum(
        lit * seen * (air * step)[..., None], axis=2
    ) + mie[..., None] * MIE * haze * np.sum(lit * seen * (dust * step)[..., None], axis=2)
    # scattered more often: from everywhere, in the colour of what is scattered here
    often = 0.10 * np.sum(
        (RAYLEIGH * air[..., None] + MIE * haze * dust[..., None])
        * step[..., None]
        * seen
        * (0.25 + 0.75 * lit.mean(axis=2, keepdims=True)),
        axis=2,
    )
    glow = np.clip((elevation + 0.10) / 0.25, 0.0, 1.0)
    return once + often * glow * np.maximum(np.sin(max(elevation, 0.02)), 0.05) ** 0.5


def _air(d: np.ndarray, sun: np.ndarray, haze: float) -> np.ndarray:
    """The clear sky's light in directions ``d`` (n, 3) above the horizon."""
    elevation = round(float(np.arcsin(np.clip(sun[2], -1, 1))), 4)
    table = _air_table(elevation, haze)
    up = np.arcsin(np.clip(d[:, 2], 0.0, 1.0))
    flat = np.hypot(d[:, 0], d[:, 1]) * max(float(np.hypot(sun[0], sun[1])), 1e-9)
    cos = (d[:, 0] * sun[0] + d[:, 1] * sun[1]) / np.maximum(flat, 1e-9)
    side = np.arccos(np.clip(cos, -1.0, 1.0))
    i = np.sqrt(up / (np.pi / 2)) * (_HEIGHTS - 1)
    j = side / np.pi * (_SIDES - 1)
    i0 = np.minimum(i.astype(np.int32), _HEIGHTS - 2)
    j0 = np.minimum(j.astype(np.int32), _SIDES - 2)
    f, g = (i - i0)[:, None].astype(np.float32), (j - j0)[:, None].astype(np.float32)
    flat_table = table.reshape(-1, 3).astype(np.float32)
    at = i0 * _SIDES + j0
    return (flat_table[at] * (1 - g) + flat_table[at + 1] * g) * (1 - f) + (
        flat_table[at + _SIDES] * (1 - g) + flat_table[at + _SIDES + 1] * g
    ) * f


# ======================================================================== clouds
#: the clouds' tile: texels across, and how many cloud heights
CLOUD_TEXELS, CLOUD_TILE = 1024, 7.0
#: blurred copies of it for the far clouds (texels)
_BLURS = (0.0, 1.5, 5.0, 16.0)


@lru_cache(maxsize=1)
def _cloud_noise() -> tuple[np.ndarray, np.ndarray]:
    """Two tiling fields of noise, each value as often as any other in [0, 1]: heaps, and
    a broad one that gathers them in fields."""
    from scipy.fft import irfft2, next_fast_len, rfft2

    n = next_fast_len(CLOUD_TEXELS)
    rng = np.random.default_rng(12)
    k = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None, :]) * n
    k[0, 0] = 1.0

    def field(low: float, power: float, seed_noise) -> np.ndarray:
        # noise with less and less in the small sizes, nothing larger than the tile / low
        spectrum = rfft2(seed_noise, workers=-1) * k**-power * (1 - np.exp(-((k / low) ** 4)))
        made = irfft2(spectrum, s=(n, n), workers=-1)
        return (made / made.std()).astype(np.float32)

    heaps = field(7.0, 1.95, rng.standard_normal((n, n)))
    # ridges folded into the heaps: round tops, not smoke
    fine = field(18.0, 1.6, rng.standard_normal((n, n)))
    broad = field(2.0, 3.0, rng.standard_normal((n, n)))
    return _even(heaps - 0.35 * np.abs(fine) + 0.75 * broad), _even(broad)


def _even(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, axis=None)
    out = np.empty(values.size, np.float32)
    out[order] = np.linspace(0.0, 1.0, values.size, dtype=np.float32)
    return out.reshape(values.shape)


@lru_cache(maxsize=8)
def _cloud_layers(name: str, sun: tuple[float, float, float]) -> list[np.ndarray]:
    """The clouds of a sky from below, on their tile: (2, n, n) how much of the sky they
    hide, and how much of the sun's light comes through or over them; sharp to blurred."""
    from scipy.ndimage import gaussian_filter, map_coordinates

    kind = SKIES[name]
    heaps, broad = _cloud_noise()
    n = heaps.shape[0]
    start = 1.0 - kind.cover
    if kind.cover >= 1.0:  # closed: only how thick it is differs
        depth = kind.thick * (0.55 + 0.9 * heaps * (0.4 + 0.6 * broad))
        if name == "storm":  # torn, dark scud under brighter gaps
            depth = kind.thick * (0.25 + 1.25 * (0.55 * heaps + 0.45 * broad) ** 1.6)
    else:
        depth = kind.thick * np.clip((heaps - start) / 0.38, 0.0, 1.0) ** 1.25
        depth *= 0.65 + 0.7 * broad
    # the light's way through the clouds towards the sun: flatter, longer
    flat = max(float(np.hypot(sun[0], sun[1])), 1e-6)
    slant = min(flat / max(sun[2], 0.12), 3.0)
    way = np.array([sun[1], sun[0]]) / flat * slant * n / CLOUD_TILE
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    shade = np.zeros_like(depth)
    for share in (0.025, 0.06, 0.11):
        shifted = [y + way[0] * share, x + way[1] * share]
        shade += map_coordinates(depth, shifted, order=1, mode="grid-wrap") / 3
    lit = 0.55 * np.exp(-1.5 * shade) + 0.45 * np.exp(-0.8 * depth)
    hidden = 1.0 - np.exp(-5.0 * depth)
    layers = []
    for blur in _BLURS:
        if blur:
            weight = gaussian_filter(hidden, blur, mode="wrap")
            light = gaussian_filter(lit * hidden, blur, mode="wrap") / np.maximum(weight, 1e-4)
            layers.append(np.stack([weight, light]).astype(np.float32))
        else:
            layers.append(np.stack([hidden, lit]).astype(np.float32))
    return layers


#: how high the clouds are [m]
CLOUD_HEIGHT = 1100.0

#: heaped clouds as they stand: how high they rise over their bases (in heights of these),
#: the levels and the texels across the tile they are kept on, and the steps through them
HEAP, HEAP_LEVELS, HEAP_TEXELS, HEAP_STEPS = 0.42, 16, 512, 32


def _coarser(field: np.ndarray) -> np.ndarray:
    """A field on the tile (levels, n, n) at half its texels."""
    k, n = field.shape[0], field.shape[1] // 2
    return field.reshape(k, n, 2, n, 2).mean(axis=(2, 4))


@lru_cache(maxsize=3)
def _cloud_shapes(name: str) -> np.ndarray:
    """How dense the clouds of a sky are in space, over their tile (levels, n, n)."""
    from scipy.fft import irfftn, rfftn
    from scipy.ndimage import gaussian_filter, zoom

    kind, n, levels = SKIES[name], HEAP_TEXELS, HEAP_LEVELS
    heaps, broad = _cloud_noise()
    k = n / heaps.shape[0]
    heaps, broad = (zoom(f, k, order=1, mode="grid-wrap", grid_mode=True) for f in (heaps, broad))
    heaps = gaussian_filter(heaps, 3.0, mode="wrap")  # (what is smaller, the lumps have)
    # lumps upon lumps, as seamless as the tile
    f = np.sqrt(
        (np.fft.fftfreq(2 * levels)[:, None, None] * 2 * levels * 7.0) ** 2
        + (np.fft.fftfreq(n)[None, :, None] * n) ** 2
        + (np.fft.rfftfreq(n)[None, None, :] * n) ** 2
    ).astype(np.float32)
    f[0, 0, 0] = 1.0
    white = np.random.default_rng(13).standard_normal((2 * levels, n, n)).astype(np.float32)
    made = rfftn(white, workers=-1) * f**-2.45 * (1.0 - np.exp(-((f / 24.0) ** 4)))
    lumps = irfftn(made, s=white.shape, workers=-1)[:levels]
    lumps /= lumps.std()
    # flat below, heaped where the noise is high
    t = np.clip((heaps - (1.0 - kind.cover) + 0.03) / 0.34, 0.0, 1.0)
    top = t**0.75 * (0.45 + 0.55 * broad)
    z = ((np.arange(levels) + 0.5) / levels)[:, None, None]
    body = top - 0.9 * z - 0.05 + 0.17 * lumps * np.minimum(5.0 * t, 1.0) * (0.5 + 0.5 * z)
    dense = np.clip(body / 0.22, 0.0, 1.0) * np.clip(z / 0.12, 0.0, 1.0)
    return (dense * dense * (3 - 2 * dense) * min(kind.thick, 1.0)).astype(np.float32)


@lru_cache(maxsize=3)
def _cloud_volume(name: str, sun: tuple[float, float, float]) -> list[tuple]:
    """The clouds of a sky in space, over their tile: [(how dense, how much of the sun's light
    comes there, where there are any)], fine to coarse; levels from their bases up, a row and
    a column more than the tile, so it goes on."""
    from scipy.ndimage import maximum_filter

    dense = _cloud_shapes(name)
    levels, n, _ = dense.shape
    z = ((np.arange(levels) + 0.5) / levels)[:, None, None]
    # the way of the light down through them, level by level from the top
    flat = max(float(np.hypot(sun[0], sun[1])), 1e-6)
    slant = min(flat / max(sun[2], 0.12), 4.0)
    rise = HEAP / levels
    shift = np.array([sun[1], sun[0]]) / flat * slant * rise * n / CLOUD_TILE
    way = rise * np.hypot(1.0, slant)
    depth = np.zeros_like(dense)
    for i in range(levels - 2, -1, -1):
        depth[i] = _moved(depth[i + 1] + way * dense[i + 1], shift)
    lit = 0.80 * np.exp(-11.0 * depth) + 0.20 * np.exp(-2.5 * depth)
    lit = (lit * (0.80 + 0.20 * z)).astype(np.float32)
    out = []
    for _ in range(5):
        near = maximum_filter(dense.max(axis=0) > 0.01, size=5, mode="wrap")
        pads = ((0, 0), (0, 1), (0, 1))
        # (light where there is no cloud does not count, but blends in at the edges)
        out.append((*(np.pad(field, pads, mode="wrap") for field in (dense, lit)), near))
        weight = _coarser(dense)
        lit = _coarser(lit * (dense + 1e-3)) / (weight + 1e-3)
        dense = weight
    return out


def _moved(field: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """A field on the tile (n, n) as it is ``shift`` texels further on."""
    i, j = (int(np.floor(v)) for v in shift)
    f, g = shift[0] - i, shift[1] - j
    a = np.roll(field, (-i, -j), (0, 1))
    b = np.roll(a, -1, 0)
    a = a * (1 - g) + np.roll(a, -1, 1) * g
    b = b * (1 - g) + np.roll(b, -1, 1) * g
    return a * (1 - f) + b * f


def _heaped(
    d: np.ndarray, sun: np.ndarray, name: str, drift: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """As :func:`_clouds`, of clouds that stand in space: seen from below, their sides in the
    light, one behind the other."""
    from scipy.ndimage import map_coordinates

    volume = _cloud_volume(name, tuple(round(float(v), 3) for v in sun))
    k = 1.0 / (d[:, 2] + 0.05)
    foot = 0.0009 * k * k * HEAP_TEXELS / CLOUD_TILE
    level = np.clip(np.round(np.log2(np.maximum(foot, 1.0))), 0, len(volume) - 1).astype(int)
    hidden, light = np.zeros(len(d), np.float32), np.zeros(len(d), np.float32)
    # each way starts a little elsewhere: no steps show
    start = 0.25 + 0.5 * np.random.default_rng(5).random(len(d), np.float32)
    step = HEAP / HEAP_STEPS
    for i, (dense, lit, near) in enumerate(volume):
        mine = np.flatnonzero(level == i)
        if not len(mine):
            continue
        n = near.shape[0]
        per = n / CLOUD_TILE
        ox, oy = 1.3 - drift[0], 4.1 - drift[1]
        kx, ky = d[mine, 0] * k[mine] * per, d[mine, 1] * k[mine] * per
        # those that meet a cloud at all
        meets = np.zeros(len(mine), bool)
        for z in np.linspace(0.0, 1.0, 9):
            x = np.floor(kx * (1 + HEAP * z) + ox * per - 0.5).astype(int) % n
            y = np.floor(ky * (1 + HEAP * z) + oy * per - 0.5).astype(int) % n
            meets |= near[y, x]
        mine, kx, ky = mine[meets], kx[meets], ky[meets]
        if not len(mine):
            continue
        passed = np.ones(len(mine), np.float32)
        seen = np.zeros(len(mine), np.float32)
        thick = np.minimum(step * k[mine], 0.25) * 30.0
        for m in range(HEAP_STEPS):
            z = (m + start[mine]) * step
            at = [
                np.clip(z / HEAP * HEAP_LEVELS - 0.5, 0, HEAP_LEVELS - 1),
                (ky * (1 + z) + oy * per - 0.5) % n,
                (kx * (1 + z) + ox * per - 0.5) % n,
            ]
            there = map_coordinates(dense, at, order=1, mode="nearest")
            some = np.flatnonzero((there > 1e-3) & (passed > 0.02))
            if not len(some):
                continue
            left = passed[some] * np.exp(-thick[some] * there[some])
            shine = map_coordinates(lit, [v[some] for v in at], order=1, mode="nearest")
            seen[some] += (passed[some] - left) * shine
            passed[some] = left
        hidden[mine] = 1.0 - passed
        light[mine] = seen / np.maximum(1.0 - passed, 1e-4)
    return hidden, light


def cloud_shadow(name: str, texels: int = 256) -> np.ndarray:
    """(n, n, 1) of the clouds' tile: how much of the sun they take from what is under them."""
    from scipy.ndimage import gaussian_filter

    hidden = _cloud_layers(name, (0.0, 0.0, 1.0))[0][0]
    n = hidden.shape[0]
    step = n / texels
    soft = gaussian_filter(hidden, 0.8 * step, mode="wrap")
    at = (np.arange(texels) * step).astype(int)
    return soft[np.ix_(at, at)][..., None].astype(np.float16)


def shadow_place(sun, drift: tuple[float, float] = (0.0, 0.0)) -> tuple[float, float, float]:
    """(x, y, share): a place on the ground, times ``share`` and moved by x and y, is where on
    the clouds' tile its way to the ``sun`` goes through them (as :func:`_clouds` has them)."""
    sun = np.asarray(sun, float) / max(float(np.linalg.norm(sun)), 1e-12)
    k = 1.0 / (max(float(sun[2]), 0.0) + 0.05)
    x, y = sun[0] * k + 1.3 - drift[0], sun[1] * k + 4.1 - drift[1]
    return x / CLOUD_TILE % 1.0, y / CLOUD_TILE % 1.0, 1.0 / (CLOUD_HEIGHT * CLOUD_TILE)


def _clouds(
    d: np.ndarray, sun: np.ndarray, name: str, drift: tuple[float, float] = (0.0, 0.0)
) -> tuple[np.ndarray, np.ndarray]:
    """(how much clouds hide, how lit they are) in directions ``d`` above the horizon, the
    clouds gone by ``drift`` (x, y; in cloud heights)."""
    if 0 < SKIES[name].cover < 1:
        return _heaped(d, sun, name, drift)
    from scipy.ndimage import map_coordinates

    layers = _cloud_layers(name, tuple(round(float(v), 3) for v in sun))
    n = layers[0].shape[1]
    k = 1.0 / (d[:, 2] + 0.05)  # a layer that bends down with the earth
    x = (d[:, 0] * k + 1.3 - drift[0]) * (n / CLOUD_TILE)
    y = (d[:, 1] * k + 4.1 - drift[1]) * (n / CLOUD_TILE)
    # as fine as the picture of the sky resolves them (a tenth of a degree)
    foot = 0.0011 * k * k * n / CLOUD_TILE
    level = np.interp(foot, np.maximum(_BLURS, 0.5), np.arange(len(_BLURS)))
    out = np.zeros((2, len(d)), np.float32)
    for i in range(len(layers)):
        share = np.clip(1.0 - np.abs(level - i), 0.0, 1.0).astype(np.float32)
        used = np.flatnonzero(share > 0)
        if len(used):
            at = [y[used], x[used]]
            for c in (0, 1):
                values = map_coordinates(layers[i][c], at, order=1, mode="grid-wrap")
                out[c, used] += share[used] * values
    return out[0], out[1]


# ======================================================================== the picture
def _srgb(linear: np.ndarray) -> np.ndarray:
    x = np.clip(linear, 0.0, None)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def exposure(sun_z: float, haze: float) -> float:
    """What a camera makes of the sky's light: brighter for a low sun, as it would open up,
    but not as far as to make evening look like noon."""
    elevation = round(float(np.arcsin(np.clip(sun_z, -1.0, 1.0))), 4)
    table = _air_table(elevation, haze)
    mean = float(table[8:, 12:].mean())
    noon = 0.016
    return 25.0 * (noon / max(mean, 1e-5)) ** 0.72


def _stars(d: np.ndarray) -> np.ndarray:
    """How bright a star is in each direction ``d`` (n, 3): mostly 0."""
    # cells of a sixth of a degree on a cube around: a few of them have one
    side = np.argmax(np.abs(d), axis=1)
    along = np.take_along_axis(d, side[:, None], 1)[:, 0]
    rest = np.array([[1, 2], [0, 2], [0, 1]])[side]
    uv = np.take_along_axis(d, rest, 1) / np.abs(along)[:, None]
    cell = np.floor((uv + 1.0) * 340.0).astype(np.int64)
    seed = cell[:, 0] * 73856093 ^ cell[:, 1] * 19349663 ^ (side * 2 + (along > 0)) * 83492791
    draw = ((seed * 2654435761) % 4294967296) / 4294967296.0
    return np.where(draw > 0.9985, ((draw - 0.9985) / 0.0015) ** 5, 0.0).astype(np.float32)


def sky_picture(
    d: np.ndarray,
    sun,
    name: str = "fair",
    light: float = 1.0,
    drift: tuple[float, float] = (0.0, 0.0),
    seed: float = 3.0,
    cover: float | None = None,
) -> np.ndarray:
    """The sky in directions ``d`` (..., 3), z >= 0 (below it: as at the horizon), as sRGB
    values; the glow around the sun ``light`` times as bright and past 1 if it is; the
    clouds gone by ``drift`` (x, y; in cloud heights)."""
    d = np.asarray(d, np.float32)
    shape = d.shape
    d = d.reshape(-1, 3)
    out = 0.0
    for kind, way, share in hours(name, sun):
        out = out + share * _picture(d, way, name, kind, light, drift, seed, cover)
    return out.reshape(shape)


def _after_sunset(kind: Sky, facing: np.ndarray, strong, around: np.ndarray):
    """How strongly the sun lights clouds, and the light of the sky on them, as they are once
    it is gone: only those above its glow catch it, then none."""
    if not kind.gone:
        return strong, around
    strong = strong * (1.0 + kind.gone * (0.06 + 0.60 * facing**5 - 1.0)) * (1.0 - kind.shade)
    around = around * (1.0 + kind.gone * (AFTERGLOW * 0.62 - 1.0))
    dull = around.mean() * np.array([0.40, 0.52, 0.78])
    return strong, around + kind.shade * (dull - around)


def _picture(
    d, sun, name: str, kind: Sky, light: float, drift, seed: float = 3.0, cover: float | None = None
) -> np.ndarray:
    """:func:`sky_picture` of one ``kind`` of sky, for directions (n, 3)."""
    sun = _where(sun, kind)
    gain = exposure(float(sun[2]), kind.haze)
    rgb = _air(d, sun, kind.haze)
    if kind.gone:  # (away from the glow: light scattered many times)
        blue = kind.gone * np.clip(d[:, 2] / 0.30, 0.0, 1.0)
        rgb = rgb * (1.0 + (AFTERGLOW - 1.0) * blue[:, None])
    direct = sunlight(float(np.arcsin(np.clip(sun[2], -1, 1))), kind.haze)
    facing = np.clip(d @ sun, 0.0, 1.0)
    heaped = None
    if kind.heaped:
        from lagoonviz.render.cloudscape import clouds

        heaped = clouds(d, sun, kind.cover if cover is None else cover, seed)
    if heaped is not None:
        around = _air_table(round(float(np.arcsin(np.clip(sun[2], -1, 1))), 4), kind.haze)
        around = around[12:].mean(axis=(0, 1))
        around = 0.5 * around + 0.5 * around.mean()
        given, through = heaped
        hidden = 1.0 - through
        strong, around = _after_sunset(kind, facing, np.full(len(d), 0.135), around)
        rgb = (
            rgb * through[:, None]
            + direct * (strong[:, None] * given[:, :1])
            + around * (0.60 * given[:, 1:])
        )
    elif kind.cover > 0:
        hidden, lit = _clouds(d, sun, name, drift)
        # lit by the sun, and by the sky all around: what is not lit takes its colour
        around = _air_table(round(float(np.arcsin(np.clip(sun[2], -1, 1))), 4), kind.haze)
        around = around[12:].mean(axis=(0, 1))
        grey = around.mean()
        around = 0.45 * around + 0.55 * grey
        ahead = 1.0 + 1.6 * facing**12  # bright edges around the sun
        strong = 0.115 * max(float(sun[2]), 0.12) ** 0.35 * (0.8 if kind.cover >= 1 else 1.0)
        strong, around = _after_sunset(kind, facing, strong, around)
        cloud = direct * (strong * lit * ahead)[:, None] + around * (0.55 + 0.75 * lit)[:, None]
        # far clouds go under in the haze at the horizon
        near = np.clip((d[:, 2] - 0.004) / 0.10, 0.0, 1.0)
        near = near * near * (3 - 2 * near)
        if kind.cover >= 1:
            near = 0.9 + 0.1 * near
        rgb += (cloud - rgb) * (hidden * near)[:, None]
    # haze and the light scattered many times take the colour out towards the horizon
    pale = np.clip(0.55 * np.exp(-d[:, 2] / 0.10) + 0.05 * (kind.haze - 1.0), 0.0, 0.8)
    pale *= np.clip(float(sun[2]) / 0.30, 0.15, 1.0)
    grey = rgb @ np.array([0.30, 0.40, 0.30], np.float32)
    white = grey[:, None] * np.array([0.93, 1.0, 1.09], np.float32)
    rgb += (white - rgb) * pale[:, None]
    gain *= kind.dark
    if kind.lamps:
        # a town's glow on the haze low over the horizon, and a little of it on the clouds
        glow = 0.020 * np.exp(-d[:, 2] / 0.055) + 0.0022 * (hidden if kind.cover else 0.0)
        rgb = rgb * (MOONLIGHT if kind.moon else 1.0)
        rgb = rgb + (kind.lamps**3 / gain * glow)[:, None] * TOWN
    if kind.moon:
        clear = (1.0 - hidden) ** 3 * np.clip(d[:, 2] / 0.25, 0.0, 1.0)
        rgb = rgb + (0.75 / gain * clear * _stars(d))[:, None]
    seen = _srgb(1.0 - np.exp(-gain * rgb))
    # the sun itself and its glow in the lens
    glow = 0.16 * facing**24 + 0.45 * facing**400
    t = np.clip((facing - 0.99985) / 0.0001, 0.0, 1.0)
    colour = _srgb(direct / direct.max())
    share = kind.sun if kind.cover < 1 else 0.0
    if kind.moon:  # (as wide as the sun, but not a fire: no glow to speak of)
        glow, share, colour = 0.10 * facing**24 + 0.25 * facing**400, 0.8, np.array([0.9, 0.97, 1])
    return seen + (light * share * (glow + 1.2 * t))[:, None] * colour


def daylight(sun_z: float, name: str = "fair") -> tuple[np.ndarray, np.ndarray]:
    """(sun, sky): the light of the sun (or the moon) and of the sky on the scene, red, green
    and blue, against that of the look's own sun (24 degrees, fair weather: 1, 1, 1)."""
    theirs = _light(0.4067, SKIES["fair"])
    direct, around = np.zeros(3), np.zeros(3)
    sun = np.array([np.sqrt(max(1.0 - sun_z * sun_z, 0.0)), 0.0, sun_z])
    parts = hours(name, sun)
    most = max(share for _, _, share in parts)
    for kind, way, share in parts:
        ours = _light(float(way[2]), kind)
        around = around + share * ours[1]
        if share == most:  # (one light at a time, none while they change over)
            direct = ours[0] * (2.0 * share - 1.0 if len(parts) > 1 else 1.0)
    return direct / theirs[0].max(), around / theirs[1].mean()


def _light(sun_z: float, kind: Sky) -> tuple[np.ndarray, np.ndarray]:
    if kind.height is not None:
        sun_z = float(np.sin(kind.height))
    elevation = round(float(np.arcsin(np.clip(sun_z, -1.0, 1.0))), 4)
    gain = exposure(sun_z, kind.haze) * kind.light
    direct = gain * kind.sun * sunlight(elevation, kind.haze)
    sky = gain * _air_table(elevation, kind.haze)[12:].mean(axis=(0, 1))
    if kind.cover:
        grey = np.full(3, sky.mean() * (1.0 + 0.5 * kind.cover))
        sky = sky * (1 - 0.8 * kind.cover) + grey * 0.8 * kind.cover
        if kind.heaped:  # dark from below between the sunlit heaps
            sky = sky * 0.62
    if kind.moon:
        direct, sky = direct.mean() * MOONLIGHT, sky * MOONLIGHT
    elif kind.gone:  # the glow where the sun went down
        glow = 0.20 * sky.mean() * np.array([1.0, 0.70, 0.52])
        direct = direct + kind.gone * (glow - direct)
        sky = sky * (1.0 + kind.gone * (AFTERGLOW - 1.0))
    return direct, sky
