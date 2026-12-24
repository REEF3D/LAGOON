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

from dataclasses import dataclass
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


#: by the names of :data:`lagoonviz.core.looks.SKIES`
SKIES = {
    "clear": Sky(cover=0.0, thick=0.0, haze=0.8, sun=1.0),
    "fair": Sky(cover=0.30, thick=0.9, haze=1.0, sun=1.0),
    "cloudy": Sky(cover=0.62, thick=1.5, haze=1.3, sun=0.75),
    "rough": Sky(cover=0.68, thick=1.6, haze=1.5, sun=1.15, heaped=True),
    "overcast": Sky(cover=1.0, thick=2.2, haze=2.0, sun=0.06),
    "hazy": Sky(cover=0.12, thick=0.5, haze=5.0, sun=0.7),
    "evening": Sky(0.30, 0.55, 1.6, 0.0, height=-0.035, dark=0.70, light=2.2, lamps=0.75),
    "night": Sky(0.22, 0.6, 1.4, 0.10, dark=0.042, light=0.34, lamps=1.0, moon=True),
}
#: the moon's light and that of a town on the haze and on the clouds from below, against
#: the sky's own colour at night (linear); and the colour of the sky away from the glow when
#: the sun is gone, against that of the light the air scatters once
MOONLIGHT, TOWN = np.array([0.70, 0.86, 1.18]), np.array([1.0, 0.56, 0.24])
AFTERGLOW = np.array([0.62, 0.92, 1.34])


def lamps(name: str) -> float:
    """How strongly lamps are lit under a sky: 0 by day, 1 at night."""
    return SKIES[name].lamps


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


def _clouds(
    d: np.ndarray, sun: np.ndarray, name: str, drift: tuple[float, float] = (0.0, 0.0)
) -> tuple[np.ndarray, np.ndarray]:
    """(how much clouds hide, how lit they are) in directions ``d`` above the horizon, the
    clouds gone by ``drift`` (x, y; in cloud heights)."""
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
    kind = SKIES[name]
    sun = _where(sun, kind)
    gain = exposure(float(sun[2]), kind.haze)
    rgb = _air(d, sun, kind.haze)
    if kind.height is not None:  # (away from the glow: light scattered many times)
        rgb = rgb * (1.0 + (AFTERGLOW - 1.0) * np.clip(d[:, 2] / 0.30, 0.0, 1.0)[:, None])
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
        rgb = (
            rgb * through[:, None]
            + direct * (0.135 * given[:, :1])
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
        if kind.height is not None:  # the sun is gone: only those above its glow catch it
            strong = strong * (0.06 + 0.60 * facing**5)
            around = around * AFTERGLOW * 0.62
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
    seen = seen + (light * share * (glow + 1.2 * t))[:, None] * colour
    return seen.reshape(shape)


def daylight(sun_z: float, name: str = "fair") -> tuple[np.ndarray, np.ndarray]:
    """(sun, sky): the light of the sun and of the sky on the scene, red, green and blue,
    against that of the look's own sun (24 degrees, fair weather: 1, 1, 1)."""
    ours, theirs = _light(sun_z, name), _light(0.4067, "fair")
    return ours[0] / theirs[0].max(), ours[1] / theirs[1].mean()


def _light(sun_z: float, name: str) -> tuple[np.ndarray, np.ndarray]:
    kind = SKIES[name]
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
    elif kind.height is not None:  # the glow where the sun went down
        direct, sky = 0.20 * sky.mean() * np.array([1.0, 0.70, 0.52]), sky * AFTERGLOW
    return direct, sky
