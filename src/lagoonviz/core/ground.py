# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""What the ground of the Sea and Harbour looks is made of, seen from near and from far:
tiles of rock, of heath and grass, and of a forest from above.

Each tile is a square that goes on seamlessly on all sides: how its surface slopes, how light
it is and how high (:func:`tiles`). The 3D view lays them over the land, turned and in two
sizes so that they do not show, in the colours of the place. All of it is noise, the same
every time. NumPy and SciPy only.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

#: the tiles, in this order, and how wide each is [m]
KINDS = {"rock": 11.0, "heath": 5.0, "forest": 95.0}
TEXELS = 1024
#: slopes are kept up to this (as texels between 0 and 1)
STEEPEST = {"rock": 1.6, "heath": 1.6, "forest": 2.4}


def _field(n: int, low: float, power: float, seed: int, long: float = 1.0) -> np.ndarray:
    """Seamless noise, mean 0 and deviation 1: nothing larger than the tile / ``low``, less and
    less in the small sizes (``power``); ``long`` (< 1): drawn out along y."""
    from scipy.fft import irfft2, rfft2

    k = np.hypot(np.fft.fftfreq(n)[:, None], long * np.fft.rfftfreq(n)[None, :]) * n
    k[0, 0] = 1.0
    white = np.random.default_rng(seed).standard_normal((n, n)).astype(np.float32)
    spectrum = rfft2(white, workers=-1) * k**-power * (1 - np.exp(-((k / low) ** 4)))
    made = irfft2(spectrum, s=(n, n), workers=-1)
    return ((made - made.mean()) / made.std()).astype(np.float32)


def _cells(n: int, points: np.ndarray, wx, wy, count: int):
    """(distances, which) of the ``count`` nearest of ``points`` (in the tile, 0 to 1) from
    each texel, moved about by ``wx`` and ``wy``."""
    from scipy.spatial import cKDTree

    t = (np.arange(n) + 0.5) / n
    x, y = np.meshgrid(t, t)
    at = np.column_stack([(x + wx).ravel() % 1.0, (y + wy).ravel() % 1.0])
    found, which = cKDTree(points, boxsize=1.0).query(at, k=count, workers=-1)
    return found.reshape(n, n, count), which.reshape(n, n, count)


def _even_points(count: int, seed: int) -> np.ndarray:
    """Places in the tile that keep apart: the best of some, one after the other."""
    r = np.random.default_rng(seed)
    side = int(np.ceil(np.sqrt(count)))
    i, j = np.divmod(np.arange(side * side), side)
    return (np.column_stack([i, j]) + r.uniform(0.02, 0.98, (side * side, 2))) / side


def _step(x, a: float, b: float):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _rock(n: int) -> tuple[np.ndarray, np.ndarray]:
    """(height [m], light) of rock that the ice has ground: smooth backs, bands, joints that
    run on for metres, fine cracks, grain and lichen."""
    broad, bands = _field(n, 2.0, 2.4, 1), _field(n, 3.0, 2.0, 2, 0.30)
    grain, spots = _field(n, 60.0, 0.75, 3), _field(n, 14.0, 1.15, 4)
    sway = 0.035
    f, _ = _cells(n, _even_points(20, 5), sway * _field(n, 2.0, 2.0, 6),
                  sway * _field(n, 2.0, 2.0, 7), 2)  # fmt: skip
    joints = np.exp(-((f[..., 1] - f[..., 0]) / 0.0060)) * _step(broad, -1.0, 0.3)
    f, _ = _cells(n, _even_points(200, 8), 0.012 * _field(n, 4.0, 1.8, 9),
                  0.012 * _field(n, 4.0, 1.8, 10), 2)  # fmt: skip
    cracks = np.exp(-((f[..., 1] - f[..., 0]) / 0.0030)) * _step(spots, 0.0, 1.3)
    height = 0.12 * broad + 0.035 * bands + 0.0016 * grain + 0.010 * spots
    height = height - 0.10 * joints - 0.022 * cracks
    lichen = _step(_field(n, 24.0, 0.95, 11) + 0.5 * spots, 1.05, 1.5)
    light = 0.50 + 0.05 * bands + 0.035 * grain + 0.07 * spots
    light = light * (1 - 0.62 * joints) * (1 - 0.45 * cracks) + 0.22 * lichen
    return height, light


def _heath(n: int) -> tuple[np.ndarray, np.ndarray]:
    """(height [m], light) of heather, moss and grass: cushions with blades and twigs."""
    lumps, fine = _field(n, 5.0, 1.7, 21), _field(n, 90.0, 0.35, 22)
    f, which = _cells(n, _even_points(170, 23), 0.012 * _field(n, 4.0, 2.2, 24),
                      0.012 * _field(n, 4.0, 2.2, 25), 1)  # fmt: skip
    size = 0.062
    cushions = np.sqrt(np.clip(1.0 - (f[..., 0] / size) ** 2, 0.0, 1.0))
    tone = np.random.default_rng(26).uniform(-1, 1, int(which.max()) + 1)[which[..., 0]]
    blades = 0.5 * (_field(n, 60.0, 0.6, 27, 0.22) + _field(n, 60.0, 0.6, 28, 0.22).T)
    height = 0.05 * lumps + 0.16 * cushions + 0.0028 * fine + 0.0030 * blades
    light = 0.28 + 0.27 * cushions + 0.075 * tone + 0.085 * blades + 0.045 * fine
    return height, light


def _forest(n: int) -> tuple[np.ndarray, np.ndarray]:
    """(height [m], light) of a forest of spruces, with some birches, from above."""
    r = np.random.default_rng(31)
    wide = KINDS["forest"]
    points = _even_points(620, 32)
    f, which = _cells(n, points, 0.0, 0.0, 6)
    m = len(points)
    tall, reach = r.triangular(7, 12, 19, m), r.triangular(2.0, 3.0, 4.6, m)
    round_, phase = r.random(m) < 0.18, r.uniform(0, 2 * np.pi, m)
    t = (np.arange(n) + 0.5) / n
    x, y = np.meshgrid(t, t)
    height = np.zeros((n, n), np.float32)
    light = np.full((n, n), 0.10, np.float32)
    for k in range(6):
        i = which[..., k]
        dx, dy = ((u - points[i, c] + 0.5) % 1.0 - 0.5 for u, c in ((x, 0), (y, 1)))
        turn = np.arctan2(dy, dx) + phase[i]
        # branches stand out in a star, a leaf tree is a lump
        star = np.where(round_[i], 1.0 + 0.10 * np.sin(5 * turn),
                        1.0 + 0.07 * np.sin(7 * turn) + 0.05 * np.sin(16 * turn))  # fmt: skip
        d = f[..., k] * wide / (reach[i] * star)
        up = np.where(round_[i], np.sqrt(np.clip(1 - d * d, 0, 1)) * 0.8, np.clip(1 - d, 0, 1))
        h = np.where(d < 1, tall[i] * (0.35 + 0.65 * up), 0.0)
        tone = 0.36 + 0.34 * up + 0.14 * np.sin(9.1 * phase[i]) + 0.16 * round_[i]
        over = h > height
        height, light = np.where(over, h, height), np.where(over, tone, light)
    rough = _field(n, 40.0, 0.7, 33)
    height = height + 0.16 * rough * (height > 0)
    light = light * (1.0 + 0.13 * rough)
    return height, light


@lru_cache(maxsize=2)
def tiles(n: int = TEXELS) -> np.ndarray:
    """(kinds, n, n, 4) texels, uint8: the slopes along x and y (0.5: level, the ends:
    :data:`STEEPEST`), the light (0.5: as the ground's colour) and the height (0 to 1)."""
    out = np.empty((len(KINDS), n, n, 4), np.uint8)
    for k, (kind, make) in enumerate(zip(KINDS, (_rock, _heath, _forest), strict=True)):
        height, light = make(n)
        texel = KINDS[kind] / n
        dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / (2 * texel)
        dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) / (2 * texel)
        low, high = np.quantile(height, (0.002, 0.998))
        made = [0.5 + 0.5 * d / STEEPEST[kind] for d in (dx, dy)]
        made += [light, (height - low) / max(float(high - low), 1e-9)]
        out[k] = np.clip(np.stack(made, -1) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return out
