# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""White water of rapids: standing waves and hydraulic jumps, estimated from the flow.

REEF3D flags waves that break on their way (``breaking``). A jump that stands behind a sill
or between groynes raises no flag: its surface hardly moves, and flood runs have wave
breaking switched off. Its white water shows in the surface flow all the same, where

* water runs **together** (div u < 0): the surface turns down and traps air,
* fast water **shears** past slow,
* water runs **uphill**: into the face of a standing wave,
* it is **supercritical** (Fr > 1),

and only near water about as fast as its own waves (:data:`FAST`): tides, currents and waves
on their way have none. Every measure is made with the depth's own time sqrt(h / g), so that
a flume and a river look alike.

An **estimate** for the picture, not a result: the thresholds were chosen by eye on a run of
the slalom course at Hohenlimburg (NHFLOW) next to photographs of it. NumPy only.

:func:`pattern_speed` tells from two outputs whether the shape of a surface stands or moves
on, whatever the water in it does.
"""

from __future__ import annotations

import numpy as np

G = 9.81
#: where the fastest water near has these Froude numbers, none to all of it counts
FAST = (0.55, 0.95)
#: how far "near" is, in depths
NEAR = 3.0
#: (from, most, weight) of what counts, in the depth's own time
TOGETHER, SHEAR = (0.16, 0.80, 8.0), (0.57, 0.64, 2.8)
UPHILL, SHOOTING = (0.08, 0.50, 8.0), (1.15, 1.20, 1.9)
#: water shallower than these shares of the usual depth: a film that has none
FILM = (0.06, 0.20)


def smooth(a: float, b: float, x):
    """0 up to ``a``, 1 from ``b`` on, softly between."""
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _counts(x, kind) -> np.ndarray:
    least, most, weight = kind
    return weight * np.clip(x - least, 0.0, most)


def white_water(points, triangles, velocity, depth) -> np.ndarray:
    """How white the water is (0 to 1) at each point of a free surface: its points (n, 3),
    triangles, surface velocity (n, 2 or 3) and the water depth there."""
    points = np.asarray(points, np.float64)
    n = len(points)
    out = np.zeros(n)
    t = np.asarray(triangles, np.int64).reshape(-1, 3)
    u, v = (np.asarray(velocity, np.float64)[:, k] for k in (0, 1))
    depth = np.asarray(depth, np.float64).reshape(-1)
    fine = np.isfinite(points).all(1) & np.isfinite(u) & np.isfinite(v) & (depth > 0)
    t = t[fine[t].all(axis=1)] if len(t) else t
    if not len(t):
        return out
    used = np.zeros(n, bool)
    used[t] = True
    usual = float(np.quantile(depth[used], 0.8))
    froude = np.zeros(n)
    froude[used] = np.hypot(u[used], v[used]) / np.sqrt(G * np.maximum(depth[used], 0.05 * usual))
    froude *= smooth(*FILM, depth / usual)
    if not (froude > FAST[0]).any():
        return out  # (most cases: a sea, a tide, a quiet river)
    near = smooth(*FAST, _most_near(points, froude, usual))
    t = t[(near[t] > 0).any(axis=1)]  # (the rest of a long river is not looked at)

    # the slopes on each triangle, then those round a point by their areas
    a, b, c = (points[t[:, k]] for k in range(3))
    ab, ac = b - a, c - a
    area = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    whole = np.abs(area) > 1e-14
    t, ab, ac, area = t[whole], ab[whole], ac[whole], area[whole]
    if not len(t):
        return out

    def slopes(values):
        d1, d2 = values[t[:, 1]] - values[t[:, 0]], values[t[:, 2]] - values[t[:, 0]]
        return (
            (d1 * ac[:, 1] - d2 * ab[:, 1]) / area,
            (d2 * ab[:, 0] - d1 * ac[:, 0]) / area,
        )

    weight = np.repeat(np.abs(area), 3)
    corners = t.reshape(-1)
    around = np.maximum(np.bincount(corners, weight, n), 1e-300)

    def at_points(values):
        return np.bincount(corners, np.repeat(values, 3) * weight, n) / around

    def eased(values):  # one round of the mean over the neighbours
        return at_points(values[t].mean(axis=1))

    ux, uy = slopes(u)
    vx, vy = slopes(v)
    zx, zy = slopes(points[:, 2])
    together = eased(at_points(-(ux + vy)))
    shear = eased(at_points(np.hypot(ux - vy, uy + vx)))
    speed = np.maximum(np.hypot(u, v), 1e-9)
    uphill = eased((at_points(zx) * u + at_points(zy) * v) / speed)
    own_time = np.sqrt(np.clip(depth, 0.3 * usual, 3.0 * usual) / G)
    source = (
        _counts(together * own_time, TOGETHER)
        + _counts(shear * own_time, SHEAR) * (froude > 0.3)
        + _counts(uphill, UPHILL) * smooth(0.2, 0.5, froude)
        + _counts(froude, SHOOTING)
    )
    source *= smooth(*FILM, depth / usual) * near
    out[used] = np.clip(source[used], 0.0, 1.0)
    return out


def _most_near(points, values, depth: float) -> np.ndarray:
    """The most of ``values`` within :data:`NEAR` depths of each point."""
    from scipy.ndimage import maximum_filter

    ok = np.isfinite(points[:, :2]).all(axis=1)
    low, high = points[ok, :2].min(axis=0), points[ok, :2].max(axis=0)
    cell = max(NEAR * depth / 4, float((high - low).max()) / 2048, 1e-9)
    shape = np.floor((high - low) / cell).astype(int) + 1
    ij = np.floor((np.where(ok[:, None], points[:, :2], low) - low) / cell).astype(np.int64)
    most = np.zeros(shape)
    np.maximum.at(most, (ij[:, 0], ij[:, 1]), np.where(ok, values, 0.0))
    reach = max(int(round(NEAR * depth / cell)), 1)
    disc = np.hypot(*np.mgrid[-reach : reach + 1, -reach : reach + 1]) <= reach + 0.25
    return maximum_filter(most, footprint=disc, mode="constant")[ij[:, 0], ij[:, 1]]


def pattern_speed(z0, z1, dt: float, cell: float, smoothing: float = 4.0):
    """How the shape of a surface moves from the heights ``z0`` (rows along y, columns along
    x, ``cell`` apart) to ``z1``, ``dt`` later: (how sure, its velocity in x, in y).

    Where the two are much the same, the shape has moved less than its own length, or not at
    all: what changed over the slope is its velocity, and it is sure (1). Where they are not,
    it moved further than can be told from two pictures (0). A plain surface has no shape:
    0 too."""
    from scipy.ndimage import gaussian_filter

    z0, z1 = np.asarray(z0, np.float64), np.asarray(z1, np.float64)
    wide = 0.05 * max(z0.shape)

    def soft(a, reach=smoothing):
        return gaussian_filter(a, reach, mode="nearest")

    h0, h1 = z0 - soft(z0, wide), z1 - soft(z1, wide)
    change = h1 - h0
    relief = soft(h0**2) + soft(h1**2)
    tiny = max(1e-6 * float(relief.max(initial=0.0)), 1e-18)
    share = soft(change**2) / np.maximum(relief, tiny)
    sure = (1.0 - smooth(0.12, 0.45, share)) * (relief > 10 * tiny)
    if dt <= 0:
        return np.zeros_like(sure), np.zeros_like(sure), np.zeros_like(sure)
    gy, gx = np.gradient(0.5 * (h0 + h1), cell)
    xx, yy, xy = soft(gx * gx), soft(gy * gy), soft(gx * gy)
    bx, by = -soft(change * gx) / dt, -soft(change * gy) / dt
    # least squares; along a crest nothing can be told: no motion there
    held = 0.02 * (xx + yy) + 1e-30
    xx, yy = xx + held, yy + held
    under = xx * yy - xy * xy
    return sure, (bx * yy - by * xy) / under, (by * xx - bx * xy) / under
