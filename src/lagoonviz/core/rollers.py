# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The roller of a breaking wave, drawn on the free surface where the results break.

A run's surface has one height at a place and cells of a metre or so: a breaking crest is a
smooth hump in it. Here the triangles of its front face are refined and the water that tumbles
down it is heaped on them, blunt at its toe and leaning the way the wave goes (:func:`roller`);
the billows on it are the shader's (lagoonviz.render.water). How strongly a place breaks and
which way comes from the results (:class:`Front`); the heap is drawn, not computed. The surface
itself stays as it is under it. NumPy only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: at most so many corners in a picture
MOST = 160_000
#: the heap's height, in shares of the waves' height, and how far it leans forward in its own
HEAP, LEAN = 0.20, 1.1
#: where less breaks there is no roller
LEAST = 0.06


@dataclass
class Front:
    """Where the water breaks at a time: over a canvas' rectangle from ``low`` of ``size``,
    ``field`` (rows along y, columns, 3): how strongly (0 to 1) and the way the crest goes
    [m/s]."""

    low: tuple[float, float]
    size: tuple[float, float]
    field: np.ndarray

    def at(self, xy: np.ndarray) -> np.ndarray:
        """(n, 3) at points, 0 outside."""
        ny, nx = self.field.shape[:2]
        x = (xy[:, 0] - self.low[0]) / self.size[0] * nx - 0.5
        y = (xy[:, 1] - self.low[1]) / self.size[1] * ny - 0.5
        i, j = np.floor(x).astype(int), np.floor(y).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < nx - 1) & (j < ny - 1)
        i, j = np.where(ok, i, 0), np.where(ok, j, 0)
        s, t = (x - i)[:, None], (y - j)[:, None]
        f = self.field
        out = (1 - t) * ((1 - s) * f[j, i] + s * f[j, i + 1])
        out += t * ((1 - s) * f[j + 1, i] + s * f[j + 1, i + 1])
        return np.where(ok[:, None], out, 0.0)


def _hash(i, j, k) -> np.ndarray:
    with np.errstate(over="ignore"):
        h = i.astype(np.uint32) * np.uint32(374761393) + j.astype(np.uint32) * np.uint32(668265263)
        h = h + k.astype(np.uint32) * np.uint32(2147483647)
        h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
    return ((h ^ (h >> np.uint32(16))) & np.uint32(0xFFFF)).astype(np.float32) / 65535.0


def noise(x, y, t) -> np.ndarray:
    """Smooth noise of 0 to 1 in the plane and time."""
    x, y, t = (np.asarray(v, np.float32) for v in np.broadcast_arrays(x, y, t))
    i, j, k = (np.floor(v).astype(np.int64) for v in (x, y, t))
    a, b, c = x - i, y - j, t - k
    a, b, c = (v * v * (3 - 2 * v) for v in (a, b, c))
    out = 0.0
    for dk, wk in ((0, 1 - c), (1, c)):
        for dj, wj in ((0, 1 - b), (1, b)):
            low, high = _hash(i, j + dj, k + dk), _hash(i + 1, j + dj, k + dk)
            out = out + wk * wj * (low + a * (high - low))
    return out


def riding(xy, crest, time: float, size: float, period: float) -> np.ndarray:
    """Noise of 0 to 1, ``size`` wide, that goes along with ``crest`` (n, 2) [m/s]. Two of it,
    each carried for a ``period`` and then taken anew while the other one shows, so that a
    crest's speed, which changes a little from picture to picture, never moves it far."""
    out = 0.0
    for half in (0.0, 0.5):
        beat = time / period + half
        turn = np.floor(beat)
        share = beat - turn
        q = (xy - (share - 0.5) * period * crest) / size
        out = out + (1.0 - abs(2.0 * share - 1.0)) * noise(
            q[:, 0] + 5.3 * (turn % 512), q[:, 1] - 3.7 * (turn % 512), 17.0 * half
        )
    return out


_FINE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _split(n: int) -> tuple[np.ndarray, np.ndarray]:
    """(corners' shares of a triangle's own (m, 3), the small triangles) of n parts a side."""
    if n not in _FINE:
        ij = [(i, j) for i in range(n + 1) for j in range(n + 1 - i)]
        at = {q: k for k, q in enumerate(ij)}
        shares = np.array([(n - i - j, i, j) for i, j in ij], np.float32) / n
        small = [(at[i, j], at[i + 1, j], at[i, j + 1]) for i, j in ij if i + j < n]
        small += [(at[i + 1, j], at[i + 1, j + 1], at[i, j + 1]) for i, j in ij if i + j < n - 1]
        _FINE[n] = shares, np.array(small)
    return _FINE[n]


def period(waves: float) -> float:
    """How long the white water keeps its shape on waves so high [s]."""
    return 0.4 + 1.1 * float(np.sqrt(max(waves, 0.0)))


def roller(points, normals, triangles, front: Front, waves: float, time: float, cell: float = 0.0):
    """(points, normals, triangles) of the rollers on a surface, None where nothing breaks.
    ``waves``: their height in the run [m]; ``time``: of the run [s]; ``cell``: of its grid
    [m] (0: measured)."""
    points, normals = np.asarray(points), np.asarray(normals)
    triangles = np.asarray(triangles)
    if not waves > 0 or not (front.field[..., 0] > LEAST).any():
        return None
    middle = points[triangles, :2].mean(axis=1)
    there = front.at(np.nan_to_num(middle))[:, 0] > LEAST
    there &= np.isfinite(middle).all(axis=1) & (triangles[:, 0] != triangles[:, 1])
    if not there.any():
        return None
    # the ones beside them too: it runs out to nothing on them
    mark = np.zeros(len(points), bool)
    mark[triangles[there]] = True
    chosen = triangles[mark[triangles].any(axis=1) & (triangles[:, 0] != triangles[:, 1])]
    corners = points[chosen].astype(np.float64)  # (k, 3, 3)
    ok = np.isfinite(corners).all(axis=(1, 2))
    chosen, corners = chosen[ok], corners[ok]
    if not len(chosen):
        return None
    if not cell > 0:
        cell = float(np.median(np.linalg.norm(corners[:, 1, :2] - corners[:, 0, :2], axis=1)))
    high = HEAP * waves
    # (as fine in every picture of a run, or it would jump)
    n = int(np.clip(np.ceil(cell / (0.45 * high)), 1, 6))
    each = (n + 1) * (n + 2) // 2
    if len(chosen) * each > MOST:
        # the strongest ones
        strong = front.at(corners[:, :, :2].mean(axis=1))[:, 0]
        keep = np.argsort(-strong, kind="stable")[: MOST // each]
        chosen, corners = chosen[keep], corners[keep]
    shares, small = _split(n)
    flat = np.einsum("mc,kcd->kmd", shares, corners)
    up = np.nan_to_num(normals[chosen].astype(np.float64))
    # curved between the corners as their normals say, not flat facets
    off = np.einsum("kmcd,kcd->kmc", flat[:, :, None] - corners[:, None], up)
    curved = flat - 0.75 * np.einsum("mc,kmc,kcd->kmd", shares, off, up)
    base = curved.reshape(-1, 3)
    n0 = np.einsum("mc,kcd->kmd", shares, up).reshape(-1, 3)
    n0 /= np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), 1e-9)

    made = front.at(base[:, :2])
    speed = np.linalg.norm(made[:, 1:], axis=1)
    # (one that stands leans no way)
    way = made[:, 1:] / np.maximum(speed, 0.3 * np.sqrt(9.81 * waves))[:, None]
    swell = riding(base[:, :2], made[:, 1:], time, 0.9 * waves, period(waves))

    def thick(strength):
        """Blunt at the toe: it stands up at once, and hardly grows behind it."""
        return np.sqrt(np.clip(strength, 0.0, 1.0)) * (0.55 + 0.75 * swell)

    e = 0.25 * cell
    here = thick(made[:, 0])
    dx = thick(front.at(base[:, :2] + (e, 0.0))[:, 0]) - here
    dy = thick(front.at(base[:, :2] + (0.0, e))[:, 0]) - here
    out = base.copy()
    out[:, 2] += high * here
    out[:, :2] += way * (LEAN * high * here**2)[:, None]
    slope = np.column_stack([-high * dx / e, -high * dy / e, np.zeros(len(out))])
    slope[:, :2] = np.clip(slope[:, :2], -1.6, 1.6)
    tilted = n0 + slope
    tilted /= np.maximum(np.linalg.norm(tilted, axis=1, keepdims=True), 1e-9)
    index = (small[None] + (len(shares) * np.arange(len(chosen)))[:, None, None]).reshape(-1, 3)
    # (nothing where nothing breaks)
    index = index[(made[:, 0][index] > 0.3 * LEAST).any(axis=1)]
    if not len(index):
        return None
    return out.astype(np.float32), tilted.astype(np.float32), index.astype(np.uint32)
