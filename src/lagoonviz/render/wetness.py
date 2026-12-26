# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""What the water has made wet in the Sea and Harbour looks: from the outputs of the run.

For each place it is known when water was last there and how high it stood
(:class:`Wetness`): sand where a wave ran up is dark and shines, then dries in patches;
a wall is wet up to the last high water, whose edge comes down as the wall dries. Only what
the results show gets wet; how fast things dry is drawn. A time has one picture, however it
is reached. NumPy and SciPy, no GPU; the shader is :mod:`lagoonviz.render.solids`.
"""

from __future__ import annotations

import math
from collections import OrderedDict

import numpy as np

#: how long things take to dry [s] (to 1/e) at a sea; at small scale less, as the foam's
#: life (lagoonviz.render.foam_layer.foam_life)
DRIES = 70.0
#: what has not been wet for so many of these is dry
AGO = 3.0
#: at most so many outputs are read for a time
READS = 150
#: a wall beside water is wet: the map goes on by so many of its cells
WALL = 3
#: nothing yet
NEVER = -1.0e9


class Wetness:
    """Where a run's water has been, on a :class:`~lagoonviz.render.foam_layer.Canvas`."""

    def __init__(
        self, canvas, outputs: np.ndarray, read, life: float, most: float = math.inf
    ) -> None:
        """``read(time)``: (points, which are wet) of the free surface at an output;
        ``life``: how long things take to dry [s]; ``most``: waves are no higher [m]."""
        self.canvas, self.outputs, self.read = canvas, np.asarray(outputs, float), read
        self.life, self.most = float(life), float(most)
        self._near: tuple | None = None
        self._states: OrderedDict = OrderedDict()  # output -> (last wet, how high)
        self._peaks: OrderedDict = OrderedDict()  # output -> how high ever
        #: which outputs count: all, or every so many where there are very many
        step = float(np.median(np.diff(outputs))) if len(outputs) > 1 else math.inf
        self.stride = max(int(math.ceil(AGO * self.life / max(step, 1e-9) / READS)), 1)
        self.falls: float | None = None  # how fast a wall dries from the top [m/s]
        self.height = 0.0  # of the waves [m]

    def highest(self, time: float, status=None) -> np.ndarray:
        """(rows, columns) how high the water has ever come by a time (NEVER: not there)."""
        stride = max(int(math.ceil(len(self.outputs) / READS)), 1)
        k = max(int(np.searchsorted(self.outputs, time + 1e-9)) - 1, 0) // stride
        known = max((j for j in self._peaks if j <= k), default=None)
        top = np.full(self.canvas.shape, NEVER, np.float32) if known is None else self._peaks[known]
        for j in range(0 if known is None else known + 1, k + 1):
            if status is not None and j % 8 == 0:
                status(f"high water: {j + 1} of {k + 1} outputs")
            z = self._heights(j * stride)
            if z is not None:
                top = np.fmax(top, z)
            if j == k or j % 24 == 0:
                self._peaks[j] = top
        while len(self._peaks) > 12:
            self._peaks.popitem(last=False)
        return top

    def _heights(self, k: int) -> np.ndarray | None:
        """The water's height over the canvas at output ``k``, NaN where it is dry."""
        points, wet = self.read(float(self.outputs[k]))
        if points is None:
            return None
        ok = np.isfinite(points).all(axis=1)
        if not ok.any():  # (an output that was never written)
            return None
        wet = ok if wet is None else ok & wet
        if self._near is None or self._near[0] != len(points):
            self._near = (len(points), *self._weights(points))
        _, cells, shares = self._near
        much = shares @ wet.astype(np.float32)
        z = shares @ np.where(wet, points[:, 2], 0.0)
        out = np.full(self.canvas.shape, np.nan, np.float32)
        out.flat[cells] = np.where(much > 0.5, z / np.maximum(much, 1e-9), np.nan)
        return out

    def _weights(self, points):
        """(cells near the points, how they are made of these: a sparse matrix)."""
        from scipy.sparse import csr_array
        from scipy.spatial import cKDTree

        xy = points[:, :2]
        ny, nx = self.canvas.shape
        x = self.canvas.low[0] + (np.arange(nx) + 0.5) * self.canvas.cell
        y = self.canvas.low[1] + (np.arange(ny) + 0.5) * self.canvas.cell
        at = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
        known = np.flatnonzero(np.isfinite(xy).all(axis=1))
        k = min(4, len(known))
        away, near = cKDTree(xy[known]).query(at, k=k, workers=-1)
        away, near = away.reshape(len(at), k), near.reshape(len(at), k)
        # (not past the surface's own points)
        apart = float(np.median(away[:, 0])) + self.canvas.cell
        cells = np.flatnonzero(away[:, 0] < 4.0 * apart)
        share = 1.0 / np.maximum(away[cells], 1e-6 + 0.05 * self.canvas.cell) ** 2
        share /= share.sum(axis=1, keepdims=True)
        rows = np.arange(0, k * len(cells) + 1, k)
        which = known[near[cells]].ravel()
        return cells, csr_array(
            (share.astype(np.float32).ravel(), which, rows), shape=(len(cells), len(points))
        )

    def _speed(self) -> float:
        """How fast a wall dries from its top: the waves' height until it is dry."""
        if self.falls is None:
            seen = np.unique(np.linspace(0, len(self.outputs) - 1, 6).astype(int))
            spread = [np.nanstd(z) for z in map(self._heights, seen) if z is not None and
                      np.isfinite(z).any()]  # fmt: skip
            self.height = min(4.0 * max(spread, default=0.0), self.most)
            self.falls = max(self.height, 1e-3) / (AGO * self.life)
        return self.falls

    def _state(self, k: int, status=None) -> tuple[np.ndarray, np.ndarray]:
        """(when it was last wet, how high up to there) at output ``k``, which counts."""
        t = float(self.outputs[k])
        first = int(np.searchsorted(self.outputs, t - AGO * self.life))
        chosen = [j for j in range(first, k + 1) if j % self.stride == 0]
        known = [j for j in reversed(chosen) if j in self._states]
        if known:
            last, top = self._states[known[0]]
            self._states.move_to_end(known[0])
            before = known[0]
        else:
            last = np.full(self.canvas.shape, NEVER, np.float32)
            top = np.full(self.canvas.shape, NEVER, np.float32)
            before = first
        rest = [j for j in chosen if not known or j > known[0]]
        for i, j in enumerate(rest):
            if status is not None and len(rest) > 8 and i % 8 == 0:
                status(f"wet shore: {i + 1} of {len(rest)} outputs")
            last, top = self._add(last, top, float(self.outputs[before]), j)
            before = j
            if j == rest[-1] or j % 16 == 0:
                self._states[j] = last, top
        while len(self._states) > 12:
            self._states.popitem(last=False)
        return last, top

    def _add(self, last, top, since: float, k: int):
        z, t = self._heights(k), float(self.outputs[k])
        top = top - np.float32(self._speed() * (t - since))
        if z is None:
            return last, top
        wet = np.isfinite(z)
        return np.where(wet, np.float32(t), last), np.where(wet, np.fmax(top, z), top)

    def at(self, time: float, status=None) -> np.ndarray:
        """(rows, columns, 2) at a time: how wet a place is (1: water is there or just was, 0:
        dry), and up to which height."""
        from scipy.ndimage import maximum_filter

        k = max(int(np.searchsorted(self.outputs, time + 1e-9)) - 1, 0)
        counts = k - k % self.stride
        last, top = self._state(counts, status)
        since = float(self.outputs[counts])
        if counts != k:  # and the one that is shown
            last, top = self._add(last, top, since, k)
            since = float(self.outputs[k])
        ago = np.maximum(time - last, 0.0) / self.life
        wet = np.where(ago < AGO, np.exp(-ago), 0.0)
        top = np.where(wet > 0, top - self._speed() * max(time - since, 0.0), NEVER)
        size = 2 * WALL + 1
        beside = maximum_filter(top, size=size, mode="nearest")
        near = maximum_filter(wet, size=size, mode="nearest")
        dry = wet <= 0
        wet, top = np.where(dry, near, wet), np.where(dry, beside, top)
        return np.stack([wet, np.maximum(top, -3.0e4)], -1).astype(np.float32)
