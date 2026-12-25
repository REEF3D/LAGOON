# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Flotsam on a flood, for the Sea and Harbour looks: planks, branches, crates and barrels
that lie about, are picked up when the water comes and drift with the velocity of the run.

The things are drawn, not in the run, and do not act on the water; where they go follows
from its results. Each starts at the run's start in a place of its own and is carried from
output to output, so a time has one picture. NumPy only.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from lagoonviz.core import figures

#: how often each is met
OFTEN = {"plank": 6, "branch": 6, "log": 2, "crate": 3, "pallet": 2, "barrel": 2, "bin": 2}
#: at most so many (at 100 %), one for so much flooded ground [m2]
MOST, EACH = 260, 85.0
#: at most so many outputs of a run are used for the way
READS = 240
#: between two outputs in so many steps at least, and no further than this in one [cells]
STEPS, FAR = 4, 0.7


class Debris:
    """Where the flotsam of a run is at a time."""

    def __init__(self, outputs, water, starts, cell: float, seed: int = 21) -> None:
        """``water(time)``: gives a function of places (n, 2) for (velocity (n, 2), whether
        water is there (n)); ``starts`` (n, 2): where things lie at the first output."""
        outputs = np.asarray(outputs, float)
        stride = max(int(np.ceil(len(outputs) / READS)), 1)
        self.times = outputs[::stride]
        if self.times[-1] != outputs[-1]:
            self.times = np.append(self.times, outputs[-1])
        self.water, self.cell = water, float(cell)
        r = np.random.default_rng(seed)
        self.xy = np.asarray(starts, float).reshape(-1, 2)
        n = len(self.xy)
        names = list(OFTEN)
        often = np.array([OFTEN[k] for k in names], float)
        numbers = [list(figures.FLOTSAM).index(k) for k in names]
        self.kind = r.choice(numbers, n, p=often / often.sum())
        self.turn = r.uniform(0, 2 * np.pi, n)
        self.spin = r.normal(0.0, 0.22, n)  # so much it turns on its way [rad/m]
        self.slip = r.uniform(0.75, 1.0, n)  # (it is a little slower than the water)
        self._kept: OrderedDict = OrderedDict({0: (self.xy, self.turn)})

    def __len__(self) -> int:
        return len(self.xy)

    def _on(self, xy, turn, t0: float, t1: float, until: float):
        """From ``t0`` on to ``until``, in the water of the outputs at ``t0`` and ``t1``."""
        first, then = self.water(t0), self.water(t1)
        long = max(t1 - t0, 1e-9)
        fast = float(np.max(np.linalg.norm(first(xy)[0], axis=1), initial=0.0))
        steps = int(np.clip(np.ceil(fast * long / (FAR * self.cell)), STEPS, 60))
        dt = long / steps
        for k in range(steps):
            begin = t0 + k * dt
            part = min(until - begin, dt)
            if part <= 0:
                break
            s = k / steps
            (u0, wet0), (u1, wet1) = first(xy), then(xy)
            there = wet0 if s < 0.5 else wet1
            u = ((1 - s) * u0 + s * u1) * (there * self.slip)[:, None]
            # not onto dry land: along it
            for way in (part * u, part * u * (1, 0), part * u * (0, 1)):
                to = xy + way
                goes = there & (first(to)[1] | then(to)[1])
                if way.shape and goes.any():
                    moved = np.where(goes[:, None], to, xy)
                    turn = turn + self.spin * np.linalg.norm(moved - xy, axis=1)
                    xy, there = moved, there & ~goes
                if not there.any():
                    break
        return xy, turn

    def at(self, time: float, status=None) -> tuple[np.ndarray, np.ndarray]:
        """(places (n, 2), turns (n)) at a time."""
        k = int(np.clip(np.searchsorted(self.times, time + 1e-9) - 1, 0, len(self.times) - 1))
        known = max(j for j in self._kept if j <= k)
        xy, turn = self._kept[known]
        for j in range(known, k):
            if status is not None and k - known > 8 and j % 8 == 0:
                status(f"flotsam: {j - known + 1} of {k - known} outputs")
            xy, turn = self._on(xy, turn, self.times[j], self.times[j + 1], self.times[j + 1])
            if j + 1 == k or (j + 1) % 16 == 0:
                self._kept[j + 1] = xy, turn
        while len(self._kept) > 24:  # (the start stays)
            self._kept.pop(next(j for j in self._kept if j))
        if k + 1 < len(self.times) and time > self.times[k] + 1e-9:
            xy, turn = self._on(xy, turn, self.times[k], self.times[k + 1], time)
        return xy, turn


def starts(canvas_low, cell: float, first_wet, ever_wet, much: float, seed: int = 20):
    """Where flotsam lies at the start: mostly on ground that is flooded later, else on the
    water; maps (rows along y) of what is wet at first and of what ever is."""
    r = np.random.default_rng(seed)
    later = np.flatnonzero((ever_wet & ~first_wet).ravel())
    water = np.flatnonzero(first_wet.ravel())
    n_later = min(len(later) * cell**2 / EACH, MOST) * much
    n_water = min(len(water) * cell**2 / (12.0 * EACH), MOST / 4) * much
    chosen = []
    for places, n in ((later, n_later), (water, n_water)):
        if len(places) and n > 0:
            chosen.append(r.choice(places, min(max(int(round(n)), 1), len(places)), replace=False))
    if not chosen:
        return np.zeros((0, 2))
    where = np.concatenate(chosen)
    j, i = np.unravel_index(where, first_wet.shape)
    return np.asarray(canvas_low) + cell * (np.column_stack([i, j]) + r.random((len(i), 2)))
