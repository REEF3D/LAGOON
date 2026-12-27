# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""White water of the Sea look: how much foam lies where on the water, as a picture the
water's shader draws (:mod:`lagoonviz.render.water`). NumPy and SciPy, no GPU.

Foam comes only from what the results show:

* **breaking**: where REEF3D flags it (the free surface's ``breaking``: FNPF, NHFLOW,
  SFLOW). CFD writes no flag; there it is where its water breaks by the criterion of the
  path traced white water (:func:`lagoonviz.core.foam.potentials`);
* **rapids**: standing waves and hydraulic jumps, which no flag marks, estimated from the
  surface flow (:mod:`lagoonviz.core.rapids`; the option ``rapids`` of the look);
* **hulls and structures**: along the waterline where the water and the body pass each
  other fast enough, most at the bow, and the water a hull leaves behind it: its wake.
  Slow against what a body of its size needs to throw white water, there is none.

It is then carried along by the water's surface velocity and fades. How much there is
does not depend on how often REEF3D writes output: foam is painted (the most of what is
there and what comes), and between two outputs the breaking crests and the hulls are
followed along their way. A breaker that stands in the stream stays where it is, however
fast the water runs through it (:func:`lagoonviz.core.rapids.pattern_speed`).

With the picture goes the water's velocity: the shader lets the foam's pattern drift with it.

A time has one picture, however it is reached: time runs in **ticks** (a fraction of the
foam's life). The foam at a tick follows from the tick before, or, after a jump, from
clear water a few lives earlier, and what came since the tick lies over it.
"""

from __future__ import annotations

import copy
import itertools
import math
import os
from collections import OrderedDict
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from lagoonviz.core import debris
from lagoonviz.core.data.manager import GAP
from lagoonviz.core.looks import sea_options
from lagoonviz.core.rapids import pattern_speed, white_water
from lagoonviz.core.rollers import Front, period
from lagoonviz.render.pathtrace import WhiteWater
from lagoonviz.render.spray import Sources, Spray, fly, longest, shade, slowest, throw
from lagoonviz.render.wetness import DRIES, NEVER, Wetness

G = 9.81
#: the foam's strength and life by the free surface's "foam" setting
FOAM_AMOUNTS = {"none": 0.0, "light": 0.55, "medium": 1.0, "heavy": 1.6}
DEFAULT_FOAM = "medium"
#: cells of the picture along the domain's longer side
CELLS = 768
#: cells of the coarser grid with the water's height and velocity
FLOW_CELLS = 256
#: the foam's life [s] (to 1/e) in water of 15 m or more; less in shallow (small) water
LIFE = 4.5
LIFE_DEPTH = 15.0
#: ticks to a life, how many lives before a time it starts from clear water, and at most
#: so many outputs read for a tick
TICKS = 6.0
LIVES = 4.0
READS = 3
#: a hull of 10 m or more throws white water fully at this speed [m/s], none at a quarter
#: of it; smaller ones as models of it (Froude)
HULL_SPEED = 3.5
HULL_LENGTH = 10.0
#: what stands still in the waves (a pile, a mole's stones) throws white water at this
#: share of that speed: the water runs up it and falls back
STANDING = 0.35
#: and stones (a mole's rocks, DEM elements, a porous structure), rough and full of gaps,
#: at this one: they break the water up that a wall would let slide by
ROUGH = 0.13
#: the pictures kept for playing them again [bytes]
KEPT = 400_000_000
#: and for the water of the outputs read [bytes]: another setting of the look makes other
#: foam from the same water, which is not read and worked through once more
WATER_KEPT = 200_000_000
#: outputs whose water keeps what was worked out from it as well
AT_HAND = 8
#: outputs whose foam is kept: other spray over it does not make it again
FIELDS_KEPT = 32
ROUGH_ROLES = ("porous", "rocks", "dem")
#: how high a breaking crest and a wave at a wall throw water, in their own heights
CREST_THROW, WALL_THROW, ROUGH_THROW = 1.7, 2.5, 6.0
#: how high a standing breaker throws water over itself, in its height, and at which share
#: of the water's speed it is flung on
JUMP_THROW, JUMP_FLING = 1.3, 0.35
#: white water of rapids from this strength on throws spray
JUMP_SPRAY = 0.75
#: the foam's pattern is carried for this share of the foam's life before it is taken anew
DRIFT = 0.8
#: on CFD's surface for no longer than so many times sqrt(wave height / g): the shear in a
#: breaking wave would draw the pattern out into long hair, and into whorls that are none
CUT_DRIFT = 0.8
#: pictures that show it while it is carried: with fewer it would be another one in nearly
#: every picture; films that run that fast carry it slower, so that it shows in this many
FEWEST, SLOWED = 8.0, 60.0
#: with pictures further apart than this [s] flotsam is not drawn: metres from one to the next
STROBES = 0.3
#: water this wide [m] is no flume: its foam lives as long as in water of LIFE_DEPTH
LIFE_WIDTH = 5000.0
#: waves are no higher than this many times the water's depth (the rest is a river's slope)
HIGHEST_WAVE = 1.5
#: and by a velocity smoothed over so many cells of the flow's grid
DRIFT_CELLS = 2.0
#: outputs whose overturning crests are kept
THROWN_KEPT = 256
#: and so many of them read for a time
THROWN_READS = 24
#: outputs read to see where a run's waves are low: sheltered water
SHELTER_READS = 24
#: item kinds that stand or float in the water
BODIES = ("body", "moving", "structure", "dem")


#: how white the back of a breaking crest is, its front being 1
BACK = 0.72


@dataclass
class FoamPicture:
    """Foam on the water: ``density`` (rows along y, columns along x; 0 none, 1 white)
    over the rectangle from ``low`` (x, y) of ``size``; and the ``spray`` over it."""

    low: tuple[float, float]
    size: tuple[float, float]
    density: np.ndarray
    spray: Spray | None = None
    #: the light in the spray for a sun's direction (spray.shade): (direction, (sun, sky))
    shaded: tuple | None = None
    #: the water's velocity (rows, columns, 2) [m/s] where the density is, None: at rest
    flow: np.ndarray | None = None
    #: the time in periods, and the period [s], after which the pattern carried along by
    #: the water is taken anew
    phase: float = 0.0
    period: float = 1.0
    #: what the water has made wet: how much and up to which height (rows, columns, 2) where
    #: the density is (lagoonviz.render.wetness); None: not asked for
    wet: np.ndarray | None = None
    #: the waves' height in the run [m], for how high up a beach they come (0: not known)
    waves: float = 0.0
    #: where it breaks right now, and which way (lagoonviz.core.rollers)
    front: Front | None = None
    #: how high the water has come so far (its silt line), and ever in the run (rows, columns)
    silt: np.ndarray | None = None
    highest: np.ndarray | None = None
    #: flotsam: (places, turns, kinds)
    debris: tuple | None = None
    #: how much of the wind's waves gets to a place (0 to 1), and how deep the water is there
    #: [m] (rows, columns, 2); None: no such waves are wanted
    shelter: np.ndarray | None = None
    #: how far crests throw themselves over (lagoonviz.core.lips): the time, and (output's
    #: time, Thrown; None: nowhere) of those that count then; None: not wanted
    thrown: tuple | None = None

    @property
    def cell(self) -> float:
        return self.size[0] / self.density.shape[1]

    @property
    def bytes(self) -> int:
        size = self.density.nbytes + (self.flow.nbytes if self.flow is not None else 0)
        size += self.wet.nbytes if self.wet is not None else 0
        return size + (150 * len(self.spray) if self.spray is not None else 0)


def _smooth(a: float, b: float, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _facing(output, crest) -> np.ndarray:
    """How far the breaking points of an output are on the front of a wave (:meth:`Flow.faces`)
    whose crests go with ``crest``. All of one that stands (a hydraulic jump): it goes no way,
    however fast its water."""
    points, water = output[1]
    quick = np.linalg.norm(crest, axis=1) / np.maximum(np.linalg.norm(water, axis=1), 1e-9)
    goes = _smooth(0.10, 0.45, quick)
    return goes * output[0].faces(points, crest) + 1.0 - goes


def foam_life(depth: float | None) -> float:
    """The foam's life [s] over water ``depth`` deep (Froude: a flume's is short)."""
    if depth is None or not depth > 0:
        return LIFE
    return LIFE * float(np.clip(math.sqrt(depth / LIFE_DEPTH), 0.08, 1.3))


def hull_strength(speed, length):
    """How much white water a body ``length`` long makes at ``speed`` past the water."""
    full = HULL_SPEED * np.sqrt(np.clip(np.asarray(length, float), 1e-6, HULL_LENGTH) / HULL_LENGTH)
    return _smooth(0.25, 1.0, np.asarray(speed, float) / full)


# ======================================================================== the canvas
class Canvas:
    """The foam's grid over a domain: painting on it and carrying it along."""

    def __init__(self, low, high, finest: float) -> None:
        low, high = np.asarray(low, float)[:2], np.asarray(high, float)[:2]
        extent = np.maximum(high - low, 1e-6)
        self.cell = max(float(extent.max()) / CELLS, 0.25 * float(finest))
        n = np.maximum(np.ceil(extent / self.cell).astype(int), 4)
        self.shape = (int(n[1]), int(n[0]))  # rows along y
        self.low = low
        self.size = self.cell * n

    def empty(self) -> np.ndarray:
        return np.zeros(self.shape, np.float32)

    def cells(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(row, column, inside) of points."""
        ij = np.floor((np.asarray(xy, float)[:, :2] - self.low) / self.cell)
        ok = np.isfinite(ij).all(axis=1)
        ij = np.where(ok[:, None], ij, -1).astype(np.int64)
        ok &= (ij >= 0).all(axis=1) & (ij[:, 0] < self.shape[1]) & (ij[:, 1] < self.shape[0])
        return ij[:, 1], ij[:, 0], ok

    def paint(self, field: np.ndarray, xy, strength, radius: float) -> None:
        """Dabs of ``strength`` and ``radius`` at the points: the most of what is there
        and what comes. Only the part of the grid around them is touched."""
        from scipy.ndimage import gaussian_filter, maximum_filter

        row, column, ok = self.cells(xy)
        if not ok.any():
            return
        row, column = row[ok], column[ok]
        strength = np.broadcast_to(np.asarray(strength, np.float32), ok.shape)[ok]
        r = max(float(radius) / self.cell, 0.0)
        reach = int(math.ceil(1.6 * r)) + 2
        r0, c0 = max(row.min() - reach, 0), max(column.min() - reach, 0)
        r1 = min(row.max() + reach + 1, self.shape[0])
        c1 = min(column.max() + reach + 1, self.shape[1])
        part = np.zeros((r1 - r0, c1 - c0), np.float32)
        np.maximum.at(part, (row - r0, column - c0), strength)
        if r >= 0.75:
            disc = (
                np.hypot(
                    *np.mgrid[-int(r + 0.5) : int(r + 0.5) + 1, -int(r + 0.5) : int(r + 0.5) + 1]
                )
                <= r + 0.25
            )
            part = maximum_filter(part, footprint=disc, mode="constant")
        part = gaussian_filter(part, 0.7 + 0.25 * r, mode="nearest")
        view = field[r0:r1, c0:c1]
        np.maximum(view, part, out=view)

    def carried(self, field: np.ndarray, flow: Flow, dt: float, life: float) -> np.ndarray:
        """The foam ``dt`` later: carried along by the water, faded and a little spread."""
        from scipy.ndimage import gaussian_filter, map_coordinates

        fade = math.exp(-dt / life)
        if not field.any():
            return field.copy()
        rows, columns = np.nonzero(field > 2e-3)
        if not len(rows):
            return self.empty()
        # the part with foam, and as far as it can get
        u, v = flow.on(self)
        fastest = max(np.abs(u).max(), np.abs(v).max())
        reach = int(math.ceil(abs(dt) * fastest / self.cell)) + 3  # (dt < 0: carried back)
        r0, r1 = max(rows.min() - reach, 0), min(rows.max() + reach + 1, self.shape[0])
        c0, c1 = max(columns.min() - reach, 0), min(columns.max() + reach + 1, self.shape[1])
        rr, cc = np.mgrid[r0:r1, c0:c1].astype(np.float32)
        back = dt / self.cell
        at = [rr - back * v[r0:r1, c0:c1], cc - back * u[r0:r1, c0:c1]]
        part = map_coordinates(field, at, order=1, mode="constant", output=np.float32)
        part = gaussian_filter(part, 0.35) * fade
        out = self.empty()
        out[r0:r1, c0:c1] = part
        return out


class Flow:
    """The water's height and velocity on a coarse grid over the canvas, from a free
    surface's points in any order (holes filled from the nearest water)."""

    def __init__(self, canvas: Canvas, points: np.ndarray, velocity: np.ndarray, plan) -> None:
        self.low, self.cell, self.shape = plan.low, plan.cell, plan.shape
        ok = np.isfinite(points).all(axis=1) & np.isfinite(velocity).all(axis=1)
        where = np.where(ok, plan.where, plan.size)
        count = np.bincount(where, minlength=plan.size + 1)[:-1]
        self.fields = []
        filled = count > 0
        nearest = plan.nearest(filled)
        for values in (points[:, 2], velocity[:, 0], velocity[:, 1]):
            total = np.bincount(where, np.where(ok, values, 0.0), plan.size + 1)[:-1]
            mean = (total / np.maximum(count, 1)).reshape(self.shape)
            self.fields.append(mean[nearest].astype(np.float32) if nearest is not None else mean)
        self._on: tuple | None = None
        self._over: np.ndarray | None = None
        self._moves: tuple | None = None
        self._slope: tuple | None = None
        self._drift: tuple | None = None

    @property
    def bytes(self) -> int:
        return sum(f.nbytes for f in self.fields)

    def at_rest(self) -> Flow:
        """The same water without what was worked out from it (worked out again when needed;
        another one, as a thread may be at work with this one)."""
        if self._on is self._over is self._moves is self._slope is self._drift is None:
            return self
        rests = copy.copy(self)
        rests._on = rests._over = rests._moves = rests._slope = rests._drift = None
        return rests

    def over(self, xy: np.ndarray) -> np.ndarray:
        """How high the water stands at points over that around them (a crest's height)."""
        from scipy.ndimage import gaussian_filter, map_coordinates

        if self._over is None:
            z = np.asarray(self.fields[0], np.float32)
            self._over = z - gaussian_filter(z, 0.05 * max(self.shape), mode="nearest")
        at = ((np.asarray(xy, float)[:, :2] - self.low) / self.cell - 0.5).T[::-1]
        return np.maximum(map_coordinates(self._over, at, order=1, mode="nearest"), 0.0)

    def moves(self, other: Flow, dt: float) -> tuple:
        """How the water's shape moves on from here to ``other``, ``dt`` later
        (:func:`~lagoonviz.core.rapids.pattern_speed`; the last pair is kept)."""
        kept = self._moves
        if kept is None or kept[0] is not other or kept[1] != dt:
            made = pattern_speed(self.fields[0], other.fields[0], dt, self.cell)
            kept = self._moves = (other, dt, made)
        return kept[2]

    def faces(self, xy: np.ndarray, way: np.ndarray) -> np.ndarray:
        """How far places are on the front of a wave that goes ``way`` (n, 2): 1 where the
        surface falls ahead, 0 on its back."""
        from scipy.ndimage import gaussian_filter, map_coordinates

        if self._slope is None:
            z = gaussian_filter(np.asarray(self.fields[0], np.float32), 0.7, mode="nearest")
            self._slope = np.gradient(z, self.cell) if min(z.shape) > 1 else (0 * z, 0 * z)
        at = ((np.asarray(xy, float)[:, :2] - self.low) / self.cell - 0.5).T[::-1]
        dy, dx = (map_coordinates(f, at, order=1, mode="nearest") for f in self._slope)
        long = np.maximum(np.linalg.norm(way, axis=1), 1e-9)
        return _smooth(-0.02, 0.12, -(dx * way[:, 0] + dy * way[:, 1]) / long)

    def followed(self, other: Flow, dt: float, xy: np.ndarray, crest: np.ndarray):
        """The velocity of breaking crests at points, ``crest`` where two outputs cannot
        tell: a standing breaker has none, however fast its water. With it, how sure."""
        from scipy.ndimage import map_coordinates

        if not len(xy) or dt <= 0 or self.fields[0].shape != other.fields[0].shape:
            return crest, np.zeros(len(xy))
        at = ((np.asarray(xy, float)[:, :2] - self.low) / self.cell - 0.5).T[::-1]
        sure, x, y = (
            map_coordinates(f, at, order=1, mode="nearest") for f in self.moves(other, dt)
        )
        found = np.stack([x, y], 1)
        most = 1.5 * np.linalg.norm(crest, axis=1) + 1e-9  # (no faster than it could be)
        found *= np.minimum(1.0, most / np.maximum(np.linalg.norm(found, axis=1), 1e-9))[:, None]
        return crest + sure[:, None] * (found - crest), sure

    def sample(self, xy: np.ndarray) -> np.ndarray:
        """(n, 3): height, velocity in x and y at points."""
        from scipy.ndimage import map_coordinates

        at = ((np.asarray(xy, float)[:, :2] - self.low) / self.cell - 0.5).T[::-1]
        return np.stack(
            [map_coordinates(f, at, order=1, mode="nearest") for f in self.fields], axis=1
        )

    def above(self, points: np.ndarray) -> np.ndarray:
        """The points' height over the water. Only where it can matter for a waterline is
        the water looked up: what is over all of it, or under, is that at least."""
        from scipy.ndimage import map_coordinates

        z = np.asarray(points[:, 2], float)
        lowest, highest = float(self.fields[0].min()), float(self.fields[0].max())
        over = np.where(z > highest, z - highest, z - lowest)
        near = np.flatnonzero((z <= highest) & (z >= lowest))
        if len(near):
            at = ((points[near, :2] - self.low) / self.cell - 0.5).T[::-1]
            over[near] = z[near] - map_coordinates(self.fields[0], at, order=1, mode="nearest")
        return over

    def on(self, canvas: Canvas) -> tuple[np.ndarray, np.ndarray]:
        """The velocity in every cell of the canvas."""
        if self._on is None:
            self._on = self._spread(canvas, self.fields[1:])
        return self._on

    def _spread(self, canvas: Canvas, fields) -> tuple:
        from scipy.ndimage import map_coordinates

        y = (canvas.cell * (np.arange(canvas.shape[0]) + 0.5)) / self.cell - 0.5
        x = (canvas.cell * (np.arange(canvas.shape[1]) + 0.5)) / self.cell - 0.5
        at = np.meshgrid(y, x, indexing="ij")
        return tuple(
            map_coordinates(f, at, order=1, mode="nearest", output=np.float32) for f in fields
        )

    def drift(self, canvas: Canvas) -> tuple[np.ndarray, np.ndarray]:
        """The velocity that carries the foam's pattern: without its sharp changes, which
        would tear the pattern."""
        if self._drift is None:
            from scipy.ndimage import gaussian_filter

            smoothed = [gaussian_filter(f, DRIFT_CELLS, mode="nearest") for f in self.fields[1:]]
            self._drift = self._spread(canvas, smoothed)
        return self._drift


class _Plan:
    """Which coarse cell each point of the free surface lies in (kept while x and y of the
    points stay, as they do from output to output)."""

    def __init__(self, canvas: Canvas, points: np.ndarray, finest: float) -> None:
        self.xy = points[:, :2].copy()
        self.low = canvas.low
        self.cell = max(float(canvas.size.max()) / FLOW_CELLS, 1.2 * float(finest))
        n = np.maximum(np.ceil(canvas.size / self.cell - 1e-9).astype(int), 1)
        self.shape = (int(n[1]), int(n[0]))
        self.size = self.shape[0] * self.shape[1]
        ij = np.nan_to_num((points[:, :2] - self.low) / self.cell).astype(np.int64)
        ij = np.clip(ij, 0, n - 1)
        self.where = ij[:, 1] * self.shape[1] + ij[:, 0]
        self._nearest: tuple | None = None

    def fits(self, points: np.ndarray) -> bool:
        return len(points) == len(self.xy) and np.array_equal(
            points[:, :2], self.xy, equal_nan=True
        )

    def nearest(self, filled: np.ndarray):
        """The nearest cell with water, for every cell (None: all have)."""
        if filled.all():
            return None
        if self._nearest is None or not np.array_equal(self._nearest[0], filled):
            from scipy.ndimage import distance_transform_edt

            index = distance_transform_edt(
                ~filled.reshape(self.shape), return_distances=False, return_indices=True
            )
            self._nearest = (filled, tuple(index))
        return self._nearest[1]


# ======================================================================== bodies
def waterline(points, triangles, heights) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where a body's surface meets the water: per triangle through it the two ends as
    edges (corner a, corner b) with the share of b, (k, 2, 2) and (k, 2), and the
    triangle's index. ``heights``: the corners' height over the water."""
    t = np.asarray(triangles, np.int64).reshape(-1, 3)
    over = heights[t] > 0
    crossed = np.flatnonzero(over.any(axis=1) & ~over.all(axis=1) & np.isfinite(heights[t]).all(1))
    t, over = t[crossed], over[crossed]
    # the corner alone on its side, and the two others
    alone = np.where(over.sum(axis=1) == 1, over.argmax(axis=1), (~over).argmax(axis=1))
    k = np.arange(len(t))
    a = t[k, alone]
    ends = np.stack([np.stack([a, t[k, (alone + s) % 3]], 1) for s in (1, 2)], 1)
    ha, hb = heights[ends[..., 0]], heights[ends[..., 1]]
    return ends, ha / np.where(ha == hb, 1.0, ha - hb), crossed


def _between(values: np.ndarray, ends: np.ndarray, share: np.ndarray) -> np.ndarray:
    return values[ends[..., 0]] + share[..., None] * (values[ends[..., 1]] - values[ends[..., 0]])


@dataclass
class _Body:
    """A body at one time: its corners, and what of it is in the water."""

    points: np.ndarray
    triangles: np.ndarray


@lru_cache(maxsize=1)
def _throwers():
    """The threads that throw spray side by side."""
    from concurrent.futures import ThreadPoolExecutor

    return ThreadPoolExecutor(min(max((os.cpu_count() or 2) - 2, 1), 6), "lagoon-spray")


# ======================================================================== the layer
class FoamLayer(WhiteWater):
    """The foam on a session's free surface at any time (:meth:`picture`)."""

    lasting = 1.0  # how much longer than its life the session wants the foam to last

    def __init__(self, session) -> None:
        super().__init__(session)
        self.canvas: Canvas | None = None
        self.life = LIFE
        self.depth: float | None = None  # of the water [m]
        self.finest = 1.0
        self._plan: _Plan | None = None
        self._flows: OrderedDict = OrderedDict()  # output -> (flow, breaking dabs)
        self._ticks: OrderedDict = OrderedDict()  # tick -> the foam at it
        self._since: tuple | None = None  # (tick, last output, what came since)
        self._bodies: OrderedDict = OrderedDict()
        self._cuts: OrderedDict = OrderedDict()  # (body, flow) -> its waterline
        self._thrown: OrderedDict = OrderedDict()  # (output, the next) -> what was thrown
        self._places: OrderedDict = OrderedDict()  # output -> the places that throw
        self._throwing: OrderedDict = OrderedDict()  # the same, however high it is wished
        self._pictures: OrderedDict = OrderedDict()  # (time, look) -> the picture
        #: how high the spray is thrown, in what follows from the results
        self.strength = 1.0
        #: towards the sun: the light in the spray is worked out with it (None: when drawn)
        self.sun: tuple[float, float, float] | None = None
        #: from output to output [s]: the window and films show one after the other
        self.step = self._output_step()
        self._fields: OrderedDict = OrderedDict()  # output -> the foam at it
        #: smooth: the next output's foam and spray made meanwhile, by a layer beside this
        self._twin: FoamLayer | None = None
        self._pool = None
        self._coming: dict = {}  # output -> what is being made
        self._wetness: Wetness | None = None  # where the water has been
        self._ever: np.ndarray | None = None  # how high the water comes in the run
        self._shelter: tuple | None = None  # (for waves how high, the picture's)
        self._throws_over: OrderedDict = OrderedDict()  # output -> its overturning crests
        self._debris: tuple | None = None
        self._carried: OrderedDict = OrderedDict()
        self._crests: OrderedDict = OrderedDict()  # output -> the way its crests go
        self._faced: OrderedDict = OrderedDict()

    def _output_step(self) -> float:
        return float(np.median(np.diff(self.outputs))) if len(self.outputs) > 1 else 0.0

    # ------------------------------------------------------------- reading
    def signature(self) -> tuple:
        """What the foam is made from: another one needs another layer."""
        data = self.session.data
        items = [i for i in self._body_items()]
        dataset = data.dataset(self.item) if self.item else None
        return (
            self.item,
            (dataset.folder, dataset.key) if dataset is not None else None,
            len(self.outputs),
            float(self.outputs[-1]) if len(self.outputs) else 0.0,
            data.exaggeration(self.item) if self.item else 1.0,
            tuple(items),
            # (the white water of rapids is in what is kept of the outputs; CFD has none)
            self._look()["rapids"] if self._shallow else None,
        )

    @property
    def _shallow(self) -> bool:
        """Results with a water depth, not a surface cut out of a volume."""
        kind = self.session.scene.get(self.item).kind if self.item else ""
        return kind not in ("iso_surface", "iso_volume")

    def _body_items(self) -> list[str]:
        data = self.session.data
        return [
            i
            for i in data.data_items()
            if self.session.scene.get(i).kind in BODIES and data.shown(i)
        ]

    def _standing(self, item_id: str) -> float:
        """The share of a hull's speed at which water makes white water on an item that
        stands: :data:`STANDING`, or :data:`ROUGH` on stones and porous structures."""
        dataset = self.session.data.dataset(item_id)
        rough = dataset is not None and dataset.role in ROUGH_ROLES
        return ROUGH if rough else STANDING

    def _output(self, time: float):
        """(flow, dabs, rapids) of the output at a time: the water; where it breaks: points,
        the crest's velocity there; and the white water of rapids: points, how white. None
        without a surface."""
        key = round(float(time), 9)
        if key in self._flows:
            self._keep(key, self._flows[key])
            return self._flows[key]
        raw, points = self.raw(time)
        if raw is None or not len(points) or not np.isfinite(points).all(axis=1).any():
            return None  # (an output without water, or one that was never written)
        points = np.asarray(points, np.float64)
        velocity = np.asarray(raw.point_data["velocity"], np.float64).reshape(-1, 3)
        if self.canvas is None:
            self._start(raw, points)
        if self._plan is None or not self._plan.fits(points):
            self._plan = _Plan(self.canvas, points, self.finest)
        flow = Flow(self.canvas, points, velocity, self._plan)
        made = (flow, self._breaking(raw, points, velocity), self._rapids(raw, points, velocity))
        self._keep(key, made)
        return made

    def _keep(self, key: float, made: tuple) -> None:
        """Keep the water of an output: whole for the last ones, of those before only what it
        takes to have it again."""
        self._flows[key] = made
        self._flows.move_to_end(key)
        if len(self._flows) > AT_HAND:
            old = next(itertools.islice(reversed(self._flows), AT_HAND, None))
            flow, *rest = self._flows[old]
            self._flows[old] = (flow.at_rest(), *rest)
        while len(self._flows) > AT_HAND and len(self._flows) * made[0].bytes > WATER_KEPT:
            self._flows.popitem(last=False)

    def _start(self, raw, points: np.ndarray) -> None:
        from lagoonviz.render.water import cell_size

        finite = points[np.isfinite(points).all(axis=1)]
        low, high = finite.min(axis=0), finite.max(axis=0)
        self.finest = cell_size(points, raw.triangles)
        self.canvas = Canvas(low, high, self.finest)
        self.depth = self._depth(raw)
        wide = float((high - low)[:2].max()) / LIFE_WIDTH
        self.life = max(foam_life(self.depth), LIFE * min(math.sqrt(wide), 1.0))

    def _depth(self, raw) -> float | None:
        """How deep the water is, most of it; not the film that a run leaves on dry land."""
        from lagoonviz.core.shoreline import wet_points

        for name in ("WL", "depth"):
            if name in raw.point_data:
                values = np.asarray(raw.point_data[name], float)
                there = np.isfinite(values) & (values > 0)
                wet = there & wet_points(raw.point_data.get("wetdry"), values, len(values))
                values = values[wet if wet.any() else there]
                if len(values):
                    return float(np.quantile(values, 0.8))
        return None

    def _breaking(self, raw, points, velocity) -> tuple[np.ndarray, np.ndarray]:
        """Where the water breaks: points (x, y) and the speed the crest moves on with."""
        nothing = np.zeros((0, 2)), np.zeros((0, 2))
        flag = raw.point_data.get("breaking")
        if flag is not None:
            at = np.flatnonzero(np.nan_to_num(np.asarray(flag, float)) > 0)
            if not len(at):
                return nothing
            p, u = points[at, :2], np.nan_to_num(velocity[at, :2])
            crest = 1.2 * u  # the water at a breaking crest nearly keeps up with it
            depth = raw.point_data.get("WL")
            if depth is not None:  # the bores of shallow water run ahead of theirs
                speed = np.maximum(np.linalg.norm(u, axis=1), 1e-9)
                wave = np.sqrt(G * np.maximum(np.nan_to_num(np.asarray(depth, float)[at]), 0.0))
                crest = u / speed[:, None] * np.clip(wave, 1.0 * speed, 2.2 * speed)[:, None]
            return p, crest
        if self.session.scene.get(self.item).kind not in ("iso_surface", "iso_volume"):
            return nothing  # no flag written: nothing said about breaking
        from lagoonviz.core.foam import SurfaceGrid, potentials

        grid = SurfaceGrid.from_scattered(
            points, velocity, triangles=raw.triangles, like=self.scattered, most=self.settings.grid
        )
        if grid is None:
            return nothing
        self.scattered = self.scattered or grid
        depth = max(float(np.nanmax(grid.z) - np.nanmin(grid.z)) * 5.0, 10 * grid.h)
        i, j = np.nonzero(potentials(grid, depth)[0] > 0.5)
        p = np.stack([grid.xs[i], grid.ys[j]], 1)
        return p, 1.2 * np.nan_to_num(np.stack([grid.u[i, j], grid.v[i, j]], 1))

    def _rapids(self, raw, points, velocity) -> tuple[np.ndarray, np.ndarray]:
        """The white water of rapids: points (x, y) and how white it is there. Nothing where
        the results say no depth (CFD, whose jumps break by :meth:`_breaking`)."""
        nothing = np.zeros((0, 2)), np.zeros(0)
        depth = next((raw.point_data[n] for n in ("WL", "depth") if n in raw.point_data), None)
        if depth is None or not self._look()["rapids"]:
            return nothing
        stretched = self.session.data.exaggeration(self.item)
        if stretched not in (0, 1):  # heights drawn exaggerated: slopes as they are
            points = points / np.array([1.0, 1.0, float(stretched)])
        white = white_water(points, raw.triangles, velocity, depth)
        at = np.flatnonzero(white > 0.03)
        return points[at, :2], white[at]

    # ------------------------------------------------------------- painting
    def _paint_breaking(self, field, start, end, dt: float) -> None:
        """The breaking crests between two outputs, followed half way from each; those that
        stand, and the white water of rapids, where they are."""
        radius = 0.8 * self.finest  # (points a cell apart: no gaps between)
        for output in (start, end):
            points, white = output[2] if len(output) > 2 else ((), ())
            if len(points):
                self.canvas.paint(field, points, white, 0.7 * radius)
        for (points, crest), sign in ((start[1], 1.0), (end[1], -1.0)):
            if not len(points):
                continue
            crest, _ = start[0].followed(end[0], dt, points, crest)
            face = _facing(start if sign > 0 else end, crest)
            way = 0.5 * dt * float(np.quantile(np.linalg.norm(crest, axis=1), 0.95))
            steps = int(min(math.ceil(way / max(self.finest, 1e-9)), 12))
            for k in range(steps + 1):
                s = sign * 0.5 * dt * (k / steps if steps else 0.0)
                # (behind the crest it soon opens into lace)
                self.canvas.paint(field, points + s * crest, BACK + (1 - BACK) * face, radius)

    def _body_at(self, item_id: str, time: float) -> _Body | None:
        data = self.session.data
        key = data.frame_key(item_id, time)
        if key is None:
            return None
        if key not in self._bodies:
            mesh = data.load_key(key)
            if mesh is None or not mesh.n_points or not len(mesh.triangles):
                return None
            points = np.asarray(data.placed(item_id, mesh.points), np.float64)
            self._bodies[key] = _Body(points, mesh.triangles)
            while len(self._bodies) > 24:
                self._bodies.popitem(last=False)
        return self._bodies[key]

    def _paint_bodies(self, field, start, end, t0: float, t1: float) -> None:
        for item_id in self._body_items():
            try:
                a, b = self._body_at(item_id, t0), self._body_at(item_id, t1)
            except (OSError, ValueError, KeyError):
                continue
            if a is not None and b is not None:
                standing = self._standing(item_id)
                self._paint_body(field, a, b, start[0], end[0], t1 - t0, standing)

    def _paint_body(
        self,
        field,
        a: _Body,
        b: _Body,
        flow0: Flow,
        flow1: Flow,
        dt: float,
        standing: float = STANDING,
    ) -> None:
        """A body's white water on its way from ``a`` to ``b``: along its waterline, and
        where it has been: its wake."""
        moving = dt > 0 and a.points.shape == b.points.shape
        travel = b.points - a.points if moving else np.zeros_like(b.points)
        far = float(np.abs(travel[:, :2]).max()) if moving and len(travel) else 0.0
        if not np.isfinite(far):  # (a body without a place)
            return
        steps = int(min(max(math.ceil(far / (2 * self.canvas.cell)), 1), 12))
        before = None
        for k in range(steps + 1):
            s = k / steps
            flow = flow0 if s < 0.5 else flow1
            if far == 0 or s == 1:
                made = self._cut_once(b, flow)
            else:
                made = self._cut(a.points + s * travel, b.triangles, flow)
            if made is None:
                before = None
                continue
            where, ends, share, normal, water, box, _ = made
            speed = _between(travel[:, :2], ends, share).mean(axis=1) / dt if dt > 0 else 0.0
            past = speed - water  # the body past the water
            v = np.linalg.norm(past, axis=1)
            climbs = 0.0
            if far == 0 and dt > 0:  # against a wall the water's speed turns upwards
                climbs = flow1.sample(where)[:, 0] - flow0.sample(where)[:, 0]
                climbs = np.maximum(climbs, 0.0) / dt
            v = np.maximum(v, climbs)
            length = self._length(box)
            strength = hull_strength(v if far > 0 else v / standing, length)
            # most where it pushes into the water, less along its sides and behind it
            push = np.maximum((normal * past).sum(axis=1), climbs)
            push = np.clip(push / np.maximum(v, 1e-9), 0.0, 1.0)
            wide = v * v / (2 * G)  # as far out as the water piles up
            # (narrower than a cell: that much less of it; what stands is washed over)
            thin = np.clip(wide / self.canvas.cell, 0.3 if far > 0 else 0.6, 1.0)
            loud = strength * (0.35 + 0.65 * push) * thin
            keep = loud > 0.02
            if keep.any():
                out = (
                    where[keep] + normal[keep] * (0.5 * np.minimum(wide, 0.1 * length))[keep, None]
                )
                radius = 0.5 * float(np.median(np.minimum(wide, 0.1 * length)[keep]))
                self.canvas.paint(field, out, loud[keep], radius)
            mask, corner = self._footprint(where, box)
            if before is not None and float(np.median(strength)) > 0.02:
                self._paint_wake(field, before, (mask, corner), 0.85 * float(np.median(strength)))
            before = (mask, corner)

    def _cut_once(self, body: _Body, flow: Flow):
        """:meth:`_cut` of a body as it is at an output, kept: what stands is cut by each
        output's water once, for foam and spray, as the end of a step and as the next
        one's start."""
        key = (id(body), id(flow))
        kept = self._cuts.get(key)
        if kept is None:
            # (with the two themselves, so their ids stay theirs)
            kept = self._cuts[key] = (body, flow, self._cut(body.points, body.triangles, flow))
            while len(self._cuts) > 48:
                self._cuts.popitem(last=False)
        return kept[2]

    def _cut(self, points, triangles, flow: Flow):
        """The waterline of a body: middles of its pieces, how they come from the corners,
        the outward direction, the water's velocity there, its box, and the pieces' length."""
        ends, share, index = waterline(points, triangles, flow.above(points))
        if not len(ends):
            return None
        pieces = _between(points, ends, share)
        where = pieces.mean(axis=1)[:, :2]
        corners = points[np.asarray(triangles)[index]]
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, :2]
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        # long pieces (a box's sides) as many points, a cell apart
        span = pieces[:, 1, :2] - pieces[:, 0, :2]
        n = np.clip(np.ceil(np.linalg.norm(span, axis=1) / self.canvas.cell), 1, 4096).astype(int)
        long = np.linalg.norm(span, axis=1) / n
        if (n > 1).any():
            again = np.repeat(np.arange(len(n)), n)
            k = np.arange(len(again)) - np.repeat(np.cumsum(n) - n, n)
            where = pieces[again, 0, :2] + span[again] * ((k + 0.5) / n[again])[:, None]
            ends, share, normal, long = ends[again], share[again], normal[again], long[again]
        # the water's speed right at a wall is held near none in some solvers: that a cell
        # or two in front of it counts where it is faster
        here = flow.sample(where)[:, 1:]
        ahead = flow.sample(where + 1.5 * flow.cell * normal)[:, 1:]
        faster = np.linalg.norm(ahead, axis=1) > np.linalg.norm(here, axis=1)
        here[faster] = ahead[faster]
        box = (where.min(axis=0), where.max(axis=0))
        return where, ends, share, normal, here, box, long

    @staticmethod
    def _length(box) -> float:
        return max(float(np.max(box[1] - box[0])), 1e-6)

    def _footprint(self, where: np.ndarray, box):
        """The water a body covers: its waterline filled, on the canvas's cells."""
        from scipy.ndimage import binary_closing, binary_fill_holes

        cell = self.canvas.cell
        first = np.floor((box[0] - self.canvas.low) / cell).astype(int) - 2
        last = np.floor((box[1] - self.canvas.low) / cell).astype(int) + 3
        if (last - first).max() > 2048:
            return np.zeros((0, 0), bool), first
        mask = np.zeros((last - first)[::-1], bool)
        ij = np.floor((where - self.canvas.low) / cell).astype(int) - first
        mask[ij[:, 1], ij[:, 0]] = True
        return binary_fill_holes(binary_closing(mask, iterations=1) | mask), first

    def _paint_wake(self, field, before, now, strength: float) -> None:
        """The water a body covered and has left."""
        (old, corner), (new, moved) = before, now
        rows, columns = np.nonzero(old)
        if not len(rows):
            return
        c, r = columns + corner[0] - moved[0], rows + corner[1] - moved[1]
        still = (r >= 0) & (c >= 0) & (r < new.shape[0]) & (c < new.shape[1])
        still[still] = new[r[still], c[still]]
        left = np.stack([columns + corner[0], rows + corner[1]], 1)[~still]
        if len(left):
            xy = self.canvas.low + self.canvas.cell * (left + 0.5)
            self.canvas.paint(field, xy, strength, 0.0)

    # ------------------------------------------------------------- spray
    def _throws(self, last: float, now: float, time: float) -> tuple[list, float]:
        """What is thrown between two outputs next to each other and still flies at a time
        (kept), and how long the highest of it does [s]. A long time between the outputs is
        thrown in parts: only those that are seen are made."""
        due, flies = self._due(last, now, time)
        return self._throw(due), flies

    def _due(self, last: float, now: float, time: float) -> tuple[list, float]:
        """The parts of :meth:`_throws`, not made yet: (between which outputs, which part), and
        from when to when; and how long the highest flies [s]."""
        before, after = self._sources(last), self._sources(now)
        flies = longest(
            max((float(p.up.max()) for p in (before, after) if len(p)), default=0.0), self.step
        )
        if not flies:
            return [], 0.0
        n = max(int(np.ceil((now - last) / (1.5 * flies))), 1)
        edges = np.linspace(last, now, n + 1)
        parts = [((last, now, k), float(edges[k]), float(edges[k + 1])) for k in range(n)]
        return [p for p in parts if p[1] <= time and p[2] >= time - flies], flies

    def _throw(self, due: list) -> list:
        """What is thrown in these parts (kept). Those not made yet side by side: a new
        strength throws all that is in the air again."""

        def make(part) -> tuple:
            (last, now, number), t0, t1 = part
            return throw(
                self._sources(now),
                t0,
                t1,
                [int(np.searchsorted(self.outputs, now)), number],
                self.finest,
                before=self._sources(last),
                span=(last, now),
                fine=self._fine,
                step=self.step,
            )

        new = [part for part in due if part[0] not in self._thrown]
        found = {part[0]: self._thrown[part[0]] for part in due if part[0] in self._thrown}
        for part in new:  # (the places first: they are kept, and not made twice)
            self._sources(part[0][0]), self._sources(part[0][1])
        made = _throwers().map(make, new) if len(new) > 2 else map(make, new)
        for part, thrown in zip(new, made, strict=True):
            found[part[0]] = self._thrown[part[0]] = thrown
        while len(self._thrown) > 64:
            self._thrown.popitem(last=False)
        return [found[part[0]] for part in due]

    def _sources(self, now: float) -> Sources:
        """The places that throw water at an output, as high as it is wished (kept)."""
        if now not in self._places:
            self._places[now] = self._as_wished(self._thrown_from(now))
            while len(self._places) > 64:
                self._places.popitem(last=False)
        return self._places[now]

    def _as_wished(self, places: Sources) -> Sources:
        """Places that throw water, as high as the session wants it: those one sees."""
        up = places.up * np.sqrt(self.strength)
        return replace(places, up=up)[up > slowest(self.finest)]

    def _thrown_from(self, now: float) -> Sources:
        """The places that throw water at an output, as the results have it (kept)."""
        if now not in self._throwing:
            k = max(int(np.searchsorted(self.outputs, now)), 1)
            last = float(self.outputs[k - 1])
            start, end = self._output(last), self._output(now)
            parts = []
            if start is not None and end is not None:
                parts = [
                    self._crest_sources(end, start, now - last),
                    self._jump_sources(end),
                    *self._body_sources(start, end, last, now),
                ]
            self._throwing[now] = Sources.together(parts)
            while len(self._throwing) > 256:
                self._throwing.popitem(last=False)
        return self._throwing[now]

    def _crest_sources(self, output, before=None, dt: float = 0.0) -> Sources:
        """A breaking crest throws water ahead by its own speed, and up about as high
        again as it stands over the water around it. ``before``: the output ``dt`` earlier,
        to tell a crest that stands from one that moves on."""
        flow, (points, crest) = output[:2]
        if not len(points):
            return Sources.none()
        speed = np.linalg.norm(crest, axis=1)
        fling = 0.0
        if before is not None:  # (from one that stands the stream flings it on)
            water = crest
            crest, sure = before[0].followed(flow, dt, points, crest)
            fling = JUMP_FLING * sure[:, None] * (water - crest)
        at = np.column_stack([points, flow.sample(points)[:, 0]])
        long = np.full(len(points), 0.8 * self.finest)
        up = np.sqrt(2 * G * CREST_THROW * flow.over(points) + (0.3 * speed) ** 2)
        return Sources(at, up, 0.85 * crest + fling, long, crest)

    def _jump_sources(self, output) -> Sources:
        """The whitest of a rapid's water is thrown up a little: less than by a breaking
        crest, and flung on by the stream."""
        flow, (points, white) = output[0], (output[2] if len(output) > 2 else ((), ()))
        most = white > JUMP_SPRAY if len(points) else np.zeros(0, bool)
        if not most.any():
            return Sources.none()
        points, white = points[most], white[most]
        water = flow.sample(points)
        high = JUMP_THROW * flow.over(points)
        speed = np.linalg.norm(water[:, 1:], axis=1)
        up = np.sqrt(2 * G * high + (0.12 * speed) ** 2) * _smooth(JUMP_SPRAY, 1.0, white)
        places = Sources(
            np.column_stack([points, water[:, 0]]),
            up,
            JUMP_FLING * water[:, 1:],
            np.full(len(points), 0.8 * self.finest),
            np.zeros_like(points),
        )
        return self._one_a_cell(places)

    def _body_sources(self, start, end, t0: float, t1: float) -> list[Sources]:
        """Water that runs into something goes up it: the faster and the higher the wave,
        the higher, while it still rises there; and a hull pushes it aside at its bow."""
        parts, stones = [], []
        items = {item_id: self._standing(item_id) for item_id in self._body_items()}
        for item_id, standing in items.items():
            try:
                a, b = self._body_at(item_id, t0), self._body_at(item_id, t1)
            except (OSError, ValueError, KeyError):
                continue
            made = self._cut_once(b, end[0]) if b is not None else None
            if made is None:
                continue
            where, ends, share, normal, water, box, long = made
            moves = np.zeros_like(where)
            if a is not None and a.points.shape == b.points.shape and t1 > t0:
                moves = _between((b.points - a.points)[:, :2], ends, share).mean(axis=1) / (t1 - t0)
            into = np.einsum("ij,ij->i", normal, moves - water)
            level = end[0].sample(where)[:, 0]
            still = np.linalg.norm(moves, axis=1) <= 0.1 * np.linalg.norm(water, axis=1)
            # at a wall what comes in goes up: how fast the water climbs it says so, too
            climbs = (level - start[0].sample(where)[:, 0]) / max(t1 - t0, 1e-9)
            hits = np.maximum(np.where(still, np.maximum(into, climbs), into), 0.0)
            strength = hull_strength(hits / standing, self._length(box))
            rough = standing < STANDING
            high = ROUGH_THROW if rough else WALL_THROW
            wall = np.sqrt(2 * G * high * end[0].over(where) + (1.5 * hits) ** 2)
            # while it rises; between stones as long as it runs into them
            rises = np.maximum(climbs, 0.6 * into) if rough else climbs
            wall = wall * _smooth(0.0, 0.5, rises / np.maximum(hits, 1e-9))
            up = np.where(still, wall, 0.9 * hits) * strength
            keep = up > 0.0
            made = Sources(
                np.column_stack([where, level])[keep],
                up[keep],
                (0.18 * into[:, None] * normal + 0.5 * moves)[keep],
                long[keep],
                moves[keep],
            )
            (stones if rough else parts).append(made)
        if stones:
            parts.append(self._one_a_cell(Sources.together(stones)))
        return parts

    def _one_a_cell(self, places: Sources) -> Sources:
        """The strongest place of each grid cell, for all of its edge: stones have far more
        waterline than a wall as long, much of it hidden, and lie in porous structures."""
        if not len(places):
            return places
        cell = np.floor((places.at[:, :2] - self.canvas.low) / self.finest).astype(np.int64)
        order = np.lexsort((-places.up, cell[:, 0], cell[:, 1]))
        _, first = np.unique(cell[order], axis=0, return_index=True)
        chosen = places[order[first]]
        chosen.long = np.full(len(chosen), 0.8 * self.finest)
        return chosen

    @property
    def _fine(self) -> float:
        """Spray wished higher than the results have it has more drops, not larger ones."""
        return max(self.strength, 1.0)

    def _look(self) -> dict:
        return sea_options(self.session.scene.sea_look)

    def _wanted_spray(self, time: float) -> Spray | None:
        """The spray as the session wants it: off, or this strong."""
        options = self._look()
        strength = options["spray_strength"] if options["spray"] else 0.0
        if strength <= 0:
            return None
        if strength != self.strength:
            self.strength = strength
            self._places.clear()
            self._thrown.clear()
        return self.spray(time, self.session.data.smooth or 0.0)

    def spray(self, time: float, step: float = 0.0) -> Spray:
        """All that is in the air at a time; ``step``: from picture to picture of a film."""
        # (up to the output that ends the step the time is in)
        k = min(int(np.searchsorted(self.outputs, time - 1e-9)), len(self.outputs) - 1)
        due, flies = [], 0.5 * self.life / TICKS
        for _ in range(40):  # back as long as something thrown there can still fly
            if k <= 0:
                break
            last, now = float(self.outputs[k - 1]), float(self.outputs[k])
            parts, highest = self._due(last, now, time)
            due += parts
            flies = max(flies, highest)
            if time - last > flies:
                break
            k -= 1
        return fly(self._throw(due), time, step)

    # ------------------------------------------------------------- in time
    @property
    def tick(self) -> float:
        """The time from tick to tick: a fraction of the foam's life, an output at least."""
        steps = np.diff(self.outputs)
        steps = steps[steps > 0]
        least = float(np.median(steps)) if len(steps) else 0.0
        return max(self.life / TICKS, least)

    def _stops(self, t0: float, t1: float) -> list[float]:
        """The outputs from t0 (left out) up to t1, at most READS of them, the last one
        among them."""
        between = self.outputs[(self.outputs > t0 + 1e-9) & (self.outputs <= t1 + 1e-9)]
        if len(between) > READS:
            chosen = np.linspace(0, len(between), READS + 1)[1:].round().astype(int) - 1
            between = between[chosen]
        return [float(t) for t in between]

    def _came(self, field, t0: float, stops: list[float]) -> float:
        """Paint what comes from t0 through the outputs; the time reached."""
        last = self._before(t0)
        for t in stops:
            start, end = self._output(last), self._output(t)
            if self.lasting < 1.0:  # (gone sooner than from tick to tick)
                field *= math.exp(-(t - last) / self.lasts)
            if start is not None and end is not None:
                self._paint_breaking(field, start, end, t - last)
                self._paint_bodies(field, start, end, last, t)
            last = t
        return last

    def _before(self, time: float) -> float:
        """The last output at or before a time (the first one before all)."""
        k = int(np.searchsorted(self.outputs, time + 1e-9)) - 1
        return float(self.outputs[max(k, 0)])

    def _at_tick(self, k: int, status=None) -> np.ndarray:
        """The foam at tick ``k``: from the tick before, or from clear water LIVES lives
        earlier."""
        first = max(k - int(math.ceil(LIVES * self.lasts / self.tick)), self._first_tick)
        known = [j for j in range(k, first - 1, -1) if j in self._ticks]
        j = known[0] if known else first
        field = self._ticks[j] if known else self.canvas.empty()
        for i in range(j, k):
            if status is not None and k - j > 1:
                status(f"foam: {i - j + 1} of {k - j} steps before it")
            t0, t1 = i * self.tick, (i + 1) * self.tick
            flow = self._output(self._before(t0))
            if flow is not None:
                field = self.canvas.carried(field, flow[0], t1 - t0, self.lasts)
                self._came(field, t0, self._stops(t0, t1))
            self._ticks[i + 1] = field
            while len(self._ticks) > 48:
                self._ticks.popitem(last=False)
        return field

    @property
    def _first_tick(self) -> int:
        return int(math.floor(self.outputs[0] / self.tick + 1e-9))

    def picture(self, time: float, status=None) -> FoamPicture | None:
        """The foam at a time, or None (no velocity, no times in seconds). The last ones
        are kept (:data:`KEPT`): playing them again is quick."""
        if not self.ok:
            return None
        time = float(np.clip(time, self.outputs[0], self.outputs[-1]))
        step = self.session.data.smooth or self._output_step()
        if step != self.step:  # smooth: the spray at its own pace
            self.step = step
            self._thrown.clear()
        key = self._key(time)
        if key in self._pictures:
            self._pictures.move_to_end(key)
            return self._pictures[key]
        self._want_life()
        made = self._make(time, status)
        # (a setting changed while it was made: it is neither one's nor the other's)
        if made is not None and self._key(time) == key:
            self._pictures[key] = made
            while len(self._pictures) > 1 and sum(p.bytes for p in self._pictures.values()) > KEPT:
                self._pictures.popitem(last=False)
        return made

    def made(self, time: float) -> FoamPicture | None:
        """The picture at a time if it is there already (asked in any thread)."""
        if not self.ok or not len(self.outputs):
            return None
        time = float(np.clip(time, self.outputs[0], self.outputs[-1]))
        if (self.session.data.smooth or self._output_step()) != self.step:
            return None
        return self._pictures.get(self._key(time))

    def after(self, time: float, count: int) -> list[float]:
        """The next outputs after a time."""
        k = int(np.searchsorted(self.outputs, time + 1e-9))
        return [float(t) for t in self.outputs[k : k + count]]

    def _key(self, time: float) -> tuple:
        """What a picture is made for."""
        look = self.session.scene.sea_look
        return (
            time,
            self.sun,
            look.get("spray"),
            look.get("spray_strength"),
            self.step,
            (self.session.data.smooth or 0.0) > STROBES,
            look.get("wet"),
            look.get("rollers"),
            look.get("lips"),
            look.get("foam_life"),
            look.get("wind_waves"),
            *(look.get(k) for k in ("mud", "debris", "people", "cars")),
        )

    def _want_life(self) -> None:
        """How long the foam lasts as the session wants it: other foam, the outputs stay read."""
        lasting = self._look()["foam_life"]
        if lasting != self.lasting:
            self.lasting = lasting
            self._ticks.clear()
            self._fields.clear()

    @property
    def lasts(self) -> float:
        """The foam's life [s] as the session wants it."""
        return max(self.lasting, 1e-3) * self.life

    @property
    def _pattern_life(self) -> float:
        """How long the water carries the foam's pattern before it is taken anew [s]."""
        long = DRIFT * self.life
        if self.session.scene.get(self.item).kind in ("iso_surface", "iso_volume"):
            long = min(long, CUT_DRIFT * math.sqrt(max(self._waves(), 1e-6) / G))
        return long

    def _begin(self) -> bool:
        """Have the canvas, from the first output found that has water (some runs start
        with outputs without any). False: there is none, or no velocity."""
        n = len(self.outputs)
        for k in dict.fromkeys(np.linspace(0, n - 1, min(n, 40)).astype(int).tolist()):
            if self.canvas is not None or self.reason:
                break
            self._output(float(self.outputs[k]))
        return self.canvas is not None

    def _make(self, time: float, status) -> FoamPicture | None:
        if self.canvas is None and self._output(self._before(time)) is None and not self._begin():
            self.ok = False
            return None
        field = self._field_between(time, status)
        if field is None:
            field = self._fields.get(time)
        if field is None:
            field = self._field_at(time, status)
            if field is not None and self._before(time) == time:
                self._keep_field(time, field)
        if field is None:
            self.ok = False
            return None
        low, size = self.canvas.low, self.canvas.size
        spray = self._wanted_spray(time)
        shaded = None
        if spray is not None and len(spray) and self.sun is not None:
            shaded = self.sun, tuple(v.astype(np.float32) for v in shade(spray, self.sun))
        return FoamPicture(
            tuple(map(float, low)),
            tuple(map(float, size)),
            np.clip(field, 0, 1),
            spray,
            shaded,
            self._drift(time),
            self._pattern_time(time) / self._pattern_life,
            self._pattern_life,
            self._wet(time, status),
            self._waves(),
            self._front(time),
            *self._flood(time, status),
            shelter=self._sheltered(status),
            thrown=self._overturning(time),
        )

    def _pattern_time(self, time: float) -> float:
        """The pattern's own time at a ``time`` of the run: in films that run fast it goes
        slower, by a fixed factor (as the ripples do), so that a time has one picture."""
        carried = self._pattern_life
        if not self.step > carried / FEWEST:
            return time
        return time * carried / SLOWED / self.step

    def _flood(self, time: float, status) -> tuple:
        """(silt, highest, debris) where they are asked for."""
        look = self._look()
        silt = self._history().highest(time, status) if look["mud"] > 0 else None
        if not any(look[k] > 0 for k in ("debris", "people", "cars")):
            return silt, None, None
        if self._ever is None:
            self._ever = self._history().highest(float(self.outputs[-1]), status)
        drifting = None
        # (in a film that runs this fast flotsam would be at another place in every picture)
        if look["debris"] > 0 and not (self.session.data.smooth or 0.0) > STROBES:
            kept = self._debris
            if kept is None or kept[0] != look["debris"]:
                first = self._history().highest(float(self.outputs[0]))
                there = debris.starts(
                    self.canvas.low,
                    self.canvas.cell,
                    first > NEVER,
                    self._ever > NEVER,
                    float(look["debris"]),
                )
                made = debris.Debris(self.outputs, self._carries, there, self.finest)
                kept = self._debris = (look["debris"], made)
            if len(kept[1]):
                drifting = (*kept[1].at(time, status), kept[1].kind)
        return silt, self._ever, drifting

    def _overturning(self, time: float) -> tuple | None:
        """(time, [(output's time, how far its crests throw themselves over)]) of the outputs
        since the water that is in the air now left them, and of the next ones (a crest that soon
        breaks again has not stopped); None: not wanted, or CFD, whose surface does so itself."""
        from lagoonviz.core.lips import overturns, reach

        cut = self.session.scene.get(self.item).kind in ("iso_surface", "iso_volume")
        if cut or not self._look()["lips"]:
            return None
        waves, out = self._waves(), []
        before, after = reach(waves)
        last = int(np.searchsorted(self.outputs, time + after + 1e-9)) - 1
        first = int(np.searchsorted(self.outputs, time - before)) - 1
        now = int(np.searchsorted(self.outputs, time + 1e-9)) - 1
        between = self.session.data.smooth and time > self.outputs[now] + 1e-9
        last = min(max(last, now + (1 if between else 0)), len(self.outputs) - 1)
        # (of many outputs every so many, the same ones at every time)
        stride = max(int((before + after) / max(self._output_step(), 1e-9) / THROWN_READS), 1)
        for k in range(max(first, 0) // stride * stride, last + stride, stride):
            if k >= len(self.outputs):
                break
            own = float(self.outputs[k])
            if own not in self._throws_over:
                z, front = self._history()._heights(k), self._front(own)
                self._throws_over[own] = (
                    None if z is None else overturns(z, front, waves, self.finest)
                )
                while len(self._throws_over) > THROWN_KEPT:
                    self._throws_over.popitem(last=False)
            out.append((own, self._throws_over[own]))
        return time, out

    def _sheltered(self, status) -> np.ndarray | None:
        """Where the wind's waves get to (:func:`lagoonviz.core.wind_waves.exposure`) and the
        water's depth, from some outputs over the run: the same at every time."""
        from lagoonviz.core.wind_waves import exposure

        height = self._look()["wind_waves"]
        if height <= 0:
            return None
        if self._shelter is None or self._shelter[0] != height:
            # (the last part of the run: waves need their time to come all the way)
            n = len(self.outputs)
            some = np.unique(np.linspace(n // 3, n - 1, SHELTER_READS).astype(int))
            history, levels = self._history(), []
            for i, k in enumerate(some):
                if status is not None and i % 4 == 0:
                    status(f"wind waves: {i + 1} of {len(some)} outputs")
                z = history._heights(int(k))
                if z is not None:
                    levels.append(z)
            made = np.ones((*self.canvas.shape, 2), np.float32)
            if levels:
                made[..., 0] = exposure(levels, self.canvas.cell, height)
            made[..., 1] = self._depths(float(self.outputs[some[-1]]), levels)
            self._shelter = height, made
        return self._shelter[1]

    def _depths(self, time: float, levels: list) -> np.ndarray:
        """The water's depth over the canvas at an output [m]; 0 where it is dry."""
        raw, points = self.raw(time)
        data = {} if raw is None else raw.point_data
        depth = next((data[n] for n in ("WL", "depth") if n in data), None)
        if depth is None:  # (CFD: nothing is said about it)
            return np.full(self.canvas.shape, 1.0e4, np.float32)
        near = self._history()._near
        if near is None or near[0] != len(points):
            return np.full(self.canvas.shape, 1.0e4, np.float32)
        out = np.zeros(self.canvas.shape, np.float32)
        out.flat[near[1]] = near[2] @ np.nan_to_num(np.asarray(depth, np.float32)).ravel()
        if levels:
            out[~np.isfinite(levels[-1])] = 0.0
        return out

    def _carries(self, time: float):
        """The water of an output: velocity and whether it is there, at places."""
        if time not in self._carried:
            k = int(np.searchsorted(self.outputs, time + 1e-9)) - 1
            self._carried[time] = (self._output(time), self._history()._heights(max(k, 0)))
            while len(self._carried) > 4:
                self._carried.popitem(last=False)
        output, z = self._carried[time]

        def at(xy):
            if output is None or z is None:
                return np.zeros((len(xy), 2)), np.zeros(len(xy), bool)
            row, column, inside = self.canvas.cells(xy)
            wet = np.zeros(len(xy), bool)
            wet[inside] = np.isfinite(z[row[inside], column[inside]])
            return output[0].sample(xy)[:, 1:], wet

        return at

    def _waves(self) -> float:
        """The waves' height in the run [m]."""
        self._history()._speed()
        return self._wetness.height

    def _wet(self, time: float, status) -> np.ndarray | None:
        """What the water has made wet by a time."""
        if not self._look()["wet"]:
            return None
        return self._history().at(time, status)

    def _history(self) -> Wetness:
        if self._wetness is None:
            life = DRIES * self.life / LIFE
            most = math.inf if self.depth is None else HIGHEST_WAVE * self.depth
            self._wetness = Wetness(self.canvas, self.outputs, self._stood, life, most)
        return self._wetness

    def _crest_of(self, time: float) -> np.ndarray:
        """The way the breaking crests of an output go on (n, 2) [m/s]: from the outputs
        before and after it, the same however a time near it is reached."""
        if time not in self._crests:
            k = int(np.searchsorted(self.outputs, time + 1e-9)) - 1
            here = self._output(time)
            points, crest = here[1]
            found = []
            for a, b in ((k - 1, k), (k, k + 1)):
                if a < 0 or b >= len(self.outputs) or not len(points):
                    continue
                t0, t1 = float(self.outputs[a]), float(self.outputs[b])
                if t1 - t0 > GAP * self._output_step():
                    continue
                first, then = (here if t == time else self._output(t) for t in (t0, t1))
                if first is not None and then is not None:
                    found.append(first[0].followed(then[0], t1 - t0, points, crest)[0])
            self._crests[time] = np.mean(found, axis=0) if found else crest
            while len(self._crests) > 64:
                self._crests.popitem(last=False)
        return self._crests[time]

    def _facing_of(self, time: float, output, crest) -> np.ndarray:
        """:func:`_facing` of an output, kept."""
        if time not in self._faced:
            self._faced[time] = _facing(output, crest)
            while len(self._faced) > 16:
                self._faced.popitem(last=False)
        return self._faced[time]

    def _around(self, time: float) -> list[tuple]:
        """The outputs near a time that say where it breaks, as (output, its time, how much it
        counts); the shares add up to 1. Between outputs a stretch of a crest that starts to
        break in one of them so grows, and one that stops fades, instead of being there at
        once: over a step of the outputs, or two where these are close."""
        last = self._before(time)
        k = int(np.searchsorted(self.outputs, last + 1e-9)) - 1
        now = self._output(last)
        step = self._output_step()
        if not self.session.data.smooth or step <= 0:
            return [] if now is None else [(now, last, 1.0)]
        wide = min(max(step, period(self._waves())), 2.0 * step)
        found = []
        for ways in (range(k, -1, -1), range(k + 1, len(self.outputs))):
            before = last
            for j in ways:
                own = float(self.outputs[j])
                share = 1.0 - abs(time - own) / wide
                if share <= 1e-6 or abs(own - before) > GAP * step:
                    break
                before = own
                output = self._output(own)
                if output is not None:
                    found.append((output, own, share))
        if not found and now is not None:  # (a long way from the next output)
            found = [(now, last, 1.0)]
        total = sum(share for *_, share in found)
        return [(output, own, share / total) for output, own, share in found]

    def _front(self, time: float) -> Front | None:
        """Where the water breaks at a time, on its way from output to output."""
        from scipy.ndimage import gaussian_filter

        look = self._look()
        if not (look["rollers"] or look["lips"]):
            return None
        cell, shape = self.canvas.cell, self.canvas.shape
        much, ways, total = (np.zeros((*shape, d), np.float32) for d in (1, 2, 1))
        wide = 1.1 * self.finest / cell
        room = int(3.0 * wide + 0.5) + 2  # (as far as it is spread)
        for output, own, share in self._around(time):
            points = output[1][0]
            if not len(points):
                continue
            crest = self._crest_of(own)
            # white water tumbles down the front of a crest, not its back
            front = 0.10 + 0.90 * self._facing_of(own, output, crest)
            values = np.column_stack([front, front[:, None] * crest])
            q = (points + (time - own) * crest - self.canvas.low) / cell - 0.5
            corner = np.floor(q).astype(int)
            part = q - corner
            # only where it breaks
            low = np.maximum(corner.min(axis=0) - room, 0)
            high = np.minimum(corner.max(axis=0) + 2 + room, shape[::-1])
            if (high <= low).any():
                continue
            nx, ny = high - low
            made = np.zeros((ny * nx, 3))
            # (shared among the four cells round each: no jump where one goes over an edge)
            for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):
                x, y = (corner + (i, j) - low).T
                ok = (x >= 0) & (y >= 0) & (x < nx) & (y < ny)
                of_it = (abs(1 - i - part[:, 0]) * abs(1 - j - part[:, 1]))[ok]
                at = (y * nx + x)[ok]
                for d in range(3):
                    made[:, d] += np.bincount(at, of_it * values[ok, d], ny * nx)
            made = made.reshape(ny, nx, 3).astype(np.float32)
            made = gaussian_filter(made, (wide, wide, 0), truncate=3.0, mode="constant")
            there = slice(low[1], high[1]), slice(low[0], high[0])
            # (1 where whole cells break, whatever their size)
            strong = np.clip(2.2 * made[..., :1] * (self.finest / cell) ** 2, 0.0, 1.0)
            much[there] += share * strong
            ways[there] += share * made[..., 1:]
            total[there] += share * made[..., :1]
        # (whole a little before all of the outputs near say so)
        much = np.minimum(1.25 * much, 1.0)
        field = np.concatenate([much, ways / np.maximum(total, 1e-9)], -1)
        if not field[..., 0].any():
            return None
        return Front(tuple(map(float, self.canvas.low)), tuple(map(float, self.canvas.size)), field)

    def _stood(self, time: float):
        """(points, which of them have water) of the free surface at an output."""
        from lagoonviz.core.shoreline import wet_points

        raw, points = self.raw(time)
        if raw is None or not len(points):
            return None, None
        data = raw.point_data
        depth = data.get("WL", data.get("depth"))
        return points, wet_points(data.get("wetdry"), depth, len(points))

    def _drift(self, time: float) -> np.ndarray | None:
        """The water's velocity over the canvas at a time, between two outputs where these
        are drawn between."""
        last = self._before(time)
        now = self._output(last)
        if now is None:
            return None
        u, v = now[0].drift(self.canvas)
        k = int(np.searchsorted(self.outputs, last + 1e-9))
        if self.session.data.smooth and time - last > 1e-6 and k < len(self.outputs):
            after = float(self.outputs[k])
            then = self._output(after) if after - last <= GAP * self._output_step() else None
            if then is not None:
                s = (time - last) / (after - last)
                u1, v1 = then[0].drift(self.canvas)
                u, v = (1 - s) * u + s * u1, (1 - s) * v + s * v1
        return np.stack([u, v], -1).astype(np.float16)

    def _field_between(self, time: float, status) -> np.ndarray | None:
        """Between two outputs, when these are drawn between: the foam of the one before
        carried on, giving way to that of the one after on its way there. (That one has what
        is left of the first by then: it does not fade on its own as well.) Outputs further
        apart than foam lives: it is carried less far than it gets in its life, and stays
        where both have it. None: as at an output."""
        if not self.session.data.smooth:
            return None
        last = self._before(time)
        k = int(np.searchsorted(self.outputs, last + 1e-9))
        if time - last < 1e-6 or k >= len(self.outputs):
            return None
        after = float(self.outputs[k])
        if after - last > GAP * self._output_step():
            return None
        self._collect(last, after)
        fields = []
        for t in (last, after):
            if t not in self._fields:
                made = self._field_at(t, status)
                if made is None:
                    return None
                self._keep_field(t, made)
            fields.append(self._fields[t])
        s = (time - last) / (after - last)
        ends = self._output(last), self._output(after)
        if ends[0] is None or ends[1] is None:  # (one of them has no water)
            return fields[0]
        far = min(self.life / (after - last), 1.0)
        # (to and fro at each output it would swell and shrink: the less they have to do with
        # each other, the less it goes)
        flow = [end[0] for end in ends]
        ahead = self.canvas.carried(fields[0], flow[0], far**2 * (time - last), math.inf)
        back = self.canvas.carried(fields[1], flow[1], far**2 * (time - after), math.inf)
        self._prepare(k + 1)
        field = (1.0 - s) * ahead + s * back
        if far < 1.0:
            np.maximum(field, (1.0 - far) * np.minimum(*fields), out=field)
        return field

    # An output's foam and the places that throw water take longer than a picture between
    # two outputs: made while the pictures before it are drawn, playing does not stop at
    # each output.
    def _prepare(self, k: int) -> None:
        """Have the output ``k`` made in a thread of its own, one at a time."""
        if k >= len(self.outputs) or any(not f.done() for f in self._coming.values()):
            return
        t = float(self.outputs[k])
        if t in self._fields or t in self._coming:
            return
        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor

            self._pool = ThreadPoolExecutor(1, thread_name_prefix="lagoon-foam-ahead")
            self._twin = copy.copy(self)
            for name in ("_flows", "_ticks", "_bodies", "_cuts", "_places", "_throwing"):
                setattr(self._twin, name, OrderedDict(getattr(self, name)))
            for name in ("_thrown", "_pictures", "_fields"):
                setattr(self._twin, name, OrderedDict())
            self._twin._plan = None
        twin = self._twin  # (it rests: nothing is being made)
        for tick, field in self._ticks.items():
            twin._ticks.setdefault(tick, field)
        look = self.strength, self.step, self.lasting
        if twin.lasting != self.lasting:
            twin._ticks.clear()
            twin._ticks.update(self._ticks)
        if (twin.strength, twin.step, twin.lasting) != look:
            twin.strength, twin.step, twin.lasting = look
            twin._places.clear()
        self._coming.clear()  # (made, and never asked for: the time went elsewhere)

        last = float(self.outputs[k - 1])
        spray = self._look()["spray"]

        def make():
            field, flow = twin._field_at(t, None), twin._output(t)
            if field is None or not spray:
                return field, flow, None, {}, look
            twin._thrown.clear()
            twin._throws(last, t, t)  # (the way to it: what is seen first)
            return field, flow, twin._sources(t), dict(twin._thrown), look

        self._coming[t] = self._pool.submit(make)

    def _collect(self, *outputs: float) -> None:
        """Take what was made of these outputs (waiting for what is on its way)."""
        for t in outputs:
            future = self._coming.pop(t, None)
            if future is None:
                continue
            try:
                field, flow, places, thrown, look = future.result()
            except Exception:  # noqa: BLE001 (made here then, and what is wrong said)
                continue
            if field is None or flow is None:
                continue
            if look[2] != self.lasting:
                continue
            self._keep_field(t, field)
            self._keep(round(t, 9), flow)
            if places is not None and look[:2] == (self.strength, self.step):
                self._places[t] = places
                self._thrown.update(thrown)

    def _keep_field(self, output: float, field: np.ndarray) -> None:
        self._fields[output] = field
        while len(self._fields) > FIELDS_KEPT:
            self._fields.popitem(last=False)

    def _field_at(self, time: float, status) -> np.ndarray | None:
        output = self._before(time)
        now = self._output(output)
        if self.canvas is None:
            return None
        if now is None:  # an output without water: nothing on it
            return self.canvas.empty()
        k = max(int(math.floor(time / self.tick + 1e-9)), self._first_tick)
        t0 = k * self.tick
        field = self._at_tick(k, status)
        if time > t0:
            field = self.canvas.carried(field, now[0], time - t0, self.lasts)
        else:
            field = field.copy()
        stops = self._stops(t0, output)
        if stops:
            self._came(field, t0, stops)
        else:  # what breaks and splashes right now
            self._paint_breaking(field, now, now, 0.0)
        return field
