# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Vertical profiles read from the 3D outputs of a finished run (no Qt, no GPU).

At places (x, y) the values over the height, from the bed to the water's surface, at every
output: the velocity profile of a river, under a wave, behind a pier. They are taken at the
grid's own levels; in CFD only in the water, with its edge where the level set crosses it.

* :func:`sample` reads them, :func:`write` keeps them in the case's ``LAGOON_Profiles`` folder;
* :class:`VerticalSet` is such a file, :meth:`VerticalSet.curve` what is drawn of a place: a
  moment or the mean over a time window, over the height, the height above the bed or the share
  of the depth;
* :func:`log_fit` is the logarithmic law of the wall through the lower part of a profile.
"""

from __future__ import annotations

import math
import os
import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lagoonviz.core.data import cuts, origin

FOLDER = "LAGOON_Profiles"
#: what heights are counted from, as offered
HEIGHTS = ("z", "above the bed", "share of the depth")
#: when
NOW, MEAN = WHEN = ("the time shown", "mean over time")
#: von Karman's constant
KAPPA = 0.41
#: points of a fit at least, and the r2 below which a profile is called not logarithmic
FEWEST, LEAST = 3, 0.8

#: the parts of a velocity, in the order they are offered: name -> (label, unit)
PARTS = {
    "along": ("Velocity along the flow", "m/s"),
    "across": ("Velocity across the flow", "m/s"),
    "w": ("Velocity upwards, w", "m/s"),
    "speed": ("Speed", "m/s"),
    "u": ("Velocity in x, u", "m/s"),
    "v": ("Velocity in y, v", "m/s"),
}
#: other values by their own names
OTHERS = {
    "pressure": ("Pressure", "Pa"),
    "kin": ("Turbulent energy k", "m²/s²"),
    "eps": ("Dissipation ε", "m²/s³"),
    "epsilon": ("Dissipation ε", "m²/s³"),
    "omega": ("Turbulent frequency ω", "1/s"),
    "eddyv": ("Eddy viscosity", "m²/s"),
}


def called(name: str) -> tuple[str, str]:
    """(label, unit) of a value."""
    return PARTS.get(name) or OTHERS.get(name) or (name, "")


# ======================================================================== reading
def sources(case) -> list:
    """The outputs of a case profiles can be read from, the one taken unless asked first."""
    from lagoonviz.core.sampling import sources as of

    return of(case, volume=True)


def variables_of(dataset) -> list[str]:
    """What can be read: the level set and the like, which say where the water is, not."""
    told = ("phi", "VOF", "topo", "solid", "elevation", "eta")
    return [n for n, c in dataset.components.items() if c in (1, 3) and n not in told]


def usual_variables(dataset) -> list[str]:
    return [n for n in ("velocity", "pressure", "kin") if n in variables_of(dataset)]


class _Reader:
    """The columns of water at places, output by output."""

    def __init__(self, dataset, places: np.ndarray, variables, wet: float) -> None:
        from lagoonviz.core.sampling import _level

        self.dataset, self.places, self.wet = dataset, places, wet
        known = variables_of(dataset)
        wanted = usual_variables(dataset) if variables is None else list(variables)
        unknown = [v for v in wanted if v not in known]
        if unknown:
            raise ValueError(f"{dataset.label} has no {', '.join(unknown)}")
        if not wanted:
            raise ValueError("no variable to read")
        self.wanted = wanted
        own = dataset.components
        self.level = _level(dataset)  # None: the grid ends at the water's surface
        self.solids = [n for n in ("topo", "solid") if own.get(n) == 1 and self.level]
        self.arrays = [*wanted, *([self.level[0]] if self.level else []), *self.solids]
        low, high, size = _extent(dataset)
        #: short lines beginning at the places, towards the middle (so that those on the rim
        #: lie in the grid)
        self.cuts = []
        for place in places:
            way = 0.5 * (low + high) - place
            far = float(np.hypot(*way))
            way = way / far if far > size else np.array([1.0, 0.3]) / math.hypot(1.0, 0.3)
            self.cuts.append((cuts.line([place, place + 0.25 * size * way]), way, 0.25 * size))

    def fetch(self, index: int) -> list:
        """What is read of an output (in any thread): (heights, values) of each place."""
        meshes = self.dataset.read_cuts(index, [c for c, _way, _long in self.cuts], self.arrays)
        found = []
        for place, (_cut, way, long), mesh in zip(self.places, self.cuts, meshes, strict=True):
            found.append(self._column(mesh, place, way, long))
        return found

    def _column(self, mesh, place, way, long):
        """The grid's levels in the cut, a hair from where it begins."""
        edges = mesh.outlines
        if edges is None or not len(edges) or not mesh.n_triangles:
            return None
        s = (mesh.points[:, :2].astype(np.float64) - place) @ way
        at = max(1e-4 * long, 4 * float(np.spacing(np.float32(np.abs(place).max() + 1.0))))
        a, b = np.asarray(edges[:, 0], np.int64), np.asarray(edges[:, 1], np.int64)
        over = (s[a] <= at) != (s[b] <= at)
        if not over.any():
            return None
        a, b = a[over], b[over]
        t = (at - s[a]) / (s[b] - s[a])

        def mixed(values):
            values = np.asarray(values, np.float64)
            w = t[:, None] if values.ndim == 2 else t
            return values[a] * (1 - w) + values[b] * w

        z = mixed(mesh.points[:, 2])
        order = np.argsort(z, kind="stable")
        # (a level once, where pieces of the grid meet or overlap)
        high = z[order]
        once = np.append(True, np.diff(high) > 1e-5 * max(float(np.ptp(high)), 1e-9))
        order = order[once]
        z = z[order]
        values = {n: mixed(mesh.point_data[n])[order] for n in self.wanted}
        if self.level is not None:
            z, values = self._in_water(z, values, mixed, mesh, order)
        if len(z) < 2 or z[-1] - z[0] <= self.wet:
            return None
        return z, values

    def _in_water(self, z, values, mixed, mesh, order):
        """The part of a column in the water, its edges where the level set crosses them;
        between two parts of water (an overturning wave) no values."""
        name, level = self.level
        f = mixed(mesh.point_data[name])[order] - level
        for solid in self.solids:
            other = mixed(mesh.point_data[solid])[order]
            f = np.minimum(f, other) if name == "phi" else np.where(other < 0, -0.5, f)
        inside = f > 0
        if not inside.any():
            return z[:0], values
        k = np.flatnonzero(inside[:-1] != inside[1:])
        t = f[k] / (f[k] - f[k + 1])
        everywhere = np.concatenate([z, z[k] * (1 - t) + z[k + 1] * t])
        keep = np.concatenate([inside, np.ones(len(k), bool)])
        row = np.argsort(everywhere, kind="stable")
        first, last = np.flatnonzero(keep[row])[[0, -1]]
        row = row[first : last + 1]
        out = {}
        for n, v in values.items():
            w = t[:, None] if v.ndim == 2 else t
            v = np.concatenate([v, v[k] * (1 - w) + v[k + 1] * w])
            v[~keep] = np.nan
            out[n] = v[row]
        return everywhere[row], out


def _extent(dataset) -> tuple[np.ndarray, np.ndarray, float]:
    """The lower and the upper corner seen from above and the usual size of a cell."""
    mesh = dataset.read(len(dataset.frames) // 2, [])
    plan = mesh.points[:, :2].astype(np.float64)
    if not len(plan) or not mesh.n_triangles:
        raise ValueError(f"{dataset.label} has nothing at its middle output")
    low, high = plan.min(axis=0), plan.max(axis=0)
    t = np.asarray(mesh.triangles[:: max(mesh.n_triangles // 50_000, 1)], np.int64)
    sides = np.abs(plan[t[:, [1, 2, 0]]] - plan[t]).reshape(-1, 2)
    small = 1e-5 * max(float((high - low).max()), 1e-12)
    usual = [float(np.median(d[d > small])) for d in sides.T if (d > small).any()]
    return low, high, min(usual, default=float((high - low).max()))


@dataclass
class Sample:
    """What was read, (outputs, places, levels[, 3]), NaN where there is none."""

    times: np.ndarray
    points: np.ndarray  # (n, 2), in the coordinates of the files
    z: np.ndarray
    values: dict[str, np.ndarray]
    solver: str = ""
    label: str = ""
    notes: list[str] = field(default_factory=list)


def sample(dataset, times, recipe, progress=None, where=origin.NONE, wet: float = 0.01) -> Sample:
    """Read a recipe's places from every output of a volume (``times``: the time of each)."""
    from lagoonviz.core.sampling import READERS

    times = np.asarray(times, np.float64)
    places = where.points(np.asarray(recipe.points, np.float64)[:, :2])
    reader = _Reader(dataset, places, recipe.variables, wet)
    count = min(len(dataset.frames), len(times))
    found = []
    with ThreadPoolExecutor(READERS, thread_name_prefix="lagoon-profiles") as pool:
        ahead: deque = deque()
        try:
            for k in range(count):
                while len(ahead) < 2 * READERS and k + len(ahead) < count:
                    ahead.append(pool.submit(reader.fetch, k + len(ahead)))
                if progress is not None:
                    progress(k / count, f"Output {k + 1} of {count}")
                found.append(ahead.popleft().result())
        finally:  # (cancelled, or an output that does not read)
            for waiting in ahead:
                waiting.cancel()
    if progress is not None:
        progress(1.0, "Written")
    levels = max((len(c[0]) for row in found for c in row if c is not None), default=0)
    if not levels:
        raise ValueError("the places lie outside the output or are never in the water")
    shape = (count, len(places), levels)
    z = np.full(shape, np.nan, np.float32)
    values = {
        n: np.full((*shape, 3) if dataset.components[n] == 3 else shape, np.nan, np.float32)
        for n in reader.wanted
    }
    for k, row in enumerate(found):
        for p, column in enumerate(row):
            if column is not None:
                n = len(column[0])
                z[k, p, :n] = column[0]
                for name, one in column[1].items():
                    values[name][k, p, :n] = one
    never = np.flatnonzero(~np.isfinite(z).any(axis=(0, 2)))
    notes = []
    if len(never):
        numbers = ", ".join(f"P{k + 1}" for k in never)
        notes.append(f"{numbers}: outside the output or never in the water")
    shown = places + where.shift
    return Sample(times[:count], shown, z, values, dataset.solver, dataset.label, notes)


def write(recipe, found: Sample, folder: Path) -> Path:
    """Keep profiles in the case folder (written beside, then put in place)."""
    from lagoonviz.core.sampling import file_of

    path = file_of(folder, recipe, found.solver)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as handle:
        np.savez_compressed(
            handle,
            times=found.times,
            points=found.points,
            z=found.z,
            recipe=np.array(recipe.text()),
            label=np.array(found.label),
            solver=np.array(found.solver),
            **{f"v_{n}": v for n, v in found.values.items()},
        )
    os.replace(part, path)
    return path


# ======================================================================== what is drawn
@dataclass
class Fit:
    """The law of the wall, u = u*/kappa ln(h / z0), through the lower part of a profile."""

    shear: float  # u* [m/s]
    rough: float  # z0 [m]
    right: float  # r2
    top: float  # height above the bed up to which it was fitted [m]

    def at(self, above: np.ndarray) -> np.ndarray:
        return self.shear / KAPPA * np.log(np.asarray(above) / self.rough)

    def text(self) -> str:
        return f"u* = {self.shear:.3g} m/s, z0 = {1000 * self.rough:.3g} mm"


@dataclass
class Curve:
    """A profile at a place: ``values`` over ``heights`` (counted as asked)."""

    number: int  # of the place, from 1
    place: tuple[float, float]
    heights: np.ndarray
    values: np.ndarray
    above: np.ndarray  # the heights above the bed [m], whatever they are counted from
    low: np.ndarray | None = None
    high: np.ndarray | None = None
    mean: float = math.nan  # over the depth
    bed: float = math.nan  # z of the lowest and the highest point
    top: float = math.nan
    fit: Fit | None = None
    #: the same place in another run, and what was measured there: (heights, values)
    other: tuple[np.ndarray, np.ndarray] | None = None
    measured: tuple[np.ndarray, np.ndarray] | None = None

    def fitted(self, count: int = 60) -> tuple[np.ndarray, np.ndarray] | None:
        """(heights, values) of the fit to draw, from near the bed up to where it was made."""
        if self.fit is None:
            return None
        lowest = max(self.fit.rough, 1e-3 * self.fit.top)
        if lowest >= self.fit.top:
            return None
        above = np.geomspace(lowest, self.fit.top, count)
        k = np.isfinite(self.above) & np.isfinite(self.heights)
        slope = np.ptp(self.heights[k]) / max(float(np.ptp(self.above[k])), 1e-12)
        foot = float(self.heights[k][0] - slope * self.above[k][0])
        return foot + slope * above, self.fit.at(above)


def log_fit(above, values, up_to: float, depth: float) -> Fit | None:
    """Fitted to the points between the bed and ``up_to`` (a share of the depth); None: too few
    of them, or no profile that grows with the height."""
    above, values = np.asarray(above, np.float64), np.asarray(values, np.float64)
    use = np.isfinite(above) & np.isfinite(values)
    use &= (above > 1e-4 * depth) & (above <= up_to * depth * (1 + 1e-9))
    if use.sum() < FEWEST:
        return None
    x, y = np.log(above[use]), values[use]
    if np.ptp(x) <= 0:
        return None
    if y.min() < 0 < y.max():  # (water that turns back near the bed)
        return None
    sign = -1.0 if y.mean() < 0 else 1.0
    slope, start = np.polyfit(x, sign * y, 1)
    if slope <= 0:
        return None
    rough = math.exp(min(-start / slope, 50.0))
    if not 0 < rough < float(above[use].max()):
        return None
    left = float(((sign * y - slope * x - start) ** 2).sum())
    spread = float(((y - y.mean()) ** 2).sum())
    right = 1.0 - left / spread if spread > 0 else 0.0
    if right < LEAST:
        return None
    return Fit(sign * KAPPA * slope, rough, right, float(above[use].max()))


class VerticalSet:
    """Profiles kept in their file."""

    def __init__(self, key: str, path: Path) -> None:
        from lagoonviz.core.sampling import Recipe

        self.key, self.file = key, Path(path)
        with np.load(self.file, allow_pickle=False) as found:
            self.times = np.asarray(found["times"], np.float64)
            written = np.asarray(found["points"], np.float64).reshape(-1, 2)
            self.points = origin.of(self.file).points(written)
            self.z = np.asarray(found["z"], np.float64)
            self.recipe = Recipe.read(str(found["recipe"]))
            self.values = {k[2:]: np.asarray(found[k]) for k in found.files if k.startswith("v_")}
            self.solver, self.made_from = str(found["solver"]), str(found["label"])
        if self.z.shape[:2] != (len(self.times), len(self.points)) or not self.values:
            raise ValueError(f"{self.file.name}: not whole")
        self._ways: np.ndarray | None = None
        self._kept: dict = {}

    @property
    def name(self) -> str:
        return self.recipe.name or self.file.stem

    @property
    def label(self) -> str:
        places = f"{len(self.points)} place{'s' if len(self.points) != 1 else ''}"
        return f"{self.solver} {self.name} ({places}, {len(self.times)} times, LAGOON)"

    def shows(self) -> list[str]:
        """The names of what it can show."""
        found = list(PARTS) if "velocity" in self.values else []
        for name, one in self.values.items():
            if name != "velocity":
                found += [f"{name}.{c}" for c in "xyz"] if one.ndim == 4 else [name]
        return found

    def chosen(self, shown: str = "") -> str:
        known = self.shows()
        return shown if shown in known else known[0]

    def index_at(self, time: float) -> int:
        """The output nearest to a time."""
        return int(np.abs(self.times - float(time)).argmin())

    def ways(self) -> np.ndarray:
        """(n, 2) the way the water flows at each place: that of the mean flow, under waves
        that in which it goes to and fro (towards +x, or +y)."""
        if self._ways is None:
            flow = np.asarray(self.values["velocity"], np.float64)[..., :2]
            self._ways = np.tile([1.0, 0.0], (len(self.points), 1))
            for p in range(len(self.points)):
                one = flow[:, p].reshape(-1, 2)
                one = one[np.isfinite(one).all(axis=1)]
                if not len(one):
                    continue
                mean, whole = one.mean(axis=0), math.sqrt(float((one**2).sum(axis=1).mean()))
                if whole < 1e-12:
                    continue
                way = mean
                if np.hypot(*mean) < 0.3 * whole:
                    _, vectors = np.linalg.eigh(one.T @ one)
                    way = vectors[:, 1]
                    way = way * (np.sign(way[np.abs(way).argmax()]) or 1.0)
                self._ways[p] = way / np.hypot(*way)
        return self._ways

    def table(self, place: int, shown: str = "") -> np.ndarray:
        """(times, levels) of a value at a place (counted from 0)."""
        shown = self.chosen(shown)
        if shown in self.values:
            return np.asarray(self.values[shown][:, place], np.float64)
        if shown in PARTS:
            flow = np.asarray(self.values["velocity"][:, place], np.float64)
            if shown == "speed":
                return np.linalg.norm(flow, axis=-1)
            if shown in ("u", "v", "w"):
                return flow[..., "uvw".index(shown)]
            a, b = self.ways()[place]
            way = (a, b) if shown == "along" else (-b, a)
            return flow[..., 0] * way[0] + flow[..., 1] * way[1]
        name, _, part = shown.rpartition(".")
        return np.asarray(self.values[name][:, place, :, "xyz".index(part)], np.float64)

    def heights(self, place: int, counted: str = HEIGHTS[0]) -> np.ndarray:
        """(times, levels) the heights at a place, counted from 0, the bed, or as a share."""
        z = self.z[:, place]
        if counted == HEIGHTS[0]:
            return z
        foot, top = self.ends(place)
        above = z - foot[:, None]
        if counted == HEIGHTS[1]:
            return above
        return above / np.maximum(top - foot, 1e-12)[:, None]

    def ends(self, place: int) -> tuple[np.ndarray, np.ndarray]:
        """(times,) z of the bed and of the surface at a place, NaN while it is dry."""
        z = self.z[:, place]
        there = np.isfinite(z)
        low = np.where(there, z, np.inf).min(axis=1)
        high = np.where(there, z, -np.inf).max(axis=1)
        dry = ~there.any(axis=1)
        return np.where(dry, np.nan, low), np.where(dry, np.nan, high)

    def depth(self) -> float:
        """The usual depth of the deepest place."""
        depths = []
        for p in range(len(self.points)):
            foot, top = self.ends(p)
            if np.isfinite(top).any():
                depths.append(float(np.nanmedian(top - foot)))
        return max(depths, default=1.0)

    def range_of_heights(self, counted: str) -> tuple[float, float]:
        """The lowest and the highest height of the run at all places."""
        key = ("heights", counted)
        if key not in self._kept:
            every = np.concatenate([self.heights(p, counted) for p in range(len(self.points))])
            self._kept[key] = (float(np.nanmin(every)), float(np.nanmax(every)))
        return self._kept[key]

    def extremes(self, shown: str = "") -> tuple[float, float]:
        """The lowest and the highest value of the run at all places."""
        shown = self.chosen(shown)
        key = ("extremes", shown)
        if key not in self._kept:
            every = np.concatenate([self.table(p, shown).ravel() for p in range(len(self.points))])
            every = every[np.isfinite(every)]
            self._kept[key] = (float(every.min()), float(every.max())) if len(every) else (0.0, 1.0)
        return self._kept[key]

    def over_time(self, place: int, shown: str, counted: str, start: float, end: float):
        """(heights, mean, lowest, highest) over the outputs from ``start`` to ``end``, at the
        levels of the deepest of them; a mean of the times with water there. None: dry."""
        shown = self.chosen(shown)
        key = (place, shown, counted, float(start), float(end))
        if key in self._kept:
            return self._kept[key]
        size = 1e-9 * max(abs(start), abs(end), 1.0)
        rows = np.flatnonzero((self.times >= start - size) & (self.times <= end + size))
        heights, values = self.heights(place, counted), self.table(place, shown)
        foot, top = self.ends(place)
        rows = rows[np.isfinite(top[rows])]
        found = None
        if len(rows):
            deepest = rows[int(np.nanargmax((top - foot)[rows]))]
            there = np.isfinite(heights[deepest])
            levels = heights[deepest][there]
            if counted == HEIGHTS[0]:  # (a bed that was lower at another time)
                lowest = float(np.nanmin(heights[rows]))
                if lowest < levels[0] - 1e-3 * np.ptp(levels):
                    levels = np.append(lowest, levels)
            every = np.full((len(rows), len(levels)), np.nan)
            for n, k in enumerate(rows):
                fine = np.isfinite(heights[k])
                every[n] = np.interp(levels, heights[k][fine], values[k][fine], np.nan, np.nan)
            some = np.isfinite(every)
            count = some.sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = np.where(some, every, 0.0).sum(axis=0) / count
            low = np.where(some, every, np.inf).min(axis=0)
            high = np.where(some, every, -np.inf).max(axis=0)
            none = count == 0
            found = levels, mean, np.where(none, np.nan, low), np.where(none, np.nan, high)
        if len(self._kept) > 400:
            self._kept.clear()
        self._kept[key] = found
        return found

    def curve(
        self,
        place: int,
        shown: str = "",
        time: float | None = None,
        window: tuple[float, float] | None = None,
        counted: str = HEIGHTS[0],
        band: bool = False,
        fit: float = 0.0,
    ) -> Curve | None:
        """What is drawn of a place: at a ``time``, or without one the mean over the
        ``window`` (default the run). ``fit``: the share of the depth up to which the
        logarithmic law is fitted (0: none). None: no water there."""
        shown = self.chosen(shown)
        window = window or (float(self.times[0]), float(self.times[-1]))
        over = None
        if time is None or band:
            over = self.over_time(place, shown, counted, *window)
        foot, top = self.ends(place)
        if time is not None:
            k = self.index_at(time)
            if not np.isfinite(top[k]):
                return None
            there = np.isfinite(self.z[k, place])
            heights = self.heights(place, counted)[k][there]
            values = self.table(place, shown)[k][there]
            bed, surface = float(foot[k]), float(top[k])
        else:
            if over is None:
                return None
            heights, values = over[0], over[1]
            size = 1e-9 * max(abs(window[0]), abs(window[1]), 1.0)
            inside = (self.times >= window[0] - size) & (self.times <= window[1] + size)
            bed, surface = float(np.nanmean(foot[inside])), float(np.nanmean(top[inside]))
        depth = surface - bed
        above = heights
        if counted == HEIGHTS[0]:
            above = heights - bed
        elif counted == HEIGHTS[2]:
            above = heights * depth
        made = Curve(
            place + 1, tuple(self.points[place]), heights, values, above, bed=bed, top=surface
        )
        fine = np.isfinite(values)
        if fine.sum() > 1:
            h, v = above[fine], values[fine]
            made.mean = float((0.5 * (v[1:] + v[:-1]) * np.diff(h)).sum() / max(np.ptp(h), 1e-12))
        if band and over is not None:
            there = np.isfinite(over[2])
            low = np.interp(heights, over[0][there], over[2][there], np.nan, np.nan)
            high = np.interp(heights, over[0][there], over[3][there], np.nan, np.nan)
            made.low, made.high = np.fmin(low, values), np.fmax(high, values)
        if fit > 0 and shown in ("along", "speed", "u", "v"):
            made.fit = log_fit(above, values, fit, depth)
        return made


def find(case_dir: Path) -> dict[str, VerticalSet]:
    """The profiles kept in a case folder, by key."""
    found: dict[str, VerticalSet] = {}
    where = Path(case_dir) / FOLDER
    if where.is_dir():
        for path in sorted(where.glob("*.npz")):
            key = "profiles_" + re.sub(r"[^a-z0-9]+", "_", path.stem.lower()).strip("_")
            while key in found:  # (names that differ in signs only)
                key += "_"
            try:
                found[key] = VerticalSet(key, path)
            except (OSError, ValueError, KeyError, EOFError):
                continue  # (not whole, or of another make)
    return found
