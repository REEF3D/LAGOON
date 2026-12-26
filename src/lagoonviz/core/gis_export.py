# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Maps of a run for QGIS, ArcGIS and other GIS.

Every map is worked out on the pixels of a north-up raster in the coordinate system asked
for (:class:`Raster`): the model may be turned, curvilinear or refined, and all solvers are
taken alike, CFD's water laid over its bed (:mod:`lagoonviz.core.difference`). Of an output,
or over the whole run (the highest of every pixel), written as GeoTIFF. Of the same rasters

- the area under water, in one or by depth, and the land that was dry at first, as polygons;
- contour lines of the bed;
- the gauges, and the lines and areas of sections and discharges placed after the run

go into one GeoPackage, on request also into shapefiles (:mod:`lagoonviz.core.geo.write`).

Heights (water level, bed) are in the case's vertical datum: the model's z = 0 lies
``z_offset`` above it.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from lagoon_format.geo import Georef, epsg_code

from lagoonviz.core.colormaps import lut
from lagoonviz.core.data.mesh import SurfaceMesh
from lagoonviz.core.geo.crs import is_geographic, is_known, transformer
from lagoonviz.core.geo.layers import Layer, write_geopackage, write_shapefile
from lagoonviz.core.geo.plan import Finder, grid_over
from lagoonviz.core.geo.write import geotiff, qgis_style
from lagoonviz.core.outlines import Field
from lagoonviz.core.statistics import (
    WET_DEPTH,
    depth_names,
    depth_of,
    uncertain,
    water_level,
    wet_share,
)

#: when: the output at a time, each output of a span, or the whole run in one map
NOW, EACH, RUN = "the time shown", "every output", "the whole run"
WHEN = (NOW, RUN, EACH)
#: more pixels than this are not made (the pixel is enlarged, or it is refused)
MOST_PIXELS = 25_000_000
#: nor than this without being asked for a pixel's size
USUAL_PIXELS = 9_000_000

#: a map's name -> (what it is, unit), of an output
WATER = {
    "depth": ("Water depth", "m"),
    "level": ("Water level", "m"),
    "speed": ("Speed", "m/s"),
    "velocity": ("Velocity, east and north", "m/s"),
    "depth_speed": ("Depth times speed", "m2/s"),
}
#: over the whole run
HIGHEST = {
    "max_depth": ("Greatest depth", "m"),
    "max_level": ("Highest water level", "m"),
    "max_speed": ("Highest speed", "m/s"),
    "max_depth_speed": ("Greatest depth times speed", "m2/s"),
    "first_wet": ("First under water", "s"),
    "wet_duration": ("Time under water", "s"),
    "wave_height": ("Significant wave height", "m"),
}
BED = {"bed": ("Bed", "m")}
#: those taken unless asked for others
USUAL = {
    NOW: ("depth", "level", "speed", "bed"),
    EACH: ("depth", "level", "speed", "bed"),
    RUN: ("max_depth", "max_level", "max_speed", "first_wet", "bed"),
}

#: the colours of a map in QGIS (others: viridis)
COLOURS = {"depth": "ocean", "bed": "sand", "speed": "rainbow", "depth_speed": "rainbow"}

Progress = Callable[[float, str], None]


# ======================================================================== what there is
def sources(case) -> list:
    """The outputs of a case maps can be made of, the water first."""
    from lagoonviz.core import difference

    return [d for d in difference.sources(case) if d.role != "bed"]


def bed_of(case, dataset=None):
    """The bed that goes with an output, or None."""
    beds = [d for d in case.datasets.values() if d.role == "bed" and len(d.frames)]
    own = [d for d in beds if dataset is not None and d.solver == dataset.solver]
    return next(iter(own or beds), None)


def offered(case, dataset, when: str = NOW) -> dict[str, tuple[str, str]]:
    """The maps that can be made: name -> (what it is, unit)."""
    found: dict[str, tuple[str, str]] = {}
    bed = bed_of(case, dataset) if case is not None else None
    if dataset is not None:
        parts = dataset.components
        depth = _has_depth(dataset, bed)
        flows = parts.get("velocity") == 3
        water = dataset.role != "seastate"
        needs = {
            "depth": depth, "level": water, "speed": flows, "velocity": flows,
            "depth_speed": depth and flows, "first_wet": depth, "wet_duration": depth,
            "wave_height": water,
        }  # fmt: skip
        listed = HIGHEST if when == RUN else WATER
        found = {n: t for n, t in listed.items() if needs[n.removeprefix("max_")]}
        if when != RUN:
            hidden = {"velocity", "wetdry", "WL", "waterlevel", "wet", "ever_wet"}
            hidden |= {"depth"} if depth else set()
            hidden |= {"bed", "covered", "elevation"} if dataset.role == "amr" else set()
            for name, count in parts.items():
                if count == 1 and name not in hidden and name not in found:
                    found[name] = (name, "")
        if dataset.solver not in ("SFLOW", "SEASTATE"):  # (what a surface output has)
            for name in ("speed", "velocity", "max_speed"):
                if name in found:
                    what, unit = found[name]
                    what = what.partition(",")
                    found[name] = (f"{what[0]} at the surface{what[1]}{what[2]}", unit)
    if bed is not None:
        found |= BED
    return found


def _has_depth(dataset, bed) -> bool:
    if dataset.role == "seastate":
        return bool(depth_names(dataset))
    if depth_names(dataset) or dataset.role in ("volume", "water_surface"):
        return True
    return bed is not None


# ======================================================================== the pixels
class Raster:
    """The pixels of the maps, and where they lie in the model.

    ``place``: a :class:`Georef` of the model's own coordinates (its ``crs`` may be not known),
    ``crs``: that of the maps, ``cell``: a pixel's size [m], ``most``: pixels it may have (it
    is made coarser)."""

    def __init__(
        self, plan: np.ndarray, place: Georef, crs: str, cell: float, most: int = 0
    ) -> None:
        self.place, self.crs = place, crs
        own = place.crs
        same = crs == own or not crs or own == UNKNOWN
        self._out = (lambda x, y: (x, y)) if same else transformer(own, crs)
        self._in = (lambda x, y: (x, y)) if same else transformer(crs, own)
        x, y = self.to_map(plan[:, 0], plan[:, 1])
        size = (cell, cell)
        if crs and is_geographic(crs):
            middle = np.radians(0.5 * (float(np.min(y)) + float(np.max(y))))
            size = (cell / (111_320.0 * max(float(np.cos(middle)), 1e-6)), cell / 110_574.0)
        self.grid = grid_over(x, y, crs, *size, most)
        self.finder = Finder(self.grid)
        self.cell = cell * self.grid.dx / size[0]
        self.rows, self.columns = self.grid.rows, self.grid.cols
        self.count = self.rows * self.columns
        #: how a vector of the model is turned to the map's east and north
        c, d = plan.mean(axis=0), 0.5 * cell
        ends = np.array(self.to_map(c[0] + np.array([-d, d]), c[1] + np.zeros(2)))
        way = (ends[:, 1] - ends[:, 0]) / np.array([self.grid.dx, self.grid.dy])
        self.turn = float(np.arctan2(way[1], way[0]))
        self._of: tuple | None = None

    @property
    def inside(self) -> np.ndarray:
        """The numbers of the pixels with a value."""
        return self.finder.at

    def to_map(self, x, y):
        """The model's own coordinates to the map's."""
        return self._out(*self.place.to_world(x, y))

    def to_model(self, x, y):
        return self.place.to_model(*self._in(np.asarray(x, float), np.asarray(y, float)))

    def world(self, columns, rows) -> np.ndarray:
        """(n, 2) places in the map of (column, row), whole numbers at pixels' corners."""
        x = self.grid.west + np.asarray(columns, float) * self.grid.dx
        y = self.grid.north - np.asarray(rows, float) * self.grid.dy
        return np.stack([x, y], axis=-1)

    def look(self, mesh: SurfaceMesh) -> None:
        """Find the pixels' middles in a surface (of several over each other in the highest);
        as before while its grid stays."""
        plan, known = mesh.points[:, :2], self._of
        if known is not None and known[1] == len(mesh.triangles) and (
            known[0].shape == plan.shape and np.array_equal(known[0], plan)
        ):  # fmt: skip
            return
        x, y = self.to_map(plan[:, 0].astype(np.float64), plan[:, 1].astype(np.float64))
        self.finder.look(self.grid.pixels(x, y), mesh.triangles, mesh.points[:, 2])
        self._of = (plan.copy(), len(mesh.triangles))

    def values(self, field_values, use=None) -> np.ndarray:
        """An array of the surface at the pixels inside: between the points that have a
        value (and lie in ``use``); NaN with none."""
        v = np.asarray(field_values, np.float64)
        ok = np.isfinite(v) if v.ndim == 1 else np.isfinite(v).all(axis=1)
        if use is not None:
            ok &= use
        if ok.all():
            return np.einsum("ij,ij...->i...", self.finder.weights, v[self.finder.nodes])
        share = self.finder.weights * ok[self.finder.nodes]
        total = share.sum(axis=1)
        v = np.where(ok if v.ndim == 1 else ok[:, None], v, 0.0)
        out = np.einsum("ij,ij...->i...", share, v[self.finder.nodes])
        some = total > 1e-6
        with np.errstate(invalid="ignore", divide="ignore"):
            out = out / (total if v.ndim == 1 else total[:, None])
        out[~some] = np.nan
        return out

    def image(self, values: np.ndarray) -> np.ndarray:
        """Values at the pixels inside as (rows, columns)."""
        out = np.full(self.count, np.nan, np.float32)
        out[self.inside] = values
        return out.reshape(self.rows, self.columns)

    def area(self, ring: np.ndarray) -> float:
        """The area in a ring of the map as the model has it [m2]."""
        x, y = self.to_model(*ring.T)
        x, y = x - x[0], y - y[0]
        return 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


UNKNOWN = "unknown"


# ======================================================================== the water
class Water:
    """The water of an output at the pixels."""

    def __init__(self, dataset, raster: Raster, bed: np.ndarray | None, wet_depth: float) -> None:
        self.dataset, self.raster, self.bed, self.wet_depth = dataset, raster, bed, wet_depth
        self.depths = depth_names(dataset)
        self.share = wet_share(dataset) if self.depths else ()
        self.flows = dataset.components.get("velocity") == 3

    def read(self, index: int, wanted: set[str]) -> dict[str, np.ndarray]:
        """``depth`` (0 where dry; without one NaN), ``wet``, ``level``, ``velocity`` (east,
        north), ``speed``, ``depth_speed`` and the output's own arrays asked for."""
        own = {n for n in wanted if self.dataset.components.get(n) == 1 and n not in WATER}
        arrays = {*self.depths, *self.share, *own, *(["velocity"] if self.flows else [])}
        mesh = self.dataset.read(index, sorted(arrays))
        self.raster.look(mesh)
        at, data = self.raster.values, mesh.point_data
        z = mesh.points[:, 2].astype(np.float64)
        out: dict[str, np.ndarray] = {}
        if self.depths:
            depth = np.nan_to_num(depth_of(mesh, self.depths))
            z = water_level(mesh, depth, self.wet_depth, *(data[n] for n in self.share))
            out["depth"] = np.maximum(at(depth), 0.0)
        elif self.bed is not None and self.dataset.role != "seastate":
            out["depth"] = np.maximum(np.nan_to_num(at(z) - self.bed), 0.0)
        else:
            out["depth"] = np.full(len(self.raster.inside), np.nan)
        known = np.isfinite(out["depth"])
        wet = out["wet"] = ~known | (out["depth"] > self.wet_depth)
        out["level"] = np.where(wet, at(z), np.nan)
        if self.flows:
            flow = at(np.asarray(data["velocity"], float)[:, :2])
            c, s = np.cos(self.raster.turn), np.sin(self.raster.turn)
            flow = flow @ np.array([[c, s], [-s, c]])
            out["velocity"] = np.where(wet[:, None], flow, np.nan)
            out["speed"] = np.where(wet, np.hypot(flow[:, 0], flow[:, 1]), np.nan)
            out["depth_speed"] = out["speed"] * out["depth"]
        for name in own:
            out[name] = np.where(wet, at(np.asarray(data[name], float)), np.nan)
        return out


# ======================================================================== the work
@dataclass
class Order:
    """What is asked for. ``maps``: names of :func:`offered` (None: the usual ones);
    ``depths``: the depths [m] the area under water is divided at (none: undivided);
    ``contours``: a contour line of the bed every so many metres (0: none); ``cell``: a
    pixel [m] (0: the grid's); ``crs``: that of the maps ("": the case's)."""

    folder: Path
    when: str = NOW
    time: float = 0.0
    span: tuple[float, float] | None = None  # of EACH and RUN; None: all
    every: int = 1
    maps: Sequence[str] | None = None
    areas: bool = True
    depths: Sequence[float] = ()
    contours: float = 0.0
    places: bool = True
    cell: float = 0.0
    crs: str = ""
    name: str = ""
    shapefiles: bool = False
    wet_depth: float = WET_DEPTH  # (dry land may keep a film of water as thin)
    write: bool = True  # (no files: the numbers and maps in :class:`Made` alone)


@dataclass
class Made:
    """What was written: the files, how large the rasters are, what to say of them."""

    files: list[Path] = field(default_factory=list)
    rows: int = 0
    columns: int = 0
    cell: float = 0.0
    crs: str = ""
    notes: list[str] = field(default_factory=list)
    #: over the whole run: how much land was flooded
    flooded: Flooded | None = None


@dataclass
class Flooded:
    """The land that was dry at the first output and under water at a later one."""

    area: float  # [m2]
    depth: float  # the greatest on it [m]
    speed: float  # the highest on it [m/s], NaN without velocities
    #: under water at every output, and how much of it was dry at first [m2]
    times: np.ndarray
    water: np.ndarray
    land: np.ndarray
    # ---- for a picture: images of the pixels
    raster: Raster
    deepest: np.ndarray
    bed: np.ndarray | None
    was_dry: np.ndarray  # (land of :attr:`area`)


class Export:
    """A set of maps to make: :meth:`run` reads the outputs and writes the files (it may
    run in a worker thread)."""

    def __init__(
        self,
        order: Order,
        dataset,
        times: np.ndarray,
        place: Georef | None = None,
        bed=None,
        gauges: Layer | None = None,
        lines: Layer | None = None,
        seconds: bool = True,
        case=None,
    ) -> None:
        if order.when not in WHEN:
            raise ValueError(f"{order.when!r} is none of: {', '.join(WHEN)}")
        self.order, self.dataset, self.bed = order, dataset, bed
        self.times = np.asarray(times, np.float64)[: len(dataset.frames)] if dataset else times
        self.place = place or Georef(order.crs or UNKNOWN)
        self.crs = order.crs or ("" if self.place.crs == UNKNOWN else self.place.crs)
        if self.crs and epsg_code(self.crs) is None and not is_known(self.crs):
            raise ValueError(f"{self.crs} is no coordinate system: one is written EPSG:25832")
        self.layers = [x for x in (gauges, lines) if x is not None and x.shapes and order.places]
        self.seconds, self.case = seconds, case
        self.made = Made(crs=self.crs)
        self.offered = offered(case, dataset, order.when)
        wanted = order.maps
        if wanted is None:
            wanted = [n for n in USUAL[order.when] if n in self.offered]
        unknown = [n for n in wanted if n not in self.offered]
        if unknown:
            raise ValueError(f"no map {', '.join(unknown)}: there are {', '.join(self.offered)}")
        self.maps = list(dict.fromkeys(wanted))
        self.outputs = self._outputs()
        #: map -> its lowest and highest value, its files
        self._shown: dict[str, list] = {}

    # ------------------------------------------------------------- what of
    def _outputs(self) -> list[int]:
        order, times = self.order, self.times
        if self.dataset is None or not len(times):
            return []
        if order.when == NOW:
            before = np.flatnonzero(times <= order.time + 1e-6 * max(abs(order.time), 1.0))
            return [int(before[-1]) if len(before) else 0]
        first, last = order.span or (times[0], times[-1])
        chosen = np.flatnonzero((times >= first - 1e-9) & (times <= last + 1e-9))
        if order.when == EACH:
            chosen = chosen[:: max(int(order.every), 1)]
        if not len(chosen):
            raise ValueError(f"no output between {first:g} and {last:g} s")
        return [int(k) for k in chosen]

    @property
    def stem(self) -> str:
        name = self.order.name or "map"
        return re.sub(r"[^\w.-]+", "_", name).strip("_.") or "map"

    def _stamp(self, k: int) -> str:
        """An output's time in a file name, so that names sort by time."""
        if self.order.when != EACH:
            return ""
        if not self.seconds:
            return f"_output{int(self.times[k]):05d}"
        times = self.times[self.outputs]
        gap = float(np.diff(times).min()) if len(times) > 1 else 1.0
        near = [np.abs(np.round(times, d) - times).max() < 0.02 * gap for d in range(4)]
        digits = near.index(True) if any(near) else 3
        wide = len(f"{abs(times).max():.{digits}f}")
        return f"_t{self.times[k]:0{wide}.{digits}f}s"

    def raster(self) -> Raster:
        """The pixels, as asked for or as fine as the grid."""
        of = self.dataset if self.dataset is not None else self.bed
        mesh = of.read(self.outputs[0] if self.outputs else 0, [])
        cell = float(self.order.cell)
        if cell <= 0:
            cell = grid_cell(mesh)
        plan = mesh.points[:, :2].astype(np.float64)
        used = np.zeros(len(plan), bool)
        used[mesh.triangles] = True
        plan = plan[used] if used.any() else plan
        if min(len(np.unique(plan[:, d])) for d in (0, 1)) < 3:
            raise ValueError("a flume one cell across has no map: export a figure or a table")
        found = Raster(plan, self.place, self.crs, cell, 0 if self.order.cell > 0 else USUAL_PIXELS)
        if found.count > 1.1 * MOST_PIXELS:
            raise ValueError(
                f"{found.columns} x {found.rows} pixels: more than "
                f"{MOST_PIXELS // 1_000_000} million, choose a larger one"
            )
        if found.cell > 1.001 * cell:
            self.made.notes.append(
                f"pixels of {found.cell:.3g} m instead of the grid's {cell:g} m, for files not "
                "too large"
            )
        self.made.rows, self.made.columns = found.rows, found.columns
        self.made.cell = float(f"{found.cell:.4g}")
        return found

    # ------------------------------------------------------------- the run of it
    def run(self, progress: Progress | None = None) -> Made:
        tell = progress or (lambda _f, _t: None)
        order = self.order
        folder = Path(order.folder).expanduser()
        if order.write:
            folder.mkdir(parents=True, exist_ok=True)
        self.folder = folder
        tell(0.0, "Laying the pixels")
        raster = self.r = self.raster()
        bed = None
        if self.bed is not None:
            mesh = self.bed.read(self._bed_output(), [])
            raster.look(mesh)
            bed = self.ground = raster.image(raster.values(mesh.points[:, 2]))
        self.layers = list(self.layers)
        if "bed" in self.maps:
            self._write("bed", [bed + self.place.z_offset], raster)
        if order.contours > 0 and bed is not None:
            self._contours(bed + self.place.z_offset, raster)
        areas = Layer(
            "water_area", "polygon", [],
            {"time_s": [], "depth_from": [], "depth_to": [], "area_m2": []},
            "Where there is water" + (" at some time" if order.when == RUN else ""),
        )  # fmt: skip
        if self.dataset is not None:
            mesh = self.dataset.read(self.outputs[0], [])
            raster.look(mesh)
            under = None if bed is None else bed.ravel()[raster.inside]
            self.wet = float(order.wet_depth) + uncertain(mesh, depth_names(self.dataset))
            self.wet = float(f"{self.wet:.3g}")
            water = Water(self.dataset, raster, under, self.wet)
            if order.when == RUN:
                self._whole_run(water, areas, tell)
            else:
                for number, k in enumerate(self.outputs):
                    tell(number / len(self.outputs), f"Output {number + 1} of {len(self.outputs)}")
                    found = water.read(k, set(self.maps))
                    self._output(k, found, areas)
        tell(0.97, "Areas and lines")
        if not order.write:
            tell(1.0, "Done")
            return self.made
        if areas.shapes:
            self.layers.insert(0, areas)
        self._layers()
        self._styles()
        if not self.crs:
            self.made.notes.append(
                "no coordinate system: the files are in the case's own coordinates (set one "
                "here, or for the case in Set-up, Map)"
            )
        elif epsg_code(self.crs) is None:
            self.made.notes.append("a coordinate system without an EPSG code: choose it in the GIS")
        tell(1.0, "Written")
        return self.made

    def _bed_output(self) -> int:
        """The bed's output that goes with the last one of the water (it may change)."""
        times = getattr(self, "bed_times", None)
        if times is None or not len(times) or not self.outputs:
            return len(self.bed.frames) - 1 if self.order.when == RUN else 0
        time = self.times[self.outputs[0 if self.order.when == EACH else -1]]
        return int(np.clip(np.searchsorted(times, time + 1e-6, "right") - 1, 0, len(times) - 1))

    def _output(self, k: int, found: dict, areas: Layer) -> None:
        raster, time = self.r, float(self.times[k])
        for name in self.maps:
            if name == "bed":
                continue
            values = found[name]
            if name == "velocity":
                bands = [raster.image(values[:, d]) for d in (0, 1)]
            else:
                if name == "level":
                    values = values + self.place.z_offset
                if name == "depth":
                    values = np.where(found["wet"], values, np.nan)
                bands = [raster.image(values)]
            self._write(name, bands, raster, self._stamp(k), time)
        if self.order.areas and np.isfinite(found["depth"]).any():
            self._areas(areas, raster.image(found["depth"]), time)

    def _whole_run(self, water: Water, areas: Layer, tell) -> None:
        raster = self.r
        times = self.times[self.outputs]
        edges = np.concatenate([times[:1], 0.5 * (times[1:] + times[:-1]), times[-1:]])
        highest: dict[str, np.ndarray] = {}
        n = raster.count
        first = np.full(n, np.nan)
        lasted = np.zeros(n)
        depth_first = np.full(n, np.nan, np.float32)
        total, squares, seen = np.zeros(n), np.zeros(n), np.zeros(n)
        covered = np.zeros((2, len(self.outputs)))
        waves = "wave_height" in self.maps
        names = {m.removeprefix("max_") for m in self.maps if m.startswith("max_")} | {"depth"}
        if self.order.areas and water.flows:
            names.add("speed")
        for number, k in enumerate(self.outputs):
            tell(0.95 * number / len(self.outputs), f"Output {number + 1} of {len(self.outputs)}")
            found = water.read(k, set())
            at, wet = raster.inside, found["wet"]
            for name in names:
                kept = highest.setdefault(name, np.full(n, np.nan, np.float32))
                kept[at] = np.fmax(kept[at], found[name])
            begin = at[wet]
            first[begin] = np.fmin(first[begin], times[number])
            lasted[begin] += edges[number + 1] - edges[number]
            if number == 0:
                depth_first[at] = found["depth"]
            covered[:, number] = len(begin), np.count_nonzero(depth_first[begin] <= self.wet)
            if waves:
                z = found["level"]
                ok = np.isfinite(z)
                total[at[ok]] += z[ok]
                squares[at[ok]] += z[ok] ** 2
                seen[at[ok]] += 1
        shape = (raster.rows, raster.columns)
        deepest = highest["depth"]
        known = np.isfinite(deepest).any()
        was_wet = np.isfinite(first)
        maps = {f"max_{name}": values for name, values in highest.items()}
        maps["max_depth"] = np.where(was_wet, deepest, np.nan)
        maps["first_wet"] = first
        maps["wet_duration"] = np.where(was_wet, lasted, np.nan)
        if waves:
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = total / seen
                spread = 4.0 * np.sqrt(np.maximum(squares / seen - mean**2, 0.0))
            maps["wave_height"] = np.where(seen > 1, spread, np.nan)
        for name in self.maps:
            if name == "bed":
                continue
            values = maps[name] + (self.place.z_offset if name == "max_level" else 0.0)
            self._write(name, [values.reshape(shape)], raster)
        if len(self.outputs) < 2:
            self.made.notes.append("the run has one output only")
        if not self.order.areas or not known:
            return
        self._areas(areas, deepest.reshape(shape), None)
        # what was dry land at the first output and under water later
        wet = self.wet
        dry_first = wet - depth_first
        land = np.minimum(deepest - wet, dry_first).reshape(shape)
        table = {"area_m2": []}
        flooded = Layer("flooded_land", "polygon", [], table, "Dry at first, then under water")
        parts = Field(land).between(1e-6)
        shape_, area = self._mapped(parts) if parts else ([], 0.0)
        was_dry = land > 0
        pixel = raster.cell**2
        under = self.bed is not None and hasattr(self, "ground")
        self.made.flooded = Flooded(
            area, self._peak(deepest, was_dry, "depth", "m"),
            self._peak(highest.get("speed"), was_dry, "speed", "m/s"),
            times, covered[0] * pixel, covered[1] * pixel,
            raster, maps["max_depth"].reshape(shape), self.ground if under else None, was_dry,
        )  # fmt: skip
        if parts:
            flooded.shapes.append(shape_)
            table["area_m2"].append(area)
            self.layers.append(flooded)

    def _peak(self, values, where: np.ndarray, what: str, unit: str) -> float:
        """The highest on the flooded land; one place far above all others is said."""
        if values is None:
            return float("nan")
        there = values.reshape(where.shape)[where]
        there = there[np.isfinite(there)]
        if not len(there):
            return 0.0 if not where.any() else float("nan")
        most, usual = float(there.max()), float(np.percentile(there, 99.5))
        if usual > 0 and most > 10 * usual:
            self.made.notes.append(
                f"the greatest {what} on the flooded land, {most:.3g} {unit}, is of a few places "
                f"only: 99.5 % of it has less than {usual:.3g} {unit}"
            )
        return most

    # ------------------------------------------------------------- areas and lines
    def _areas(self, layer: Layer, depth: np.ndarray, time: float | None) -> None:
        wet = self.wet
        steps = [wet, *sorted(d for d in self.order.depths if d > wet), np.inf]
        outlines = Field(depth)
        for low, high in zip(steps, steps[1:], strict=False):
            parts = outlines.between(low, high)
            if not parts:
                continue
            shape, area = self._mapped(parts)
            layer.shapes.append(shape)
            for key, value in (("time_s", time), ("depth_from", low), ("depth_to", high),
                               ("area_m2", area)):  # fmt: skip
                layer.table[key].append(value)

    def _mapped(self, parts) -> tuple[list, float]:
        """Polygons in the map's coordinates, and their area together [m2]."""
        shape, area = [], 0.0
        for rings in parts:
            rings = [self.r.world(*ring.T) for ring in rings]
            sizes = [self.r.area(ring) for ring in rings]
            area += sizes[0] - sum(sizes[1:])
            shape.append(rings)
        return shape, float(f"{area:.8g}")

    def _contours(self, bed: np.ndarray, raster: Raster) -> None:
        step = float(self.order.contours)
        low, high = np.nanmin(bed), np.nanmax(bed)
        levels = np.arange(np.ceil(low / step), np.floor(high / step) + 1) * step
        if len(levels) > 500:
            raise ValueError(f"{len(levels)} contour lines: choose a larger step than {step:g} m")
        found = Layer("bed_contours", "line", [], {"height_m": []}, "Contour lines of the bed")
        outlines = Field(bed)
        for level in levels:
            for line in outlines.lines(float(level)):
                found.shapes.append(raster.world(*line.T))
                found.table["height_m"].append(float(f"{level:.10g}"))
        if found.shapes:
            self.layers.append(found)

    # ------------------------------------------------------------- the files
    def _write(self, name: str, bands, raster: Raster, stamp: str = "", time=None) -> None:
        if not self.order.write:
            return
        what, unit = self.offered[name]
        if unit == "s" and not self.seconds:
            unit = "outputs"
        about = {"SOURCE": "REEF3D, exported by LAGOON"}
        of = self.bed if name == "bed" else self.dataset
        if of is not None:
            about["OUTPUT"] = of.label
        if time is not None:
            about["TIME"] = f"{time:.10g}" + (" s" if self.seconds else " (output)")
        elif self.order.when == RUN and name != "bed" and self.outputs:
            ends = self.times[self.outputs[0]], self.times[self.outputs[-1]]
            about["TIME"] = f"{ends[0]:.10g} to {ends[1]:.10g}" + (" s" if self.seconds else "")
        if name in ("level", "max_level", "bed") and self.place.vertical_datum:
            about["VERTICAL_DATUM"] = self.place.vertical_datum
        names = [what]
        if len(bands) == 2:
            names = [f"{what.partition(',')[0]}, {way}" for way in ("east", "north")]
        path = self.folder / f"{self.stem}_{_safe(name)}{stamp}.tif"
        geotiff(path, np.stack(bands), raster.grid, names, unit, about)
        self.made.files.append(path)
        if len(bands) == 1 and np.isfinite(bands[0]).any():
            low, high = float(np.nanmin(bands[0])), float(np.nanmax(bands[0]))
            before = self._shown.setdefault(name, [low, high, []])
            before[0], before[1] = min(before[0], low), max(before[1], high)
            before[2].append(path)

    def _styles(self) -> None:
        """The colours QGIS shows each map in, the same for all outputs of a map."""
        for name, (low, high, paths) in self._shown.items():
            table = lut(COLOURS.get(name.removeprefix("max_"), "viridis"), 256)
            stops = [
                (low + k / 255 * (max(high, low + 1e-6) - low), table[k]) for k in range(0, 256, 5)
            ]
            for path in paths:
                qgis_style(path, stops)

    def _layers(self) -> None:
        if not self.layers:
            return
        self.made.files.append(
            write_geopackage(self.folder / f"{self.stem}.gpkg", self.layers, self.crs)
        )
        if self.order.shapefiles:
            for layer in self.layers:
                path = self.folder / f"{self.stem}_{layer.name}.shp"
                self.made.files.append(write_shapefile(path, layer, self.crs))


def grid_cell(mesh: SurfaceMesh) -> float:
    """The side of the finer cells of a surface, seen from above [m]."""
    t = mesh.triangles
    a, b, c = (mesh.points[t[:, k], :2].astype(np.float64) for k in range(3))
    area = 0.5 * np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    area = area[area > 0]
    if not len(area):
        raise ValueError("the output has no surface to make a map of")
    return float(f"{np.sqrt(2 * np.percentile(area, 20)):.3g}")


def _safe(name: str) -> str:
    return re.sub(r"[^\w-]+", "_", name)


__all__ = [
    "BED", "EACH", "Export", "HIGHEST", "Made", "NOW", "Order", "RUN", "Raster",
    "USUAL", "WATER", "WHEN", "bed_of", "grid_cell", "offered", "sources",
]  # fmt: skip
