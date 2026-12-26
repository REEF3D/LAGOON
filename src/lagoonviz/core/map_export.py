# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Results on the real map: a surface of a run as files for Google Earth and GIS.

What an item shows (the water, the bed, a statistics map, the difference of two runs), at one
or many outputs, seen from above and placed by its case's georeference::

    job = MapExport(session, "statistics-1", "flood.kmz")
    files = job.run()

By the ending of the file:

- ``.kmz``: Google Earth. A picture in the item's colours laid on the ground, with its colour
  bar; several outputs on the time slider;
- ``.tif``: GeoTIFF. The values themselves on a north-up grid, in the case's CRS or another
  one; a file per output, with the colours for QGIS beside it;
- ``.geojson``: areas. The values in classes as polygons, or where the water is
  (``areas="water"``), cut exactly through the grid's triangles.

Heights are above the case's vertical datum (its *z offset* added). Dry land has no value, as
in the 3D view. Read in a scene of its own, so the window can go on meanwhile.
"""

from __future__ import annotations

import datetime as dt
import math
import re
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from lagoonviz.core.data.manager import (
    HEIGHT_VARIABLES,
    DataManager,
    is_water,
    scaled_range,
)
from lagoonviz.core.geo.crs import is_known, transformer, utm_for
from lagoonviz.core.geo.plan import Finder, Grid, areas, grid_over, polygons, ring_area
from lagoonviz.core.geo.write import geojson, geotiff, kmz, qgis_style, spans

Progress = Callable[[float, str], None]

LONLAT = "EPSG:4326"
#: what can be put on a map, seen from above
KINDS_ON_MAP = (
    "free_surface",
    "amr",
    "bathymetry",
    "seastate",
    "statistics",
    "difference",
    "iso_surface",
)
SUFFIXES = (".kmz", ".tif", ".tiff", ".geojson")
#: what the polygons of a GeoJSON are: classes of the value, or where there is water
AREAS = ("classes", "water")
#: variables that are heights above the model's z = 0, besides a bed's
_LEVELS = {"level", "level_ref", "max_level", "max_level_ref"}
#: the point arrays that are a water depth, the first there is
_DEPTHS = ("WL", "waterlevel", "max_depth", "water_depth")
#: pixels of a picture for Google Earth at least and at most along its longer side
_PICTURE = (1200, 4096)
#: points from which the outline of the domain is made
OUTLINE = 100_000
#: pixels of a GeoTIFF at most
MOST = 60_000_000
_UNITS = {
    "eta": "m", "WL": "m", "waterlevel": "m", "depth": "m", "elevation": "m", "level": "m",
    "velocity": "m/s", "speed": "m/s", "Hs": "m", "setup": "m", "eta_range": "m",
    "max_depth": "m", "max_level": "m", "first_wet": "s", "wet_duration": "s", "pressure": "Pa",
    "Tp": "s", "Tm01": "s", "topo": "m", "bed": "m", "elevation_change": "m",
}  # fmt: skip


def unit_of(variable: str) -> str:
    """The unit of a variable where its name tells it, else ""."""
    base = variable.partition(".")[0]
    for end in ("_diff", "_ref"):
        base = base.removesuffix(end)
    if base.endswith("_time_of_max"):
        return "s"
    for end in ("_max", "_min", "_mean", "_change"):
        if base not in _UNITS:
            base = base.removesuffix(end)
    return _UNITS.get(base, "")


def is_height(variable: str) -> bool:
    """Whether a variable is a height above the model's zero (a datum's offset is added)."""
    base = variable.partition(".")[0]
    if base in _LEVELS or base in HEIGHT_VARIABLES:
        return True
    stem = re.sub(r"_(max|min|mean)$", "", base)
    return stem != base and stem in HEIGHT_VARIABLES


def exportable(data: DataManager, item_id: str) -> bool:
    """Whether an item is a surface that can be put on a map."""
    if item_id not in data.scene:
        return False
    item = data.scene.get(item_id)
    if item.kind not in KINDS_ON_MAP or (item.kind == "iso_surface" and not is_water(item)):
        return False
    return data.dataset(item_id) is not None


def best_item(data: DataManager) -> str:
    """The item that is meant unless another is named: a map made of the run that is shown
    (statistics, a difference), else the water, else the bed; "" without any."""
    order = ("difference", "statistics", "amr", "free_surface", "iso_surface", "seastate")
    found = [i for i in data.scene if exportable(data, i.id)]
    for shown in (True, False):
        for kind in (*order, "bathymetry"):
            for item in found:
                if item.kind == kind and data.shown(item.id) is shown:
                    return item.id
    return ""


class MapExport:
    """One export, looked over when made (ValueError says what is missing), done by
    :meth:`run` (in a worker thread, if you like)."""

    def __init__(
        self,
        session,
        item: str,
        path: str | Path,
        variable: str = "",
        times: Sequence[float] | str | None = None,
        spacing: float = 0.0,
        crs: str = "",
        areas: str = AREAS[0],
        levels: Sequence[float] | None = None,
        start: str | dt.datetime = "",
        opacity: float = 1.0,
    ) -> None:
        data = session.data
        self.path = Path(path).expanduser()
        self.suffix = self.path.suffix.lower()
        if self.suffix not in SUFFIXES:
            raise ValueError(f"a map is a {', '.join(SUFFIXES)} file, not {self.path.name}")
        if areas not in AREAS:
            raise ValueError(f"areas: {' or '.join(AREAS)}, not {areas!r}")
        item = item or best_item(data)
        if not item or not exportable(data, item):
            raise ValueError("no surface to put on a map: the water, the bed or a map of a run")
        self.item, self.areas, self.spacing = item, areas, float(spacing or 0.0)
        self.levels = sorted(float(v) for v in levels) if levels is not None else None
        self.opacity = min(max(float(opacity), 0.0), 1.0)
        self.start = _date(start)
        self.georef = data.place(item)
        if self.georef is None:
            raise ValueError(
                "the case has no place on the Earth: set it in Set-up → Map (its CRS and origin)"
            )
        if not is_known(self.georef.crs):
            raise ValueError(f"{self.georef.crs[:40]} needs pyproj: pip install 'lagoon-viz[geo]'")
        self.crs = str(crs or "").strip() or self.georef.crs
        if self.crs != self.georef.crs and not is_known(self.crs):
            raise ValueError(f"unknown CRS {self.crs}")
        self.data = _apart(data, item)
        self.scene = self.data.scene
        owner = self.data.case_item(item)
        self.case_name = owner.name if owner is not None else ""
        shown = self.scene.get(item)
        self.name = shown.name
        if variable:
            if variable not in self.data.variable_choices(item):
                raise ValueError(f"{shown.name} has no {variable}")
            if variable != shown.properties.get("variable"):  # (its range was the other's)
                shown.properties["auto_range"] = True
            shown.properties["variable"] = variable
        self.variable = str(shown.properties.get("variable", "none"))
        if self.variable == "none" and self.suffix != ".kmz" and self.areas != "water":
            raise ValueError("choose the variable to export: the item is coloured by none")
        self.dataset = self.data.dataset(item)
        self.seconds = self.data.time_in_seconds()
        self.times = self._outputs(times, session.scene.time)
        self.offset = self.georef.z_offset if is_height(self.variable) else 0.0
        self.notes: list[str] = []
        self._placed: tuple | None = None

    # ------------------------------------------------------------- what
    def _outputs(self, wanted, now: float) -> list[float]:
        """The times of the outputs, those nearest to what is asked for."""
        known = np.asarray(self.data.dataset_times(self.dataset), np.float64)
        still = self.dataset.role == "statistics" or getattr(self.dataset, "still", False) is True
        if still or not len(known):
            return [float(now)]
        if isinstance(wanted, str):
            if wanted != "all":
                raise ValueError('times: "all" or a list of times')
            return [float(t) for t in known]
        if wanted is None:
            index = self.data.frame_index(self.item, now)
            return [float(known[index if index is not None else 0])]
        picked = sorted({int(np.argmin(np.abs(known - float(t)))) for t in wanted})
        if not picked:
            raise ValueError("no times to export")
        return [float(known[k]) for k in picked]

    def when(self, time: float) -> str:
        """The time in words; "" for a map over a window."""
        if len(self.times) == 1 and self.dataset.role == "statistics":
            return ""
        return f"t = {time:.6g} s" if self.seconds else f"output {time:g}"

    def files(self) -> list[Path]:
        """The files it will write (those that hold the data)."""
        if self.suffix not in (".tif", ".tiff") or len(self.times) == 1:
            return [self.path]
        digits = len(f"{self.times[-1]:.0f}")
        step = min(np.diff(self.times))
        after = 0 if step >= 1 and all(float(t).is_integer() for t in self.times) else 3
        width = digits + (after + 1 if after else 0)
        return [
            self.path.with_name(f"{self.path.stem}_t{t:0{width}.{after}f}{self.path.suffix}")
            for t in self.times
        ]

    # ------------------------------------------------------------- the run
    def run(self, progress: Progress | None = None) -> list[Path]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tell = progress or (lambda _f, _t: None)
        tell(0.0, "Reading")
        if self.suffix == ".kmz":
            return self._google_earth(tell)
        if self.suffix == ".geojson":
            return self._areas(tell)
        return self._rasters(tell)

    def _frame(self, time: float):
        """(the mesh, how it is shown) at a time."""
        self.scene.time = time
        mesh = self.data.load(self.item, time)
        if mesh is None or not mesh.n_points:
            raise ValueError(f"nothing to show at {self.when(time) or 'this time'}")
        return mesh, self.data.display(self.item, mesh)

    def _world(self, mesh, crs: str) -> tuple[np.ndarray, np.ndarray]:
        """The points in a CRS; kept, as most surfaces only move up and down."""
        plan = mesh.points[:, :2]
        if self._placed is None or not np.array_equal(self._placed[0], plan):
            x, y = self.georef.to_world(plan[:, 0], plan[:, 1])
            if crs != self.georef.crs:
                x, y = transformer(self.georef.crs, crs)(x, y)
            self._placed = (np.array(plan), x, y)
        return self._placed[1:]

    def _over_itself(self, mesh):
        """The heights, where a surface may lie over itself (CFD's water)."""
        kind = self.scene.get(self.item).kind
        return mesh.points[:, 2] if kind in ("iso_surface", "amr") else None

    def _spacing(self, mesh) -> float:
        """The grid's spacing seen from above [m]."""
        if self.spacing > 0:
            return self.spacing
        t = mesh.triangles[:: max(mesh.n_triangles // 200_000, 1)]
        a, b, c = (mesh.points[t[:, k], :2].astype(np.float64) for k in range(3))
        area = np.abs(
            (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        )
        area = area[area > 0]
        if not len(area):
            raise ValueError("the surface has no extent seen from above")
        # (the finest that is common: refined parts keep their detail)
        side = math.sqrt(float(np.percentile(area, 10)))
        return float(f"{side:.3g}")

    # ------------------------------------------------------------- GeoTIFF
    def _rasters(self, tell: Progress) -> list[Path]:
        crs = self.crs
        finder, made, files = None, [], self.files()
        for k, (time, path) in enumerate(zip(self.times, files, strict=True)):
            tell(k / len(files), f"Raster {k + 1} of {len(files)}")
            mesh, shown = self._frame(time)
            x, y = self._world(mesh, crs)
            if finder is None:
                finder = Finder(self._grid(mesh, x, y, crs))
            finder.look(finder.grid.pixels(x, y), shown.triangles, self._over_itself(mesh))
            values = finder.raster(shown.values)
            if self.offset:
                values = values + np.float32(self.offset)
            facts = {
                "CASE": self.case_name,
                "ITEM": self.name,
                "VARIABLE": self.variable,
                "SOFTWARE": "LAGOON",
            }
            if self.when(time):
                facts["TIME"] = self.when(time)
            if is_height(self.variable):
                facts["VERTICAL_DATUM"] = self.georef.vertical_datum or "the model's z = 0"
            made.append(
                geotiff(path, values, finder.grid, self.variable, unit_of(self.variable), facts)
            )
            if k == 0:
                colours = self._range(mesh, shown)
            self._style(path, *colours)
        tell(1.0, "Done")
        return made

    def _grid(self, mesh, x, y, crs: str) -> Grid:
        from lagoonviz.core.geo.crs import is_geographic

        spacing = self._spacing(mesh)
        dx = dy = spacing
        if is_geographic(crs):
            middle = math.radians(float(np.mean(y)))
            dy = spacing / 111_132.0
            dx = spacing / (111_320.0 * max(math.cos(middle), 0.01))
        grid = grid_over(x, y, crs, dx, dy, MOST)
        if grid.dx > dx * 1.0001:
            self.notes.append(f"pixels of {spacing * grid.dx / dx:.3g} m, for a file not too large")
        return grid

    def _range(self, mesh, shown) -> tuple[float, float, str, tuple]:
        """(from, to, colour map, bands) for all outputs of a file: the item's own, or of
        several outputs the automatic range over the run."""
        props = self.scene.get(self.item).properties
        vmin, vmax = shown.vmin, shown.vmax
        if len(self.times) > 1 and props.get("auto_range", True):
            vmin, vmax = scaled_range(*self.data._range_of(self.item, self.variable, mesh), props)
        name = self.data.shown_colormap(self.item, mesh, self.variable, vmin, vmax)
        bands: tuple[float, ...] = ()
        if shown.values is not None and props.get("colour_bands", False):
            from lagoonviz.core.colormaps import band_edges

            levels = self.data.contour_values(self.item, self.variable, mesh)
            bands = band_edges(levels, vmin, vmax)
        return vmin, vmax, name, bands

    def _style(self, path: Path, vmin: float, vmax: float, name: str, bands: tuple) -> None:
        from lagoonviz.core.colormaps import lut

        at = self.offset
        if bands:
            edges = [0.0, *bands, 1.0]
            table = lut(name, 4096)
            stops = [
                (at + vmin + u1 * (vmax - vmin), table[round(0.5 * (u0 + u1) * 4095)])
                for u0, u1 in zip(edges[:-1], edges[1:], strict=True)
            ]
            stops[-1] = (math.inf, stops[-1][1])
            qgis_style(path, stops, steps=True)
            return
        table = lut(name, 1021)
        u = np.linspace(0.0, 1.0, 52)
        if "@" in name:  # (a hinged map has a sharp edge)
            u = np.linspace(0.0, 1.0, 256)
        stops = [(at + vmin + v * (vmax - vmin), table[round(v * 1020)]) for v in u]
        qgis_style(path, stops)

    # ------------------------------------------------------------- Google Earth
    def _google_earth(self, tell: Progress) -> list[Path]:
        mesh, shown = self._frame(self.times[0])
        x, y = self._world(mesh, LONLAT)
        finder = Finder(self._picture(x, y))
        colours = self._range(mesh, shown)
        plain = _rgb(shown.color)
        whens, slower = (None, 1.0) if len(self.times) == 1 else spans(self.times, self.start)

        def pictures():
            for k, time in enumerate(self.times):
                tell(k / len(self.times), f"Picture {k + 1} of {len(self.times)}")
                mesh, shown = self._frame(time)
                x, y = self._world(mesh, LONLAT)
                finder.look(finder.grid.pixels(x, y), shown.triangles, self._over_itself(mesh))
                title = self.when(time) or self._title()
                yield title, self._image(finder, shown, colours, plain)

        text = [f"{self.case_name}: {self.name}", self._title()]
        if len(self.times) == 1 and self.when(self.times[0]):
            text.append(self.when(self.times[0]))
        if is_height(self.variable) and self.georef.vertical_datum:
            text.append(f"Heights above {self.georef.vertical_datum}")
        if whens is not None:
            text.append("Outputs on the time slider (Google Earth Pro)")
            if slower > 1.0:
                text.append(f"1 s of the run is {slower:.4g} s on the slider")
        text.append("Made with LAGOON from a REEF3D simulation")
        legend = None
        if self.variable != "none":
            legend = legend_image(self._title(), colours, self.offset)
        kmz(
            self.path,
            pictures(),
            finder.grid.bounds,
            f"{self.case_name}: {self.name}" if self.case_name else self.name,
            "\n".join(text),
            whens,
            legend,
            self._outline(mesh),
        )
        tell(1.0, "Done")
        return [self.path]

    def _title(self) -> str:
        if self.variable == "none":
            return self.name
        own = str(self.scene.get(self.item).properties.get("legend_title", "") or "").strip()
        unit = unit_of(self.variable)
        return own or (f"{self.variable} [{unit}]" if unit else self.variable)

    def _picture(self, x, y) -> Grid:
        """The raster of a picture: evenly spaced in longitude and latitude, its pixels square
        on the ground."""
        squeeze = math.cos(math.radians(float(np.mean(y))))
        wide, high = float(np.ptp(x)) * squeeze, float(np.ptp(y))
        least, most = _PICTURE
        if len(self.times) > 20:
            least, most = 800, 2048
        fine = self._spacing(self._frame(self.times[0])[0]) / 111_132.0 / 2
        dy = min(max(fine, max(wide, high) / most), max(wide, high) / least)
        return grid_over(x, y, LONLAT, dy / squeeze, dy)

    def _image(self, finder: Finder, shown, colours, plain) -> np.ndarray:
        from lagoonviz.core.colormaps import colors

        rows, cols = finder.grid.rows, finder.grid.cols
        image = np.zeros((rows, cols, 4), np.uint8)
        if shown.values is None:
            image.reshape(-1, 4)[finder.at] = (*plain, 255)
        else:
            vmin, vmax, name, bands = colours
            values = finder.raster(shown.values)
            there = np.isfinite(values)
            image[there] = np.round(255 * colors(values[there], name, vmin, vmax, bands or None))
            image[there, 3] = 255
        image[..., 3] = np.round(image[..., 3] * self.opacity)
        return image

    def _outline(self, mesh) -> np.ndarray | None:
        """The rim of the whole surface, dry land too, in longitude and latitude; of a large
        one from every so many grid lines (the first and the last always)."""
        detail = self.dataset.detail_stride(OUTLINE)
        if detail > 1 and not self.dataset.output.moving:
            mesh = self.dataset.read(
                self.data.frame_index(self.item, self.times[0]) or 0, [], detail
            )
        rings = areas(mesh.points, mesh.triangles, np.zeros(mesh.n_points), -1.0, 1.0)
        if not rings:
            return None
        ring = max(rings, key=ring_area)
        ring = ring[:: max(len(ring) // 2000, 1)]
        x, y = transformer(self.georef.crs, LONLAT)(*self.georef.to_world(ring[:, 0], ring[:, 1]))
        return np.column_stack([x, y])

    # ------------------------------------------------------------- areas
    def _areas(self, tell: Progress) -> list[Path]:
        features, edges, colours = [], None, None
        for k, time in enumerate(self.times):
            tell(k / len(self.times), f"Areas {k + 1} of {len(self.times)}")
            mesh, shown = self._frame(time)
            facts = {"case": self.case_name}
            if self.when(time):
                facts["time" if self.seconds else "output"] = round(time, 6)
            if self.areas == "water":
                shapes, size = self._shapes(mesh, *self._water(mesh, shown), math.inf)
                if shapes:
                    features.append((shapes, {**facts, "water": True, "area_m2": size}))
                continue
            if edges is None:
                colours = self._range(mesh, shown)
                edges = self._edges(mesh, colours)
            for low, high in zip(edges[:-1], edges[1:], strict=True):
                shapes, size = self._shapes(mesh, shown.triangles, shown.values, low, high)
                if shapes:
                    features.append((shapes, {**facts, **self._class(low, high, colours, size)}))
        if not features:
            raise ValueError(
                "no water to outline" if self.areas == "water" else "no values to make areas of"
            )
        geojson(self.path, features, self.path.stem)
        tell(1.0, "Done")
        return [self.path]

    def _water(self, mesh, shown):
        """(triangles, a value, from where on it is water) of a surface."""
        data = mesh.point_data
        names = self.dataset.components
        name = next((n for n in _DEPTHS if n in names), "")
        if not name and "depth" in names and "eta" in names:
            name = "depth"
        given = self.scene.get(self.item).properties.get("wet_depth")
        wet = self.data.wet_depth(self.item) if given is None else float(given)
        if name:
            index = self.data.frame_index(self.item, self.scene.time) or 0
            wanted = [name, "eta"] if name == "depth" else [name]
            if not all(n in data and len(data[n]) == mesh.n_points for n in wanted):
                plain = self.dataset.read(index, wanted)
                if plain.n_points == mesh.n_points:
                    data = {**data, **plain.point_data}
            if all(n in data for n in wanted):
                depth = sum(np.asarray(data[n], np.float64) for n in wanted)
                return mesh.triangles, np.where(np.isfinite(depth), depth, 0.0), wet
        return shown.triangles, np.ones(mesh.n_points), 0.5  # what is drawn is water

    def _edges(self, mesh, colours) -> list[float]:
        """The limits of the classes: those given, the colour bands', else round values over
        the colour range; the first and the last class are open."""
        from lagoonviz.core.plotting import nice_ticks

        vmin, vmax, _name, bands = colours
        if self.levels is not None:
            inside = [v - self.offset for v in self.levels]
        elif bands:
            inside = [vmin + u * (vmax - vmin) for u in bands]
        else:
            at = self.offset
            inside = [v - at for v in nice_ticks(vmin + at, vmax + at, 8)]
            tiny = 1e-9 * (vmax - vmin)
            inside = [v for v in inside if vmin + tiny < v < vmax - tiny]
            if self.variable.partition(".")[0].endswith(("_diff", "_change")):
                # no change is a class of its own, not a limit that rounding goes to and fro
                inside = [v for v in inside if abs(v) > tiny]
        return [-math.inf, *inside, math.inf]

    def _class(self, low: float, high: float, colours, size: float) -> dict:
        from lagoonviz.core.colormaps import colors

        vmin, vmax, name, _bands = colours
        ends = max(low, min(vmin, high)), min(high, max(vmax, low))
        middle = np.array([0.5 * (ends[0] + ends[1])])
        colour = "#" + "".join(
            f"{round(255 * float(c)):02x}" for c in colors(middle, name, vmin, vmax)[0][:3]
        )
        unit = unit_of(self.variable)
        limits = [None if math.isinf(v) else round(v + self.offset, 9) for v in (low, high)]
        first, last = (f"{v:.6g}" if v is not None else "" for v in limits)
        label = f"{first} – {last}" if first and last else f"< {last}" if last else f"≥ {first}"
        return {
            "variable": self.variable,
            "from": limits[0],
            "to": limits[1],
            "unit": unit,
            "label": f"{label} {unit}".strip(),
            "fill": colour,
            "area_m2": size,
        }

    def _shapes(self, mesh, triangles, values, low, high) -> tuple[list, float]:
        rings = areas(mesh.points, triangles, values, low, high)
        size = round(sum(ring_area(r) for r in rings), 3)
        if not rings:
            return [], 0.0
        to_map = transformer(self.georef.crs, LONLAT)

        def placed(ring):
            x, y = to_map(*self.georef.to_world(ring[:, 0], ring[:, 1]))
            return np.column_stack([x, y])

        return [[placed(r) for r in polygon] for polygon in polygons(rings)], size


# ======================================================================== helpers
def _apart(data: DataManager, item: str) -> DataManager:
    """A data manager with a scene of its own, the open cases shared: nothing the window
    shows, and no choice made in it meanwhile, changes the export or is changed by it."""
    from lagoonviz.core.scene import Scene

    scene = Scene()
    scene.load_dict(data.scene.to_dict())
    apart = DataManager(scene)
    apart._cases, apart._resolved = data._cases, data._resolved
    owner = apart.case_item(item)
    if owner is not None and "mirror" in owner.properties:
        owner.properties["mirror"] = False  # (a mirror image is not on the map)
    return apart


def _date(start: str | dt.datetime) -> dt.datetime:
    if isinstance(start, dt.datetime):
        when = start
    elif not str(start or "").strip():
        when = dt.datetime(2000, 1, 1)
    else:
        try:
            when = dt.datetime.fromisoformat(str(start).strip().replace("Z", "+00:00"))
        except ValueError:
            raise ValueError(f"no date and time: {start} (2026-12-25T18:00)") from None
    if when.tzinfo is not None:
        when = when.astimezone(dt.UTC).replace(tzinfo=None)
    return when


def _rgb(colour: str) -> tuple[int, int, int]:
    text = str(colour or "#4f8fcf").lstrip("#")
    return tuple(int(text[k : k + 2], 16) for k in (0, 2, 4))  # type: ignore[return-value]


def usual_crs(georef) -> str:
    """A CRS with an EPSG code for a case whose own has none: its UTM zone."""
    lon, lat = transformer(georef.crs, LONLAT)(*georef.to_world(0.0, 0.0))
    return utm_for(float(lon), float(lat))


def _font(size: int):
    """matplotlib's DejaVu Sans, found without loading matplotlib; else Pillow's own."""
    import importlib.util

    from PIL import ImageFont

    found = importlib.util.find_spec("matplotlib")
    if found is not None and found.origin:
        file = Path(found.origin).parent / "mpl-data" / "fonts" / "ttf" / "DejaVuSans.ttf"
        if file.is_file():
            return ImageFont.truetype(str(file), size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def legend_image(title: str, colours, offset: float = 0.0) -> np.ndarray:
    """A colour bar on a light box as an RGBA image, drawn at twice its size."""
    from PIL import Image, ImageDraw

    from lagoonviz.core.legend import ColourBar

    vmin, vmax, name, bands = colours
    levels = [vmin + u * (vmax - vmin) for u in bands]
    bar = ColourBar(title, name, vmin, vmax, count=0 if bands else 5, levels=levels)
    bar.bands = bool(bands)
    ticks = ColourBar(title, name, vmin + offset, vmax + offset, count=5).ticks
    font, small = _font(26), _font(24)
    left, wide, top, high = 30, 520, 56, 34
    size = (left * 2 + wide + 30, top + high + 52)
    room = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    size = (max(size[0], int(room.textlength(title, font=font)) + 2 * left), size[1])
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), 14, fill=(255, 255, 255, 225))
    ink = (30, 40, 51, 255)
    draw.text((left, 14), title, font=font, fill=ink)
    table = np.round(255 * np.asarray(bar.table(wide))[:, :3]).astype(np.uint8)
    strip = Image.fromarray(np.repeat(table[None], high, axis=0), "RGB")
    image.paste(strip, (left, top))
    draw.rectangle((left, top, left + wide, top + high), outline=(90, 100, 110, 255))
    span = (vmax - vmin) or 1.0
    for value, text in ticks:
        x = left + (value - offset - vmin) / span * wide
        draw.line((x, top + high, x, top + high + 7), fill=ink, width=2)
        half = 0.5 * draw.textlength(text, font=small)
        at = min(max(x, 8 + half), size[0] - 8 - half)
        draw.text((at, top + high + 12), text, font=small, fill=ink, anchor="ma")
    return np.asarray(image)
