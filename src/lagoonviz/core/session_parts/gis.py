# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Maps of a run written for GIS (:mod:`lagoonviz.core.gis_export`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lagoonviz.core import gis_export as gis
from lagoonviz.core import sampling
from lagoonviz.core.data import origin
from lagoonviz.core.data.series import PLACED
from lagoonviz.core.geo.layers import Layer
from lagoonviz.core.statistics import WET_DEPTH


class GisPart:
    """A part of :class:`Session` (module doc)."""

    def export_gis(self, folder: str | Path, progress=None, **options) -> list[Path]:
        """Maps of a run as GeoTIFF, areas and lines as GeoPackage, for QGIS, ArcGIS and
        other GIS; the files written are returned. ``options``:

        - ``when``: "the time shown", "the whole run" (the highest of each place) or "every
          output"; ``time`` [s] instead of the time shown, ``span`` (from, to) [s] and
          ``every`` (each so many outputs) for the other two;
        - ``maps``: names, as "depth", "level", "speed", "velocity", "depth_speed", "bed" and
          the output's own variables; over the whole run "max_depth", "max_level",
          "max_speed", "max_depth_speed", "first_wet", "wet_duration", "wave_height"
          (default: the usual ones);
        - ``areas``: the area under water as polygons, divided at the ``depths`` [m] given;
          ``contours``: contour lines of the bed every so many metres; ``places``: the
          gauges, sections and discharge lines; ``shapefiles``: these as shapefiles too;
        - ``cell``: the size of a pixel [m] (default the grid's), ``crs``: "EPSG:25832"
          (default that of the case's georeference), ``name``: how the files begin
          (default the case's name);
        - ``case``: the case item (default the first), ``source``: an output's key.

        One item as it is shown, also a statistics map, a difference of two runs, or for Google
        Earth: :meth:`export_map`."""
        return self.gis_job(folder, **options).run(progress).files

    def gis_job(
        self,
        folder: str | Path,
        case: str | None = None,
        source: str = "",
        time: float | None = None,
        **order,
    ):
        """:meth:`export_gis` for a GUI: ``job.run(progress)`` may run in a worker thread and
        returns what was written (:class:`~lagoonviz.core.gis_export.Made`)."""
        from lagoonviz.core import difference

        owner = self.data.case_item(case) if case else None
        if owner is None:
            owner = next((i for i in self.scene if i.kind == "case"), None)
        opened = self.data.case(owner.id) if owner is not None else None
        if opened is None:
            raise ValueError("no case is open")
        time = self.scene.time if time is None else float(time)
        name = order.pop("name", "") or owner.name
        name = name.removesuffix(".lagoon")
        wanted = gis.Order(Path(folder), time=time, name=name, **order)
        if "wet_depth" not in order:
            wanted.wet_depth = self._gis_wet(owner.id)
        place = self.gis_place(owner.id, wanted.crs)
        seconds = self.data.time_in_seconds()
        offered = gis.sources(opened)
        dataset = next(iter(offered), None)
        if source:
            dataset = next((d for d in offered if d.key == source), None)
            if dataset is None:
                raise ValueError(f"no output {source!r} to make maps of in the case")
        bed = gis.bed_of(opened, dataset)
        if dataset is None and bed is None:
            raise ValueError("the case has no outputs to make maps of")
        times = np.zeros(0)
        if dataset is not None:
            times = self.data.dataset_times(dataset)
            dataset = difference.surface(opened, dataset, self.data.still_level(owner.id, dataset))
        job = gis.Export(
            wanted, dataset, times, place, bed, seconds=seconds, case=opened,
            gauges=None, lines=None,
        )  # fmt: skip
        if bed is not None:
            job.bed_times = self.data.dataset_times(bed)
        if wanted.places:
            job.layers = [x for x in self._gis_places(opened, job) if x.shapes]
        return job

    def _gis_wet(self, case: str) -> float:
        """What is under water [m]: more than the film a run leaves on its dry land (its
        threshold of wetting and drying, A 244 or A 544)."""
        try:
            ctrl = self.data.case_setup(case).ctrl
            film = max(float(ctrl.value(key, 0.0) or 0.0) for key in ("A 244", "A 544"))
        except (AttributeError, OSError, TypeError, ValueError):
            film = 0.0
        return max(WET_DEPTH, 1.05 * film)

    def gis_place(self, case: str, crs: str = ""):
        """Where a case's own coordinates lie: its georeference, else what its files say
        taken as ``crs``; without either as they are."""
        from lagoon_format.geo import Georef

        found = self.data.place(case)
        if found is not None:
            return found
        return Georef(crs or gis.UNKNOWN, self.data.origin(case).shift)

    def _gis_places(self, case, job) -> list[Layer]:
        """The case's gauges as points, its sections, discharge lines and balanced areas."""
        from lagoonviz.core import discharge

        place, crs = job.place, job.crs
        change = gis.Raster(np.array([[0.0, 0.0], [1.0, 1.0]]), place, crs, 1.0).to_map
        points = Layer(
            "gauges", "point", [], {"name": [], "output": [], "lowest_m": [], "highest_m": []},
            "Wave gauges, REEF3D's and those placed after the run",
        )  # fmt: skip
        lines = Layer(
            "lines", "line", [],
            {"name": [], "kind": [], "highest_m3s": [], "volume_m3": []},
            "Sections, discharge lines and balanced areas placed after the run",
        )  # fmt: skip
        case_origin = origin.of(case.path)

        def add(name: str, kind: str, corners, highest=None, volume=None) -> None:
            corners = case_origin.points(np.asarray(corners, np.float64)[:, :2])
            lines.shapes.append(np.stack(change(*corners.T), axis=1))
            for key, value in (("name", name), ("kind", kind), ("highest_m3s", highest),
                               ("volume_m3", volume)):  # fmt: skip
                lines.table[key].append(value)

        for file in case.series.values():
            if file.group not in ("wave gauges", PLACED) or "theor" in file.name.lower():
                continue
            try:
                table = file.read()
            except (OSError, ValueError):
                continue
            flow = discharge.line_of(file.path) if file.group == PLACED else None
            if flow is not None:
                recipe, corners = flow
                if recipe.kind == "balance":
                    corners = np.concatenate([corners, corners[:1]])
                    add(recipe.name, "area", corners)
                else:
                    q, volume = table.columns["Q"], table.columns["volume"]
                    most = float(q[np.argmax(np.abs(q))]) if len(q) else None
                    add(recipe.name, "discharge", corners, most, float(volume[-1]))
                continue
            for name, at in (table.locations or {}).items():
                values = table.columns.get(name)
                known = values is not None and np.isfinite(values).any()
                xy = np.asarray(at[:2], np.float64)  # (the model's own already)
                points.shapes.append(np.stack(change(xy[:1], xy[1:2]), axis=1))
                points.table["name"].append(name)
                points.table["output"].append(file.name)
                points.table["lowest_m"].append(float(np.nanmin(values)) if known else None)
                points.table["highest_m"].append(float(np.nanmax(values)) if known else None)
        for one in case.profiles.values():
            path = getattr(one, "file", None)
            recipe = sampling.recipe_of(path) if path is not None else None
            if recipe is not None:
                add(recipe.name, "section", recipe.points)
        return [points, lines]
