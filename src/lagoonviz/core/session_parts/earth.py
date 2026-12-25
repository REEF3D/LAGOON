# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The Earth under a case: georeference, bathymetry data, background maps."""

from __future__ import annotations

from pathlib import Path

from lagoonviz.core.commands import SetGeoref
from lagoonviz.core.session_parts.common import GeoDatJob


class EarthPart:
    """A part of :class:`Session` (module doc)."""

    # ------------------------------------------------------------- results on the map
    def map_export(self, path, item: str = "", **options):
        """An export to be run (:class:`lagoonviz.core.map_export.MapExport`): in a worker
        thread, as the window does. ValueError says what is missing."""
        from lagoonviz.core.map_export import MapExport

        return MapExport(self, item, path, **options)

    def export_map(self, path, item: str = "", progress=None, **options) -> list[Path]:
        """What an item shows as a file for Google Earth (``.kmz``) or GIS (``.tif``: the
        values; ``.geojson``: areas), placed by the case's georeference; returns the files.
        ``item``: default a statistics or difference map shown, else the water.
        ``variable``: another than it is coloured by; ``times``: a list or "all" (default the
        time shown); ``spacing``: a GeoTIFF's pixels [m] (default the grid's), ``crs``: its
        CRS (default the case's); ``areas``: "classes" of the value with ``levels`` as limits,
        or "water": where there is any; ``start``: the date and time of t = 0 (Google Earth's
        time slider); ``opacity``: of a picture."""
        return self.map_export(path, item, **options).run(progress)

    # ------------------------------------------------------------- the Earth
    def georef(self, case: str | None = None):
        """Where a case's model coordinates lie on the Earth (a
        :class:`lagoon_format.geo.Georef`: CRS, origin, rotation, vertical datum), or
        None. From its ``georef.json``, else its store or run log."""
        return self.data.georef(self._case_id(case))

    def set_georef(
        self,
        crs: str,
        origin=(0.0, 0.0),
        rotation_deg: float = 0.0,
        vertical_datum: str = "",
        z_offset: float = 0.0,
        case: str | None = None,
    ) -> None:
        """Georeference a case: its model's (0, 0) lies at ``origin`` in ``crs``
        ("EPSG:25833"), its x-axis turned ``rotation_deg`` counter-clockwise from east,
        its z = 0 at ``z_offset`` in the vertical datum. Written to ``georef.json`` in
        the case folder at once (REEF3D and DIVEMesh read it from there)."""
        from lagoon_format.geo import Georef

        from lagoonviz.core.geo.crs import is_geographic

        if is_geographic(str(crs)):
            raise ValueError(
                f"{crs} is in degrees: the model needs a CRS in metres (UTM, NTM, ...)"
            )
        case_id = self._case_id(case)
        current = self._georef_file(case_id)
        georef = Georef(
            str(crs),
            (float(origin[0]), float(origin[1])),
            float(rotation_deg),
            str(vertical_datum or ""),
            float(z_offset),
            extra=dict(current.extra) if current is not None else {},
        )
        script = f"session.set_georef({str(crs)!r}, origin={[georef.origin[0], georef.origin[1]]!r}"
        if georef.rotation_deg:
            script += f", rotation_deg={georef.rotation_deg!r}"
        if georef.vertical_datum:
            script += f", vertical_datum={georef.vertical_datum!r}"
        if georef.z_offset:
            script += f", z_offset={georef.z_offset!r}"
        script += f", case={case!r})" if case else ")"
        self._set_georef(case_id, georef, script, "Set georeference")

    def clear_georef(self, case: str | None = None) -> None:
        """Remove a case's georef.json."""
        case_id = self._case_id(case)
        if self._georef_file(case_id) is None:
            return
        script = "session.clear_georef(" + (f"case={case!r})" if case else ")")
        self._set_georef(case_id, None, script, "Remove georeference")

    def turn_model(self, rotation_deg: float, about=None, case: str | None = None) -> None:
        """Turn a case's model on the map to a new rotation (degrees counter-clockwise
        from east), about a model point (default: the centre of its domain), which
        stays where it is on the map. The domain keeps its model coordinates."""
        case_id = self._case_id(case)
        current = self.georef(case_id)
        if current is None:
            raise ValueError(f"{case_id}: set the georeference first (set_georef)")
        if about is None:
            domain = self.data.backgrounds.domain(case_id)
            about = (
                ((domain[0] + domain[1]) / 2, (domain[2] + domain[3]) / 2)
                if domain is not None
                else (0.0, 0.0)
            )
        about = (float(about[0]), float(about[1]))
        turned = current.rotated(float(rotation_deg), about)
        if turned == current:
            return
        script = f"session.turn_model({float(rotation_deg)!r}, about={list(about)!r}"
        script += f", case={case!r})" if case else ")"
        self._set_georef(case_id, turned, script, "Turn the model")

    def try_rotation(self, rotation_deg: float | None, about=None, case: str | None = None) -> None:
        """Show a case on the map as if its model were turned to ``rotation_deg``
        (degrees counter-clockwise from east), about a model point (default: its
        origin, as the georeference's rotation turns it) - the maps turn and move,
        north follows - without writing anything: what a rotation slider shows while
        it is dragged. None: as it is. Not an undo step; :meth:`set_georef` or
        :meth:`turn_model` then keeps it."""
        case_id = self._case_id(case)
        current = self.georef(case_id)
        tried = None
        if rotation_deg is not None and current is not None:
            point = (0.0, 0.0) if about is None else (float(about[0]), float(about[1]))
            tried = current.rotated(float(rotation_deg), point)
        self.data.backgrounds.set_preview(case_id, tried)
        self.scene.georef_tried(case_id)

    def set_rotation(self, rotation_deg: float, about=None, case: str | None = None) -> None:
        """Turn a case's georeference to ``rotation_deg`` about a model point (x, y):
        that point stays where it is on the map (the Map tab's slider: the middle of
        the view). Default: the model's origin."""
        case_id = self._case_id(case)
        current = self.georef(case_id)
        if current is None:
            raise ValueError(f"{case_id}: set the georeference first (set_georef)")
        if about is None:
            turned = current.replace(rotation_deg=float(rotation_deg))
        else:
            about = [round(float(about[0]), 6), round(float(about[1]), 6)]
            turned = current.rotated(float(rotation_deg), (about[0], about[1]))
        if turned == current:
            return
        script = f"session.set_rotation({float(rotation_deg)!r}"
        if about is not None:
            script += f", about={about!r}"
        script += f", case={case!r})" if case else ")"
        self._set_georef(case_id, turned, script, "Turn the georeference")

    def _georef_file(self, case_id: str):
        from lagoon_format.geo import GeorefError
        from lagoon_format.geo import read as read_georef

        folder = self.data.case_folder(case_id)
        if folder is None:
            raise ValueError(f"{case_id}: no case folder")
        try:
            return read_georef(folder)
        except GeorefError:
            return None  # replaced by the new one

    def _set_georef(self, case_id: str, georef, script: str, label: str) -> None:
        folder = self.data.case_folder(case_id)
        if folder is None:
            raise ValueError(f"{case_id}: no case folder")
        folder.mkdir(parents=True, exist_ok=True)
        self.stack.execute(SetGeoref(folder, case_id, georef, script, label))

    def set_domain(
        self, x0: float, x1: float, y0: float, y1: float, case: str | None = None
    ) -> None:
        """The domain's horizontal extent (B 10 of control.txt, model coordinates);
        its heights stay as they are (0 to 1 m if there are none)."""
        if not (x1 > x0 and y1 > y0):
            raise ValueError(f"the domain needs x0 < x1 and y0 < y1, got {x0, x1, y0, y1}")
        case_id = self._case_id(case)
        current = self.input_file("control.txt", case_id).values("B 10") or []
        z0, z1 = (current[4], current[5]) if len(current) >= 6 else (0.0, 1.0)
        values = [float(x0), float(x1), float(y0), float(y1), float(z0), float(z1)]
        self.set_input("control.txt", "B 10", [round(v, 6) for v in values], case=case)

    def make_geo_dat(
        self,
        source: str | Path,
        crs: str | None = None,
        method: str = "tin",
        spacing: float | str | None = None,
        depths: bool = False,
        case: str | None = None,
        progress=None,
        lat_below_msl: float = 0.0,
        most_points: int | None = None,
        nearshore: str | None = None,
        dean_a: float | None = None,
        trust_depth: float | None = None,
        overlays=None,
        icesat2: bool = False,
    ) -> int:
        """Bathymetry for DIVEMesh: a GeoTIFF, ASCII grid or x y z file (in ``crs``,
        or its own; ``"model"``: already in model coordinates) interpolated (``"tin"``,
        ``"idw"``, ``"nearest"``) onto a grid over the domain and written as geo.dat
        in model coordinates, every ``spacing`` metres (default: DIVEMesh's cell size,
        B 1; ``"finest"``: the finest the data has, Kartverket's 1 m in Norway,
        Copernicus' 30 m on land elsewhere, a file's own cells), coarser where it would
        be more than ``most_points`` points (default 4 million; 0: no limit).
        ``depths``: the file gives depths (positive down). Turns G 10 on.

        No file: ``source="best"`` downloads the bathymetry for the domain
        (Kartverket's land and sea model in Norway, EMODnet for the rest of
        European seas), ``"kartverket"`` or ``"emodnet"`` one of them. With "best"
        the coast lies where Copernicus' 30 m land has it, the coarser sea sources
        held below zero there; ``lat_below_msl``: how far EMODnet's datum (the lowest
        astronomical tide) lies below mean sea level here [m], so its depths share
        the land's zero.

        Next to the coast (downloads): ``nearshore`` "dean" (the default: a beach
        profile, depth ``dean_a`` x^(2/3) at x metres from the coast, bent to meet
        the sea's data), "smooth" (the smoothest bed from the coast to the sea's
        data: creeks, mudflats) or "flat" (at most 1 m deep, as LAGOON did before),
        where the coarse sea source cannot be trusted: close to the coast, or
        shallower than ``trust_depth`` [m] (ETOPO's flat 1 and 2 m over tidal flats).
        ``overlays``: files of one's own laid over the download (paths, or dicts
        with ``path``, ``crs``, ``depths``, ``below_msl``: how far the file's zero,
        a chart's datum, lies below mean sea level), the later over the earlier;
        ICESat-2 ATL24 files (``.h5``, or a folder of them) guide the nearshore
        profile. ``icesat2``: download ATL24 for the domain (a NASA Earthdata
        login: ``EARTHDATA_TOKEN`` or ``~/.netrc``).
        ``progress(fraction, text)`` hears how far it is (and may raise
        ``bathy.Cancelled``). Returns the number of points written."""
        job = self.geo_dat_job(
            source,
            crs,
            method,
            spacing,
            depths,
            case,
            lat_below_msl,
            most_points,
            nearshore=nearshore,
            dean_a=dean_a,
            trust_depth=trust_depth,
            overlays=overlays,
            icesat2=icesat2,
        )
        job.run(progress)
        return job.finish()

    def geo_dat_job(
        self,
        source: str | Path,
        crs: str | None = None,
        method: str = "tin",
        spacing: float | str | None = None,
        depths: bool = False,
        case: str | None = None,
        lat_below_msl: float = 0.0,
        most_points: int | None = None,
        nearshore: str | None = None,
        dean_a: float | None = None,
        trust_depth: float | None = None,
        overlays=None,
        icesat2: bool = False,
    ) -> GeoDatJob:
        """:meth:`make_geo_dat` in two parts, for a GUI: ``job.run(progress)`` does
        the work (reading, downloading, writing geo.dat) and may run in a worker
        thread; ``job.finish()`` then, in the thread of the session, turns G 10 on
        and records it. Checks what it can at once (raises ValueError)."""
        from lagoon_format.geo import Georef

        from lagoonviz.core.geo import nearshore as near
        from lagoonviz.core.geo.bathy import (
            FINEST,
            WEB,
            finest_file,
            finest_web,
            geo_grid,
            load,
        )

        case_id = self._case_id(case)
        folder = self.data.case_folder(case_id)
        if folder is None:
            raise ValueError(f"{case_id}: no case folder")
        if crs == "model":
            georef = Georef("model")
        else:
            georef = self.georef(case_id)
            if georef is None:
                raise ValueError(
                    "the case has no georeference: set it first (set_georef), or give "
                    "crs='model' for a file in model coordinates"
                )
        domain = self.data.backgrounds.domain(case_id)
        topology = self.multiblock(case_id)
        if topology is not None and topology.edges:  # the blocks, with a margin round them
            from lagoonviz.core import multiblock as mb

            domain = mb.bed_area(topology, domain)
        if domain is None:
            raise ValueError("the domain is not known: set B 10 first (set_domain)")
        given_spacing = spacing
        web = isinstance(source, str) and source in WEB and not Path(source).exists()
        if web and crs == "model":
            raise ValueError("bathymetry from the web needs the case's georeference")
        if nearshore is not None and nearshore not in near.NEARSHORE:
            raise ValueError(
                f"nearshore must be one of {', '.join(near.NEARSHORE)}, got {nearshore!r}"
            )
        if dean_a is not None and not float(dean_a) > 0:
            raise ValueError(f"Dean's A must be above 0, got {dean_a}")
        specs = [near.spec_of(entry) for entry in overlays or []]
        if specs and not web:
            raise ValueError("files of one's own go over a download, not over another file")
        for spec in specs:
            if not Path(spec["path"]).exists():
                raise ValueError(f"{spec['path']}: no such file or folder")
        if icesat2 and not web:
            raise ValueError("ICESat-2 soundings go with a download")
        bathy = None
        if spacing == FINEST:
            if web:
                spacing, _ = finest_web(str(source), georef, domain[:4])
            else:
                bathy = load(Path(source).expanduser(), None if crs == "model" else crs, depths)
                if crs == "model":
                    bathy.crs = "model"
                spacing = finest_file(bathy)
        elif spacing is None:
            spacing = self.input_file("control.txt", case_id).value("B 1") or 0.0
        xs, ys = geo_grid(domain[:4], float(spacing or 0.0), most=most_points)
        code = f"session.make_geo_dat({str(source)!r}"
        for key, value, default in (
            ("crs", crs, None),
            ("method", method, "tin"),
            ("spacing", given_spacing if given_spacing is not None else spacing, None),
            ("depths", depths, False),
            ("case", case, None),
            ("lat_below_msl", float(lat_below_msl or 0.0), 0.0),
            ("most_points", most_points, None),
            ("nearshore", nearshore, None),
            ("dean_a", dean_a, None),
            ("trust_depth", trust_depth, None),
            ("overlays", specs, []),
            ("icesat2", bool(icesat2), False),
        ):
            if value != default:
                code += f", {key}={value!r}"
        job = GeoDatJob(
            self,
            case_id,
            case,
            folder,
            georef,
            xs,
            ys,
            source,
            web,
            crs,
            method,
            depths,
            code + ")",
            recipe={
                "source": str(source),
                "web": bool(web),
                "file_crs": crs,
                "method": method,
                "depths": bool(depths),
                "lat_below_msl": float(lat_below_msl or 0.0),
                "most_points": most_points,
                "nearshore": nearshore or near.DEFAULT,
                "dean_a": float(near.DEAN_A if dean_a is None else dean_a),
                "trust_depth": None if trust_depth is None else float(trust_depth),
                "overlays": specs,
                "icesat2": bool(icesat2),
                "spacing": float(xs[1] - xs[0]) if len(xs) > 1 else float(spacing or 0.0),
                "domain": [float(v) for v in domain[:4]],
                "crs": georef.crs if crs != "model" else "",
                "origin": list(georef.origin) if crs != "model" else [0.0, 0.0],
                "rotation_deg": georef.rotation_deg if crs != "model" else 0.0,
            },
        )
        job.bathy = bathy  # read already (for its finest spacing): not read again
        job.finest = float(spacing or 0.0) if given_spacing == FINEST else None
        return job

    def geo_dat_state(self, case: str | None = None) -> str:
        """Why the case's geo.dat no longer fits it, or "" (fits, or not known): made
        before the model was turned or moved on the map, in another CRS, or for a
        smaller domain. DIVEMesh would then mesh the bed of the old place;
        :meth:`remake_geo_dat` makes it again from the same source."""
        from lagoonviz.core.geo import recipe

        case_id = self._case_id(case)
        made = recipe.read(self.data.case_folder(case_id))
        return recipe.stale(made, self.georef(case_id), self.data.backgrounds.domain(case_id))

    def geo_dat_recipe(self, case: str | None = None) -> dict | None:
        """How the case's geo.dat was made (its source, spacing, the georeference and
        domain it was made for), or None when LAGOON did not make it."""
        from lagoonviz.core.geo import recipe

        return recipe.read(self.data.case_folder(self._case_id(case)))

    def remake_geo_dat_job(self, case: str | None = None) -> GeoDatJob:
        """:meth:`remake_geo_dat` in two parts (``job.run``, ``job.finish``)."""
        made = self.geo_dat_recipe(case)
        if made is None:
            raise ValueError("geo.dat was not made by LAGOON: make it in the Map tab")
        source = str(made.get("source", ""))
        if not made.get("web") and not Path(source).expanduser().is_file():
            raise ValueError(f"geo.dat's source {source} is not there any more: choose it again")
        for spec in made.get("overlays") or []:
            if not Path(str(spec.get("path", ""))).expanduser().exists():
                raise ValueError(f"geo.dat's file {spec.get('path')} is not there any more")
        trust_depth = made.get("trust_depth")
        return self.geo_dat_job(
            source,
            crs=made.get("file_crs"),
            method=str(made.get("method", "tin")),
            spacing=float(made.get("spacing") or 0.0) or None,
            depths=bool(made.get("depths", False)),
            case=case,
            lat_below_msl=float(made.get("lat_below_msl", 0.0) or 0.0),
            most_points=made.get("most_points"),
            # a geo.dat made before the nearshore profile: as it was made
            nearshore=str(made.get("nearshore", "flat")),
            dean_a=made.get("dean_a"),
            trust_depth=None if trust_depth is None else float(trust_depth),
            overlays=made.get("overlays") or None,
            icesat2=bool(made.get("icesat2", False)),
        )

    def remake_geo_dat(self, case: str | None = None, progress=None) -> int:
        """geo.dat again from the source it was made from, for the case as it is now
        (turned, moved, its domain): the same spacing, method and file. Returns the
        number of points."""
        job = self.remake_geo_dat_job(case)
        job.run(progress)
        return job.finish()
