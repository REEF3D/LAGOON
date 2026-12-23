# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""What the session's parts share: jobs and helpers."""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path

log = logging.getLogger("lagoonviz.core.session")


class GeoDatJob:
    """Making geo.dat (:meth:`Session.geo_dat_job`): ``run`` the work, then
    ``finish`` in the session's thread."""

    def __init__(
        self,
        session,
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
        code,
        recipe=None,
    ):
        self.session = session
        self.recipe = recipe
        self.case_id, self.case, self.folder = case_id, case, folder
        self.georef, self.xs, self.ys = georef, xs, ys
        self.source, self.web, self.crs = source, web, crs
        self.method, self.depths, self.code = method, depths, code
        self.count = 0
        self.sources: list[str] = []
        self.bathy = None
        #: with spacing "finest": the finest the data has [m] (the grid's may be
        #: coarser, at most MOST_POINTS points)
        self.finest: float | None = None

    def run(self, progress=None) -> int:
        """Read or download the bathymetry, carry it onto the grid, write geo.dat
        (any thread). Returns the number of points."""
        from lagoonviz.core.geo.bathy import grid_heights, load, web_heights, write_geo_dat

        def tell(fraction: float, text: str) -> None:
            if progress is not None:
                progress(max(0.0, min(1.0, fraction)), text)

        if self.web:
            made = self.recipe or {}
            overlays = self._overlays(made, tell)
            heights, self.sources = web_heights(
                self.source,
                self.georef,
                self.xs,
                self.ys,
                float(self.xs[1] - self.xs[0]),
                progress=lambda f, t: tell(0.2 + 0.6 * f, t),
                lat_below_msl=float(made.get("lat_below_msl", 0.0) or 0.0),
                nearshore=str(made.get("nearshore") or "dean"),
                dean_a=made.get("dean_a"),
                overlays=overlays,
                method=self.method,
                trust_depth=made.get("trust_depth"),
            )
        else:
            tell(0.0, f"Reading {Path(self.source).name}…")
            crs = "model" if self.crs == "model" else self.crs
            bathy = self.bathy or load(Path(self.source).expanduser(), crs, self.depths)
            if self.crs == "model":
                bathy.crs = "model"
                if bathy.raster is not None:
                    bathy.raster.crs = "model"
            tell(0.3, "Onto the grid…")
            heights = grid_heights(bathy, self.georef, self.xs, self.ys, self.method)
            self.sources = [Path(self.source).name]
        self.count = write_geo_dat(
            self.folder / "geo.dat",
            self.xs,
            self.ys,
            heights,
            progress=lambda f, t: tell(0.8 + 0.2 * f, t),
        )
        if self.recipe is not None:
            from lagoonviz.core.geo import recipe

            recipe.write(self.folder, dict(self.recipe, sources=list(self.sources)))
        return self.count

    def _overlays(self, made: dict, tell) -> list:
        """The files of one's own of the recipe, read (ICESat-2's cut to the domain),
        and ICESat-2 downloaded when asked."""
        from lagoonviz.core.geo import icesat2
        from lagoonviz.core.geo.download import _world_box
        from lagoonviz.core.geo.nearshore import Overlay, load_overlay

        box = (float(self.xs[0]), float(self.xs[-1]), float(self.ys[0]), float(self.ys[-1]))
        bounds = _world_box(self.georef, box, "EPSG:4326", pad=0.0)
        overlays = []
        for spec in made.get("overlays") or []:
            tell(0.0, f"Reading {Path(spec['path']).name}…")
            overlays.append(load_overlay(spec, bounds))
        if made.get("icesat2"):
            files = icesat2.download(bounds, progress=lambda f, t: tell(0.2 * f, t))
            overlays.insert(0, Overlay(icesat2.soundings(files, bounds), 0.0, True))
        return overlays

    def finish(self) -> int:
        """After run, in the session's thread: G 10 1, the set-up reads geo.dat
        again, the script line. Returns the number of points."""
        session = self.session
        session.geo_sources = list(self.sources)
        session.data.reload(self.case_id)  # geo.dat's points: a dataset of the case
        setup = session.data.case_setup(self.case_id, create=True)
        if setup is not None:
            setup.geo_changed()
        session.record_output(self.code)
        session.set_input("control.txt", "G 10", [1], case=self.case)
        for add in [a for a in session._missing_setup_items(self.case_id) if a.kind == "geodat"]:
            session.add_item("geodat", **add.overrides)
        session.scene.inputs_changed(self.case_id)
        session.scene.data_changed()
        return self.count


#: geo.dat as it was before the river was carved into it (Session.carve_river)
CARVE_BEFORE = "LAGOON_geo-uncarved.dat"


def _write_points(path: Path, points) -> None:
    """geo.dat from points (n, 3): x y z per line, written whole or not at all."""
    import numpy as np

    points = np.asarray(points, float)
    points = points[np.isfinite(points).all(axis=1)]
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w", encoding="ascii") as file:
        for start in range(0, len(points), 100_000):
            part = points[start : start + 100_000]
            file.write(("%.4f %.4f %.4f\n" * len(part)) % tuple(part.ravel()))
    temporary.replace(path)


def drafts_folder() -> Path:
    """Where cases started on the map wait for their folder: ``LAGOON_DRAFTS``, else
    the user's application data (``~/Library/Application Support/LAGOON/Drafts`` on
    a Mac)."""
    import sys

    given = os.environ.get("LAGOON_DRAFTS")
    if given:
        return Path(given).expanduser()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "LAGOON" / "Drafts"
    if sys.platform.startswith("win"):
        return Path(os.environ.get("APPDATA", Path.home())) / "LAGOON" / "Drafts"
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "lagoon" / "drafts"


def _new_draft() -> Path:
    """A new, empty draft folder: untitled-1, untitled-2, ..."""
    root = drafts_folder()
    root.mkdir(parents=True, exist_ok=True)
    n = 1
    while (root / f"untitled-{n}").exists():
        n += 1
    folder = root / f"untitled-{n}"
    folder.mkdir()
    return folder


def direction_of(azimuth: float, elevation: float) -> tuple[float, float, float]:
    """The unit vector towards a sun at ``azimuth`` (degrees from +x towards +y) and
    ``elevation`` (degrees above the horizon)."""
    a, e = math.radians(azimuth), math.radians(elevation)
    return (math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e))


def sun_vector(look: str | None = None) -> tuple[float, float, float]:
    """The unit vector towards the sun of a look (its own, without the session's)."""
    from lagoonviz.core.looks import DEFAULT_SUN, LOOK_SUNS

    x, y, z = LOOK_SUNS.get(look or "", DEFAULT_SUN)
    n = math.sqrt(x * x + y * y + z * z)
    return x / n, y / n, z / n


class _StatisticsJob:
    """A statistics map to work out (:meth:`Session.statistics_job`)."""

    def __init__(self, session, item_id, path, source, recipe, again) -> None:
        self.session, self.item_id, self.path = session, item_id, path
        self.source, self.recipe, self.again = source, recipe, again
        self.times = session.data.dataset_times(source)

    def run(self, progress=None) -> None:
        from lagoonviz.core import statistics

        if self.path.is_file() and not self.again:
            return
        mesh, facts = statistics.compute(self.source, self.times, self.recipe, progress)
        statistics.save(self.path, mesh, facts, self.recipe)

    def finish(self) -> Path:
        case = self.session.data.case(self.item_id)
        if case is not None:
            case.datasets.pop("statistics_" + self.path.stem, None)  # read the new one
        self.session._statistics_ready(self.item_id)
        return self.path


def _open_edges(f, tides) -> None:
    """ctrl.txt's open edges for block 0's tide faces: the B 520 zones of method 3 - 6
    (with their B 521 and B 523) made again, one a face, on background 1; B 90 1 (and
    B 92 0 when there are no waves) for REEF3D's zones."""
    zones = f.all("B 520")
    gone = {int(z[0]) for z in zones if z and len(z) > 1 and 3 <= int(z[1]) <= 6}
    for code in ("B 520", "B 521", "B 523"):
        rows = f.all(code)
        for k in reversed(range(len(rows))):
            if rows[k] and int(rows[k][0]) in gone:
                f.remove(code, k)
    taken = {int(z[0]) for z in f.all("B 520") if z}
    zone = 1
    for edge, method in tides:
        while zone in taken:
            zone += 1
        f.add("B 520", [zone, method, 0], kinds="int")
        f.add(
            "B 521", [zone, edge, 0.0, 0.0, 0.0], kinds=["int", "int", "double", "double", "double"]
        )
        f.add("B 523", [zone, 1], kinds="int")
        taken.add(zone)
    if "B 90" not in f:
        f.set("B 90", [1], kinds="int")
    if "B 92" not in f:
        f.set("B 92", [0], kinds="int")


def _g54(f, rows) -> None:
    """ctrl.txt's G 54 lines: the open faces of the blocks 1.. (the series' file
    number of types 3 and 4 an int)."""
    f.remove("G 54")
    for b, kind, value in rows:
        last = "int" if kind > 2 else "double"
        f.add("G 54", [b, kind, int(value) if kind > 2 else value], kinds=["int", "int", last])


def _window(times, values, t0: float, t1: float):
    """A series from t0 to t1: its points inside, and its values at the ends (held
    beyond its own ends)."""
    import numpy as np

    times, values = np.asarray(times, float), np.asarray(values, float)
    inside = (times > t0) & (times < t1)
    t = np.concatenate([[t0], times[inside], [t1]])
    return t, np.interp(t, times, values)


#: how porous structures first look: coloured by stone size (armour, filter
#: and core of a rubble mound apart), half see-through over the flow in them, with
#: their outlines where one layer meets the next
POROUS_LOOK = {"material": "rock", "colormap": "greys", "opacity": 0.45, "grid_lines": "dark"}


def _refined_cfd_volume(case):
    """The volume of a case's CFD run with mesh refinement (its refined blocks, the
    level set phi), whose free surface is cut from it; None for others."""
    volume = case.main_volume()
    if volume is None:
        volume = case.main_datasets().get("volume")
    if volume is None or volume.solver != "CFD" or "phi" not in volume.components:
        return None
    from lagoonviz.core.data.amr3d import RefinedVolume

    return volume if isinstance(volume, RefinedVolume) else None
