# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Sea states, tides, rivers and gauges from data, and the boundaries written from them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lagoonviz.core.commands import Batch, WriteCaseFile
from lagoonviz.core.session_parts.common import _g54, _window


class SeaPart:
    """A part of :class:`Session` (module doc)."""

    def write_tide(
        self,
        start,
        days: float = 3.0,
        step: float = 300.0,
        constants=None,
        levels=None,
        gauge=None,
        predicted: bool = False,
        harmonic: bool = False,
        ramp: float = 10800.0,
        direction: float = 0.0,
        reference=None,
        depth: float | None = None,
        current: bool = False,
        case: str | None = None,
    ):
        """The tide at the open sea for a run from ``start`` (UTC) over ``days``
        (:mod:`lagoonviz.core.tide`): from tidal ``constants`` ("M2 1.00 61" a line:
        amplitude m, Greenwich phase deg; or a file), a file of ``levels`` or a tide
        ``gauge`` (:meth:`find_gauges`, or "SOURCE:CODE"; ``predicted`` instead of
        observed), as REEF3D's background 1: background-1.dat ("t eta 0 0", or "t
        eta" with ``current``) and B 510 (mode 2, ``ramp`` s, travelling along
        ``direction`` deg), or with ``harmonic`` the constituents as B 511; with a
        ``reference`` (x, y) B 515 makes it travel from there at sqrt(g ``depth``).
        Block 0's tide faces (Blocks tab) take it. One undo step; returns the
        :class:`~lagoonviz.core.tide.Tide`."""
        from lagoonviz.core import tide as tides

        case_id = self._case_id(case)
        station = self._station(gauge, case_id) if isinstance(gauge, str) else gauge
        found = tides.make(
            start,
            days,
            step,
            constants=constants,
            levels=levels,
            gauge=station,
            predicted=predicted,
            harmonic_in_reef3d=harmonic,
            ramp=ramp,
            direction=direction,
            reference=reference,
            depth=depth,
        )

        def background(f):
            for code in ("B 510", "B 511", "B 515"):  # background 1's lines
                rows = f.all(code)
                for k in reversed(range(len(rows))):
                    if rows[k] and int(rows[k][0]) == tides.BACKGROUND:
                        f.remove(code, k)
            for code, values in found.lines:
                f.add(code, values, kinds=tides.KINDS[code])

        words = [repr(str(start))]
        for key, value, default in (
            ("days", days, 3.0),
            ("step", step, 300.0),
            ("constants", constants, None),
            ("levels", str(levels) if levels is not None else None, None),
            ("gauge", gauge if isinstance(gauge, str) else None, None),
            ("predicted", predicted, False),
            ("harmonic", harmonic, False),
            ("ramp", ramp, 10800.0),
            ("direction", direction, 0.0),
            ("reference", list(reference) if reference is not None else None, None),
            ("depth", depth, None),
            ("current", current, False),
        ):
            if value != default:
                words.append(f"{key}={value!r}")
        script = "session.write_tide(" + ", ".join(words) + (f", case={case!r})" if case else ")")
        commands = []
        if len(found.levels):
            folder = self.data.case_folder(case_id)
            if folder is None:
                raise ValueError(f"{case_id}: no case folder")
            name = f"background-{tides.BACKGROUND}.dat"
            text = tides.background_text(found.times, found.levels, current, found.source)
            commands.append(WriteCaseFile(folder / name, case_id, text, "", name))
        command = self._input_edit("ctrl.txt", case_id, background, "", "ctrl.txt")
        if command is not None:
            commands.append(command)
        if commands:
            self.stack.execute(Batch(commands, script, "Tide"))
        return found

    def write_block_series(
        self,
        block: int,
        start=None,
        days: float | None = None,
        file=None,
        glofas: bool = False,
        outflow: bool = False,
        at=None,
        scale: float = 1.0,
        case: str | None = None,
    ):
        """An open face of a block 1.. over time (REEF3D's G 54 types 3, 4): the
        discharge in at its -i face, or with ``outflow`` the water level at its +i
        face, from a ``file`` ("time value" a line: seconds from the start, or a date
        and time with ``start``) or from GloFAS (``glofas``: the river's daily
        discharge at the face's middle, or at ``at`` = (x, y), hourly from ``start``
        over ``days``); times 0 - ``days`` when both are given, the values times
        ``scale``. Writes discharge-<block>.dat (waterlevel-<block>.dat), the face's
        boundary and, if the grid was made (G 50 1), its G 54 line. One undo step;
        returns the :class:`~lagoonviz.core.multiblock.Series`."""
        import datetime as dt

        import numpy as np

        from lagoonviz.core import multiblock as mb
        from lagoonviz.core import tide as tides

        case_id = self._case_id(case)
        b = int(block)
        topology = self._multiblock_of(case_id)
        if not 0 < b < len(topology.blocks):
            raise ValueError(f"no block {block}: over time only on the blocks 1.. (G 54)")
        kind, face = ("outflow", "i1") if outflow else ("inflow", "i0")
        if glofas:
            if outflow:
                raise ValueError("GloFAS gives a discharge: an inflow, not a water level")
            if start is None or not days:
                raise ValueError("GloFAS needs the start of the run and its length (days)")
            from lagoonviz.core import sea
            from lagoonviz.core.geo import metocean as mo

            where = tuple(at) if at is not None else mb._face_middle(topology, b, face)
            t0 = mo._utc(start)
            hours, values, point, spot = sea.glofas(
                self, case_id, t0, t0 + dt.timedelta(days=float(days)), where
            )
            times = hours - t0.timestamp()
            note = sea.glofas_note(point, spot) + f"; from {t0:%Y-%m-%d %H:%M} UTC"
        elif file is not None:
            times, values = tides.read_levels(file, start)
            note = f"from {Path(file).name}" + (f", t 0 at {start} UTC" if start else "")
        else:
            raise ValueError("give a file or glofas=True")
        if days:
            times, values = _window(times, values, 0.0, float(days) * 86400.0)
        values = np.asarray(values, float) * float(scale)
        if scale != 1.0:
            note += f", times {scale:g}"
        unit = "m" if outflow else "m3/s"
        found = mb.Series(b, kind, np.asarray(times, float), values, unit, note)
        folder = self.data.case_folder(case_id)
        if folder is None:
            raise ValueError(f"{case_id}: no case folder")

        words = [str(b)]
        for key, value, default in (
            ("start", str(start) if start is not None else None, None),
            ("days", days, None),
            ("file", str(file) if file is not None else None, None),
            ("glofas", glofas, False),
            ("outflow", outflow, False),
            ("at", list(at) if at is not None else None, None),
            ("scale", scale, 1.0),
        ):
            if value != default:
                words.append(f"{key}={value!r}")
        script = "session.write_block_series(" + ", ".join(words)
        script += f", case={case!r})" if case else ")"
        changed = topology.with_bc(b, face, kind, float(values.mean()), series=b)
        commands = [
            WriteCaseFile(
                folder / found.file,
                case_id,
                mb.series_text(times, values, note, unit),
                "",
                found.file,
            ),
            self._case_file(case_id, mb.FILE, changed.text(), "", "Open face over time"),
        ]
        if self.input_file("ctrl.txt", case_id).values("G 50") == [1]:
            rows = mb.settings(changed).g54
            command = self._input_edit("ctrl.txt", case_id, lambda f: _g54(f, rows), "", "ctrl.txt")
            if command is not None:
                commands.append(command)
        self.stack.execute(Batch(commands, script, "Open face over time"))
        return found

    # ------------------------------------------------------------- the sea
    def find_storms(
        self,
        first_year: int | None = None,
        last_year: int | None = None,
        count: int = 10,
        case: str | None = None,
        progress=None,
        source: str | None = None,
    ) -> list:
        """The largest wave events at a case (default the last ten years):
        :class:`~lagoonviz.core.geo.metocean.Storm` s, the highest first. ``source``:
        "MET Norway" (NORA3), "Open-Meteo" (ERA5) or "Open-Meteo, CERRA wind" (ERA5's
        waves, CERRA's wind); default MET Norway in its waters,
        Open-Meteo elsewhere. Read at the middle of the wave generation side (else the
        domain's centre); the case needs a georeference. Not an undo step."""
        from lagoonviz.core import sea

        first, last = sea.default_years()
        found, _, _ = sea.find_storms(
            self,
            self._case_id(case),
            first_year or first,
            last_year or last,
            count,
            progress,
            source=source,
        )
        return found

    def sea_conditions(
        self, start, end, case: str | None = None, progress=None, source: str | None = None
    ) -> list[str]:
        """The sea at a case from ``start`` to ``end`` (UTC: ISO text, a datetime or
        seconds since 1970): the waves and wind and the water level and current (NORA3
        and NorKyst, or ERA5 and Météo-France's sea level with the tide from
        Open-Meteo; ``source`` as for :meth:`find_storms`), as tables in the case's
        ``LAGOON_Sea`` folder, shown as time series items (time 0 at ``start``).
        Returns the new items."""
        from lagoonviz.core import sea

        case_id = self._case_id(case)
        written = sea.conditions(self, case_id, start, end, progress, source=source)
        self.sea_notes = written.notes
        return self._show_sea_tables(case_id, written.files)

    def write_waves(self, when, case: str | None = None, apply: bool = True) -> dict:
        """The waves at a case at the hour ``when`` (UTC) from ERA5 (Open-Meteo): Hs, Tp
        and the mean direction for a JONSWAP spectrum; with ``apply`` the wave
        generation of ctrl.txt follows them (B 85 2, B 92 31, B 93, B 105; one undo
        step). For NORA3's 2D spectrum: :meth:`write_spectrum`."""
        from lagoonviz.core import sea

        return sea.waves_at(self, self._case_id(case), when, apply)

    def river_discharge(
        self,
        start,
        end,
        target: str | int = "B 60",
        case: str | None = None,
        apply: bool = True,
        at: tuple[float, float] | None = None,
    ):
        """GloFAS's discharge of the river at a case (Open-Meteo) from ``start`` to
        ``end`` (UTC), hourly, time 0 at ``start``: ``hydrograph.dat`` for ioFlow
        (``target`` "B 60", B 60 2) or ``hydrograph_Q_<n>.dat`` for side n as a patch
        (B 440, B 421); a table shown as a time series. Read at the river corridor's
        upstream end, else the inflow side's middle, else the domain's centre; ``at``
        = (x, y) to choose. With ``apply`` ctrl.txt follows (one undo step)."""
        from lagoonviz.core import sea

        case_id = self._case_id(case)
        found = sea.river(self, case_id, start, end, target, apply, at)
        self._show_sea_tables(case_id, [f for f in found.files if f.parent.name == sea.FOLDER])
        return found

    def find_gauges(
        self,
        case: str | None = None,
        sources=("Kartverket", "NOAA", "IOC"),
        count: int = 8,
        radius_km: float = 300.0,
    ) -> list:
        """The tide gauges nearest to a case (Kartverket, NOAA CO-OPS, IOC):
        :class:`~lagoonviz.core.geo.gauges.Station` s, the nearest first."""
        from lagoonviz.core import sea

        found, _ = sea.find_gauges(self, self._case_id(case), sources, count, radius_km)
        return found

    def gauge_levels(
        self, station, start, end, case: str | None = None, progress=None
    ) -> list[str]:
        """The water levels measured at a gauge (:meth:`find_gauges`; or its source and
        code as "NOAA:8518750") from ``start`` to ``end`` (UTC), with the tide
        predicted where its source has it, as a table in ``LAGOON_Sea`` shown as a time
        series (time 0 at ``start``): to compare a run with. Returns the new items."""
        from lagoonviz.core import sea

        case_id = self._case_id(case)
        station = self._station(station, case_id)
        _, table = sea.gauge_levels(self, case_id, station, start, end, progress)
        return self._show_sea_tables(case_id, [table])

    def gauge_boundaries(
        self, station, start, end, sides, case: str | None = None, apply: bool = True
    ) -> list:
        """A gauge's observed water level as the water level at sides of a case's
        domain (``hydrograph_FSF_<n>.dat``; with ``apply`` B 440, B 422: one undo step).
        Returns the files written."""
        from lagoonviz.core import sea

        case_id = self._case_id(case)
        station = self._station(station, case_id)
        return sea.gauge_boundaries(self, case_id, station, start, end, list(sides), apply)

    def _station(self, station, case_id: str):
        """A gauge given as a Station, or as "SOURCE:CODE" (found near the case)."""
        from lagoonviz.core.geo.gauges import Station

        if isinstance(station, Station):
            return station
        source, _, code = str(station).partition(":")
        for found in self.find_gauges(case_id, sources=(source,), count=10**6, radius_km=1e9):
            if found.code == code:
                return found
        raise ValueError(f"no gauge {station!r}")

    def _show_sea_tables(self, case_id: str, files: list[Path]) -> list[str]:
        self.data.reload(case_id)
        case = self.data.case(case_id)
        added = []
        for path in files:
            found = None
            if case is not None:
                found = next(
                    (f for f in case.series.values() if f.path.resolve() == path.resolve()), None
                )
            if found is None:
                continue
            shown = [
                i
                for i in self.scene
                if i.kind == "series"
                and i.properties.get("source") == found.key
                and self.data.case_item(i.id).id == case_id
            ]
            if shown:
                added.append(shown[0].id)
                continue
            added.append(self.add_item("series", name=found.name, source=found.key, case=case_id))
        return added

    def write_spectrum(
        self, when, case: str | None = None, apply: bool = True, half_width: float = 90.0
    ) -> dict:
        """NORA3's 2D wave spectrum at a case at ``when`` (UTC) as REEF3D's
        ``spectrum-file-2d.dat`` in the case folder; with ``apply`` the wave
        generation of ctrl.txt follows it (B 85 11, B 92 31, B 93, B 105, B 130 1; one
        undo step, saved with the input files). Returns Hs, Tp, the direction in the
        model and the file."""
        from lagoonviz.core import sea

        return sea.spectrum(self, self._case_id(case), when, apply, half_width)

    def write_boundaries(
        self,
        start,
        end,
        sides=None,
        case: str | None = None,
        apply: bool = True,
        progress=None,
        source: str | None = None,
    ) -> list:
        """The water level and discharge along the sides of a case's domain from
        ``start`` to ``end`` (UTC; NorKyst, or Open-Meteo's sea level and current with
        the depth from the case's bed; ``source`` as for :meth:`find_storms`): REEF3D's
        ``hydrograph_FSF_<n>.dat`` and ``hydrograph_Q_<n>.dat`` per side in the water
        (n: 1 x min, 2 y max, 3 y min, 4 x max; ``sides`` to choose), a table of them
        shown as a time series; with ``apply`` ctrl.txt gets the patches (B 440, B 421,
        B 422; one undo step). Returns the sides written."""
        from lagoonviz.core import sea

        case_id = self._case_id(case)
        chosen = sea.boundaries(self, case_id, start, end, sides, apply, progress, source=source)
        folder = self.data.case_folder(case_id)
        if chosen and folder is not None:
            from lagoonviz.core.geo.metocean import _utc

            table = folder / sea.FOLDER / f"Boundaries-{_utc(start):%Y%m%d%H}.dat"
            self._show_sea_tables(case_id, [table])
        return chosen

    def add_background_map(self, source: str = "Kartverket topo", **properties: Any) -> str:
        """A background map round a georeferenced case: map tiles (``source``, see
        ``kinds.BASEMAP_SOURCES``), or ``source="GeoTIFF file", file=...``."""
        return self.add_item("basemap", source=source, **properties)
