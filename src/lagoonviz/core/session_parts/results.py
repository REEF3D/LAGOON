# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Gauges and sections placed after the run (:mod:`lagoonviz.core.sampling`)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from lagoonviz.core import sampling
from lagoonviz.core.data.series import PLACED, find_series

#: where a series and a section have their file
_FILE = ("file", "path")


class ResultsPart:
    """A part of :class:`Session` (module doc)."""

    def add_gauges(
        self,
        points: Sequence[Sequence[float]],
        source: str = "",
        variables: Sequence[str] | None = None,
        name: str = "",
        case: str | None = None,
        progress=None,
    ) -> str:
        """Gauges placed after the run: the time series at points (x, y) of its outputs,
        or at (x, y, z) in a volume. Kept as a table of wave gauges in the case's
        ``LAGOON_Gauges`` folder and added as a time series item, which is returned.
        ``source``: an output's key (default the free surface); ``variables`` besides the
        surface elevation (default velocity and depth where there are). Places are in the
        coordinates of the case's files (UTM where these are)."""
        recipe = sampling.Recipe("gauges", list(points), source, _names(variables), name=name)
        return self._sampled(recipe, case, progress)

    def add_section(
        self,
        points: Sequence[Sequence[float]],
        spacing: float = 0.0,
        source: str = "",
        variables: Sequence[str] | None = None,
        name: str = "",
        case: str | None = None,
        progress=None,
        **properties: Any,
    ) -> str:
        """A section drawn after the run: the surface, bed, depth and velocity along a
        line of two or more points (x, y), at every output. Kept in the case's
        ``LAGOON_Sections`` folder and added as a free surface line item, which is
        returned. ``spacing``: of the points along it [m] (default the grid's)."""
        recipe = sampling.Recipe(
            "section", list(points), source, _names(variables), float(spacing), name
        )
        return self._sampled(recipe, case, progress, **properties)

    def _sampled(self, recipe, case, progress, **properties) -> str:
        job = self.sampling_job(recipe, case=case, **properties)
        job.run(progress)
        return job.finish()

    def sampling_recipe(self, item_id: str) -> sampling.Recipe | None:
        """What an item's gauges or section were made from; None: they are REEF3D's."""
        path = self.sampling_file(item_id)
        return None if path is None else sampling.recipe_of(path)

    def sampling_file(self, item_id: str) -> Path | None:
        """The file of an item's placed gauges or section; None: it is not one."""
        if item_id not in self.scene:
            return None
        kind = self.scene.get(item_id).kind
        if kind == "series":
            found = self.data.series_file(item_id)
            return found.path if found is not None and found.group == PLACED else None
        if kind == "profile":
            return getattr(self.data.profile_set(item_id), "file", None)
        return None

    def update_sampling(self, item_id: str, progress=None) -> str:
        """Read placed gauges or a section again (more outputs since)."""
        job = self.sampling_job(item=item_id)
        job.run(progress)
        return job.finish()

    def save_sampling(self, item_id: str, path: str | Path) -> Path:
        """Placed gauges as a CSV table (a row per time), or a section's shown values (a
        row per place along it, with x and y, a column per time)."""
        import numpy as np

        if self.sampling_file(item_id) is None:
            raise ValueError("not placed in LAGOON")
        path = Path(path).expanduser()
        if self.scene.get(item_id).kind == "series":
            table = self.data.series(item_id)
            units = table.units
            heads = ["time [s]", *(f"{n} [{units[n]}]" if n in units else n for n in table.names)]
            rows = np.column_stack([table.time, *(table.columns[n] for n in table.names)])
        else:
            found = self.data.profile_set(item_id)
            shown = str(self.scene.get(item_id).properties.get("shows", "")) or found.usual()
            _x, times, values = found.table(shown)
            heads = ["s [m]", "x [m]", "y [m]", *(f"{shown} at {t:.6g} s" for t in times)]
            places = found.points[:, :2] + self.data.origin(item_id).shift
            rows = np.column_stack([found.s, places, values.T])
        lines = [",".join(heads)]
        lines += [",".join("" if v != v else f"{v:.10g}" for v in row) for row in rows]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def remove_sampling(self, item_id: str) -> None:
        """Delete placed gauges or a section: the item and its file."""
        path = self.sampling_file(item_id)
        if path is None:
            raise ValueError("REEF3D's own output is not deleted")
        case = self.data.case(item_id)
        found = case.series if self.scene.get(item_id).kind == "series" else case.profiles
        self.remove_item(item_id)
        path.unlink(missing_ok=True)
        for key in [k for k, v in found.items() if path in (getattr(v, a, 0) for a in _FILE)]:
            del found[key]
        self.scene.data_changed()

    def sampling_job(self, recipe=None, case: str | None = None, item: str | None = None, **more):
        """Gauges or a section in two parts, for a GUI: ``job.run(progress)`` reads the
        outputs and writes the file (it may run in a worker thread); ``job.finish()``
        then, in the session's thread, shows it and returns the item. With ``item`` its
        own are read again, as ``recipe`` says (default: as they were)."""
        if item is not None:
            path = self.sampling_file(item)
            if path is None:
                raise ValueError("these are REEF3D's own, not placed in LAGOON")
            recipe = recipe or sampling.recipe_of(path)
            if recipe is None:
                raise ValueError(f"{path.name} does not say what it was made from")
        owner = self.data.case_item(item or case or "") if item or case else None
        if owner is None:
            owner = next((i for i in self.scene if i.kind == "case"), None)
        opened = self.data.case(owner.id) if owner is not None else None
        if opened is None:
            raise ValueError("no case is open")
        offered = sampling.sources(opened, recipe.in_volume)
        if recipe.source:
            source = opened.datasets.get(recipe.source)
            if source is None:
                raise ValueError(f"no output {recipe.source!r} in the case")
        elif offered:
            source = offered[0]
        else:
            what = "a volume" if recipe.in_volume else "a free surface"
            raise ValueError(f"the case has no outputs of {what} to read from")
        if not recipe.name:
            recipe.name = sampling.free_name(opened.path, recipe.kind)
        return _SamplingJob(self, owner.id, opened, source, recipe, item, more)


class _SamplingJob:
    """Gauges or a section to read (:meth:`Session.sampling_job`)."""

    def __init__(self, session, case_id, case, source, recipe, item, properties) -> None:
        self.session, self.case_id, self.case = session, case_id, case
        self.source, self.recipe, self.item = source, recipe, item
        self.properties = properties
        self.offset = float(getattr(case, "time_offset", 0.0) or 0.0)
        self.times = session.data.dataset_times(source) - self.offset
        self.where = session.data.origin(case_id)
        self.still = session.data.still_level(case_id, source)
        self.old = session.sampling_file(item) if item else None
        bed = case.by_role("bed")
        self.bed = None
        if recipe.kind == "section" and bed is not None and bed is not source:
            self.bed = (bed, session.data.dataset_times(bed) - self.offset)
        self.path: Path | None = None
        self.notes: list[str] = []

    def run(self, progress=None) -> None:
        found = sampling.sample(
            self.source, self.times, self.recipe, self.still, self.bed, progress, self.where
        )
        self.notes = found.notes
        self.path = sampling.write(self.recipe, found, Path(self.case.path))

    def finish(self) -> str:
        """The files looked at again, and the item that shows them."""
        session, case, path = self.session, self.case, self.path
        if self.old is not None and self.old != path:
            self.old.unlink(missing_ok=True)  # renamed
        gauges = self.recipe.kind == "gauges"
        if gauges:
            kept, fresh = case.series, find_series(Path(case.path), only=PLACED)
            for key in [k for k, v in kept.items() if v.group == PLACED]:
                del kept[key]
        else:
            kept, fresh = case.profiles, sampling.find_sections(Path(case.path))
            for key in [k for k, v in kept.items() if hasattr(v, "file")]:
                del kept[key]
        kept.update(fresh)
        case.set_time_offset(0.0)  # (the new ones on the case's clock as well)
        case.set_time_offset(self.offset)
        where = (lambda v: v.path) if gauges else (lambda v: v.file)
        key = next(k for k, v in fresh.items() if where(v) == path)
        item = self.item if self.item and self.item in session.scene else None
        if item is None:
            props = {"source": key, **self.properties}
            if sum(i.kind == "case" for i in session.scene) > 1:
                props["case"] = self.case_id
            kind = "series" if gauges else "profile"
            return session.add_item(kind, name=self.recipe.name, **props)
        shown = session.scene.get(item)
        if shown.properties.get("source") != key:
            session.set_property(item, "source", key)
        if self.old != path:
            session.rename(item, self.recipe.name)
        session.scene.data_changed()
        return item


def _names(variables) -> list[str] | None:
    if variables is None:
        return None
    if isinstance(variables, str):
        variables = variables.split(",")
    return [str(v).strip() for v in variables if str(v).strip()]
