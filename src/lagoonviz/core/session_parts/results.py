# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Gauges and sections placed after the run (:mod:`lagoonviz.core.sampling`)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from lagoonviz.core import discharge, sampling, verticals
from lagoonviz.core.commands import AddItem, Batch, SetVisible
from lagoonviz.core.data.series import PLACED, find_series
from lagoonviz.core.difference import OVER
from lagoonviz.core.kinds import KINDS

#: the items that are switched off under a new difference map: what it lies on or beside
_COVERED = ("free_surface", "amr", "iso_surface", "iso_volume", "seastate", "statistics")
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
        also: str | None = None,
    ) -> str:
        """Gauges placed after the run: the time series at points (x, y) of its outputs,
        or at (x, y, z) in a volume. Kept as a table of wave gauges in the case's
        ``LAGOON_Gauges`` folder and added as a time series item, which is returned.
        ``source``: an output's key (default the free surface); ``variables`` besides the
        surface elevation (default velocity and depth where there are). Places are in the
        coordinates of the case's files (UTM where these are). ``also``: another case item,
        read at the same places and drawn dashed in the same plot."""
        recipe = sampling.Recipe("gauges", list(points), source, _names(variables), name=name)
        return self._sampled(recipe, case, progress, also=also)

    def add_section(
        self,
        points: Sequence[Sequence[float]],
        spacing: float = 0.0,
        source: str = "",
        variables: Sequence[str] | None = None,
        name: str = "",
        case: str | None = None,
        progress=None,
        also: str | None = None,
        **properties: Any,
    ) -> str:
        """A section drawn after the run: the surface, bed, depth and velocity along a
        line of two or more points (x, y), at every output. Kept in the case's
        ``LAGOON_Sections`` folder and added as a free surface line item, which is
        returned. ``spacing``: of the points along it [m] (default the grid's);
        ``also``: another case item, read along the same line and drawn dashed with it."""
        recipe = sampling.Recipe(
            "section", list(points), source, _names(variables), float(spacing), name
        )
        return self._sampled(recipe, case, progress, also=also, **properties)

    def add_vertical_profiles(
        self,
        points: Sequence[Sequence[float]],
        source: str = "",
        variables: Sequence[str] | None = None,
        name: str = "",
        case: str | None = None,
        progress=None,
        also: str | None = None,
        **properties: Any,
    ) -> str:
        """Vertical profiles at places (x, y), read from the 3D outputs after the run: the
        velocity (and ``variables``, default also pressure and turbulent energy) from the bed
        to the surface at every output (:mod:`lagoonviz.core.verticals`). Kept in the case's
        ``LAGOON_Profiles`` folder and added as an item, which is returned. ``also``: another
        case item, read at the same places and drawn dashed with them. ``properties``: of the
        item, as ``when="mean over time"``, ``counted="above the bed"``, ``log_law=True``."""
        recipe = sampling.Recipe("verticals", list(points), source, _names(variables), name=name)
        return self._sampled(recipe, case, progress, also=also, **properties)

    # ------------------------------------------------------------- two runs
    def add_discharge(
        self,
        points: Sequence[Sequence[float]],
        spacing: float = 0.0,
        source: str = "",
        name: str = "",
        case: str | None = None,
        turned: bool = False,
        progress=None,
        also: str | None = None,
        **properties: Any,
    ) -> str:
        """The discharge [m3/s] through a line of two or more points (x, y), at every output:
        the velocity over the water's depth, from SFLOW's surface or the 3D output of the
        others (:mod:`lagoonviz.core.discharge`). Positive to the left of the line as it is
        given, with ``turned`` to the right. Kept as a table in the case's ``LAGOON_Gauges``
        folder, with the volume that has passed, the wetted area, the width, the mean level
        and velocity; the time series item that shows it is returned. ``also``: another case
        item, through the same line."""
        recipe = sampling.Recipe(
            "discharge", list(points), source, None, spacing, name, bool(turned)
        )
        return self._sampled(recipe, case, progress, also=also, **properties)

    def add_balance(
        self,
        points: Sequence[Sequence[float]] | None = None,
        spacing: float = 0.0,
        source: str = "",
        name: str = "",
        case: str | None = None,
        progress=None,
        also: str | None = None,
        **properties: Any,
    ) -> str:
        """The water balance of an area with the corners ``points`` (x, y), or of the whole
        rectangular domain: what flows in through its sides, the volume in it, and what is
        left over. Otherwise as :meth:`add_discharge`."""
        recipe = sampling.Recipe("balance", list(points or []), source, None, spacing, name)
        return self._sampled(recipe, case, progress, also=also, **properties)

    def add_difference(
        self,
        run: str = "",
        reference: str = "",
        source: str = "",
        over: str = "the time shown",
        compute: bool = True,
        progress=None,
        alone: bool = True,
        **properties: Any,
    ) -> str:
        """The difference of two open cases as a map (:mod:`lagoonviz.core.difference`):
        ``run`` minus ``reference`` (case items; default the last opened minus the first),
        of an output of the run (``source``: its key, default the free surface), at the
        ``time shown`` or over ``the whole run`` (highest depths, wave heights, ...).
        ``alone``: the water of both and the reference's case are switched off with it.
        Returns the item."""
        cases = [i.id for i in self.scene if i.kind == "case"]
        reference = reference or next((c for c in cases if c != run), "")
        run = run or next((c for c in reversed(cases) if c != reference), "")
        if run not in cases or reference not in cases or run == reference:
            raise ValueError("a difference needs two cases open")
        given = {"case": run, "reference": reference, "source": source, "over": over, **properties}
        spec = KINDS["difference"].properties
        unknown = [k for k in given if k not in spec]
        if unknown:
            raise ValueError(f"a difference has no {', '.join(unknown)}")
        if "wet_depth" not in given:
            given["wet_depth"] = max(self.data.wet_depth(c) for c in (run, reference))
        props = {**{k: p.default for k, p in spec.items()}, **given}
        pair = self.data.difference_pair(self.scene.get(run), props)
        whole = over == OVER[1]
        if whole:
            self.data.difference_recipes(pair, props)
        else:
            self._overlap(pair)
            if "variable" not in properties:
                made = self.data.dataset_for("difference", props)
                given["variable"] = made.default_variable()
        name = f"{self.scene.get(run).name} − {self.scene.get(reference).name}"
        add = AddItem("difference", name, given)
        commands: list = [add]
        if alone:
            for item in self.scene:
                owner = self.data.case_item(item.id)
                covered = owner is not None and owner.id == run and item.kind in _COVERED
                if item.visible and (covered or item.id == reference):
                    commands.append(SetVisible(self.scene, item.id, False))
        told = ", ".join(f"{k}={v!r}" for k, v in given.items() if k not in ("case", "variable"))
        script = f"session.add_difference(run={run!r}, {told})"
        self.stack.execute(Batch(commands, script, "Add difference"))
        item = add.item_id
        if whole and compute:
            try:
                self.compute_difference(item, progress)
            except Exception:
                self.stack.undo()  # nothing to show: no item either
                raise
        return item

    @staticmethod
    def _overlap(pair) -> None:
        """ValueError for two runs that lie at different places."""
        boxes = [sampling.extent(dataset) for _item, _case, dataset in pair]
        for d in (0, 2):
            if min(b[d + 1] for b in boxes) <= max(b[d] for b in boxes):
                raise ValueError(
                    f"{pair[0][0].name} and {pair[1][0].name} lie at different places: nothing "
                    "to compare"
                )

    def difference_job(self, item_id: str, again: bool = False):
        """The statistics maps of a difference over the whole run, in two parts for a GUI:
        ``job.run(progress)`` works them out (it may run in a worker thread), ``job.finish()``
        shows them."""
        item = self.scene.get(item_id)
        if item.kind != "difference":
            raise ValueError(f"{item.name} is no difference")
        pair = self.data.difference_pair(self.data.case_item(item_id), item.properties)
        return _DifferenceJob(
            self, item_id, self.data.difference_recipes(pair, item.properties), again
        )

    def compute_difference(self, item_id: str, progress=None, again: bool = False) -> None:
        job = self.difference_job(item_id, again)
        job.run(progress)
        job.finish()

    def difference_numbers(self, item_id: str, variable: str = "", time: float | None = None):
        """A difference in numbers (:class:`lagoonviz.core.difference.Numbers`): mean, rms,
        highest and lowest with their places, the areas flooded; of the variable shown
        unless another is named, at the time shown or another."""
        from lagoonviz.core.difference import FLOODED, numbers

        dataset = self.data.dataset(item_id)
        index = self.data.frame_index(item_id, time)
        if dataset is None or dataset.role != "difference":
            raise ValueError("no difference to say anything of")
        if index is None:
            raise ValueError("the run has no output at this time yet")
        variable = variable or str(self.scene.get(item_id).properties.get("variable", "none"))
        if variable.partition(".")[0] not in dataset.components:
            variable = dataset.default_variable()
        names = [variable, *([FLOODED] if FLOODED in dataset.components else [])]
        return numbers(dataset.read(index, names), variable)

    def save_difference(self, item_id: str, path: str | Path, progress=None) -> Path:
        """The numbers of a difference at every output as a CSV table."""
        from lagoonviz.core.difference import over_time

        dataset = self.data.dataset(item_id)
        if dataset is None or dataset.role != "difference":
            raise ValueError("no difference to save")
        variable = str(self.scene.get(item_id).properties.get("variable", "none"))
        if variable.partition(".")[0] not in dataset.components:
            variable = dataset.default_variable()
        times = [0.0] if dataset.still else self.data.dataset_times(dataset)
        path = Path(path).expanduser()
        path.write_text(over_time(dataset, variable, times, progress), encoding="utf-8")
        return path

    def _sampled(self, recipe, case, progress, also=None, **properties) -> str:
        job = self.sampling_job(recipe, case=case, also=also, **properties)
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
        if kind == "vertical":
            return getattr(self.data.vertical_set(item_id), "file", None)
        return None

    def sampling_other(self, item_id: str) -> str:
        """The case item whose values are drawn with an item's placed gauges or section,
        read at the same places; "" for none."""
        if self.sampling_file(item_id) is None:
            return ""
        if self.scene.get(item_id).kind == "series":
            return self.data.placed_in(self.data.measured_path(item_id))
        with_ = str(self.scene.get(item_id).properties.get("against", ""))
        vertical = self.scene.get(item_id).kind == "vertical"
        find = self.data.other_vertical if vertical else self.data._other_section
        return with_.partition("/")[0] if find(with_)[1] is not None else ""

    def update_sampling(self, item_id: str, progress=None) -> str:
        """Read placed gauges or a section again (more outputs since)."""
        job = self.sampling_job(item=item_id)
        job.run(progress)
        return job.finish()

    def save_sampling(self, item_id: str, path: str | Path) -> Path:
        """Placed gauges as a CSV table (a row per time), or a section's shown values (a
        row per place along it, with x and y, a column per time), or vertical profiles as they
        are shown (a row per place and height)."""
        import numpy as np

        if self.sampling_file(item_id) is None:
            raise ValueError("not placed in LAGOON")
        path = Path(path).expanduser()
        if self.scene.get(item_id).kind == "series":
            table = self.data.series(item_id)
            units = table.units
            heads = ["time [s]", *(f"{n} [{units[n]}]" if n in units else n for n in table.names)]
            rows = np.column_stack([table.time, *(table.columns[n] for n in table.names)])
        elif self.scene.get(item_id).kind == "vertical":
            heads, rows = self.data.vertical_table(item_id)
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
        found = {"series": case.series, "vertical": case.verticals}.get(
            self.scene.get(item_id).kind, case.profiles
        )
        self.remove_item(item_id)
        path.unlink(missing_ok=True)
        for key in [k for k, v in found.items() if path in (getattr(v, a, 0) for a in _FILE)]:
            del found[key]
        self.scene.data_changed()

    def sampling_job(
        self,
        recipe=None,
        case: str | None = None,
        item: str | None = None,
        also: str | None = None,
        **more,
    ):
        """Gauges or a section in two parts, for a GUI: ``job.run(progress)`` reads the
        outputs and writes the file (it may run in a worker thread); ``job.finish()``
        then, in the session's thread, shows it and returns the item. With ``item`` its
        own are read again, as ``recipe`` says (default: as they were). ``also``: a case
        item to read the same places in, for a comparison ("": none, None: as it is)."""
        if also is None and item is not None:
            also = self.sampling_other(item)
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
        offered = sources_of(opened, recipe)
        if recipe.source:
            source = opened.datasets.get(recipe.source)
            if source is None:
                raise ValueError(f"no output {recipe.source!r} in the case")
        elif offered:
            source = offered[0]
        elif recipe.kind in sampling.FLOWS:
            raise ValueError("the case has no outputs with the velocity and the depth of water")
        else:
            volume = recipe.in_volume or recipe.kind == "verticals"
            what = "a volume (P 10 in ctrl.txt)" if volume else "a free surface"
            raise ValueError(f"the case has no outputs of {what} to read from")
        if not recipe.name:
            recipe.name = sampling.free_name(opened.path, recipe.kind)
        job = _SamplingJob(self, owner.id, opened, source, recipe, item, more)
        if also:
            other = self.data.case(also) if also in self.scene else None
            if other is None or also == owner.id:
                raise ValueError("the other run is not open")
            choices = sources_of(other, recipe)
            alike = [d for d in choices if d.role == source.role] or choices
            same = [d for d in alike if d.key == source.key] or alike
            if not same:
                raise ValueError(f"{self.scene.get(also).name} has no outputs to read from")
            of = verticals if recipe.kind == "verticals" else sampling
            have = of.variables_of(same[0])
            names = recipe.variables
            twin = replace(
                recipe,
                source=same[0].key if recipe.source else "",
                variables=None if names is None else [n for n in names if n in have],
            )
            job.other = _SamplingJob(self, also, other, same[0], twin, None, {})
        elif also == "" and item is not None:
            job.alone = True  # (compared with nothing any more)
        return job


class _DifferenceJob:
    """Two statistics maps to work out (:meth:`Session.difference_job`)."""

    def __init__(self, session, item_id, recipes, again) -> None:
        self.session, self.item_id = session, item_id
        self.recipes, self.again = recipes, again

    def run(self, progress=None) -> None:
        from lagoonviz.core import statistics

        for k, (dataset, times, recipe, path) in enumerate(self.recipes):
            if path.is_file() and not self.again:
                continue

            def tell(fraction, text, k=k):
                if progress is not None:
                    which = "the run" if k == 0 else "the reference"
                    progress((k + fraction) / len(self.recipes), f"{text} of {which}")

            mesh, facts = statistics.compute(dataset, times, recipe, tell)
            statistics.save(path, mesh, facts, recipe)

    def finish(self) -> str:
        session, item = self.session, self.item_id
        if item in session.scene:
            session._statistics_ready(item)
        return item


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
        self.wet = session.data.wet_depth(case_id)
        self.old = session.sampling_file(item) if item else None
        bed = case.by_role("bed")
        self.bed = None
        if recipe.kind == "section" and bed is not None and bed is not source:
            self.bed = (bed, session.data.dataset_times(bed) - self.offset)
        self.path: Path | None = None
        self.notes: list[str] = []
        #: the same places in another run
        self.other: _SamplingJob | None = None
        self.alone = False

    def run(self, progress=None) -> None:
        if self.other is not None:
            tell = progress

            def half(first: float):
                if tell is None:
                    return None
                return lambda f, text: tell(first + 0.5 * f, text)

            self.other.run(half(0.5))
            progress = half(0.0)
        if self.recipe.kind in sampling.FLOWS:
            found = discharge.measure(
                self.source, self.times, self.recipe, progress, self.where, self.wet
            )
            self.path = discharge.write(self.recipe, found, Path(self.case.path))
            self.notes = [discharge.summary(found), *found.notes]
        elif self.recipe.kind == "verticals":
            found = verticals.sample(
                self.source, self.times, self.recipe, progress, self.where, self.wet
            )
            self.path = verticals.write(self.recipe, found, Path(self.case.path))
            self.notes = found.notes
        else:
            found = sampling.sample(
                self.source,
                self.times,
                self.recipe,
                self.still,
                self.bed,
                progress,
                self.where,
                self.wet,
            )
            self.path = sampling.write(self.recipe, found, Path(self.case.path))
            self.notes = found.notes

    @property
    def gauges(self) -> bool:
        """Kept as a table over time (a section and profiles: in files of their own)."""
        return self.recipe.kind not in ("section", "verticals")

    def _known(self) -> str:
        """The files of the case looked at again; the key of the one written."""
        case, path = self.case, self.path
        if self.old is not None and self.old != path:
            self.old.unlink(missing_ok=True)  # renamed
        gauges = self.gauges
        if self.recipe.kind == "verticals":
            kept, fresh = case.verticals, verticals.find(Path(case.path))
            kept.clear()
        elif gauges:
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
        return next(k for k, v in fresh.items() if where(v) == path)

    def finish(self) -> str:
        """The files looked at again, and the item that shows them."""
        session, path, gauges = self.session, self.path, self.gauges
        key, beside = self._known(), {}
        if self.other is not None:
            theirs = self.other._known()
            if gauges:
                beside = {"measured": str(self.other.path), "measured_shift": self.other.offset}
            else:
                beside = {"against": f"{self.other.case_id}/{theirs}"}
        elif self.alone and self.item and session.sampling_other(self.item):
            beside = {"measured": "", "measured_shift": 0.0} if gauges else {"against": ""}
        item = self.item if self.item and self.item in session.scene else None
        if item is None:
            props = {"source": key, **beside, **self.properties}
            if sum(i.kind == "case" for i in session.scene) > 1:
                props["case"] = self.case_id
            kind = "vertical" if self.recipe.kind == "verticals" else "profile"
            kind = "series" if gauges else kind
            return session.add_item(kind, name=self.recipe.name, **props)
        shown = session.scene.get(item)
        if shown.properties.get("source") != key:
            session.set_property(item, "source", key)
        for name, value in beside.items():
            if shown.properties.get(name) != value:
                session.set_property(item, name, value)
        if self.old != path:
            session.rename(item, self.recipe.name)
        session.scene.data_changed()
        return item


def sources_of(case, recipe) -> list:
    """The outputs of a case that a recipe can be read from, the best first."""
    if recipe.kind in sampling.FLOWS:
        return discharge.sources(case)
    if recipe.kind == "verticals":
        return verticals.sources(case)
    return sampling.sources(case, recipe.in_volume)


def _names(variables) -> list[str] | None:
    if variables is None:
        return None
    if isinstance(variables, str):
        variables = variables.split(",")
    return [str(v).strip() for v in variables if str(v).strip()]
