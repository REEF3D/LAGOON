# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The scene's items: slices, iso-surfaces, statistics, properties, ranges."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from lagoonviz.core.commands import (
    Batch,
    RemoveItem,
    Rename,
    SetMany,
    SetProperties,
    SetProperty,
    SetVisible,
)
from lagoonviz.core.data import cuts
from lagoonviz.core.kinds import ALONG_A_LINE, AT_AN_ANGLE, FREE_CUTS, KINDS
from lagoonviz.core.session_parts.common import _StatisticsJob, log


def variables_fitted(kind: str, properties: dict, dataset, calculated=()) -> dict[str, Any]:
    """The properties of an item that name a variable ``dataset`` has not (nor can calculate),
    with one it has: what it is coloured by, its contour lines, iso-surface, arrows, ..."""
    from lagoonviz.core.calculator import usable
    from lagoonviz.core.data.manager import BED_ARRAYS
    from lagoonviz.core.data.mesh import variable_names
    from lagoonviz.core.vectors import split_vectors

    made = variable_names(usable(list(calculated), dataset.components))
    if kind == "bathymetry":  # (made where the output has none)
        made = [*made, *BED_ARRAYS]
    names = set(dataset.variables()) | set(made) | {"none"}
    fields = {n.partition(".")[0] for n in names}
    if kind == "slice" and properties.get("normal") in FREE_CUTS and "velocity" in names:
        made = [*made, *cuts.PARTS]  # (its parts along the cut and across it)
        names |= set(cuts.PARTS)
        fields |= set(cuts.PARTS)
    vectors = [n for n, c in dataset.components.items() if c == 3]
    scalars = [n for n in [*dataset.variables(), *made] if n != "none"]
    fitted: dict[str, Any] = {}
    for key, value in properties.items():
        value = str(value)
        if key == "variable" and value not in names and value.partition(".")[0] not in fields:
            fitted[key] = dataset.default_variable()
        elif key in ("contour_by", "iso_line_of") and value not in names:
            fitted[key] = "none"
        elif key == "iso_by" and value != "none" and value.partition(".")[0] not in fields:
            fitted[key] = scalars[0] if scalars else "none"
        elif key == "vectors_of" and value != "none" and split_vectors(value)[0] not in vectors:
            fitted[key] = "none"
        elif key == "lic_of" and value != "none" and value not in vectors:
            fitted[key] = "none"
        elif key == "streamlines_of" and value != "none" and value not in vectors:
            fitted[key] = vectors[0] if vectors else "none"
    return fitted


class ItemsPart:
    """A part of :class:`Session` (module doc)."""

    def _volume_case(self, properties: dict[str, Any]) -> dict[str, Any]:
        """Properties of a new item that cuts a volume, with the case it cuts: the one
        given, else (several cases open) the first case that has a volume, named so
        the script and the saved session cut the same one. One case: left unnamed."""
        if properties.get("case") or sum(i.kind == "case" for i in self.scene) < 2:
            return properties
        case_id = self.data.volume_case()
        return {**properties, "case": case_id} if case_id else properties

    def add_of(self, kind: str, dataset: str, case: str | None = None) -> str:
        """Add an item that shows a chosen output (see :meth:`DataManager.addable`): an
        iso-surface or iso-volume of a volume, a free surface or a bed; a free surface
        of SFLOW beside NHFLOW's; a slice of an earlier run's volume. ``case``: the
        case item (several cases open). Returns the item id."""
        properties: dict[str, Any] = {"dataset": dataset}
        if case:
            properties["case"] = case
        elif sum(i.kind == "case" for i in self.scene) > 1:
            raise ValueError("several cases are open: say which one (case=)")
        from lagoonviz.core.data.manager import shows

        found = self._case_datasets(case).get(dataset)
        if found is None:
            raise ValueError(f"no output {dataset!r} in the case")
        if not shows(kind, found):
            raise ValueError(f"{found.label}: not something a {KINDS[kind].label} shows")
        if kind == "statistics":
            properties["source"] = properties.pop("dataset")
            return self.add_statistics(**properties)
        if kind == "iso_surface":
            return self.add_iso_surface(**properties)
        if kind == "iso_volume":
            return self.add_iso_volume(**properties)
        if kind == "slice":
            return self.add_slice("y", **properties)
        if kind == "streamlines":
            return self.add_streamlines(**properties)
        variable = found.default_variable()
        spec = KINDS[kind].properties.get("variable")
        if spec is not None and variable != spec.default and variable in found.variables():
            properties["variable"] = variable
        return self.add_item(kind, **properties)

    def add_moving_body(
        self,
        motion: str | Path,
        shape: str | Path = "kayak",
        time_shift: float = 0.0,
        case: str | None = None,
        name: str | None = None,
        **properties: Any,
    ) -> str:
        """A body that moves as a file says (:mod:`lagoonviz.core.data.moving`): a table with
        the columns t, x, y, z, roll, pitch, yaw. ``shape``: "kayak", or an STL file whose
        origin is that point. Other properties: ``angles`` ("degrees", "radians"), ``scale``,
        ``move_x`` ... It is not part of the simulation. Returns the item."""
        from lagoonviz.core.data.moving import MovingDataset, recipe_of

        props: dict[str, Any] = {"motion": os.fspath(motion), "time_shift": float(time_shift)}
        if os.fspath(shape) != "kayak":
            props |= {"shape": "STL file", "shape_file": os.fspath(shape)}
        props |= properties
        if case:
            props["case"] = case
        case_item = self.data._case_item_for(case or "")
        if case_item is None:
            raise ValueError("no case to put a moving body in")
        folder = Path(case_item.properties["path"])
        MovingDataset("", recipe_of(props, folder.parent if folder.is_file() else folder))
        return self.add_item("moving", name, **props)

    def _case_datasets(self, case: str | None) -> dict:
        case_item = self.data._case_item_for(case or "")
        if case_item is None:
            return {}
        try:
            return self.data.open(case_item.properties["path"]).datasets
        except (KeyError, OSError, ValueError):
            return {}

    def add_statistics(
        self,
        source: str = "",
        start: float = 0.0,
        end: float = 0.0,
        variables=None,
        wet_depth: float | None = None,
        case: str | None = None,
        progress=None,
        compute: bool = True,
        **properties: Any,
    ) -> str:
        """A statistics map of a surface output over a time window (``source``: its key,
        default the free surface; ``end`` 0: to the last output): per point the max,
        min, mean, time of the maximum and change of ``variables`` (default eta and
        velocity; a bed's elevation), the water depth's maximum, the
        significant wave height Hs from eta, when the water first arrives, how long it
        stays and the maximum inundation. Wet is a depth above ``wet_depth`` [m] (default 1 cm,
        or a little more than the film the run leaves on dry land, A 244, A 544). Worked out
        now (``compute``) and kept in the case's ``LAGOON_Statistics`` folder. Returns the
        item."""
        if isinstance(variables, (list, tuple)):
            variables = ", ".join(variables)
        props: dict[str, Any] = {
            "source": source,
            "start": float(start),
            "end": float(end),
            "of_variables": variables or "",
            **properties,
        }
        if case:
            props["case"] = case
        elif sum(i.kind == "case" for i in self.scene) > 1:
            props["case"] = next(i.id for i in self.scene if i.kind == "case")
        if wet_depth is None:
            owner = props.get("case") or next((i.id for i in self.scene if i.kind == "case"), "")
            wet_depth = self.data.wet_depth(owner) if owner else 0.01
        props["wet_depth"] = float(wet_depth)
        item = self.add_item("statistics", **props)
        if compute:
            try:
                self.compute_statistics(item, progress)
            except Exception:
                self.stack.undo()  # nothing to show: no item either
                raise
        return item

    def compute_statistics(self, item_id: str, progress=None, again: bool = False) -> Path:
        """Work a statistics item's map out (reading every output of its window) and
        keep it in the case's ``LAGOON_Statistics`` folder; a map kept for the same
        recipe is used as it is unless ``again``. Not an undo step. Returns the file."""
        job = self.statistics_job(item_id, again)
        job.run(progress)
        return job.finish()

    def statistics_job(self, item_id: str, again: bool = False):
        """:meth:`compute_statistics` in two parts, for a GUI: ``job.run(progress)``
        reads the outputs and writes the map (it may run in a worker thread);
        ``job.finish()`` then, in the session's thread, shows it."""
        item = self.scene.get(item_id)
        if item.kind != "statistics":
            raise ValueError(f"{item.name} is no statistics item")
        case = self.data.case(item_id)
        if case is None:
            raise ValueError("the case is not open")
        recipe = self.data.statistics_recipe(item.properties, case)
        if recipe is None:
            raise ValueError("the case has no free surface or bed to make statistics of")
        source = case.datasets.get(recipe.source)
        if source is None:
            raise ValueError(f"no output {recipe.source!r} in the case")
        return _StatisticsJob(
            self, item_id, self.data.statistics_file(item_id), source, recipe, again
        )

    def _statistics_ready(self, item_id: str) -> None:
        item = self.scene.get(item_id)
        dataset = self.data.dataset(item_id)
        if dataset is not None and item.properties.get("variable") not in dataset.variables():
            item.properties["variable"] = dataset.default_variable()  # (not an undo step)
        self.scene.data_changed()

    def add_slice(self, normal: str = "y", position: float | None = None, **properties: Any) -> str:
        """Add a slice through the volume; without a position it cuts the middle.
        With several cases open, ``case=`` names the one to cut (by default the
        first that has a volume).

        The position is computed here and recorded, so the script and the saved
        session cut at exactly the same place.
        """
        properties = self._volume_case(properties)
        if position is None:
            center = self.data.domain_center("slice", properties)
            position = round(center["xyz".index(normal)], 6) if center else 0.0
        properties = {**self._slice_within(properties), **properties}
        return self.add_item("slice", normal=normal, position=position, **properties)

    def add_slice_along(self, points, name: str | None = None, **properties: Any) -> str:
        """Add a slice that stands upright along a line of two or more points (x, y), like a
        curtain (a river's cross-section, along a scour hole, round a pier). Coloured by the
        velocity along it or through it with ``variable="velocity along"`` and ``"velocity
        across"`` (to the left of the line's way). Other properties as for :meth:`add_slice`."""
        line = cuts.write_line(cuts.line(points)[1])
        properties = self._volume_case(properties)
        properties = {**self._slice_within(properties), **properties}
        return self.add_item(
            "slice", name or "Slice along a line", normal=ALONG_A_LINE, line=line, **properties
        )

    def add_slice_at_an_angle(
        self,
        direction: float = 0.0,
        lean: float = 0.0,
        through: Sequence[float] | None = None,
        **properties: Any,
    ) -> str:
        """Add a slice in any direction: it runs along ``direction`` [deg, seen from above, 0
        along x, 90 along y] and leans ``lean`` [deg] from upright, through a point (x, y, z;
        default the middle of the volume)."""
        properties = self._volume_case(properties)
        if through is None:
            centre = self.data.domain_center("slice", properties) or (0.0, 0.0, 0.0)
            through = [round(v, 6) for v in centre]
        properties = {**self._slice_within(properties), **properties}
        place = {f"through_{a}": float(v) for a, v in zip("xyz", through, strict=True)}
        place |= {"direction": float(direction), "lean": float(lean)}
        return self.add_item(
            "slice", "Slice at an angle", normal=AT_AN_ANGLE, **place, **properties
        )

    def _slice_within(self, properties: dict[str, Any]) -> dict[str, Any]:
        """Where a new slice is shown, unless asked (Kelley: a CFD section only in the
        water): within the case's iso-volume, if one is shown (the water, a field's
        range); else a CFD run's slice in the water alone (phi >= 0)."""
        if "within" in properties or "water_only" in properties:
            return {}
        try:
            case_item = self.scene.get(self._case_id(properties.get("case") or None))
        except (ValueError, KeyError):
            return {}
        for item in self.scene:
            if (
                item.kind == "iso_volume"
                and item.visible
                and str(item.properties.get("iso_by", "none")) != "none"
                and self.data.case_item(item.id) is case_item
            ):
                return {"within": item.id}
        dataset = self.data.dataset_for("slice", properties)
        if dataset is not None and "phi" in dataset.components:
            return {"water_only": True}
        return {}

    def add_iso_surface(
        self, iso_by: str | None = None, iso_value: float | None = None, **properties: Any
    ) -> str:
        """Add an iso-surface of the volume where ``iso_by`` equals ``iso_value``;
        without a variable, a sensible first one (see :meth:`DataManager.iso_default`),
        recorded so the script repeats it. Other properties (e.g. ``variable`` to colour
        by, ``case``) as for :meth:`add_item`."""
        properties = self._volume_case(properties)
        if iso_by is None:
            chosen = self.data.iso_default(properties)
            iso_by, default = chosen if chosen else ("none", 0.0)
            iso_value = default if iso_value is None else iso_value
        return self.add_item(
            "iso_surface", iso_by=iso_by, iso_value=float(iso_value or 0.0), **properties
        )

    def add_iso_volume(
        self,
        iso_by: str | None = None,
        iso_min: float | None = None,
        iso_max: float | None = None,
        **properties: Any,
    ) -> str:
        """Add an iso-volume: the part of the volume where ``iso_by`` lies between
        ``iso_min`` and ``iso_max``; without a variable a first one (phi >= 0, the water
        of a CFD run; see :meth:`DataManager.iso_volume_default`), recorded so the
        script repeats it."""
        properties = self._volume_case(properties)
        if iso_by is None:
            chosen = self.data.iso_volume_default(properties)
            iso_by, low, high = chosen if chosen else ("none", 0.0, 1.0)
            iso_min = low if iso_min is None else iso_min
            iso_max = high if iso_max is None else iso_max
        return self.add_item(
            "iso_volume",
            iso_by=iso_by,
            iso_min=float(iso_min if iso_min is not None else 0.0),
            iso_max=float(iso_max if iso_max is not None else 1.0),
            **properties,
        )

    def add_streamlines(
        self, seed_normal: str = "y", seed_position: float | None = None, **properties: Any
    ) -> str:
        """Add streamlines of the volume's velocity, seeded on a plane through the
        middle of the volume (the position is recorded, like a slice's)."""
        properties = self._volume_case(properties)
        if seed_position is None:
            center = self.data.domain_center("streamlines", properties)
            seed_position = round(center["xyz".index(seed_normal)], 6) if center else 0.0
        return self.add_item(
            "streamlines", seed_normal=seed_normal, seed_position=seed_position, **properties
        )

    def remove_item(self, item_id: str) -> None:
        item = self.scene.get(item_id)
        if item.kind == "corridor":  # the corridor itself goes: its corridor.json too
            owner = self.data.case_item(item_id)
            if owner is not None and self.corridor(owner.id) is not None:
                from lagoonviz.core import corridor as corridors

                script = f"session.remove_item({item_id!r})"
                commands = [RemoveItem(i) for i in self._corridor_items(owner.id)] + [
                    self._case_file(owner.id, corridors.FILE, None, "", "corridor.json")
                ]
                self.stack.execute(Batch(commands, script, "Remove river corridor"))
                return
        if item.kind == "multiblock":  # the blocks go: their blocks.json too
            owner = self.data.case_item(item_id)
            if owner is not None and self.multiblock(owner.id) is not None:
                from lagoonviz.core import multiblock as mb

                script = f"session.remove_item({item_id!r})"
                commands = [RemoveItem(i) for i in self._multiblock_items(owner.id)] + [
                    self._case_file(owner.id, mb.FILE, None, "", "blocks.json")
                ]
                self.stack.execute(Batch(commands, script, "Remove blocks"))
                return
        self.stack.execute(RemoveItem(item_id))

    def set_property(self, item_id: str, key: str, value: Any, *, merge: bool = False) -> None:
        """Set one property.

        ``merge=True`` folds repeated changes (slider drags) into one undo step.
        """
        if key == "auto_range":
            if value:
                self.data.forget_range(item_id)  # found again, for what is shown now
            else:
                # switching it off keeps the colours as they are: the fixed range
                # starts at the automatic one
                shown = self.data.automatic_range(item_id)
                if shown is not None:
                    low, high = (float(f"{v:.6g}") for v in shown)
                    self.stack.execute(
                        SetProperties(
                            self.scene, item_id, {"auto_range": False, "vmin": low, "vmax": high}
                        )
                    )
                    return
        if key == "case" and self.scene.get(item_id).kind in ("slice", "streamlines"):
            moved = self._cut_moved_to_case(item_id, str(value))
            if moved:
                self.stack.execute(
                    SetProperties(self.scene, item_id, {**moved, **self._fitted(item_id, moved)})
                )
                return
        if key == "normal" and self.scene.get(item_id).kind == "slice":
            turned = self._slice_turned(item_id, str(value))
            if len(turned) > 1:
                self.stack.execute(SetProperties(self.scene, item_id, turned))
                return
        compared = ("source", "reference", "reference_source", "over", "start", "end")
        if key in ("dataset", "case") or (
            key in compared and self.scene.get(item_id).kind == "difference"
        ):
            fitted = self._fitted(item_id, {key: value})
            if fitted:  # what the item is coloured or cut by, made to exist in the new one
                self.stack.execute(SetProperties(self.scene, item_id, {key: value, **fitted}))
                return
        self.stack.execute(SetProperty(self.scene, item_id, key, value), merge=merge)

    def _fitted(self, item_id: str, changes: dict[str, Any]) -> dict[str, Any]:
        """An item shown from another dataset or case: its variables (colour, contour
        lines, iso-surface, arrows, streamlines) that the new one lacks, as it has them
        (a variable it has none of made the item fail at every frame: "no variable
        'phi'")."""
        item = self.scene.get(item_id)
        props = {**item.properties, **changes}
        try:
            dataset = self.data.dataset_for(item.kind, props)
        except Exception:  # noqa: BLE001 - the change itself goes through
            log.warning("%s: its variables not fitted to the new output", item_id, exc_info=True)
            return {}
        if dataset is None:
            return {}
        return variables_fitted(item.kind, item.properties, dataset, self.data.calculated(item_id))

    def _slice_turned(self, item_id: str, normal: str) -> dict[str, Any]:
        """A slice turned to another axis, an angle or a line: where it was as far as that
        goes, through the middle of the volume else; and its variables that go with a free
        cut alone."""
        item = self.scene.get(item_id)
        props, turned = item.properties, {"normal": normal}
        was = str(props.get("normal", "y"))
        dataset = self.data.dataset(item_id)
        if normal == was or normal not in ("x", "y", "z", *FREE_CUTS) or dataset is None:
            return turned
        low, high = dataset.bounds(0)
        middle = [round(float(a + b) / 2, 6) for a, b in zip(low, high, strict=True)]
        position = float(props.get("position", 0.0))
        place = dict(zip("xyz", middle, strict=True))
        if was in place:
            place[was] = position
        elif was == AT_AN_ANGLE:
            place = {a: float(props.get(f"through_{a}", 0.0)) for a in "xyz"}
        if normal in place:
            turned["position"] = place[normal]
        elif normal == AT_AN_ANGLE:
            turned |= {f"through_{a}": v for a, v in place.items()} | {"position": 0.0}
            if was in "xyz":  # as it stood
                turned |= {"direction": 90.0 if was == "x" else 0.0}
                turned |= {"lean": 90.0 if was == "z" else 0.0}
        elif not str(props.get("line", "")).strip():  # straight through the volume
            x, y = place["x"], place["y"]
            ends = [(float(low[0]), y), (float(high[0]), y)]
            if was == "x":
                ends = [(x, float(low[1])), (x, float(high[1]))]
            turned["line"] = cuts.write_line(ends)
        after = {**props, **turned}
        names = {k: v for k, v in after.items() if str(v) in cuts.PARTS}
        if names and normal not in FREE_CUTS:
            turned |= variables_fitted("slice", after, dataset, self.data.calculated(item_id))
        return turned

    def _cut_moved_to_case(self, item_id: str, case_id: str) -> dict[str, Any] | None:
        """A slice (or streamlines' seed plane) put on another case: its new properties,
        through the middle of that case's volume when its plane would miss it; None
        when it cuts it where it is."""
        item = self.scene.get(item_id)
        props = {**item.properties, "case": case_id, "dataset": ""}
        dataset = self.data.dataset_for(item.kind, props)
        if dataset is None:
            return None
        axis_key, position_key = (
            ("normal", "position") if item.kind == "slice" else ("seed_normal", "seed_position")
        )
        low, high = dataset.bounds(0)
        normal = str(item.properties.get(axis_key, "y"))
        if normal in FREE_CUTS:
            there = [float(item.properties.get(f"through_{a}", 0.0)) for a in "xyz"]
            inside = all(a <= v <= b for a, v, b in zip(low, there, high, strict=True))
            moved = {"case": case_id, "dataset": ""}
            if normal == AT_AN_ANGLE and not inside:
                middle = (round(float(a + b) / 2, 6) for a, b in zip(low, high, strict=True))
                moved |= {f"through_{a}": v for a, v in zip("xyz", middle, strict=True)}
            return moved
        axis = "xyz".index(normal)
        position = float(item.properties.get(position_key, 0.0))
        if low[axis] <= position <= high[axis]:
            return {"case": case_id, "dataset": ""}
        middle = round(float(low[axis] + high[axis]) / 2, 6)
        return {"case": case_id, "dataset": "", position_key: middle}

    def set_exaggeration(self, item_id: str, value: float, *, merge: bool = False) -> None:
        """Vertical exaggeration as an item's slider sets it: while its case has sync on
        (the default) the case's value, so every item of the case follows; else the
        item's own."""
        case = self.data.case_item(item_id)
        if case is not None and case.properties.get("sync_exaggeration", True):
            item_id = case.id
        self.set_property(item_id, "exaggeration", value, merge=merge)

    def sync_exaggeration(self, item_id: str, on: bool) -> None:
        """Switch the case-wide vertical exaggeration of an item's case on or off.

        Switching it off gives every item of the case the case's value as its own, so
        nothing jumps; one undo step.
        """
        case = self.data.case_item(item_id)
        if case is None:
            return
        changes: dict[str, dict[str, Any]] = {case.id: {"sync_exaggeration": bool(on)}}
        if not on:
            value = case.properties.get("exaggeration", 1.0)
            for other in self.scene:
                if (
                    other.id != case.id
                    and "exaggeration" in other.properties
                    and self.data.case_item(other.id) is case
                ):
                    changes[other.id] = {"exaggeration": value}
        self.stack.execute(
            SetMany(
                self.scene,
                changes,
                "Sync exaggeration" if on else "Unsync exaggeration",
                f"session.sync_exaggeration({item_id!r}, {bool(on)!r})",
            )
        )

    def set_solid_color(self, item_id: str, colour: str, same_kind: bool = False) -> None:
        """Colour an item in one solid colour ("#rrggbb"; "" automatic): Colour by
        set to Solid colour. ``same_kind``: every item of its kind alike (all DEM
        elements, all moles); one undo step."""
        kind = self.scene.get(item_id).kind
        ids = [i.id for i in self.scene if i.kind == kind] if same_kind else [item_id]
        changes = {
            i: {"solid_color": colour, "variable": "none"}
            for i in ids
            if "solid_color" in self.scene.get(i).properties
        }
        self.stack.execute(
            SetMany(
                self.scene,
                changes,
                "Solid colour" + (f" of every {kind}" if same_kind else ""),
                f"session.set_solid_color({item_id!r}, {colour!r}"
                + (", same_kind=True)" if same_kind else ")"),
            )
        )

    def set_properties(self, item_id: str, **values: Any) -> None:
        """Set several properties of one item as one undo step."""
        self.stack.execute(SetProperties(self.scene, item_id, values))

    def fit_range(self, item_id: str) -> tuple[float, float]:
        """Fix the colour range of an item to the values of the current frame (their
        min and max times the item's "range_percent")."""
        from lagoonviz.core.data.manager import auto_range, scaled_range

        mesh = self.data.load(item_id)
        if mesh is None:
            raise ValueError(f"{item_id}: no data loaded")
        props = self.scene.get(item_id).properties
        values = mesh.scalar(str(props.get("variable", "none")))
        found = auto_range(values, self.data.range_mode(item_id))
        found = self.data._about_zero(item_id, str(props.get("variable", "none")), found, values)
        low, high = scaled_range(*found, props)
        # rounded to significant digits, not decimals: k (1e-6) or epsilon (1e-10) of a
        # free surface must not become 0 to 0
        self.set_properties(
            item_id, auto_range=False, vmin=float(f"{low:.6g}"), vmax=float(f"{high:.6g}")
        )
        return low, high

    def set_visible(self, item_id: str, visible: bool) -> None:
        self.stack.execute(SetVisible(self.scene, item_id, visible))

    def rename(self, item_id: str, name: str) -> None:
        self.stack.execute(Rename(self.scene, item_id, name))

    def reload(self, case_id: str | None = None) -> list[str]:
        """Read the case folders again, keeping the scene, the time and the camera
        (new results of a running simulation). An item whose dataset the case no
        longer has shows its current one (:meth:`_follow_datasets`). Not an undo step,
        but for the first results of a case set up here (:meth:`_show_first_results`)."""
        paths = self.data.reload(case_id)
        self._follow_datasets(case_id)
        self._show_first_results(case_id)
        self.scene.data_changed()
        return paths
