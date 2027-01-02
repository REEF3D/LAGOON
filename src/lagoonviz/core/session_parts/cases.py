# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Cases: opened, new, from a scenario or the map, drafts."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

from lagoonviz.core.commands import AddItem, Batch, OpenCase, SetMode, SetVisible
from lagoonviz.core.coupling import model_folders, read_coupled
from lagoonviz.core.data import origin
from lagoonviz.core.data.reef3d import ROLE_LABELS, ROLES, plic_marker_phi
from lagoonviz.core.data.setup import has_inputs, reads_geo_dat
from lagoonviz.core.kinds import KINDS
from lagoonviz.core.remote import is_remote
from lagoonviz.core.remote import parse as parse_address
from lagoonviz.core.scene import MODE_KINDS, MODES
from lagoonviz.core.session_parts.common import (
    POROUS_LOOK,
    _new_draft,
    _refined_cfd_volume,
    drafts_folder,
)


class CasesPart:
    """A part of :class:`Session` (module doc)."""

    def open_case(self, path: str | Path, name: str | None = None) -> str:
        """Open a REEF3D case and show its free surface and bed (its volume, time
        series and free surface lines are there, switched off; a CFD run's free
        surface is the level set phi at 0, an iso-surface of its volume), and its
        bodies. Returns the case id.

        ``path`` is a case folder, one of its ``REEF3D_*`` output folders, or a file.
        A case folder without output yet shows its set-up from the input files
        (control.txt, ctrl.txt, geo.dat): DIVEMesh's solids and a "Case set-up" item
        with the domain, the kinds of its sides, relaxation zones, gauges and probes. A
        case with results and input files gets that item too, switched off.

        The folder of a coupled run (core.coupling: a case folder per model in it) opens
        all its models; the id returned is that of the one that takes its waves from
        the others.
        """
        path = os.fspath(path)
        if not is_remote(path) and model_folders(path):
            coupled = read_coupled(path)
            opened = {}
            for model in coupled.models:
                title = (
                    f"{Path(path).name} {model.name}" if name is None else f"{name} {model.name}"
                )
                opened[model.name] = self.open_case(model.folder, title)
            return opened[coupled.main.name]
        if is_remote(path):  # on another computer: ssh://user@host/folder
            path = str(parse_address(path))
            self.data.forget_error(path)
        case = self.data.open(path)
        for message in case.skipped:  # outputs that do not read: said in the console
            self._log(f"# {message}")
        off = getattr(case, "origin", origin.NONE)
        if off:
            self._log(
                f"# Large coordinates: {off.said()} is taken off {Path(case.path).name}'s; "
                "shown as x and y from there"
            )
            if off.lost:
                self._log(
                    f"# Its files keep {off.lost:g} m apart at best (single precision so far from "
                    "0) and its cells are smaller: the grid cannot be shown as it is. Take a round "
                    "number off the coordinates in DIVEMesh and make it the georeference's origin"
                )
        children = self._shown_first(case)
        command = OpenCase(path, name, children)
        if name is None:
            given = Path(path.rpartition(":")[2] if is_remote(path) else path).expanduser()
            if given.name == "REEF3D_Case":  # REEF3D's run log folder opens its case
                given = Path(case.path)
            command.case.name = given.name or str(path)
            command.label = f"Open {command.case.name}"
        self.stack.execute(command)
        assert command.item_id is not None
        if case.setup_only:
            self._without_results.add(command.item_id)
        if case.setup_only and self.scene.mode != "setup":
            self.set_mode("setup")  # nothing has run: work on its set-up
        elif not case.setup_only and self.scene.mode == "setup":
            # results opened while working on a set-up (e.g. the case set up in LAGOON,
            # then run): the set-up leaves results out, so show them
            self.set_mode("results")
        # a run restarted in the same folder may start later: begin where it has data
        first = self.data.first_time(command.item_id)
        if first is not None and self.scene.time < first:
            self.set_time(first)
        return command.item_id

    def _shown_first(self, case) -> list[AddItem]:
        """The items a case opens with: what of its outputs, set-up and maps is shown, and
        what is there, switched off."""
        children = []
        # CFD with mesh refinement: the free surface REEF3D writes (P 180) is the level
        # set's zero on level 0 alone; the iso-surface of the refined volume has the
        # refined cells (shown instead, the P 180 surface there, switched off)
        refined = _refined_cfd_volume(case)
        main = case.main_datasets()
        # CFD's free surface at its own outputs (P 180), read instead of cut from the volume.
        # Not in a refined run (level 0 alone), nor in a tank that moves (it does not)
        water, volume = main.get("water_surface"), main.get("volume") or case.main_volume()
        leads = water is not None and refined is None
        if volume is not None and getattr(getattr(volume, "output", None), "moving", False):
            leads = False
        for role, dataset in main.items():
            kind = ROLES[role]
            props: dict[str, Any] = {}
            if sum(d.role == role for d in case.datasets.values()) > 1 or role in (
                "solid",
                "topo",
                "forcing",
                "porous",
                "cpm_bed",
                "rocks",
                "boats",
                "marina",
            ):
                props["dataset"] = dataset.key  # (solids: a structure; DIVEMesh's bed: a bed)
            variable = dataset.default_variable()
            if kind == "bathymetry" and variable == "none":
                variable = "depth"  # a bed by its depth, of every solver (made if not there)
            if variable != KINDS[kind].properties["variable"].default:
                props["variable"] = variable
            if dataset.solver == "SEASTATE":  # Hs on Turbo, arrows where the waves go
                from lagoonviz.core.data import seastate

                if kind != "seastate" and variable == seastate.DEFAULT_VARIABLE:
                    props["colormap"] = seastate.DEFAULT_COLORMAP
                if kind == "seastate" and "wave_direction" in dataset.components:
                    props["vectors_of"] = "wave_direction"
            if role == "water_surface":
                props = {"dataset": dataset.key, "iso_by": "phi", "iso_value": 0.0}
                props["variable"] = variable
                alone = volume is None
                title = "Free surface (P 180)" if refined is None else "Free surface (level 0)"
                if leads or alone:
                    title = "Free surface"
                children.append(AddItem(kind, title, props, visible=leads or alone))
                continue
            if kind == "amr_blocks":  # there, switched off: a tick shows them
                children.append(AddItem(kind, None, props, visible=False))
                continue
            if role == "porous":  # CFD's porous layers: by stone size, the flow through
                props.update(POROUS_LOOK)
                children.append(AddItem(kind, "Porous structures", props))
                continue
            if (
                role == "free_surface"
                and refined is not None
                and dataset.solver == refined.solver
                and dataset.same_run_as(refined)
            ):
                children.append(AddItem(kind, "Free surface (level 0)", props, visible=False))
                free = {"iso_by": "phi", "iso_value": 0.0}
                if sum(d.role == "volume" for d in case.datasets.values()) > 1:
                    free["dataset"] = refined.key
                if "velocity" in refined.components:
                    free["variable"] = "velocity"
                children.append(AddItem("iso_surface", "Free surface", free))
                continue
            if kind == "volume" and "phi" in dataset.components:
                # CFD: its free surface, the level set phi at 0; the volume switched off.
                # A VOF-PLIC run written with the phase marker as phi: VOF at 0.5
                children.append(AddItem(kind, None, props, visible=False))
                free = {"iso_by": "phi", "iso_value": 0.0}
                if plic_marker_phi(dataset):
                    free = {"iso_by": "VOF", "iso_value": 0.5}
                if "dataset" in props:
                    free["dataset"] = props["dataset"]
                if "velocity" in dataset.components:
                    free["variable"] = "velocity"
                title = "Free surface (from the volume)" if leads else "Free surface"
                children.append(AddItem("iso_surface", title, free, visible=not leads))
                continue
            # beside the CFD's bed, the DEM
            label = {
                "cpm_bed": "CPM bed",
                "rocks": "Rocks (static)",
                "boats": "Boats (static)",
                "marina": "Marina (static)",
            }.get(role)
            if role == "boats":
                props["material"] = "concrete"  # light hulls, not rock
            elif role == "marina":
                props["material"] = "wood"  # pontoon decks and piles
            children.append(AddItem(kind, label, props))
        for dataset in case.run_maps():  # over the water, switched off: a tick shows them
            title = ROLE_LABELS[dataset.role]
            props = {"dataset": dataset.key, "variable": dataset.default_variable()}
            children.append(AddItem("seastate", title[0].upper() + title[1:], props, visible=False))
        volume = case.main_volume()
        if volume is not None:  # in the scene, switched off: a tick shows it
            props = {}
            if sum(d.role == "volume" for d in case.datasets.values()) > 1:
                props["dataset"] = volume.key
            children.append(AddItem("volume", None, props, visible=False))
        if case.setup_only:  # not run yet: domain, sides, zones, gauges of the input
            children.append(AddItem("setup", None, {}))
            if (Path(case.path) / "control.txt").is_file():
                children.append(AddItem("grid", None, {}))  # DIVEMesh's, or control.txt's
        elif has_inputs(case.path):  # results: the set-up is there, switched off
            children.append(AddItem("setup", None, {}, visible=False))
        if (Path(case.path) / "corridor.json").is_file():  # its river corridor
            children.append(AddItem("corridor", None, {}, visible=case.setup_only))
        if (Path(case.path) / "blocks.json").is_file():  # its multi-block grid
            children.append(AddItem("multiblock", None, {}, visible=case.setup_only))
        if case.by_role("geodat") is not None and reads_geo_dat(case.path):
            # geo.dat's points, in the set-up (not when DIVEMesh leaves geo.dat out:
            # then it is another case's, left in the folder)
            children.append(AddItem("geodat", None, {}, visible=case.setup_only))
        # gauges, forces, motions and free surface lines: there, switched off (a tick
        # shows them in the 3D view and the Plots panel)
        for series in case.main_series():
            children.append(AddItem("series", series.name, {"source": series.key}, visible=False))
        for profiles in case.main_profiles():
            children.append(
                AddItem("profile", profiles.name, {"source": profiles.key}, visible=False)
            )
        for found in case.main_verticals():
            children.append(AddItem("vertical", found.name, {"source": found.key}, visible=False))
        children += self._background_for(case)
        return children

    def _mark_cases_without_results(self) -> None:
        """After a session was loaded: its cases that show nothing of a run (saved while
        they were set up) get the results they have by now."""
        self._without_results.clear()
        there = [i for i in self.scene if i.kind == "case"]
        for owner in there:
            if is_remote(str(owner.properties.get("path", ""))):
                continue  # (not waited for here)
            kinds = {
                i.kind
                for i in self.scene
                if str(i.properties.get("case", "")) == owner.id
                or (len(there) == 1 and i is not owner)
            }
            if "setup" in kinds and kinds <= {*MODE_KINDS, "basemap", "bathymetry", "structure"}:
                self._without_results.add(owner.id)
        if self._without_results:
            self._show_first_results()

    def _show_first_results(self, case_id: str | None = None) -> list[str]:
        """After a reload: a case opened before it had results (set up in LAGOON, then run)
        gets the items it would open with now: its water, bed, gauges, ... Nothing for a
        case that shows results already, or did. One undo step; the items added."""
        added: list[AddItem] = []
        hidden: list[str] = []
        for owner in [i for i in self.scene if i.kind == "case"]:
            if case_id and owner.id != case_id:
                continue
            case = self.data.case(owner.id)
            if owner.id not in self._without_results or case is None or case.setup_only:
                continue
            self._without_results.discard(owner.id)
            mine = [
                i for i in self.scene if i.kind != "case" and self.data.case_item(i.id) is owner
            ]
            for child in self._shown_first(case):
                if child.kind in (*MODE_KINDS, "basemap"):
                    continue
                key = str(child.properties.get("dataset", "") or "")
                same = [i for i in mine if i.kind == child.kind]
                shown = [d.key for i in same if (d := self.data.dataset(i.id)) is not None]
                if key in shown if key else child.kind in {i.kind for i in same}:
                    continue
                if child.kind in ("bathymetry", "structure"):  # DIVEMesh's: now the run's
                    hidden += [i.id for i in same if i.visible]
                child.properties["case"] = owner.id
                added.append(child)
        if not added:
            return []
        off = [SetVisible(self.scene, i, False) for i in dict.fromkeys(hidden)]
        # (a script opens the case with its results: nothing is left to add then)
        script = f"session.reload({case_id!r})" if case_id else "session.reload()"
        self.stack.execute(Batch([*added, *off], script, "Show the results"))
        return [child.item_id for child in added if child.item_id]

    def _background_for(self, case) -> list[AddItem]:
        """The background map a georeferenced case opens with: as its folder keeps
        it (LAGOON_map.json, from the last time it was set), else the place's best
        map; none for a case without a georeference, or whose map was taken away."""
        from lagoon_format.geo import FILE

        from lagoonviz.core.data.background import Backgrounds, map_for

        folder = Path(case.path)
        folder = folder.parent if folder.is_file() or folder.suffix == ".lagoon" else folder
        try:
            georef, _ = Backgrounds._find_georef(folder, case, (folder / FILE).is_file())
        except Exception:  # noqa: BLE001 (a georeference that does not read: no map)
            return []
        found = map_for(folder, georef, own=reads_geo_dat(folder))
        if found is None:
            return []
        visible = bool(found.pop("visible", True))
        return [AddItem("basemap", None, found, visible=visible)]

    def _remember_maps(self, event: str, item_id: str | None) -> None:
        """A background map set, shown or hidden, or taken away: kept in its case's
        folder for the next time the case opens (LAGOON_map.json)."""
        from lagoonviz.core.data.background import remember_map

        folders = self._map_folders
        if event in ("added", "changed") and item_id in self.scene:
            item = self.scene.get(item_id)
            if item.kind != "basemap":
                return
            folder = self.data.case_folder(item_id)
            if folder is None or not folder.is_dir():
                return
            folders[item_id] = (folder, self.data.case_item(item_id))
            remember_map(folder, item.properties, item.visible)
        elif event == "removed" and item_id in folders:
            # decided once the command is done: the map taken away, or its case closed
            self._maps_removed.append(folders.pop(item_id))

    def _maps_taken_away(self) -> None:
        """After a command: a background map removed while its case stays open was
        taken away (kept so, the case opens without it); with its case closed (or
        the case's opening undone) nothing changes."""
        from lagoonviz.core.data.background import remember_map

        removed, self._maps_removed = self._maps_removed, []
        for folder, case_item in removed:
            if case_item is None or case_item.id not in self.scene:
                continue
            others = [
                i
                for i in self.scene
                if i.kind == "basemap" and self.data.case_folder(i.id) == folder
            ]
            if not others:
                remember_map(folder, None)

    def new_case(self, path: str | Path, name: str | None = None) -> str:
        """Start a case in a folder (made if needed): its control.txt and ctrl.txt are
        started with a comment line if they are not there, and the case opens in the
        set-up, ready for the commands. Returns the case id."""
        folder = Path(path).expanduser()
        if folder.suffix == ".lagoon" or (folder / "zarr.json").is_file():
            raise ValueError(
                f"{folder.name} is a LAGOON store (a run's output), not a case folder: "
                f"open it with File → Open case, or start the case in {folder.parent}"
            )
        folder.mkdir(parents=True, exist_ok=True)
        for file, program in (("control.txt", "DIVEMesh"), ("ctrl.txt", "REEF3D")):
            target = folder / file
            if not target.exists():
                target.write_text(f"// {program} input of {folder.name}, started in LAGOON\n")
        return self.open_case(folder, name)

    def new_case_from_scenario(
        self, scenario, path: str | Path, name: str | None = None, **values
    ) -> str:
        """Start a case from a scenario (:mod:`lagoonviz.core.scenarios`): its
        control.txt and ctrl.txt written into the folder ``path`` (made if needed; files
        already there are not overwritten), the case opened in the set-up. ``scenario``
        is a Scenario, or its name ("wave_flume", "open_channel") with ``values``::

            session.new_case_from_scenario("wave_flume", "~/runs/flume", solver="CFD",
                                           depth=0.5, height=0.05, period=1.5)

        Returns the case id."""
        from lagoonviz.core.scenarios import scenario as make

        if isinstance(scenario, str):
            scenario = make(scenario, **values)
        elif values:
            scenario = scenario.with_values(**values)
        folder = Path(path).expanduser()
        if folder.suffix == ".lagoon" or (folder / "zarr.json").is_file():
            raise ValueError(f"{folder.name} is a LAGOON store, not a case folder")
        scenario.write(folder)
        case_id = self.open_case(folder, name)
        if self.scene.mode != "setup":
            self.set_mode("setup")
        return case_id

    # ------------------------------------------------------------- a case from the map
    def new_case_from_map(
        self,
        place=None,
        length: float = 1000.0,
        width: float | None = None,
        name: str | None = None,
    ) -> str:
        """Start a case on the map: a draft case (in LAGOON's drafts folder, see
        :func:`drafts_folder`) with a domain ``length`` x ``width`` metres (B 10, cells
        of a hundredth of the length, B 1) centred on ``place`` (a name or
        "lat, lon" to search, a :class:`~lagoonviz.core.geo.places.Place`, or (lat,
        lon)), a background map round it, in the set-up's 2D view. Draw the domain,
        add the bathymetry, then :meth:`create_case` puts it in its folder. Returns
        the case id."""
        width = length / 2 if width is None else float(width)
        folder = _new_draft()
        cell = float(f"{length / 100:.2g}")
        (folder / "control.txt").write_text(
            "// DIVEMesh input, started on the map in LAGOON\n"
            f"B 1 {cell:g}\n"
            f"B 10 0.0 {float(length):g} 0.0 {float(width):g} 0.0 1.0\n"
        )
        (folder / "ctrl.txt").write_text("// REEF3D input, started on the map in LAGOON\n")
        case_id = self.open_case(folder, name)
        for item in [i for i in self.scene if i.kind == "grid"]:
            if self.data.case_item(item.id) is self.scene.get(case_id) and item.visible:
                self.set_visible(item.id, False)  # its lines would hide the map
        if place is not None:
            self.place_case(place, case=case_id)
        if self.scene.mode != "setup":
            self.set_mode("setup")
        self.set_plan_view(True, "top")
        return case_id

    def place_case(self, place, case: str | None = None, crs: str | None = None):
        """Put the centre of a case's domain at a place on the Earth (a name or "lat,
        lon" searched for, the first place found; a Place; or (lat, lon)): its
        georeference, in its CRS (the UTM zone of the place when it has none yet, or
        when the place lies outside the area its CRS is meant for: another UTM zone,
        ETRS89 outside Europe), the rotation kept; ``crs``: another CRS in metres to
        use. Gives the case a background map if it has none. Returns the place."""
        from lagoonviz.core.geo.crs import fits, is_geographic, transformer, utm_for
        from lagoonviz.core.geo.places import Place, search

        if isinstance(place, str):
            found = search(place, near=self.location(case))
            if not found:
                raise ValueError(f"no place found for {place!r}")
            place = found[0]
        elif not isinstance(place, Place):
            lat, lon = (float(v) for v in place)
            place = Place(f"{lat:.5f}, {lon:.5f}", lat, lon, "coordinates")
        case_id = self._case_id(case)
        current = self.georef(case_id)
        if crs is None or is_geographic(crs):  # given: a CRS in metres, else the case's
            crs = current.crs if current is not None else None
            if crs is not None and not fits(crs, place.lon, place.lat):
                crs = None  # e.g. Norway's UTM zone for Mumbai: the place's own
        if crs is None or is_geographic(crs):
            crs = utm_for(place.lon, place.lat)
        rotation = current.rotation_deg if current is not None else 0.0
        big_x, big_y = transformer("EPSG:4326", crs)(place.lon, place.lat)
        domain = self.data.backgrounds.domain(case_id)
        cx, cy = ((domain[0] + domain[1]) / 2, (domain[2] + domain[3]) / 2) if domain else (0, 0)
        r = math.radians(rotation)
        origin = (
            round(float(big_x) - (cx * math.cos(r) - cy * math.sin(r)), 3),
            round(float(big_y) - (cx * math.sin(r) + cy * math.cos(r)), 3),
        )
        self.set_georef(
            crs,
            origin=origin,
            rotation_deg=rotation,
            vertical_datum=current.vertical_datum if current is not None else "",
            z_offset=current.z_offset if current is not None else 0.0,
            case=case,
        )
        owner = self.data.case_item(case_id)
        has_map = any(
            i.kind == "basemap" and (c := self.data.case_item(i.id)) is not None and c is owner
            for i in self.scene
        )
        if not has_map:
            from lagoonviz.core.data.background import SOURCE_CHOICES
            from lagoonviz.core.geo.tiles import source_for

            key = source_for(place.lon, place.lat).key
            source = next(label for label, k in SOURCE_CHOICES.items() if k == key)
            self.add_background_map(source, case=case_id)
        return place

    def location(self, case: str | None = None) -> tuple[float, float] | None:
        """Latitude and longitude of the centre of a case's domain (the open case's;
        None without a georeference or a case). A place search puts the places close
        to it first."""
        from lagoonviz.core.geo.crs import transformer

        try:
            case_id = self._case_id(case)
        except (KeyError, ValueError):
            return None
        georef = self.georef(case_id)
        if georef is None:
            return None
        domain = self.data.backgrounds.domain(case_id)
        cx, cy = ((domain[0] + domain[1]) / 2, (domain[2] + domain[3]) / 2) if domain else (0, 0)
        try:
            lon, lat = transformer(georef.crs, "EPSG:4326")(*georef.to_world(cx, cy))
        except (ValueError, OSError):
            return None
        return float(lat), float(lon)

    def is_draft(self, case: str | None = None) -> bool:
        """Whether a case is a draft started on the map, not yet in a folder of its
        own (:meth:`create_case`)."""
        folder = self.data.case_folder(self._case_id(case))
        if folder is None:
            return False
        try:
            folder.resolve().relative_to(drafts_folder().resolve())
        except ValueError:
            return False
        return True

    def create_case(
        self, folder: str | Path, case: str | None = None, overwrite: bool = False
    ) -> Path:
        """Put a case (a draft started on the map) in its folder: its input files
        (edits saved first), georef.json, geo.dat and what DIVEMesh made are copied
        there, and the case is that folder from now on (named after it). The folder
        is made if needed; files of the same names already in it are kept unless
        ``overwrite`` (then an error says which). Returns the folder."""
        import shutil

        case_id = self._case_id(case)
        source = self.data.case_folder(case_id)
        if source is None:
            raise ValueError(f"{case_id}: no case folder")
        target = Path(folder).expanduser()
        if target.resolve() == source.resolve():
            return target
        clashes = self.case_file_clashes(target, case_id)
        if clashes and not overwrite:
            raise FileExistsError(
                f"{target} already has {', '.join(clashes)}: choose another folder, or "
                "overwrite them"
            )
        self.save_inputs(case_id)
        shutil.copytree(source, target, dirs_exist_ok=True)
        self.set_property(case_id, "path", str(target))
        self.rename(case_id, target.name)
        self.scene.inputs_changed(case_id)
        return target

    def case_file_clashes(self, folder: str | Path, case: str | None = None) -> list[str]:
        """The files and folders of a case that a folder already has (what
        :meth:`create_case` would overwrite there)."""
        source = self.data.case_folder(self._case_id(case))
        target = Path(folder).expanduser()
        if source is None or not target.is_dir():
            return []
        return sorted(p.name for p in source.iterdir() if (target / p.name).exists())

    def set_mode(self, mode: str) -> None:
        """Work on the results ("results") or on the set-up ("setup") of the cases.

        In the set-up, results items are not drawn and the timeline rests; each case
        with input files gets a "Case set-up" item if it has none. Set-up items keep
        a check box of their own in each mode."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}, got {mode!r}")
        added = []
        if mode == "setup":
            for case_item in [i for i in self.scene if i.kind == "case"]:
                added += self._missing_setup_items(case_item.id)
        self.stack.execute(SetMode(self.scene, mode, added))

    def _missing_setup_items(self, case_id: str) -> list[AddItem]:
        """A "Case set-up" item for a case with input files, a "DIVEMesh grid" item
        for one with control.txt and a "geo.dat points" item for one with geo.dat, if
        it has none yet."""
        cases = [i for i in self.scene if i.kind == "case"]
        found = []
        for kind in ("setup", "grid", "geodat", "corridor", "multiblock"):
            named = {str(i.properties.get("case", "")) for i in self.scene if i.kind == kind}
            if case_id in named or (len(cases) == 1 and "" in named):
                continue
            if kind == "geodat":
                case = self.data.case(case_id)
                if (
                    case is not None
                    and case.by_role("geodat") is not None
                    and reads_geo_dat(case.path, self.input_file("control.txt", case_id))
                ):
                    found.append(AddItem(kind, None, {"case": case_id}))
                continue
            setup = self.data.case_setup(case_id)
            if setup is None or (kind == "grid" and not setup.control.exists):
                continue
            if kind == "corridor" and setup.corridor is None:
                continue
            if kind == "multiblock" and setup.multiblock is None:
                continue
            found.append(AddItem(kind, None, {"case": case_id}))
        return found
