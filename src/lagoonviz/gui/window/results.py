# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Gauges and sections placed after the run: picked in the view, read, shown."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox

from lagoonviz.core import sampling, verticals
from lagoonviz.core.difference import OVER
from lagoonviz.core.remote import is_remote
from lagoonviz.core.session_parts.results import sources_of
from lagoonviz.gui.jobs import run_job


class ResultsPart:
    """A part of :class:`MainWindow` (module doc)."""

    def _sampling_case(self, kind: str = "gauges") -> str | None:
        """The case gauges and sections are placed in: the selected item's, else the
        first with outputs to read from."""
        data = self.session.data
        cases = [i.id for i in self.session.scene if i.kind == "case"]
        chosen = self.scene_tree.selected_id()
        owner = data.case_item(chosen) if chosen else None
        if owner is not None:
            cases = [owner.id, *(c for c in cases if c != owner.id)]
        asked = sampling.Recipe(kind, [(0.0, k) for k in range(3)])
        return next((c for c in cases if sources_of(data.case(c), asked)), None)

    def place_gauges(self, *_args) -> None:
        """Click places in the 2D view from above: their time series."""
        self._place("gauges")

    def draw_section(self, *_args) -> None:
        """Draw a line in the 2D view from above; a flume is taken along its length."""
        self._place("section")

    def place_verticals(self, *_args) -> None:
        """Click places in the 2D view from above: the values from the bed to the surface."""
        self._place("verticals")

    def draw_discharge(self, *_args) -> None:
        """Draw a line in the 2D view from above, for what flows through it; across a flume
        it is given."""
        self._place("discharge")

    def draw_balance(self, *_args) -> None:
        """What flows into the domain, or into an area drawn from there."""
        self._place("balance")

    def _place(self, kind: str) -> None:
        case = self._sampling_case(kind)
        if case is None:
            what = "a run to read from: open a case"
            if kind in sampling.FLOWS and self._sampling_case() is not None:
                what = "the velocity and the depth of water in this case"
            elif kind == "verticals":
                what = "the 3D flow: open a case that wrote them (P 10 in ctrl.txt)"
            self.statusBar().showMessage(f"No outputs of {what}", 8000)
            return
        recipe = None
        if kind == "balance":
            recipe = sampling.Recipe("balance", [])
        if kind == "discharge":
            box = self._extent(case)
            across = sampling.flume(box) if box else None
            if across is not None:  # its middle, positive along the flume
                x, y = 0.5 * (box[0] + box[1]), 0.5 * (box[2] + box[3])
                ends = [(x, box[3]), (x, box[2])]
                if box[3] - box[2] > box[1] - box[0]:
                    ends = [(box[0], y), (box[1], y)]
                recipe = sampling.Recipe("discharge", sampling.put_in(ends, box))
        if kind == "section":
            box = self._extent(case)
            across = sampling.flume(box) if box else None
            if across is not None:
                ends = [(box[0], box[2]), (box[1], box[3])]
                recipe = sampling.Recipe("section", sampling.put_in(ends, box))
        self._sampling = {"case": case, "item": None, "kind": kind, "recipe": recipe}
        if recipe is not None:
            self._sampling_dialog(recipe)
        else:
            self._pick_places()

    def _extent(self, case: str):
        opened = self.session.data.case(case)
        offered = sampling.sources(opened) or verticals.sources(opened)
        try:
            box = sampling.extent(offered[0]) if offered else None
            return self.session.data.origin(case).written_box(box) if box else None
        except (OSError, ValueError):
            return None

    def _pick_places(self, points=None) -> None:
        if self.plots_mode or self.run_mode:
            self.set_mode("results")
        self._sampling["back"] = (self.viewport.two_d, getattr(self.viewport, "two_d_side", "top"))
        flat = [p[:2] for p in points] if points else None
        self.viewport.start_line_drawing(self._sampling["case"], self._sampling["kind"], flat)

    def _places_picked(self, purpose: str, points) -> None:
        wanted = getattr(self, "_sampling", None)
        if wanted is None or purpose != wanted["kind"]:
            return
        two_d, side = wanted.pop("back", (True, "top"))
        if not two_d or side != "top":
            self.viewport.set_2d(two_d, side if two_d else None)
        old = wanted["recipe"]
        if points is None:
            if old is None:
                self._sampling = None
                return
            points = old.points
        box = self._extent(wanted["case"])
        if box is not None:
            points = sampling.put_in(points, box)
        if old is not None and old.in_volume:  # the heights as they were
            heights = [p[2] for p in old.points]
            points = [(*p[:2], heights[min(k, len(heights) - 1)]) for k, p in enumerate(points)]
        recipe = sampling.Recipe(wanted["kind"], points)
        if old is not None:
            recipe.source, recipe.variables = old.source, old.variables
            recipe.spacing, recipe.name = old.spacing, old.name
            recipe.turned = old.turned
        wanted["recipe"] = recipe
        self._sampling_dialog(recipe)

    def _sampling_dialog(self, recipe) -> None:
        from lagoonviz.gui.sampling_dialog import SamplingDialog

        wanted = self._sampling
        if not recipe.name:
            folder = self.session.data.case_folder(wanted["case"])
            recipe.name = sampling.free_name(folder, recipe.kind)
        item = wanted["item"]
        also = self.session.sampling_other(item) if item else ""
        dialog = SamplingDialog(self.session, wanted["case"], recipe, self, also)
        self.sampling_dialog = dialog

        def ended(result) -> None:
            dialog.deleteLater()
            if result == QDialog.Accepted:
                self._sampling = None
                self.read_sampling(
                    dialog.recipe(), wanted["case"], wanted["item"], dialog.other_case()
                )
            elif dialog.again:
                try:
                    wanted["recipe"] = dialog.recipe()
                except ValueError:
                    pass  # (too few, or a number missing: those before)
                self._pick_places(wanted["recipe"].points if wanted["recipe"] else None)
            else:
                self._sampling = None

        dialog.finished.connect(ended)
        dialog.open()

    def _sampling_wanted(self, what: str, item_id: str) -> None:
        """A button of the Properties: edit, update, save, delete."""
        {
            "draw": self.draw_slice_again,
            "edit": self.edit_sampling,
            "update": lambda item: self.read_sampling(item=item),
            "save": self.save_sampling,
            "delete": self.delete_sampling,
            "compute": lambda item: self.compute_difference(item, again=True),
            "numbers": self.save_difference,
        }[what](item_id)

    # ------------------------------------------------------------- slices along a line
    def draw_slice(self, *_args) -> None:
        """Add → Slice along a line: clicked on the result seen from above."""
        given = {**self._target_case(), **self._target_dataset("slice")}
        case = given.get("case") or self.session.data.volume_case()
        if case is None:
            self.statusBar().showMessage(
                "No 3D output to cut: open a case that wrote one (P 10 in ctrl.txt)", 8000
            )
            return
        self._draw_cut({"case": case, "item": "", "given": given})

    def draw_slice_again(self, item_id: str) -> None:
        """A slice's line taken up again: its points dragged, added, removed."""
        from lagoonviz.core.data import cuts

        props = self.session.scene.get(item_id).properties
        case = self.session.data.case_item(item_id).id
        shift = self.session.data.origin(case).written
        try:
            points = [shift(*p) for p in cuts.read_line(str(props["line"]))]
        except ValueError:
            points = []
        self._draw_cut({"case": case, "item": item_id}, points or None)

    def _draw_cut(self, wanted: dict, points=None) -> None:
        if self.plots_mode or self.run_mode:
            self.set_mode("results")
        side = getattr(self.viewport, "two_d_side", "top")
        self._cut_drawn = wanted | {"back": (self.viewport.two_d, side)}
        self.viewport.start_line_drawing(wanted["case"], "slice", points)

    def _cut_picked(self, purpose: str, points) -> None:
        wanted, self._cut_drawn = self._cut_drawn, None
        if wanted is None or purpose != "slice":
            self._cut_drawn = wanted
            return
        two_d, side = wanted["back"]
        if not two_d or side != "top":
            self.viewport.set_2d(two_d, side if two_d else None)
        if not points:
            return
        place = self.session.data.origin(wanted["case"]).points
        line = [(sampling.tidy(x), sampling.tidy(y)) for x, y in place([p[:2] for p in points])]
        try:
            if wanted["item"] in self.session.scene:
                from lagoonviz.core.data import cuts

                text = cuts.write_line(cuts.line(line)[1])
                self.session.set_property(wanted["item"], "line", text)
                return
            item = self.session.add_slice_along(line, **wanted["given"])
        except ValueError as error:
            self.statusBar().showMessage(f"No slice: {error}", 8000)
            return
        self.scene_tree.select(item)
        self.statusBar().showMessage(
            "Colour by velocity along or velocity across shows the flow in the cut and through it",
            12000,
        )

    def add_slice_at_an_angle(self, *_args) -> None:
        """Add → Slice at an angle: through the middle, to be turned in Properties."""
        given = {**self._target_case(), **self._target_dataset("slice")}
        if not given.get("case") and self.session.data.volume_case() is None:
            self.statusBar().showMessage("No 3D output to cut in the open cases", 8000)
            return
        self.scene_tree.select(self.session.add_slice_at_an_angle(45.0, **given))

    # ------------------------------------------------------------- two runs
    def compare_runs(self, *_args) -> None:
        """Add → Difference: the two cases, of what, when."""
        from lagoonviz.gui.difference_dialog import DifferenceDialog

        dialog = DifferenceDialog(self.session, self)
        self.difference_dialog = dialog

        def open_one(which: int) -> None:
            path = QFileDialog.getExistingDirectory(
                dialog, "Open REEF3D case", str(self._last_dir())
            )
            case = self.open_case(path) if path else None
            if case:
                dialog.opened(which, case)

        def ended(result) -> None:
            dialog.deleteLater()
            if result == QDialog.Accepted:
                self.show_difference(**dialog.options())

        dialog.openWanted.connect(open_one)
        dialog.finished.connect(ended)
        dialog.open()

    def show_difference(self, **options) -> str:
        """The difference of two runs as a map; over the whole run, worked out first in a
        worker thread. Its item, "" when it cannot be made."""
        try:
            item = self.session.add_difference(compute=False, **options)
        except ValueError as error:
            self.statusBar().showMessage(f"No difference: {error}", 10000)
            return ""
        self.scene_tree.select(item)
        if options.get("over") == OVER[1]:
            self.compute_difference(item, new=True)
        else:
            self.statusBar().showMessage(
                "Red: the run is higher, blue: the reference is. The water of both is "
                "switched off, Undo brings it back",
                12000,
            )
        return item

    def compute_difference(self, item: str, again: bool = False, new: bool = False) -> None:
        """The statistics maps of a difference over the whole run, in a worker thread."""
        try:
            job = self.session.difference_job(item, again)
        except ValueError as error:
            self.statusBar().showMessage(f"No difference: {error}", 10000)
            return

        def failed(message: str) -> None:
            if new and item in self.session.scene:
                self.session.undo()
            self.statusBar().showMessage(f"No difference: {message}", 10000)

        run_job(self, "Difference", job.run, lambda _r: job.finish(), failed)

    def save_difference(self, item: str, path: str = "") -> None:
        """The numbers of a difference at every output as a CSV table."""
        if not path:
            name = self.session.scene.get(item).name.replace("−", "minus")
            path, _ = QFileDialog.getSaveFileName(
                self, "Save numbers", f"{name}.csv", "CSV (*.csv)"
            )
        if not path:
            return
        run_job(
            self,
            "Numbers",
            lambda progress: self.session.save_difference(item, path, progress),
            lambda made: self.statusBar().showMessage(f"Saved {made.name}", 6000),
            lambda message: self.statusBar().showMessage(f"Not saved: {message}", 10000),
        )

    # ------------------------------------------------------------- on the real map
    def export_map_dialog(self, *_args) -> None:
        """File → Export to map or GIS: one item for Google Earth or GIS, or a set of maps of
        the whole run."""
        from lagoonviz.core.map_export import exportable
        from lagoonviz.gui.gis_dialog import FOLDER, GisDialog, can_export
        from lagoonviz.gui.map_dialog import MapDialog
        from lagoonviz.gui.map_window import MapExport

        data = self.session.data
        selected = self.scene_tree.selected_id() or ""
        owner = data.case_item(selected) if selected else None
        cases = [i.id for i in self.session.scene if i.kind == "case"]
        if owner is not None:
            cases.sort(key=lambda c: c != owner.id)
        case = next((c for c in cases if can_export(data.case(c))), None)
        one = any(exportable(data, i.id) for i in self.session.scene)
        if case is None and not one:
            QMessageBox.information(
                self, "Export to map or GIS", "Open a case with a free surface or a bed first."
            )
            return
        window = MapExport(self)
        self.map_window, self.map_dialog, self.gis_dialog = window, None, None

        def place(item: str) -> None:
            self.map_dialog.reject()
            case = data.case_item(item)
            if case is not None:
                self.scene_tree.select(case.id)
            self.set_mode("setup")
            self.setup_panel.show_tool(self.setup_panel.map_tab)

        if one:
            dialog = MapDialog(self.session, selected, window)
            self.map_dialog = dialog
            dialog.placeWanted.connect(place)
            dialog.accepted.connect(lambda: self.export_map(dialog.target(), **dialog.options()))
            window.add(dialog, "One item", "What an item shows, for Google Earth or GIS")
        if case is not None:
            folder = Path(self._last_dir() or Path.home())
            if not is_remote(self.session.scene.get(case).properties.get("path", "")):
                folder = data.case_folder(case) or folder
            maps = GisDialog(self.session, case, str(folder / FOLDER), window)
            self.gis_dialog = maps
            maps.accepted.connect(lambda: self.write_gis(**maps.options()))
            window.add(
                maps,
                "Maps of the whole run",
                "Highest level, depth and speed, flooded land, gauges: a set for QGIS and ArcGIS",
            )
        window.finished.connect(window.deleteLater)
        window.open()

    def export_map(self, path, **options) -> None:
        """Results as a map file, written in a worker thread."""
        try:
            job = self.session.map_export(path, **options)
        except ValueError as error:
            self.statusBar().showMessage(f"Not exported: {error}", 10000)
            return

        def finish(made) -> None:
            given = ", ".join(f"{k}={v!r}" for k, v in options.items())
            self.session.record_output(
                f"session.export_map({str(path)!r}{', ' if given else ''}{given})"
            )
            names = made[0].name if len(made) == 1 else f"{len(made)} files, {made[0].name} ..."
            notes = "".join(f" · {n}" for n in job.notes)
            self.statusBar().showMessage(f"Exported {names} to {made[0].parent}{notes}", 12000)

        run_job(
            self,
            "Export to map",
            job.run,
            finish,
            lambda message: self.statusBar().showMessage(f"Not exported: {message}", 12000),
        )

    def edit_sampling(self, item_id: str) -> None:
        """Placed gauges or a section changed: places, output, variables, name."""
        recipe = self.session.sampling_recipe(item_id)
        if recipe is None:
            self.statusBar().showMessage("These are REEF3D's own: set in ctrl.txt", 8000)
            return
        case = self.session.data.case_item(item_id).id
        self._sampling = {"case": case, "item": item_id, "kind": recipe.kind, "recipe": recipe}
        self._sampling_dialog(recipe)

    def read_sampling(
        self,
        recipe=None,
        case: str | None = None,
        item: str | None = None,
        also: str | None = None,
    ) -> None:
        """Read the outputs in a worker thread, with progress, then show what was read
        (``also``: in this case too, drawn with it)."""
        found = recipe or (self.session.sampling_recipe(item) if item else None)
        title = sampling.KINDS[found.kind if found is not None else "gauges"][0]
        try:
            job = self.session.sampling_job(recipe, case=case, item=item, also=also)
        except ValueError as error:
            self.statusBar().showMessage(f"{title} not read: {error}", 10000)
            return

        def finish(_result) -> None:
            made = job.finish()
            self.scene_tree.select(made)
            self._show_plot_panel("changed", made)
            text = f"{self.session.scene.get(made).name}: {len(job.times)} outputs read"
            if job.notes:
                text += " · " + " · ".join(job.notes)
            self.statusBar().showMessage(text, 10000)

        def failed(message: str) -> None:
            self.statusBar().showMessage(f"{title} not read: {message}", 10000)

        run_job(self, title, job.run, finish, failed)

    def probe_over_time(self, item_id: str, point) -> None:
        """A gauge where the Probe tool was clicked: on the surface it hit, or in the
        volume for a slice or another cut."""
        data = self.session.data
        dataset = data.dataset(item_id) if item_id in self.session.scene else None
        if dataset is None:
            return
        case = data.case_item(item_id).id
        opened = data.case(case)
        kind = self.session.scene.get(item_id).kind
        place, source = tuple(point[:2]), ""
        if kind == "difference":  # there in both runs
            place = tuple(sampling.tidy(v) for v in place)
            other = data.reference_case(
                data.case_item(item_id), self.session.scene.get(item_id).properties
            )
            self.read_sampling(sampling.Recipe("gauges", [place]), case, also=other.id)
            return
        if dataset.role == "volume" and kind not in ("iso_surface", "iso_volume"):
            place, source = tuple(point), dataset.key
        elif dataset in sampling.sources(opened):
            source = dataset.key
        place = tuple(sampling.tidy(v) for v in place)
        self.read_sampling(sampling.Recipe("gauges", [place], source), case)

    def save_sampling(self, item_id: str, path: str = "") -> None:
        """Placed gauges or a section as a CSV table."""
        if not path:
            name = self.session.scene.get(item_id).name
            path, _ = QFileDialog.getSaveFileName(self, "Save table", f"{name}.csv", "CSV (*.csv)")
        if not path:
            return
        try:
            self.session.save_sampling(item_id, path)
        except (OSError, ValueError) as error:
            self.statusBar().showMessage(f"Not saved: {error}", 10000)
            return
        self.statusBar().showMessage(f"Saved {Path(path).name}", 6000)

    def delete_sampling(self, item_id: str) -> None:
        """The item and its file deleted, after asking (no undo)."""
        path = self.session.sampling_file(item_id)
        if path is None:
            return
        asked = QMessageBox.question(
            self,
            "Delete",
            f"Delete {self.session.scene.get(item_id).name} and its file {path.name}? "
            "It can be read again from the outputs, but this is not undone.",
        )
        if asked == QMessageBox.Yes:
            self.session.remove_sampling(item_id)
