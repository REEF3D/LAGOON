# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Opening and saving: cases, sessions, exports, reloading, screenshots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, QTimer
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QInputDialog,
    QLineEdit,
    QMessageBox,
    QProgressDialog,
)

from lagoonviz.core import SESSION_EXTENSION
from lagoonviz.core.remote import is_remote
from lagoonviz.gui.jobs import Cancelled, run_job
from lagoonviz.gui.window.common import FOLLOW_SECONDS, SESSION_FILTER


class FilesPart:
    """A part of :class:`MainWindow` (module doc)."""

    def new_session(self) -> None:
        if self.confirm_discard():
            self.session.reset()
            self.dirty = False
            self._update_title()

    def open_case_dialog(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Open REEF3D case", self._last_dir())
        if path:
            self.open_case(path)

    def new_case_dialog(self) -> str | None:
        """File → New case: a folder (made in the dialog) for a case's input files."""
        path = QFileDialog.getExistingDirectory(
            self, "Folder of the new case (make one with New Folder)", self._last_dir()
        )
        if not path:
            return None
        try:
            case_id = self.session.new_case(path)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Could not start the case", str(error))
            return None
        self._remember_dir(path)
        self.setup_panel.refresh()
        dock = self.docks["setup"]
        dock.show()
        dock.raise_()
        self.statusBar().showMessage(
            f"New case {Path(path).name}: add DIVEMesh's commands (control.txt: domain B 10, "
            "cells B 1) and REEF3D's (ctrl.txt) in the Set-up panel, then Save",
            15000,
        )
        return case_id

    def new_case_from_scenario_dialog(self) -> str | None:
        """File → New case from a scenario: a wave flume or an open channel from a few
        values (gui.panels.scenario_dialog), then the case in the set-up at its *Ready
        to run?* page."""
        from lagoonviz.gui.panels.scenario_dialog import ScenarioDialog

        dialog = ScenarioDialog(self._last_dir(), self)
        self._scenario_dialog = dialog  # (for tests and scripts while it is open)
        if dialog.exec() != QDialog.Accepted:
            return None
        return self.create_scenario_case(dialog.scenario(), dialog.target())

    def create_scenario_case(self, scenario, folder) -> str | None:
        """A case from a scenario in ``folder``, shown in the set-up's Ready to run?"""
        try:
            case_id = self.session.new_case_from_scenario(scenario, folder)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Could not start the case", str(error))
            return None
        self._remember_dir(str(Path(folder).parent))
        panel = self.setup_panel
        panel.refresh()
        dock = self.docks["setup"]
        dock.show()
        dock.raise_()
        panel.tabs.setCurrentWidget(panel.guided)
        panel.guided.select("ready")
        self.statusBar().showMessage(
            f"New case {Path(folder).name}: {scenario.title.lower()} for "
            f"REEF3D::{scenario.solver}. Run DIVEMesh, then REEF3D (Ready to run?)",
            15000,
        )
        return case_id

    def new_coupled_case_dialog(self) -> str | None:
        """File → New coupled case: a CFD box in an FNPF case (gui.coupling_dialog), both
        opened, the box's case in the set-up."""
        from lagoonviz.gui.coupling_dialog import CouplingDialog

        cases = [
            str(folder)
            for item in self.session.scene
            if item.kind == "case"
            and (folder := self.session.data.case_folder(item.id)) is not None
            and not self.session.inputs_modified(item.id)
        ]
        dialog = CouplingDialog(cases, self._last_dir(), self)
        self._coupling_dialog = dialog  # (for tests and scripts while it is open)
        if dialog.exec() != QDialog.Accepted:
            return None
        return self.open_coupled_case(dialog.target())

    def open_coupled_case(self, folder) -> str | None:
        """A coupled case, just made: its models opened, the box's set-up shown."""
        case_id = self.open_case(folder)
        if case_id is None:
            return None
        self._remember_dir(str(Path(folder).parent))
        panel = self.setup_panel
        panel.refresh()
        self.docks["setup"].show()
        self.docks["setup"].raise_()
        panel.case_box.setCurrentIndex(max(panel.case_box.findData(case_id), 0))
        panel.tabs.setCurrentWidget(panel.guided)
        panel.guided.select("ready")
        self.statusBar().showMessage(
            f"New coupled case {Path(folder).name}. Run REEF3D (Ready to run?) runs its models "
            "together",
            15000,
        )
        return case_id

    def new_case_from_map_dialog(self) -> str | None:
        """File → New case from map: where (a place name or latitude, longitude), then
        a draft case there, with a map, in the set-up's 2D view and the Map tab."""
        from lagoonviz.core.geo.places import search

        text, ok = QInputDialog.getText(
            self,
            "New case from map",
            "Where? A place name (Nidelva; Nidelva, Arendal: name, municipality) or "
            "latitude, longitude (63.44, 10.40). Leave it empty to find the place later "
            "in the Map tab.",
            QLineEdit.EchoMode.Normal,
            "Trondheim",
        )
        if not ok:
            return None
        place = None
        if text.strip():
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                found = search(text, near=self.session.location() or (63.4365, 10.398))
            except OSError as error:
                found = []
                QMessageBox.warning(self, "Place search", f"{error}\nType latitude, longitude.")
            finally:
                QApplication.restoreOverrideCursor()
            if len(found) > 1:
                labels = [p.label() for p in found]
                chosen, ok = QInputDialog.getItem(
                    self, "New case from map", "Which one?", labels, 0, False
                )
                if not ok:
                    return None
                found = [found[labels.index(chosen)]]
            place = found[0] if found else None
            if place is None:
                self.statusBar().showMessage(f"Nothing found for {text!r}", 8000)
        try:
            case_id = self.session.new_case_from_map(place)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Could not start the case", str(error))
            return None
        self.setup_panel.refresh()
        dock = self.docks["setup"]
        dock.show()
        dock.raise_()
        self.setup_panel.show_tool(self.setup_panel.map_tab)
        self.statusBar().showMessage(
            "A draft case on the map: Draw on the map (the domain), Bathymetry (geo.dat), "
            "then Create case… puts it in a folder",
            15000,
        )
        return case_id

    def open_output_dialog(self) -> None:
        """File → Open output file: the folder's files grouped into series (as
        ParaView lists them); a series opens with its case."""
        from lagoonviz.gui.open_output import choose_output

        path = choose_output(self._last_dir(), self)
        if path:
            self.open_case(path)

    def open_remote_dialog(self) -> None:
        """File → Open case on another computer: its address, then the case in a thread
        (gui.open_remote)."""
        from lagoonviz.gui.open_remote import RemoteDialog, earlier_addresses

        dialog = RemoteDialog(earlier_addresses(self.settings), self)
        if dialog.exec() == QDialog.Accepted:
            self.open_remote(dialog.chosen())

    def open_remote(self, address, opened=None) -> None:
        """Open a case on another computer without stopping the window meanwhile."""
        from lagoonviz.core.remote import parse
        from lagoonviz.gui.open_remote import open_remote, show_problem

        def failed(message: str) -> None:
            show_problem(self, "Could not open case", message)

        open_remote(self, parse(address), opened, failed)

    def open_case(self, path: str | Path) -> str | None:
        """Open a REEF3D case into the session; returns the case item id (None: not
        opened, or on another computer and opened once it is there)."""
        if is_remote(path):
            from lagoonviz.core.remote.case import is_prepared

            try:
                ready = is_prepared(path)
            except ValueError as error:
                QMessageBox.warning(self, "Could not open case", str(error))
                return None
            if not ready:
                self.open_remote(path)
                return None
        self.statusBar().showMessage(f"Opening {path} ...")
        try:
            case_id = self.session.open_case(path)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Could not open case", str(error))
            self.statusBar().clearMessage()
            return None
        self._remember_dir(path)
        self.timeline.update_range()  # the whole case is in now: first output, end
        case = self.session.data.case(case_id)
        summary = ", ".join(f"{d.label} ({len(d)} frames)" for d in case.datasets.values())
        self.statusBar().showMessage(f"Opened {Path(path).name}: {summary}", 10000)
        self._suggest_streaming(case)
        self.viewport.reframe()
        if self.viewport2 is not None:
            self.viewport2.reframe()
        self.scene_tree.select(self._main_item(case_id))
        return case_id

    def _main_item(self, case_id: str) -> str:
        """The item to show in the properties after opening a case: its free surface,
        else its bed, else the case itself (not the last item added, a gauge plot)."""
        data = self.session.data
        for kind in ("amr", "free_surface", "bathymetry"):
            for item in self.session.scene:
                if item.kind == kind and getattr(data.case_item(item.id), "id", None) == case_id:
                    return item.id
        return case_id

    def open_session_dialog(self) -> None:
        if not self.confirm_discard():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open session", self._last_dir(), SESSION_FILTER
        )
        if path:
            self.open_session(path)

    def open_session(self, path: str | Path) -> None:
        try:
            self.session.load(path)
        except (OSError, ValueError, KeyError) as error:
            QMessageBox.warning(self, "Could not open session", str(error))
            return
        self._remember_dir(path)
        self.dirty = False
        self._update_title()
        self.statusBar().showMessage(f"Opened {path}", 5000)

    def save_session(self) -> bool:
        if self.session.path is None:
            return self.save_session_as()
        return self.save_session_to(self.session.path)

    def save_session_as(self) -> bool:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save session", self._last_dir(), SESSION_FILTER
        )
        if not path:
            return False
        if not Path(path).suffix:
            path += SESSION_EXTENSION
        return self.save_session_to(path)

    def save_session_to(self, path: str | Path) -> bool:
        try:
            self.session.save(path)
        except OSError as error:
            QMessageBox.warning(self, "Could not save session", str(error))
            return False
        self._remember_dir(path)
        self.dirty = False
        self._update_title()
        self.statusBar().showMessage(f"Saved {path}", 5000)
        return True

    def export_script_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export script", self._last_dir(), "Python script (*.py)"
        )
        if path:
            self.export_script(path)

    def export_script(self, path: str | Path) -> None:
        Path(path).write_text(self.session.to_script(), encoding="utf-8")
        self.statusBar().showMessage(f"Script written to {path}", 5000)

    def export_gis(self, *_args) -> None:
        """File → GIS maps of the run: GeoTIFF and GeoPackage of the selected item's case."""
        from lagoonviz.gui.gis_dialog import FOLDER, GisDialog, can_export

        data = self.session.data
        chosen = self.scene_tree.selected_id()
        owner = data.case_item(chosen) if chosen else None
        cases = [i.id for i in self.session.scene if i.kind == "case"]
        if owner is not None:
            cases.sort(key=lambda c: c != owner.id)
        case = next((c for c in cases if can_export(data.case(c))), None)
        if case is None:
            self.statusBar().showMessage("No surface or bed to make a map of: open a case", 8000)
            return
        folder = Path(self._last_dir() or Path.home())
        if not is_remote(self.session.scene.get(case).properties.get("path", "")):
            folder = data.case_folder(case) or folder
        dialog = GisDialog(self.session, case, str(folder / FOLDER), self)
        self.gis_dialog = dialog

        def ended(result) -> None:
            dialog.deleteLater()
            if result:
                self.write_gis(**dialog.options())

        dialog.finished.connect(ended)
        dialog.open()

    def write_gis(self, folder: str, **options) -> None:
        """The maps written in a worker thread, with progress."""
        try:
            job = self.session.gis_job(folder, **options)
        except ValueError as error:
            self.statusBar().showMessage(f"No maps: {error}", 10000)
            return

        def finish(made) -> None:
            count = len(made.files)
            text = (
                f"{count} file{'s' if count != 1 else ''} in {folder} · {made.columns} x "
                f"{made.rows} pixels of {made.cell:g} m"
            )
            given = "".join(f", {k}={v!r}" for k, v in options.items())
            self.session.record_output(f"session.export_gis({folder!r}{given})")
            self.statusBar().showMessage(" · ".join([text, *made.notes]), 15000)

        def failed(message: str) -> None:
            self.statusBar().showMessage(f"No maps: {message}", 10000)

        run_job(self, "GIS maps", job.run, finish, failed)

    def export_figure(self) -> str | None:
        """File → Export figure: a paper figure of the plots, profiles or 3D view."""
        from lagoonviz.gui.export_figure import export_figure

        return export_figure(self)

    def case_report_dialog(self, folder: str | Path | None = None) -> Path | None:
        """File → Case report: an open case, or the one in ``folder``."""
        from lagoonviz.gui.report_dialog import ReportDialog

        cases = {}
        if folder:
            cases[str(Path(folder).resolve())] = Path(folder).name
        for item in self.session.scene:
            if item.kind == "case":
                there = self.session.data.case_folder(item.id)
                if there is not None and any(
                    (Path(there) / name).is_file() for name in ("ctrl.txt", "control.txt")
                ):
                    cases.setdefault(str(Path(there).resolve()), item.name)
        if not cases:
            QMessageBox.information(self, "Case report", "Open a case first (File › Open case).")
            return None
        view = not self.run_mode and self.viewport.canvas_snapshot() is not None
        dialog = ReportDialog([(name, f) for f, name in cases.items()], view, self)
        if dialog.exec() != QDialog.Accepted:
            return None
        return self.write_case_report(
            dialog.case.currentData(),
            dialog.target(),
            dialog.parts(),
            dialog.title.text().strip(),
            dialog.with_view,
        )

    def write_case_report(self, folder, path, parts=None, title="", view=False) -> Path | None:
        """The report of a case written; None (and said why) when it cannot be."""
        import tempfile

        from lagoonviz.core.report import Parts
        from lagoonviz.gui.report_writer import write_report

        parts = parts or Parts()
        unsaved = [
            item.id
            for item in self.session.scene
            if item.kind == "case"
            and self.session.data.case_folder(item.id) is not None
            and Path(self.session.data.case_folder(item.id)).resolve() == Path(folder).resolve()
            and self.session.inputs_modified(item.id)
        ]
        dialog = QProgressDialog("Writing the report…", "Cancel", 0, 100, self)
        dialog.setWindowModality(Qt.WindowModal)
        dialog.setMinimumDuration(1500)

        def tell(fraction: float, text: str) -> None:
            """(the outputs read for the discharge and the flooded land)"""
            dialog.setLabelText(text)
            dialog.setValue(min(int(100 * fraction), 99))
            if dialog.wasCanceled():
                raise Cancelled

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            with tempfile.TemporaryDirectory(prefix="lagoon-view-") as place:
                snapshot = self.viewport.canvas_snapshot() if view else None
                if snapshot is not None:
                    pixels = np.ascontiguousarray(np.asarray(snapshot[1])[..., :4], dtype=np.uint8)
                    height, width = pixels.shape[:2]
                    image = QImage(pixels.data, width, height, 4 * width, QImage.Format_RGBA8888)
                    file = Path(place) / "view.png"
                    image.convertToFormat(QImage.Format_RGB888).save(str(file), "PNG")
                    parts.views = [(file, "The 3D view")]
                made = write_report(folder, path, parts, title, tell)
        except Cancelled:
            self.statusBar().showMessage("The report was not written: cancelled", 5000)
            return None
        except (OSError, ValueError) as error:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "The report was not written", str(error))
            QApplication.setOverrideCursor(Qt.WaitCursor)
            return None
        finally:
            QApplication.restoreOverrideCursor()
            dialog.close()
            dialog.deleteLater()
        more = " (as the files are saved: there are edits that are not)" if unsaved else ""
        self.statusBar().showMessage(f"Report written to {made}{more}", 10000)
        return made

    def open_wave_analysis(self):
        """View → Wave analysis, over the Plots panel's time window."""
        from lagoonviz.gui.wave_analysis import WaveAnalysisDialog

        dialog = WaveAnalysisDialog(self.session, self.plots.time_window(), self)
        dialog.show()
        self._wave_analysis = dialog  # kept while it is open
        return dialog

    def open_figure_editor(self):
        """File → Figure editor: the 2D plots, a figure built by hand, kept as a
        template."""
        self.leave_run()
        return self.show_plots()

    def export_image(self, path: str | Path | None = None, **settings) -> str | None:
        """File → Export image: the 3D view alone at a size of one's choice."""
        from lagoonviz.gui.export_image import export_image

        return export_image(self, path, **settings)

    def export_animation(self) -> str | None:
        """File → Export animation: an MP4 of the 3D view over the timeline."""
        from lagoonviz.gui.export_movie import export_animation

        return export_animation(self)

    # ------------------------------------------------------------- reload
    def convert_case(self, ask: bool = True):
        """Convert the selected case to a LAGOON store (in the background)."""
        from lagoonviz.gui.convert_dialog import convert_case

        if self._elsewhere("Convert to LAGOON format", "lagoon-convert"):
            return None
        return convert_case(self, ask=ask)

    def _elsewhere(self, title: str, command: str = "") -> bool:
        """Says so when the selected case is on another computer: nothing is written
        there."""
        from lagoonviz.core.remote.mirror import address_of
        from lagoonviz.gui.convert_dialog import case_folder

        address = address_of(case_folder(self))
        if address is None:
            return False
        how = f" Run {command} on {address.host} instead." if command else ""
        QMessageBox.information(
            self,
            title,
            f"This case is on {address.host}: LAGOON shows it and writes nothing there.{how}",
        )
        return True

    def clean_up_case(self, show: bool = True):
        """File → Clean up case folder: the selected case's folder (or the first)."""
        from lagoonviz.gui.convert_dialog import case_folder
        from lagoonviz.gui.housekeeping_dialog import HousekeepingDialog

        if self._elsewhere("Clean up case folder"):
            return None
        folder = case_folder(self)
        if folder is None:
            QMessageBox.information(self, "Clean up case folder", "Open a REEF3D case first.")
            return None
        case = next(
            (
                self.session.data.case(i.id)
                for i in self.session.scene
                if i.kind == "case"
                and self.session.data.case(i.id) is not None
                and self.session.data.case(i.id).path == folder
            ),
            None,
        )
        dialog = HousekeepingDialog(folder, case, self)
        if not show:
            return dialog
        if dialog.exec() and dialog.done_text:
            self.reload_cases()
            self.statusBar().showMessage(dialog.done_text, 8000)
        return dialog

    def reload_cases(self) -> list[str]:
        """Read the case folders again, keeping items, time and camera. At the last
        frame, it stays at the (new) last frame, so a running simulation can be
        followed. Cases on another computer are read in a thread and shown once they
        are there; returns those read now."""
        from lagoonviz.gui.open_remote import remote_cases

        there = remote_cases(self.session)
        if not there:
            return self._read_again(None)
        here = [i.id for i in self.session.scene if i.kind == "case" and i.id not in there]
        paths = self._read_again(here) if here else []
        self._reload_remote(there)
        return paths

    def _reload_remote(self, cases: dict[str, str], quiet: bool = False) -> None:
        """Cases on another computer (items and addresses), read again there."""
        from lagoonviz.gui.open_remote import read_again, show_problem

        going = self.__dict__.setdefault("_reloading", set())
        cases = {item: address for item, address in cases.items() if address not in going}
        if not cases:
            return
        addresses = sorted(set(cases.values()))
        going.update(addresses)

        def done() -> None:
            going.difference_update(addresses)
            self._read_again([item for item in cases if item in self.session.scene])

        def failed(message: str) -> None:
            going.difference_update(addresses)
            if quiet:
                self.statusBar().showMessage(message.splitlines()[0], 8000)
            else:
                show_problem(self, "Could not reload case", message)

        read_again(self, addresses, done, failed, quiet)

    def remote_case_opened(self, address: str) -> None:
        """A case of a session opened before it was there is there now."""
        from lagoonviz.gui.open_remote import remote_cases

        cases = [item for item, there in remote_cases(self.session).items() if there == address]
        if cases:
            self._read_again(cases)
            self.statusBar().showMessage(f"Opened {address}", 6000)

    def _read_again(self, cases: list[str] | None) -> list[str]:
        timeline = self.timeline
        at_end = timeline.has_frames and timeline.frame_of(self.session.scene.time) >= (
            timeline.n_frames - 1
        )
        before = timeline.n_frames
        if cases is None:
            paths = self.session.reload()
        else:
            paths = [path for item in cases for path in self.session.reload(item)]
        self._signatures = self._case_signatures()
        added = self._new_frames(before, at_end)
        news = f", {added} new output{'s' if added != 1 else ''}" if added > 0 else ""
        self.statusBar().showMessage(f"Reloaded {len(paths)} case(s){news}", 6000)
        return paths

    def _new_frames(self, before: int, at_end: bool) -> int:
        """The timeline after new outputs: at the end before, at the new end. Returns
        how many frames were added."""
        timeline = self.timeline
        timeline.update_range()
        if at_end and timeline.n_frames > before:
            timeline.go_to_frame(timeline.n_frames - 1)
        return timeline.n_frames - before

    def _case_signatures(self) -> dict[str, tuple]:
        return {
            item.id: self.session.data.signature(item.id)
            for item in self.session.scene
            if item.kind == "case"
        }

    def set_follow(self, on: bool) -> None:
        """Watch the case folders every few seconds and reload when they change."""
        if not hasattr(self, "_follow_timer"):
            self._follow_timer = QTimer(self)
            self._follow_timer.setInterval(FOLLOW_SECONDS * 1000)
            self._follow_timer.timeout.connect(self._check_for_new_output)
        self.act_follow.setChecked(bool(on))
        self.run_monitor.set_following(on)
        if on:
            self._signatures = self._case_signatures()
            self._follow_timer.start()
        else:
            self._follow_timer.stop()

    def _check_for_new_output(self) -> None:
        timeline = self.timeline
        if timeline.play_button.isChecked() or timeline.slider.isSliderDown():
            return  # not in the middle of playing, nor while the timeline is dragged
        current = self._case_signatures()
        before = getattr(self, "_signatures", None)
        if current == before:
            return
        from lagoonviz.gui.open_remote import remote_cases

        there = remote_cases(self.session)
        if there and before is not None:
            changed = {i: a for i, a in there.items() if current.get(i) != before.get(i)}
            if changed:
                self._reload_remote(changed, quiet=True)
            current = {i: s for i, s in current.items() if i not in there}
            before = {i: s for i, s in before.items() if i not in there}
            if current == before:
                return
        # a run writing into its store: only the new outputs' times are read; the
        # case and the frames read so far stay (reading the case folder again took
        # seconds on a large one, and every frame had to be read again)
        at_end = timeline.has_frames and timeline.frame_of(self.session.scene.time) >= (
            timeline.n_frames - 1
        )
        frames = timeline.n_frames
        if before is not None and self.session.grow(before, current):
            self._signatures = {**(self._signatures or {}), **current}
            added = self._new_frames(frames, at_end)
            if added > 0:
                self.statusBar().showMessage(f"{added} new output{'s' if added != 1 else ''}", 4000)
            return
        self._read_again([i for i in current if i in self.session.scene] if there else None)

    def save_screenshot_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save screenshot", self._last_dir(), "PNG image (*.png)"
        )
        if path:
            if not Path(path).suffix:
                path += ".png"
            self.save_screenshot(path)

    def screenshot(self) -> QImage:
        """The window as an image, with the GPU-drawn 3D view pasted in.

        Qt cannot read back the GPU canvas, so the last frame pygfx rendered is
        drawn over the canvas area of the window grab.
        """
        image = self.grab().toImage()
        views = [self.viewport]
        if self.viewport2 is not None and not self.viewport2.isHidden():
            views.append(self.viewport2)
        for view in views:
            snapshot = view.canvas_snapshot()
            if snapshot is None:
                continue
            widget, pixels = snapshot
            pixels = np.ascontiguousarray(np.asarray(pixels)[..., :4], dtype=np.uint8)
            height, width = pixels.shape[:2]
            frame = QImage(pixels.data, width, height, 4 * width, QImage.Format_RGBA8888)
            top_left = widget.mapTo(self, QPoint(0, 0))
            painter = QPainter(image)
            painter.drawImage(QRect(top_left, widget.size()), frame)
            painter.end()
        return image

    def save_screenshot(self, path: str | Path) -> bool:
        ok = self.screenshot().save(str(path), "PNG")
        if ok:
            self._record_screenshot(path)
        self.statusBar().showMessage(
            f"Screenshot saved to {path}" if ok else f"Could not save {path}", 5000
        )
        return ok

    def _record_screenshot(self, path: str | Path) -> None:
        """The screenshot into the recorded script: there, the 3D view as it is now."""
        from lagoonviz.render.script import screenshot_code

        view = getattr(self.viewport, "view", None)
        canvas = getattr(self.viewport, "canvas", self.viewport)
        try:
            camera = view.camera_state() if view is not None else self.session.scene.camera
            scene = self.session.scene
            code = screenshot_code(
                path,
                size=(canvas.width(), canvas.height()),
                time=scene.time,
                style=getattr(view, "style_name", "studio"),
                camera=camera,
                plan=(scene.plan_view, scene.plan_side),
            )
        except Exception:  # noqa: BLE001 (the screenshot is saved; the script misses it)
            return
        self.session.record_output(code)

    def _last_dir(self) -> str:
        return str(self.settings.value("files/last_dir", str(Path.home())))

    def _remember_dir(self, path: str | Path) -> None:
        if is_remote(path):
            return
        self.settings.setValue("files/last_dir", str(Path(path).resolve().parent))
