# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The view of a run for another run, and views kept as files."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox

from lagoonviz.core.same_view import SUFFIX
from lagoonviz.gui.jobs import Cancelled, run_job

VIEW_FILTER = f"LAGOON view (*{SUFFIX});;All files (*)"


class SameViewPart:
    """A part of :class:`MainWindow` (module doc)."""

    def same_view_dialog(self) -> None:
        """View → Same view for another run."""
        from lagoonviz.gui.same_view_dialog import SameViewDialog

        case = self._case_with_results()
        if case is None:
            return
        dialog = SameViewDialog(self.session, self.settings, case, self._last_dir(), self)
        self._same_view_dialog = dialog  # (for tests and scripts while it is open)
        if dialog.exec() == QDialog.Accepted:
            self.show_same_view(
                dialog.target(), dialog.of.currentData(), dialog.beside.isChecked(),
                dialog.colours(),
            )  # fmt: skip

    def show_same_view(self, target, of: str, beside: bool = False, colours: str = "same"):
        """Another run (a folder, or a case item that is open) as ``of`` is shown."""
        self._keep_camera()
        session, opened = self.session, isinstance(target, str) and target in self.session.scene
        name = session.scene.get(of).name
        self.statusBar().showMessage(f"Opening {target} ...")

        def show():
            if opened:
                return session.same_view(of, target, colours, compute=False)
            return session.show_run(target, beside, of, colours, compute=False)

        views = [v for v in (self.viewport, self.viewport2) if v is not None]
        showed = [v for v in views if getattr(v, "case_filter", "") == of]
        applied = self._given(show)
        if applied is None:
            return None
        if not opened:
            self._remember_dir(target)
            self.timeline.update_range()
            self._suggest_streaming(session.data.case(applied.case))
        if beside or opened:
            self.toggle_compare(True)
            if self.viewport2 is not None:
                self.viewport.set_case_filter(of)
                self.viewport2.set_case_filter(applied.case)
        elif self.act_compare.isChecked():
            for view in showed:  # (the run in its place, also in the view it had)
                view.set_case_filter(applied.case)
        self._view_taken(applied, f"shown as {name}")
        return applied

    def save_view_dialog(self) -> Path | None:
        """View → Save this view: the items, colours, cuts and camera of a case as a file."""
        case = self._case_with_results()
        if case is None:
            return None
        name = Path(self._last_dir()) / (self.session.scene.get(case).name + SUFFIX)
        path, _ = QFileDialog.getSaveFileName(self, "Save this view", str(name), VIEW_FILTER)
        return self.save_view(path, case) if path else None

    def save_view(self, path, case: str) -> Path | None:
        self._keep_camera()
        try:
            made = self.session.save_view(path, case, str(self.settings.value("view/look", "")))
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "The view was not saved", str(error))
            return None
        self._remember_dir(made)
        self.statusBar().showMessage(f"View saved: {made}", 8000)
        return made

    def use_view_dialog(self):
        """View → Use a saved view, for the case of the selected item."""
        case = self._case_with_results()
        if case is None:
            return None
        path, _ = QFileDialog.getOpenFileName(
            self, "Use a saved view", self._last_dir(), VIEW_FILTER
        )
        return self.use_view(path, case) if path else None

    def use_view(self, path, case: str, colours: str = "same"):
        applied = self._given(lambda: self.session.use_view(path, case, colours, compute=False))
        if applied is None:
            return None
        self._remember_dir(path)
        if applied.look in self.look_actions:
            self.set_viewport_look(applied.look)
        self._view_taken(applied, f"shown as in {Path(path).name}")
        return applied

    # ------------------------------------------------------------- shared
    def _case_with_results(self) -> str | None:
        """The case of the selected item, or the first, if it has results; else said so."""
        data, scene = self.session.data, self.session.scene
        selected = data.case_item(self.scene_tree.selected_id() or "")
        cases = [i.id for i in scene if i.kind == "case"]
        for case in dict.fromkeys([*([selected.id] if selected else []), *cases]):
            found = data.case(case)
            if found is not None and not found.setup_only:
                if self.session.mode != "results" or self.run_mode or self.plots_mode:
                    self.set_mode("results")  # (the view that is meant, and its camera)
                return case
        self.statusBar().showMessage("Open a case with results first (File › Open case)", 8000)
        return None

    def _keep_camera(self) -> None:
        """The camera as it is now (the session hears of it only once it rests)."""
        view = getattr(self.viewport, "view", None)
        if view is not None:
            self.session.set_camera(view.camera_state())

    def _given(self, show):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            return show()
        except (KeyError, OSError, ValueError) as error:
            problem = str(error)
        finally:
            QApplication.restoreOverrideCursor()
        self.statusBar().clearMessage()
        QMessageBox.warning(self, "The view was not taken over", problem)
        return None

    def _view_taken(self, applied, done: str) -> None:
        """What is to be read from the outputs read, and what did not fit said."""
        self.scene_tree.select(self._main_item(applied.case))
        name = self.session.scene.get(applied.case).name

        def tell(_result=None) -> None:
            self.statusBar().showMessage(f"{name}: {done}", 10000)
            if applied.notes:
                self._say_notes(f"{name} is {done}, but for:", applied.notes)

        work = applied.work
        if work is None:
            tell()
            return

        def read(progress) -> bool:
            try:
                work.run(progress)
                return True
            except Cancelled:
                return False

        def finish(whole: bool) -> None:
            work.finish() if whole else work.drop()
            tell()

        def failed(message: str) -> None:
            work.drop()
            applied.notes.append(message)
            tell()

        run_job(self, "Reading the outputs", read, finish, failed)

    def _say_notes(self, title: str, notes: list[str]) -> None:
        """A window that does not wait: one goes on, and closes it when it is read."""
        if getattr(self, "_view_notes", None) is None:
            self._view_notes = QMessageBox(self)
            self._view_notes.setObjectName("view_notes")
            self._view_notes.setIcon(QMessageBox.Information)
            self._view_notes.setModal(False)
            self._view_notes.setTextFormat(Qt.PlainText)
        self._view_notes.setWindowTitle("Same view")
        self._view_notes.setText(title)
        self._view_notes.setInformativeText("\n".join(f"• {note}" for note in notes))
        self._view_notes.show()
