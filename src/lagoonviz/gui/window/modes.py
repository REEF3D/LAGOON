# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The window's modes: set-up, results, 2D plots, Run, and the wide set-up."""

from __future__ import annotations

import traceback
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QMessageBox

from lagoonviz.gui.window.common import (
    LAYOUT_VERSION,
    PLOTS_KEY,
    WIDE_SETUP_KEY,
    WIDE_SETUP_SHARE,
    log,
)


class ModesPart:
    """A part of :class:`MainWindow` (module doc)."""

    # ------------------------------------------------------------- modes
    def set_mode(self, mode: str) -> None:
        """Set-up, results or 2D plots (the toolbar's mode buttons, View menu). The 2D
        plots are the window's: the session stays in the set-up or results it was in."""
        if mode == "plots":
            self.leave_run()
            self.show_plots()
            return
        if mode == "run":
            self.leave_plots()
            self.show_run()
            return
        self.leave_plots()
        self.leave_run()
        if mode != self.session.mode:
            self.session.set_mode(mode)
        self._apply_mode()

    def _on_mode_event(self, event: str, _item_id: str) -> None:
        if event in ("mode", "reset"):
            self._apply_mode()
        if event in ("added", "removed", "reset") and self.plots_mode:
            self.plots_editor.fill_sources()  # a case opened or closed: what can be drawn
            self.plots_editor.changed()

    # ------------------------------------------------------------- 2D plots
    def _plots_time(self, _time: float) -> None:
        if self.plots_mode and self.plots_editor is not None:
            self.plots_editor.time_changed()

    @property
    def plots_mode(self) -> bool:
        """The 2D plots fill the window's middle (instead of the 3D views)."""
        editor = getattr(self, "plots_editor", None)
        return editor is not None and self.central.currentWidget() is editor

    # ------------------------------------------------------------- Run mode
    @property
    def run_mode(self) -> bool:
        """The Run mode's page fills the window (the queue of runs)."""
        return self.central.currentWidget() is self.run_page

    def show_run(self):
        """The Run mode: the queue of runs fills the window; the panels make way and
        come back as they were when it is left."""
        if self.full_screen:
            self.toggle_full_screen(False)
        if not self.run_mode:
            self._before_run = (
                self.saveState(LAYOUT_VERSION),
                [name for name, dock in self.docks.items() if not dock.isHidden()],
            )
            for dock in self.docks.values():
                dock.hide()
            self.central.setCurrentWidget(self.run_page)
            self.run_page.refresh()
        self.act_mode_run.setChecked(True)
        return self.run_page

    def leave_run(self) -> None:
        """Back to the 3D views, with the panels as they were."""
        if not self.run_mode:
            return
        self.central.setCurrentWidget(self.viewports)
        state, shown = self._before_run
        self._before_run = None
        self.restoreState(state, LAYOUT_VERSION)
        for name in shown:
            self.docks[name].show()

    def _open_case_folders(self) -> list[str]:
        """The folders of the cases open in the session (for Add the open cases), those
        on another computer left out: they do not run here."""
        from lagoonviz.core.remote.mirror import address_of

        out = []
        for item in self.session.scene:
            if item.kind == "case":
                folder = self.session.data.case_folder(item.id)
                if folder is not None and address_of(folder) is None:
                    out.append(str(folder))
        return out

    def _save_open_inputs(self, save: bool = False) -> list[str]:
        """The open cases whose input files have unsaved edits (saved with ``save``)."""
        names = []
        for item in list(self.session.scene):
            if item.kind == "case" and self.session.inputs_modified(item.id):
                names.append(item.name)
                if save:
                    self.session.save_inputs(item.id)
        return names

    def new_campaign(self, folder) -> None:
        """A campaign from a case (Ready to run? › Campaign...), in the Run mode."""
        self.set_mode("run")
        self.run_page.new_campaign(folder)

    def new_grid_study(self, folder) -> None:
        """A case on three grids (Ready to run? › Grid study...), in the Run mode."""
        self.set_mode("run")
        self.run_page.new_campaign(folder, grids=True)

    def run_case(self, folder) -> None:
        """A case into the Run mode's queue, and the Run mode shown (Ready to run? ›
        Run REEF3D)."""
        self.set_mode("run")
        self.run_page.add(folder)

    def open_run_results(self, folder: str) -> None:
        """A run's case in the Results (opened when it is not open yet; reloaded when
        it is, for the outputs written since)."""
        from lagoonviz.core.coupling import model_folders

        resolved = Path(folder).expanduser().resolve()
        wanted = model_folders(resolved) or [resolved]  # (a coupled run: all its models)
        there = set()
        for item in self.session.scene:
            if item.kind == "case":
                known = self.session.data.case_folder(item.id)
                if known is not None:
                    there.add(Path(known).resolve())
        self.set_mode("results")
        missing = [path for path in wanted if path not in there]
        if len(missing) < len(wanted):
            self.reload_cases()  # the outputs written since they were opened
        if len(missing) == len(wanted):
            self.open_case(resolved)
        else:
            for path in missing:
                self.open_case(path)

    # ------------------------------------------------------------- the first run
    def start_first_run(self, *_args):
        """Help → First run: a strip that leads from a small case to a figure
        (:mod:`lagoonviz.gui.first_run`)."""
        from lagoonviz.gui.first_run import SEEN_KEY, FirstRun

        self.settings.setValue(SEEN_KEY, True)
        if self.first_run is None:
            if self.full_screen:
                self.toggle_full_screen(False)
            self.first_run = FirstRun(self)
            self.addToolBarBreak(Qt.TopToolBarArea)
            self.addToolBar(Qt.TopToolBarArea, self.first_run)
            self.first_run.show()
        return self.first_run

    def end_first_run(self) -> None:
        strip, self.first_run = self.first_run, None
        if strip is not None:
            self.removeToolBar(strip)
            strip.deleteLater()

    def offer_first_run(self) -> bool:
        """The strip by itself when LAGOON starts for the first time on this computer."""
        from lagoonviz.gui.first_run import SEEN_KEY

        if self.settings.contains(SEEN_KEY) or self.settings.contains("window/geometry"):
            return False
        self.start_first_run()
        return True

    def _make_plots_editor(self):
        """The figure editor as the 2D plots page; the last figure comes back."""
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            QMessageBox.warning(
                self, "2D plots", "The plots need matplotlib; run setup_lagoon.command again."
            )
            return None
        import json

        from lagoonviz.core.figure_template import FigureTemplate
        from lagoonviz.gui.figure_editor import FigureEditor

        template = None
        saved = self.settings.value(PLOTS_KEY)
        if saved:
            try:
                template = FigureTemplate.from_dict(json.loads(str(saved)))
            except (ValueError, TypeError, KeyError):
                log.info("the last 2D plot could not be read:\n%s", traceback.format_exc())
        editor = FigureEditor(self, template, embedded=True)
        self.central.addWidget(editor)
        return editor

    def show_plots(self):
        """View → 2D plots: the figure editor fills the window; the panels make way
        (the timeline stays: free surface lines and 3D views follow its time)."""
        if self.full_screen:
            self.toggle_full_screen(False)
        if self.plots_editor is None:
            self.plots_editor = self._make_plots_editor()
            if self.plots_editor is None:
                self._apply_mode()
                return None
        editor = self.plots_editor
        if not self.plots_mode:
            self._before_plots = (
                self.saveState(LAYOUT_VERSION),
                [name for name, dock in self.docks.items() if not dock.isHidden()],
            )
            for name, dock in self.docks.items():
                if name != "timeline":
                    dock.hide()
            self.central.setCurrentWidget(editor)
            editor.fill_sources()
            editor.rebuild()
            editor.changed()
            self.statusBar().showMessage(
                "2D plots: drag time series or table columns onto the figure; Set-up or "
                "Results go back to the 3D view",
                8000,
            )
        self.act_mode_plots.setChecked(True)
        return editor

    def leave_plots(self) -> None:
        """Back to the 3D views, with the panels as they were."""
        if not self.plots_mode:
            return
        self.central.setCurrentWidget(self.viewports)
        state, shown = self._before_plots
        self._before_plots = None
        self.restoreState(state, LAYOUT_VERSION)
        for name in shown:
            self.docks[name].show()
        self._keep_plot()

    def _keep_plot(self) -> None:
        """The figure of the 2D plots, for the next start."""
        if self.plots_editor is None:
            return
        import json

        template = self.plots_editor.template
        if template.panels or template.tables:
            self.settings.setValue(PLOTS_KEY, json.dumps(template.to_dict()))
        else:
            self.settings.remove(PLOTS_KEY)

    def _apply_mode(self) -> None:
        """The window for the mode: the timeline rests in the set-up."""
        setup = self.session.mode == "setup"
        if self.plots_mode:
            self.act_mode_plots.setChecked(True)
        elif self.run_mode:
            self.act_mode_run.setChecked(True)
        else:
            self.act_mode_setup.setChecked(setup)
            self.act_mode_results.setChecked(not setup)
        if setup and self.timeline.play_button.isChecked():
            self.timeline.play_button.setChecked(False)
        self.timeline.setEnabled(not setup)
        self.act_play.setEnabled(not setup)
        self.act_previous_frame.setEnabled(not setup)
        self.act_next_frame.setEnabled(not setup)
        self.act_fit_range.setEnabled(not setup)
        self.act_run_divemesh.setVisible(setup)
        switched = getattr(self, "_shown_mode", "results") != self.session.mode
        if self.plots_mode or self.run_mode:
            pass  # the panels come back as they were when the page is left
        elif setup and not self.full_screen:
            if self.act_wide_setup.isChecked():
                self._enter_wide_setup()
            else:
                self._leave_wide_setup()
            dock = self.docks["setup"]
            dock.show()
            dock.raise_()
        elif switched and not self.full_screen:
            # back to the results: the Set-up panel makes way for Properties (View →
            # Set-up shows it again, e.g. to edit the input files of a case that has run)
            self._leave_wide_setup()
            self.docks["setup"].hide()
            dock = self.docks["properties"]
            dock.show()
            dock.raise_()
        if switched:
            self._switch_view(getattr(self, "_shown_mode", "results"), self.session.mode)
            self.statusBar().showMessage(
                "Set-up: the input files and DIVEMesh's grid; the results are hidden"
                if setup
                else "Results: what the runs wrote",
                6000,
            )
        self._shown_mode = self.session.mode

    # ------------------------------------------------------------- wide set-up
    @property
    def wide_setup(self) -> bool:
        """The Set-up panel takes the left half of the window (View → Wide set-up)."""
        return getattr(self, "_before_wide", None) is not None

    def set_wide_setup(self, on: bool | None = None) -> None:
        """View → Wide set-up: in the set-up, the Set-up panel on the left, wide (its
        tasks beside their page), the 3D view on the right as the live sketch; the
        Scene and Properties make way (View brings them back). Off: the Set-up panel
        is a side panel as before. Remembered."""
        on = self.act_wide_setup.isChecked() if on is None else bool(on)
        self.act_wide_setup.setChecked(on)
        self.settings.setValue(WIDE_SETUP_KEY, on)
        if self.session.mode == "setup" and not self.plots_mode and not self.full_screen:
            if on:
                self._enter_wide_setup()
            else:
                self._leave_wide_setup()
            self.docks["setup"].show()
            self.docks["setup"].raise_()

    def _enter_wide_setup(self) -> None:
        if self.wide_setup:
            return
        self._before_wide = self.saveState(LAYOUT_VERSION)
        setup = self.docks["setup"]
        setup.setFloating(False)
        self.addDockWidget(Qt.LeftDockWidgetArea, setup)
        # the Scene and Properties make way (View brings them back; they come back
        # with the results). Not tabbed with the Scene: Qt kept a tab for the Set-up
        # there after the panels were restored
        self.docks["scene"].hide()
        self.docks["properties"].hide()
        setup.show()
        setup.raise_()
        width = max(int(self.width() * WIDE_SETUP_SHARE), 480)
        self.resizeDocks([setup], [width], Qt.Horizontal)
        # once more when the window has its size (shown, or a layout restored first)
        QTimer.singleShot(0, self, lambda: self._size_wide_setup(width))

    def _size_wide_setup(self, width: int) -> None:
        if self.wide_setup:
            self.resizeDocks(
                [self.docks["setup"]],
                [max(int(self.width() * WIDE_SETUP_SHARE), min(width, 480))],
                Qt.Horizontal,
            )

    def _leave_wide_setup(self) -> None:
        """The panels as they were before the wide set-up."""
        state = getattr(self, "_before_wide", None)
        if state is None:
            return
        self._before_wide = None
        self.restoreState(state, LAYOUT_VERSION)

    def _switch_view(self, old: str, new: str) -> None:
        """Each mode keeps its own view: the set-up its 2D map, the results their 3D
        view. The view of the mode left is kept; the one of the mode entered comes
        back (the results start in 3D, framed)."""
        import copy

        scene = self.session.scene
        views = self.__dict__.setdefault("_mode_views", {})
        views[old] = (scene.plan_view, scene.plan_side, copy.deepcopy(scene.camera))
        saved = views.get(new)
        try:
            if saved is not None:
                plan, side, camera = saved
                self.viewport.set_2d(plan, side if plan else None)
                if camera:
                    self.session.set_camera(camera)
                    view = getattr(self.viewport, "view", None)
                    if view is not None:
                        view.set_camera_state(camera)
                        self.viewport.redraw()
            elif new == "results" and scene.plan_view:
                self.viewport.set_2d(False)  # the 3D view, framed
                self.viewport.frame("perspective")
        except Exception:  # noqa: BLE001 (the mode switches all the same)
            log.warning("view of the %s:\n%s", new, traceback.format_exc())

    def _suggest_streaming(self, case) -> None:
        """A very large case (millions of points a frame) opened while not streaming:
        say that streaming plays it smoothly."""
        from lagoonviz.core import memory

        if memory.mode() == "streaming":
            return
        points = max((d.points_per_frame() or 0 for d in case.main_datasets().values()), default=0)
        if points >= memory.LARGE_POINTS:
            self.statusBar().showMessage(
                f"A large case: {points / 1e6:.0f} million points a frame. View → Memory use "
                "→ Streaming plays it at a coarser detail (full detail when it stops)",
                20000,
            )
