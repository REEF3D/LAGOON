# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The 3D views: comparing, camera path, looks, themes and their dialogs, full screen."""

from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget

from lagoonviz.gui.panels import create_viewport
from lagoonviz.gui.theme import THEME_LOOKS, apply_theme
from lagoonviz.gui.window.common import HIDDEN_AT_START, LAYOUT_VERSION, QWIDGETSIZE_MAX


class ViewsPart:
    """A part of :class:`MainWindow` (module doc)."""

    # ------------------------------------------------------------- compare
    def _views_busy(self) -> bool:
        second = self.viewport2
        return self.viewport.busy or (second is not None and not second.isHidden() and second.busy)

    def _views_wait_for(self) -> str:
        """What playing waits for, in words; what got lost is asked for again."""
        views = [self.viewport]
        if self.viewport2 is not None and not self.viewport2.isHidden():
            views.append(self.viewport2)
        return ", ".join(dict.fromkeys(filter(None, (view.waits_for() for view in views))))

    def toggle_compare(self, on: bool | None = None) -> None:
        """Two 3D views side by side, one case each, cameras linked (or back to one)."""
        on = self.act_compare.isChecked() if on is None else bool(on)
        self.act_compare.setChecked(on)
        if on and self.viewport2 is None:
            self.viewport2 = create_viewport(
                self.bridge, self.loader, self, str(self.settings.value("view/look", "studio"))
            )
            self.viewport2.setObjectName("viewport2")
            self.viewport2.statusMessage.connect(
                lambda text: self.statusBar().showMessage(text, 8000)
            )
            self.viewport2.frameShown.connect(lambda item_id: self.properties.frame_shown(item_id))
            self.viewport2.frameStep.connect(lambda step: self.timeline.step(step))
            self.viewports.addWidget(self.viewport2)
            self.viewport.partner = self.viewport2
            self.viewport2.partner = self.viewport
        if self.viewport2 is None:
            return
        cases = [item.id for item in self.session.scene if item.kind == "case"]
        if on:
            self.viewport2.show()
            self.viewport.set_compare(True)
            self.viewport2.set_compare(True)
            if len(cases) >= 2:
                self.viewport.set_case_filter(cases[0])
                self.viewport2.set_case_filter(cases[1])
            camera = getattr(self.viewport, "view", None)
            if camera is not None and hasattr(self.viewport2, "view"):
                self.viewport2.view.camera.set_state(camera.camera.get_state())
            width = max(self.viewports.width(), 2)
            self.viewports.setSizes([width // 2, width - width // 2])
        else:
            self.viewport.set_compare(False)
            self.viewport2.set_compare(False)
            self.viewport2.hide()
        self.statusBar().showMessage(
            "Comparing: pick the case of each view in its header" if on else "One 3D view",
            8000,
        )

    # ------------------------------------------------------------- camera path
    def fit_range(self) -> None:
        """The colour range of the selected item fitted to the current frame (Cmd/Ctrl+F)."""
        item_id = self.properties.item_id
        if not item_id or "auto_range" not in self.session.scene.get(item_id).properties:
            self.statusBar().showMessage(
                "Select an item coloured by a variable to fit its range", 5000
            )
            return
        try:
            self.session.fit_range(item_id)
        except (ValueError, KeyError, OSError) as error:
            self.statusBar().showMessage(str(error), 8000)
            return
        props = self.session.scene.get(item_id).properties
        self.statusBar().showMessage(
            f"Colour range {props['vmin']:.4g} … {props['vmax']:.4g} (this frame)", 5000
        )

    def add_camera_key(self) -> int:
        """A camera keyframe: the 3D view as it is now, at the current time.
        Returns the number of keys (0 without a 3D view)."""
        view = getattr(self.viewport, "view", None)
        if view is not None:
            self.session.set_camera(view.camera_state())
        try:
            count = self.session.add_camera_key()
        except ValueError:
            self.statusBar().showMessage("No 3D view to take a camera keyframe from", 5000)
            return 0
        self.statusBar().showMessage(
            f"Camera keyframe at t = {self.session.scene.time:.2f} s ({count} in all)", 5000
        )
        return count

    def orbit_camera(self, degrees: float = 360.0) -> int:
        """Keyframes that take the 3D view as it is now once around the middle of what
        it shows, over the whole timeline (they replace the keyframes there were).
        Returns the number of keys (0 if there is nothing to go around)."""
        if self.session.scene.camera_keys and self.ask_before_discard:
            answer = QMessageBox.question(
                self,
                "Orbit around the scene",
                "The orbit replaces the camera keyframes there are. Go on?",
                QMessageBox.Ok | QMessageBox.Cancel,
                QMessageBox.Cancel,
            )
            if answer != QMessageBox.Ok:
                return 0
        view = getattr(self.viewport, "view", None)
        centre = None
        if view is not None:
            self.session.set_camera(view.camera_state())
            corners = view.bounds()
            if corners is not None:
                centre = ((corners[0] + corners[1]) / 2).tolist()
        try:
            count = self.session.orbit_camera(degrees, centre=centre)
        except ValueError as error:
            self.statusBar().showMessage(f"No orbit: {error}", 8000)
            return 0
        self.statusBar().showMessage(
            f"Camera orbit: {count} keyframes over the timeline; play to see it", 8000
        )
        return count

    def remove_camera_key(self) -> bool:
        """Remove the camera keyframe on the current frame (if there is one)."""
        when = self.timeline.key_here()
        if when is None:
            self.statusBar().showMessage("No camera keyframe at this time", 5000)
            return False
        return self.session.remove_camera_key(when)

    def _on_camera_keys(self, event: str, _item: str) -> None:
        if event == "shots":  # work worth saving, as keyframes
            self.dirty = True
            self._update_title()
        if event not in ("camera_keys", "reset"):
            return
        keys = bool(self.session.scene.camera_keys)
        self.act_camera_path.blockSignals(True)
        self.act_camera_path.setChecked(keys and self.session.scene.camera_path)
        self.act_camera_path.blockSignals(False)
        for action in (self.act_remove_key, self.act_camera_path, self.act_clear_keys):
            action.setEnabled(keys)
        if event == "camera_keys":  # keyframes are work worth saving (not undo steps)
            self.dirty = True
            self._update_title()

    def show_sun_dialog(self):
        """View → Sun: sliders for where the sun is; the 3D view follows."""
        from lagoonviz.gui.sun_dialog import SunDialog

        if self.sun_dialog is None:
            self.sun_dialog = SunDialog(
                self,
                self.session,
                lambda: getattr(getattr(self.viewport, "view", None), "style_name", None),
            )
        self.sun_dialog.show_sun()
        self.sun_dialog.show()
        self.sun_dialog.raise_()
        return self.sun_dialog

    def show_legend_dialog(self):
        """View → Legend: the films' time and colour bars, the 3D view's bars."""
        from lagoonviz.gui.legend_dialog import LegendDialog

        if self.legend_dialog is None:
            self.legend_dialog = LegendDialog(self, self.session)
        self.legend_dialog.show_layout()
        self.legend_dialog.show()
        self.legend_dialog.raise_()
        return self.legend_dialog

    def _fill_follow_menu(self) -> None:
        """View → Go with a body: the bodies there are, and how the camera goes with them."""
        from lagoonviz.core.follow import MOUNTS
        from lagoonviz.gui.shots_dialog import MOUNT_TEXTS

        menu, scene = self.follow_menu, self.session.scene
        menu.clear()
        off = menu.addAction("With none")
        off.setCheckable(True)
        off.setChecked(scene.follow is None)
        off.triggered.connect(lambda _=False: self.follow_body(None))
        menu.addSeparator()
        bodies = self.session.bodies_to_follow()
        if not bodies:
            menu.addAction("No floating body in the results").setEnabled(False)
        for item_id in bodies:
            sub = menu.addMenu(scene.get(item_id).name)
            for mount in MOUNTS:
                action = sub.addAction(MOUNT_TEXTS[mount])
                action.setCheckable(True)
                now = scene.follow or {}
                action.setChecked((now.get("item"), now.get("mount")) == (item_id, mount))
                action.triggered.connect(lambda _=False, i=item_id, m=mount: self.follow_body(i, m))

    def follow_body(self, item_id: str | None, mount: str = "chase") -> bool:
        """The camera of the 3D view goes with a body from now on (None: with none)."""
        view = getattr(self.viewport, "view", None)
        try:
            self.session.follow_body(
                item_id, mount, view.camera_state() if view is not None else None
            )
        except (OSError, ValueError, KeyError) as error:
            text = str(error).strip("'\"")
            self.statusBar().showMessage(f"The camera cannot go with it: {text}", 8000)
            return False
        return True

    def show_shots_dialog(self):
        """View → Shots for films: a list of views with their part of the run."""
        from lagoonviz.gui.shots_dialog import ShotsDialog

        if self.shots_dialog is None:

            def view_state():
                view = getattr(self.viewport, "view", None)
                state = view.camera_state() if view is not None else self.session.scene.camera
                return state or {"position": [0.0, 0.0, 1.0]}

            def set_view(state):
                view = getattr(self.viewport, "view", None)
                self.session.set_camera(state)
                if view is not None:
                    view.set_camera_state(state)
                    self.viewport.controller.sync()
                    self.viewport.redraw()

            self.shots_dialog = ShotsDialog(
                self,
                self.session,
                view_state,
                self.timeline.play_button.setChecked,
                set_view,
                self.export_animation,
            )
            self.bridge.sceneChanged.connect(self.shots_dialog.on_scene)
        self.shots_dialog.show_shots()
        self.shots_dialog.show()
        self.shots_dialog.raise_()
        return self.shots_dialog

    def one_click_film(self) -> str | None:
        """File → One-click film: shots found from the results, then the export."""
        dialog = self.show_shots_dialog()
        if self.session.scene.shots:
            answer = QMessageBox.question(
                self,
                "One-click film",
                "The shots in the list are replaced by suggested ones. Go on?",
            )
            if answer != QMessageBox.Yes:
                return None
        return self.export_animation() if dialog.suggest() else None

    def show_captions_dialog(self):
        """View → Captions: a title and numbers of the run on films and saved images."""
        from lagoonviz.gui.captions_dialog import CaptionsDialog

        if self.captions_dialog is None:
            self.captions_dialog = CaptionsDialog(self, self.session)
            self.bridge.sceneChanged.connect(self.captions_dialog.on_scene)
        self.captions_dialog.show_captions()
        self.captions_dialog.show()
        self.captions_dialog.raise_()
        return self.captions_dialog

    def show_sea_dialog(self):
        """View → Sea, Harbour and Wave basin looks: what is drawn besides the results."""
        from lagoonviz.gui.sea_dialog import SeaDialog

        if self.sea_dialog is None:
            self.sea_dialog = SeaDialog(
                self,
                self.session,
                look=lambda: str(self.settings.value("view/look", "studio")),
                choose=self.set_viewport_look,
            )
            self.bridge.sceneChanged.connect(self.sea_dialog.on_scene)
            self.sea_dialog.drawLine.connect(self._draw_quay)
            self.viewport.lineDrawn.connect(self._quay_drawn)
            self.viewport.mapReport.connect(self.sea_dialog.show_report)
        self.sea_dialog.show_options()
        self.sea_dialog.show()
        self.sea_dialog.raise_()
        return self.sea_dialog

    def _draw_quay(self) -> None:
        """The quay's edge is clicked in the 2D view from the top; then back to 3D."""
        self._quay_from_3d = not self.viewport.two_d
        self.viewport.start_line_drawing("", "quay")

    def _quay_drawn(self, purpose: str, points) -> None:
        if purpose != "quay":
            return
        for start, end in zip(points or (), (points or ())[1:], strict=False):
            self.session.add_quay(start, end, deep=self.sea_dialog.deep.value())
        if self._quay_from_3d:
            self._quay_from_3d = False
            self.viewport.set_2d(False)

    def _look_action(self, menu, name: str, label: str, on: bool) -> None:
        action = menu.addAction(label)
        action.setCheckable(True)
        action.setChecked(on)
        action.triggered.connect(lambda _=False: self.set_viewport_look(name))
        self.look_actions[name] = action

    def set_viewport_look(self, name: str) -> None:
        """Background and lighting of the 3D view; remembered for the next start."""
        self.settings.setValue("view/look", name)
        for key, action in self.look_actions.items():
            action.setChecked(key == name)
        if self.sea_dialog is not None:
            self.sea_dialog.show_options()
        for view in (self.viewport, self.viewport2):
            if view is not None:
                view.set_style(name)
        if self.sun_dialog is not None:  # another look: its own sun, a sky or none
            self.sun_dialog.show_sun()

    def set_theme(self, name: str) -> None:
        """Switch the whole window to the light or dark theme, viewport included."""
        self.settings.setValue("view/theme", name)
        for key, action in self.theme_actions.items():
            action.setChecked(key == name)
        apply_theme(QApplication.instance(), name)
        self._set_icons()
        self.timeline.refresh_icons()
        self.set_viewport_look(THEME_LOOKS.get(name, "studio"))
        for view in (self.viewport, self.viewport2):
            if view is None:
                continue
            if hasattr(view, "apply_theme_colors"):
                view.apply_theme_colors()
            view.refresh()  # gauges take the new plot colours
        # only this window's own widgets (floating panels included): allWidgets()
        # also hands out widgets of closed windows that Qt is deleting, and
        # touching those crashed (segfault in the test suite)
        self.update()
        for widget in self.findChildren(QWidget):
            widget.update()

    def reset_layout(self) -> None:
        self.leave_plots()
        self._before_wide = None
        self.restoreState(self._default_state, LAYOUT_VERSION)
        setup = self.session.mode == "setup"
        for name, dock in self.docks.items():
            dock.setVisible(name not in HIDDEN_AT_START and (name != "setup" or setup))
        self.docks["setup" if setup else "properties"].raise_()
        self._apply_default_sizes()
        if setup and self.act_wide_setup.isChecked():
            self._enter_wide_setup()

    def _show_plot_panel(self, event: str, item_id: str) -> None:
        """Time series or free surface lines ticked while their panel is hidden (the
        timeline alone at the bottom, as LAGOON starts): their panel comes up, as
        they would draw nowhere else."""
        if event not in ("added", "changed") or item_id not in self.session.scene:
            return
        if self.plots_mode or self.full_screen:
            return
        item = self.session.scene.get(item_id)
        name = {"series": "plots", "profile": "profiles", "vertical": "verticals"}.get(item.kind)
        if name is None or not item.visible:
            return
        dock = self.docks[name]
        if dock.isHidden():
            dock.show()
            dock.raise_()

    # ------------------------------------------------------------- full screen
    @property
    def full_screen(self) -> bool:
        return getattr(self, "_before_full_screen", None) is not None

    def toggle_full_screen(self, on: bool | None = None) -> None:
        """The 3D view and the player alone on the whole screen, or back to the
        window as it was (panels, toolbar, size)."""
        on = (not self.full_screen) if on is None else bool(on)
        if on == self.full_screen:
            self.act_full_screen.setChecked(on)
            return
        if on and (self.plots_mode or self.run_mode):  # from the 2D plots, the Run mode too
            self.leave_plots()
            self.leave_run()
            self._apply_mode()
        if on:
            self._before_full_screen = (
                self.saveState(LAYOUT_VERSION),
                self.isMaximized(),
                self.saveGeometry(),
                [name for name, dock in self.docks.items() if not dock.isHidden()],
            )
            for name, dock in self.docks.items():
                if name != "timeline":
                    dock.hide()
            self.docks["timeline"].show()
            self.toolbar.hide()
            if self.first_run is not None:
                self.first_run.hide()
            self.statusBar().hide()
            self.timeline.exit_full_screen.show()
            # the player takes only the height it needs, without its title bar
            dock = self.docks["timeline"]
            dock.setTitleBarWidget(QWidget())
            dock.setFixedHeight(self.timeline.sizeHint().height())
            self.showFullScreen()
        else:
            state, maximized, geometry, shown = self._before_full_screen
            self._before_full_screen = None
            dock = self.docks["timeline"]
            dock.setTitleBarWidget(None)
            dock.setMinimumHeight(0)
            dock.setMaximumHeight(QWIDGETSIZE_MAX)
            self.timeline.exit_full_screen.hide()
            self.toolbar.show()
            if self.first_run is not None:
                self.first_run.show()
            self.statusBar().show()
            for name in shown:
                self.docks[name].show()
            self.showNormal()
            if maximized:
                self.showMaximized()
            else:
                self.restoreGeometry(geometry)

            def restore() -> None:
                # sizes and tabs as before; after macOS has finished leaving full screen
                # (while it animates, the window does not have its size yet)
                if self.full_screen:
                    return  # back in full screen meanwhile
                self.restoreState(state, LAYOUT_VERSION)
                for name in shown:
                    self.docks[name].show()

            restore()
            QTimer.singleShot(700, self, restore)  # dropped if the window goes first
        self.act_full_screen.setChecked(on)
        self.act_leave_full_screen.setEnabled(on)
