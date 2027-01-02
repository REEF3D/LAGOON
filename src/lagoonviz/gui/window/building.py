# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The window's docks, actions, menus and toolbar."""

from __future__ import annotations

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import QDockWidget, QMenu, QSizePolicy, QTabBar, QToolButton, QWidget

from lagoonviz.core.kinds import KINDS
from lagoonviz.gui.icons import icon
from lagoonviz.gui.theme import DEFAULT_THEME
from lagoonviz.gui.window.common import (
    CHOOSE_DATA,
    LAYOUT_VERSION,
    TOOLBAR_KINDS,
    WIDE_SETUP_KEY,
    _free_width,
    _truthy,
)


class BuildingPart:
    """A part of :class:`MainWindow` (module doc)."""

    # ------------------------------------------------------------- building
    def _dock(self, key: str, title: str, widget: QWidget, area: Qt.DockWidgetArea) -> None:
        dock = QDockWidget(title, self)
        dock.setObjectName(f"dock_{key}")
        if area in (Qt.LeftDockWidgetArea, Qt.RightDockWidgetArea):
            # a side panel narrows freely: below the width its content needs, it
            # scrolls sideways instead of stopping the splitter (the panels tabbed
            # together share the narrowest width the widest of them allows)
            dock.setWidget(_free_width(widget))
        else:
            dock.setWidget(widget)
        self.addDockWidget(area, dock)
        self.docks[key] = dock
        dock.visibilityChanged.connect(lambda _on: self._tabs_timer.start())

    def _tidy_tabs(self) -> None:
        """Qt leaves the tabs of panels that are all hidden where they were (across the
        Run mode's page, say): hidden with them, and back with two of them."""
        by_title = {dock.windowTitle(): dock for dock in self.docks.values()}
        for bar in self.findChildren(QTabBar, options=Qt.FindDirectChildrenOnly):
            docks = [by_title.get(bar.tabText(i)) for i in range(bar.count())]
            if not docks or None in docks:
                continue
            shown = sum(not dock.isHidden() for dock in docks)
            if shown == 0 and not bar.isHidden():
                bar.hide()
            elif shown > 1 and bar.isHidden():
                bar.show()

    def _action(self, text: str, slot, shortcut=None, tip: str = "") -> QAction:
        action = QAction(text, self)
        if shortcut is not None:
            action.setShortcut(QKeySequence(shortcut))
        if tip:
            action.setStatusTip(tip)
        action.triggered.connect(slot)
        return action

    def _build_actions(self) -> None:
        self.act_open_case = self._action(
            "Open &case...",
            self.open_case_dialog,
            QKeySequence.Open,  # ⌘O: what one opens most
            tip="Open a REEF3D case folder (or one of its REEF3D_* output folders)",
        )
        self.act_open_case.setIconText("Open case")
        self.act_new_case_scenario = self._action(
            "New case from a &scenario...",
            self.new_case_from_scenario_dialog,
            tip="Start a wave flume or an open channel from a few values: LAGOON writes "
            "control.txt and ctrl.txt and checks them",
        )
        self.act_new_case_coupled = self._action(
            "New cou&pled case...",
            self.new_coupled_case_dialog,
            tip="A CFD box in the waves of an FNPF case: both cases written, checked against "
            "each other and run together",
        )
        self.act_new_case = self._action(
            "&New case...",
            self.new_case_dialog,
            tip="Start an empty case: the solver, the domain and the water depth, then the rest in "
            "the Set-up panel",
        )
        self.act_new_case_map = self._action(
            "New case from &map...",
            self.new_case_from_map_dialog,
            tip="Start a case on the map: find the place, draw the domain, add the "
            "bathymetry, then Create case puts it in a folder",
        )
        self.act_open_file = self._action(
            "Open output &file...",
            self.open_output_dialog,
            tip="Open a REEF3D .pvtu/.pvtp/.vtu/.vtp file and the series it belongs to",
        )
        self.act_open_remote = self._action(
            "Open case on another compu&ter...",
            self.open_remote_dialog,
            tip="Show a case that stays on another computer (an HPC cluster), over SSH",
        )
        self.act_reload = self._action(
            "&Reload case",
            self.reload_cases,
            QKeySequence.Refresh,
            tip="Read the case folders again: new outputs of a running simulation",
        )
        self.act_reload.setIconText("Reload")
        self.act_follow = self._action(
            "&Follow running simulation",
            self.set_follow,
            tip="Reload by itself when the simulation writes new output, and stay at the end",
        )
        self.act_follow.setCheckable(True)
        # the two modes: the set-up of a case (input files, DIVEMesh) and its results
        self.act_mode_setup = self._action(
            "Set-&up",
            lambda: self.set_mode("setup"),
            "Ctrl+Shift+U",
            tip="Work on the set-up: the input files, DIVEMesh's grid (the results are hidden)",
        )
        self.act_mode_results = self._action(
            "&Results",
            lambda: self.set_mode("results"),
            "Ctrl+Shift+R",
            tip="Look at the results of the runs (the set-up only where ticked)",
        )
        self.act_run_divemesh = self._action(
            "Run &DIVEMesh",
            lambda: self.setup_panel.run_divemesh(),
            tip="Save control.txt and run DIVEMesh in the case folder: its grid, solids and bed",
        )
        self.act_run_divemesh.setIconText("Run DIVEMesh")
        self.act_save_inputs = self._action(
            "Save &input files",
            lambda: self.setup_panel.save(),
            tip="Write the edited ctrl.txt and control.txt of the case shown in the Set-up panel",
        )
        self.act_mode_plots = self._action(
            "2D &plots",
            lambda: self.set_mode("plots"),
            "Ctrl+Shift+D",
            tip="Figures of the runs' time series, measured data and tables: x-y plots, "
            "columns from expressions, fits; paper figures kept as templates",
        )
        self.act_mode_plots.setIconText("2D plots")
        self.act_mode_run = self._action(
            "R&un",
            lambda: self.set_mode("run"),
            "Ctrl+Shift+N",
            tip="Run the cases: the queue of runs on this Mac, how they go, their output",
        )
        self.mode_group = QActionGroup(self)
        self.mode_group.setExclusive(True)
        for action in (
            self.act_mode_setup,
            self.act_mode_run,
            self.act_mode_results,
            self.act_mode_plots,
        ):
            action.setCheckable(True)
            self.mode_group.addAction(action)
        self.act_mode_results.setChecked(True)
        self.act_new = self._action("&New session", self.new_session, QKeySequence.New)
        self.act_open = self._action("&Open session...", self.open_session_dialog, "Ctrl+Shift+O")
        self.act_save = self._action("&Save session", self.save_session, QKeySequence.Save)
        self.act_save_as = self._action(
            "Save session &as...", self.save_session_as, QKeySequence.SaveAs
        )
        self.act_export_script = self._action(
            "&Export script...",
            self.export_script_dialog,
            tip="Write the session history as a Python script",
        )
        self.act_quit = self._action("&Quit", self.close, QKeySequence.Quit)
        self.act_undo = self._action("&Undo", self.session.undo, QKeySequence.Undo)
        self.act_redo = self._action("&Redo", self.session.redo, QKeySequence.Redo)
        self.act_undo.setIconText("Undo")
        self.act_redo.setIconText("Redo")
        self.act_remove = self.scene_tree.remove_action
        self.add_actions = {
            kind: self._action(
                spec.label,
                lambda _=False, k=kind: self.add_item(k),
                tip=f"Add a {spec.label.lower()} to the scene",
            )
            for kind, spec in KINDS.items()
        }
        self.act_slice_line = self._action(
            "Slice along a &line...",
            self.draw_slice,
            tip="Draw a line on the result seen from above: an upright cut along it, such as a "
            "river's cross-section or the way through a scour hole",
        )
        self.act_slice_angle = self._action(
            "Slice at an &angle",
            self.add_slice_at_an_angle,
            tip="A cut in any direction, turned and leaning as set in Properties",
        )
        self.act_gauges = self._action(
            "&Gauges after the run...",
            self.place_gauges,
            tip="Click places on the result: their time series are read from the outputs",
        )
        self.act_section = self._action(
            "Se&ction after the run...",
            self.draw_section,
            tip="Draw a line on the result: the surface, bed, depth and velocity along it at "
            "every time, and the waves over place and time",
        )
        self.act_verticals = self._action(
            "&Vertical profiles after the run...",
            self.place_verticals,
            tip="Click places on the result: the velocity from the bed to the surface there, at "
            "a time or as a mean, with the logarithmic law and measurements",
        )
        self.act_discharge = self._action(
            "Discharge &through a line...",
            self.draw_discharge,
            tip="Draw a line on the result: what flows through it at every time, and the "
            "volume that has passed",
        )
        self.act_balance = self._action(
            "&Water balance of an area...",
            self.draw_balance,
            tip="What flows into the domain or an area drawn on the result, the volume of "
            "water in it, and what is left over",
        )
        self.add_actions["difference"].setText("Difference of two runs...")
        self.add_actions["difference"].setToolTip(
            "One run minus another as a map: at each time, or highest depths, wave heights, "
            "... over the whole run"
        )
        for kind in CHOOSE_DATA:  # automatic, or the output chosen
            menu = QMenu(KINDS[kind].label, self)
            menu.aboutToShow.connect(lambda k=kind, m=menu: self._fill_data_menu(k, m))
            self.add_actions[kind].setMenu(menu)
        self.act_screenshot = self._action(
            "Save &screenshot...",
            self.save_screenshot_dialog,
            "F12",
            tip="Save a picture of the LAGOON window, including the 3D view",
        )
        self.act_export_image = self._action(
            "Export &image...",
            lambda _checked=False: self.export_image(),  # triggered(checked): no path
            "Ctrl+Shift+I",
            tip="The 3D view alone as an image at a size of your choice (as on the screen, "
            "4K, 8K, a width in cm for print): PNG, JPEG or TIFF; drawn by LAGOON or path "
            "traced by Blender Cycles",
        )
        self.act_clean_up = self._action(
            "&Clean up case folder...",
            self.clean_up_case,
            tip="Output in the case folder that is not the run shown (earlier runs, other "
            "solvers, earlier stores): move to LAGOON_archive or delete",
        )
        self.act_convert = self._action(
            "Convert to LAGOON &format...",
            self.convert_case,
            tip="Write the case's VTU/VTP output as a LAGOON store: several times smaller "
            "and faster to read (again: add the outputs written since)",
        )
        self.act_export_movie = self._action(
            "Export &animation...",
            self.export_animation,
            "Ctrl+Shift+E",
            tip="Film the 3D view over the timeline into an MP4 video",
        )
        self.act_one_click_film = self._action(
            "One-click f&ilm...",
            self.one_click_film,
            tip="LAGOON looks through the results, finds shots that suit them (overview, along "
            "the structure or shore, the largest wave) and films them as one MP4",
        )
        self.act_export_figure = self._action(
            "Export &figure...",
            self.export_figure,
            "Ctrl+Shift+P",
            tip="The plots, the free surface lines or the 3D view as a paper figure "
            "(PDF, SVG, PNG)",
        )
        self.act_report = self._action(
            "Case &report...",
            self.case_report_dialog,
            tip="A case as a Word or PDF file: sketch, settings, checks and main results",
        )
        self.act_export_map = self._action(
            "Export to &map or GIS...",
            self.export_map_dialog,
            tip="Results on the real map, for Google Earth or GIS: one item as it is shown, or a "
            "set of maps of the whole run (highest level, depth and speed, flooded land)",
        )
        self.act_figure_editor = self._action(
            "Figure &editor...",
            self.open_figure_editor,
            tip="The 2D plots: build a figure by dragging time series and table columns "
            "onto panels; keep it as a template",
        )
        self.act_wave_analysis = self._action(
            "&Wave analysis...",
            self.open_wave_analysis,
            tip="Spectra and wave parameters of the gauges, reflection, and the response "
            "(RAO) of a floating body, over the plots' time window",
        )
        self.act_compare = self._action(
            "&Compare side by side",
            self.toggle_compare,
            "Ctrl+Shift+2",
            tip="Two 3D views, one case each; cameras and time move together",
        )
        self.act_compare.setCheckable(True)
        self.act_same_view = self._action(
            "&Same view for another run...",
            self.same_view_dialog,
            "Ctrl+Shift+V",
            tip="Show another run as this one is shown: items, colours, cuts, camera and light; "
            "in its place, or beside it to compare",
        )
        self.act_save_view = self._action(
            "Save this &view...",
            self.save_view_dialog,
            tip="Keep the items, colours, cuts, camera and light as a file, for any other run",
        )
        self.act_use_view = self._action(
            "&Use a saved view...",
            self.use_view_dialog,
            tip="Show the case of the selected item as a saved view does",
        )
        self.act_wide_setup = self._action(
            "&Wide set-up",
            self.set_wide_setup,
            "Ctrl+Shift+W",
            tip="In the set-up, the Set-up panel takes the left half of the window (tasks "
            "beside their page), the 3D view the right half; off: a side panel",
        )
        self.act_wide_setup.setCheckable(True)
        self.act_wide_setup.setChecked(_truthy(self.settings.value(WIDE_SETUP_KEY, True)))
        self.act_full_screen = self._action(
            "&Full screen viewer",
            self.toggle_full_screen,
            # not the system's full screen key (Ctrl+Cmd+F on a Mac): macOS takes that
            # for its own full screen, which keeps all panels
            "Ctrl+Shift+F",
            tip="Only the 3D view and the player, on the whole screen (Esc to leave)",
        )
        self.act_full_screen.setCheckable(True)
        # Esc leaves the full screen viewer (and does nothing otherwise)
        self.act_leave_full_screen = self._action(
            "Leave full screen", lambda: self.toggle_full_screen(False), "Esc"
        )
        self.act_leave_full_screen.setEnabled(False)
        self.act_leave_full_screen.setShortcutContext(Qt.ApplicationShortcut)
        self.addAction(self.act_leave_full_screen)
        self.act_play = self._action(
            "&Play / pause", lambda: self.timeline.play_button.toggle(), "Space"
        )
        # one output back or forth: Cmd + arrow on a Mac, Ctrl + arrow elsewhere (Qt's
        # Ctrl is the Command key there); text fields keep the keys for moving by word
        self.act_previous_frame = self._action(
            "Pre&vious frame", lambda: self.timeline.step(-1), "Ctrl+Left"
        )
        self.act_next_frame = self._action(
            "Ne&xt frame", lambda: self.timeline.step(1), "Ctrl+Right"
        )
        self.act_fit_range = self._action(
            "&Fit range to this frame",
            self.fit_range,
            "Ctrl+F",
            tip="Fix the colour range of the selected item to the values of the current frame",
        )
        self.act_add_key = self._action(
            "Add camera &keyframe",
            self.add_camera_key,
            "Ctrl+K",
            tip="Keep the 3D view at this time; between keyframes the camera moves smoothly",
        )
        self.act_remove_key = self._action(
            "Remove camera keyframe",
            self.remove_camera_key,
            tip="Remove the camera keyframe at this time",
        )
        self.act_camera_path = self._action(
            "Follow camera &path",
            lambda on: self.session.set_camera_path(on),
            tip="The 3D view and films follow the camera path through the keyframes",
        )
        self.act_camera_path.setCheckable(True)
        self.act_orbit = self._action(
            "&Orbit around the scene",
            lambda: self.orbit_camera(),  # not triggered's "checked" as the degrees
            tip="Keyframes that take the 3D view once around the scene over the timeline",
        )
        self.act_clear_keys = self._action(
            "Clear camera keyframes",
            self.session.clear_camera_keys,
            tip="Remove all camera keyframes",
        )
        self.bridge.sceneChanged.connect(self._on_camera_keys)
        self._on_camera_keys("reset", "")
        self.act_sun = self._action(
            "S&un and sky...",
            self.show_sun_dialog,
            tip="Where the light comes from, and the Sea and Harbour looks' weather; films use "
            "them too",
        )
        self.sun_dialog = None
        self.act_sea = self._action(
            "S&ea, Harbour and Wave basin looks...",
            self.show_sea_dialog,
            tip="What these looks draw besides the results: the ocean, spray, grass, land, "
            "trees, ships and quays; the hall of the Wave basin",
        )
        self.sea_dialog = None
        self._quay_from_3d = False
        self.act_legend = self._action(
            "&Legend...",
            self.show_legend_dialog,
            tip="Where films put the time and the colour bars, and the 3D view's bars",
        )
        self.legend_dialog = None
        self.act_captions = self._action(
            "&Captions...",
            self.show_captions_dialog,
            tip="A title and numbers of the run on films and saved images",
        )
        self.captions_dialog = None
        self.act_shots = self._action(
            "S&hots for films...",
            self.show_shots_dialog,
            tip="The shots of a film: each its own camera, part of the run and speed",
        )
        self.shots_dialog = None
        self.act_reset_layout = self._action("&Reset layout", self.reset_layout)
        self.act_about = self._action("&About LAGOON", self.about)
        self.act_first_run = self._action(
            "&First run...",
            self.start_first_run,
            tip="From a small case to a figure in about five minutes, step by step",
        )
        self.act_profile = self._action(
            "Record a &performance report",
            self.toggle_profile,
            tip="Record where LAGOON spends its time while you use it; stop to save the report",
        )
        self.act_profile.setCheckable(True)
        self.profiler = None

    def _build_menus(self) -> None:
        bar = self.menuBar()
        file_menu = bar.addMenu("&File")
        file_menu.addAction(self.act_new_case)
        file_menu.addAction(self.act_new_case_scenario)
        file_menu.addAction(self.act_new_case_map)
        file_menu.addAction(self.act_new_case_coupled)
        file_menu.addSeparator()
        file_menu.addAction(self.act_open_case)
        file_menu.addAction(self.act_open_file)
        file_menu.addAction(self.act_open_remote)
        file_menu.addAction(self.act_same_view)
        file_menu.addAction(self.act_reload)
        file_menu.addAction(self.act_follow)
        file_menu.addSeparator()
        file_menu.addAction(self.act_save_inputs)
        file_menu.addAction(self.act_run_divemesh)
        file_menu.addSeparator()
        for action in (self.act_new, self.act_open, self.act_save, self.act_save_as):
            file_menu.addAction(action)
        file_menu.addSeparator()
        file_menu.addAction(self.act_convert)
        file_menu.addAction(self.act_clean_up)
        file_menu.addSeparator()
        file_menu.addAction(self.act_export_script)
        file_menu.addAction(self.act_report)
        file_menu.addAction(self.act_export_figure)
        file_menu.addAction(self.act_figure_editor)
        file_menu.addAction(self.act_export_map)
        file_menu.addAction(self.act_export_image)
        file_menu.addAction(self.act_export_movie)
        file_menu.addAction(self.act_one_click_film)
        file_menu.addAction(self.act_screenshot)
        file_menu.addSeparator()
        file_menu.addAction(self.act_quit)

        edit_menu = bar.addMenu("&Edit")
        edit_menu.addAction(self.act_undo)
        edit_menu.addAction(self.act_redo)
        edit_menu.addSeparator()
        edit_menu.addAction(self.act_remove)

        add_menu = bar.addMenu("&Add")
        for kind, action in self.add_actions.items():
            if kind == "gauge":  # (a point of its own, with nothing read there)
                add_menu.addAction(self.act_gauges)
                add_menu.addAction(self.act_section)
                add_menu.addAction(self.act_verticals)
                add_menu.addAction(self.act_discharge)
                add_menu.addAction(self.act_balance)
                continue
            if kind == "vertical":  # (there without an item: made by clicking places)
                continue
            add_menu.addAction(action)
            if kind == "slice":
                add_menu.addAction(self.act_slice_line)
                add_menu.addAction(self.act_slice_angle)

        view_menu = bar.addMenu("&View")
        view_menu.addAction(self.act_mode_setup)
        view_menu.addAction(self.act_mode_run)
        view_menu.addAction(self.act_mode_results)
        view_menu.addAction(self.act_mode_plots)
        view_menu.addAction(self.act_wide_setup)
        view_menu.addSeparator()
        for dock in self.docks.values():
            view_menu.addAction(dock.toggleViewAction())
        view_menu.addAction(self.act_wave_analysis)
        theme_menu = view_menu.addMenu("&Theme")
        current = str(self.settings.value("view/theme", DEFAULT_THEME))
        self.theme_actions = {}
        for name, label in (("light", "&Light"), ("dark", "&Dark")):
            action = theme_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(name == current)
            action.triggered.connect(lambda _=False, n=name: self.set_theme(n))
            self.theme_actions[name] = action
        look_menu = view_menu.addMenu("&Viewport look")
        current_look = str(self.settings.value("view/look", "studio"))
        self.look_actions = {}
        from lagoonviz.core.looks import WATER_LOOKS
        from lagoonviz.gui.menus import add_header
        from lagoonviz.render.cinematic import PRESETS

        named = {name: f"{preset.label} (cinematic)" for name, preset in PRESETS.items()}
        # LAGOON's own looks, then those that show what Blender renders
        looks = (
            ("LAGOON, plain", {"studio": "&Studio (light)", "ocean": "&Ocean (dark blue)"}),
            ("LAGOON, natural water", {n: t for n, t in named.items() if n in WATER_LOOKS}),
            ("Blender", {n: t for n, t in named.items() if n not in WATER_LOOKS}),
        )
        for header, entries in looks:
            add_header(look_menu, header)
            for name, label in entries.items():
                self._look_action(look_menu, name, label, name == current_look)
        memory_menu = view_menu.addMenu("&Memory use")
        from lagoonviz.core import memory

        self.memory_actions = {}
        for name in memory.MODES:
            action = memory_menu.addAction(memory.LABELS.get(name, name.capitalize()))
            action.setCheckable(True)
            action.setChecked(name == memory.mode())
            action.setToolTip(memory.profile(name).describe())
            action.triggered.connect(lambda _=False, n=name: self.set_memory_use(n))
            self.memory_actions[name] = action
        water_menu = view_menu.addMenu("&White water in Cycles")
        from lagoonviz.gui.export_movie import set_white_water, white_water_setting

        chosen = white_water_setting(self)
        self.white_water_actions = {}
        for name in ("none", "light", "medium", "heavy"):
            action = water_menu.addAction(name.capitalize())
            action.setCheckable(True)
            action.setChecked(name == chosen)
            action.setToolTip("Foam, spray and bubbles in path-traced stills and films")
            action.triggered.connect(lambda _=False, n=name: set_white_water(self, n))
            self.white_water_actions[name] = action
        view_menu.addAction(self.act_sun)
        view_menu.addAction(self.act_sea)
        view_menu.addAction(self.act_legend)
        view_menu.addAction(self.act_captions)
        view_menu.addAction(self.act_shots)
        view_menu.addSeparator()
        view_menu.addAction(self.act_same_view)
        view_menu.addAction(self.act_save_view)
        view_menu.addAction(self.act_use_view)
        view_menu.addAction(self.act_compare)
        view_menu.addAction(self.act_full_screen)
        view_menu.addAction(self.act_play)
        view_menu.addAction(self.act_previous_frame)
        view_menu.addAction(self.act_next_frame)
        view_menu.addAction(self.act_fit_range)
        self.follow_menu = view_menu.addMenu("Go with a &body")
        self.follow_menu.aboutToShow.connect(self._fill_follow_menu)
        camera_menu = view_menu.addMenu("&Camera path")
        camera_menu.addAction(self.act_add_key)
        camera_menu.addAction(self.act_remove_key)
        camera_menu.addAction(self.act_camera_path)
        camera_menu.addAction(self.act_orbit)
        camera_menu.addSeparator()
        camera_menu.addAction(self.act_clear_keys)
        view_menu.addAction(self.act_screenshot)
        view_menu.addAction(self.act_reset_layout)

        help_menu = bar.addMenu("&Help")
        help_menu.addAction(self.act_first_run)
        help_menu.addAction(self.act_profile)
        help_menu.addAction(self.act_about)

    def _build_toolbar(self) -> None:
        self._set_icons()
        self.act_open.setIconText("Open session")
        self.act_save.setIconText("Save")
        self.act_screenshot.setIconText("Screenshot")
        bar = self.toolbar = self.addToolBar("Main")
        bar.setObjectName("toolbar_main")
        bar.setMovable(False)
        bar.setIconSize(QSize(18, 18))
        bar.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        bar.addAction(self.act_open_case)
        bar.addAction(self.act_reload)
        bar.addSeparator()
        bar.addAction(self.act_mode_setup)
        bar.addAction(self.act_mode_run)
        bar.addAction(self.act_mode_results)
        bar.addAction(self.act_mode_plots)
        # only in the set-up: QToolBar hides the action's button with the action
        self.run_divemesh_button = bar.addAction(self.act_run_divemesh)
        bar.addSeparator()
        bar.addAction(self.act_open)
        bar.addAction(self.act_save)
        bar.addSeparator()
        bar.addAction(self.act_undo)
        bar.addAction(self.act_redo)
        bar.addSeparator()
        for kind in TOOLBAR_KINDS:
            bar.addAction(self.add_actions[kind])
            button = bar.widgetForAction(self.add_actions[kind])
            if kind in CHOOSE_DATA and isinstance(button, QToolButton):
                # a click adds as before; the arrow chooses the output
                button.setPopupMode(QToolButton.MenuButtonPopup)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        bar.addWidget(spacer)
        bar.addAction(self.act_screenshot)

    # ------------------------------------------------------------- layout
    def _restore_layout(self) -> None:
        geometry = self.settings.value("window/geometry")
        state = self.settings.value("window/state")
        if isinstance(geometry, QByteArray):
            self.restoreGeometry(geometry)
        self._restored = isinstance(state, QByteArray) and self.restoreState(state, LAYOUT_VERSION)

    def _apply_default_sizes(self) -> None:
        self.resizeDocks([self.docks["scene"], self.docks["properties"]], [260, 300], Qt.Horizontal)
        if self.docks["plots"].isHidden():
            self.resizeDocks([self.docks["timeline"]], [80], Qt.Vertical)
        else:
            self.resizeDocks([self.docks["plots"], self.docks["timeline"]], [240, 80], Qt.Vertical)
        if not self.docks["console"].isHidden():
            self.resizeDocks(
                [self.docks["timeline"], self.docks["console"]], [700, 500], Qt.Horizontal
            )

    def _set_icons(self) -> None:
        for action, name in (
            (self.act_open_case, "open_case"),
            (self.act_open, "open"),
            (self.act_save, "save"),
            (self.act_undo, "undo"),
            (self.act_redo, "redo"),
            (self.act_screenshot, "screenshot"),
            (self.act_reload, "reload"),
            (self.act_mode_setup, "setup"),
            (self.act_mode_run, "run"),
            (self.act_mode_results, "results"),
            (self.act_mode_plots, "plots"),
        ):
            action.setIcon(icon(name))
        for kind in TOOLBAR_KINDS:
            self.add_actions[kind].setIcon(icon(kind))

    def _streamline_start(self) -> dict:
        """New streamlines where the user is looking: in the plane of the selected
        slice, or on the selected free surface; else through the volume."""
        selected = self.scene_tree.selected_id()
        if selected and selected in self.session.scene:
            item = self.session.scene.get(selected)
            if item.kind == "slice" and item.properties["normal"] in ("x", "y", "z"):
                return {
                    "seed_normal": item.properties["normal"],
                    "seed_position": item.properties["position"],
                    "lines_in": "seed plane",
                }
            if item.kind == "free_surface":
                return {"lines_in": "free surface"}
        return {}
