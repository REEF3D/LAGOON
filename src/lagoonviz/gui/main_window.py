# SPDX-License-Identifier: GPL-3.0-or-later
"""LAGOON main window: Blender-style layout with dockable panels.

Scene tree on the left, viewport in the centre, properties on the right, plots,
timeline and Python console along the bottom.
"""

from __future__ import annotations

import os
import time as time_module
from pathlib import Path

from PySide6.QtCore import QLocale, QSettings, Qt, QTimer
from PySide6.QtGui import (
    QCloseEvent,
    QIcon,
)
from PySide6.QtWidgets import (
    QDockWidget,
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QSplitter,
    QStackedWidget,
)

import lagoonviz
from lagoonviz.core import Session
from lagoonviz.core.data.manager import BackgroundLoader
from lagoonviz.gui.bridge import SessionBridge
from lagoonviz.gui.open_remote import RemoteNews
from lagoonviz.gui.panels import (
    ConsolePanel,
    PlotsPanel,
    ProfilesPanel,
    PropertiesPanel,
    RunMonitorPanel,
    SceneTreePanel,
    SetupPanel,
    TimelinePanel,
    VerticalsPanel,
    create_viewport,
)
from lagoonviz.gui.resources import app_icon_path
from lagoonviz.gui.window.building import BuildingPart
from lagoonviz.gui.window.common import (  # noqa: F401
    CHOOSE_DATA,
    FOLLOW_SECONDS,
    HIDDEN_AT_START,
    LAYOUT_VERSION,
    MEMORY_KEY,
    PLOTS_KEY,
    QWIDGETSIZE_MAX,
    SESSION_FILTER,
    TOOLBAR_KINDS,
    VOLUME_TOOLS,
    WIDE_SETUP_KEY,
    WIDE_SETUP_SHARE,
    _free_width,
    _truthy,
    log,
)
from lagoonviz.gui.window.files import FilesPart
from lagoonviz.gui.window.items import ItemsPart
from lagoonviz.gui.window.modes import ModesPart
from lagoonviz.gui.window.results import ResultsPart
from lagoonviz.gui.window.same_view import SameViewPart
from lagoonviz.gui.window.views import ViewsPart


class MainWindow(
    BuildingPart,
    ModesPart,
    ItemsPart,
    ResultsPart,
    ViewsPart,
    SameViewPart,
    FilesPart,
    QMainWindow,
):
    def __init__(self, session: Session | None = None, settings: QSettings | None = None):
        super().__init__()
        # numbers as in scripts and papers: decimal point, no digit grouping
        locale = QLocale(QLocale.English, QLocale.UnitedKingdom)
        locale.setNumberOptions(QLocale.OmitGroupSeparator)
        QLocale.setDefault(locale)
        # the wheel scrolls the panels, not the numbers and choices in them
        from lagoonviz.gui import wheel_guard

        wheel_guard.install()
        self.session = session or Session()
        self.bridge = SessionBridge(self.session, self)
        self.settings = settings if settings is not None else QSettings()
        self.dirty = False
        self.closed = False
        #: the strip that leads through a first run, while it is open
        self.first_run = None
        #: ask before discarding unsaved changes (tests and batch tools switch this off)
        self.ask_before_discard = True

        self.setObjectName("LagoonMainWindow")
        self.setWindowIcon(QIcon(str(app_icon_path())))
        self.setDockNestingEnabled(True)
        self.resize(1400, 860)

        # frames are read in background threads and kept in the session's cache
        from lagoonviz.core import memory

        if not os.environ.get("LAGOON_MEMORY"):  # (the environment wins: scripts, tests)
            saved = str(self.settings.value(MEMORY_KEY, memory.DEFAULT_MODE))
            memory.set_mode(saved if saved in memory.MODES else memory.DEFAULT_MODE)
        self.loader = BackgroundLoader(self.session.data, workers=memory.current().loader_workers)

        # panels
        self.viewport = create_viewport(
            self.bridge, self.loader, self, str(self.settings.value("view/look", "studio"))
        )
        self.viewport.statusMessage.connect(lambda text: self.statusBar().showMessage(text, 8000))
        self.viewport.frameStep.connect(lambda step: self.timeline.step(step))
        self.viewport.frameShown.connect(lambda item_id: self.properties.frame_shown(item_id))
        self.viewport.itemProblem.connect(lambda item_id: self.properties.show_problem(item_id))
        # the 3D views sit in a splitter: one normally, two when comparing cases
        self.viewports = QSplitter(Qt.Horizontal)
        self.viewports.setObjectName("viewports")
        self.viewports.setChildrenCollapsible(False)
        self.viewports.addWidget(self.viewport)
        # the middle of the window: the 3D views, or the 2D plots (the figure editor)
        self.central = QStackedWidget()
        self.central.setObjectName("central")
        self.central.addWidget(self.viewports)
        self.setCentralWidget(self.central)
        # the Run mode's page: the queue of runs on this Mac (followed in every mode)
        from lagoonviz.gui.run_page import RunPage

        self.run_page = RunPage(self.settings)
        self.run_page.open_cases = self._open_case_folders
        self.run_page.save_open = self._save_open_inputs
        self.run_page.openRequested.connect(self.open_run_results)
        self.run_page.reportRequested.connect(self.case_report_dialog)
        self.run_page.message.connect(lambda text: self.statusBar().showMessage(text, 8000))
        self.central.addWidget(self.run_page)
        self.plots_editor = None  # made when the 2D plots are first shown
        self.viewport2 = None
        self.scene_tree = SceneTreePanel(self.bridge)
        self.properties = PropertiesPanel(self.bridge)
        self.timeline = TimelinePanel(self.bridge, loader=self.loader, busy=self._views_busy)
        self.timeline.exit_full_screen.clicked.connect(lambda: self.toggle_full_screen(False))
        self.timeline.keyRequested.connect(self.add_camera_key)
        self.timeline.statusMessage.connect(lambda t: self.statusBar().showMessage(t, 8000))
        self.timeline.waits_for = self._views_wait_for
        self.plots = PlotsPanel(self.bridge)
        self.profiles = ProfilesPanel(self.bridge)
        self.verticals = VerticalsPanel(self.bridge)
        self.run_monitor = RunMonitorPanel(self.bridge)
        self.run_monitor.follow = lambda on: self.set_follow(on)
        self.console = ConsolePanel(self.bridge)
        self.setup_panel = SetupPanel(self.bridge, self.settings)
        # the Map tab draws the domain in the 3D view's 2D top view
        self.setup_panel.map_tab.drawDomain.connect(self.viewport.start_domain_drawing)
        self.viewport.domainDrawn.connect(self.setup_panel.map_tab.domain_drawn)
        self.viewport.modelTurned.connect(self.setup_panel.map_tab.model_turned)
        self.setup_panel.map_tab.northUp.connect(self.viewport.point_north)
        self.setup_panel.map_tab.view_centre = self.viewport.view_centre
        # the Porous and Solids tabs draw a structure's plan there too
        for tab in (
            self.setup_panel.porous_tab,
            self.setup_panel.solids_tab,
            self.setup_panel.builder_tab,
            self.setup_panel.refinement_tab,
        ):
            tab.drawArea.connect(self.viewport.start_domain_drawing)
            self.viewport.areaDrawn.connect(tab.area_drawn)
        # weirs, gates, culverts, pumps, plants: traced point by point there
        for tab in (*self.setup_panel.block_file_tabs(), self.setup_panel.builder_tab):
            tab.drawLine.connect(self.viewport.start_line_drawing)
            self.viewport.lineDrawn.connect(tab.line_drawn)
        # the River tab: an area drawn, the banks' points dragged there
        river = self.setup_panel.river_tab
        river.drawArea.connect(self.viewport.start_domain_drawing)
        self.viewport.areaDrawn.connect(river.area_drawn)
        river.drawLine.connect(self.viewport.start_line_drawing)
        river.stopLine.connect(lambda: self.viewport.stop_line_drawing())
        self.viewport.lineDrawn.connect(river.line_drawn)
        # gauges and sections placed after the run
        self._sampling = None
        self._cut_drawn = None  # the slice whose line is being drawn
        self.viewport.lineDrawn.connect(self._cut_picked)
        self.viewport.samplingWanted.connect(self._place)
        self.viewport.lineDrawn.connect(self._places_picked)
        self.viewport.probeOverTime.connect(self.probe_over_time)
        self.properties.samplingWanted.connect(self._sampling_wanted)
        river.editPoints.connect(self.viewport.start_corridor_editing)
        river.stopEditing.connect(self.viewport.stop_corridor_editing)
        self.viewport.corridorPointMoved.connect(river.point_moved)
        self.viewport.corridorEditingStopped.connect(river.editing_stopped)
        # the Blocks tab: an area drawn, corners and points dragged, edges clicked there
        blocks = self.setup_panel.blocks_tab
        blocks.drawArea.connect(self.viewport.start_domain_drawing)
        self.viewport.areaDrawn.connect(blocks.area_drawn)
        blocks.editBlocks.connect(self.viewport.start_blocks_editing)
        blocks.stopEditing.connect(self.viewport.stop_blocks_editing)
        self.viewport.blockVertexMoved.connect(blocks.vertex_moved)
        self.viewport.blockPointMoved.connect(blocks.point_moved)
        self.viewport.blockEdgePicked.connect(blocks.edge_picked)
        self.viewport.blocksEditingStopped.connect(blocks.editing_stopped)
        self.setup_panel.map_tab.newCase.connect(self.new_case_from_map_dialog)

        self.docks: dict[str, QDockWidget] = {}
        self._tabs_timer = QTimer(self)  # once after panels were shown or hidden
        self._tabs_timer.setSingleShot(True)
        self._tabs_timer.setInterval(0)
        self._tabs_timer.timeout.connect(self._tidy_tabs)
        self._dock("scene", "Scene", self.scene_tree, Qt.LeftDockWidgetArea)
        self._dock("properties", "Properties", self.properties, Qt.RightDockWidgetArea)
        # the set-up's input files beside the properties, as a tab next to them
        self._dock("setup", "Set-up", self.setup_panel, Qt.RightDockWidgetArea)
        self.tabifyDockWidget(self.docks["properties"], self.docks["setup"])
        self.docks["properties"].raise_()
        self._dock("plots", "Plots", self.plots, Qt.BottomDockWidgetArea)
        self._dock("timeline", "Timeline", self.timeline, Qt.BottomDockWidgetArea)
        self._dock("console", "Python console", self.console, Qt.BottomDockWidgetArea)
        self.splitDockWidget(self.docks["plots"], self.docks["timeline"], Qt.Vertical)
        self.splitDockWidget(self.docks["timeline"], self.docks["console"], Qt.Horizontal)
        # free surface lines share the plots' place, as a tab next to them
        self._dock("profiles", "Free surface lines", self.profiles, Qt.BottomDockWidgetArea)
        self.tabifyDockWidget(self.docks["plots"], self.docks["profiles"])
        self._dock("verticals", "Vertical profiles", self.verticals, Qt.BottomDockWidgetArea)
        self.tabifyDockWidget(self.docks["profiles"], self.docks["verticals"])
        # how the latest run is going, a tab there too
        self._dock("run", "Run monitor", self.run_monitor, Qt.BottomDockWidgetArea)
        self.tabifyDockWidget(self.docks["verticals"], self.docks["run"])
        self.docks["plots"].raise_()
        for name in HIDDEN_AT_START:  # in their places, for when they are shown
            self.docks[name].hide()
        self._default_state = self.saveState(LAYOUT_VERSION)
        self._sized = False

        self.scene_tree.selectionChanged.connect(self.properties.show_item)
        self.scene_tree.itemPicked.connect(self._item_picked)
        self.bridge.historyChanged.connect(self._on_history)
        self.bridge.sceneChanged.connect(self._on_mode_event)
        self.bridge.sceneChanged.connect(self._show_plot_panel)
        self.bridge.timeChanged.connect(self._plots_time)

        self._build_actions()
        self.scene_tree.tree.addAction(self.act_same_view)  # (its right click)
        self.act_wide_setup.setIconText("Wide")
        self.wide_button = self.setup_panel.add_action_button(self.act_wide_setup)
        self._build_menus()
        self.setup_panel.offer_starts(
            {
                "empty": self.act_new_case,
                "scenario": self.act_new_case_scenario,
                "map": self.act_new_case_map,
                "coupled": self.act_new_case_coupled,
                "open": self.act_open_case,
                "first run": self.act_first_run,
            }
        )
        self._build_toolbar()
        self._restore_layout()
        self._on_history()
        self._apply_mode()
        self.dirty = False
        self._update_title()
        self.remote_news = RemoteNews(self)  # connections to other computers
        self.statusBar().showMessage("Ready", 3000)

    def showEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        super().showEvent(event)
        # dock sizes only apply once the window has a size; saved layouts keep their own
        if not self._sized and not self._restored:
            self._apply_default_sizes()
        self._sized = True

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 (Qt naming)
        if not self.confirm_discard():
            event.ignore()
            return
        if self.ask_before_discard and not self.setup_panel.ask_to_save(self):
            event.ignore()
            return
        self._keep_plot()
        self.run_page.timer.stop()
        self.run_page.wait(5.0)  # (a run being started is written down first)
        self.run_page.results_view.stop()
        if self.full_screen:
            # closed in the full screen viewer: keep the window as it was before it,
            # panels and toolbar included, for the next start
            state, _maximized, geometry, _shown = self._before_full_screen
        elif self.plots_mode:  # the panels as they were before the 2D plots
            state, geometry = self._before_plots[0], self.saveGeometry()
        elif self.run_mode:  # the panels as they were before the Run mode
            state, geometry = self._before_run[0], self.saveGeometry()
        elif self.wide_setup:  # the panels as they are without the wide set-up
            state, geometry = self._before_wide, self.saveGeometry()
        else:
            state, geometry = self.saveState(LAYOUT_VERSION), self.saveGeometry()
        self.settings.setValue("window/geometry", geometry)
        self.settings.setValue("window/state", state)
        self.timeline.timer.stop()
        self.closed = True  # (jobs still running do not report to it: gui.jobs)
        self.remote_news.leave()
        self.loader.shutdown()
        event.accept()

    # ------------------------------------------------------------- history and title
    def _on_history(self) -> None:
        stack = self.session.stack
        self.act_undo.setEnabled(stack.can_undo)
        self.act_redo.setEnabled(stack.can_redo)
        self.act_undo.setText(f"&Undo {stack.undo_label}" if stack.undo_label else "&Undo")
        self.act_redo.setText(f"&Redo {stack.redo_label}" if stack.redo_label else "&Redo")
        self.act_undo.setIconText("Undo")
        self.act_redo.setIconText("Redo")
        self.act_undo.setToolTip(self.act_undo.text().replace("&", ""))
        self.act_redo.setToolTip(self.act_redo.text().replace("&", ""))
        self.dirty = True
        self._update_title()

    def _update_title(self) -> None:
        name = self.session.path.name if self.session.path else "Untitled"
        self.setWindowTitle(f"{name}{' *' if self.dirty else ''} - LAGOON")

    # ------------------------------------------------------------- files
    def confirm_discard(self) -> bool:
        """Ask before throwing away unsaved changes. Returns True to go ahead."""
        scene = self.session.scene
        changed = self.session.stack.can_undo or scene.camera_keys or scene.shots
        if not self.ask_before_discard or not self.dirty or not changed:
            return True
        answer = QMessageBox.question(
            self,
            "Unsaved changes",
            "The session has unsaved changes. Discard them?",
            QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Cancel,
        )
        return answer == QMessageBox.Discard

    # ------------------------------------------------------------- help
    def toggle_profile(self, on: bool | None = None, path: str | Path | None = None) -> str | None:
        """Help → Record a performance report: on, every thread's doings are counted;
        off, the report is saved (asked where, or ``path``). Returns where it went."""
        from lagoonviz.gui.profiler import Recorder

        on = self.act_profile.isChecked() if on is None else bool(on)
        self.act_profile.setChecked(on)
        if on:
            self.profiler = Recorder()
            self.profiler.start()
            self.statusBar().showMessage(
                "Recording a performance report: use LAGOON as when it is slow, then "
                "Help → Record a performance report again to stop and save it",
                15000,
            )
            return None
        recorder, self.profiler = self.profiler, None
        if recorder is None:
            return None
        recorder.stop()
        if path is None:
            stamp = time_module.strftime("%Y%m%d-%H%M%S")
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Save the performance report",
                str(Path(self._last_dir()) / f"lagoon-performance-{stamp}.txt"),
                "Text (*.txt)",
            )
        if not path:
            return None
        saved = recorder.save(path)
        self.statusBar().showMessage(f"Performance report saved to {saved}", 10000)
        return str(saved)

    def about(self) -> None:
        QMessageBox.about(
            self,
            "About LAGOON",
            f"<b>LAGOON {lagoonviz.__version__}</b><br>"
            "Lightweight Animation and Graphics for Open Ocean Numerics<br><br>"
            "Part of the REEF3D family. Licensed under the GNU GPL v3 or later; "
            "the LAGOON data format library is MIT-licensed.",
        )
