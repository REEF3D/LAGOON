# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Adding items to the scene from the menus, and memory use."""

from __future__ import annotations

from PySide6.QtWidgets import QMenu

from lagoonviz.core.kinds import KINDS
from lagoonviz.gui.window.common import MEMORY_KEY, VOLUME_TOOLS, log


class ItemsPart:
    """A part of :class:`MainWindow` (module doc)."""

    def _item_picked(self, item_id: str) -> None:
        """An item clicked in the scene: its properties come to the front (the Set-up
        panel shares their place). In the set-up, a case and its set-up items stay
        with the Set-up panel, which edits them."""
        if not item_id or item_id not in self.session.scene or self.full_screen:
            return
        kind = self.session.scene.get(item_id).kind
        if self.session.mode == "setup" and kind in ("case", "setup", "grid"):
            return
        if self.session.mode == "setup" and kind in ("corridor", "multiblock"):
            panel = self.setup_panel  # edited in the River or the Blocks tab
            panel.show_tool(panel.river_tab if kind == "corridor" else panel.blocks_tab)
            if "setup" in self.docks:
                self.docks["setup"].show()
                self.docks["setup"].raise_()
            return
        dock = self.docks["properties"]
        dock.show()
        dock.raise_()

    def set_memory_use(self, name: str) -> None:
        """View → Memory use: performance (in memory, fast), balanced, low memory
        (large cases fit, slower) or streaming (very large cases: coarser while
        playing); kept for the next start."""
        from lagoonviz.core import memory

        use = memory.set_mode(name)
        self.settings.setValue(MEMORY_KEY, name)
        self.session.data.cache.trim()
        self.loader.set_workers(use.loader_workers)
        for key, action in self.memory_actions.items():
            action.setChecked(key == name)
        self.statusBar().showMessage(f"Memory use {use.describe()}", 8000)

    def add_item(self, kind: str) -> str:
        """Add an item from the menu or toolbar (slices start in the middle of the volume).
        With several cases open, slices, iso-surfaces and streamlines cut the case of
        the selected item (or the one the active view shows), if it has a volume. What
        cannot be added is said in the status bar ("" returned): a river corridor
        without a domain raised out of the menu."""
        try:
            return self._add_item(kind)
        except (ValueError, KeyError, OSError) as error:
            text = str(error).strip("'\"") or type(error).__name__
            self.statusBar().showMessage(f"{KINDS[kind].label} not added: {text}", 10000)
            log.info("%s not added: %s", kind, text)
            return ""

    def _add_item(self, kind: str) -> str:
        case = self._target_case() if kind in VOLUME_TOOLS else {}
        if kind in ("iso_surface", "iso_volume", "slice", "streamlines"):
            case = {**case, **self._target_dataset(kind)}
        if kind == "statistics":
            return self._add_statistics(**case)
        if kind == "difference":
            self.compare_runs()
            return ""
        if kind == "slice":
            return self.session.add_slice("y", **case)
        if kind == "iso_surface":
            return self.session.add_iso_surface(**case)
        if kind == "iso_volume":
            return self.session.add_iso_volume(**case)
        if kind == "streamlines":
            return self.session.add_streamlines(**self._streamline_start(), **case)
        if kind == "volume":  # the volume a case opened with, switched off: show it
            wanted = case.get("case")
            hidden = [
                i
                for i in self.session.scene
                if i.kind == "volume"
                and not i.visible
                and (not wanted or self.session.data.case_item(i.id).id == wanted)
            ]
            if hidden:
                self.session.set_visible(hidden[0].id, True)
                return hidden[0].id
            return self.session.add_item(kind, **case)
        return self.session.add_item(kind)

    def _fill_data_menu(self, kind: str, menu: QMenu) -> None:
        """The outputs a new item of this kind can show, in every open case:
        automatic first (the selected item's data, else the case's own)."""
        menu.clear()
        auto = menu.addAction("Automatic")
        auto.setStatusTip("The data of the selected item, else the case's own")
        auto.triggered.connect(lambda _=False, k=kind: self.add_item(k))
        if kind == "slice":
            menu.addAction(self.act_slice_line)
            menu.addAction(self.act_slice_angle)
        choices = self.session.data.addable(kind)
        several = sum(i.kind == "case" for i in self.session.scene) > 1
        if choices:
            menu.addSeparator()
        else:
            none = menu.addAction("No output of this kind in the open cases")
            none.setEnabled(False)
        for case_id, key, label in choices:
            action = menu.addAction(label)
            action.setStatusTip(f"Add a {KINDS[kind].label.lower()} of {label}")
            action.triggered.connect(
                lambda _=False, k=kind, d=key, c=case_id: self._add_of(k, d, c if several else None)
            )

    def _add_statistics(self, source: str = "", case: str | None = None) -> str | None:
        """A statistics item, its map worked out in a worker thread (every output of
        the run is read) with a progress dialog; taken back when it fails."""
        from lagoonviz.gui.jobs import run_job

        props = {"case": case} if case else {}
        item = self.session.add_statistics(source=source, compute=False, **props)
        try:
            job = self.session.statistics_job(item)
        except ValueError as error:
            self.session.undo()
            self.statusBar().showMessage(str(error), 8000)
            return None

        def failed(message: str) -> None:
            if item in self.session.scene:
                self.session.undo()
            self.statusBar().showMessage(f"Statistics: {message}", 10000)

        run_job(self, "Statistics", job.run, lambda _r: job.finish(), failed)
        return item

    def _add_of(self, kind: str, dataset: str, case: str | None) -> str | None:
        if kind == "statistics":
            return self._add_statistics(dataset, case)
        try:
            return self.session.add_of(kind, dataset, case=case)
        except ValueError as error:
            self.statusBar().showMessage(str(error), 8000)
            return None

    def _target_dataset(self, kind: str) -> dict:
        """``{"case": id, "dataset": key}`` of the data the selected item shows, when
        a new item of this kind can be made of it: iso-surfaces and iso-volumes of a
        volume or a surface (free surface, bed: iso-lines, iso-patches), slices and
        streamlines of a volume. Selected: a volume, a surface, or a slice or iso item
        of a volume (the same volume). Else nothing: the case's own volume."""
        data = self.session.data
        selected = self.scene_tree.selected_id()
        if not selected or selected not in self.session.scene:
            return {}
        dataset = data.dataset(selected)
        if dataset is None:
            return {}
        volume = dataset.kind == "UnstructuredGrid"
        surface = getattr(dataset, "surface_like", False) or dataset.role == "amr"
        wanted = volume or (surface and kind in ("iso_surface", "iso_volume"))
        if not wanted:
            return {}
        case_item = data.case_item(selected)
        found = {"dataset": dataset.key}
        if case_item is not None and sum(i.kind == "case" for i in self.session.scene) > 1:
            found["case"] = case_item.id
        return found

    def _target_case(self) -> dict:
        """``{"case": id}`` for an item that cuts a volume, when several cases are
        open: the selected item's case, else the case the second view shows when it
        has the focus, if that case has a volume (else the first with one)."""
        data = self.session.data
        if sum(i.kind == "case" for i in self.session.scene) < 2:
            return {}
        prefer = self.scene_tree.selected_id()
        second = self.viewport2
        if second is not None and not second.isHidden() and second.case_filter:
            if second.hasFocus() or second.isAncestorOf(self.focusWidget()):
                prefer = second.case_filter
        if prefer and prefer not in self.session.scene:
            prefer = None
        case_id = data.volume_case(prefer)
        return {"case": case_id} if case_id else {}
