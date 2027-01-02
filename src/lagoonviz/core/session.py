# SPDX-License-Identifier: GPL-3.0-or-later
"""Session: the public scripting interface of LAGOON.

The GUI calls exactly these methods, so everything done in the GUI can be done in
a script, and the GUI's history can be saved as a script::

    from lagoonviz.core import Session

    session = Session()
    session.add_item("free_surface", colormap="balance")
    session.set_property("free_surface-1", "opacity", 0.8)
    session.save("flume.lagoon-session")
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from lagoonviz.core.commands import (
    AddItem,
    Command,
    CommandStack,
)
from lagoonviz.core.data.manager import DataManager
from lagoonviz.core.data.reef3d import ROLES
from lagoonviz.core.scene import Scene
from lagoonviz.core.session_parts.blockfiles import BlockFilesPart
from lagoonviz.core.session_parts.blocks import BlocksPart
from lagoonviz.core.session_parts.cases import CasesPart
from lagoonviz.core.session_parts.common import (  # noqa: F401
    CARVE_BEFORE,
    POROUS_LOOK,
    GeoDatJob,
    _g54,
    _new_draft,
    _open_edges,
    _refined_cfd_volume,
    _StatisticsJob,
    _window,
    _write_points,
    direction_of,
    drafts_folder,
    log,
    sun_vector,
)
from lagoonviz.core.session_parts.coral import CoralPart
from lagoonviz.core.session_parts.earth import EarthPart
from lagoonviz.core.session_parts.files import FilesPart
from lagoonviz.core.session_parts.gis import GisPart
from lagoonviz.core.session_parts.inputs import InputsPart
from lagoonviz.core.session_parts.items import ItemsPart
from lagoonviz.core.session_parts.results import ResultsPart
from lagoonviz.core.session_parts.rivers import RiversPart
from lagoonviz.core.session_parts.same_view import SameViewPart
from lagoonviz.core.session_parts.sea import SeaPart
from lagoonviz.core.session_parts.solids import SolidsPart
from lagoonviz.core.session_parts.view import ViewPart
from lagoonviz.core.shots import Shown

#: Suggested file extension for saved sessions.
SESSION_EXTENSION = ".lagoon-session"

#: Log listener: ``callback(line)`` receives each recorded or undone command as text.
LogListener = Callable[[str], None]


class Session(
    CasesPart,
    InputsPart,
    RiversPart,
    BlockFilesPart,
    SolidsPart,
    CoralPart,
    BlocksPart,
    EarthPart,
    SeaPart,
    ItemsPart,
    ResultsPart,
    GisPart,
    ViewPart,
    SameViewPart,
    FilesPart,
):
    def __init__(self) -> None:
        self.scene = Scene()
        #: a shot of a film looked at in the window (its number): the camera follows it
        self.previewed_shot: int | None = None
        #: what a shot that is played or filmed shows in place of the session's own colours
        self.shown_shot = Shown(self)
        self._followers: dict = {}  # (item, part) -> the body a camera goes with
        self.stack = CommandStack(self.scene)
        #: opens the cases of the scene and loads frames (runtime state, not saved)
        self.data = DataManager(self.scene)
        self.path: Path | None = None
        self._origin: Path | None = None  # file the recorded script starts from
        #: figures, films and screenshots made: (command they followed, script code)
        self._outputs: list[tuple[Command | None, str]] = []
        self._log_listeners: list[LogListener] = []
        self.stack.subscribe(self._on_stack)
        #: background map item -> (its case folder, its case item), to keep it there
        self._map_folders: dict = {}
        #: cases opened before they had results: these are shown once they are there
        self._without_results: set[str] = set()
        self._maps_removed: list = []
        self.scene.subscribe(self._remember_maps)
        #: where the last geo.dat came from (make_geo_dat): file name or web sources
        self.geo_sources: list[str] = []
        #: what the last sea_conditions could not read (NorKyst before 2017, ...)
        self.sea_notes: list[str] = []

    # ------------------------------------------------------------- log
    def subscribe_log(self, callback: LogListener) -> None:
        self._log_listeners.append(callback)

    def _log(self, line: str) -> None:
        for callback in list(self._log_listeners):
            callback(line)

    def _on_stack(self, kind: str, command: Command | None) -> None:
        self._maps_taken_away()
        if command is None:
            return
        if kind == "do":
            self._log(command.to_script())
        elif kind == "merged":
            self._log(f"{command.to_script()}  # final value")
        elif kind == "merge":
            return
        else:
            self._log(f"# {kind}: {command.label}")

    # ------------------------------------------------------------- editing
    def add_item(self, kind: str, name: str | None = None, **properties: Any) -> str:
        """Add a scene item and return its id (a "River corridor": the case's
        corridor, laid out first if it has none, :meth:`add_corridor`)."""
        if kind == "corridor" and not self._replaying_corridor(properties):
            return self.add_corridor(case=properties.get("case") or None)
        if kind == "multiblock" and not self._replaying_multiblock(properties):
            return self.add_multiblock(case=properties.get("case") or None)
        command = AddItem(kind, name, properties)
        self.stack.execute(command)
        assert command.item_id is not None
        return command.item_id

    @property
    def mode(self) -> str:
        """ "results" or "setup" (see :meth:`set_mode`)."""
        return self.scene.mode

    def _follow_datasets(self, case_id: str | None = None) -> None:
        """After a reload: an item whose ``dataset`` the case no longer has (DIVEMesh's
        solids of a run before, now NHFLOW's direct forcing solids; an output folder
        removed) shows the case's current dataset of its kind, one of the case's main
        datasets that no other item of the case shows; without one its kind's default
        (empty: the output of its role). Said in the console; not an undo step."""
        for item in list(self.scene):
            key = str(item.properties.get("dataset", "") or "")
            if not key or item.kind == "case":
                continue
            owner = self.data.case_item(item.id)
            if owner is None or (case_id and owner.id != case_id):
                continue
            case = self.data.case(item.id)
            if case is None or key in case.datasets:
                continue
            shown = {
                str(other.properties.get("dataset", "") or "")
                for other in self.scene
                if other.id != item.id
                and other.kind == item.kind
                and self.data.case_item(other.id) is owner
            }
            new = ""
            for role, dataset in case.main_datasets().items():
                if ROLES.get(role) == item.kind and dataset.key not in shown:
                    new = dataset.key
                    break
            self.scene.update(item.id, properties={"dataset": new})
            self._log(f"# {item.name}: {key} is gone, it shows {new or 'its default'} now")

    def grow(self, before: dict[str, tuple], after: dict[str, tuple]) -> bool:
        """New outputs of runs still writing into their LAGOON stores, without reading
        the cases again (:meth:`DataManager.grow`): ``before`` and ``after`` are the
        cases' signatures by case item. True if that was all that changed; False: the
        cases must be read again (:meth:`reload`). Not an undo step."""
        if set(before) != set(after):
            return False
        changed = [c for c in after if before[c] != after[c]]
        if not all(self.data.grow(c, before[c], after[c]) for c in changed):
            return False
        if changed:
            self.scene.data_changed()
        return True

    def undo(self) -> None:
        self.stack.undo()

    def redo(self) -> None:
        self.stack.redo()
