# SPDX-License-Identifier: GPL-3.0-or-later
"""The scene: everything a LAGOON session shows, as plain serialisable data.

The scene knows nothing about Qt, GPUs or plotting. The GUI and the renderers
observe it; commands change it.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lagoonviz.core.kinds import KINDS, default_properties

#: Version of the session file layout written by :meth:`Scene.save`.
SESSION_FORMAT = 1

#: Observer signature: ``callback(event, item_id)``.
#: Events: ``"added"``, ``"removed"``, ``"changed"``, ``"time"``, ``"reset"``.
Observer = Callable[[str, str | None], None]


#: the sides a 2D view can look from
PLAN_SIDES = ("top", "front", "back", "right", "left")


#: the item_id of a "reset" sent by :meth:`Scene.data_changed`: the items are the
#: same, their data was read again (views keep what they show until the new frames
#: are there); a session loaded or cleared sends "reset" with None
DATA_RESET = "data"

#: events of view state, not of the items (panels that only show items skip them)
VIEW_EVENTS = (
    "camera",
    "camera_keys",
    "sun",
    "sky",
    "sea_look",
    "play_range",
    "highlight",
    "legend",
    "captions",
    "shots",
    "follow",
    "georef_tried",
)

#: the Sea look's ripples as sessions had them on a free surface -> its "ripples" now
OLD_RIPPLES = {"none": 0.0, "light": 0.5, "strong": 1.6}

#: what :meth:`Scene.to_dict` has of the view: all but the items and the mode
VIEW_KEYS = (
    "time", "camera", "plan_view", "plan_side", "camera_keys", "camera_path", "follow", "sun",
    "clock", "sky", "sea_look", "quays", "play_range", "legend", "captions", "shots",
)  # fmt: skip

#: what the session works on: the results of a run, or its set-up (the input files,
#: DIVEMesh's grid); each mode shows its own items
MODES = ("results", "setup")
#: kinds of items that belong to the set-up: hidden in the results unless ticked
SETUP_KINDS = ("setup", "grid", "corridor", "multiblock")
#: kinds of items with a check box of their own in each mode (on in the set-up, off
#: over the results until ticked there): the set-up items and geo.dat's points; the
#: background map is not one of them: it lies under the set-up and the results alike
MODE_KINDS = (*SETUP_KINDS, "geodat")


@dataclass
class SceneItem:
    """One entry in the scene tree: a case, a surface, a slice, a gauge, ..."""

    id: str
    kind: str
    name: str
    visible: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "name": self.name,
            "visible": self.visible,
            "properties": copy.deepcopy(self.properties),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SceneItem:
        return cls(
            id=data["id"],
            kind=data["kind"],
            name=data["name"],
            visible=bool(data.get("visible", True)),
            properties=copy.deepcopy(data.get("properties", {})),
        )


def _chosen(options: dict) -> dict:
    """The natural water looks' options that were chosen: those that are not as by default,
    or that the looks have differently by themselves; under "looks" those of one look."""
    from lagoonviz.core.looks import LOOKS_OWN, WATER_LOOKS, looks_own, sea_options

    flat = {k: v for k, v in options.items() if k != "looks"}
    whole, own = sea_options(flat), sea_options()
    out: dict = {k: whole[k] for k in whole if k in flat and (whole[k] != own[k] or k in LOOKS_OWN)}
    looks = {}
    for look, given in (options.get("looks") or {}).items():
        if look not in WATER_LOOKS:
            raise ValueError(f"unknown look {look!r}: {', '.join(WATER_LOOKS)}")
        given = {k: v for k, v in given.items() if k in looks_own(look)}
        kept = {k: v for k, v in sea_options(given).items() if k in given}
        if kept:
            looks[look] = kept
    return out | ({"looks": looks} if looks else {})


def _quay(q: dict) -> dict:
    """A quay's description, checked."""
    start, end = (tuple(float(v) for v in q[k][:2]) for k in ("start", "end"))
    if start == end:
        raise ValueError("a quay needs two different ends")
    deep = min(max(float(q.get("deep", 150.0)), 10.0), 1500.0)
    top = None if q.get("top") is None else float(q["top"])
    return {"start": start, "end": end, "top": top, "deep": deep}


class Scene:
    """Ordered collection of scene items plus the current time.

    Item ids are deterministic (``<kind>-<n>``), so a recorded script replayed in a
    fresh session produces the same ids and the same scene.
    """

    def __init__(self) -> None:
        self._items: dict[str, SceneItem] = {}
        self._counters: dict[str, int] = {}
        self._observers: list[Observer] = []
        self.time: float = 0.0
        #: saved 3D view (camera state from the renderer); view state, not undoable
        self.camera: dict[str, Any] | None = None
        #: 2D: orthographic, no rotation (view state, not undoable)
        self.plan_view: bool = False
        #: the side the 2D view looks from: "top" (everything drawn flat), or "front",
        #: "back", "right", "left" (an elevation of the shapes as they are)
        self.plan_side: str = "top"
        #: camera keyframes: [{"time": t, "state": camera state}], in time order
        self.camera_keys: list[dict[str, Any]] = []
        #: the views and films follow the camera path through the keys
        self.camera_path: bool = False
        #: the body the camera goes with (lagoonviz.core.follow): {"item", "mount", "part"},
        #: and the camera "view" as it was at "time"; None: with none
        self.follow: dict[str, Any] | None = None
        #: where the sun is: (azimuth, elevation) in degrees, azimuth from +x towards
        #: +y, elevation above the horizon; None: where the look puts it
        self.sun: tuple[float, float] | None = None
        #: the time of day that puts the sun where it is then (lagoonviz.core.daytime.Clock),
        #: in place of ``sun``; None: no clock
        self.clock = None
        #: the sky of the Sea look (lagoonviz.core.looks.SKIES); None: the look's own
        self.sky: str | None = None
        #: what the Sea look draws besides the results (lagoonviz.core.looks.SEA_OPTIONS):
        #: only the options changed from their defaults
        self.sea_look: dict[str, Any] = {}
        #: quays with a terminal drawn on them (lagoonviz.core.scenery): dicts of "start"
        #: and "end" (x, y; the water on the right-hand side), "deep" [m], "top" (None: as
        #: high as the land behind the edge)
        self.quays: list[dict] = []
        #: the part of the timeline that plays (start, end times); None: all of it
        self.play_range: tuple[float, float] | None = None
        #: the legend layout of films and saved images (lagoonviz.core.legend.LAYOUT):
        #: only the settings changed from it
        self.legend: dict[str, Any] = {}
        #: the captions of films and saved images (lagoonviz.core.captions); {}: none
        self.captions: dict[str, Any] = {}
        #: the shots of a film (lagoonviz.core.shots), in their order
        self.shots: list[dict[str, Any]] = []
        #: "results" or "setup" (see MODES); changed by the SetMode command
        self.mode: str = "results"
        #: whether each set-up item is shown in the other mode (it keeps its own
        #: check box in each mode): item id -> visible
        #: changes that belong together are being made (:meth:`together`), and who is told
        #: when they are done
        self.gathering = 0
        self.gathered: list[Callable[[], None]] = []
        self.other_visibility: dict[str, bool] = {}

    # ------------------------------------------------------------- observers
    def subscribe(self, callback: Observer) -> None:
        self._observers.append(callback)

    @contextmanager
    def together(self):
        """Several changes that belong together (a case and its items): who shows the scene
        may wait for the last one (:attr:`gathering`, :attr:`gathered`) rather than do all
        its work after each."""
        self.gathering += 1
        try:
            yield
        finally:
            self.gathering -= 1
            if not self.gathering:
                for callback in list(self.gathered):
                    callback()

    def unsubscribe(self, callback: Observer) -> None:
        self._observers.remove(callback)

    def _notify(self, event: str, item_id: str | None = None) -> None:
        for callback in list(self._observers):
            callback(event, item_id)

    # ------------------------------------------------------------- access
    def __iter__(self) -> Iterator[SceneItem]:
        return iter(self._items.values())

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, item_id: object) -> bool:
        return item_id in self._items

    def get(self, item_id: str) -> SceneItem:
        try:
            return self._items[item_id]
        except KeyError:
            raise KeyError(f"no scene item with id {item_id!r}") from None

    def ids(self) -> list[str]:
        return list(self._items)

    def index_of(self, item_id: str) -> int:
        return self.ids().index(item_id)

    # ------------------------------------------------------------- changes
    # These are called by commands. User code should go through Session, so that
    # every change is undoable and recorded.
    def new_id(self, kind: str) -> str:
        n = self._counters.get(kind, 0) + 1
        self._counters[kind] = n
        return f"{kind}-{n}"

    def release_id(self, item_id: str) -> None:
        """Give back the most recently issued id of a kind (undo of an add)."""
        kind, _, number = item_id.rpartition("-")
        if number.isdigit() and self._counters.get(kind) == int(number):
            self._counters[kind] = int(number) - 1

    def claim_id(self, item_id: str) -> None:
        """Mark an id as issued again (redo of an add)."""
        kind, _, number = item_id.rpartition("-")
        if number.isdigit():
            self._counters[kind] = max(self._counters.get(kind, 0), int(number))

    def insert(self, item: SceneItem, index: int | None = None) -> None:
        if item.id in self._items:
            raise ValueError(f"duplicate scene item id {item.id!r}")
        if item.kind not in KINDS:
            raise ValueError(f"unknown item kind {item.kind!r}")
        merged = default_properties(item.kind)
        merged.update(item.properties)
        item.properties = merged
        entries = list(self._items.items())
        if index is None or index >= len(entries):
            entries.append((item.id, item))
        else:
            entries.insert(index, (item.id, item))
        self._items = dict(entries)
        self._notify("added", item.id)

    def pop(self, item_id: str) -> tuple[SceneItem, int]:
        index = self.index_of(item_id)
        item = self._items.pop(item_id)
        self._notify("removed", item_id)
        return item, index

    def update(self, item_id: str, **changes: Any) -> None:
        """Change ``name``, ``visible`` or entries of ``properties`` of one item."""
        item = self.get(item_id)
        for key, value in changes.items():
            if key == "name":
                item.name = str(value)
            elif key == "visible":
                item.visible = bool(value)
            elif key == "properties":
                item.properties.update(value)
            else:
                raise KeyError(f"cannot update field {key!r}")
        self._notify("changed", item_id)

    def set_time(self, time: float) -> None:
        self.time = float(time)
        self._notify("time", None)

    @property
    def flat(self) -> bool:
        """True when items are drawn flat: the 2D view from the top."""
        return self.plan_view and self.plan_side == "top"

    def set_plan_view(self, on: bool, side: str | None = None) -> None:
        """2D or 3D, and the side 2D looks from (None keeps it); observers draw
        everything again ("view")."""
        side = self.plan_side if side is None else str(side)
        if side not in PLAN_SIDES:
            raise ValueError(f"unknown 2D side {side!r}")
        if bool(on) != self.plan_view or side != self.plan_side:
            self.plan_view = bool(on)
            self.plan_side = side
            self._notify("view", None)

    def data_changed(self) -> None:
        """Tell observers to show everything again: the data behind the items changed
        (a reloaded case). Sent as "reset", like loading a session, with item_id
        DATA_RESET: the items are the ones of before."""
        self._notify("reset", DATA_RESET)

    def set_camera_keys(self, keys: list[dict[str, Any]], path: bool | None = None) -> None:
        """The camera keyframes (and whether the views follow them); observers get
        "camera_keys"."""
        from lagoonviz.core.camera_path import CameraKey, sorted_keys

        ordered = sorted_keys([CameraKey.from_dict(k) for k in keys])
        self.camera_keys = [k.to_dict() for k in ordered]
        if path is not None:
            self.camera_path = bool(path)
        if self.camera_path:  # one or the other
            self.follow = None
        self._notify("camera_keys", None)

    def set_follow(
        self, follow: dict | None, view: dict[str, Any] | None = None, time: float = 0.0
    ) -> None:
        """The body the camera goes with, and the camera as it is at ``time``; None: with
        none. Observers get "follow"."""
        from lagoonviz.core.follow import checked

        found = checked(follow)
        if found is not None:
            found |= {"view": copy.deepcopy(dict(view or {})), "time": float(time)}
        self.follow = found
        self._notify("follow", None)

    def set_sun(self, sun: tuple[float, float] | None) -> None:
        """Where the sun is (azimuth, elevation in degrees), or None for the look's
        own; observers get "sun"."""
        if sun is not None:
            azimuth, elevation = (float(v) for v in sun)
            sun = (azimuth % 360.0, min(max(elevation, -90.0), 90.0))
        self.sun, self.clock = sun, None
        self._notify("sun", None)

    def set_clock(self, clock) -> None:
        """A :class:`lagoonviz.core.daytime.Clock` that says where the sun is, or None;
        observers get "sun"."""
        self.clock = clock
        self._notify("sun", None)

    def set_sky(self, sky: str | None) -> None:
        """The Sea look's sky (lagoonviz.core.looks.SKIES), or None for its own;
        observers get "sky"."""
        from lagoonviz.core.looks import SKIES

        if sky is not None and sky not in SKIES:
            raise ValueError(f"unknown sky {sky!r}: {', '.join(SKIES)}")
        self.sky = sky
        self._notify("sky", None)

    def set_sea_look(self, options: dict[str, Any]) -> None:
        """What the Sea look draws besides the results (lagoonviz.core.looks.SEA_OPTIONS);
        observers get "sea_look"."""
        self.sea_look = _chosen(options)
        self._notify("sea_look", None)

    def set_quays(self, quays: list[dict]) -> None:
        """The quays drawn in the Harbour and Sea looks; observers get "sea_look"."""
        self.quays = [_quay(q) for q in quays]
        self._notify("sea_look", None)

    def set_play_range(self, play_range: tuple[float, float] | None) -> None:
        """The part of the timeline that plays (start, end times), or None for all of
        it; observers get "play_range"."""
        if play_range is not None:
            start, end = sorted(float(v) for v in play_range)
            play_range = (start, end)
        self.play_range = play_range
        self._notify("play_range", None)

    def set_legend(self, settings: dict[str, Any]) -> None:
        """The legend layout (lagoonviz.core.legend): the settings that differ from
        its defaults; observers get "legend"."""
        from lagoonviz.core.legend import LAYOUT, layout

        full = layout(settings)
        self.legend = {k: v for k, v in full.items() if v != LAYOUT[k]}
        self._notify("legend", None)

    def set_captions(self, settings: dict[str, Any]) -> None:
        """The captions of films and saved images (lagoonviz.core.captions), {}: none;
        observers get "captions"."""
        from lagoonviz.core.captions import any_captions, captions

        full = captions(settings)
        self.captions = full if any_captions(full) else {}
        self._notify("captions", None)

    def set_shots(self, shots: list[dict[str, Any]]) -> None:
        """The shots of a film (lagoonviz.core.shots); observers get "shots"."""
        from lagoonviz.core.shots import shot

        self.shots = [shot(s) for s in shots]
        self._notify("shots", None)

    def inputs_changed(self, case_id: str) -> None:
        """A case's input files (ctrl.txt, control.txt) were edited: observers get
        "inputs" (the set-up is drawn again)."""
        self._notify("inputs", case_id)

    def georef_tried(self, case_id: str) -> None:
        """A georeference is being tried for a case (a rotation slider dragged):
        observers get "georef_tried" (a view event: the maps and north follow)."""
        self._notify("georef_tried", case_id)

    def highlight_changed(self, case_id: str) -> None:
        """Another command of the input files is selected: observers get "highlight"
        (a view event: the 3D view lights its signs)."""
        self._notify("highlight", case_id)

    def set_mode(self, mode: str, visible: dict[str, bool], other: dict[str, bool]) -> None:
        """Switch to a mode with the set-up items' visibility in it and in the other
        mode; observers get "mode" (everything is drawn again)."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}, got {mode!r}")
        self.mode = mode
        for item_id, shown in visible.items():
            if item_id in self._items:
                self._items[item_id].visible = bool(shown)
        self.other_visibility = {k: bool(v) for k, v in other.items() if k in self._items}
        self._notify("mode", None)

    # ------------------------------------------------------------- files
    def to_dict(self) -> dict[str, Any]:
        return {
            "lagoon_session": SESSION_FORMAT,
            "time": self.time,
            "camera": copy.deepcopy(self.camera),
            "plan_view": self.plan_view,
            "plan_side": self.plan_side,
            "camera_keys": copy.deepcopy(self.camera_keys),
            "camera_path": self.camera_path,
            "follow": copy.deepcopy(self.follow),
            "sun": list(self.sun) if self.sun is not None else None,
            "clock": self.clock.to_dict() if self.clock is not None else None,
            "sky": self.sky,
            "sea_look": copy.deepcopy(self.sea_look),
            "quays": copy.deepcopy(self.quays),
            "play_range": list(self.play_range) if self.play_range is not None else None,
            "legend": dict(self.legend),
            "captions": copy.deepcopy(self.captions),
            "shots": copy.deepcopy(self.shots),
            "mode": self.mode,
            "other_visibility": dict(self.other_visibility),
            "counters": dict(self._counters),
            "items": [item.to_dict() for item in self._items.values()],
        }

    def load_dict(self, data: dict[str, Any]) -> None:
        version = data.get("lagoon_session")
        if version != SESSION_FORMAT:
            raise ValueError(f"unsupported session format {version!r}")
        items = [SceneItem.from_dict(entry) for entry in data.get("items", [])]
        for item in items:
            if item.kind not in KINDS:
                raise ValueError(f"unknown item kind {item.kind!r}")
            merged = default_properties(item.kind)
            merged.update(item.properties)
            item.properties = merged
        self._items = {item.id: item for item in items}
        self._counters = {str(k): int(v) for k, v in data.get("counters", {}).items()}
        old_look: dict[str, Any] = {}
        for item in items:  # (two were settings of each free surface once)
            if item.properties.pop("sea_around", True) is False:
                old_look["ocean"] = False
            ripples = item.properties.pop("ripples", "medium")
            if ripples in OLD_RIPPLES:
                old_look["ripples"] = OLD_RIPPLES[ripples]
        self._read_view(data, old_look)
        mode = str(data.get("mode", "results"))
        self.mode = mode if mode in MODES else "results"
        other = data.get("other_visibility", {})
        self.other_visibility = (
            {str(k): bool(v) for k, v in other.items() if k in self._items}
            if isinstance(other, dict)
            else {}
        )
        self._notify("reset", None)

    def _read_view(self, data: dict[str, Any], old_look: dict[str, Any] | None = None) -> None:
        """What is not an item of a saved session: the time, the camera, the sun, ...; what
        another version wrote and this one cannot read is left out."""
        self.time = float(data.get("time", 0.0))
        camera = data.get("camera")
        self.camera = copy.deepcopy(camera) if isinstance(camera, dict) else None
        self.plan_view = bool(data.get("plan_view", False))
        side = str(data.get("plan_side", "top"))
        self.plan_side = side if side in PLAN_SIDES else "top"
        keys = data.get("camera_keys", [])
        self.camera_keys = [
            {"time": float(k["time"]), "state": dict(k["state"])}
            for k in keys
            if isinstance(k, dict) and "time" in k and isinstance(k.get("state"), dict)
        ]
        self.camera_path = bool(data.get("camera_path", False)) and bool(self.camera_keys)
        self.follow = None
        if isinstance(data.get("follow"), dict):
            from lagoonviz.core.follow import checked

            given = data["follow"]
            try:
                self.follow = checked(given)
            except (TypeError, ValueError):  # another version's
                self.follow = None
            if self.follow is not None and isinstance(given.get("view"), dict):
                self.follow |= {"view": dict(given["view"]), "time": float(given.get("time", 0.0))}
            else:
                self.follow = None
        sun = data.get("sun")
        self.sun = (float(sun[0]), float(sun[1])) if isinstance(sun, list | tuple) else None
        from lagoonviz.core.daytime import clock_from
        from lagoonviz.core.looks import SEA_OPTIONS, SKIES

        self.clock = clock_from(data.get("clock"))
        sky = data.get("sky")
        self.sky = sky if sky in SKIES else None
        look = data.get("sea_look") or {}
        look = {k: v for k, v in look.items() if k in SEA_OPTIONS or k == "looks"}
        self.sea_look = _chosen(look | (old_look or {}))
        self.quays = [_quay(q) for q in data.get("quays") or []]
        played = data.get("play_range")
        self.play_range = (
            (float(played[0]), float(played[1])) if isinstance(played, list | tuple) else None
        )
        self.shots = []
        for given in data.get("shots") or []:
            from lagoonviz.core.shots import shot

            try:
                self.shots.append(shot(given))
            except (KeyError, TypeError, ValueError):  # another version's
                continue
        self.captions = {}
        if isinstance(data.get("captions"), dict):
            from lagoonviz.core.captions import any_captions, captions

            try:
                full = captions(data["captions"])
                self.captions = full if any_captions(full) else {}
            except (TypeError, ValueError):  # another version's
                pass
        self.legend = {}
        legend = data.get("legend")
        if isinstance(legend, dict):
            from lagoonviz.core.legend import LAYOUT, layout

            try:
                full = layout({k: v for k, v in legend.items() if k in LAYOUT})
            except ValueError:
                full = dict(LAYOUT)
            self.legend = {k: v for k, v in full.items() if v != LAYOUT[k]}

    def view(self) -> dict[str, Any]:
        """All of the view but the items: the time, the camera, 2D or 3D, the sun, the looks'
        settings, captions, shots, ... (:data:`VIEW_KEYS`), as a saved session has it."""
        whole = self.to_dict()
        return {k: whole[k] for k in VIEW_KEYS}

    def put_view(self, view: dict[str, Any]) -> None:
        """Take a :meth:`view` over (a part of one: the rest stays); observers are told of
        each thing that changed."""
        before = self.view()
        self._read_view(before | {k: copy.deepcopy(v) for k, v in view.items() if k in VIEW_KEYS})
        now = self.view()
        changed = {k for k in VIEW_KEYS if now[k] != before[k]}
        # (2D or 3D first: it frames the view, the camera comes after)
        for event, keys in (
            ("view", ("plan_view", "plan_side")),
            ("sun", ("sun", "clock")),
            ("sky", ("sky",)),
            ("sea_look", ("sea_look", "quays")),
            ("play_range", ("play_range",)),
            ("legend", ("legend",)),
            ("captions", ("captions",)),
            ("shots", ("shots",)),
            ("time", ("time",)),
            ("camera", ("plan_view", "plan_side", "camera")),
            ("follow", ("follow",)),
            ("camera_keys", ("camera_keys", "camera_path")),
        ):
            # (the 3D view may have moved since it told its camera)
            if changed & set(keys) or (event == "camera" and "camera" in view):
                self._notify(event, None)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def load(self, path: str | Path) -> None:
        self.load_dict(json.loads(Path(path).read_text(encoding="utf-8")))
