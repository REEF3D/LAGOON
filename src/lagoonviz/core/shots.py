# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A film of several shots: each with its own camera, part of the run and speed.

A shot is a dict (``Scene.shots``, made with :meth:`Session.add_shot`):

- ``name``
- ``start``, ``end``: the part of the run it shows (times of the data)
- ``speed``: times the real speed
- ``view``: the camera at its start (a camera state of the 3D view)
- ``to``: the camera at its end; None: it stands still. In between it starts and stops
  gently, on a straight way
- ``follow``: the body the camera goes with (:mod:`lagoonviz.core.follow`): {"item": its id,
  "mount": "as set", "chase", "side" or "on board"}; None: with none
- ``fade``: seconds from black at its start and to black before the next one; 0: a cut
- ``captions``: its own title, line under it, note and numbers (lagoonviz.core.captions), in
  place of the film's; None: the film's. The film's logo stays unless it names another
- ``shows``: what is seen in it and in which colours (:func:`shown_now`): {"items": {item id:
  {"visible": ..., "variable": ..., ...}}, "look": the settings of the Sea and Harbour looks};
  None: as the 3D view has it. :class:`Shown` puts it on for a film, and takes it off again

:func:`plan` turns them into pictures: the time, the camera and the brightness of each.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

from lagoonviz.core.camera_path import CameraKey, camera_at


@dataclass(frozen=True)
class Picture:
    """A picture of the film: its time in the data, the camera, how bright (0 to 1)."""

    time: float
    camera: dict[str, Any]
    light: float
    shot: int


def shot(values: dict) -> dict:
    """A checked shot."""
    from lagoonviz.core.follow import checked

    known = ("name", "start", "end", "speed", "view", "to", "follow", "fade")
    known += ("captions", "shows")
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"a shot has no {', '.join(sorted(unknown))}; known: {', '.join(known)}")
    start, end = float(values["start"]), float(values["end"])
    if not (math.isfinite(start) and math.isfinite(end) and end > start):
        raise ValueError("a shot ends after it starts")
    speed = float(values.get("speed") or 1.0)
    if not speed > 0:
        raise ValueError("the speed of a shot must be above 0")
    if not values.get("view"):
        raise ValueError("a shot needs a camera")
    return {
        "name": str(values.get("name") or ""),
        "start": start,
        "end": end,
        "speed": speed,
        "view": copy.deepcopy(dict(values["view"])),
        "to": copy.deepcopy(dict(values["to"])) if values.get("to") else None,
        "follow": checked(values.get("follow")),
        "fade": min(max(float(values.get("fade") or 0.0), 0.0), 5.0),
        "captions": _own_captions(values.get("captions")),
        "shows": _shows(values.get("shows")),
    }


def _own_captions(given: dict | None) -> dict | None:
    """A shot's own captions, checked: only what is given of them."""
    if given is None:
        return None
    from lagoonviz.core.captions import captions

    full = captions(given)
    return {k: full[k] for k in full if k in given}


def captions_of(film: dict | None, one: dict | None) -> dict:
    """The captions of a shot: its own words and numbers in place of the ``film``'s; the
    film's logo, its place and the size of the letters unless the shot has its own."""
    from lagoonviz.core.captions import captions

    own = one.get("captions") if one else None
    if own is None:
        return dict(film or {})
    kept = {k: v for k, v in (film or {}).items() if k.startswith("logo") or k == "size"}
    return captions(kept | own)


# ======================================================================== what it shows
#: what of an item's properties a shot keeps: its colours, lines and arrows over it
SHOWN = (
    "variable", "solid_color", "colormap", "auto_range", "range_from", "vmin", "vmax",
    "range_percent", "opacity", "legend", "legend_title", "legend_format", "legend_ticks",
    "contour_by", "contour_levels", "colour_bands", "vectors_of", "vector_count",
    "vector_scale", "lic_of", "lic_strength", "lic_length", "lic_size", "lic_flowing",
    "trail_outputs", "displacement_from", "foam",
)  # fmt: skip


def _shows(given: dict | None) -> dict | None:
    if given is None:
        return None
    from lagoonviz.core.looks import sea_options

    unknown = set(given) - {"items", "look"}
    if unknown:
        raise ValueError(f"shows has no {', '.join(sorted(unknown))}; known: items, look")
    items = {str(i): dict(values) for i, values in (given.get("items") or {}).items()}
    for values in items.values():
        wrong = set(values) - {"visible", *SHOWN}
        if wrong:
            raise ValueError(f"a shot cannot set {', '.join(sorted(wrong))} of an item")
    look = given.get("look")
    if look is not None:
        look = copy.deepcopy(dict(look))
        sea_options(look)  # (what is wrong is said here)
    return {"items": items, "look": look}


def shown_now(session) -> dict:
    """What a shot shows to look as the session does now: which items are ticked, their
    colours, and the settings of the Sea and Harbour looks."""
    items = {}
    for item in session.scene:
        items[item.id] = {"visible": item.visible} | {
            k: copy.deepcopy(item.properties[k]) for k in SHOWN if k in item.properties
        }
    return {"items": items, "look": copy.deepcopy(session.scene.sea_look)}


class Shown:
    """Puts what a shot shows on a session's scene, for as long as the shot is filmed or
    played, and takes it off again: no undo steps, nothing that is saved. What someone
    changes meanwhile stays."""

    def __init__(self, session) -> None:
        self.session = session
        self.of: tuple | None = None  # what is put on now: (shows, captions)
        self._items: list[tuple] = []  # (item, key, as it was, as the shot has it)
        self._look: tuple | None = None
        self._said: tuple | None = None

    def put(self, one: dict | None, words: bool = False) -> bool:
        """Show a shot's colours, and with ``words`` its captions (None: the session as it
        is); whether anything changed."""
        said = one.get("captions") if one and words else None
        shows = one.get("shows") if one else None
        return self.put_on((shows, said) if shows is not None or said is not None else None)

    def put_on(self, wanted: tuple | None) -> bool:
        if wanted == self.of:
            return False
        self.take_off()
        self.of = wanted
        if wanted is None:
            return True
        (shows, said), scene = wanted, self.session.scene
        for item_id, values in (shows["items"] if shows else {}).items():
            if item_id not in scene:  # (removed since)
                continue
            item = scene.get(item_id)
            now = {"visible": item.visible} | item.properties
            new = {k: v for k, v in values.items() if k in now and now[k] != v}
            self._items += [(item_id, k, now[k], v) for k, v in new.items()]
            _update(scene, item_id, new)
        if shows and shows["look"] is not None and shows["look"] != scene.sea_look:
            before = copy.deepcopy(scene.sea_look)
            scene.set_sea_look(copy.deepcopy(shows["look"]))
            self._look = (before, copy.deepcopy(scene.sea_look))
        if said is not None:
            before = copy.deepcopy(scene.captions)
            scene.set_captions(captions_of(before, {"captions": said}))
            self._said = (before, copy.deepcopy(scene.captions))
        return True

    def take_off(self) -> None:
        scene, items, look, said = self.session.scene, self._items, self._look, self._said
        self.of, self._items, self._look, self._said = None, [], None, None
        back: dict[str, dict] = {}
        for item_id, key, before, shown in items:
            if item_id in scene:
                item = scene.get(item_id)
                now = item.visible if key == "visible" else item.properties.get(key)
                if now == shown:
                    back.setdefault(item_id, {})[key] = before
        for item_id, values in back.items():
            _update(scene, item_id, values)
        if look is not None and scene.sea_look == look[1]:
            scene.set_sea_look(look[0])
        if said is not None and scene.captions == said[1]:
            scene.set_captions(said[0])


def _update(scene, item_id: str, values: dict) -> None:
    if not values:
        return
    changes = {"properties": {k: v for k, v in values.items() if k != "visible"}}
    if "visible" in values:
        changes["visible"] = values["visible"]
    scene.update(item_id, **changes)


def seconds(one: dict) -> float:
    """How long a shot is in the film."""
    return (one["end"] - one["start"]) / one["speed"]


def camera_of(one: dict, time: float, follower=None) -> dict[str, Any]:
    """The camera of a shot at a time of the data. ``follower``: gives the body
    (:class:`~lagoonviz.core.follow.Follower`) for what the shot follows, None if it is
    gone: then the camera is as without."""
    follow = one.get("follow")
    body = follower(follow) if follow and follower is not None else None
    if body is not None:
        from lagoonviz.core.follow import camera

        view = one["view"]
        if follow["mount"] == "as set" and one["to"] is not None:
            # both views beside the body where it is then: the way between them goes along
            # (the end's as it is seen from the body's place at the start)
            end = camera(body, "as set", one["start"], one["to"], one["end"])
            view = camera_of(one | {"to": end, "follow": None}, time)
        return camera(body, follow["mount"], time, view, one["start"])
    if one["to"] is None:
        return copy.deepcopy(one["view"])
    keys = [CameraKey(one["start"], one["view"]), CameraKey(one["end"], one["to"])]
    return camera_at(keys, time)


def plan(shots: list[dict], fps: float, follower=None) -> list[Picture]:
    """The pictures of the film, shot after shot (``follower``: as for :func:`camera_of`)."""
    out = []
    for number, one in enumerate(shots):
        long = seconds(one)
        count = max(int(math.floor(long * fps + 1e-6)), 1)
        for k in range(count):
            at = k / fps
            light = 1.0
            if one["fade"] > 0:
                fade = min(one["fade"], 0.5 * long)
                light = min((at + 0.5 / fps) / fade, (long - at - 0.5 / fps) / fade, 1.0)
            time = min(one["start"] + at * one["speed"], one["end"])
            out.append(Picture(time, camera_of(one, time, follower), max(light, 0.0), number))
    return out
