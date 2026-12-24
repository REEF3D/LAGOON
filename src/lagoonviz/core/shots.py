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
    }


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
