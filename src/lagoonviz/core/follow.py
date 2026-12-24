# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Cameras that go with a body: a floating body of a run or one moved by a file.

:class:`Follower` says where a body is at any time: its own frame (origin amidships, x ahead,
z up) and how long it is. :func:`camera` puts a camera to it, in one of the :data:`MOUNTS`:

* ``as set``: the view as it was set, going along without turning;
* ``chase``: behind and above it, turning with it;
* ``side``: abreast of it, on the side the view was on;
* ``on board``: over its stern, looking ahead, pitching and rolling with it by a half.

They follow softly, as a camera held by hand would: over a time that goes with the body's
length (sqrt(L / g): 0.6 s for a kayak, 5 s for a ship). NumPy only.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from lagoonviz.core.scenery import pieces_of, rigid

G = 9.81
MOUNTS = ("as set", "chase", "side", "on board")
#: the kinds of items a camera can go with
KINDS = ("moving", "body")
#: how softly the camera takes over the body's (place, height, heading), in sqrt(L / g)
SOFT = (0.35, 0.8, 1.3)
#: in lengths of the body: how far behind, how high, and how far ahead it looks
CHASE = (1.7, 0.75, 0.5)
SIDE = (1.9, 0.45, 0.0)
ON_BOARD = (0.42, 0.34, 2.0)
#: shorter than so many times its width a body has no bow: it heads where it goes
SLENDER = 1.3


class Follower:
    """Where a body item of a session is at any time (:meth:`pose`)."""

    def __init__(self, session, item_id: str, part: int = 0) -> None:
        item = session.scene.get(item_id)
        if item.kind not in KINDS:
            raise ValueError(f"{item.name} is not a body a camera can go with")
        self.data, self.item = session.data, item_id
        self.dataset = session.data.dataset(item_id)
        if self.dataset is None:
            raise ValueError(f"{item.name} has no data")
        self.moved_by_file = hasattr(self.dataset, "pose")
        self._poses: dict[int, np.ndarray] = {}
        if self.moved_by_file:
            points = self.dataset.points
            self.length = float(np.ptp(points[:, :2], axis=0).max())
            return
        self.times = session.data.dataset_times(self.dataset)
        first = self._points(0)
        pieces = pieces_of(first, self.dataset_triangles)
        if not pieces:
            raise ValueError(f"{item.name} has no surface")
        pieces.sort(key=lambda t: -float(np.ptp(self._corners(first, t)[:, :2], axis=0).prod()))
        piece = np.unique(self.dataset_triangles[pieces[min(part, len(pieces) - 1)]])
        self._some = piece[np.unique(np.linspace(0, len(piece) - 1, 200).astype(int))]
        self.length, self._rest = self._frame(first[piece], first[self._some])

    def signature(self) -> tuple:
        """What this was made for: a changed item needs another one."""
        return (id(self.dataset), len(self.dataset))

    # ------------------------------------------------------------- a run's body
    def _corners(self, points, triangles):
        return points[self.dataset_triangles[triangles].ravel()]

    def _points(self, index: int) -> np.ndarray:
        mesh = self.dataset.read(index, [])
        self.dataset_triangles = np.asarray(mesh.triangles)
        return np.asarray(mesh.points, np.float64)

    def _frame(self, points, some) -> tuple[float, np.ndarray]:
        """(its length, some of its points in its own frame): x along its longer axis, the
        way it goes over the run."""
        middle = 0.5 * (points.min(axis=0) + points.max(axis=0))
        last = self._points(len(self.dataset) - 1)
        goes = np.zeros(2)
        if last.shape[0] > self._some.max():
            goes = (last[self._some] - some).mean(axis=0)[:2]
        flat = points[:, :2] - middle[:2]
        _, axes = np.linalg.eigh(flat.T @ flat)
        ahead = axes[:, 1]
        spans = [float(np.ptp(flat @ axes[:, k])) for k in (1, 0)]
        far = float(np.linalg.norm(goes))
        if spans[0] < SLENDER * spans[1]:
            ahead = goes / far if far > 0.2 * spans[0] else np.array([1.0, 0.0])
        elif goes @ ahead < 0 or (far <= 0.2 * spans[0] and ahead[0] < 0):
            ahead = -ahead
        turn = np.array([[ahead[0], ahead[1], 0], [-ahead[1], ahead[0], 0], [0, 0, 1.0]])
        return max(spans), (some - middle) @ turn.T

    def _at_output(self, index: int) -> np.ndarray:
        if index not in self._poses:
            points = self._points(index)
            if len(points) <= self._some.max():
                raise ValueError("the body's surface changes from output to output")
            if len(self._poses) > 4096:
                self._poses.clear()
            self._poses[index] = rigid(self._rest, points[self._some])
        return self._poses[index]

    # ------------------------------------------------------------- at any time
    def pose(self, time: float) -> np.ndarray:
        """(4, 4) from the body's frame to the picture's space at a time."""
        if self.moved_by_file:
            out = self.dataset.pose(time)
        else:
            k = int(np.clip(np.searchsorted(self.times, time) - 1, 0, max(len(self.times) - 2, 0)))
            out = self._at_output(k)
            if len(self.times) > 1 and time > self.times[k]:
                after = self._at_output(k + 1)
                s = min((time - self.times[k]) / (self.times[k + 1] - self.times[k]), 1.0)
                out = mean_pose([out, after], [1 - s, s])
        out = np.array(out)  # (its height as drawn: exaggerated)
        out[2, 3] = float(self.data.placed(self.item, out[None, :3, 3])[0, 2])
        return out

    def soft(self, time: float, over: float) -> np.ndarray:
        """The mean pose round a time, over so many sqrt(L / g) (the deviation of a Gauss
        bell)."""
        width = over * math.sqrt(self.length / G)
        steps = np.linspace(-2, 2, 13)
        poses = [self.pose(time + s * width) for s in steps]
        return mean_pose(poses, np.exp(-0.5 * steps**2))


def mean_pose(poses, weights) -> np.ndarray:
    """The mean of some poses (4, 4)."""
    weights = np.asarray(weights, float) / np.sum(weights)
    out = np.einsum("i,ijk->jk", weights, np.asarray(poses, float))
    u, _, vt = np.linalg.svd(out[:3, :3])
    out[:3, :3] = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    return out


# ======================================================================== the camera
def checked(values: dict | None) -> dict[str, Any] | None:
    """What a camera follows: {"item", "mount", "part"}, checked; None for nothing."""
    if not values or not values.get("item"):
        return None
    unknown = set(values) - {"item", "mount", "part", "view", "time"}
    if unknown:
        raise ValueError(f"following a body takes no {', '.join(sorted(unknown))}")
    mount = str(values.get("mount") or "chase")
    if mount not in MOUNTS:
        raise ValueError(f"no camera {mount!r}; known: {', '.join(MOUNTS)}")
    return {"item": str(values["item"]), "mount": mount, "part": int(values.get("part") or 0)}


def looking(position, at, up=(0.0, 0.0, 1.0)) -> list[float]:
    """The rotation (x, y, z, w) of a camera at ``position`` that looks to ``at``."""
    back = np.asarray(position, float) - np.asarray(at, float)
    back /= max(np.linalg.norm(back), 1e-12)
    right = np.cross(up, back)
    right /= max(np.linalg.norm(right), 1e-12)
    m = np.stack([right, np.cross(back, right), back], 1)
    # Shepperd: the largest of the four first
    k = int(np.argmax([m[0, 0], m[1, 1], m[2, 2], np.trace(m)]))
    if k == 3:
        q = [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], 1 + np.trace(m)]
    else:
        i, j, n = k, (k + 1) % 3, (k + 2) % 3
        q = [0.0] * 4
        q[i] = 1 + m[i, i] - m[j, j] - m[n, n]
        q[j], q[n] = m[j, i] + m[i, j], m[n, i] + m[i, n]
        q[3] = m[n, j] - m[j, n]
    return (np.array(q) / np.linalg.norm(q)).tolist()


def _level(pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where a pose heads on the level, and to its port side."""
    ahead = np.array([pose[0, 0], pose[1, 0], 0.0])
    if np.linalg.norm(ahead) < 1e-6:
        ahead = np.array([1.0, 0.0, 0.0])
    ahead /= np.linalg.norm(ahead)
    return ahead, np.array([-ahead[1], ahead[0], 0.0])


def camera(follower, mount: str, time: float, view: dict[str, Any], since: float) -> dict:
    """The camera state at a time: ``view`` is the camera as it was set at the time
    ``since``; its angle of view is kept."""
    out = copy.deepcopy(view)
    where, high, heading = SOFT
    if mount == "as set":
        way = follower.soft(time, where)[:3, 3] - follower.soft(since, where)[:3, 3]
        way[2] = follower.soft(time, high)[2, 3] - follower.soft(since, high)[2, 3]
        out["position"] = (np.asarray(view["position"], float) + way).tolist()
        return out
    size = follower.length
    at = follower.soft(time, where)[:3, 3]
    if mount == "on board":
        pose = follower.pose(time)
        steady = follower.soft(time, heading)
        half = mean_pose([pose, _upright(pose, steady)], [0.5, 0.5])
        behind, over, far = (size * k for k in ON_BOARD)
        position = pose[:3, 3] + half[:3, :3] @ (-behind, 0.0, over)
        target = position + half[:3, :3] @ (far, 0.0, -0.22 * far)
        up = half[:3, 2]
    else:
        ahead, port = _level(follower.soft(time, heading))
        at[2] = follower.soft(time, high)[2, 3]
        up = (0.0, 0.0, 1.0)
        if mount == "chase":
            behind, over, far = (size * k for k in CHASE)
            position = at - behind * ahead + (0.0, 0.0, over)
            target = at + far * ahead
        elif mount == "side":
            away, over, far = (size * k for k in SIDE)
            _, left = _level(follower.soft(since, heading))
            to_view = np.asarray(view["position"], float) - follower.pose(since)[:3, 3]
            side = 1.0 if to_view @ left >= 0 else -1.0
            position = at + side * away * port + far * ahead + (0.0, 0.0, over)
            target = at
        else:
            raise ValueError(f"no camera {mount!r}; known: {', '.join(MOUNTS)}")
    out["position"] = np.asarray(position, float).tolist()
    out["rotation"] = looking(position, target, up)
    if "zoom" in out:
        out["zoom"] = 1.0
    if float(out.get("fov", 50.0) or 0.0) <= 1.0:
        out["fov"] = 50.0  # (from a parallel view: with perspective)
    distance = float(np.linalg.norm(np.asarray(target) - np.asarray(position)))
    for name in ("width", "height", "depth"):  # what the clip planes are made from
        if name in out:
            out[name] = distance
    return out


def _upright(pose: np.ndarray, steady: np.ndarray) -> np.ndarray:
    ahead, port = _level(steady)
    out = np.array(pose)
    out[:3, 0], out[:3, 1], out[:3, 2] = ahead, port, (0.0, 0.0, 1.0)
    return out
