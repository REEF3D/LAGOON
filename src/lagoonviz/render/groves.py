# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Woods of the Sea and Harbour looks: many thousand single trees, of which each picture has
those the camera sees, near ones with limbs and leaves, the farther the simpler
(:mod:`lagoonviz.core.trees`).

Which trees are drawn is chosen again when the camera has moved or turned by more than a
little (:meth:`Grove.look`). How much of each version of a tree is there follows from the
camera's place alone, for every picture anew (:meth:`Grove.reaches`, the shader in
:mod:`lagoonviz.render.solids`): the versions fade into each other, leaf by leaf, and a film
is the same every time. :func:`gusts` moves them with the run's time.
"""

from __future__ import annotations

import math

import numpy as np

from lagoonviz.core import trees
from lagoonviz.core.scenery import standing
from lagoonviz.core.weather import WIND

#: to where each version is drawn [m]; nearer where so many trees of a shape are nearer
REACH = (75.0, 230.0)
MOST = (9, 150)
#: one version comes in between these shares of its reach, the one before goes after them
FADE = (0.70, 0.85)
#: at most so many small ones of a shape, and so many plain ones that throw shadows
MOST_SMALL, MOST_SHADOWS = 9000, 60
#: all trees stand to this distance [m], fewer farther off
ALL_TO = 1100.0
#: trees round the camera also where it does not look: their shadows show [m]
ROUND = 110.0
#: choose again when the camera has moved by this share of its distance to the nearest tree,
#: or turned by so much [rad]
MOVED, TURNED = 0.08, 0.07
#: a tree is seen as if up to this much nearer or farther, so no line shows in a wood
STRETCH = 0.15

#: how fast [rad/s]: gusts that cross the wood, trunks, limbs, leaves
BEATS = (0.42, 1.9, 3.1, 7.3)
#: from picture to picture they go on by at most so much of it [s]
STEP_MOST = 0.04


def gusts(time: float) -> tuple[float, float, float, float]:
    """Where the trees are in their movements at a ``time`` of the run [s]."""
    return tuple(math.fmod(beat * time, 2 * math.pi) for beat in BEATS)


def wind_time(time: float, interval: float | None) -> float:
    """The trees' own time at a ``time`` of the run [s], with pictures ``interval`` apart: in
    films that run fast they move slower instead of flickering, by a fixed factor, so that a
    time has one picture (as :func:`lagoonviz.render.water.ripple_time`)."""
    if interval is None or not interval > STEP_MOST:
        return float(time)
    return float(time) * STEP_MOST / float(interval)


def chances(places: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two numbers of 0 to 1 for each place, its own: as the shader has them (tree_chances)."""
    i, j = np.floor(np.float32(places[:, :2]) * 4.0).astype(np.int32).astype(np.uint32).T
    with np.errstate(over="ignore"):
        h = (i * np.uint32(374761393)) ^ (j * np.uint32(668265263))
        h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
        h = h ^ (h >> np.uint32(16))
    return (h & np.uint32(0xFFFF)) / 65536.0, (h >> np.uint32(16)) / 65536.0


class Grove:
    """Trees (n, 5: x, y, z, height, turn) of kinds ``what`` (n; :data:`trees.KINDS`)."""

    def __init__(self, planted: np.ndarray, what: np.ndarray, meshes_of) -> None:
        """``meshes_of(solids, count, materials)`` makes instanced meshes."""
        import pygfx as gfx

        self.group = gfx.Group()
        self.places = np.asarray(planted[:, :3], float)
        self.frames = standing(planted).transpose(0, 2, 1)
        share = np.modf(np.modf(np.abs(planted[:, 4]) * 137.31)[0] * 7.13)[0]
        self.shape = np.asarray(what) * trees.SHAPES + (share * trees.SHAPES).astype(int)
        self.chance, other = chances(self.places)  # (which stay when there are fewer)
        self.stretch = 1.0 + STRETCH * (2.0 * other - 1.0)
        #: (shape, version, throws shadows) -> its meshes
        self._parts: dict = {}
        # by version, of those that keep their leaves and of those that lose them
        self._materials: list[tuple[dict, dict]] = [({}, {}) for _ in trees.LEVELS]
        for shape in np.unique(self.shape):
            there = int((self.shape == shape).sum())
            kind, own = divmod(int(shape), trees.SHAPES)
            bare = trees.KINDS[kind] in trees.LEAF_TREES
            # (some more than there are at once: they are chosen before the camera is there)
            for level, shadows, most in (
                (0, False, 2 * MOST[0]),
                (1, True, MOST_SHADOWS),
                (1, False, int(1.5 * MOST[1])),
                (2, False, MOST_SMALL),
            ):
                solids = trees.tree(trees.KINDS[kind], own, trees.LEVELS[level])
                meshes = meshes_of(solids, min(there, most), self._materials[level][bare])
                for mesh in meshes:
                    # (the plain ones do for the full too; far off the light map has the land's)
                    mesh.cast_shadow = shadows
                    self.group.add(mesh)
                self._parts[int(shape), level, shadows] = meshes
        self._seen_from = None
        self._close = np.arange(len(self.places))
        self.look(None, None, 1.0)

    # ------------------------------------------------------------- how much of each
    def reaches(self, eye) -> tuple[float, float]:
        """To where [m] the full and the plain trees go with the camera at ``eye``. It changes
        no faster than the camera moves, so nothing jumps."""
        near = self._close
        away = np.linalg.norm(self.places[near] - eye, axis=1) * self.stretch[near]
        out = list(REACH)
        for shape in np.unique(self.shape[near]):
            own = away[self.shape[near] == shape]
            for k, most in enumerate(MOST):
                if len(own) > most:
                    out[k] = min(out[k], float(np.partition(own, most)[most]))
        # (each has room to fade in the next)
        return min(out[0], 0.6 * out[1]), out[1]

    def _fade(self, eye) -> None:
        full, plain = self.reaches(eye)
        a, b = FADE
        never = (-2.0, -1.0)
        bands = (
            (*never, b * full, full),
            (a * full, b * full, b * plain, plain),
            (a * plain, b * plain, 1e8, 2e8),
        )
        for level, band in enumerate(bands):
            for material in self._of(level):
                # (the leaves of the small ones are too large to go one by one)
                material.set(grove_eye=(*eye, 2.0 if level < 2 else 1.0), grove_reach=band)
                material.set(grove_all=(ALL_TO, STRETCH))

    def _of(self, level: int) -> list:
        return [m for materials in self._materials[level] for m in materials.values()]

    def blow(self, time: float, strength: float) -> None:
        """The wind at a ``time`` (:func:`wind_time`), so strong (0: none)."""
        beats = gusts(time)
        for level, both in enumerate(self._materials):
            for bare, materials in enumerate(both):
                for material in materials.values():
                    # (the small ones have no twigs of their own: 2)
                    leaf = bare * (2.0 if level == 2 else 1.0)
                    material.set(wind=(*WIND, strength, leaf), wind_beats=beats)

    # ------------------------------------------------------------- which
    def look(self, eye, way, half: float) -> None:
        """The camera at ``eye`` looks along ``way``, ``half`` its angle to the side [rad]."""
        if not len(self.places):
            return
        if eye is None:  # no camera yet: from the middle
            eye, way = self.places.mean(0) + (0, 0, 50.0), np.array([1.0, 0, 0])
            half = np.pi
        eye, way = np.asarray(eye, float), np.asarray(way, float)
        if not self._still_right(eye, way, half):
            off = self.places - eye
            away = np.linalg.norm(off, axis=1)
            nearest = float(away.min())
            self._seen_from = (eye, way, half, nearest)
            ahead = max(MOVED * nearest, 0.5)
            self._close = np.flatnonzero(away * self.stretch < REACH[1] + 2.5 * ahead)
            self._stand(self.choose(eye, off, away, way, half, ahead), away)
        self._fade(eye)

    def _still_right(self, eye, way, half: float) -> bool:
        if self._seen_from is None:
            return False
        before, then, wide, nearest = self._seen_from
        turned = float(np.arccos(np.clip(np.dot(way, then), -1, 1)))
        moved = float(np.linalg.norm(eye - before))
        return moved < max(MOVED * nearest, 0.5) and turned < TURNED and abs(half - wide) < 0.03

    def choose(self, eye, off, away, way, half: float, ahead: float = 0.0) -> np.ndarray:
        """(versions, trees): which are drawn as what, some as two that fade into each other;
        right also while the camera goes ``ahead`` [m]."""
        flat = np.hypot(way[0], way[1])
        seen = away < ROUND
        if flat < 0.5 or half > 1.5:  # from above: all round
            seen |= True
        else:
            side = np.hypot(off[:, 0], off[:, 1])
            along = (off[:, 0] * way[0] + off[:, 1] * way[1]) / flat
            # (looking down or up, the picture's corners reach farther round)
            open_ = np.cos(min(half / flat + 1.5 * TURNED, np.pi))
            seen |= along > open_ * side - 20.0 - ahead
        nearer = np.maximum(away - ahead, ALL_TO)
        seen &= self.chance < (ALL_TO / nearer) ** 1.2
        full, plain = self.reaches(eye)
        d, more = away * self.stretch, 2.5 * ahead
        return np.stack(
            [
                seen & (d < full + more),
                seen & (d < plain + more),  # (the nearest for their shadows only)
                seen & (d > FADE[0] * plain - more),
            ]
        )

    def _stand(self, drawn: np.ndarray, away: np.ndarray) -> None:
        order = np.argsort(away, kind="stable")
        some: dict = {}
        for (shape, level, _), meshes in self._parts.items():
            if (shape, level) not in some:
                own = order[drawn[level][order]]
                some[shape, level] = own[self.shape[own] == shape]
            room = len(meshes[0].instance_buffer.data["matrix"]) if meshes else 0
            here, some[shape, level] = some[shape, level][:room], some[shape, level][room:]
            for mesh in meshes:
                buffer, n = mesh.instance_buffer, len(here)
                matrix = buffer.data["matrix"]
                matrix[:n] = self.frames[here]
                matrix[n:] = 0.0  # (the shadow map draws them all)
                matrix[n:, 3, 3] = 1.0
                buffer.draw_range = 0, max(n, 1)
                buffer.update_full()
                mesh.visible = n > 0
