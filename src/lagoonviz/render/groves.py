# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Woods of the Sea and Harbour looks: many thousand single trees, of which each picture has
those the camera sees, near ones with limbs and leaves, the farther the simpler
(:mod:`lagoonviz.core.trees`). Which are drawn how is chosen again when the camera has moved
or turned by more than a little (:meth:`Grove.look`)."""

from __future__ import annotations

from itertools import product

import numpy as np

from lagoonviz.core import trees
from lagoonviz.core.scenery import standing

#: each level's reach [m], and at most so many trees of one shape in it
REACH = (75.0, 230.0, np.inf)
MOST = (9, 90, 9000)
#: all trees stand to this distance [m], fewer farther off
ALL_TO = 1100.0
#: trees round the camera also where it does not look: their shadows show [m]
ROUND = 110.0
#: choose again when the camera has moved by this share of its distance to the nearest tree,
#: or turned by so much [rad]
MOVED, TURNED = 0.08, 0.07


class Grove:
    """Trees (n, 5: x, y, z, height, turn) of kinds ``what`` (n; :data:`trees.KINDS`)."""

    def __init__(self, planted: np.ndarray, what: np.ndarray, meshes_of) -> None:
        """``meshes_of(solids, count)`` makes instanced meshes."""
        import pygfx as gfx

        self.group = gfx.Group()
        self.places = np.asarray(planted[:, :3], float)
        self.frames = standing(planted).transpose(0, 2, 1)
        shares = np.modf(np.abs(planted[:, 4]) * 137.31)[0], np.modf(planted[:, 4] * 71.7)[0]
        self.shape = np.asarray(what) * trees.SHAPES + (
            np.modf(shares[0] * 7.13)[0] * trees.SHAPES
        ).astype(int)
        self.chance = shares[0].astype(np.float32)  # which stay when there are fewer
        self.stretch = 0.85 + 0.3 * np.abs(shares[1])  # no line where the next level begins
        self._parts: dict = {}
        for shape, level in product(np.unique(self.shape), range(len(trees.LEVELS))):
            most = min(int((self.shape == shape).sum()), MOST[level])
            kind, own = divmod(int(shape), trees.SHAPES)
            solids = trees.tree(trees.KINDS[kind], own, trees.LEVELS[level])
            meshes = meshes_of(solids, most)
            for mesh in meshes:
                mesh.cast_shadow = level < 2  # (far off the light map has the land's)
                self.group.add(mesh)
            self._parts[int(shape), level] = meshes
        self._seen_from = None
        self.look(None, None, 1.0)

    def look(self, eye, way, half: float) -> None:
        """The camera at ``eye`` looks along ``way``, ``half`` its angle to the side [rad]."""
        if not len(self.places):
            return
        if eye is None:  # no camera yet: from the middle
            eye, way = self.places.mean(0) + (0, 0, 50.0), np.array([1.0, 0, 0])
            half = np.pi
        eye, way = np.asarray(eye, float), np.asarray(way, float)
        if self._seen_from is not None:
            before, then, wide, nearest = self._seen_from
            turned = float(np.arccos(np.clip(np.dot(way, then), -1, 1)))
            moved = float(np.linalg.norm(eye - before))
            if moved < max(MOVED * nearest, 0.5) and turned < TURNED and abs(half - wide) < 0.03:
                return
        off = self.places - eye
        away = np.linalg.norm(off, axis=1)
        self._seen_from = (eye, way, half, float(away.min()))
        chosen = self.choose(off, away, way, half)
        for (shape, level), meshes in self._parts.items():
            some = np.flatnonzero((chosen == level) & (self.shape == shape))
            for mesh in meshes:
                buffer = mesh.instance_buffer
                matrix = buffer.data["matrix"]
                n = min(len(some), len(matrix))
                matrix[:n] = self.frames[some[:n]]
                matrix[n:] = 0.0  # (the shadow map draws them all)
                matrix[n:, 3, 3] = 1.0
                buffer.draw_range = 0, max(n, 1)
                buffer.update_full()
                mesh.visible = n > 0

    def choose(self, off, away, way, half: float) -> np.ndarray:
        """The level each tree is drawn in, -1 for none."""
        level = np.full(len(away), -1)
        flat = np.hypot(way[0], way[1])
        seen = away < ROUND
        if flat < 0.5 or half > 1.5:  # from above: all round
            seen |= True
        else:
            side = np.hypot(off[:, 0], off[:, 1])
            along = (off[:, 0] * way[0] + off[:, 1] * way[1]) / flat
            # (looking down or up, the picture's corners reach farther round)
            open_ = np.cos(min(half / flat + 1.5 * TURNED, np.pi))
            seen |= along > open_ * side - 20.0
        seen &= self.chance < (ALL_TO / np.maximum(away, ALL_TO)) ** 1.2
        order = np.flatnonzero(seen)
        order = order[np.argsort(away[order], kind="stable")]
        reach = away * self.stretch
        for shape in np.unique(self.shape):
            own = order[self.shape[order] == shape]
            for k in range(len(trees.LEVELS)):
                near = own[reach[own] < REACH[k]][: MOST[k]]
                level[near] = k
                own = own[level[own] < 0]
        return level
