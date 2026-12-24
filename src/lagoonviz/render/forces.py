# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The forces on floating bodies as arrows in the 3D view (:mod:`lagoonviz.core.force_arrows`):
over the body, from its middle, with the number at the tip."""

from __future__ import annotations

import numpy as np

from lagoonviz.core.force_arrows import LONGEST

COLOUR = "#f2902c"


class ForceArrows:
    """The arrows of a view; :meth:`update` before a draw."""

    def __init__(self) -> None:
        import pygfx as gfx

        self.group = gfx.Group()
        self.wanted: list = []
        self._pieces: dict = {}  # item -> (its triangles, the points of each piece)
        self._made: tuple | None = None

    def _sizes(self, displays):
        """(low, high) of each piece of the bodies as they are now."""
        from lagoonviz.core.scenery import pieces_of

        for d in displays:
            kept = self._pieces.get(d.item_id)
            if kept is None or not (kept[0] is d.triangles or np.array_equal(kept[0], d.triangles)):
                t = np.asarray(d.triangles)
                parts = pieces_of(np.asarray(d.positions, float), t)
                kept = (d.triangles, [np.unique(t[own]) for own in parts])
                self._pieces[d.item_id] = kept
            for index in kept[1]:
                p = d.positions[index]
                yield p.min(0), p.max(0)

    def update(self, displays, tops) -> None:
        """Draw the wanted arrows over these bodies; ``tops``: (place, height) of ships
        drawn in place of some of them."""
        import pygfx as gfx

        key = (tuple(self.wanted), tuple(id(d) for d in displays), len(tops))
        if self._made == key:
            return
        self._made = key
        self.group.clear()
        if not self.wanted:
            return
        boxes = list(self._sizes(displays))
        for arrow in self.wanted:
            at = np.asarray(arrow.at, float)
            own = [(a, b) for a, b in boxes if (at[:2] >= a[:2]).all() and (at[:2] <= b[:2]).all()]
            if not own:
                continue
            low, high = np.min([a for a, _ in own], 0), np.max([b for _, b in own], 0)
            size = float(np.hypot(*(high - low)[:2]))
            top = float(high[2])
            for place, height in tops:
                if np.hypot(*(np.asarray(place)[:2] - at[:2])) < 0.2 * size:
                    top = max(top, height)
            long = LONGEST * size * max(arrow.share, 0.02)
            points, faces, normals = arrow_mesh(long, 0.011 * size)
            c, s = arrow.direction
            turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            start = np.array([at[0], at[1], top + 0.045 * size])
            mesh = gfx.Mesh(
                gfx.Geometry(
                    positions=(points @ turn.T + start).astype(np.float32),
                    indices=faces.astype(np.uint32),
                    normals=(normals @ turn.T).astype(np.float32),
                ),
                gfx.MeshPhongMaterial(color=COLOUR, emissive="#5a3208", shininess=5),
            )
            self.group.add(mesh)
            from lagoonviz.render.scene3d import _label

            tip = start + (*(np.array([c, s]) * long), 0.022 * size)
            label = _label(arrow.text, tip, "#ffffff")
            if label is not None:
                self.group.add(label)


def arrow_mesh(long: float, radius: float, sides: int = 20):
    """(points, triangles, normals) of an arrow along x: a shaft and a pointed head."""
    head = min(6.0 * radius, 0.8 * long)
    wide = 2.6 * radius * min(head / (6.0 * radius) + 0.3, 1.0)
    profile = [(0.0, 0.0), (0.0, radius), (long - head, radius), (long - head, wide), (long, 0.0)]
    a = np.linspace(0, 2 * np.pi, sides + 1)
    points, faces, normals = [], [], []
    for (x0, r0), (x1, r1) in zip(profile, profile[1:], strict=False):
        slope = np.array([r0 - r1, x1 - x0]) / max(np.hypot(r0 - r1, x1 - x0), 1e-12)
        first = sum(len(p) for p in points)
        ring = [
            np.stack([np.full_like(a, x), r * np.cos(a), r * np.sin(a)], 1)
            for x, r in ((x0, r0), (x1, r1))
        ]
        n = np.stack([np.full_like(a, slope[0]), slope[1] * np.cos(a), slope[1] * np.sin(a)], 1)
        points += ring
        normals += [n, n]
        i = first + np.arange(sides)
        j = i + sides + 1
        faces += [np.stack([i, i + 1, j + 1], 1), np.stack([i, j + 1, j], 1)]
    return np.concatenate(points), np.concatenate(faces), np.concatenate(normals)
