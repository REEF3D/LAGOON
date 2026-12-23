# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The diorama's stand."""

from __future__ import annotations

import numpy as np
import pygfx as gfx

from lagoonviz.render.scene_parts.common import (
    DIORAMA_SIDE_OPACITY,
    _is_water,
    _Shown,
    _update_buffer,
)


class StandPart:
    """A part of :class:`SceneRenderer` (module doc)."""

    # ------------------------------------------------------------- the diorama's stand
    @property
    def diorama(self) -> bool:
        """A look that shows the model on a stand (the Diorama and, as Cycles renders
        it, Open ocean), in 3D: the sides of bed and water."""
        preset = self.preset
        return preset is not None and preset.world in ("diorama", "model") and not self.plan

    def _update_stand(self, item_id: str) -> None:
        """The sides of an item on a stand: the bed a solid block down to a base, the
        water's sides down to the bed (see-through, in its colour)."""
        shown = self._shown.get(item_id)
        # the Sea look: the bed's sides alone, so land at the domain's edge stands in the
        # sea as a block, not as a sheet over it
        bed_only = self.sea and not (self.plan or self.two_d)
        bed_only = bed_only and shown is not None and shown.kind == "bathymetry"
        if (
            not (self.diorama or bed_only)
            or shown is None
            or not (shown.kind == "bathymetry" or _is_water(shown.kind, shown.display))
        ):
            self._remove_stand(item_id)
            if item_id in self._shown and shown.kind == "bathymetry":
                self._bed_heights = None
            return
        display = shown.display
        positions = np.asarray(display.positions, np.float64)
        rim = self._rim(item_id, positions, display.triangles)
        if rim is None or not len(rim):
            self._remove_stand(item_id)
            return
        top_a, top_b = positions[rim[:, 0]], positions[rim[:, 1]]
        if shown.kind == "bathymetry":
            low_a = low_b = np.full(len(rim), self._base())
        else:
            heights = self._bed_under()
            if heights is not None:
                low_a, low_b = heights(top_a[:, :2]), heights(top_b[:, :2])
            else:
                low_a = low_b = np.full(len(rim), self._base())
        keep = np.isfinite(top_a).all(axis=1) & np.isfinite(top_b).all(axis=1)
        keep &= np.isfinite(low_a) & np.isfinite(low_b)
        keep &= (top_a[:, 2] > low_a) | (top_b[:, 2] > low_b)
        top_a, top_b, low_a, low_b = top_a[keep], top_b[keep], low_a[keep], low_b[keep]
        if not len(top_a):
            self._remove_stand(item_id)
            return
        bottom_a, bottom_b = top_a.copy(), top_b.copy()
        bottom_a[:, 2], bottom_b[:, 2] = (
            np.minimum(low_a, top_a[:, 2]),
            np.minimum(low_b, top_b[:, 2]),
        )
        k = len(top_a)
        points = np.concatenate([top_a, top_b, bottom_b, bottom_a]).astype(np.float32)
        i = np.arange(k)
        faces = np.concatenate(
            [np.stack([i, i + k, i + 2 * k], 1), np.stack([i, i + 2 * k, i + 3 * k], 1)]
        )
        # flat faces, facing out (to the right of the rim seen from above)
        d = top_b - top_a
        out = np.stack([d[:, 1], -d[:, 0], np.zeros(k)], 1)
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
        normals = np.concatenate([out, out, out, out]).astype(np.float32)
        indices = faces.astype(np.uint32)
        mesh = self._stand.get(item_id)
        if (
            mesh is not None
            and mesh.geometry.positions.data.shape == points.shape
            and _update_buffer(mesh.geometry, "positions", points)
            and _update_buffer(mesh.geometry, "normals", normals)
        ):
            mesh.visible = shown.mesh.visible
            return
        self._remove_stand(item_id)
        geometry = gfx.Geometry(positions=points, indices=indices, normals=normals)
        mesh = gfx.Mesh(geometry, self._stand_material(shown))
        mesh.cast_shadow = shown.kind == "bathymetry"
        mesh.receive_shadow = True
        mesh.visible = shown.mesh.visible
        self.scene.add(mesh)
        self._stand[item_id] = mesh
        if shown.kind == "bathymetry":  # the water's sides end on this bed
            for other, item in list(self._shown.items()):
                if self.diorama and _is_water(item.kind, item.display):
                    self._update_stand(other)

    def _stand_material(self, shown: _Shown) -> gfx.Material:
        from lagoonviz.render.cinematic import pbr_material

        preset = self.preset
        if shown.kind == "bathymetry":
            color, surface = self._surface(shown.kind, shown.display)
            material = pbr_material("rock" if surface == "rock" else "sand", preset)
            material.normal_map = None  # the grain needs texture coordinates the sides lack
            material.color = color
            return material
        material = pbr_material("water", preset)
        material.color = preset.water_color
        material.opacity = DIORAMA_SIDE_OPACITY
        try:
            material.alpha_mode = "blend"
        except (AttributeError, ValueError, TypeError):
            pass
        return material

    def _rim(self, item_id: str, positions: np.ndarray, triangles: np.ndarray):
        """The open edges of an item's surface (kept while its triangles stay the same),
        without the seams between its pieces (:func:`~lagoonviz.render.pathtrace.outer_rim`)."""
        from lagoonviz.render.pathtrace import _facing_up_and_rim, outer_rim

        known = self._rims.get(item_id)
        if known is not None and known[0] is triangles:
            return known[1]
        t = np.asarray(triangles, np.int64).reshape(-1, 3)
        finite = np.isfinite(positions).all(axis=1)
        t = t[finite[t].all(axis=1)]
        t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
        rim = None
        if len(t):
            t, rim = _facing_up_and_rim(positions, t)
            rim = outer_rim(positions, t, rim)
        self._rims[item_id] = (triangles, rim)
        return rim

    def _bed_under(self):
        """The bed's heights under any point (the first bed shown), or None."""
        from lagoonviz.render.pathtrace import BedHeights

        bed = next((s for s in self._shown.values() if s.kind == "bathymetry"), None)
        if bed is None or bed.display is None:
            return None
        positions = bed.display.positions
        if self._bed_heights is None or self._bed_heights[0] is not positions:
            try:
                heights = BedHeights(np.asarray(positions, float))
            except ValueError:
                return None
            self._bed_heights = (positions, heights)
        return self._bed_heights[1]

    def _base(self) -> float:
        """The stand's base: under the lowest bed by a quarter of the model's height."""
        corners = self.bounds(visible_only=False)
        if corners is None:
            return 0.0
        low, high = corners
        bed = [s.low for s in self._shown.values() if s.kind == "bathymetry" and s.low is not None]
        bottom = float(min(b[2] for b in bed)) if bed else float(low[2])
        size = float(np.ptp([low[:2], high[:2]], axis=0).max())
        return bottom - max(0.25 * (float(high[2]) - bottom), 0.01 * size, 1e-6)

    def _remove_stand(self, item_id: str) -> None:
        mesh = self._stand.pop(item_id, None)
        if mesh is not None:
            self.scene.remove(mesh)

    def _refresh_stand(self) -> None:
        """The stand again for every item (the look or the 2D view changed)."""
        for item_id in list(self._stand):
            self._remove_stand(item_id)
        self._bed_heights = None
        if self.diorama or self.sea:
            for item_id in list(self._shown):
                self._update_stand(item_id)
