# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Rain and snow in the air of the Sea and Harbour looks (:mod:`lagoonviz.core.weather`)."""

from __future__ import annotations

import numpy as np

from lagoonviz.core.weather import Weather, fall


class RainView:
    """The drops or flakes round the camera; :meth:`set` before a draw."""

    def __init__(self) -> None:
        import pygfx as gfx

        self.group = gfx.Group()
        self._drawn = None

    def set(self, weather: Weather, eye, time: float, light, pixel: float) -> None:
        """``light``: of the sky on them (red, green, blue; about 1 by day); ``pixel``: how
        wide one is on the picture [rad]."""
        import pygfx as gfx

        if self._drawn is not None:
            self.group.remove(self._drawn)
            self._drawn = None
        ways, seen = fall(eye, time, weather)
        if not len(ways):
            return
        tint = np.clip(np.asarray(light, float), 0.0, 1.2)
        away = np.linalg.norm(ways.mean(axis=1) - np.asarray(eye), axis=1)
        if weather.snows:
            colour = np.empty((len(ways), 4), np.float32)
            colour[:, :3] = 0.86 * tint
            # flakes of 6 mm, large when near; smaller than a pixel only their share of it
            wide = 0.012 / np.maximum(away, 0.3) / max(pixel, 1e-9)
            colour[:, 3] = 0.9 * seen * np.clip(wide / 1.3, 0.2, 1.0)
            geometry = gfx.Geometry(
                positions=ways.mean(axis=1),
                colors=colour,
                sizes=np.clip(wide, 1.3, 14.0).astype(np.float32),
            )
            material = gfx.PointsMaterial(
                color_mode="vertex", size_mode="vertex", size_space="screen", aa=True
            )
            self._drawn = gfx.Points(geometry, material)
        else:
            colour = np.empty((2 * len(ways), 4), np.float32)
            colour[:, :3] = 0.62 * tint
            wide = np.clip(0.0022 / np.maximum(away, 0.3) / max(pixel, 1e-9), 0.0, 1.0)
            much = seen * (0.16 + 0.44 * wide)
            colour[0::2, 3], colour[1::2, 3] = 0.25 * much, much
            geometry = gfx.Geometry(positions=ways.reshape(-1, 3), colors=colour)
            material = gfx.LineSegmentMaterial(color_mode="vertex", thickness=1.3, aa=True)
            self._drawn = gfx.Line(geometry, material)
        material.alpha_mode = "blend"
        material.depth_write = False
        self.group.add(self._drawn)
