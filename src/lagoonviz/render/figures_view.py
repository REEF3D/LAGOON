# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""People, cars and flotsam in the Sea and Harbour looks: :mod:`lagoonviz.core.figures`
placed by :mod:`lagoonviz.core.crowd` and :mod:`lagoonviz.core.debris`, as instanced meshes
of the scenery (:class:`lagoonviz.render.harbour.Scenery`).
"""

from __future__ import annotations

import numpy as np

from lagoonviz.core import crowd, figures
from lagoonviz.core.shoreline import Heights

#: people keep so far from the water's edge [m]
NEXT = 2.5


class Figures:
    """One group of things drawn many times; :meth:`stand` before a draw."""

    def __init__(self, scenery, counts: dict) -> None:
        """``counts``: how many of each prototype there can be, by its key; ("person", look,
        way), ("car", shape, paint) or ("flotsam", what)."""
        import pygfx as gfx

        self.group = gfx.Group()
        self._parts, materials = {}, {}
        for key, most in counts.items():
            what, *how = key
            solids = {"person": figures.person, "car": figures.car, "flotsam": figures.flotsam}[
                what
            ](*how)
            meshes = scenery._meshes(solids, most, materials)
            for mesh in meshes:
                mesh.visible = False
                self.group.add(mesh)
            self._parts[key] = meshes

    def stand(self, frames: dict) -> None:
        """``frames``: (n, 4, 4) by the prototype's key; those left out are not drawn."""
        for key, meshes in self._parts.items():
            here = frames.get(key)
            n = 0 if here is None else len(here)
            for mesh in meshes:
                mesh.visible = n > 0
                if not n:
                    continue
                matrix = mesh.instance_buffer.data["matrix"]
                n = min(n, len(matrix))
                matrix[:n] = here[:n].transpose(0, 2, 1)
                matrix[n:] = 0.0  # (the shadow map draws them all)
                matrix[n:, 3, 3] = 1.0
                mesh.instance_buffer.draw_range = 0, max(n, 1)
                mesh.instance_buffer.update_full()


def highest_at(picture, xy) -> np.ndarray:
    """How high the run's water ever comes at places and close by, by a FoamPicture (-inf:
    never)."""
    from scipy.ndimage import maximum_filter

    size = 2 * max(int(np.ceil(NEXT / picture.cell)), 1) + 1
    high = maximum_filter(picture.highest, size=size, mode="nearest")
    ny, nx = high.shape
    ij = np.floor((np.asarray(xy)[:, :2] - picture.low) / picture.cell).astype(int)
    inside = (ij >= 0).all(axis=1) & (ij[:, 0] < nx) & (ij[:, 1] < ny)
    out = np.full(len(ij), -np.inf)
    out[inside] = high[ij[inside, 1], ij[inside, 0]]
    return np.where(out < -1.0e8, -np.inf, out)


def crowds(
    bed,
    picture,
    keep_off,
    land,
    level: float,
    quays,
    places,
    much,
    many,
    stretched: float = 1.0,
    streets=None,
) -> tuple:
    """(people, cars) of a run, ``much`` and ``many`` of them: on its ``bed`` (points), on the
    ``land`` close by (lagoonviz.core.scenery.Land, None: none drawn), on drawn ``quays`` (start,
    end, top) and by the drawn houses at ``places`` (n, 3). Heights drawn ``stretched`` times:
    where they are is judged by the ground as it is, and they stand on it as it is drawn, as
    tall as ever. On drawn ``streets`` (lagoonviz.core.streets) cars stand at the kerb."""

    def is_(z):
        return crowd.as_it_is(z, level, stretched)

    def drawn(points):
        points[:, 2] = crowd.as_it_is(points[:, 2], level, 1.0 / stretched)

    bed = np.array(bed, float)
    high = is_(highest_at(picture, bed))
    bed[:, 2] = is_(bed[:, 2])
    if places is not None:
        places = np.array(places, float).reshape(-1, 3)
        places[:, 2] = is_(places[:, 2])
    off = [np.asarray(keep_off, float)[:, :3]]
    off += [places] if places is not None else []
    grounds = [crowd.ground_of(bed, high, level, np.concatenate(off))]
    if land is not None:
        waves = picture.waves / stretched
        grounds.append(_beyond(land, bed, level, waves, np.concatenate(off)))
    found = [crowd.people(g, much, 11 + k) for k, g in enumerate(grounds)]
    parked = crowd.cars(grounds[0], many, beside=places, streets=streets)
    if stretched != 1.0:
        for some in found:
            if len(some):
                drawn(some.at)
                drawn(some.to)
        drawn(parked[0])
    # (a quay's top is as high as it is drawn)
    found += [crowd.on_quay(*q, much, 31 + k) for k, q in enumerate(quays)]
    return crowd.together(found), parked


def _beyond(land, bed, level: float, waves: float, off):
    """The land near the domain, as ground for people."""
    low, high = np.nanmin(bed[:, :2], axis=0) - 220.0, np.nanmax(bed[:, :2], axis=0) + 220.0
    ny, nx = land.height.shape
    x, y = (land.low[k] + land.cell * np.arange(n) for k, n in ((0, nx), (1, ny)))
    i, j = (
        np.flatnonzero((x > low[0]) & (x < high[0])),
        np.flatnonzero((y > low[1]) & (y < high[1])),
    )
    if len(i) < 3 or len(j) < 3:
        return None
    part = np.ix_(j, i)
    gx, gy = np.meshgrid(x[i], y[j])
    use = ~land.inside[part] & (land.shore[part] < 160.0) & (land.shore[part] > -20.0)
    points = np.stack([gx, gy, level + land.height[part] / land.stretched], -1)[use]
    up = level + 0.35 + 0.8 * max(waves, 0.0)
    return crowd.ground_of(points, np.full(len(points), up), level, off)


class Crowd:
    """The people and cars of a view."""

    def __init__(self, scenery, people: crowd.People, parked) -> None:
        self.people = people
        counts: dict = {}
        for look in np.unique(people.look):
            for way in range(figures.STANDS + figures.STRIDES):
                counts["person", int(look), way] = int((people.look == look).sum())
        places, turns, kinds, paints = parked
        self._parked: dict = {}
        for kind, paint in {(int(k), int(p)) for k, p in zip(kinds, paints, strict=True)}:
            here = (kinds == kind) & (paints == paint)
            key = ("car", figures.CARS[kind], paint)
            counts[key] = int(here.sum())
            self._parked[key] = figures.frames(places[here], turns[here])
        self.figures = Figures(scenery, counts)
        self._time = None

    def move(self, time: float) -> None:
        if time == self._time:
            return
        self._time = time
        frames = dict(self._parked)
        places, turns, ways = self.people.now(time)
        all_ = figures.frames(places, turns, self.people.size)
        for look, way in {(int(a), int(w)) for a, w in zip(self.people.look, ways, strict=True)}:
            frames["person", look, way] = all_[(self.people.look == look) & (ways == way)]
        self.figures.stand(frames)


class Flotsam:
    """What drifts on the water of a view."""

    def __init__(self, scenery, kinds) -> None:
        self.names = list(figures.FLOTSAM)
        self.kinds = np.asarray(kinds)
        counts = {
            ("flotsam", self.names[k]): int((self.kinds == k).sum()) for k in np.unique(self.kinds)
        }
        self.figures = Figures(scenery, counts)
        self._water, self._bed = Heights(), Heights()

    def move(self, xy, turns, water, bed, time: float) -> None:
        """At places ``xy`` on the surface with the points ``water``, over those of the
        ``bed``."""
        z = self._water(water, xy)
        ground = self._bed(bed, xy) if bed is not None else np.full(len(xy), -np.inf)
        draft, lies = np.array([figures.FLOTSAM[n] for n in self.names]).T
        draft, lies = draft[self.kinds], lies[self.kinds]
        afloat = z > ground + 0.6 * draft
        own = np.arange(len(xy)) * 1.7
        z = np.where(afloat, z + 0.015 * np.sin(1.9 * time + own), ground + lies)
        z = np.maximum(z, ground + 0.5 * lies)
        frames = figures.frames(np.column_stack([xy, z]), turns)
        # it rocks a little on the water
        rock = 0.05 * np.sin(1.3 * time + 2.1 * own) * afloat
        frames[:, 2, 0], frames[:, 0, 2] = -rock, rock
        self.figures.stand(
            {("flotsam", self.names[k]): frames[self.kinds == k] for k in np.unique(self.kinds)}
        )
