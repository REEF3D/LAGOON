# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The surroundings of the Harbour and Sea looks in the 3D view (:mod:`lagoonviz.core.scenery`
makes them): ships' decks and cargo, quays, the land beyond the domain, trees and houses;
and the film tones over the finished picture.

:class:`Scenery` keeps what is drawn beside the results in one group. What takes a moment
to make (the land, the ships found among the bodies) is made in a thread when the view asks
for that (:attr:`Scenery.waits` False) and shows when it is there.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np

from lagoonviz.core import (
    buildings,
    craft,
    land_light,
    rubble,
    skerries,
    solid_buildings,
    streets,
    surroundings,
)
from lagoonviz.core import scenery as made
from lagoonviz.core import trees as woods
from lagoonviz.core.mountains import lines
from lagoonviz.render import figures_view
from lagoonviz.render.groves import Grove

log = logging.getLogger("lagoon.scenery")

#: roughness of the surfaces by their detail
_ROUGH = {
    "paint": 0.55,
    "container": 0.55,
    "hull": 0.42,
    "concrete": 0.9,
    "paving": 0.92,
    "leaves": 1.0,
    "windows": 0.7,
    "glass": 0.08,
    "shed": 0.7,
    "lamp": 0.5,
    "plain": 0.38,
    "stone": 0.93,
    "pane": 0.08,
    "boards": 0.8,
    "roof": 0.75,
    "gelcoat": 0.16,
    "teak": 0.75,
    "canvas": 0.95,
    "metal": 0.34,
    "foliage": 0.85,
    "bark": 0.95,
    "ground": 0.95,  # as the domain's own bed has it: no seam between them
    "birch": 0.8,
    "facade": 0.88,
    "gravel": 0.95,
    "tiles": 0.6,
    "screed": 0.62,
    "basin wall": 0.6,
}
#: how much of a metal they are
_METAL = {"metal": 0.85}

#: what is kept clear of snow: ships and boats, lamps, glass
_NO_SNOW = ("hull", "glass", "lamp", "pane", "gelcoat", "teak", "canvas", "metal", "timber")

#: so many boats are drawn in full, those nearest to the camera and nearer than this [m]
NEAR_BOATS, NEAR_BOAT = 40, 220.0


class Scenery:
    """What is drawn beside the results; :meth:`update` before a draw."""

    def __init__(self) -> None:
        import pygfx as gfx

        self.group = gfx.Group()
        #: make everything at once (films, pictures), or in a thread (the window), which
        #: then calls ``ready`` (from that thread) for another draw
        self.waits = True
        self.ready = lambda: None
        self._pool = None
        self._coming: dict = {}
        self._have: dict = {}  # name -> (what it was made from, what was made)
        self._drawn: dict = {}  # name -> (what it was made from, its group)
        self._materials: list = []
        self._surroundings = None
        self.light = 1.0  # how strongly the surfaces mirror the surroundings
        #: whom the map data on the picture is from, and what came of asking for it
        self.credits: list[str] = []
        self.report = ""
        self._lit = 0.0
        #: the tree line and the snow line over the water [m], where the land has mountains
        self.alpine = (0.0, 0.0)
        #: the land as heights (lagoonviz.core.scenery.Land), what its shadows are made from
        self.ground = None
        self.time = 0.0  # of the picture [s]: rotors turn
        #: the wind in the trees (0: none), and the time they move by
        self.wind, self.wind_time = 1.0, 0.0
        self.season = "summer"
        self._fleets: dict = {}  # name -> where its boats are
        self._groves: dict = {}  # name -> its trees (lagoonviz.render.groves)
        self._crowd = self._flotsam = None  # (lagoonviz.render.figures_view)
        self.streets = self.street_map = None  # (lagoonviz.core.streets), (box, texture)
        self._planned = None  # (for which bed, its streets)
        #: item of solids -> (a number, its houses, their triangles): lagoonviz.core.solid_buildings
        self.blocks: dict = {}
        self._sight = (None, None, 1.0)  # where from, which way and how wide the camera looks
        self._eye = None  # the camera's place
        self._eye_now = None
        self.hall = None  # the hall of a wave basin (lagoonviz.core.basin.Hall)
        self._glow = (None, None)  # which lamps are drawn, and the light on the ground
        #: items whose own mesh stays hidden while ships are drawn for them
        self.hides: set[str] = set()
        #: items that are the boats once more, as they lay at the start: hidden with these
        self.doubles: set[str] = set()
        self._judged: dict = {}  # item -> (what it was judged by, whether it is one)
        self._rest: dict = {}
        self._seen: dict = {}  # name -> (the array last given, the one it was as, a number)

    # ------------------------------------------------------------- making
    def made(self, name: str, key, work):
        """What ``work()`` makes, made once for a ``key``; None while it is on its way."""
        have = self._have.get(name)
        if have is not None and _same(have[0], key):
            return have[1]
        if self.waits:
            result = self._tried(name, work)
            self._have[name] = (key, result)
            return result
        coming = self._coming.get(name)
        if coming is not None and coming[1].done():
            self._have[name] = (coming[0], coming[1].result())
            del self._coming[name]
            if _same(self._have[name][0], key):
                return self._have[name][1]
            coming = None
        if coming is None:
            if self._pool is None:
                from concurrent.futures import ThreadPoolExecutor

                self._pool = ThreadPoolExecutor(1, thread_name_prefix="lagoon-scenery")
            future = self._pool.submit(self._tried, name, work)
            self._coming[name] = (key, future)
            future.add_done_callback(lambda _: self.ready())
        return None

    @staticmethod
    def _tried(name: str, work):
        try:
            return work()
        except Exception:  # noqa: BLE001 (the results are there without it)
            log.warning("no %s drawn", name, exc_info=True)
            return None

    def _as_before(self, name: str, given, same) -> int:
        """A number that stays while ``same(before, given)``: each output is read anew, so
        an array is another one every time though it says the same."""
        seen = self._seen.get(name)
        if seen is not None and seen[0] is given:
            return seen[2]
        if seen is not None and same(seen[1], given):
            self._seen[name] = (given, seen[1], seen[2])
            return seen[2]
        number = seen[2] + 1 if seen is not None else 0
        self._seen[name] = (given, given, number)
        return number

    def _show(self, name: str, key, build) -> None:
        """Put ``build()``'s objects in the picture, once for a ``key``."""
        drawn = self._drawn.get(name)
        if drawn is not None and _same(drawn[0], key):
            return
        self.drop(name)
        import pygfx as gfx

        group = gfx.Group()
        for thing in build():
            group.add(thing)
        self.group.add(group)
        self._drawn[name] = (key, group)

    def drop(self, name: str) -> None:
        drawn = self._drawn.pop(name, None)
        self._groves.pop(name, None)
        if drawn is not None:
            self.group.remove(drawn[1])
            gone = {id(m) for m in _materials_of(drawn[1])}
            self._materials = [m for m in self._materials if id(m) not in gone]

    def clear(self) -> None:
        for name in list(self._drawn):
            self.drop(name)
        self.hides.clear()
        self.doubles.clear()
        self._rest.clear()
        self.blocks.clear()

    def shown(self, name: str):
        drawn = self._drawn.get(name)
        return None if drawn is None else drawn[1]

    @property
    def materials(self) -> list:
        return self._materials

    def set_surroundings(self, texture) -> None:
        """The cube map the surfaces mirror."""
        if texture is not self._surroundings:
            self._surroundings = texture
            for material in self._materials:
                material.env_map = texture

    def set_light(self, light: float) -> None:
        """How strongly the surfaces mirror the surroundings."""
        if light != self.light:
            self.light = light
            for material in self._materials:
                material.env_map_intensity = getattr(material, "env_share", 1.0) * light

    # ------------------------------------------------------------- objects
    def _material(self, detail: str, colour: str | None = None, env: float = 1.0):
        from lagoonviz.render.solids import solid_classes

        material = solid_classes()[0](
            wet=0.0,
            side="both",
            roughness=_ROUGH.get(detail, 0.8),
            metalness=_METAL.get(detail, 0.0),
            color_mode="uniform" if colour else "vertex",
            color=colour or "#ffffff",
        )
        material.env_map = self._surroundings
        material.env_map_intensity = env * self.light
        material.env_share = env
        material.takes_snow = detail not in _NO_SNOW
        material.set(detail=float(made.DETAILS.get(detail, -1)))
        self._materials.append(material)
        return material

    def _meshes(self, solids: dict, count: int | None = None, materials: dict | None = None):
        """``solids`` as meshes, ``count`` times each; ``materials``: those of the details made
        before, shared by things that are drawn alike."""
        import pygfx as gfx

        out = []
        for detail, solid in solids.items():
            n = len(solid.points)
            geometry = gfx.Geometry(
                positions=solid.points.reshape(-1, 3),
                indices=np.arange(3 * n, dtype=np.uint32).reshape(-1, 3),
                normals=solid.normals.reshape(-1, 3),
                colors=np.repeat(solid.colors, 3, 0),  # (linear light, as vertex colours are)
            )
            if solid.rest is not None:
                geometry.rest = gfx.Buffer(solid.rest.reshape(-1, 4))
            if materials is None:
                material = self._material(detail)
            elif (material := materials.get(detail)) is None:
                material = materials[detail] = self._material(detail)
            if count is None:
                mesh = gfx.Mesh(geometry, material)
            else:
                mesh = gfx.InstancedMesh(geometry, material, count)
            mesh.cast_shadow = mesh.receive_shadow = True
            out.append(mesh)
        return out

    def _dressed(self, solids):
        """A group of a thing's meshes and the shine of its lamps, in its own frame."""
        return _group([*self._meshes(solids), *self._lamps(solids.lamps)], solids.lamps)

    # ------------------------------------------------------------- lamps
    def _lamps(self, lamps: np.ndarray) -> list:
        """The shine of lamps (n, 8: lagoonviz.core.scenery.Solids), as points of light."""
        if not len(lamps):
            return []
        import pygfx as gfx

        # a bright middle in a wide faint shine, as a lens makes it
        n = len(lamps)
        size = np.concatenate([lamps[:, 6] * 0.9, lamps[:, 6] * 4.2]).astype(np.float32)
        color = np.ones((2 * n, 4), np.float32)
        color[:, :3] = np.tile(lamps[:, 3:6], (2, 1))
        color[:n, :3] = 0.35 + 0.65 * color[:n, :3]
        color[n:, 3] = 0.10
        geometry = gfx.Geometry(
            positions=np.tile(lamps[:, :3], (2, 1)).astype(np.float32), sizes=size, colors=color
        )
        points = gfx.Points(
            geometry,
            gfx.PointsGaussianBlobMaterial(
                size_space="world",
                size_mode="vertex",
                color_mode="vertex",
                alpha_mode="add",
                depth_write=False,
                opacity=max(self._lit, 1e-3),
            ),
        )
        points.is_lamp = True
        points.visible = self._lit > 0
        points.cast_shadow = points.receive_shadow = False
        return [points]

    def set_lamps(self, lit: float) -> None:
        """How strongly the lamps are lit (0: day)."""
        if lit == self._lit:
            return
        self._lit = float(lit)
        for thing in _things(self.group):
            if getattr(thing, "is_lamp", False):
                thing.visible = lit > 0
                thing.material.opacity = max(self._lit, 1e-3)

    @property
    def lit(self) -> float:
        return self._lit

    def glow(self, level: float):
        """(box, texture, height) of the light that the lamps of what stands on land throw
        on it (:func:`lagoonviz.render.solids.glow_map`), or None."""
        if not self._lit:
            return None
        import pygfx as gfx

        from lagoonviz.render.solids import glow_map

        group = self.shown("quays")
        if self._glow[0] is not group:
            lamps = [
                _placed(part.lamps, part.local.matrix)
                for part in (group.children if group is not None else ())
                if len(getattr(part, "lamps", ()))
            ]
            made = glow_map(np.concatenate(lamps), level) if lamps else None
            if made is not None:
                texture = gfx.Texture(made[1], dim=2, colorspace="physical")
                made = (made[0], texture, max(made[2], 1.0))
            self._glow = (group, made)
        return self._glow[1]

    # ------------------------------------------------------------- the parts
    def update_ships(self, item_id: str, mesh, display, level: float, kind: str) -> None:
        """Ships among a bodies item, drawn as ``kind``, moving as the results say (or yachts,
        wind turbines, fish cages, a kayak: :mod:`lagoonviz.core.craft`); none with "" or where none
        are found."""
        name = f"ships {item_id}"
        if not kind:
            self._as_computed(item_id)
            return
        # found once for a mesh of these triangles; the points then carry them along
        key = (self._as_before(name, display.triangles, np.array_equal), kind)
        points, triangles, normals = display.positions, display.triangles, display.normals

        def work():
            if kind == "sailing yachts":
                hulls, which = craft.find_yachts(points, triangles, level)
                drawn = {
                    int(k): (craft.yacht(int(k)), craft.yacht(int(k), near=False))
                    for k in np.unique(which)
                }
                return hulls, (which, [craft.scaled(hull) for hull in hulls], drawn)
            if kind == "wind turbines":
                found = craft.find_towers(points, triangles, level)
                return found, [craft.turbine(craft.rotor_of(thing)) for thing in found]
            if kind == "fish cages":
                found = craft.find_cages(points, triangles, level)
                return found, [craft.cage(float(thing.size[:2].max())) for thing in found]
            if kind == "kayak":
                rest, own = craft.kayak_shape()
                # (its size by the mesh's: the distance of two of its points)
                far = [0, int(np.argmax(np.linalg.norm(rest - rest[0], axis=1)))]
                now, then = np.ptp(np.asarray(points, float)[far], 0), np.ptp(rest[far], 0)
                if len(points) != len(rest) or not np.linalg.norm(now) > 0:
                    return [], []  # another shape than LAGOON's kayak
                scale = float(np.linalg.norm(now) / np.linalg.norm(then))
                return craft.whole(scale * rest, own), [_scaled(craft.kayak(), scale)]
            ships = made.find_ships(points, triangles, level)
            return ships, [
                made.dress_ship(ship, points, triangles, normals, kind, k)
                for k, ship in enumerate(ships)
            ]

        found = self.made(name, key, work)
        if not found or not found[0]:
            self._as_computed(item_id)
            return
        things, dresses = found
        now = np.asarray(display.positions, float)
        frames = [thing.moved(now) for thing in things]
        if kind == "sailing yachts":
            self._yachts(name, key, frames, dresses)
        elif kind == "wind turbines":
            self._show(name, key, lambda: [self._turbine(d) for d in dresses])
            for k, (thing, group) in enumerate(zip(things, self.shown(name).children, strict=True)):
                group.local.matrix = _upright(frames[k])
                angle = craft.turned(craft.rotor_of(thing), self.time, 0.9 * k)
                group.children[-1].local.rotation = (np.sin(angle / 2), 0, 0, np.cos(angle / 2))
        else:
            self._show(name, key, lambda: [self._dressed(d) for d in dresses])
            for frame, group in zip(frames, self.shown(name).children, strict=True):
                group.local.matrix = frame
        if not any(len(thing.triangles) for thing in things):  # nothing drawn in its place
            self.hides.discard(item_id)
            return
        self._leftovers(item_id, mesh, things)
        self.hides.add(item_id)

    def _yachts(self, name: str, key, frames, dresses) -> None:
        """Many boats from a few drawn ones, each as long and wide as her hull: those near the
        camera in full, the others simpler (:meth:`look_from` says which)."""
        which, scales, drawn = dresses

        def build():
            groups = []
            for k in sorted(drawn):
                boats = np.flatnonzero(which == k)
                most = min(len(boats), NEAR_BOATS)
                full, plain = drawn[k]
                group = _group([*self._meshes(full, most), *self._meshes(plain, len(boats))])
                group.boats = boats
                group.full = group.children[: len(full)]
                groups.append(group)
            return groups

        self._show(name, key, build)
        placed = np.array([f @ s for f, s in zip(frames, scales, strict=True)], np.float32)
        self._fleets[name] = placed.transpose(0, 2, 1)
        self._man(name)

    def update_doubles(self, items) -> None:
        """Which of the ``items`` [(id, display)] that do not move are the boats once more, as
        they lay at the start of the run: hidden while these are drawn."""
        self.doubles = set()
        for item_id, display in items:
            for name, placed in self._fleets.items():
                key = (id(display.positions), name)
                judged = self._judged.get(item_id)
                if judged is None or judged[0] != key:
                    judged = (key, _boats_again(display.positions, placed))
                    self._judged[item_id] = judged
                if judged[1]:
                    self.doubles.add(item_id)

    def look_from(self, eye, way=None, half: float = 1.0) -> None:
        """Where the camera is, which ``way`` it looks and how far to the side [rad]: the
        boats and trees near it are drawn in full, trees only where it looks."""
        eye = np.asarray(eye, float)
        self._eye_now = eye
        self._look_into_hall()
        if way is not None:
            self._sight = (eye, np.asarray(way, float), half)
            for grove in self._groves.values():
                grove.look(*self._sight)
                grove.blow(self.wind_time, self.wind)
        if self._eye is not None and np.linalg.norm(eye - self._eye) < 2.0:
            return
        self._eye = eye
        for name in list(self._fleets):
            self._man(name)

    def _man(self, name: str) -> None:
        group = self.shown(name)
        if group is None:
            self._fleets.pop(name, None)
            return
        placed = self._fleets[name]
        near = np.zeros(len(placed), bool)
        if self._eye is None:
            near[:NEAR_BOATS] = True
        else:
            away = np.linalg.norm(placed[:, 3, :3] - self._eye, axis=1)
            near[np.argsort(away, kind="stable")[:NEAR_BOATS]] = True
            near &= away < NEAR_BOAT
        for kind in group.children:
            own = placed[kind.boats]
            full = near[kind.boats]
            for mesh in kind.children:
                close = any(mesh is m for m in kind.full)
                matrix = np.zeros(mesh.instance_buffer.data["matrix"].shape, np.float32)
                some = own[full] if close else own[~full]
                matrix[: len(some)] = some
                matrix[len(some) :, 3, 3] = 1.0  # (nothing to see of the rest)
                if not np.array_equal(mesh.instance_buffer.data["matrix"], matrix):
                    mesh.instance_buffer.data["matrix"] = matrix
                    mesh.instance_buffer.update_full()

    def _turbine(self, dress):
        tower, rotor, hub = dress
        group = self._dressed(tower)
        blades = _group(self._meshes(rotor))
        blades.local.position = tuple(map(float, hub))
        group.add(blades)
        return group

    def _as_computed(self, item_id: str) -> None:
        for name in (f"ships {item_id}", f"others {item_id}", f"blocks {item_id}"):
            self.drop(name)
        self.blocks.pop(item_id, None)
        self.hides.discard(item_id)
        self._rest.pop(item_id, None)

    def update_blocks(
        self, item_id: str, mesh, display, bed, level: float, stretched: float = 1.0
    ) -> bool | None:
        """The houses among the solids of an item that stand on the ``bed`` (its points; heights
        drawn ``stretched`` times), with walls, windows and roofs
        (:mod:`lagoonviz.core.solid_buildings`); whether there are any, None: on its way."""
        name = f"blocks {item_id}"
        points, triangles, own = display.positions, display.triangles, display.stretched
        key = (
            own,
            self._as_before(f"{name} triangles", triangles, np.array_equal),
            self._as_before(f"{name} points", points, np.array_equal),
            self._as_before("bed", bed, _same_bed),
            round(level, 1),
            stretched,
        )

        def as_it_is(p, by: float) -> np.ndarray:
            p = np.array(p, float)
            p[:, 2] = level + (p[:, 2] - level) / by
            return p

        found = self.made(
            name,
            key,
            lambda: solid_buildings.find(
                as_it_is(points, own),
                triangles,
                buildings.level_ground(as_it_is(bed, stretched), level),
                level,
            ),
        )
        if found is None and name in self._coming:
            return None
        if not found or not found[0]:
            return False
        # (a town is often there twice: DIVEMesh's solids and the run's)
        known = [h for i, (_, some, _) in self.blocks.items() if i < item_id for h in some]
        houses, blocks = found
        once = solid_buildings.others(houses, known)
        self.blocks[item_id] = (key, once, blocks)
        drawn = (key, len(once))
        self._show(
            name,
            drawn,
            lambda: [self._dressed(buildings.dressed(once, level, stretched))] if once else [],
        )
        self.drop(f"ships {item_id}")
        self._leftovers(item_id, mesh, blocks)
        self.hides.add(item_id)
        return True

    def houses(self) -> tuple[tuple, list]:
        """(what they are told by, the houses) among all solids."""
        some = sorted(self.blocks.items())
        return tuple((i, b[0], len(b[1])) for i, b in some), [h for _, b in some for h in b[1]]

    def around(self, item_id: str, display) -> np.ndarray:
        """Points of an item nothing is planted near: without those of its houses."""
        points = display.positions
        if item_id in self.blocks:
            points = solid_buildings.bare(points, display.triangles, self.blocks[item_id][2])
        return points[:: max(len(points) // 4000, 1)]

    def _leftovers(self, item_id: str, mesh, ships) -> None:
        """The other bodies of the item, whose mesh is hidden: drawn from the same points."""
        import pygfx as gfx

        kept = self._rest.get(item_id)
        if kept is not None and kept[0] is mesh.geometry.positions:
            if kept[1] is not None:
                kept[1].material = mesh.material
            return
        rest = np.ones(len(mesh.geometry.indices.data), bool)
        for ship in ships:
            rest[ship.triangles] = rest[ship.cargo] = False
        other = None
        name = f"others {item_id}"
        self.drop(name)
        if rest.any():
            geometry = gfx.Geometry(
                positions=mesh.geometry.positions,
                indices=np.array(mesh.geometry.indices.data[rest]),
                **{
                    name: getattr(mesh.geometry, name)
                    for name in ("normals", "texcoords", "texcoords1", "colors")
                    if getattr(mesh.geometry, name, None) is not None
                },
            )
            other = gfx.Mesh(geometry, mesh.material)
            other.cast_shadow = other.receive_shadow = True
            self._show(name, id(mesh.geometry.positions), lambda: [other])
        self._rest[item_id] = (mesh.geometry.positions, other)

    def update_quays(self, quays, level: float, bed=None) -> None:
        """Quays with their terminals (``lagoonviz.core.scene.Scene.quays``); as high as
        the ``bed`` (its points) behind the edge where they do not say."""
        key = (repr(quays), round(level, 1), self._as_before("bed", bed, _same_bed))
        if not quays:
            self.drop("quays")
            return
        dressed = self.made(
            "quays",
            key,
            lambda: [
                (
                    made.dress_quay(
                        q["start"], q["end"], made.quay_top(q, bed, level), level, q["deep"], 3 + k
                    ),
                    made.quay_frame(q["start"], q["end"], level),
                )
                for k, q in enumerate(quays)
            ],
        )
        if dressed is None:
            return

        def build():
            groups = []
            for solids, frame in dressed:
                group = self._dressed(solids)
                group.local.matrix = frame
                groups.append(group)
            return groups

        self._show("quays", key, build)

    def update_land(
        self,
        bed,
        level: float,
        beyond: bool,
        trees: bool,
        houses: bool,
        keep_off,
        colour,
        quays=(),
        georef=None,
        mountains: float = 0.0,
        islands: bool = False,
        stretched: float = 1.0,
        between: bool = False,
    ) -> None:
        """The land beyond the domain, and trees or houses on all of it. ``bed``: its
        points; ``keep_off``: gives the points nothing is planted near; ``georef``: where the
        case lies, for the land as maps have it (:mod:`lagoonviz.core.surroundings`);
        ``mountains``: how high they are behind the coast where no map says [m];
        ``islands``: skerries in front of it (:mod:`lagoonviz.core.skerries`);
        ``stretched``: how many times the bed's heights are drawn; ``between``: whether streets
        are drawn between its buildings, where no tree stands."""
        self.credits = self.credits if georef is not None else []
        self.report = self.report if georef is not None else ""
        if bed is None or not (beyond or trees or houses):
            for name in ("land", "trees", "houses", "skerries"):
                self.drop(name)
            self.alpine, self.ground = (0.0, 0.0), None
            return
        ground = self._as_before("bed", bed, _same_bed)
        told, houses_of_solids = self.houses()
        key = (
            ground,
            told,
            round(level, 1),
            beyond,
            trees,
            houses,
            keep_off[0],
            repr(georef),
            mountains,
            islands,
            stretched,
            between,
        )

        def work():
            off = keep_off[1]()
            found = None
            if georef is not None:
                low, high = np.nanmin(bed, axis=0), np.nanmax(bed, axis=0)
                found = surroundings.load(georef, (low[0], high[0], low[1], high[1]))
            # (the land goes on beyond the domain without the buildings at its edge)
            bare = np.array(bed, float)
            bare[:, 2] = level + (bare[:, 2] - level) / stretched
            as_it_is = buildings.level_ground(bare, level)
            trench = not np.array_equal(as_it_is, bare, equal_nan=True)
            bare, built_on, blocks = buildings.without(as_it_is, level)
            bare[:, 2] = level + (bare[:, 2] - level) * stretched
            whole = bare if len(built_on) or trench else bed
            land = made.survey(whole, level, beyond, quays, 0.0 if found else mountains)
            if land is None:
                return None
            land.stretched, land.built = stretched, built_on
            if houses_of_solids:
                over = solid_buildings.places(houses_of_solids, 3.0)
                land.built = np.concatenate([np.asarray(built_on, float).reshape(-1, 2), over])
                blocks = solid_buildings.others(blocks, houses_of_solids) + houses_of_solids
            if between and blocks:
                land.streets = self._plan((ground, told), as_it_is, level, blocks)
            if found:
                land = surroundings.on_land(found, land, level, quays)
            planted = built = None
            if trees and found and (found.woods or len(found.trees)):
                planted = surroundings.planted(found, land, level, off)
            elif trees:
                planted = made.trees(land, level, off)
            if houses and found and (found.buildings or found.roads):
                built = surroundings.built(found, land, level, off)
            elif houses:
                built = made.houses(land, level, off)
            grounds = [made.land_beyond(land, level)] if beyond else []
            if beyond and land.far is not None:
                grounds.append(made.land_beyond(land.far, level, 1, 12.0))
            rocks = skerries.rocks(land) if islands and beyond and not found else None
            off_shore = None
            if rocks is not None:
                off_shore = (
                    skerries.surface(rocks, level),
                    [
                        skerries.pines(rocks, level),
                        skerries.bushes(rocks, level),
                    ]
                    if trees
                    else None,
                    skerries.built(rocks, land, level) if houses else None,
                    skerries.boulders(rocks, level),
                )
            return (
                (grounds, lines(land.tops)),
                None if planted is None else woods.mixed(planted, bool(land.tops)),
                built,
                (found.credits, found.report) if found is not None else ([], ""),
                off_shore,
                land_light.together(land, rocks) if beyond else None,
            )

        parts = self.made("land", key, work)
        if parts is None:
            if self.waits or "land" not in self._coming:
                for name in ("land", "trees", "houses", "skerries"):
                    self.drop(name)
            return
        (grounds, self.alpine), planted, built, (self.credits, self.report), *rest = parts
        off_shore, self.ground = rest
        self._show("land", key, lambda: self._ground(grounds, colour))
        self._show("trees", key, lambda: self._trees(planted))
        self._show("houses", key, lambda: [self._dressed(built)] if built else [])
        self._show("skerries", key, lambda: self._skerries(off_shore, colour))

    def _plan(self, number, ground, level: float, houses):
        """The streets between ``houses``, made once for a bed (its ``number``) and solids."""
        key = (number, round(level, 1))
        if self._planned is None or self._planned[0] != key:
            self._planned = (key, streets.plan(ground, level, houses))
        return self._planned[1]

    def update_buildings(
        self, bed, level: float, stretched: float = 1.0, between: bool = False
    ) -> None:
        """The buildings in the ``bed`` (its points; None: none are drawn), whose heights are
        drawn ``stretched`` times, with walls, windows and roofs
        (:mod:`lagoonviz.core.buildings`); ``between``: with streets between them
        (:mod:`lagoonviz.core.streets`), whose map is then in :attr:`streets`."""
        if bed is None:
            self.drop("buildings")
            self.drop("streets")
            self.streets = self.street_map = None
            return
        told, more = self.houses()
        number = self._as_before("bed", bed, _same_bed), told
        key = (number, round(level, 1), stretched, between)

        def work():
            from scipy.spatial import cKDTree

            ground = np.array(bed, float)
            ground[:, 2] = level + (ground[:, 2] - level) / stretched
            houses = solid_buildings.others(buildings.find(ground, level), more)
            plan = self._plan(number, ground, level, houses + more) if between else None
            posts = None
            if plan is not None:
                known = ground[np.isfinite(ground).all(axis=1)]
                near = cKDTree(known[:, :2])
                posts = streets.lamps(
                    plan, lambda xy: known[near.query(xy)[1], 2], level, stretched
                )
            return buildings.dressed(houses, level, stretched), plan, posts

        found = self.made("buildings", key, work)
        if found is None:
            return
        built, plan, posts = found
        self._show("buildings", key, lambda: [self._dressed(built)] if built else [])
        self._show("streets", key, lambda: [self._dressed(posts)] if posts else [])
        if plan is not self.streets:
            self.streets = plan
            self.street_map = None if plan is None else _street_map(plan)

    # ------------------------------------------------------------- a wave basin
    def update_basin(
        self,
        hall,
        rim=None,
        maker: bool = False,
        around: bool = True,
        fittings: bool = True,
        soft_light: float = 0.0,
    ) -> None:
        """The hall round the results (:mod:`lagoonviz.core.basin`; None: none): ``rim``: (a
        key, how high the bed is at places) or None; ``maker``: waves come in at the low x;
        ``around``: the basin's walls, the floors and the hall itself; ``soft_light``: how far
        the light of its lamps is spread (0 to 1)."""
        from lagoonviz.core import basin
        from lagoonviz.render.basin import shell_meshes, spread

        maker = maker and fittings
        self.hall = hall if around else None
        if self.hall is None:
            for name in ("hall floor", "hall", "hall beams", "wave maker", "hall things"):
                self.drop(name)
            return

        def floor() -> list:
            solids = basin.floors(hall, None if rim is None else rim[1], maker)
            meshes = self._meshes(solids)
            for mesh, detail in zip(meshes, solids, strict=True):
                mesh.cast_shadow = detail in ("basin wall", "tiles")
            return meshes

        self._show("hall floor", (hall, None if rim is None else rim[0], maker), floor)
        self._show("hall", hall, lambda: shell_meshes(hall))
        for mesh in self.shown("hall").children:
            mesh.material.set(even=spread(soft_light))
        self._show("hall beams", hall, lambda: self._unshaded(basin.beams(hall)))
        for name, wanted, build in (
            ("wave maker", maker, basin.wave_maker),
            ("hall things", fittings, basin.furniture),
        ):
            if wanted:
                self._show(name, hall, lambda b=build: self._meshes(b(hall)))
            else:
                self.drop(name)
        self._look_into_hall()

    def update_gauges(self, hall, places=None, floor=None, colors=None) -> None:
        """Wave gauges on stands in the basin (places None: none)."""
        from lagoonviz.core import basin

        if places is None:
            self.drop("wave gauges")
            return
        key = hall, places.tobytes(), floor.tobytes(), colors.tobytes()
        self._show(
            "wave gauges", key, lambda: self._meshes(basin.gauges(hall, places, floor, colors))
        )

    def _unshaded(self, solids) -> list:
        """What hangs in the light but should not throw a shadow: it comes from the windows."""
        meshes = self._meshes(solids)
        for mesh in meshes:
            mesh.cast_shadow = False
        return meshes

    def _look_into_hall(self) -> None:
        """From outside one sees into the hall: its beams would stand in the way."""
        beams = self.shown("hall beams")
        if beams is not None and self.hall is not None and self._eye_now is not None:
            x0, x1, y0, y1 = self.hall.walls
            at = (self._eye_now - (*self.hall.middle, self.hall.level)) / self.hall.unit
            beams.visible = bool(x0 < at[0] < x1 and y0 < at[1] < y1 and at[2] < self.hall.ceiling)

    @property
    def shell(self) -> list:
        """The hall's walls and ceiling: the water mirrors these by itself."""
        group = self.shown("hall")
        return [] if group is None else [group]

    def update_crowd(
        self,
        picture,
        bed,
        level: float,
        quays,
        keep_off,
        people: float,
        cars: float,
        stretched: float = 1.0,
    ) -> None:
        """People and parked cars, so many of each (0: none), where the run's water never comes
        to by a ``picture`` (a FoamPicture); the ``bed`` drawn ``stretched`` times as high."""
        if picture is None or picture.highest is None or bed is None or not (people or cars):
            if picture is None and (people or cars) and "crowd" in self._drawn:
                self._crowd.move(self.wind_time)
                return  # (its picture is on its way)
            self.drop("crowd")
            return
        houses = self._have.get("land")
        built = houses[1][2] if houses is not None and houses[1] is not None else None
        places = getattr(built, "places", None) if self.shown("houses") is not None else None
        land = self.ground if self.shown("land") is not None else None
        key = (
            self._as_before("bed", bed, _same_bed),
            round(level, 1),
            id(picture.highest),
            repr(quays),
            keep_off[0],
            people,
            cars,
            id(land),
            id(places),
            stretched,
            id(self.streets),
        )
        between = self.streets

        def work():
            tops = [(q["start"], q["end"], made.quay_top(q, bed, level)) for q in quays]
            return figures_view.crowds(
                bed,
                picture,
                keep_off[1](),
                land,
                level,
                tops,
                places,
                people,
                cars,
                stretched,
                between,
            )

        found = self.made("crowd", key, work)
        if found is None:
            return

        def build():
            self._crowd = figures_view.Crowd(self, *found)
            return [self._crowd.figures.group]

        self._show("crowd", key, build)
        self._crowd.move(self.wind_time)

    def update_flotsam(self, picture, water, bed) -> None:
        """What drifts on the ``water`` (its points) over the ``bed``, where a ``picture`` (a
        FoamPicture) has it; None: nothing."""
        if picture is None or picture.debris is None or water is None:
            self.drop("flotsam")
            return
        xy, turns, kinds = picture.debris

        def build():
            self._flotsam = figures_view.Flotsam(self, kinds)
            return [self._flotsam.figures.group]

        self._show("flotsam", id(kinds), build)
        self._flotsam.move(xy, turns, water, bed, self.wind_time)

    def light_maps(self, sun):
        """Where the ``sun`` comes to the land (:func:`lagoonviz.core.land_light.light_map`):
        as before while a new one is on its way; None without land."""
        ground = self.ground
        if ground is None:
            return None
        key = (id(ground), *(round(float(v), 3) for v in sun))
        made = self.made("light", key, lambda: land_light.light_map(ground, sun))
        if made is None and "light" in self._have and self._have["light"][0][0] == id(ground):
            return self._have["light"][1]
        return made

    def _skerries(self, made_of, colour) -> list:
        if made_of is None:
            return []
        ground, planted, cabins, boulders = made_of
        rock = self._ground([ground], colour)
        rock[0].material.is_skerry = True
        if planted is not None:
            what = np.repeat([woods.KINDS.index(k) for k in ("pine", "bush")], [*map(len, planted)])
            if len(what):
                rock += self._grove("skerries", np.concatenate(planted), what)
        if boulders is not None:
            rock += self._stones(*boulders)
        return rock + ([self._dressed(cabins)] if cabins else [])

    def _instances(self, solids, frames) -> list:
        """A thing many times: ``frames`` (n, 4, 4)."""
        out = self._meshes(solids, len(frames))
        for mesh in out:
            mesh.instance_buffer.data["matrix"] = frames.transpose(0, 2, 1).astype(np.float32)
            mesh.instance_buffer.update_full()
        return out

    def update_rubble(self, bed, triangles, lowest_water: float, keep_off) -> None:
        """Loose stones on steep banks of the bed (:mod:`lagoonviz.core.rubble`); None: none.
        They stay as they were laid while the bed is as good as the same."""
        if bed is None:
            self.drop("rubble")
            return
        key = (self._as_before("rubble bed", bed, _same_bed), keep_off[0])
        found = self.made(
            "rubble", key, lambda: rubble.stones(bed, triangles, lowest_water, keep_off[1]())
        )
        if found is None:
            if self.waits or "rubble" not in self._coming:
                self.drop("rubble")
            return
        self._show("rubble", key, lambda: self._stones(*found))

    def _stones(self, which, frames) -> list:
        out = []
        for kind in np.unique(which):
            out += self._instances(rubble.stone(int(kind)), frames[which == kind])
        return out

    def _ground(self, grounds, colour) -> list:
        import pygfx as gfx

        out = []
        for points, triangles, normals in (ground for ground in grounds if ground is not None):
            material = self._material("ground", colour)
            material.is_land = True
            mesh = gfx.Mesh(
                gfx.Geometry(positions=points, indices=triangles, normals=normals), material
            )
            mesh.receive_shadow, mesh.cast_shadow = True, False
            out.append(mesh)
        return out

    def _trees(self, planted) -> list:
        return [] if planted is None or not len(planted[0]) else self._grove("trees", *planted)

    def _grove(self, name: str, planted, what) -> list:
        grove = self._groves[name] = Grove(planted, what, self._meshes)
        grove.look(*self._sight)
        grove.blow(self.wind_time, self.wind)
        return [grove.group]

    def ship_tops(self) -> list:
        """(place, height) of each ship drawn: that of her cargo, without masts."""
        out = []
        for name in [n for n in self._drawn if n.startswith("ships")]:
            for ship in self.shown(name).children:
                if hasattr(ship, "boats"):
                    continue
                meshes = [m for m in _things(ship) if _solid(m)]
                z = [m.geometry.positions.data[::7, 2] for m in meshes]
                matrix = ship.local.matrix
                out.append(
                    (matrix[:3, 3], float(np.quantile(np.concatenate(z), 0.97) + matrix[2, 3]))
                )
        return out

    @staticmethod
    def _top_of(mesh) -> float:
        m = mesh.instance_buffer.data["matrix"]  # (stored by columns)
        return float((m[:, 3, 2] + mesh.geometry.positions.data[:, 2].max() * m[:, 2, 2]).max())

    def measure(self) -> float:
        """How high the highest thing drawn stands [m], -inf for none."""
        top = -np.inf
        for name in ("quays", *(n for n in self._drawn if n.startswith("ships"))):
            group = self.shown(name)
            for part in group.children if group is not None else ():
                if hasattr(part, "boats"):
                    top = max(top, *(self._top_of(mesh) for mesh in part.children))
                    continue
                for mesh in filter(_solid, _things(part)):
                    z = float(mesh.geometry.positions.data[:, 2].max())
                    top = max(top, z + float(mesh.world.matrix[2, 3]))
        return top


def _boats_again(points, placed: np.ndarray, reach: float = 1.5) -> bool:
    """Nearly all ``points`` lie where the boats (n, 4, 4: by columns) are."""
    from scipy.spatial import cKDTree

    p = np.asarray(points, float)
    p = p[np.isfinite(p).all(axis=1)][:: max(len(points) // 5000, 1)]
    if not len(p) or not len(placed):
        return False
    half = 0.5 * craft.LONG * np.linalg.norm(placed[:, 0, :3], axis=1) + reach
    away, which = cKDTree(placed[:, 3, :2]).query(p[:, :2], k=min(4, len(placed)))
    away, which = away.reshape(len(p), -1), which.reshape(len(p), -1)
    return float((away < half[which]).any(axis=1).mean()) > 0.97


def _scaled(solids, scale: float):
    for solid in solids.values():
        solid.points = solid.points * np.float32(scale)
    return solids


def _group(meshes, lamps=()):
    import pygfx as gfx

    group = gfx.Group()
    for mesh in meshes:
        group.add(mesh)
    group.lamps = lamps
    return group


def _solid(thing) -> bool:
    return getattr(thing, "geometry", None) is not None and not getattr(thing, "is_lamp", False)


def _upright(frame: np.ndarray) -> np.ndarray:
    """A frame as it is: it leans as its floater does, but keeps its heading to the wind."""
    up = frame[:3, 2] / np.linalg.norm(frame[:3, 2])
    ahead = np.array([1.0, 0.0, 0.0]) - up * up[0]
    ahead /= max(np.linalg.norm(ahead), 1e-9)
    out = np.array(frame)
    out[:3, 0], out[:3, 1], out[:3, 2] = ahead, np.cross(up, ahead), up
    return out


def _placed(lamps: np.ndarray, frame: np.ndarray) -> np.ndarray:
    out = np.array(lamps)
    out[:, :3] = lamps[:, :3] @ frame[:3, :3].T + frame[:3, 3]
    return out


def _things(group) -> list:
    out = []
    for child in group.children:
        out += [child, *_things(child)]
    return out


def _same(a, b) -> bool:
    return a == b


def _same_bed(before, bed) -> bool:
    """As good as the same ground: a bed that REEF3D moves carries the same land about."""
    if before is None or bed is None or before.shape != bed.shape:
        return before is bed
    some = slice(None, None, max(len(bed) // 20000, 1))
    return bool(np.nanmax(np.abs(before[some] - bed[some]), initial=0.0) < 1.0)


def _materials_of(thing) -> list:
    found = [thing.material] if getattr(thing, "material", None) is not None else []
    for child in thing.children:
        found += _materials_of(child)
    return found


# ======================================================================== film tones
_FILM = """
    fn film_hash(p: vec2<f32>) -> f32 {
        let q = fract(p * vec2<f32>(0.1031, 0.1030));
        let r = q + dot(q, q.yx + 33.33);
        return fract((r.x + r.y) * r.x);
    }
    @fragment
    fn fs_main(varyings: Varyings) -> @location(0) vec4<f32> {
        let at = vec2<i32>(varyings.position.xy);
        let color = textureLoad(colorTex, at, 0);
        let size = vec2<f32>(textureDimensions(colorTex));
        var c = max(color.rgb, vec3<f32>(0.0));
        let grey = dot(c, vec3<f32>(0.30, 0.55, 0.15));
        c = mix(vec3<f32>(grey), c, 0.95) * vec3<f32>(0.80, 0.81, 0.83);
        // shadows deeper, lights rolled off softly
        c = select(c, c * (0.80 + 0.80 * c), c < vec3<f32>(0.25));
        c = c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14);
        c = mix(c, c * c * (3.0 - 2.0 * c), 0.30);
        let off = (varyings.position.xy - 0.5 * size) / size.x;
        c *= 1.0 - 0.42 * dot(off, off) * 2.0;
        let grain = (film_hash(varyings.position.xy) - 0.5) * 0.012;
        c += grain * sqrt(max(c, vec3<f32>(0.0)));
        return vec4<f32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), color.a);
    }
"""


@lru_cache(maxsize=1)
def film_class():
    """The pass over the finished picture, made on the first use."""
    from pygfx.renderers.wgpu import EffectPass

    class FilmPass(EffectPass):
        wgsl = _FILM

    return FilmPass


# ======================================================================== the camera
_CAMERA = """
    fn camera_light(at: vec2<i32>, size: vec2<i32>) -> vec3<f32> {
        return max(textureLoad(colorTex, clamp(at, vec2<i32>(0), size - 1), 0).rgb,
            vec3<f32>(0.0));
    }
    @fragment
    fn fs_main(varyings: Varyings) -> @location(0) vec4<f32> {
        let at = vec2<i32>(varyings.position.xy);
        let size = vec2<i32>(textureDimensions(colorTex));
        let color = textureLoad(colorTex, at, 0);
        var c = max(color.rgb, vec3<f32>(0.0));
        // crisp, as a camera's picture is: what differs from around it a little more so
        let around = 0.25 * (camera_light(at + vec2<i32>(1, 0), size)
            + camera_light(at - vec2<i32>(1, 0), size) + camera_light(at + vec2<i32>(0, 1), size)
            + camera_light(at - vec2<i32>(0, 1), size));
        c = max(c + 0.35 * clamp(c - around, vec3<f32>(-0.12), vec3<f32>(0.12)), vec3<f32>(0.0));
        // very bright light spreads in the lens
        var glow = vec3<f32>(0.0);
        let turn = 6.2831853 * fract(52.9829189 * fract(dot(varyings.position.xy,
            vec2<f32>(0.06711056, 0.00583715))));
        let wide = 0.035 * f32(size.y);
        for (var i = 0; i < 20; i++) {
            let share = (f32(i) + 0.5) / 20.0;
            let angle = f32(i) * 2.3999632 + turn;
            let away = share * share * wide + 1.5;
            let there = camera_light(at + vec2<i32>(round(
                vec2<f32>(cos(angle), sin(angle)) * away)), size);
            let much = max(there.r, max(there.g, there.b));
            glow += there * smoothstep(0.80, 1.0, much) * (1.0 - share);
        }
        c += 0.16 * glow / 10.0 * (1.0 - c);
        if (u_effect.curve > 0.0) {
            // the darks deeper, the middle a little richer (on what a screen shows)
            var s = pow(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
            let bent = s * s * (3.0 - 2.0 * s);
            s = mix(s, bent, 0.42 * u_effect.curve);
            let grey = dot(s, vec3<f32>(0.30, 0.59, 0.11));
            s = max(mix(vec3<f32>(grey), s, 1.0 + 0.10 * u_effect.curve), vec3<f32>(0.0));
            let off = (varyings.position.xy - 0.5 * vec2<f32>(size)) / f32(size.x);
            s *= 1.0 - 0.22 * u_effect.curve * dot(off, off);
            c = pow(s, vec3<f32>(2.2));
        }
        return vec4<f32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), color.a);
    }
"""


@lru_cache(maxsize=1)
def camera_class():
    """The pass that makes the picture one of a camera's, made on the first use."""
    from pygfx.renderers.wgpu import EffectPass

    class CameraPass(EffectPass):
        uniform_type = dict(EffectPass.uniform_type, curve="f4")
        wgsl = _CAMERA

        def set(self, curve: float) -> None:
            self._uniform_data["curve"] = curve

    return CameraPass


def _street_map(plan):
    """(box, texture) of the streets for the bed's material."""
    import pygfx as gfx

    texels = np.concatenate([plan.road[..., None], plan.paved[..., None], plan.way], axis=2)
    texels[..., :2] = np.clip(texels[..., :2], -20.0, 20.0)
    texels = np.ascontiguousarray(texels, np.float16)
    return plan.box, gfx.Texture(texels, dim=2, colorspace="physical")
