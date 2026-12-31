# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Natural water: the Sea and Harbour looks' surface, what lies round it and shows in it."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pygfx as gfx

from lagoonviz.core import curved, skerries
from lagoonviz.core.data.manager import DisplaySurface
from lagoonviz.core.looks import DEPTHS
from lagoonviz.core.scenery import DETAILS
from lagoonviz.core.weather import WIND
from lagoonviz.render import groves
from lagoonviz.render.cinematic import scene_light
from lagoonviz.render.scene_parts.common import (
    BAND_TEXELS,
    WATER_KINDS,
    _corners,
    _Shown,
    _surface_texcoords,
    _texel_coords,
    _update_buffer,
)

#: how strongly the water has the colours of its depth
DEPTHS_TINT = 0.72
#: how far CFD's white water runs out of its domain, in heights of its waves
FOAM_OUT = 1.6
#: the tile of the foam's pattern on CFD's surface, in heights of its waves
CUT_FOAM_TILE = 1.0
#: and in the window its pictures have no more pixels than this, as wide as the view
LIVE_PIXELS = 1.6e6
#: the Wave basin look: how much wider than the view the picture of what is under water is
BELOW_WIDE = 1.6
#: the height of the waves [m] whose whitecaps are as large as drawn at sea
CAPS_WAVES = 5.0


def _box_of(shown: _Shown, level: float):
    """(low, high) of a water item; of an output without water, whose heights are not
    numbers, where its points are, at the still water ``level``. None without any."""
    if shown.low is not None:
        return shown.low, shown.high
    xy = np.asarray(shown.display.positions)[:, :2]
    xy = xy[np.isfinite(xy).all(axis=1)]
    if not len(xy):
        return None
    return np.array([*xy.min(axis=0), level], float), np.array([*xy.max(axis=0), level], float)


class WaterPart:
    """A part of :class:`SceneRenderer` (module doc)."""

    # ------------------------------------------------------------- the Sea look's water
    @property
    def sea(self) -> bool:
        """The look draws its water as the sea (:mod:`lagoonviz.render.water`)."""
        preset = self.preset
        if preset is None or preset.water != "sea":
            return False
        from lagoonviz.render.water import available

        return available()

    @staticmethod
    def _is_sea(material) -> bool:
        from lagoonviz.render.water import is_water_material

        return is_water_material(material)

    def set_water_time(self, time: float, interval: float | None = None) -> None:
        """The time of the data shown and that between its outputs: the Sea look's
        ripples move with it."""
        self._water_time = (float(time), interval)

    def set_sea_waves(self, waves, made: bool = False) -> None:
        """The waves of the sea around the domain (a
        :class:`~lagoonviz.core.data.sea_waves.SeaWaves`; None: they die out there), and
        whether the run makes waves at its low x."""
        self._sea_waves = waves
        self._waves_come = made

    def set_foam(self, picture) -> None:
        """The white water on the Sea look's water and the spray over it (a FoamPicture,
        None: none)."""
        if self._water is not None:
            seas = [s for _, s in self._seas()]
            if seas:  # (what counts where the water stands over)
                lead = max(seas, key=lambda s: len(s.display.triangles))
                self._water.wet_level = self._water_level(lead)
            self._water.set_foam(picture)
        self._front = picture.front if picture is not None else None
        self._things = picture
        self._lip_of = None  # (the front, and what the water knows of it, are new)
        spray = picture.spray if picture is not None else None
        if self._spray is None and spray is not None and len(spray):
            from lagoonviz.render.spray import SprayView

            self._spray = SprayView()
            self.scene.add(self._spray.group)
        if self._spray is not None:
            from lagoonviz.render.foam_layer import FOAM_AMOUNTS

            item = self.wants_foam()
            item = item if self.sea_options["spray"] else None
            amount = FOAM_AMOUNTS.get(self._shown[item].display.foam, 0.0) if item else 0.0
            shaded = picture.shaded if picture is not None else None
            self._spray.set(spray if amount else None, amount, shaded)

    def set_rotors(self, rotors: list, time: float, step: float | None = None) -> None:
        """The turning rotors of CORAL's helicopters at a time, in the Sea look with the
        spray their jets blow up (:mod:`lagoonviz.render.rotorwash`). ``step``: the time
        from picture to picture."""
        if self.plan or self.two_d:
            rotors = []
        if self._rotors is None:
            if not rotors:
                return
            from lagoonviz.render.rotorwash import RotorView

            self._rotors = RotorView()
            self.scene.add(self._rotors.group)
        wet = bool(rotors) and self.sea and self.sea_options["rotor_wash"]
        sea = self._sea_heights() if wet else None
        eye = self.camera.world.position
        self._rotors.set(rotors, time, step, sea, wet, self.sun_direction, eye)

    def _sea_heights(self):
        """The height of the water drawn at places (n, 2) in it, outside its level; None:
        no water."""
        seas = [s for _, s in self._seas() if s.mesh.visible]
        if not seas:
            return None
        lead = max(seas, key=lambda s: len(s.display.triangles))
        points, level = lead.display.positions, self._water_level(lead)
        trees: list[tuple] = []  # what is asked for first is where all the others are

        def heights(xy: np.ndarray) -> np.ndarray:
            from scipy.spatial import cKDTree

            if not trees:
                low, high = xy.min(axis=0) - 100.0, xy.max(axis=0) + 100.0
                near = points[((points[:, :2] >= low) & (points[:, :2] <= high)).all(axis=1)]
                trees.append((near[:, 2], cKDTree(near[:, :2]) if len(near) >= 4 else None))
            z, tree = trees[0]
            if tree is None:
                return np.full(len(xy), level)
            far, at = tree.query(xy, k=4)
            weights = 1.0 / np.maximum(far, 1e-3) ** 2
            found = (z[at] * weights).sum(axis=1) / weights.sum(axis=1)
            return np.where(far[:, 0] < 20.0, found, level)

        return heights

    def wants_foam(self) -> str | None:
        """The free surface that is drawn as the sea, uncoloured and with foam on (None:
        none is): the item to ask :class:`~lagoonviz.render.foam_layer.FoamLayer` for."""
        if not self.sea or self.plan or self.two_d:
            return None
        from lagoonviz.render.foam_layer import FOAM_AMOUNTS

        more = any(
            self.sea_options[k] > 0
            for k in ("mud", "debris", "people", "cars", "wind_waves", "lips")
        )
        for item_id, shown in self._seas():
            display = shown.display
            white = self._tint(display) < 1 and FOAM_AMOUNTS.get(display.foam)
            if shown.mesh.visible and (white or self.sea_options["wet"] or more):
                return item_id
        return None

    def _sea_material(self):
        from lagoonviz.render.water import WaterView

        if self._water is None:
            self._water = WaterView()
        return self._water.material(self._surroundings())

    def _surroundings(self, fresh: bool = False, quick: bool = False):
        """The cube map of what is around in the look: the background, and what the
        materials mirror. As it was made last, until a ``fresh`` one is asked for
        (:meth:`refresh_surroundings`) or the look or its sky are others; ``quick``: a coarse
        one."""
        from lagoonviz.render.cinematic import (
            MovingSky,
            environment_texture,
            is_heaped,
            sun_key,
            with_sun,
        )

        preset, sun = self.preset, sun_key(self.sky_sun)
        clouds = preset.environment == "clouds"
        # (clouds with a body stand: they take too long to be made for every picture)
        drifts = self.sea_options["clouds"] and not is_heaped(preset.sky)
        if clouds and self.films and (drifts or self.clock_moves):
            preset = with_sun(preset, sun)
            if self._moving_sky is None:
                self._moving_sky = MovingSky(preset)
            self._moving_sky.at(self._water_time[0] if drifts else 0.0, preset)
            return self._moving_sky.texture
        self._moving_sky = None
        what = (preset.name, preset.sky)
        if not fresh and self._sky_made is not None and self._sky_made[0] == what:
            return self._sky_made[1]
        size = preset.sky_size // 4 if quick and clouds else None
        texture = environment_texture(preset.name, size, sun=sun, sky=preset.sky)
        self._sky_made = (what, texture)
        return texture

    def _seas(self) -> list[tuple[str, _Shown]]:
        """The items drawn as the sea."""
        return [
            (item_id, shown)
            for item_id, shown in self._shown.items()
            if isinstance(shown.mesh, gfx.Mesh) and self._is_sea(shown.mesh.material)
        ]

    @staticmethod
    def _is_cut(shown: _Shown) -> bool:
        """CFD's free surface: an iso-surface of its volume."""
        return shown.kind == "iso_surface" and bool(getattr(shown.display, "water", False))

    def _given(self, shown: _Shown) -> bool:
        """The surface is shown as the results have it, with nothing drawn that changes its
        shape: CFD's, and one that shows a variable's colours whole."""
        return self._is_cut(shown) or self._tint(shown.display) >= 1

    def _faces(self, shown: _Shown) -> float:
        """1 where a water item's normals point out of the water, -1 where they point into
        it (:func:`~lagoonviz.render.cut_sea.faces_up`), found once for its surface."""
        if not self._is_cut(shown):
            return 1.0
        from lagoonviz.render.cut_sea import faces_up

        display = shown.display
        known = self._facing_up.get(display.item_id)
        if known is None or known[0] is not display.normals:
            up = faces_up(display.positions, display.normals, display.triangles)
            known = self._facing_up[display.item_id] = (display.normals, up)
        return known[1]

    def _water_level(self, shown: _Shown) -> float:
        """The still water level of a water item as drawn: the one it brings, else the
        middle of its surface."""
        level = getattr(shown.display, "level", None)
        if level is not None and math.isfinite(level):
            return float(level)
        z = shown.display.positions[:, 2]
        z = z[np.isfinite(z)]
        return float(np.median(z)) if len(z) else 0.0

    def _update_around(self, item_id: str) -> None:
        """The sea around a free surface, out to the horizon (3D, the Sea look)."""
        shown = self._shown.get(item_id)
        if (
            shown is None
            or not self.sea
            or self.plan
            or self.two_d
            or not (shown.kind in WATER_KINDS or self._is_cut(shown))
            or not self.sea_options["ocean"]
            or not self._is_sea(getattr(shown.mesh, "material", None))
        ):
            self._remove_around(item_id)
            return
        from lagoonviz.render.cut_sea import SeaAroundCut
        from lagoonviz.render.water import SeaAround

        display = shown.display
        cut = self._is_cut(shown)
        maker, mesh = self._around.get(item_id) or (SeaAroundCut() if cut else SeaAround(), None)
        beds = [s.display.positions for s in self._shown.values() if s.kind == "bathymetry"]
        made = maker(
            display.positions,
            self._as_computed(shown),
            display.normals * self._faces(shown) if cut else display.normals,
            self._water_level(shown),
            beds[0] if beds else None,
            waves=None if self._sea_waves is None else (self._sea_waves, self._water_time[0]),
            whole=display.whole,
            wet=display.wet,
        )
        if made is None:
            self._remove_around(item_id)
            return
        positions, triangles, normals = made
        same = (
            mesh is not None
            and mesh.geometry.indices.data.shape == triangles.shape
            and _update_buffer(mesh.geometry, "positions", positions)
            and _update_buffer(mesh.geometry, "normals", normals)
        )
        if not same:
            if mesh is not None:
                self.scene.remove(mesh)
            geometry = gfx.Geometry(positions=positions, indices=triangles.copy(), normals=normals)
            mesh = gfx.Mesh(geometry, self._sea_material())
            mesh.cast_shadow = False
            mesh.receive_shadow = True
            self.scene.add(mesh)
        mesh.visible = shown.mesh.visible
        self._around[item_id] = (maker, mesh)

    def _remove_around(self, item_id: str) -> None:
        _, mesh = self._around.pop(item_id, (None, None))
        if mesh is not None:
            self.scene.remove(mesh)

    def _prepare_water(self, renderer, replaced=()) -> None:
        """The Sea look, before a draw: the pictures of what the water mirrors and of
        what is seen through it, the ripples of the time, and the water's settings."""
        seas = [(i, s) for i, s in self._seas() if s.mesh.visible]
        if not seas or not self.sea or self._water is None:
            return
        from lagoonviz.core.rollers import period
        from lagoonviz.render import water
        from lagoonviz.render.sky import lamps as sky_lamps

        # the largest surface leads: its level, waves and grid are the water's
        lead = max((s for _, s in seas), key=lambda s: len(s.display.triangles))
        level = self._water_level(lead)
        positions = lead.display.positions
        z = positions[:: max(len(positions) // 20000, 1), 2]
        z = z[np.isfinite(z)]
        cell = water.cell_size(positions, lead.display.triangles)
        tile = water.ripple_tile(cell)
        if self.preset.river is not None:  # no wind sea there: shorter ones
            tile = min(tile, water.RIVER_TILE_MOST)
        self._water.set_ripples(water.ripple_time(*self._water_time, tile), tile)
        caps = self.sea_options["whitecaps"] if self._foam_of(lead) > 0 else 0.0
        if caps:
            self._water.set_whitecaps(water.film_time(*self._water_time))
        waves = 0.0 if self._is_cut(lead) else float(self._water.waves or 0.0)
        parts = curved.parts(cell, waves, len(lead.display.triangles))
        wind = 0.0 if self._given(lead) else float(self.sea_options["wind_waves"])
        # (the waves of the wind and crests that turn over are drawn with all of them)
        if parts > 1 and not wind > 0 and not self._water.formed:
            parts = curved.seen(parts, self._bent_seas(seas), *self._pixels_at(renderer))
        for mesh in (*(s.mesh for _, s in seas), *(m for _, m in self._around.values() if m)):
            mesh.material.parts = parts
        blown = self._water.set_wind_waves(
            wind,
            *self._water_time,
            cell / parts,
        )
        boxes = [box for _, s in seas if (box := _box_of(s, level)) is not None]
        if not boxes:
            return  # (points nowhere: nothing to draw)
        low, high = np.min([b[0] for b in boxes], 0), np.max([b[1] for b in boxes], 0)
        extent = max(float(np.ptp([low[:2], high[:2]], axis=0).max()), 1e-6)

        others = [
            s
            for s in self._shown.values()
            if (s.mesh.visible or any(s.mesh is m for m in replaced))
            and s.low is not None
            and not self._is_sea(s.mesh.material)
        ]
        scenery = self.scenery if self.scenery is not None and self.scenery.group.visible else None
        top = max(scenery.measure(), level) if scenery is not None else level
        if scenery is not None:
            scenery.look_from(*_sight(self.camera, renderer.logical_size))
        self._focus_shadow(renderer, level)
        beds = [s.low[2] for s in others if s.kind == "bathymetry"]
        depth = max(level - float(min(beds)), 1e-3 * extent) if beds else 0.1 * extent
        clear = min(water.CLEAR_SHARE * depth, water.CLEAR_MOST)
        over = level + 0.02 * max(float(np.ptp(z)) if len(z) else 0.0, 1e-3 * extent)
        mirrors = any(s.high[2] > over for s in others) or top > over
        mirrors = mirrors or self._hall is not None  # (the basin's edge and what stands on it)
        river = self.preset.river
        deep, light = water.water_colours(self.preset.water_color)
        if river is not None:
            deep, light = np.array(river[0]), np.array(river[1])
            clear = min(clear, river[3])
        absorb = water.ABSORB if river is None else water.RIVER_ABSORB
        mud = float(self.sea_options["mud"])
        if mud > 0:  # brown, and one hardly sees into it
            much = mud**0.5
            deep = deep + (np.array(water.MUD) - deep) * much
            light = light + (np.array(water.MUD) * 1.25 - light) * much
            absorb = absorb + (np.array((1.0, 1.0, 1.0)) - absorb) * much
            clear = clear * (water.MUD_CLEAR / max(clear, water.MUD_CLEAR)) ** much
        colour, strength, tint, around = scene_light(self.preset)
        # (the view stops down for a high sun, a harbour's water with it; the sea does not)
        stop = 1.0 if river is None else self.preset.exposure
        sun = np.asarray(colour) ** 2.2 * strength / self.preset.sun * stop
        # the light in the water: the sun's and the sky's, 1 in the look's own light
        sky_light = np.asarray(tint) ** 2.2 * around / self.preset.ambient * stop
        dull = 0.45 * (1.0 - min(strength / self.preset.sun, 1.0))  # grey under clouds
        deep, light = (c + (float(np.mean(c)) - c) * dull for c in (deep, light))
        daylight = 0.55 * sun * max(self.sun_direction[2], 0.0) ** 0.3 / 0.7625 + 0.45 * sky_light
        wave_height = max(4.0 * float(np.std(z)) if len(z) else 0.0, 0.04 * tile)
        haze = water.HAZE_EXTENTS * extent
        if self.preset.haze is not None:
            haze = min(haze, max(self.preset.haze, 3.0 * extent))
        alpine = scenery.alpine if scenery is not None else (0.0, 0.0)
        if alpine[0] > 0:  # one mountain behind the other, each paler
            haze = max(haze, water.MOUNTAIN_HAZE)
            if not self.sea_options["grass"]:
                alpine = (1.0, alpine[1])  # nothing but rock
        if self.indoors:
            haze = 1.0e9
        weather = self._weather()
        if weather.sight is not None:
            haze = min(haze, weather.sight)
        beat = math.fmod(groves.wind_time(*self._water_time), 1024.0)
        falls = 0.0 if weather.snows else min(weather.rain, 1.5)
        winter, autumn = (float(weather.season == s) for s in ("winter", "autumn"))
        open_sky = self._open_sky(level)
        box, shore = self._shore_map(lead)
        woods = float(scenery is not None and scenery.shown("trees") is not None)
        solid = [(s.mesh, self._grass_from(s, depth, alpine[0] > 0)) for s in others]
        solid += [(mesh, 0.0) for mesh in self._stand.values()]
        net = self._light_net(lead, [m for m, _ in solid], scenery)
        streets = scenery.street_map if scenery is not None else None
        sandy = [s.mesh for s in others if self._is_sand(s)]
        for mesh, grass_from in solid:
            material = getattr(mesh, "material", None)
            if hasattr(material, "from_the_sea"):
                paved = streets is not None and any(mesh is m for m in sandy)
                material.set_streets(*(streets if paved else (0.0, None)))
                material.shore = shore
                material.set_wet(self._water.wet_box, self._water.wet)
                open_sky.put(material)
                material.set(
                    has_sea=1.0,
                    shore_box=box,
                    sea_level=level,
                    wave_reach=0.25 * wave_height,
                    haze=haze,
                    from_water=(*(0.45 * light * daylight), 1.0),
                    grass_from=grass_from,
                    weathering=float(self.sea_options["weathering"]),
                    alpine=alpine if grass_from > 0 else (0.0, 0.0),
                    trees=woods,
                    weather=(falls, winter, autumn, beat),
                    mud=mud,
                    **net,
                )
                if self._hall is not None and any(mesh is m for m in sandy):
                    material.set(detail=float(DETAILS["tiles"]))
        if scenery is not None:
            green = max((self._grass_from(s, depth, alpine[0] > 0) for s in others), default=0.0)
            for material in scenery.materials:
                rocky = getattr(material, "is_skerry", False)
                material.set_wet(self._water.wet_box, self._water.wet)
                open_sky.put(material)
                material.set(
                    has_sea=1.0,
                    shore_box=box,  # (the ground's pattern goes on from the domain's)
                    sea_level=level,
                    wave_reach=0.25 * wave_height,
                    haze=haze,
                    from_water=(*(0.45 * light * daylight), 1.0),
                    grass_from=green if getattr(material, "is_land", False) else 0.0,
                    alpine=alpine if getattr(material, "is_land", False) else (0.0, 0.0),
                    trees=woods,
                    weather=(falls, winter * float(material.takes_snow), autumn, beat),
                    mud=mud * float(material.takes_snow),
                    **net,
                )
                if rocky:
                    tufts = skerries.TREE_LINE if self.sea_options["grass"] else 1.0
                    material.set(grass_from=skerries.GRASS_FROM, alpine=(tufts, skerries.SNOW_LINE))
            if not self.indoors:
                self._light_lamps([m for m, _ in solid], level)
        if self._spray is not None:
            self._spray.light(self.sun_direction, 0.55 * sun, 0.42 * sky_light)
        if self._rotors is not None:
            self._rotors.wash.light(self.sun_direction, 0.55 * sun, 0.42 * sky_light)
        hidden = self._hide_for_pictures()
        shows = bool(others) or (scenery is not None and scenery.hall is not None)
        for group in scenery.shell if scenery is not None else ():
            group.visible = False  # (the water has them of its own)
            hidden.append(group)
        under = [getattr(mesh, "material", None) for mesh, _ in solid]
        under += scenery.materials if scenery is not None else []
        under = [m for m in under if hasattr(m, "from_the_sea")]
        try:
            values = self._water.prepare(
                renderer,
                self.camera,
                self.scene,
                level,
                mirrors,
                shows,
                under,
                BELOW_WIDE if self._hall is not None else 1.0,
                0.5 * wave_height,
                self._hall is not None,
                LIVE_PIXELS if self._hall is not None and self.live else None,
            )
        finally:
            for thing in hidden:
                thing.visible = True
        values.update(
            deep=(*deep, 1.0),
            scatter=(*light, 1.0),
            absorb=(*(absorb / clear), 1.0 / clear),
            sun_direction=(*self.sun_direction, 0.0),
            sun_color=(*sun, stop / self.preset.exposure),
            daylight=(*daylight, 1.0),
            level=level,
            wave_height=wave_height,
            ripple_tile=tile,
            ripple_slope=self.sea_options["ripples"]
            * water.ripple_slope(tile)
            * (1.0 + 0.8 * weather.storm)
            * (river[2] if river is not None else 1.0),
            still=0.0 if river is None else 1.0,
            lamps=sky_lamps(self.preset.sky, self.sky_sun) if scenery is not None else 0.0,
            haze=haze,
            mirror_height=max([s.high[2] - level for s in others] + [top - level]),
            relief=water.relief_gain(
                lead.display.normals, self._water.wind_waves.slope if blown[0] > 0 else 0.0
            ),
            wind_waves=blown,
            shelter_box=self._water.shelter_box,
            form=float(self._water.formed),
            foam_box=self._water.foam_box,
            foam_amount=max(self._foam_amount(lead), 0.05 if caps else 0.0),
            caps_amount=caps,
            caps_tile=self._caps_tile(lead),
            foam_tile=self._foam_tile(lead, tile),
            foam_drift=self._water.foam_drift,
            weather=(falls, weather.storm if river is None else 0.0, beat, 0.0),
            wind=WIND,
            mud=mud,
        )
        if self._hall is not None:
            from lagoonviz.render.basin import room, spread

            under_, over_, tall = self._things_in_basin(others, level)
            values.update(hall_even=spread(self.sea_options["soft_light"]))
            values.update(room(self._hall), things=under_, stands=over_, mirror_height=tall)
        self._draw_rain(renderer, weather, sky_light)
        wakes, places = self._wakes(cell)
        values.update(places)
        winds = self._water.wind, self._water.shelter, self._water.form
        around = [mesh.material for _, mesh in self._around.values() if mesh is not None]
        if self._roller is not None:
            waves = max(float(self._water.waves), 1e-3)
            share = min(float(self.sea_options["foam"]), 1.0)  # (they shrink with the foam)
            values_of_roller = values | {"roller": waves, "wake_gone": (0.0, 0.0)}
            values_of_roller["foam_amount"] = share
            self._roller.material.pictures(*self._water.pictures)
            self._roller.material.winds(*winds)
            self._roller.material.wakes(self._water.front, wakes[1])
            open_sky.put(self._roller.material)
            self._roller.material.set(**values_of_roller)
        if self._lip is not None:
            waves = max(float(self._water.waves), 1e-3)
            white = min(float(self.sea_options["foam"]), 1.0) * float(self._foam_of(lead) > 0)
            self._lip.material.pictures(*self._water.pictures)
            self._lip.material.winds(*winds)
            open_sky.put(self._lip.material)
            self._lip.material.set(
                **values
                | {
                    "form": 0.0,
                    "lip": (waves, period(waves), white, 0.0),
                    "wake_gone": (0.0, 0.0),
                    "has_below": 0.0,
                    "weather": (0.0, 0.0, 0.0, 0.0),
                }
            )
        for material in (*(s.mesh.material for _, s in seas), *around):
            material.pictures(*self._water.pictures)
            material.winds(*winds)
            material.wakes(*wakes)
            open_sky.put(material)
            material.set(**values)
        if self._is_cut(lead):  # (CFD's domain is narrow: its white water ends at its sides)
            for material in around:
                material.set(foam_out=FOAM_OUT * wave_height, cut=1.0, bed_box=self._bed_box(lead))
        if scenery is not None and scenery.ground is not None and river is None:
            turn = math.fmod(water.film_time(*self._water_time), 6.3 * 64) / 6.3 * 2 * math.pi
            for material in around:
                material.set(wash=(float(np.clip(0.55 * wave_height, 0.25, 1.6)), turn))
        for _, shown in seas:
            shown.mesh.material.set(
                tint=self._tint(shown.display),
                lines=self._lines_of(shown.display),
                faces=self._faces(shown),
                cut=float(self._is_cut(shown)),
                bed_box=self._bed_box(shown),
            )

    def _bent_seas(self, seas) -> list:
        """How the water bends from triangle to triangle, that around the domain too (kept
        while the same water is shown)."""
        drawn = [(s.display.positions, s.display.triangles, s.display.normals) for _, s in seas]
        for _, mesh in self._around.values():
            if mesh is not None and mesh.visible:
                g = mesh.geometry
                drawn.append((g.positions.data, g.indices.data, g.normals.data))
        # (the buffers of the sea around are written again in place: its water's time tells)
        what = [id(array) for arrays in drawn for array in arrays], self._water_time
        if self._bent is None or self._bent[0] != what:
            self._bent = what, [curved.bends(*arrays) for arrays in drawn], drawn
        return self._bent[1]

    def _pixels_at(self, renderer) -> tuple[float, np.ndarray | None]:
        """How many pixels 1 m has at 1 m from the eye, and where that is (None: seen in
        parallel, 1 m is as large everywhere)."""
        self.camera.set_view_size(*renderer.logical_size)
        projection = np.asarray(self.camera.projection_matrix, np.float64)
        per_metre = 0.5 * max(int(renderer.physical_size[1]), 1) * abs(projection[1, 1])
        if projection[3, 2] == 0.0:
            return per_metre, None
        return per_metre, np.asarray(self.camera.world.position, np.float64)

    def _things_in_basin(self, others: list, level: float) -> tuple:
        """Where in the basin's water something is, where something stands over it (boxes: x, y,
        x, y; the water's shader looks for things there only), and how high over the level."""
        unit, near = self._hall.unit, 0.05 * self._hall.unit
        under, over, top = [], [], 0.0
        for shown in others:
            low, high = shown.low, shown.high
            if shown.kind == "bathymetry":
                land = self._land_of(shown, level + 0.02 * unit)
                if land is not None:
                    over.append(land)
                    top = max(top, float(high[2]) - level)
                continue
            box = (*low[:2], *high[:2])
            if low[2] < level:
                under.append(box)
            if high[2] > level:
                over.append(box)
                top = max(top, float(high[2]) - level)
        if self._gauge_places is not None:
            box = (*self._gauge_places.min(axis=0), *self._gauge_places.max(axis=0))
            under.append(box)
            over.append(box)
            top = max(top, (self._hall.decks + 0.25) * unit)

        def all_of(boxes) -> tuple[float, ...]:
            if not boxes:
                return (0.0, 0.0, -1.0, -1.0)
            b = np.array(boxes, float)
            return (*(b[:, :2].min(axis=0) - near), *(b[:, 2:].max(axis=0) + near))

        return all_of(under), all_of(over), max(top, 0.1 * unit)

    def _land_of(self, bed: _Shown, level: float):
        """The box of what of the bed is higher than ``level``, None without any (kept while
        the same bed is shown)."""
        points = bed.display.positions
        if self._land is None or self._land[0] is not points or self._land[1] != level:
            high = points[points[:, 2] > level, :2]
            box = (*high.min(axis=0), *high.max(axis=0)) if len(high) else None
            self._land = points, level, box
        return self._land[2]

    def _light_net(self, lead: _Shown, meshes: list, scenery) -> dict:
        """The Wave basin look: the net of light that the surface throws on what is under it,
        put to the materials of all that is solid; their settings for it."""
        if self._hall is None:
            return {"hall": (0.0,) * 4, "net": (0.0,) * 4}
        from lagoonviz.render.basin import LightNet, light_in_water, room

        out = {"hall": room(self._hall)["hall"], "net": (0.0, 0.0, 0.0, 1.0)}
        if not self.sea_options["caustics"]:
            return out
        if self._net is None:
            self._net = LightNet()
        display = lead.display
        slopes = curved.slopes(display.normals * self._faces(lead))
        texture = self._net.at(display.positions, slopes, display.wet, self._is_cut(lead))
        if texture is None:
            return out
        materials = [getattr(mesh, "material", None) for mesh in meshes]
        materials += scenery.materials if scenery is not None else []
        for material in materials:
            if hasattr(material, "from_the_sea"):
                material.glow = texture
                material.set(lamps=0.0, glow_box=self._net.box)
        x, y, z = light_in_water()
        return out | {"net": (1.0, x / z, y / z, 1.0 / z)}

    def _bed_box(self, shown) -> tuple[float, float, float, float]:
        """The sides of a CFD domain that lies in the open sea, (corner, size); zeros: none."""
        ocean = any(mesh is not None and mesh.visible for _, mesh in self._around.values())
        if not ocean or not self._is_cut(shown) or shown.low is None:
            return (0.0, 0.0, 0.0, 0.0)
        low, high = np.asarray(shown.low, float), np.asarray(shown.high, float)
        return (*map(float, low[:2]), *map(float, high[:2] - low[:2]))

    def _open_sky(self, level: float):
        """The shadows of the land round the results and of the clouds, for this draw."""
        from lagoonviz.render.open_sky import OpenSky
        from lagoonviz.render.sky import hours

        if self._open is None:
            self._open = OpenSky()
        scenery = self.scenery if self.scenery is not None and self.scenery.group.visible else None
        sun = self.sun_direction
        kind = max(hours(self.preset.sky, self.sky_sun), key=lambda one: one[2])[0]
        # (after sunset nothing throws one, but the moon)
        by_day = kind.gone < 1 and self.preset.sky != "night"
        maps = scenery.light_maps(sun) if scenery is not None and by_day else None
        self._open.set_land(maps, level)
        dark = 0.72 * min(kind.thick, 1.0) * (1.0 - kind.gone) * (0.6 if kind.moon else kind.sun)
        dark = dark if self.sea_options["cloud_shadows"] else 0.0
        drift = self._moving_sky.drift if self._moving_sky is not None else (0.0, 0.0)
        self._open.set_clouds(self.preset.sky, sun, dark if by_day else 0.0, drift)
        return self._open

    def _light_lamps(self, meshes: list, level: float) -> None:
        """The scenery's lamps, lit after sunset, and what they throw on all that is solid."""
        from lagoonviz.render import solids
        from lagoonviz.render.sky import lamps as sky_lamps

        lit = sky_lamps(self.preset.sky, self.sky_sun)
        self.scenery.set_lamps(lit)
        made = self.scenery.glow(level)
        materials = [getattr(mesh, "material", None) for mesh in meshes]
        materials = [m for m in materials if hasattr(m, "from_the_sea")]
        for material in (*self.scenery.materials, *materials):
            if made is None:
                material.glow = solids.no_glow()
                material.set(lamps=lit)
            else:
                material.glow = made[1]
                material.set(lamps=lit, glow_box=made[0], glow_top=made[2])

    @staticmethod
    def _is_sand(shown: _Shown) -> bool:
        """The bed drawn as ground, not in the colours of a result."""
        display = shown.display
        return shown.kind == "bathymetry" and display.values is None and not display.solid

    def _grass_from(self, shown: _Shown, depth: float, rocky: bool = False) -> float:
        """How high over the still water an item gets green (0: never): the bed drawn as
        sand, above a beach whose height goes with the water's depth, so a time has one
        picture and a flume a small beach. ``rocky``: on a coast with mountains, whether
        grass is wanted or not."""
        from lagoonviz.render import solids

        if not (self.sea_options["grass"] or rocky) or not self._is_sand(shown):
            return 0.0
        # (nor where the run's waves come up to)
        waves = self._water.waves if self._water is not None else 0.0
        return max(solids.BEACH_SHARE * depth, min(solids.BEACH_WAVES * waves, 0.4 * depth))

    def _shore_map(self, lead: _Shown):
        """Where the results have water, for what gets wet (made again when it changes)."""
        from lagoonviz.render import solids

        made = self._shore
        triangles = self._as_computed(lead)
        if made is None or made[0] is not triangles:
            box, near = solids.shore(lead.display.positions, triangles)
            texture = gfx.Texture(near, dim=2, colorspace="physical")
            made = self._shore = (triangles, box, texture)
        return made[1:]

    def _foam_tile(self, lead: _Shown, ripples: float) -> float:
        """The size of the foam's pattern [m], with that of the ripples' tile; on CFD's fine
        cells, which resolve the breaker itself, with the height of its waves."""
        from lagoonviz.render import water

        size = water.FOAM_SHARE * ripples
        if self._is_cut(lead):
            size = max(size, CUT_FOAM_TILE * float(self._water.waves or 0.0))
        return min(size, water.FOAM_TILE_MOST)

    def _caps_tile(self, lead: _Shown) -> float:
        """The size of the whitecaps' tile [m]: caps metres wide belong to waves of some metres;
        round a CFD domain with lower ones they are smaller."""
        from lagoonviz.render import water

        waves = float(self._water.waves or 0.0)
        if not self._is_cut(lead) or not waves > 0:
            return water.CAPS_TILE
        return water.CAPS_TILE * float(np.clip(waves / CAPS_WAVES, 0.02, 1.0))

    def _foam_amount(self, lead: _Shown) -> float:
        """How much foam is drawn: as the item has it, and the look's own share of it."""
        return self._foam_of(lead) * float(self.sea_options["foam"])

    def _foam_of(self, lead: _Shown) -> float:
        from lagoonviz.render.foam_layer import FOAM_AMOUNTS

        if not self._water.has_foam or self._tint(lead.display) >= 1:
            return 0.0
        return FOAM_AMOUNTS.get(getattr(lead.display, "foam", ""), 0.0)

    def _tint(self, display: DisplaySurface) -> float:
        """How much of its variable's colour the realistic water has: none (0) to all (1)."""
        if display.values is None:
            return 0.0
        if display.variable == DEPTHS:
            return DEPTHS_TINT if self._deep else 0.0
        amount = float(self.sea_options["results"])
        return amount if amount > 0 or display.default_colours else 1.0

    def _lines_of(self, display: DisplaySurface) -> tuple[float, float]:
        """The contour lines on the realistic water: how many over the colour texture, and
        where on it the first is; (0, 0) for none."""
        from lagoonviz.core.plotting import nice_step

        span = float(display.vmax) - float(display.vmin)
        if display.values is None or not self.sea_options["lines"] or not span > 0:
            return 0.0, 0.0
        step = nice_step(span, 10)
        first = math.ceil(display.vmin / step) * step
        ends = _texel_coords(
            np.array([0.0, 1.0]), display.colormap, BAND_TEXELS if display.bands else None
        )
        long = float(ends[1] - ends[0])
        return span / step / long, float(ends[0]) + (first - display.vmin) / span * long

    def _hide_for_pictures(self) -> list:
        """Hide all but the solid things of the scene (the water, the background, lines
        drawn over the data, labels), for the water's pictures. Returns what to show
        again."""
        kept = [self.ambient, self.sun, self.camera, self.content, self.headlamp]
        kept += self._stand.values()  # the bed's sides
        kept += [self.scenery.group] if self.scenery is not None else []
        hidden = [
            thing
            for thing in self.scene.children
            if thing.visible and not any(thing is k for k in kept)
        ]
        hidden += [s.mesh for _, s in self._seas() if s.mesh.visible]
        for thing in hidden:
            thing.visible = False
        return hidden

    def _draw_lips(self) -> None:
        """The overturning crests of the waves (:mod:`lagoonviz.core.lips`)."""
        from lagoonviz.core.lips import Lips, lips
        from lagoonviz.core.rollers import Front

        thrown = self._things.thrown if self._things is not None else None
        seas = [s for _, s in self._seas() if s.mesh.visible]
        wanted = self.sea and not self.plan and not self.two_d and self.sea_options["lips"]
        lead = max(seas, key=lambda s: len(s.display.triangles)) if seas else None
        if not wanted or lead is None or self._given(lead) or not thrown:
            self._lip_of = None
            if self._lip is not None or (self._water is not None and self._water.formed):
                self._set_lip(None)
                self._front = self._things.front if self._things is not None else None
                if self._front is not None:  # (as the results have it)
                    self._water.set_front(self._front.field)
            return
        key = self._things, lead.display.positions
        if self._lip_of is not None and all(a is b for a, b in zip(self._lip_of, key, strict=True)):
            return
        self._lip_of = key
        picture = self._things
        made: Lips | None = lips(
            self._heights_on(picture, lead.display),
            picture.low,
            picture.size,
            thrown[1],
            self._water.waves,
            thrown[0],
            self._cell_of(lead),
        )
        self._set_lip(made)
        self._water.set_form(made.form if made is not None else None)
        self._front = picture.front
        if made is None:
            if self._front is not None:
                self._water.set_front(self._front.field)
            return
        # no white water tumbles down a front that is hollow; it does where the sheet comes down
        field = made.landing if picture.front is None else picture.front.field.copy()
        if picture.front is not None:
            field[..., 0] *= 1.0 - made.form[..., 1]
            more = made.landing[..., 0] > field[..., 0]
            field[more] = made.landing[more]
        self._front = Front(picture.low, picture.size, field)
        self._water.set_front(field)

    def _set_lip(self, made) -> None:
        if self._lip is not None:
            self.scene.remove(self._lip)
        self._lip = None
        if made is None:
            self._water.set_form(None)
        elif len(made.triangles):
            geometry = gfx.Geometry(
                positions=made.points,
                normals=made.normals,
                indices=made.triangles,
                sheet=made.sheet,
                ride=made.ride,
            )
            self._lip = gfx.Mesh(geometry, self._sea_material())
            self._lip.cast_shadow = self._lip.receive_shadow = True
            self.scene.add(self._lip)

    def _heights_on(self, picture, display) -> np.ndarray:
        """The heights of the water drawn, over the foam's canvas; NaN where it is dry."""
        from lagoonviz.render.wetness import weights

        points, wet = display.positions, display.wet
        kept, shape = self._on_canvas, picture.density.shape
        if (
            kept is None
            or kept[1] != (picture.low, picture.size, shape)
            or not np.array_equal(kept[0], points[:, :2], equal_nan=True)
        ):
            canvas = SimpleNamespace(
                low=np.asarray(picture.low), cell=picture.size[0] / shape[1], shape=shape
            )
            made = weights(canvas, points)
            kept = self._on_canvas = points[:, :2].copy(), (picture.low, picture.size, shape), *made
        cells, shares = kept[2:]
        there = np.isfinite(points).all(axis=1)
        there = there if wet is None else there & wet
        much = shares @ there.astype(np.float32)
        # from each point near on along the water's slope there: no steps between those of a
        # coarse grid
        xy = np.where(there[:, None], points[:, :2] - np.asarray(picture.low), 0.0)
        rise = np.where(there[:, None], curved.slopes(display.normals), 0.0)
        rows, columns = np.divmod(cells, shape[1])
        cell = picture.size[0] / shape[1]
        z = shares @ (np.where(there, points[:, 2], 0.0) - (rise * xy).sum(axis=1))
        z += cell * (columns + 0.5) * (shares @ rise[:, 0])
        z += cell * (rows + 0.5) * (shares @ rise[:, 1])
        out = np.full(shape, np.nan, np.float32)
        out.flat[cells] = np.where(much > 0.5, z / np.maximum(much, 1e-9), np.nan)
        return out

    def _draw_rollers(self) -> None:
        """The rollers on the crests that break (:mod:`lagoonviz.core.rollers`)."""
        from lagoonviz.core.rollers import roller

        made, seas = None, [s for _, s in self._seas() if s.mesh.visible]
        wanted = self.sea and not self.plan and not self.two_d and self.sea_options["rollers"]
        if wanted and self._front is not None and seas and self._water is not None:
            lead = max(seas, key=lambda s: len(s.display.triangles))
            # (CFD's surface folds over itself where it breaks: nothing to heap on it)
            if self._foam_amount(lead) > 0 and not self._is_cut(lead):
                geometry, waves = lead.mesh.geometry, self._water.waves
                time = groves.wind_time(*self._water_time) % 1024.0
                key = (self._front, time, lead.display.triangles)
                if self._roller_of is not None and all(
                    a is b or (i == 1 and a == b)
                    for i, (a, b) in enumerate(zip(self._roller_of, key, strict=True))
                ):
                    made = self._roller
                    if made is not None:
                        made.visible = True
                    return
                self._roller_of = key
                shape = roller(
                    geometry.positions.data,
                    geometry.normals.data * self._faces(lead),
                    geometry.indices.data,
                    self._front,
                    waves,
                    time,
                    self._cell_of(lead),
                )
                if shape is not None:
                    made = gfx.Mesh(
                        gfx.Geometry(positions=shape[0], normals=shape[1], indices=shape[2]),
                        self._sea_material(),
                    )
                    made.cast_shadow, made.receive_shadow = False, True
        if made is None:
            self._roller_of = None
        if self._roller is not None:
            self.scene.remove(self._roller)
        self._roller = made
        if made is not None:
            self.scene.add(made)

    def _cell_of(self, lead: _Shown) -> float:
        """The size of a water item's cells, measured once for a grid."""
        from lagoonviz.render.water import cell_size

        positions, triangles = lead.display.positions, lead.display.whole
        triangles = lead.display.triangles if triangles is None else triangles
        key = (lead.display.item_id, len(positions), len(triangles))
        if self._cells is None or self._cells[0] != key:
            self._cells = (key, cell_size(positions, triangles))
        return self._cells[1]

    def _draw_rain(self, renderer, weather, sky_light) -> None:
        """What falls round the camera."""
        if self._rain is None:
            if weather.rain <= 0:
                return
            from lagoonviz.render.rain import RainView

            self._rain = RainView()
            self.scene.add(self._rain.group)
        eye, _, half = _sight(self.camera, renderer.logical_size)
        falls = weather.rain > 0 and half < 1.5
        self._rain.group.visible = falls
        if falls:
            pixel = 2.0 * math.tan(half) / max(renderer.logical_size[0], 1)
            time = groves.wind_time(*self._water_time)
            self._rain.set(weather, eye, time, sky_light, pixel)

    def _as_computed(self, shown: _Shown) -> np.ndarray:
        """The triangles of a water item where the results have water."""
        for raw, made in self._laid.values():
            if made is shown.display or made.triangles is shown.display.triangles:
                return raw.triangles
        return shown.display.triangles

    def _lay_shore(self) -> None:
        """The Sea and Harbour looks: the free surface goes on level to the land
        (:mod:`lagoonviz.core.shoreline`)."""
        if not self.sea or self.plan or self.two_d:
            return
        from lagoonviz.core import shoreline

        beds = [s.display.positions for s in self._shown.values() if s.kind == "bathymetry"]
        for item_id, shown in self._seas():
            display = shown.display
            if display is None or display.wet is None or display.whole is None:
                self._laid.pop(item_id, None)
                continue
            known = self._laid.get(item_id)
            if known is not None and known[1].triangles is display.triangles:
                continue  # (it is)
            if self._ground is None:
                self._ground = shoreline.Ground()
            ground = self._ground(display.positions, beds[0]) if beds else None
            points, normals, triangles = shoreline.laid(
                display.positions, display.normals, display.whole, display.wet, ground
            )
            made = replace(display, positions=points, normals=normals, triangles=triangles)
            geometry = shown.mesh.geometry
            _update_buffer(geometry, "positions", points)
            _update_buffer(geometry, "normals", normals)
            if not _update_buffer(geometry, "indices", triangles):
                continue
            shown.triangles = triangles  # (what the buffer has: the next one is another)
            shown.display = made
            self._laid[item_id] = (display, made)

    def _colour_depths(self) -> None:
        """The water's depth over the bed as its colours, where these are asked for."""
        from lagoonviz.core import shoreline

        if not self.sea or not self.sea_options["depths"]:
            self._deep.clear()
            return
        beds = [s.display.positions for s in self._shown.values() if s.kind == "bathymetry"]
        for item_id, shown in self._seas():
            display = shown.display
            if display is None or display.variable != DEPTHS or not beds:
                self._deep.pop(item_id, None)
                continue
            made = (display.positions, beds[0], display.vmax)
            known = self._deep.get(item_id)
            if (
                known is not None
                and known[2] == made[2]
                and all(known[k] is made[k] for k in (0, 1))
            ):
                continue
            if self._ground is None:
                self._ground = shoreline.Ground()
            deep = display.positions[:, 2] - self._ground(display.positions, beds[0])
            values = np.nan_to_num(np.maximum(deep / display.stretch, 0.0)).astype(np.float32)
            texels = _surface_texcoords(replace(display, values=values))
            _update_buffer(shown.mesh.geometry, "texcoords", texels)
            self._deep[item_id] = made

    def _close_dents(self) -> None:
        """The Sea and Harbour looks: SFLOW's surface goes on under ships at the level around
        them (:mod:`lagoonviz.core.hull_dents`)."""
        if not self.sea:
            return
        bodies = [
            s.display
            for s in self._shown.values()
            if s.kind == "body" and s.display is not None and len(s.display.triangles)
        ]
        for item_id, shown in self._seas():
            if shown.display is None or not shown.display.pressed or not bodies:
                continue
            raw, closed, by = self._dents.get(item_id, (None, None, ()))
            if shown.display is not closed:
                raw = shown.display
            elif len(by) == len(bodies) and all(a is b for a, b in zip(by, bodies, strict=True)):
                continue
            from lagoonviz.core import hull_dents
            from lagoonviz.render.water import cell_size

            level = self._water_level(shown) if raw.level is None else raw.level
            made = hull_dents.filled(
                raw.positions,
                raw.normals,
                [(b.positions, b.triangles) for b in bodies],
                level,
                cell_size(raw.positions, raw.triangles),
                raw.values,
            )
            now = raw
            if made is not None:
                now = replace(raw, positions=made[0], normals=made[1], values=made[2])
            if now is not shown.display:
                geometry = shown.mesh.geometry
                _update_buffer(geometry, "positions", now.positions)
                _update_buffer(geometry, "normals", now.normals)
                if now.values is not None:
                    _update_buffer(geometry, "texcoords", _surface_texcoords(now))
                shown.low, shown.high = _corners(now.positions)
                shown.display = now
                self._update_around(item_id)
            self._dents[item_id] = (raw, now, tuple(bodies))

    def set_forces(self, arrows) -> None:
        """The forces on floating bodies at the time shown (lagoonviz.core.force_arrows)."""
        if self._forces is None:
            if not arrows:
                return
            from lagoonviz.render.forces import ForceArrows

            self._forces = ForceArrows()
            self.scene.add(self._forces.group)
        self._forces.wanted = list(arrows)

    def wants_forces(self) -> bool:
        return self.sea and bool(self.sea_options["forces"]) and not self.plan and not self.two_d

    def wants_ship_waves(self) -> float | None:
        """The still water level where the look draws ships' waves (else None): for
        :class:`lagoonviz.core.ship_waves.Ships`."""
        if not self.sea or not self.sea_options["wake"] or self.plan or self.two_d:
            return None
        seas = [s for _, s in self._seas() if s.mesh.visible]
        if not seas:
            return None
        return self._water_level(max(seas, key=lambda s: len(s.display.triangles)))

    def set_ship_waves(self, ships) -> None:
        """The ships under way at the time shown (lagoonviz.core.ship_waves.Moving)."""
        self._under_way = list(ships)

    def _wakes(self, cell: float) -> tuple[tuple, dict]:
        """The maps of the waves behind the ships under way, for a grid of ``cell`` metres."""
        from lagoonviz.core.ship_waves import pattern

        ships = []
        if self._under_way and self.sea_options["wake"]:
            scenery = self._surroundings_of()
            # the largest two (their maps are made once, beside the window)
            for k, ship in enumerate(sorted(self._under_way, key=lambda s: -s.length)[:2]):
                key = (*ship.key(), round(cell, 3))
                made = scenery.made(f"waves {k}", key, lambda ship=ship: pattern(ship, cell))
                if made is not None:
                    ships.append((key, made, ship))
        return self._water.wakes(ships)

    def _surroundings_of(self):
        """What keeps the surroundings (made on the first use)."""
        if self.scenery is None:
            from lagoonviz.render.harbour import Scenery

            self.scenery = Scenery()
            self.scenery.waits = self.scenery_ready is None
            if self.scenery_ready is not None:
                self.scenery.ready = self.scenery_ready
        return self.scenery

    def _draw_forces(self) -> None:
        if self._forces is None:
            return
        self._forces.group.visible = self.wants_forces()
        if self._forces.group.visible:
            bodies = [
                s.display
                for s in self._shown.values()
                if s.kind == "body" and s.display is not None and len(s.display.triangles)
            ]
            tops = self.scenery.ship_tops() if self.scenery is not None else []
            self._forces.update(bodies, tops)


def _sight(camera, size):
    """(place, way, half its angle to the side [rad]) of the ``camera``; one without
    perspective, or that has no size yet, sees all round."""
    m = np.asarray(camera.world.matrix, float)
    way = -m[:3, 2] / max(float(np.linalg.norm(m[:3, 2])), 1e-12)
    fov = float(getattr(camera, "fov", 0.0) or 0.0)
    if fov <= 0:
        return m[:3, 3], way, math.pi
    try:
        camera.set_view_size(*size)
        half = math.atan(1.0 / float(camera.projection_matrix[0, 0]))
    except (AttributeError, ZeroDivisionError, ValueError):
        half = math.pi
    return m[:3, 3], way, half
