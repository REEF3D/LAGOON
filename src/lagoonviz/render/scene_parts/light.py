# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Sun, sky, shadows, surroundings, fog and film tones."""

from __future__ import annotations

import numpy as np

from lagoonviz.core.looks import INDOOR_LOOKS, sea_options
from lagoonviz.render.scene_parts.common import (
    HEADLAMP,
    PLAN_HEADLAMP,
    SHADOW_BIAS_TEXELS,
    SHADOW_MAP_TEXELS,
    STYLES,
    _keep_off,
    _look_background,
    _map_up,
    _plain_solid,
    _seen_from,
    _seen_on,
    _srgb_to_linear,
    _sun_direction,
)


def _same_heights(before, bed) -> bool:
    if before is None or bed is None or before.shape != bed.shape:
        return before is bed
    return bool(np.array_equal(before, bed, equal_nan=True))


class LightPart:
    """A part of :class:`SceneRenderer` (module doc)."""

    def set_sun_direction(self, direction, surroundings: bool = True) -> None:
        """Put the sun towards ``direction`` (a vector, z up), or back where the look
        puts it (None). ``surroundings``: the sky's sun glow moves along now (it takes
        a moment; while a slider moves, :meth:`refresh_surroundings` once it rests)."""
        if direction is None:
            self.sun_override = None
        else:
            d = np.asarray(direction, float)
            self.sun_override = d / max(float(np.linalg.norm(d)), 1e-12)
        self._aim_light()
        self._light()
        self._shadow_fit = None
        self._fit_shadow()
        if surroundings:
            self.refresh_surroundings()

    @property
    def sky_sun(self) -> np.ndarray:
        """Towards the sun itself, which is below the horizon at night: what the sky is made
        for. ``sun_direction``: where the scene's light comes from, then the moon."""
        if self.sun_override is not None and not self.indoors:
            return self.sun_override
        return _sun_direction(STYLES[self.style_name])

    @property
    def indoors(self) -> bool:
        """The look is in a hall: it has the light of that, whatever the session's sun and sky."""
        return self.style_name in INDOOR_LOOKS

    def _aim_light(self) -> None:
        from lagoonviz.render.sky import light_from

        sun, preset = self.sky_sun, self.preset
        if sun[2] < 0.03:
            made = preset is not None and preset.environment == "clouds"
            sun = light_from(preset.sky if made else "fair", sun)
        self.sun_direction = sun

    def set_sky(self, sky: str | None) -> None:
        """The Sea look's weather (lagoonviz.core.looks.SKIES; None: its own): the light,
        the background and what the water and the materials reflect."""
        if sky == self.sky_override:
            return
        self.sky_override = sky
        self._aim_light()
        self._light()
        self.refresh_surroundings()

    def set_sea_look(self, changed: dict[str, bool | float] | None = None) -> None:
        """What the Sea look draws besides the results (lagoonviz.core.looks.SEA_OPTIONS;
        ``changed``: those that are not as by default)."""
        self._sea_changed = dict(changed or {})
        options = sea_options(changed, self.style_name)
        if options == self.sea_options:
            return
        before, self.sea_options = self.sea_options, options
        if before["ocean"] != options["ocean"]:
            self._refresh_around()
        if self.films and before["clouds"] != options["clouds"]:
            self.refresh_surroundings()
        if any(before[k] != options[k] for k in ("results", "lines", "loads", "depths")):
            self._look_again()
        if self._spray is not None and not options["spray"]:
            self._spray.set(None)
        if self._rotors is not None and not options["rotor_wash"]:
            self._rotors.wash.set(None)

    def _weather(self):
        """The weather of the look now (lagoonviz.core.weather)."""
        from lagoonviz.core.weather import weather

        return weather(self.sea_options, self.preset.sky)

    def refresh_surroundings(self, quick: bool = False) -> None:
        """A cinematic look's surroundings again, with the sun's glow where the sun is
        now: the background and what the materials reflect (the glint on the water).
        ``quick``: coarse ones, while the sun moves."""
        preset = self.preset
        if preset is None or preset.background is not None and not self._shown:
            return
        from lagoonviz.render.cinematic import around_intensity

        texture = self._surroundings(True, quick)
        if preset.background is None:
            self.scene.remove(self.background)
            self.background = _look_background(
                STYLES[self.style_name], self.sky_sun, preset.sky, texture
            )
            self.scene.add(self.background)
        for shown in self._shown.values():
            material = getattr(shown.mesh, "material", None)
            if self._is_sea(material):
                material.surroundings = texture
            elif getattr(material, "env_map", None) is not None:
                material.env_map = texture
                material.env_map_intensity = around_intensity(preset)
        for _, mesh in self._around.values():
            if mesh is not None:
                mesh.material.surroundings = texture

    def _fit_shadow(self, part=None, whole=None) -> None:
        """Point the sun along ``sun_direction``. With shadows, its shadow map is aimed
        at what is shown: it covers the scene's bounding sphere, seen from the sun, so
        any domain size gets the full map resolution. ``part``: the box to cover, of the
        ``whole`` scene, whose rest still throws its shadow in there."""
        corners = part
        if corners is None:
            corners = self.bounds(visible_only=False) if self.sun.cast_shadow else None
        if corners is None:
            # no shadow map to aim: only the direction counts (from the target to the
            # light), so the target goes back to the origin
            self._shadow_fit = None
            self.sun.target.local.position = (0.0, 0.0, 0.0)
            self.sun.local.position = tuple(self.sun_direction)
            return
        low, high = corners
        centre = (low + high) / 2
        radius = max(float(np.linalg.norm(high - low)) / 2, 1e-6)
        fit = (*np.round(low, 3), *np.round(high, 3), *np.round(self.sun_direction, 6))
        if fit == self._shadow_fit:
            return
        self._shadow_fit = fit
        # the box seen from the sun: the shadow map covers just that (not the box's
        # bounding sphere: a long flume left its texels many times too coarse)
        width, height, depth = _seen_from(self.sun_direction, low, high)
        margin = 0.02 * radius
        width, height = width + 2 * margin, height + 2 * margin
        if whole is not None:  # what stands outside the part, towards the sun
            depth = max(depth, 2 * float(np.linalg.norm(whole[1] - whole[0])))
        self.sun.target.local.position = tuple(centre)
        self.sun.local.position = tuple(centre + self.sun_direction * (depth / 2 + margin))
        shadow = getattr(self.sun, "shadow", None)
        if shadow is None:
            return
        camera = shadow.camera
        try:  # the map's rows run as :func:`_seen_from` reckons them
            camera.world.reference_up = tuple(_map_up(self.sun_direction))
        except AttributeError:
            pass
        camera.width, camera.height = width, height
        reach = depth + 2 * margin
        camera.depth_range = (0.0, reach)
        texel = max(width, height) / SHADOW_MAP_TEXELS
        shadow.bias = min(SHADOW_BIAS_TEXELS * texel / reach, 0.05)
        shadow.cull_mode = "none"  # open surfaces (water, bed) cast shadows from both sides

    def _focus_shadow(self, renderer, level: float) -> None:
        """The Sea look: aim the shadow map at the part of the scene the camera sees from
        near, so a boat's shadow shows in a harbour a kilometre long (over the whole of
        it, a texel is as wide as the boat)."""
        corners = self.bounds(visible_only=False) if self.sun.cast_shadow else None
        if corners is None or getattr(self.sun, "shadow", None) is None:
            return
        if self._hall is not None and self.scenery.hall is not None:
            # all of a hall, always: what stands along its walls would lose its shadow as the
            # camera comes nearer to the water
            x0, x1, _, y1 = self._hall.walls
            y0, unit = -self._hall.half[1], self._hall.unit
            low, high = self._hall.out([(x0, y0, 0.0), (x1, y1, self._hall.decks + 2.0)])
            low = np.minimum(low, corners[0])
            low[2], high[2] = min(low[2], self._hall.floor), max(high[2], corners[1][2])
            high[:2] = np.maximum(high[:2], corners[1][:2])
            self._fit_shadow((low, high), (low - unit, high + unit))
            return
        low, high = corners
        plane = level
        ground = self.scenery.ground if self.scenery and self.scenery.group.visible else None
        if ground is not None:  # houses, trees and rocks near the camera throw theirs too
            size = ground.cell * (np.array(ground.height.shape[::-1]) - 1)
            low, high = low.copy(), high.copy()
            low[:2] = np.minimum(low[:2], ground.low)
            high[:2] = np.maximum(high[:2], ground.low + size)
            # on the land the camera is over, not on the water behind it
            eye = np.asarray(self.camera.world.position, float)
            steps = np.stack(np.meshgrid(*2 * [np.arange(-2, 3)]), -1).reshape(-1, 2)
            spots = eye[:2] + 25.0 * steps
            here = float(np.mean(ground.at(spots, ground.height)))
            plane = level + float(np.clip(here, 0.0, max(eye[2] - level - 2.0, 0.0)))
        seen = _seen_on(self.camera, renderer.logical_size, plane, low, high)
        if seen is None:
            return
        a, b = seen
        # in steps, so the map stays where it is while the camera moves a little
        size = max(float((b - a).max()), 1e-6)
        size = 2.0 ** (np.ceil(2 * np.log2(size)) / 2)
        middle = np.round((a + b) / 2 / (size / 8)) * (size / 8)
        wide = 0.5 * size * 1.125
        box_low, box_high = low.copy(), high.copy()
        box_low[:2] = np.maximum(low[:2], middle - wide)
        box_high[:2] = np.minimum(high[:2], middle + wide)
        if ground is not None:  # as high as the land is there, with a tree or a house on it
            i0, j0 = np.floor((box_low[:2] - ground.low) / ground.cell).astype(int)
            i1, j1 = np.ceil((box_high[:2] - ground.low) / ground.cell).astype(int) + 1
            top = float(ground.height[max(j0, 0) : j1, max(i0, 0) : i1].max(initial=0.0))
            box_high[2] = max(float(corners[1][2]), level + top + 20.0)
        if (box_high[:2] - box_low[:2] > 0).all():
            self._fit_shadow((box_low, box_high), (low, high))

    def _shadows(self, look: dict) -> bool:
        """The sun casts shadows: the look has them, in 3D."""
        return bool(look.get("shadows", False)) and not self.plan and not self.two_d

    def _place_headlamp(self) -> None:
        """On the camera in 3D (it shines along the view); in 2D from the top fixed in
        the scene, shining as in the 3D view, so the light is the same."""
        lamp = self.headlamp
        home = self.scene if self.plan else self.camera
        if lamp.parent is not home:
            if lamp.parent is not None:
                lamp.parent.remove(lamp)
            home.add(lamp)
        lamp.local.position = PLAN_HEADLAMP if self.plan else HEADLAMP

    def _update_scenery(self) -> None:
        """What stands round the results in the Sea and Harbour looks, as the options, the
        items and the quays of the session want it."""
        from lagoonviz.render import groves, solids

        wanted = self.sea and not self.plan and not self.two_d and solids.available()
        bodies = [
            (i, s)
            for i, s in self._shown.items()
            if s.kind in ("body", "moving", "structure")
            and s.display is not None
            and s.mesh.visible
        ]
        ships = {i: getattr(s.display, "ship", "") if wanted else "" for i, s in bodies}
        built = wanted and bool(self.sea_options["buildings"])
        land = wanted and any(self.sea_options[k] for k in ("land", "trees", "houses"))
        rubble = wanted and self.sea_options["rubble"]
        things = wanted and any(self.sea_options[k] > 0 for k in ("people", "cars", "debris"))
        quays = self.quays if wanted and not self.indoors else []
        if self.scenery is None:
            if not (
                self.indoors or land or rubble or quays or things or built or any(ships.values())
            ):
                return
        view = self._surroundings_of()
        if view.group.parent is None:
            self.scene.add(view.group)
        view.group.visible = wanted
        if not wanted:
            view.hides.clear()
            self._dress_gauges(view, None)
            return
        preset = self.preset
        view.set_light(preset.env_intensity)
        view.time = self._water_time[0]
        weather = self._weather()
        view.wind = float(self.sea_options["wind"]) * (1.0 + 1.6 * weather.storm)
        view.season = weather.season
        view.wind_time = groves.wind_time(*self._water_time)
        view.set_surroundings(self._surroundings())

        def extent(s) -> float:  # of several cases the largest one counts
            return 0.0 if s.low is None else float(np.ptp([s.low[:2], s.high[:2]], axis=0).max())

        seas = [s for _, s in self._seas()]
        level = self._water_level(max(seas, key=extent)) if seas else 0.0
        for item_id in list(view.hides - set(ships)):
            view.update_ships(item_id, None, None, level, "")
        beds = [
            s
            for s in self._shown.values()
            if s.kind == "bathymetry" and s.display is not None and s.mesh.visible
        ]
        beds.sort(key=extent, reverse=True)
        self._update_basin(view, beds, seas, level)
        found, first = True, not view.blocks
        for item_id, shown in bodies:
            if built and beds and _plain_solid(shown) and not ships[item_id]:
                ground = beds[0].display
                houses = view.update_blocks(
                    item_id, shown.mesh, shown.display, ground.positions, level, ground.stretched
                )
                found = found and houses is not None
                if houses or (houses is None and item_id in view.blocks):
                    continue
            view.update_ships(item_id, shown.mesh, shown.display, level, ships[item_id])
        view.update_doubles(
            [
                (i, s.display)
                for i, s in self._shown.items()
                if s.kind in ("dem", "structure") and s.display is not None and s.mesh.visible
            ]
        )
        view.update_quays(quays, level, beds[0].display.positions if beds else None)
        stony = beds[0].display if beds and rubble else None
        bed = beds[0] if beds and land else None
        solid = [
            (i, s)
            for i, s in self._shown.items()
            if s.kind in ("structure", "dem", "body") and s.display is not None and s.mesh.visible
        ]
        view.update_rubble(
            None if stony is None else stony.positions,
            None if stony is None else stony.triangles,
            min((float(s.low[2]) for s in seas if s.low is not None), default=-np.inf),
            (tuple(i for i, _ in solid), lambda: _keep_off(solid, quays)),
        )
        if first and not found:
            return  # (land, streets and people go round the houses, once these are found)
        told = view.houses()[0]
        maps = bed is not None and bool(self.sea_options["real"])
        georef = self.place(bed.display.item_id) if maps else None
        view.update_land(
            None if bed is None else bed.display.positions,
            level,
            bool(self.sea_options["land"]),
            bool(self.sea_options["trees"]),
            bool(self.sea_options["houses"]),
            ((tuple(i for i, _ in solid), repr(quays)), lambda: _keep_off(solid, quays, view)),
            None if bed is None else self._surface("bathymetry", bed.display)[0],
            quays,
            georef,
            float(self.sea_options["mountains"]),
            bool(self.sea_options["skerries"] and self.sea_options["ocean"]),
            1.0 if bed is None else bed.display.stretched,
            built and bool(self.sea_options["streets"]),
        )
        view.update_buildings(
            beds[0].display.positions if beds and built else None,
            level,
            beds[0].display.stretched if beds else 1.0,
            bool(self.sea_options["streets"]),
        )
        lead = max(seas, key=extent) if seas else None
        view.update_crowd(
            self._things if beds and lead is not None else None,
            beds[0].display.positions if beds else None,
            level,
            quays,
            ((tuple(i for i, _ in solid), told), lambda: _keep_off(solid, (), view, True)),
            float(self.sea_options["people"]),
            float(self.sea_options["cars"]),
            beds[0].display.stretched if beds else 1.0,
        )
        view.update_flotsam(
            self._things if self.sea_options["debris"] > 0 else None,
            lead.display.positions if lead is not None else None,
            beds[0].display.positions if beds else None,
        )
        if maps and georef is None:
            view.report = "no maps without a georeference (Set-up > Map)"

    def _update_basin(self, view, beds: list, seas: list, level: float) -> None:
        """The hall of the Wave basin look round what is shown."""
        from lagoonviz.core.basin import as_before, hall

        if not seas and self._hall is not None:  # (switched off: the hall stays)
            level = self._hall.level
        corners = self.bounds() if self.indoors and (seas or self._hall is not None) else None
        if corners is None:
            self._hall = None
            self._dress_gauges(view, None)
            view.update_basin(None, around=False)
            return
        # (the basin is where the water and the bed are, not as far as a mooring reaches)
        basin = [s for s in (*seas, *beds) if s.low is not None]
        low, high = corners
        if basin:
            low, high = np.array(low), np.array(high)
            low[:2] = np.min([s.low[:2] for s in basin], axis=0)
            high[:2] = np.max([s.high[:2] for s in basin], axis=0)
        floor = min((float(s.low[2]) for s in beds), default=None)
        waves = float(self._water.waves or 0.0) if self._water is not None else 0.0
        top = max((float(s.high[2]) for s in self._shown.values() if s.low is not None
                   and s.mesh.visible and s not in seas), default=level)  # fmt: skip
        high[2] = top
        self._hall = made = as_before(self._hall, hall(low, high, level, floor, waves))
        rim, maker, heights = None, self._waves_come, None
        if beds and np.isfinite(beds[0].display.positions).all(axis=1).any():
            bed = beds[0].display.positions
            number = view._as_before("hall bed", bed, _same_heights)

            if self._bed_tree is None or self._bed_tree[0] != (number, len(bed)):
                from scipy.spatial import cKDTree

                some = bed[np.isfinite(bed).all(axis=1)]
                self._bed_tree = (number, len(bed)), some[:, 2], cKDTree(some[:, :2])
            _, tops, tree = self._bed_tree

            def heights(places) -> np.ndarray:
                far, near = tree.query(places)
                return np.where(far < 0.05 * max(made.size), tops[np.minimum(near, len(tops) - 1)],
                                -np.inf)  # fmt: skip

            rim = number, heights
            if maker:
                side = np.linspace(0.02, 0.98, 40) * made.size[1] + made.low[1]
                key = made, number
                if self._makes_waves is None or self._makes_waves[0] != key:
                    at = np.stack([np.full(40, made.low[0]), side], 1)
                    deep = np.mean(heights(at) < level - 0.1 * made.unit) > 0.8
                    self._makes_waves = key, bool(deep)
                maker = self._makes_waves[1]
        view.update_basin(
            made,
            rim,
            maker,
            bool(self.sea_options["hall"]),
            bool(self.sea_options["fittings"]),
            float(self.sea_options["soft_light"]),
        )
        self._dress_gauges(view, made if self.sea_options["fittings"] else None, heights)

    def _dress_gauges(self, view, hall, heights=None) -> None:
        """The run's wave gauges, where they are shown, as such on stands in the basin."""
        from lagoonviz.core.basin import GAUGES_MOST

        groups = [g for g in self._gauges.values() if g.visible]
        staffs = [g.children[0].geometry for g in groups if len(g.children) == 2]
        places = [np.array(s.positions.data[::2, :2], float) for s in staffs]
        dressed = hall is not None and 0 < sum(map(len, places)) <= GAUGES_MOST
        for group in self._gauges.values():
            for child in group.children:
                child.visible = not (dressed and len(group.children) == 2)
        self._gauge_places = np.concatenate(places) if dressed else None
        if not dressed:
            view.update_gauges(None)
            return
        places = self._gauge_places
        colors = np.concatenate([np.array(s.colors.data[::2, :3], float) for s in staffs])
        floor = np.full(len(places), hall.floor) if heights is None else heights(places)
        view.update_gauges(hall, places, floor, _srgb_to_linear(colors)[:, :3])

    def map_credits(self) -> list[str]:
        """Whom the map data round the results is from, to be named on the picture."""
        shown = self.scenery is not None and self.scenery.group.visible and self.sea
        return list(self.scenery.credits) if shown else []

    def map_report(self) -> str:
        """What came of asking for map data (empty: not asked, or on its way)."""
        return self.scenery.report if self.scenery is not None else ""

    def _set_fog(self, fog: tuple[str, float]) -> None:
        """The fog for the camera as it is now: clear up to the scene, half thick
        ``fog[1]`` scene sizes into it."""
        from lagoonviz.render.cinematic import fog_settings

        corners = self.bounds(visible_only=True)
        if corners is None:
            corners = (np.zeros(3), np.ones(3))
        position = np.asarray(self.camera.world.position, float)
        start, density = fog_settings(fog[1], position, *corners)
        near = float(getattr(self.camera, "near", 0.1) or 0.1)
        far = float(getattr(self.camera, "far", 1000.0) or 1000.0)
        self._fog.set(fog[0], near, far, start, density)

    def _shade_corners(self, renderer, passes: tuple) -> tuple:
        """The Sea look's darker corners: its pass first among the renderer's, set for
        this draw; the passes the renderer has then."""
        from lagoonviz.render import solids

        kept = tuple(p for p in passes if p is not self._corners)
        corners = self.bounds() if self.sea and not self.plan and not self.two_d else None
        if corners is None or not solids.available():
            if len(kept) != len(passes):
                renderer.effect_passes = kept
            return kept
        if self._corners is None:
            self._corners = solids.solid_classes()[1]()
        self.camera.set_view_size(*renderer.logical_size)
        extent = float(np.ptp(np.stack(corners)[:, :2], axis=0).max())
        self._corners.set(self.camera, renderer.physical_size[1], 0.01 * max(extent, 1e-6))
        if passes[:1] != (self._corners,):
            passes = (self._corners, *kept)
            renderer.effect_passes = passes
        return passes

    def _grade(self, renderer, passes: tuple) -> tuple:
        """The film tones: last but the renderer's own passes, and only while no item is
        coloured by values (its colours are the colour bar's)."""
        coloured = any(
            s.has_values
            and s.mesh.visible
            and not (s.kind == "mooring" and self.sea_options["loads"])
            # (a mound of stones is one, grey by the size of its stones)
            and not (s.kind == "structure" and s.display.material in ("rock", "concrete"))
            and not (self._is_sea(s.mesh.material) and self._tint(s.display) < 1)
            for s in self._shown.values()
        )
        shown = self.sea and not coloured and not self.plan and not self.two_d
        wanted = shown and self.sea_options["film"]
        kept = tuple(p for p in passes if p is not self._film and p is not self._camera)
        if wanted:
            from lagoonviz.render.basin import tones_class
            from lagoonviz.render.harbour import film_class

            tones = (tones_class if self.indoors else film_class)()
            if not isinstance(self._film, tones):
                self._film = tones()
            at = 1 if self._corners is not None and kept[:1] == (self._corners,) else 0
            kept = (*kept[:at], self._film, *kept[at:])
        # (the film camera has a curve and a glow of its own)
        if shown and self.sea_options["camera"] and not self.sea_options["lens"]:
            if self._camera is None:
                from lagoonviz.render.harbour import camera_class

                self._camera = camera_class()()
            self._camera.set(0.0 if wanted else 1.0)  # (film tones have a curve of their own)
            at = 1 if self._corners is not None and kept[:1] == (self._corners,) else 0
            kept = (*kept[:at], self._camera, *kept[at:])
        if kept != passes:
            renderer.effect_passes = kept
        return kept

    def _through_lens(self, renderer, passes: tuple) -> tuple:
        """The Sea look's film camera: its pass after the corners', where it is wished for;
        the passes the renderer has then."""
        from lagoonviz.render import solids

        kept = tuple(p for p in passes if p is not self._lens)
        if not (self.sea and self.sea_options["lens"]) or self.plan or self.two_d:
            if len(kept) != len(passes):
                renderer.effect_passes = kept
            return kept
        if self._lens is None:
            self._lens = solids.lens_class()()
        self._lens.at(self._water_time[0])
        first = 1 if kept[:1] == (self._corners,) else 0
        wanted = (*kept[:first], self._lens, *kept[first:])
        if wanted != passes:
            renderer.effect_passes = wanted
        return wanted

    def apply_effects(self, renderer) -> None:
        """The look's post effects on a renderer: the depth fog of the underwater look,
        before the renderer's anti-aliasing; nothing for the other looks."""
        passes = getattr(renderer, "effect_passes", None)
        if passes is None:
            return
        passes = self._shade_corners(renderer, tuple(passes))
        passes = self._grade(renderer, passes)
        passes = self._through_lens(renderer, passes)
        fog = self.preset.fog if self.preset is not None else None
        kept = tuple(p for p in passes if p is not self._fog)
        if fog is None:
            if len(kept) != len(passes):
                renderer.effect_passes = kept
            return
        if self._fog is None:
            try:
                from lagoonviz.render.cinematic import depth_fog_class

                self._fog = depth_fog_class()(fog[0])
            except (AttributeError, ImportError):  # an older pygfx: no fog
                return
        self._set_fog(fog)
        if passes[:1] != (self._fog,):
            renderer.effect_passes = (self._fog, *kept)
