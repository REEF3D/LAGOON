# SPDX-License-Identifier: GPL-3.0-or-later
"""The 3D scene: LAGOON items drawn with pygfx (WebGPU: Metal, Vulkan or Direct3D 12).

This module knows nothing about Qt. The GUI gives it a canvas to draw on; the
offscreen renderer gives it an image canvas. Both draw the same scene, so a view
on screen and an image made headless on a cluster look the same.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pygfx as gfx

from lagoonviz.core.colormaps import banded_lut, lut
from lagoonviz.core.data.manager import (
    DisplaySurface,
)
from lagoonviz.core.looks import DEPTHS, DEPTHS_COLOURS, sea_options
from lagoonviz.render.cinematic import (
    PRESETS,
    around_intensity,
    grain_coords,
    look_colour,
    paint,
    scene_light,
    surface_of,
)
from lagoonviz.render.scene_parts.camera import CameraPart
from lagoonviz.render.scene_parts.common import (  # noqa: F401
    BAND_TEXELS,
    DIORAMA_SIDE_OPACITY,
    FACING_SHARE,
    FRAME_MARGIN,
    HEADLAMP,
    HIGHLIGHT,
    ISO_LINE_WIDTH,
    LIGHTING,
    PLAN_DEPTH,
    PLAN_HEADLAMP,
    SHADOW_BIAS_TEXELS,
    SHADOW_MAP_TEXELS,
    STYLES,
    SUN_DIRECTION,
    VIEWS,
    WATER_KINDS,
    _background,
    _corners,
    _fov_distance,
    _is_water,
    _keep_off,
    _label,
    _look_background,
    _map_up,
    _north_angle,
    _quaternion_product,
    _rgba,
    _seen_from,
    _seen_on,
    _Shown,
    _srgb_to_linear,
    _sun_direction,
    _surface_texcoords,
    _texel_coords,
    _update_buffer,
)
from lagoonviz.render.scene_parts.light import LightPart
from lagoonviz.render.scene_parts.overlays import OverlaysPart
from lagoonviz.render.scene_parts.stand import StandPart
from lagoonviz.render.scene_parts.water import WaterPart

#: the cinematic looks (``lagoonviz.render.cinematic``): physically based materials in
#: surroundings they reflect; the engineering looks above stay as they are
for _name, _preset in PRESETS.items():
    STYLES[_name] = {
        **LIGHTING,
        "background": _preset.background or (_preset.ground, _preset.zenith),
        "contours": _preset.contours,
        "ambient": _preset.ambient,
        "sun": _preset.sun,
        "headlamp": _preset.headlamp,
        "shadows": _preset.shadows,
        "cinematic": _name,
    }
DEFAULT_STYLE = "studio"

#: the Diorama look in 3D: how see-through the water's top and sides are
DIORAMA_WATER_OPACITY = 0.8


#: items that cast no shadow: views into the water (a slice, the volume's skin,
#: iso-volumes) would only shade themselves and the bed under the water
NO_SHADOW_CAST = frozenset({"slice", "volume", "iso_volume"})


#: mooring lines in the Harbour look
ROPE = "#4a463c"
#: and in the Wave basin look: chains
CHAIN = "#3c3d3f"


class SceneRenderer(
    WaterPart,
    StandPart,
    LightPart,
    OverlaysPart,
    CameraPart,
):
    """Keeps a pygfx scene in sync with the display data of LAGOON items."""

    def __init__(self, style: str = DEFAULT_STYLE) -> None:
        self.style_name = style if style in STYLES else DEFAULT_STYLE
        look = STYLES[self.style_name]
        self.scene = gfx.Scene()
        self.background = _look_background(look)
        self.scene.add(self.background)
        self.ambient = gfx.AmbientLight(intensity=look["ambient"])
        self.scene.add(self.ambient)
        # a sun from above, fixed in the scene: wave crests read the same from any side
        self.sun = gfx.DirectionalLight(intensity=look["sun"])
        #: the session's sun (a unit vector towards it), or None for the look's own
        self.sun_override: np.ndarray | None = None
        #: the session's sky (the Sea look's weather), or None for the look's own
        self.sky_override: str | None = None
        self.sun_direction = _sun_direction(look)
        #: the look's preset in the light of its sun (:attr:`preset`), and what it is for
        self._exposed: tuple | None = None
        self._light()
        self.sun.local.position = tuple(self.sun_direction)
        self._fog = None
        self._corners = None
        self._lens = None  # the film camera (lagoonviz.render.solids.lens_class)
        self._shore: tuple | None = None
        self._spray = None
        self._rotors = None
        self._borders: dict = {}  # item -> its patch borders as given
        self.sun.cast_shadow = bool(look.get("shadows", False))
        self.plan = False
        self.two_d = False
        self.scene.add(self.sun)
        self._shadow_fit: tuple | None = None
        self.camera = gfx.PerspectiveCamera(45, 16 / 9)
        try:
            self.camera.world.reference_up = (0, 0, 1)
        except AttributeError:  # older pygfx: up is given per call
            pass
        self.headlamp = gfx.DirectionalLight(intensity=look["headlamp"])
        self.headlamp.local.position = HEADLAMP
        self.camera.add(self.headlamp)  # moves with the camera
        self.scene.add(self.camera)
        self.content = gfx.Group()
        self.scene.add(self.content)
        self._shown: dict[str, _Shown] = {}
        self._textures: dict[tuple, object] = {}
        self._framed = False
        self._marker: gfx.Points | None = None
        # gauges sit outside ``content`` so they do not change the framed bounds
        self._gauges: dict[str, gfx.Group] = {}
        #: contour lines of an item; outside ``content``, like the gauges
        self._contours: dict[str, gfx.Line] = {}
        #: lines drawn towards the camera (:meth:`face_camera`): their own positions,
        #: and the camera they were last moved for
        self._facing: dict[str, tuple[np.ndarray, tuple | None]] = {}
        #: arrows drawn in a colour of their own (white, black, grey): kept on a new look
        self._own_colours: dict[str, str] = {}
        #: the Diorama look's stand: the sides of the bed and of the water, per item
        self._stand: dict[str, gfx.Mesh] = {}
        self._rims: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # triangles -> open edges
        #: "Case set-up" items: lines, dots, areas and labels, with their extent
        self._setup: dict[str, gfx.Group] = {}
        self._setup_bounds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        #: the Sea look (lagoonviz.render.water): what its water shares, the sea around
        #: each free surface, and the data's time and output interval for the ripples
        self._water = None
        self._around: dict[str, tuple[object, gfx.Mesh | None]] = {}
        #: CFD's free surfaces: (normals, whether they point out of the water)
        self._facing_up: dict[str, tuple[np.ndarray, float]] = {}
        #: what this look draws besides the results (lagoonviz.core.looks.SEA_OPTIONS)
        self._sea_changed: dict[str, bool | float] = {}
        self.sea_options = sea_options(None, self.style_name)
        #: what is drawn round the results (lagoonviz.render.harbour), and what it needs:
        #: the quays of the session; ``scenery_ready`` is called (from a thread) when
        #: something made in the background is there (the window's; None: made at once,
        #: for films and pictures)
        self.scenery = None
        self.quays: list[dict] = []
        self.scenery_ready = None
        self._film = None
        self._camera = None
        #: SFLOW's surfaces with the dents of the ships closed: (as given, as drawn, the
        #: bodies it was made with)
        self._dents: dict[str, tuple] = {}
        #: water laid out to the land: item -> (as it came, as drawn); the bed under it
        self._laid: dict[str, tuple] = {}
        #: where the water breaks, and the rollers drawn there
        self._rain = None
        #: the hall of the Wave basin look (lagoonviz.core.basin.Hall), whether waves come in
        #: at its low x, and the net of light on its floor (lagoonviz.render.basin.LightNet)
        self._hall = self._makes_waves = self._net = self._bed_tree = None
        self._gauge_places = self._land = self._bent = None
        #: drawn in the window, again and again, not once for a picture or a film
        self.live = False
        self._cells = None
        self._deep: dict = {}  # item -> what its depths were made from
        self._things = None  # what the water has reached and carries: a FoamPicture
        self._front = self._roller = self._roller_of = None
        #: the overturning crests: drawn, what they were made from, the water on their canvas
        self._lip = self._lip_of = self._on_canvas = None
        self._ground = None
        self._forces = None
        self._under_way: list = []
        #: gives the georeference of an item's case, or None (for the surroundings from maps)
        self.place = lambda _item: None  # the arrows of forces on bodies (lagoonviz.render.forces)
        self._water_time: tuple[float, float | None] = (0.0, None)
        #: the waves of the sea around, as the run's wave theory has them (None: unknown)
        self._sea_waves = None
        self._waves_come = False
        #: for films: what takes too long for a picture on screen may be drawn (the clouds
        #: moving over the sky)
        self.films = False
        self._open = None  # the shadows of land and clouds (lagoonviz.render.open_sky)
        #: the session's clock goes on: in films the sky is made for each picture
        self.clock_moves = False
        self._sky_made = None  # (look, sky) and the surroundings last made
        self._moving_sky = None
        self._bed_heights: tuple[np.ndarray, object] | None = None  # bed positions -> heights
        #: background maps: a textured rectangle (or frame round the domain) per item,
        #: outside ``content`` so they do not change the framed bounds
        self._backgrounds: dict[str, tuple[gfx.Mesh, int]] = {}
        #: flow textures (LIC) laid over items: item -> (mesh, its image's id)
        self._lics: dict[str, tuple[gfx.Mesh, int]] = {}
        self._outline: gfx.Line | None = None
        #: the sketch over everything (a river bank being dragged): a group or None
        self._sketch: gfx.Group | None = None
        #: north in model coordinates (set_north), None: the model's y
        self.north: tuple[float, float] | None = None
        #: whether the camera has seen north (a camera set from a session has not: the
        #: first north then turns nothing)
        self._north_known = False

    # ------------------------------------------------------------- items
    def _texture(self, colormap: str, bands: tuple[float, ...] = ()):
        """The colour map as a 1D texture, clamped at both ends; with ``bands`` in
        steps between them (filled contours: sharp edges, not blended).

        With pygfx's default (repeat), values at the top of the range wrapped round
        to the bottom colour and showed as dark spots on the crests.
        """
        key = (colormap, tuple(round(b, 6) for b in bands))
        if key not in self._textures:
            if "@" in colormap and len(self._textures) > 64:  # hinges move with a range
                self._textures = {k: v for k, v in self._textures.items() if "@" not in k[0]}
            if bands:
                if len(self._textures) > 64:  # bands move with an automatic range
                    self._textures = {k: v for k, v in self._textures.items() if not k[1]}
                table = banded_lut(colormap, bands, BAND_TEXELS)
            else:
                table = lut(colormap)
            texture = gfx.Texture(np.ascontiguousarray(table), dim=1)
            try:
                texture = gfx.TextureMap(
                    texture, filter="nearest" if bands else "linear", wrap="clamp"
                )
            except (AttributeError, TypeError):  # older pygfx: texel centres still help
                pass
            self._textures[key] = texture
        return self._textures[key]

    @property
    def preset(self):
        """The cinematic preset of the look (with the session's sun, if it has one), or
        None for an engineering look."""
        from lagoonviz.render.cinematic import exposed, sun_key, with_sun

        preset = PRESETS.get(STYLES[self.style_name].get("cinematic") or "")
        if preset is None:
            return None
        sun, sky = getattr(self, "sun_override", None), getattr(self, "sky_override", None)
        if self.indoors:
            sun = sky = None
        key = (preset.name, sky, None if sun is None else sun_key(sun))
        if self._exposed is None or self._exposed[0] != key:
            self._exposed = (key, exposed(with_sun(preset, sun, sky)))
        return self._exposed[1]

    def _light(self) -> None:
        """The sun's and the sky's light of the look: colours and strengths."""
        look = STYLES[self.style_name]
        preset = self.preset
        if preset is None:
            colour, strength, tint, around = (1, 1, 1), look["sun"], (1, 1, 1), look["ambient"]
        else:
            colour, strength, tint, around = scene_light(preset)
        self.sun.intensity, self.ambient.intensity = strength, around
        self.sun.color, self.ambient.color = tuple(colour), tuple(tint)
        if preset is None:
            return
        lamp = getattr(self, "headlamp", None)
        if lamp is not None:
            lamp.intensity = preset.headlamp
        for shown in getattr(self, "_shown", {}).values():
            material = getattr(shown.mesh, "material", None)
            if getattr(material, "env_map", None) is not None:
                material.env_map_intensity = around_intensity(preset)
        if getattr(self, "scenery", None) is not None:
            self.scenery.set_light(preset.env_intensity)

    def _surface(self, kind: str, shown: DisplaySurface) -> tuple[str, str]:
        """The colour and surface an item is drawn with in the look: the look's own
        for an item in its kind's default colour (ÆgirFrames' red; the bed keeps its
        light sand in the 3D view), else its own."""
        if shown.paint is not None:
            return shown.color, "plain"  # a coat of paint, not bare steel
        given = look_colour(self.preset, kind, shown.color, shown.material, view=True)
        if given is not None and shown.values is None and not getattr(shown, "solid", False):
            return given
        if kind == "body" and self.preset is not None and getattr(shown, "solid", False):
            # painted in the colour chosen for it: bare steel (what bodies are by default)
            # mirrors the sky
            if shown.material in ("", "steel"):
                return paint(shown.color), "hull"
        if not shown.material and _is_water(kind, shown):  # CFD's free surface too
            return shown.color, "water"
        return shown.color, surface_of(kind, shown.material)

    def _material(self, kind: str, shown: DisplaySurface) -> gfx.Material:
        preset = self.preset
        if self.sea and self._surface(kind, shown)[1] == "water":
            material = self._sea_material()
        elif preset is not None:
            from lagoonviz.render.cinematic import pbr_material

            material = pbr_material(self._surface(kind, shown)[1], preset)
        else:
            material = gfx.MeshPhongMaterial(side="both")
            self._gloss(material, kind, _is_water(kind, shown))
        try:
            material.pick_write = True  # clicks report which triangle was hit
        except AttributeError:
            pass
        self._style(material, kind, shown)
        return material

    def _gloss(self, material: gfx.Material, kind: str, water: bool | None = None) -> None:
        """Shininess and specular colour of the look; water is glossier."""
        look = STYLES[self.style_name]
        water = kind in WATER_KINDS if water is None else water
        material.shininess = look["water_shininess" if water else "shininess"]
        try:
            material.specular = look["water_specular" if water else "specular"]
        except (AttributeError, ValueError):
            pass

    def _style(self, material: gfx.Material, kind: str, shown: DisplaySurface) -> None:
        if shown.values is not None:
            material.color_mode = "vertex_map"
            material.map = self._texture(shown.colormap, shown.bands)
            material.color = "#ffffff"
        elif shown.paint is not None:  # in the colours of its parts
            material.color_mode = "vertex"
            material.map = None
            material.color = "#ffffff"
        else:
            material.color_mode = "uniform"
            material.map = None
            preset = self.preset
            water = preset is not None and surface_of(kind, shown.material) == "water"
            water = water or (preset is not None and _is_water(kind, shown))
            material.color = preset.water_color if water else self._surface(kind, shown)[0]
        opacity = shown.opacity
        if self.diorama and _is_water(kind, shown) and shown.values is None:
            opacity = min(opacity, DIORAMA_WATER_OPACITY)  # the bed shows through
        material.opacity = opacity
        # transparent surfaces must not hide what lies behind them (the Sea look's water
        # draws what is under it itself)
        clear = opacity < 1.0 and not self._is_sea(material)
        if hasattr(material, "alpha_mode"):
            try:
                material.alpha_mode = "blend" if clear else "solid"
            except (ValueError, TypeError):
                pass

    def as_look(self, kind: str, shown: DisplaySurface) -> DisplaySurface:
        """An item as the look shows it: in the Sea look water and bed in their default
        colours by a variable are natural water and sand (in the Harbour look also
        structures: of their material, and mooring lines: ropes)."""
        from lagoonviz.core.looks import drawn_natural

        deepest = float(self.sea_options["depths"]) if self.sea else 0.0
        if deepest > 0 and kind == "free_surface":  # (_colour_depths has the values)
            return replace(
                shown,
                values=np.zeros(len(shown.positions), np.float32),
                vmin=0.0,
                vmax=deepest,
                colormap=DEPTHS_COLOURS,
                variable=DEPTHS,
                bands=(),
            )
        natural = self.sea and drawn_natural(
            self.style_name,
            "free_surface" if _is_water(kind, shown) else kind,  # CFD's free surface too
            shown.default_colours,
            self.sea_options,
        )
        if not natural or shown.values is None:
            return shown
        rope = {"color": CHAIN if self.indoors else ROPE} if kind == "mooring" else {}
        return replace(shown, values=None, variable="none", bands=(), **rope)

    def update(self, kind: str, shown: DisplaySurface) -> None:
        """Create or update the mesh (or lines) of an item from its display data."""
        given = shown
        shown = self.as_look(kind, shown)
        if shown.point_size is not None:
            self._update_points(kind, shown)
            return
        if shown.segments is not None and shown.triangles.size == 0:
            self._update_lines(kind, shown)
            line = self._shown.get(shown.item_id)
            if line is not None:
                line.display, line.given = shown, given
            return
        if shown.positions.shape[0] == 0 or shown.triangles.size == 0:
            # nothing at this time (an iso-value the field does not reach, a slice
            # outside the volume): show nothing rather than fail
            self.remove(shown.item_id)
            return
        normals = shown.normals
        texcoords = _surface_texcoords(shown)
        indices = np.ascontiguousarray(shown.triangles, dtype=np.uint32)
        current = self._shown.get(shown.item_id)
        painted = shown.paint is not None
        same_sizes = (
            current is not None
            and isinstance(current.mesh, gfx.Mesh)
            and painted == (getattr(current.mesh.geometry, "colors", None) is not None)
            and current.mesh.geometry.positions.data.shape == shown.positions.shape
            and current.mesh.geometry.indices.data.shape == indices.shape
        )
        if same_sizes:
            geometry = current.mesh.geometry
            same_sizes = (
                _update_buffer(geometry, "positions", shown.positions)
                and _update_buffer(geometry, "normals", normals)
                and _update_buffer(geometry, "texcoords", texcoords)
                and (
                    not painted
                    or current.paint is shown.paint
                    or _update_buffer(geometry, "colors", _srgb_to_linear(shown.paint))
                )
                and (
                    current.triangles is shown.triangles
                    or _update_buffer(geometry, "indices", indices)
                )
            )
            if same_sizes:
                self._grain(current.mesh, shown.positions, kind, shown.material)
        if not same_sizes:
            if current is not None:
                self.content.remove(current.mesh)
            # pygfx buffers keep the array they are given and later updates write into
            # it: give them copies, never the cached frame's (or dataset's) own arrays
            geometry = gfx.Geometry(
                positions=np.array(shown.positions, np.float32),
                indices=np.array(indices, np.uint32),
                normals=np.array(normals, np.float32),
                texcoords=np.array(texcoords, np.float32),
            )
            if painted:
                geometry.colors = gfx.Buffer(_srgb_to_linear(shown.paint))
                if shown.rest is not None and self.sea:
                    geometry.rest = gfx.Buffer(np.array(shown.rest, np.float32))
            mesh = gfx.Mesh(geometry, self._material(kind, shown))
            self._grain(mesh, shown.positions, kind, shown.material)
            mesh.receive_shadow = True
            self.content.add(mesh)
            current = _Shown(mesh, kind, shown.colormap, shown.triangles, shown.values is not None)
            self._shown[shown.item_id] = current
        else:
            self._style(current.mesh.material, kind, shown)
        # an object's shadow can be switched off (its "shadow" setting)
        current.mesh.cast_shadow = self._casts(current.mesh, kind, shown)
        current.triangles = shown.triangles
        current.paint = shown.paint
        current.low, current.high = _corners(shown.positions)
        current.mesh.visible = shown.visible
        current.colormap = shown.colormap
        current.has_values = shown.values is not None
        current.display, current.given = shown, given
        self._update_stand(shown.item_id)
        self._update_around(shown.item_id)
        self._fit_shadow()

    def _casts(self, mesh, kind: str, shown: DisplaySurface) -> bool:
        """An item's shadow: not of views into the water, nor where it is switched off,
        nor of water one sees through (the Sea look's, any that is not opaque): it lets the
        light through to the bed."""
        if self._is_sea(mesh.material):
            return False
        if _is_water(kind, shown) and float(getattr(mesh.material, "opacity", 1.0)) < 1.0:
            return False
        return kind not in NO_SHADOW_CAST and getattr(shown, "shadow", True)

    def _grain(self, mesh: gfx.Mesh, positions: np.ndarray, kind: str, material: str) -> None:
        """Texture coordinates of a material's grain (its normal map), from the positions."""
        if getattr(mesh.material, "normal_map", None) is None:
            return
        from lagoonviz.render.cinematic import SURFACES

        # three tiles across the domain at least (some 12 sand ripples): a finer grain
        # turns into an even speckle when the whole domain is in view
        span = np.ptp(np.asarray(positions)[:, :2], axis=0).max() if len(positions) else 0.0
        tile = max(SURFACES[surface_of(kind, material)].tile, float(span) / 3.0)
        uv = grain_coords(positions, tile)
        if not _update_buffer(mesh.geometry, "texcoords1", uv):
            mesh.geometry.texcoords1 = gfx.Buffer(uv)

    def set_visible(self, item_id: str, visible: bool) -> None:
        if item_id in self._shown:
            self._shown[item_id].mesh.visible = visible
        if item_id in self._stand:
            self._stand[item_id].visible = visible
        around = self._around.get(item_id)
        if around is not None and around[1] is not None:
            around[1].visible = visible

    def set_style(self, style: str) -> None:
        """Switch the look (background and lights) of the viewport."""
        self.style_name = style if style in STYLES else DEFAULT_STYLE
        look = STYLES[self.style_name]
        self.sea_options = sea_options(self._sea_changed, self.style_name)
        self.scene.remove(self.background)
        self.background = _look_background(
            look, None if self.indoors else self.sun_override, self.sky_override
        )
        self.scene.add(self.background)
        self._aim_light()
        self._light()
        self.sun.cast_shadow = self._shadows(look)
        self._shadow_fit = None
        self._fit_shadow()
        self.headlamp.intensity = look["headlamp"]
        for key, line in self._contours.items():
            if key in self._own_colours:  # arrows in white, black or grey
                continue
            if not key.endswith(("#trails", "#isoline")):  # these keep their own colour
                line.material.color = look.get("contours", "#1e2833")
        cinematic = self.preset is not None
        for shown in self._shown.values():
            material = shown.mesh.material
            if not isinstance(shown.mesh, gfx.Mesh):
                continue
            physical = isinstance(material, gfx.MeshStandardMaterial) or self._is_sea(material)
            if shown.display is not None and (physical or cinematic):
                # another family of material (or other surroundings): made again
                shown.mesh.material = self._material(shown.kind, shown.display)
                self._grain(
                    shown.mesh,
                    shown.mesh.geometry.positions.data,
                    shown.kind,
                    shown.display.material,
                )
                shown.mesh.cast_shadow = self._casts(shown.mesh, shown.kind, shown.display)
            elif hasattr(material, "shininess"):
                self._gloss(material, shown.kind, _is_water(shown.kind, shown.display))
        self._look_again()
        for item_id, borders in list(self._borders.items()):
            self.update_outlines(item_id, borders)
        if self._spray is not None and not self.sea:
            self._spray.set(None)
        if self._rotors is not None and not self.sea:
            self._rotors.wash.set(None)
        self._refresh_stand()
        self._refresh_around()

    def _look_again(self) -> None:
        """What is coloured in one look, or by one of its options, and natural in the other."""
        for shown in list(self._shown.values()):
            if shown.given is not None and shown.display is not None:
                wanted = self.as_look(shown.kind, shown.given)
                if (wanted.values is None) != (shown.display.values is None):
                    self.update(shown.kind, shown.given)

    def _refresh_around(self) -> None:
        """The sea around the free surfaces again (the look or the 2D view changed)."""
        for item_id in list(self._around):
            self._remove_around(item_id)
        if self.sea:
            for item_id in list(self._shown):
                self._update_around(item_id)

    def item_at(self, world_object) -> str | None:
        """The item a picked pygfx object belongs to."""
        for item_id, shown in self._shown.items():
            if shown.mesh is world_object:
                return item_id
        return None

    def remove(self, item_id: str) -> None:
        shown = self._shown.pop(item_id, None)
        if shown is not None:
            self.content.remove(shown.mesh)
        self._remove_stand(item_id)
        self._remove_around(item_id)
        self._facing_up.pop(item_id, None)
        self._rims.pop(item_id, None)
        if shown is not None and shown.kind == "bathymetry":
            self._bed_heights = None
        self.update_contours(item_id, None)
        self.update_iso_line(item_id, None)
        self.update_lic(item_id, None)
        self.update_vectors(item_id, None)
        self.update_trails(item_id, None)
        self.update_outlines(item_id, None)
        self._borders.pop(item_id, None)
        self.update_grid_lines(item_id, None)
        self.update_side_line(item_id, None)
        self.update_box(item_id, None)

    def clear(self) -> None:
        for item_id in list(self._shown):
            self.remove(item_id)
        for item_id in list(self._gauges):
            self.remove_gauges(item_id)
        for item_id in list(self._setup):
            self.remove_setup(item_id)
        for item_id in list(self._backgrounds):
            self.remove_background(item_id)
        for item_id in list(self._lics):
            self.update_lic(item_id, None)
        self.set_outline(None)
        for key in list(self._contours):
            self.scene.remove(self._contours.pop(key))
        self._facing.clear()
        self._framed = False
        self.set_marker(None)

    @property
    def item_ids(self) -> list[str]:
        return list(self._shown)

    @property
    def is_empty(self) -> bool:
        return not any(s.mesh.visible for s in self._shown.values()) and not any(
            g.visible for g in self._setup.values()
        )

    def diagnostics(self) -> dict:
        """What the renderer holds, for the developer remote: items, bounds, camera, sun."""
        items = {}
        for item_id, shown in self._shown.items():
            positions = shown.mesh.geometry.positions.data
            finite = np.isfinite(positions).all(axis=1)
            items[item_id] = {
                "type": type(shown.mesh).__name__,
                "visible": bool(shown.mesh.visible),
                "vertices": int(positions.shape[0]),
                "not_finite": int((~finite).sum()),
                "low": positions[finite].min(axis=0).round(3).tolist() if finite.any() else None,
                "high": positions[finite].max(axis=0).round(3).tolist() if finite.any() else None,
                "pygfx_bounds": np.asarray(shown.mesh.get_world_bounding_box()).round(3).tolist(),
            }
        shadow = getattr(self.sun, "shadow", None)
        return {
            "style": self.style_name,
            "items": items,
            "gauges": self.gauge_ids,
            "bounds": [b.round(3).tolist() for b in self.bounds() or ()],
            "camera": {
                k: v
                for k, v in self.camera_state().items()
                if k in ("position", "width", "height", "fov")
            },
            "sun": {
                "position": np.asarray(self.sun.local.position).round(3).tolist(),
                "target": np.asarray(self.sun.target.local.position).round(3).tolist(),
                "cast_shadow": bool(self.sun.cast_shadow),
                "shadow_width": getattr(getattr(shadow, "camera", None), "width", None),
                "shadow_depth": list(getattr(getattr(shadow, "camera", None), "depth_range", ())),
            },
        }

    def render(self, renderer: gfx.WgpuRenderer) -> None:
        self.fit_plan_depth()
        self.face_camera()
        self.apply_effects(renderer)
        self._lay_shore()
        self._close_dents()
        self._colour_depths()
        self._draw_lips()
        self._draw_rollers()
        if self._moving_sky is not None and self.sea:
            self._surroundings()  # as it is at this time
        self._update_scenery()
        self._draw_forces()
        hidden = [
            self._shown[i].mesh
            for i in (self.scenery.hides | self.scenery.doubles if self.scenery is not None else ())
            if i in self._shown and self._shown[i].mesh.visible
        ]
        try:
            for mesh in hidden:  # (their ships are drawn in their place)
                mesh.visible = False
            self._prepare_water(renderer, hidden)
            renderer.render(self.scene, self.camera)
        finally:
            for mesh in hidden:
                mesh.visible = True
