# SPDX-License-Identifier: GPL-3.0-or-later
"""The 3D scene: LAGOON items drawn with pygfx (WebGPU: Metal, Vulkan or Direct3D 12).

This module knows nothing about Qt. The GUI gives it a canvas to draw on; the
offscreen renderer gives it an image canvas. Both draw the same scene, so a view
on screen and an image made headless on a cluster look the same.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pygfx as gfx

from lagoonviz.core.colormaps import banded_lut, colors, lut, normalize
from lagoonviz.core.data.manager import (
    ContourLines,
    DisplaySurface,
    GaugeMarks,
    Trails,
    VectorArrows,
)
from lagoonviz.core.looks import DEFAULT_SUN, sea_options
from lagoonviz.render.cinematic import (
    PRESETS,
    grain_coords,
    look_colour,
    scene_light,
    surface_of,
    uses_picture,
)

#: The lights and gloss of every look: a soft sun from above for the shadows, most of
#: the light from a headlamp that moves with the camera, so slopes keep their shading
#: from any side, and some sheen on the water. pygfx lights are physical (diffuse =
#: colour / pi).
LIGHTING = {
    "ambient": 0.45,
    # fixed light from above: casts the shadows. Strong enough that they show (at 0.6
    # they darkened the ground by 1 %), with the headlamp still modelling the waves
    "sun": 2.4,
    "headlamp": 1.1,  # light that moves with the camera
    "shininess": 20,
    "specular": "#494949",
    # water is glossier: a soft sheen on the slopes that face the light
    "water_shininess": 40,
    "water_specular": "#5a5a5a",
    "shadows": True,
}

#: Viewport looks: the same light on a white ("studio", as in the REEF3D result
#: animations) or a dark blue ("ocean") background.
STYLES = {
    # background: bottom, top (pygfx order); contour lines dark on white, light on blue
    "studio": {"background": ("#e6eaef", "#ffffff"), "contours": "#1e2833", **LIGHTING},
    "ocean": {"background": ("#1c3354", "#3b5f8f"), "contours": "#e8eef5", **LIGHTING},
}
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
DIORAMA_SIDE_OPACITY = 0.7
#: item kinds that are water
WATER_KINDS = ("free_surface", "amr")


def _is_water(kind: str, shown) -> bool:
    """Water: a free surface, or CFD's (its iso-surface of phi; DisplaySurface.water)."""
    return kind in WATER_KINDS or bool(getattr(shown, "water", False))


#: where the sun stands, seen from the scene: about 31 degrees above the horizon and
#: mostly from -x, across the crests of waves that travel along x (REEF3D's usual
#: set-up), so the slopes facing it and facing away differ clearly
SUN_DIRECTION = np.array(DEFAULT_SUN) / np.linalg.norm(DEFAULT_SUN)
#: shadow map depth bias, in texels of the shadow map (pygfx has no slope-scaled
#: bias: a face the sun grazes, and the 5 x 5 texels its shadow is softened over,
#: need several texels' depth or they shade themselves in diagonal bands)
SHADOW_BIAS_TEXELS = 8.0
#: the shadow map's texels across (pygfx's, 0.9 - 0.17)
SHADOW_MAP_TEXELS = 1024
#: items that cast no shadow: views into the water (a slice, the volume's skin,
#: iso-volumes) would only shade themselves and the bed under the water
NO_SHADOW_CAST = frozenset({"slice", "volume", "iso_volume"})

#: room around the data when framing (perspective makes the near side look larger)
FRAME_MARGIN = 1.05


def _fov_distance(fov: float) -> float:
    """Camera distance per unit of view extent, as pygfx computes it."""
    try:
        from pygfx.cameras._perspective import fov_distance_factor

        return float(fov_distance_factor(fov))
    except ImportError:  # pragma: no cover (older or newer pygfx)
        fov = max(float(fov), 0.1)
        return 0.5 / np.tan(0.5 * np.radians(fov))


#: named views: (view direction, up). z is up, as in REEF3D.
#: The front looks at the end of a flume (along -x, y to the right), the side along
#: it (along +y, x to the right): the waves travel across the side view.
VIEWS = {
    "front": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),  # looking along -x
    "back": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "right": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),  # the side: looking along +y
    "left": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "top": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    "bottom": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "perspective": ((-1.0, 1.2, -0.7), (0.0, 0.0, 1.0)),
}

#: the headlamp's place on the camera (pygfx: a light on a camera shines along the view)
HEADLAMP = (0.4, -0.6, 1.0)
#: 2D from the top: the headlamp, fixed in the scene, shines as it does in the 3D view
#: (along the perspective view's direction); straight down it would light every flat
#: face fully and put a glare over them, a washed-out picture
#: 2D from the top: the heights everything lies between (the background map at -0.5,
#: the free surface at 3, the marks at 4: manager.PLAN_LAYERS), with room to spare
PLAN_DEPTH = (-20.0, 20.0)
PLAN_HEADLAMP = tuple(
    -np.asarray(VIEWS["perspective"][0]) / np.linalg.norm(VIEWS["perspective"][0])
)


def _background(colors: tuple[str, str]) -> gfx.Background:
    if hasattr(gfx.Background, "from_color"):
        return gfx.Background.from_color(*colors)
    return gfx.Background(None, gfx.BackgroundMaterial(*colors))


def _look_background(look: dict, sun=None, weather: str | None = None) -> gfx.Background:
    """A look's background: its colour gradient, or a cinematic look's surroundings
    (with the sun's glow towards ``sun`` and its ``weather``, None: the look's own)."""
    name = look.get("cinematic")
    preset = PRESETS.get(name) if name else None
    if preset is not None and preset.background is None:
        from lagoonviz.render.cinematic import environment_texture, sun_key

        key = sun_key(sun if sun is not None else preset.sun_direction)
        texture = environment_texture(name, sun=key, sky=weather or preset.sky)
        return gfx.Background(None, gfx.BackgroundSkyboxMaterial(map=texture))
    return _background(look["background"])


def _map_up(sun) -> np.ndarray:
    """What is up on the sun's shadow map: z; with the sun straight above, y."""
    return np.array([0.0, 1.0, 0.0] if abs(float(sun[2])) > 0.999 else [0.0, 0.0, 1.0])


def _seen_from(sun, low, high) -> tuple[float, float, float]:
    """The width, height and depth of the box (``low``, ``high``) seen along the sun's
    light (``sun``: towards the sun), in the frame pygfx's shadow camera takes when
    it looks at the box with z up (across, up, along the light)."""
    sun = np.asarray(sun, float) / max(float(np.linalg.norm(sun)), 1e-12)
    forward = -sun
    right = np.cross(forward, _map_up(sun))
    right /= np.linalg.norm(right)
    upward = np.cross(right, forward)
    corners = np.array(
        [
            (x, y, z)
            for x in (low[0], high[0])
            for y in (low[1], high[1])
            for z in (low[2], high[2])
        ],
        float,
    )
    corners -= corners.mean(axis=0)
    extents = [2 * float(np.abs(corners @ axis).max()) for axis in (right, upward, forward)]
    return tuple(max(e, 1e-6) for e in extents)


def _seen_on(camera, size, level: float, low, high):
    """The box (x, y) of what a camera sees from near of the plane z = ``level`` in the
    scene's box (``low``, ``high``): up to 1.7 times as far as the nearer half of it.
    None when it sees nothing of it."""
    camera.set_view_size(*size)
    back = np.asarray(camera.world.matrix, float) @ np.linalg.inv(
        np.asarray(camera.projection_matrix, float)
    )
    x, y = np.meshgrid(np.linspace(-1, 1, 25), np.linspace(-1, 1, 25))
    near = np.stack([x.ravel(), y.ravel(), np.zeros(x.size), np.ones(x.size)])
    far = near.copy()
    far[2] = 0.5
    a, b = ((m[:3] / m[3]).T for m in (back @ near, back @ far))
    way = b - a
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (level - a[:, 2]) / way[:, 2]
        points = a[:, :2] + t[:, None] * way[:, :2]
    hit = np.isfinite(points).all(axis=1) & (t > 0)
    hit &= ((points >= low[:2]) & (points <= high[:2])).all(axis=1)
    if hit.sum() < 3:
        return None
    points = points[hit]
    eye = np.asarray(camera.world.position, float)
    distance = np.hypot(np.linalg.norm(points - eye[:2], axis=1), eye[2] - level)
    points = points[distance <= 1.7 * np.quantile(distance, 0.4)]
    return points.min(axis=0), points.max(axis=0)


def _sun_direction(look: dict) -> np.ndarray:
    """Towards a look's own sun; under a sky picture at the picture's sun's height (as
    Cycles lights it), in the direction of the look's sun."""
    preset = PRESETS.get(look.get("cinematic") or "")
    if preset is None:
        return SUN_DIRECTION
    direction = np.asarray(preset.sun_direction, float)
    direction = direction / np.linalg.norm(direction)
    if uses_picture(preset):
        from lagoonviz.render.pathtrace import sky_sun

        _, elevation = sky_sun(str(preset.sky_picture))
        azimuth = np.arctan2(direction[1], direction[0])
        direction = np.array(
            [
                np.cos(elevation) * np.cos(azimuth),
                np.cos(elevation) * np.sin(azimuth),
                np.sin(elevation),
            ]
        )
    return direction


#: the set-up editor's selected command in the 3D view
HIGHLIGHT = "#ffd23f"
#: mooring lines in the Harbour look
ROPE = "#4a463c"


def _keep_off(solid, quays) -> np.ndarray:
    """Points nothing is planted near: of the shown structures and bodies, on quays."""
    points = [s.display.positions[:: max(len(s.display.positions) // 4000, 1)] for _, s in solid]
    for q in quays:
        a, b = np.array(q["start"], float), np.array(q["end"], float)
        d = b - a
        left = np.array([-d[1], d[0]]) / max(float(np.hypot(*d)), 1e-9)
        u, v = np.meshgrid(np.linspace(0, 1, 60), np.linspace(0, q["deep"], 20))
        at = a + u.reshape(-1, 1) * d + v.reshape(-1, 1) * left
        points.append(np.column_stack([at, np.zeros(len(at))]))
    return np.concatenate(points) if points else np.zeros((0, 3))


def _label(text: str, where, color: str):
    """A label at a point: its size fixed on screen, drawn over everything, with a
    dark outline so it reads on water and on sand (None if pygfx cannot draw text)."""
    try:
        material = gfx.TextMaterial(color=color, outline_color="#10161d", outline_thickness=0.25)
        label = gfx.Text(
            material=material,
            text=text,
            font_size=13,
            screen_space=True,
            anchor="bottom-left",
        )
    except (AttributeError, TypeError, ValueError):  # an older pygfx
        return None
    for name, value in (("depth_test", False), ("render_queue", 4000)):
        try:
            setattr(material, name, value)
        except (AttributeError, ValueError, TypeError):
            pass
    label.local.position = tuple(float(v) for v in where)
    return label


def _rgba(color: str) -> tuple[float, float, float, float]:
    color = color.lstrip("#")
    return tuple(int(color[i : i + 2], 16) / 255 for i in (0, 2, 4)) + (1.0,)  # type: ignore[return-value]


def _corners(positions: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """(low, high) of finite vertex positions; (None, None) if there are none."""
    low, high = positions.min(axis=0), positions.max(axis=0)
    if not (np.isfinite(low).all() and np.isfinite(high).all()):
        finite = positions[np.isfinite(positions).all(axis=1)]
        if not finite.size:
            return None, None
        low, high = finite.min(axis=0), finite.max(axis=0)
    return low.astype(float), high.astype(float)


#: texels of a colour map in steps (colour bands): their edges within a thousandth
BAND_TEXELS = 1024


def _texel_coords(unit: np.ndarray, colormap: str, n: int | None = None) -> np.ndarray:
    """[0, 1] values to texture coordinates between the first and last texel centre
    (of a texture of ``n`` texels; default the colour map's)."""
    n = n or len(lut(colormap))
    coords = (0.5 + np.nan_to_num(unit) * (n - 1)) / n
    return np.ascontiguousarray(coords, dtype=np.float32)


#: a slice's iso-line [px] (contour lines: 1.2)
ISO_LINE_WIDTH = 2.5

#: lines drawn on a slice are moved this share of their distance towards the camera
#: (:meth:`SceneRenderer.face_camera`): in front of the slice for the depth buffer, and on
#: the screen exactly where they belong
FACING_SHARE = 1e-3


def _update_buffer(geometry: gfx.Geometry, name: str, data: np.ndarray) -> bool:
    """Write new data into an existing buffer. False if the size changed."""
    buffer = getattr(geometry, name, None)
    if buffer is None or buffer.data.shape != data.shape:
        return False
    buffer.data[...] = data
    if hasattr(buffer, "update_full"):
        buffer.update_full()
    else:  # older pygfx
        buffer.update_range()
    return True


@dataclass
class _Shown:
    mesh: gfx.Mesh
    kind: str
    colormap: str
    #: the triangle array last uploaded (kept, so a new array is never mistaken for it)
    triangles: np.ndarray
    has_values: bool
    #: corners of the vertex positions, kept with each update (bounds without a scan)
    low: np.ndarray | None = None
    high: np.ndarray | None = None
    #: the display data last shown (to make the material again for another look)
    display: DisplaySurface | None = None
    #: and as it was given, before the look had its say (:meth:`SceneRenderer.as_look`)
    given: DisplaySurface | None = None


def _north_angle(north) -> float:
    """The angle about z that turns the model's y to north (None: 0)."""
    nx, ny = north if north is not None else (0.0, 1.0)
    return math.atan2(-nx, ny)


def _quaternion_product(a, b) -> np.ndarray:
    """a * b of two (x, y, z, w) quaternions: b, then a."""
    ax, ay, az, aw = (float(v) for v in a)
    bx, by, bz, bw = (float(v) for v in b)
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


class SceneRenderer:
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
        self._light()
        self.sun.local.position = tuple(self.sun_direction)
        self._fog = None
        self._corners = None
        self._shore: tuple | None = None
        self._spray = None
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
        #: SFLOW's surfaces with the dents of the ships closed: (as given, as drawn, the
        #: bodies it was made with)
        self._dents: dict[str, tuple] = {}
        self._water_time: tuple[float, float | None] = (0.0, None)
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
        from lagoonviz.render.cinematic import with_sun

        preset = PRESETS.get(STYLES[self.style_name].get("cinematic") or "")
        if preset is None:
            return None
        return with_sun(
            preset, getattr(self, "sun_override", None), getattr(self, "sky_override", None)
        )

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

    def _surface(self, kind: str, shown: DisplaySurface) -> tuple[str, str]:
        """The colour and surface an item is drawn with in the look: the look's own
        for an item in its kind's default colour (ÆgirFrames' red; the bed keeps its
        light sand in the 3D view), else its own."""
        given = look_colour(self.preset, kind, shown.color, shown.material, view=True)
        if given is not None and shown.values is None and not getattr(shown, "solid", False):
            return given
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

        natural = self.sea and drawn_natural(self.style_name, kind, shown.default_colours)
        if not natural or shown.values is None:
            return shown
        rope = {"color": ROPE} if kind == "mooring" else {}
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
            return
        if shown.positions.shape[0] == 0 or shown.triangles.size == 0:
            # nothing at this time (an iso-value the field does not reach, a slice
            # outside the volume): show nothing rather than fail
            self.remove(shown.item_id)
            return
        normals = shown.normals
        texcoords = (
            _texel_coords(
                normalize(shown.values, shown.vmin, shown.vmax),
                shown.colormap,
                BAND_TEXELS if shown.bands else None,
            )
            if shown.values is not None
            else np.zeros(shown.positions.shape[0], np.float32)
        )
        indices = np.ascontiguousarray(shown.triangles, dtype=np.uint32)
        current = self._shown.get(shown.item_id)
        same_sizes = (
            current is not None
            and isinstance(current.mesh, gfx.Mesh)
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
        nor of the Sea look's water, which lets the light through to the bed."""
        if self._is_sea(mesh.material):
            return False
        return kind not in NO_SHADOW_CAST and getattr(shown, "shadow", True)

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

    def set_foam(self, picture) -> None:
        """The white water on the Sea look's water and the spray over it (a FoamPicture,
        None: none)."""
        if self._water is not None:
            self._water.set_foam(picture)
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

    def wants_foam(self) -> str | None:
        """The free surface that is drawn as the sea, uncoloured and with foam on (None:
        none is): the item to ask :class:`~lagoonviz.render.foam_layer.FoamLayer` for."""
        if not self.sea or self.plan or self.two_d:
            return None
        from lagoonviz.render.foam_layer import FOAM_AMOUNTS

        for item_id, shown in self._seas():
            display = shown.display
            if shown.mesh.visible and display.values is None and FOAM_AMOUNTS.get(display.foam):
                return item_id
        return None

    def _sea_material(self):
        from lagoonviz.render.cinematic import environment_texture, sun_key
        from lagoonviz.render.water import WaterView

        if self._water is None:
            self._water = WaterView()
        preset = self.preset
        sky = environment_texture(preset.name, sun=sun_key(preset.sun_direction), sky=preset.sky)
        return self._water.material(sky)

    def _seas(self) -> list[tuple[str, _Shown]]:
        """The items drawn as the sea."""
        return [
            (item_id, shown)
            for item_id, shown in self._shown.items()
            if isinstance(shown.mesh, gfx.Mesh) and self._is_sea(shown.mesh.material)
        ]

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
            or shown.kind not in WATER_KINDS
            or not self.sea_options["ocean"]
            or not self._is_sea(getattr(shown.mesh, "material", None))
        ):
            self._remove_around(item_id)
            return
        from lagoonviz.render.water import SeaAround

        display = shown.display
        maker, mesh = self._around.get(item_id) or (SeaAround(), None)
        beds = [s.display.positions for s in self._shown.values() if s.kind == "bathymetry"]
        made = maker(
            display.positions,
            display.triangles,
            display.normals,
            self._water_level(shown),
            beds[0] if beds else None,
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
        from lagoonviz.render import water

        # the largest surface leads: its level, waves and grid are the water's
        lead = max((s for _, s in seas), key=lambda s: len(s.display.triangles))
        level = self._water_level(lead)
        positions = lead.display.positions
        z = positions[:: max(len(positions) // 20000, 1), 2]
        z = z[np.isfinite(z)]
        tile = water.ripple_tile(water.cell_size(positions, lead.display.triangles))
        if self.preset.river is not None:  # no wind sea there: shorter ones
            tile = min(tile, water.RIVER_TILE_MOST)
        self._water.set_ripples(water.ripple_time(*self._water_time, tile), tile)
        low, high = np.min([s.low for _, s in seas], 0), np.max([s.high for _, s in seas], 0)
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
        self._focus_shadow(renderer, level)
        beds = [s.low[2] for s in others if s.kind == "bathymetry"]
        depth = max(level - float(min(beds)), 1e-3 * extent) if beds else 0.1 * extent
        clear = min(water.CLEAR_SHARE * depth, water.CLEAR_MOST)
        over = level + 0.02 * max(float(np.ptp(z)) if len(z) else 0.0, 1e-3 * extent)
        mirrors = any(s.high[2] > over for s in others) or top > over
        river = self.preset.river
        deep, light = water.water_colours(self.preset.water_color)
        if river is not None:
            deep, light = np.array(river[0]), np.array(river[1])
            clear = min(clear, river[3])
        absorb = water.ABSORB if river is None else water.RIVER_ABSORB
        colour, strength, tint, around = scene_light(self.preset)
        sun = np.asarray(colour) ** 2.2 * strength / self.preset.sun
        # the light in the water: the sun's and the sky's, 1 in the look's own light
        sky_light = np.asarray(tint) ** 2.2 * around / self.preset.ambient
        dull = 0.45 * (1.0 - min(strength / self.preset.sun, 1.0))  # grey under clouds
        deep, light = (c + (float(np.mean(c)) - c) * dull for c in (deep, light))
        daylight = 0.55 * sun * max(self.sun_direction[2], 0.0) ** 0.3 / 0.7625 + 0.45 * sky_light
        wave_height = max(4.0 * float(np.std(z)) if len(z) else 0.0, 0.04 * tile)
        haze = water.HAZE_EXTENTS * extent
        if self.preset.haze is not None:
            haze = min(haze, max(self.preset.haze, 3.0 * extent))
        box, shore = self._shore_map(lead)
        solid = [(s.mesh, self._grass_from(s, depth)) for s in others]
        solid += [(mesh, 0.0) for mesh in self._stand.values()]
        for mesh, grass_from in solid:
            material = getattr(mesh, "material", None)
            if hasattr(material, "from_the_sea"):
                material.shore = shore
                material.set(
                    has_sea=1.0,
                    shore_box=box,
                    sea_level=level,
                    wave_reach=0.25 * wave_height,
                    haze=haze,
                    from_water=(*(0.45 * light * daylight), 1.0),
                    grass_from=grass_from,
                )
        if scenery is not None:
            green = max((self._grass_from(s, depth) for s in others), default=0.0)
            for material in scenery.materials:
                material.set(
                    has_sea=1.0,
                    sea_level=level,
                    wave_reach=0.25 * wave_height,
                    haze=haze,
                    from_water=(*(0.45 * light * daylight), 1.0),
                    grass_from=green if getattr(material, "is_land", False) else 0.0,
                )
        if self._spray is not None:
            self._spray.light(self.sun_direction, 0.55 * sun, 0.42 * sky_light)
        hidden = self._hide_for_pictures()
        try:
            values = self._water.prepare(
                renderer, self.camera, self.scene, level, mirrors, bool(others)
            )
        finally:
            for thing in hidden:
                thing.visible = True
        values.update(
            deep=(*deep, 1.0),
            scatter=(*light, 1.0),
            absorb=(*(absorb / clear), 1.0 / clear),
            sun_direction=(*self.sun_direction, 0.0),
            sun_color=(*sun, 1.0),
            daylight=(*daylight, 1.0),
            level=level,
            wave_height=wave_height,
            ripple_tile=tile,
            ripple_slope=self.sea_options["ripples"]
            * water.ripple_slope(tile)
            * (river[2] if river is not None else 1.0),
            still=0.0 if river is None else 1.0,
            haze=haze,
            mirror_height=max([s.high[2] - level for s in others] + [top - level]),
            relief=water.relief_gain(lead.display.normals),
            foam_box=self._water.foam_box,
            foam_amount=self._foam_amount(lead),
            foam_tile=min(water.FOAM_SHARE * tile, water.FOAM_TILE_MOST),
        )
        around = [mesh.material for _, mesh in self._around.values() if mesh is not None]
        for material in (*(s.mesh.material for _, s in seas), *around):
            material.pictures(*self._water.pictures)
            material.set(**values)

    def _grass_from(self, shown: _Shown, depth: float) -> float:
        """How high over the still water an item gets green (0: never): the bed drawn as
        sand, above a beach whose height goes with the water's depth, so a time has one
        picture and a flume a small beach."""
        from lagoonviz.render import solids

        display = shown.display
        sand = shown.kind == "bathymetry" and display.values is None and not display.solid
        return solids.BEACH_SHARE * depth if self.sea_options["grass"] and sand else 0.0

    def _shore_map(self, lead: _Shown):
        """Where the results have water, for what gets wet (made again when it changes)."""
        from lagoonviz.render import solids

        made = self._shore
        if made is None or made[0] is not lead.display.triangles:
            box, near = solids.shore(lead.display.positions, lead.display.triangles)
            texture = gfx.Texture(near, dim=2, colorspace="physical")
            made = self._shore = (lead.display.triangles, box, texture)
        return made[1:]

    def _foam_amount(self, lead: _Shown) -> float:
        from lagoonviz.render.foam_layer import FOAM_AMOUNTS

        if not self._water.has_foam or lead.display.values is not None:
            return 0.0
        return FOAM_AMOUNTS.get(getattr(lead.display, "foam", ""), 0.0)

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

    def set_sun_direction(self, direction, surroundings: bool = True) -> None:
        """Put the sun towards ``direction`` (a vector, z up), or back where the look
        puts it (None). ``surroundings``: the sky's sun glow moves along now (it takes
        a moment; while a slider moves, :meth:`refresh_surroundings` once it rests)."""
        if direction is None:
            self.sun_override = None
            self.sun_direction = _sun_direction(STYLES[self.style_name])
        else:
            d = np.asarray(direction, float)
            self.sun_override = d / max(float(np.linalg.norm(d)), 1e-12)
            self.sun_direction = self.sun_override
        self._light()
        self._shadow_fit = None
        self._fit_shadow()
        if surroundings:
            self.refresh_surroundings()

    def set_sky(self, sky: str | None) -> None:
        """The Sea look's weather (lagoonviz.core.looks.SKIES; None: its own): the light,
        the background and what the water and the materials reflect."""
        if sky == self.sky_override:
            return
        self.sky_override = sky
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
        if self._spray is not None and not options["spray"]:
            self._spray.set(None)

    def refresh_surroundings(self) -> None:
        """A cinematic look's surroundings again, with the sun's glow where the sun is
        now: the background and what the materials reflect (the glint on the water)."""
        preset = self.preset
        if preset is None or preset.background is not None and not self._shown:
            return
        from lagoonviz.render.cinematic import environment_texture, sun_key

        texture = environment_texture(preset.name, sun=sun_key(self.sun_direction), sky=preset.sky)
        if preset.background is None:
            self.scene.remove(self.background)
            self.background = _look_background(
                STYLES[self.style_name], self.sun_direction, preset.sky
            )
            self.scene.add(self.background)
        for shown in self._shown.values():
            material = getattr(shown.mesh, "material", None)
            if self._is_sea(material):
                material.surroundings = texture
            elif getattr(material, "env_map", None) is not None:
                material.env_map = texture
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
        low, high = corners
        seen = _seen_on(self.camera, renderer.logical_size, level, low, high)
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
        if (box_high[:2] - box_low[:2] > 0).all():
            self._fit_shadow((box_low, box_high), (low, high))

    def _update_lines(self, kind: str, shown: DisplaySurface) -> None:
        """Mooring lines and other segment data, drawn as screen-space lines.

        Line colours are computed here (one RGBA per vertex), which works the same
        on every pygfx version.
        """
        if not len(shown.segments):
            self.remove(shown.item_id)  # no lines at this time
            return
        order = shown.segments.astype(np.int64).ravel()
        positions = np.ascontiguousarray(shown.positions[order], dtype=np.float32)
        if shown.values is not None:
            rgba = colors(shown.values[order], shown.colormap, shown.vmin, shown.vmax, shown.bands)
        else:
            rgba = np.tile(np.array(_rgba(shown.color), np.float32), (order.size, 1))
        rgba = np.ascontiguousarray(rgba, dtype=np.float32)
        rgba[:, 3] = shown.opacity
        current = self._shown.get(shown.item_id)
        if current is not None and isinstance(current.mesh, gfx.Line):
            geometry = current.mesh.geometry
            if not (
                _update_buffer(geometry, "positions", positions)
                and _update_buffer(geometry, "colors", rgba)
            ):
                self.content.remove(current.mesh)
                current = None
        elif current is not None:
            self.content.remove(current.mesh)
            current = None
        if current is None:
            material = gfx.LineSegmentMaterial(thickness=shown.line_width, color_mode="vertex")
            line = gfx.Line(gfx.Geometry(positions=positions, colors=rgba), material)
            self.content.add(line)
            current = _Shown(line, kind, shown.colormap, shown.segments, shown.values is not None)
            self._shown[shown.item_id] = current
        current.mesh.material.thickness = shown.line_width
        current.low, current.high = _corners(positions)
        current.mesh.visible = shown.visible

    def _update_points(self, kind: str, shown: DisplaySurface) -> None:
        """Particles: one screen-space point each, coloured per point."""
        positions = np.ascontiguousarray(shown.positions, dtype=np.float32)
        if not len(positions):
            self.remove(shown.item_id)  # no particles at this time
            return
        if shown.values is not None:
            rgba = colors(shown.values, shown.colormap, shown.vmin, shown.vmax, shown.bands)
        else:
            rgba = np.tile(np.array(_rgba(shown.color), np.float32), (len(positions), 1))
        rgba = np.ascontiguousarray(rgba, dtype=np.float32)
        rgba[:, 3] = shown.opacity
        sizes = shown.point_sizes
        if sizes is not None and len(sizes) != len(positions):
            sizes = None
        current = self._shown.get(shown.item_id)
        if current is not None and isinstance(current.mesh, gfx.Points):
            geometry = current.mesh.geometry
            by_radius = getattr(current.mesh.material, "size_mode", "uniform") == "vertex"
            if (
                by_radius != (sizes is not None)
                or not _update_buffer(geometry, "positions", positions)
                or not _update_buffer(geometry, "colors", rgba)
                or (sizes is not None and not _update_buffer(geometry, "sizes", sizes))
            ):
                self.content.remove(current.mesh)
                current = None
        elif current is not None:
            self.content.remove(current.mesh)
            current = None
        if current is None:
            if sizes is not None:  # each particle its size in the model
                material = gfx.PointsMaterial(
                    color_mode="vertex", size_mode="vertex", size_space="world"
                )
                geometry = gfx.Geometry(
                    positions=np.array(positions), colors=np.array(rgba), sizes=np.array(sizes)
                )
            else:
                material = gfx.PointsMaterial(size=shown.point_size, color_mode="vertex")
                geometry = gfx.Geometry(positions=np.array(positions), colors=np.array(rgba))
            try:
                material.pick_write = True
            except AttributeError:
                pass
            points = gfx.Points(geometry, material)
            self.content.add(points)
            current = _Shown(points, kind, shown.colormap, None, shown.values is not None)
            self._shown[shown.item_id] = current
        if sizes is None:
            current.mesh.material.size = shown.point_size
        current.low, current.high = _corners(positions)
        current.mesh.visible = shown.visible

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
        self.background = _look_background(look, self.sun_override, self.sky_override)
        self.scene.add(self.background)
        self.sun_direction = (
            self.sun_override if self.sun_override is not None else _sun_direction(look)
        )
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
        for shown in list(self._shown.values()):  # coloured in one look, natural in the other
            if shown.given is not None and shown.display is not None:
                wanted = self.as_look(shown.kind, shown.given)
                if (wanted.values is None) != (shown.display.values is None):
                    self.update(shown.kind, shown.given)
        for item_id, borders in list(self._borders.items()):
            self.update_outlines(item_id, borders)
        if self._spray is not None and not self.sea:
            self._spray.set(None)
        self._refresh_stand()
        self._refresh_around()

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

    def set_marker(self, point: tuple[float, float, float] | None) -> None:
        """Show (or hide) the Probe tool's point: a small white cross with a dark
        edge, a fixed size on screen and drawn on top, so it stays visible at any zoom
        and on any colour."""
        if point is None:
            if self._marker is not None:
                self._marker.visible = False
            return
        if self._marker is None:
            try:
                material = gfx.PointsMarkerMaterial(
                    marker="plus", size=15, color="#ffffff", edge_color="#202020", edge_width=1.5
                )
            except (AttributeError, TypeError, ValueError):  # an older pygfx
                material = gfx.PointsMaterial(size=9, color="#ffffff")
            for name, value in (("depth_test", False), ("render_queue", 4000)):
                try:
                    setattr(material, name, value)
                except (AttributeError, ValueError, TypeError):
                    pass
            self._marker = gfx.Points(
                gfx.Geometry(positions=np.zeros((1, 3), np.float32)), material
            )
            self.scene.add(self._marker)
        _update_buffer(self._marker.geometry, "positions", np.array([point], np.float32))
        self._marker.visible = True

    def update_gauges(self, marks: GaugeMarks) -> None:
        """Wave gauges as thin staffs with a dot at the water, in their plot colours.

        The dots are drawn on top, like the Probe marker, so a gauge behind a wave
        crest is still found.
        """
        rgba = np.array([_rgba(c) for c in marks.colors], np.float32).reshape(-1, 4)
        staff_positions = np.array(marks.staffs.reshape(-1, 3), np.float32)
        staff_colors = np.array(np.repeat(rgba, 2, axis=0), np.float32)
        wet = np.isfinite(marks.dots[:, 2])
        dot_positions = np.array(marks.dots[wet], np.float32)
        dot_colors = np.array(rgba[wet], np.float32)
        group = self._gauges.get(marks.item_id)
        if group is not None and len(group.children) == (2 if wet.any() else 1):
            # while playing only the dots move: update the buffers in place
            staffs, *dots = group.children
            if (
                _update_buffer(staffs.geometry, "positions", staff_positions)
                and _update_buffer(staffs.geometry, "colors", staff_colors)
                and all(
                    _update_buffer(d.geometry, "positions", dot_positions)
                    and _update_buffer(d.geometry, "colors", dot_colors)
                    for d in dots
                )
            ):
                group.visible = marks.visible
                return
        self.remove_gauges(marks.item_id)
        group = gfx.Group()
        group.visible = marks.visible
        line_material = gfx.LineSegmentMaterial(thickness=2.5, color_mode="vertex")
        if not len(marks.dots):
            # a free surface line lies on the water it describes: draw it on top
            for name, value in (("depth_test", False), ("render_queue", 3900)):
                try:
                    setattr(line_material, name, value)
                except (AttributeError, ValueError, TypeError):
                    pass
        staffs = gfx.Line(
            gfx.Geometry(positions=staff_positions, colors=staff_colors), line_material
        )
        group.add(staffs)
        if wet.any():
            material = gfx.PointsMaterial(size=11, color_mode="vertex")
            for name, value in (("depth_test", False), ("render_queue", 3900)):
                try:
                    setattr(material, name, value)
                except (AttributeError, ValueError, TypeError):
                    pass
            dots = gfx.Points(gfx.Geometry(positions=dot_positions, colors=dot_colors), material)
            group.add(dots)
        self.scene.add(group)
        self._gauges[marks.item_id] = group

    def update_setup(self, marks) -> None:
        """The signs of a "Case set-up" item (:class:`SetupMarks`): thin lines and dots in
        their colours, faint areas (the still water, relaxation zones), and labels
        that keep their size on screen. Drawn again whenever the set-up changes."""
        self.remove_setup(marks.item_id)
        group = gfx.Group()
        group.visible = marks.visible
        corners = []
        for color, triangles in marks.faces:
            positions = np.ascontiguousarray(triangles.reshape(-1, 3), np.float32)
            indices = np.arange(len(positions), dtype=np.uint32).reshape(-1, 3)
            material = gfx.MeshBasicMaterial(color=color, opacity=0.16, side="both")
            for name, value in (("alpha_mode", "blend"), ("depth_write", False)):
                try:
                    setattr(material, name, value)
                except (AttributeError, ValueError, TypeError):
                    pass
            group.add(gfx.Mesh(gfx.Geometry(positions=positions, indices=indices), material))
        for color, segments in marks.lines:
            positions = np.ascontiguousarray(segments.reshape(-1, 3), np.float32)
            corners.append(positions)
            material = gfx.LineSegmentMaterial(thickness=1.8, color=color)
            group.add(gfx.Line(gfx.Geometry(positions=positions), material))
        for color, points in marks.points:
            positions = np.ascontiguousarray(points.reshape(-1, 3), np.float32)
            corners.append(positions)
            group.add(
                gfx.Points(
                    gfx.Geometry(positions=positions), gfx.PointsMaterial(size=7, color=color)
                )
            )
        for text, where, color in marks.labels:
            label = _label(text, where, color)
            if label is not None:
                group.add(label)
        if marks.highlight is not None:  # the command selected in the editor, on top
            segments, points = marks.highlight
            for name, positions in (("lines", segments), ("points", points)):
                if not len(positions):
                    continue
                positions = np.ascontiguousarray(positions.reshape(-1, 3), np.float32)
                corners.append(positions)
                if name == "lines":
                    material = gfx.LineSegmentMaterial(thickness=4.0, color=HIGHLIGHT)
                    shape = gfx.Line(gfx.Geometry(positions=positions), material)
                else:
                    material = gfx.PointsMaterial(size=13, color=HIGHLIGHT)
                    shape = gfx.Points(gfx.Geometry(positions=positions), material)
                for key, value in (("depth_test", False), ("render_queue", 3900)):
                    try:
                        setattr(material, key, value)
                    except (AttributeError, ValueError, TypeError):
                        pass
                group.add(shape)
        self.scene.add(group)
        self._setup[marks.item_id] = group
        if corners:
            every = np.concatenate(corners)
            every = every[np.isfinite(every).all(axis=1)]
            if len(every):
                self._setup_bounds[marks.item_id] = (every.min(axis=0), every.max(axis=0))

    def remove_setup(self, item_id: str) -> None:
        group = self._setup.pop(item_id, None)
        self._setup_bounds.pop(item_id, None)
        if group is not None:
            self.scene.remove(group)

    @property
    def setup_ids(self) -> list[str]:
        return list(self._setup)

    def update_background(self, shown) -> None:
        """A background map item (:class:`BackgroundMap`): its image on a horizontal
        rectangle in model coordinates, unlit, under the results."""
        positions, triangles, uv = shown.mesh()
        current = self._backgrounds.get(shown.item_id)
        if current is not None and current[1] == id(shown.image):
            mesh = current[0]
            if (
                _update_buffer(mesh.geometry, "positions", positions)
                and _update_buffer(mesh.geometry, "texcoords", uv)
                and _update_buffer(mesh.geometry, "indices", triangles)
            ):
                self._background_material(mesh.material, shown.opacity)
                mesh.visible = shown.visible
                return
        self.remove_background(shown.item_id)
        image = np.ascontiguousarray(shown.image, np.uint8)
        try:
            texture = gfx.Texture(image, dim=2, generate_mipmaps=True)
        except TypeError:  # older pygfx
            texture = gfx.Texture(image, dim=2)
        try:
            texture_map = gfx.TextureMap(
                texture, filter="linear", mipmap_filter="linear", wrap="clamp"
            )
        except (AttributeError, TypeError):
            texture_map = texture
        material = gfx.MeshBasicMaterial(map=texture_map, side="both")
        self._background_material(material, shown.opacity)
        geometry = gfx.Geometry(
            positions=np.array(positions, np.float32),
            indices=np.array(triangles, np.uint32),
            texcoords=np.array(uv, np.float32),
        )
        mesh = gfx.Mesh(geometry, material)
        mesh.visible = shown.visible
        mesh.receive_shadow = False
        mesh.cast_shadow = False
        self.scene.add(mesh)
        self._backgrounds[shown.item_id] = (mesh, id(shown.image))

    @staticmethod
    def _background_material(material, opacity: float) -> None:
        material.opacity = float(opacity)
        for name, value in (("alpha_mode", "blend" if opacity < 1.0 else "solid"),):
            try:
                setattr(material, name, value)
            except (AttributeError, ValueError, TypeError):
                pass

    def remove_background(self, item_id: str) -> None:
        found = self._backgrounds.pop(item_id, None)
        if found is not None:
            self.scene.remove(found[0])

    @property
    def background_ids(self) -> list[str]:
        return list(self._backgrounds)

    def set_outline(self, corners: np.ndarray | None, color: str = HIGHLIGHT) -> None:
        """A closed outline of four corners drawn over everything (the domain being
        drawn in the set-up), or None for none."""
        if corners is None or len(corners) < 2:
            if self._outline is not None:
                self.scene.remove(self._outline)
                self._outline = None
            return
        ring = np.asarray(corners, np.float32).reshape(-1, 3)
        ring = np.concatenate([ring, ring[:1]])
        segments = np.ascontiguousarray(np.repeat(ring, 2, axis=0)[1:-1])  # a, b, b, c, ...
        if self._outline is not None and _update_buffer(
            self._outline.geometry, "positions", segments
        ):
            return
        if self._outline is not None:
            self.scene.remove(self._outline)
        material = gfx.LineSegmentMaterial(thickness=2.5, color=color)
        for name, value in (("depth_test", False), ("render_queue", 3950)):
            try:
                setattr(material, name, value)
            except (AttributeError, ValueError, TypeError):
                pass
        self._outline = gfx.Line(gfx.Geometry(positions=segments), material)
        self.scene.add(self._outline)

    def set_sketch(
        self,
        segments: np.ndarray | None,
        points: np.ndarray | None = None,
        color: str = HIGHLIGHT,
        point_size: float = 11.0,
    ) -> None:
        """Lines (n, 2, 3) and dots (m, 3) drawn over everything, in one colour (a
        river bank being dragged); None for none."""
        if self._sketch is not None:
            self.scene.remove(self._sketch)
            self._sketch = None
        if segments is None and points is None:
            return
        group = gfx.Group()
        line_material = gfx.LineSegmentMaterial(thickness=2.0, color=color)
        dot_material = gfx.PointsMaterial(size=point_size, color=color)
        for material, queue in ((line_material, 3950), (dot_material, 4000)):
            for name, value in (("depth_test", False), ("render_queue", queue)):
                try:
                    setattr(material, name, value)
                except (AttributeError, ValueError, TypeError):
                    pass
        if segments is not None and len(segments):
            positions = np.ascontiguousarray(np.asarray(segments, np.float32).reshape(-1, 3))
            group.add(gfx.Line(gfx.Geometry(positions=positions), line_material))
        if points is not None and len(points):
            positions = np.ascontiguousarray(np.asarray(points, np.float32).reshape(-1, 3))
            group.add(gfx.Points(gfx.Geometry(positions=positions), dot_material))
        self.scene.add(group)
        self._sketch = group

    def plan_point(
        self, x: float, y: float, size: tuple[float, float]
    ) -> tuple[float, float] | None:
        """The model point (x, y) under a point of the view (pixels from the top left)
        in the 2D top view; None in any other view."""
        camera = self.camera
        if float(getattr(camera, "fov", 0.0) or 0.0) > 0:
            return None  # perspective: no plan to map to (orthographic is fov 0)
        direction = np.asarray(camera.world.forward, dtype=float)
        if abs(abs(direction[2]) - 1.0) > 1e-6:
            return None
        width, height = float(camera.width), float(camera.height)
        aspect = size[0] / max(size[1], 1)
        if width / max(height, 1e-12) < aspect:
            width = height * aspect
        else:
            height = width / aspect
        zoom = float(getattr(camera, "zoom", 1.0) or 1.0)
        width, height = width / zoom, height / zoom
        # the camera's own right and up (a 2D view may be turned about the vertical)
        try:
            right = np.asarray(camera.world.right, dtype=float)[:2]
            up = np.asarray(camera.world.up, dtype=float)[:2]
        except AttributeError:  # older pygfx: the 2D top view is not turned
            right, up = np.array([1.0, 0.0]), np.array([0.0, 1.0])
        centre = np.asarray(camera.world.position, dtype=float)[:2]
        u = (x / max(size[0], 1) - 0.5) * width
        v = (0.5 - y / max(size[1], 1)) * height
        point = centre + u * right + v * up
        return float(point[0]), float(point[1])

    def remove_gauges(self, item_id: str) -> None:
        group = self._gauges.pop(item_id, None)
        if group is not None:
            self.scene.remove(group)

    @property
    def gauge_ids(self) -> list[str]:
        return list(self._gauges)

    def remove(self, item_id: str) -> None:
        shown = self._shown.pop(item_id, None)
        if shown is not None:
            self.content.remove(shown.mesh)
        self._remove_stand(item_id)
        self._remove_around(item_id)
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

    def update_contours(self, item_id: str, lines: ContourLines | None) -> None:
        """Contour lines of an item (None or no segments: none), thin and dark."""
        self._update_overlay_lines(item_id, lines, 1.2)

    def update_iso_line(self, item_id: str, line) -> None:
        """A slice's iso-line (None: none), thicker than contour lines, in its colour."""
        self._update_overlay_lines(
            f"{item_id}#isoline", line, ISO_LINE_WIDTH, line.color if line is not None else None
        )

    def update_vectors(self, item_id: str, arrows: VectorArrows | None) -> None:
        """Arrows of an item (None or no segments: none), in their colour (white, black,
        grey) or the look's contour colour."""
        key = f"{item_id}#vectors"
        colour = arrows.color if arrows is not None else None
        if colour is not None:
            self._own_colours[key] = colour
        else:
            self._own_colours.pop(key, None)
            if arrows is not None:
                colour = STYLES[self.style_name].get("contours", "#1e2833")
        self._update_overlay_lines(key, arrows, 1.4, colour)

    def update_lic(self, item_id: str, texture) -> None:
        """An item's flow texture (core.lic.LicTexture; None: none): a mesh over it,
        unlit, the streaks' dark and light blended over the item's colours."""
        current = self._lics.get(item_id)
        if texture is None:
            if current is not None:
                self.scene.remove(current[0])
                del self._lics[item_id]
            return
        if current is not None and current[1] == id(texture.image):
            current[0].visible = texture.visible
            return
        if current is not None:
            self.scene.remove(current[0])
        image = np.ascontiguousarray(texture.image, np.uint8)
        try:
            gpu = gfx.Texture(image, dim=2, generate_mipmaps=True)
        except TypeError:  # older pygfx
            gpu = gfx.Texture(image, dim=2)
        try:
            texture_map = gfx.TextureMap(gpu, filter="linear", mipmap_filter="linear", wrap="clamp")
        except (AttributeError, TypeError):
            texture_map = gpu
        material = gfx.MeshBasicMaterial(map=texture_map, side="both")
        for name, value in (("alpha_mode", "blend"), ("depth_write", False)):
            try:
                setattr(material, name, value)
            except (AttributeError, ValueError, TypeError):
                pass
        geometry = gfx.Geometry(
            positions=np.ascontiguousarray(texture.positions, np.float32),
            indices=np.ascontiguousarray(texture.triangles, np.uint32),
            texcoords=np.ascontiguousarray(texture.texcoords, np.float32),
        )
        mesh = gfx.Mesh(geometry, material)
        mesh.visible = texture.visible
        mesh.receive_shadow = False
        mesh.cast_shadow = False
        self.scene.add(mesh)
        self._lics[item_id] = (mesh, id(texture.image))

    def update_trails(self, item_id: str, trails: Trails | None) -> None:
        """Paths of an item's particles (None or no segments: none), thin, in its colour."""
        self._update_overlay_lines(
            f"{item_id}#trails", trails, 1.0, trails.color if trails is not None else None
        )

    def update_outlines(self, item_id: str, outlines) -> None:
        """Borders of an AMR surface's refined patches (None: none), in their colour; not
        on the Sea look's natural water, where they would lie on it like ropes."""
        self._borders[item_id] = outlines
        shown = self._shown.get(item_id)
        if shown is not None and self._is_sea(shown.mesh.material) and shown.display is not None:
            outlines = outlines if shown.display.values is not None else None
        self._update_overlay_lines(
            f"{item_id}#outlines", outlines, 1.3, outlines.color if outlines is not None else None
        )

    def update_box(self, item_id: str, lines) -> None:
        """A volume's outline, the edges of its box (None: none), in its colour."""
        self._update_overlay_lines(
            f"{item_id}#box", lines, 1.6, lines.color if lines is not None else None
        )

    def update_side_line(self, item_id: str, lines) -> None:
        """A surface's outline in the 2D views from a side (None: none), as wide as
        the item sets it, in its colour."""
        self._update_overlay_lines(
            f"{item_id}#side",
            lines,
            lines.width if lines is not None else 0.0,
            lines.color if lines is not None else None,
        )

    def update_grid_lines(self, item_id: str, lines) -> None:
        """An AMR surface's grid lines (None: none), thinner than its patch outlines."""
        self._update_overlay_lines(
            f"{item_id}#grid", lines, 0.8, lines.color if lines is not None else None
        )

    def _update_overlay_lines(
        self, key: str, lines, thickness: float, color: str | None = None
    ) -> None:
        line = self._contours.get(key)
        if lines is None or not lines.segments.size:
            if line is not None:
                self.scene.remove(line)
                del self._contours[key]
            self._facing.pop(key, None)
            return
        positions = np.array(lines.segments.reshape(-1, 3), np.float32)
        if getattr(lines, "facing", False):
            self._facing[key] = (positions, self._camera_state())
            positions = self._towards_camera(positions)
        else:
            self._facing.pop(key, None)
        if line is not None and _update_buffer(line.geometry, "positions", positions):
            line.visible = lines.visible
            if color is not None:
                line.material.color = color
            line.material.thickness = thickness  # (a side line's width can change)
            return
        if line is not None:
            self.scene.remove(line)
        look = STYLES[self.style_name]
        material = gfx.LineSegmentMaterial(
            thickness=thickness, color=color or look.get("contours", "#1e2833")
        )
        line = gfx.Line(gfx.Geometry(positions=positions), material)
        line.visible = lines.visible
        self.scene.add(line)
        self._contours[key] = line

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

    # ------------------------------------------------------------- camera
    def bounds(self, visible_only: bool = True) -> tuple[np.ndarray, np.ndarray] | None:
        """(low, high) corners of the shown data, from the vertex arrays (finite values).

        Computed here rather than by pygfx, so hidden items, markers, gauges and the
        lights never change what "frame all" shows.
        """
        lows, highs = [], []
        for shown in self._shown.values():
            if visible_only and not shown.mesh.visible:
                continue
            if shown.low is None:
                shown.low, shown.high = _corners(shown.mesh.geometry.positions.data)
            if shown.low is not None:
                lows.append(shown.low)
                highs.append(shown.high)
        for item_id, (low, high) in self._setup_bounds.items():
            group = self._setup.get(item_id)
            if group is not None and (group.visible or not visible_only):
                lows.append(low)
                highs.append(high)
        if not lows:
            return None
        return np.min(lows, axis=0).astype(float), np.max(highs, axis=0).astype(float)

    def frame(self, view: str = "perspective") -> None:
        """Point the camera at everything visible from a named direction (from the
        top: the model's x to the right, its y up the screen, also for a model turned
        on the map; :meth:`point_north` turns it north up)."""
        direction, up = VIEWS[view]
        corners = self.bounds() or self.bounds(visible_only=False)
        if corners is None:
            return  # nothing to frame
        low, high = corners
        centre = (low + high) / 2
        radius = max(float(np.linalg.norm(high - low)) / 2, 1e-6)
        try:
            self.camera.show_object((*centre, radius), view_dir=direction, up=up)
        except (ValueError, TypeError):
            return
        self._fit_box(low, high, centre, np.asarray(direction, dtype=float))
        self._keep_z_up()
        self._framed = True

    def _fit_box(self, low, high, centre, direction) -> None:
        """Widen the view where the data's box does not fit.

        pygfx frames the bounding sphere into the mean of width and height, which in a
        wide window leaves the height short: a tall scene (strong vertical
        exaggeration) was cut off at the top and bottom. Flat scenes keep the view
        they had. Perspective is taken into account (the near side looks larger).
        """
        corners = np.array(
            [
                (x, y, z)
                for x in (low[0], high[0])
                for y in (low[1], high[1])
                for z in (low[2], high[2])
            ]
        )
        centre = np.asarray(centre, dtype=float)
        forward = direction / max(float(np.linalg.norm(direction)), 1e-12)
        perspective = float(self.camera.fov) > 0

        def half_seen() -> np.ndarray:
            """Half the width and height the box's corners take on the screen, at the
            distance of the centre (the near side larger in perspective)."""
            inverse = np.asarray(self.camera.world.inverse_matrix, dtype=float)
            seen = corners @ inverse[:3, :3].T + inverse[:3, 3]
            if perspective:
                to_centre = float(np.linalg.norm(np.asarray(self.camera.world.position) - centre))
                depth = np.maximum(-seen[:, 2], 1e-3 * max(to_centre, 1e-9))
                seen = seen[:, :2] * (to_centre / depth)[:, None]
            return np.abs(seen[:, :2]).max(axis=0)

        # the box fits as pygfx framed it: the view stays. Seen in perspective: a view
        # along a long domain (the front, since it looks along x) has its near end
        # larger, and was cut off when only the box's outline was checked
        first = half_seen()
        if (
            2 * FRAME_MARGIN * first[0] <= self.camera.width
            and 2 * FRAME_MARGIN * first[1] <= self.camera.height
        ):
            return
        for _ in range(6):  # moving back changes the perspective a little: repeat
            half = half_seen()
            width = max(float(self.camera.width), 2 * FRAME_MARGIN * float(half[0]))
            height = max(float(self.camera.height), 2 * FRAME_MARGIN * float(half[1]))
            if width <= self.camera.width * 1.0001 and height <= self.camera.height * 1.0001:
                return  # fits
            self.camera.width, self.camera.height = width, height
            extent = 0.5 * (width + height)
            self.camera.world.position = tuple(
                centre - forward * _fov_distance(self.camera.fov) * extent
            )
            self.camera.depth = extent

    def _keep_z_up(self) -> None:
        """pygfx makes the ``up`` of the last named view the axis the view orbits
        about; after the top view that was y, and turning then tipped the scene over.
        Orbiting is always about z, the vertical."""
        try:
            self.camera.world.reference_up = (0.0, 0.0, 1.0)
        except AttributeError:
            pass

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

    def point_under(self, renderer, position: tuple[float, float]) -> np.ndarray | None:
        """The point of a surface under a position on the screen (logical pixels),
        in the scene's coordinates; None: no surface there (sky, lines)."""
        info = renderer.get_pick_info(tuple(position))
        target = info.get("world_object")
        face, weights = info.get("face_index"), info.get("face_coord")
        if target is None or face is None or weights is None:
            return None
        geometry = getattr(target, "geometry", None)
        indices = getattr(getattr(geometry, "indices", None), "data", None)
        positions = getattr(getattr(geometry, "positions", None), "data", None)
        if indices is None or positions is None:
            return None
        corners = np.asarray(indices).reshape(-1, 3)[int(face)]
        weights = np.asarray(weights, float)[:3]
        point = weights @ np.asarray(positions, float)[corners]
        matrix = np.asarray(target.world.matrix, float)
        point = matrix[:3, :3] @ point + matrix[:3, 3]
        return point if np.isfinite(point).all() else None

    def anchor(self, renderer, screen: tuple[float, float]) -> bool:
        """Put the point the view turns, zooms and pans about onto the surface at a
        point of the screen (the middle of the view): the camera stays where it is
        and the picture does not change. It was the middle of the whole model as
        framed, often far beyond or below what the view looks at: turning swung the
        detail away, moving was too fast for it, zooming closed in on the far point
        by halves and never reached the detail. False: no surface there."""
        point = self.point_under(renderer, screen)
        if point is None:
            return False
        camera = self.camera
        # the pick is of the picture drawn last: right after Frame all or a named
        # view it may still be the one before, its point anywhere in this view
        size = renderer.logical_size
        wanted = (2.0 * screen[0] / size[0] - 1.0, 1.0 - 2.0 * screen[1] / size[1])
        clip = np.asarray(camera.camera_matrix, float) @ np.r_[np.asarray(point, float), 1.0]
        if clip[3] <= 0 or np.abs(clip[:2] / clip[3] - wanted).max() > 0.02:
            return False
        position = np.asarray(camera.world.position, float)
        forward = np.asarray(camera.world.forward, float)
        along = float((np.asarray(point, float) - position) @ forward)
        if not np.isfinite(along) or along <= 0:
            return False
        if float(camera.fov) > 0:
            from pygfx.cameras._perspective import fov_distance_factor

            distance = fov_distance_factor(float(camera.fov))
            if distance <= 0:
                return False
            extent = along / distance
            aspect = float(camera.width) / max(float(camera.height), 1e-12)
            camera.height = 2.0 * extent / (1.0 + aspect)
            camera.width = aspect * camera.height
            camera.depth = extent  # (the near clip plane a hundredth of it)
        else:  # orthographic: the camera itself is the point it turns about
            camera.world.position = tuple(position + forward * along)
        return True

    def pan(self, right: float, up: float) -> None:
        """Move the view sideways and up/down by fractions of what it shows."""
        state = self.camera.get_state()
        extent = float(state.get("width") or 1.0)
        matrix = np.asarray(self.camera.world.matrix, dtype=float)
        axes = matrix[:3, :2] / np.maximum(np.linalg.norm(matrix[:3, :2], axis=0), 1e-12)
        shift = axes @ np.array([right, up]) * extent
        self.camera.world.position = tuple(np.asarray(self.camera.world.position) + shift)

    def frame_once(self, view: str = "perspective") -> None:
        """Frame the scene the first time something is shown."""
        if not self._framed and (self._shown or self._setup_bounds):
            self.frame(view)

    def set_north(self, north) -> bool:
        """Which way north is in model coordinates (a unit (x, y) vector; None: the
        model's y), for :meth:`point_north`. The view keeps the model's axes when
        north becomes known (a case opened: from the top x to the right, y up); when
        north changes after that (the model turned on the map) the camera turns with
        it, so the map stays where it was on the screen and the model turns: in 3D
        about the vertical through the middle of the model, from the top about the
        middle of the view. True if it changed."""
        north = None if north is None else (float(north[0]), float(north[1]))
        if north is not None and abs(north[0]) < 1e-9 and north[1] > 0:
            north = None  # the model's y is north: as without
        if north == self.north:
            self._north_known = True
            return False
        before = _north_angle(self.north)
        self.north = north
        if self._north_known:
            forward = np.asarray(self.camera.world.forward, dtype=float)
            down = abs(abs(forward[2]) - 1.0) < 1e-6
            self._turn_camera(_north_angle(north) - before, self._view_centre() if down else None)
        self._north_known = True
        return True

    def point_north(self) -> None:
        """Turn the view so north (the model's y without a georeference) points up the
        screen: from the top straight up, in 3D away from the viewer, the tilt kept;
        about the point at the middle of the view."""
        nx, ny = self.north if self.north is not None else (0.0, 1.0)
        forward = np.asarray(self.camera.world.forward, dtype=float)
        if abs(abs(forward[2]) - 1.0) < 1e-6:  # straight down: north up the screen
            angle = _north_angle(self.north)
            self.camera.local.rotation = (0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2))
            return
        # the screen's up on the ground (for a view from above, where it looks; for a
        # view along the ground, where it looks)
        up = np.asarray(self.camera.world.up, dtype=float)
        heading = up[:2] if np.hypot(*up[:2]) > 1e-3 else forward[:2]
        if np.hypot(*heading) < 1e-9:
            return
        angle = math.atan2(ny, nx) - math.atan2(heading[1], heading[0])
        self._turn_camera(math.remainder(angle, 2 * math.pi), self._view_centre())

    def heading(self) -> float:
        """The view's turn about the vertical, in degrees from 0 to 360: where it
        looks on the ground (from the top: where the screen's up points), from the
        model's y towards its x (clockwise seen from above). 0 from the top: the
        model's y up the screen; 90: its x up."""
        forward = np.asarray(self.camera.world.forward, dtype=float)
        up = np.asarray(self.camera.world.up, dtype=float)
        ahead = up[:2] if np.hypot(*up[:2]) > 1e-3 else forward[:2]
        if np.hypot(*ahead) < 1e-9:
            return 0.0
        return math.degrees(math.atan2(ahead[0], ahead[1])) % 360.0

    def set_heading(self, degrees: float) -> None:
        """Turn the view about the vertical through the middle of the view to a
        :meth:`heading`, the tilt and the distance kept."""
        change = math.remainder(float(degrees) - self.heading(), 360.0)
        self._turn_camera(-math.radians(change), self._view_centre())

    def _view_centre(self) -> np.ndarray:
        """Where the middle of the view meets the level of the middle of the model."""
        corners = self.bounds() or self.bounds(visible_only=False)
        middle = (corners[0] + corners[1]) / 2 if corners is not None else np.zeros(3)
        position = np.asarray(self.camera.local.position, dtype=float)
        forward = np.asarray(self.camera.world.forward, dtype=float)
        if abs(forward[2]) < 1e-6:
            return middle
        reach = (middle[2] - position[2]) / forward[2]
        return position + max(reach, 0.0) * forward if reach > 0 else middle

    def _turn_camera(self, angle: float, pivot=None) -> None:
        """Turn the camera about the vertical through ``pivot`` (default: the middle
        of what is shown)."""
        if abs(angle) < 1e-12:
            return
        if pivot is None:
            corners = self.bounds() or self.bounds(visible_only=False)
            pivot = (corners[0] + corners[1]) / 2 if corners is not None else np.zeros(3)
        pivot = np.asarray(pivot, dtype=float)
        c, s = math.cos(angle), math.sin(angle)
        position = np.asarray(self.camera.local.position, dtype=float) - pivot
        position[:2] = (c * position[0] - s * position[1], s * position[0] + c * position[1])
        self.camera.local.position = tuple(position + pivot)
        turn = np.array([0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2)])
        self.camera.local.rotation = tuple(_quaternion_product(turn, self.camera.local.rotation))

    def set_plan(self, on: bool) -> None:
        """2D: the items are flat layers seen from above; the sun's shadows would only
        darken the lower layers, so they are off. The headlamp shines as in the 3D
        view, not straight down."""
        self.plan = bool(on)
        self.sun.cast_shadow = self._shadows(STYLES[self.style_name])
        self._shadow_fit = None
        self._fit_shadow()
        self._place_headlamp()
        self._refresh_stand()  # no stand in 2D
        self._refresh_around()

    def set_two_d(self, on: bool) -> None:
        """Any 2D view (from the top, the front or the side): a drawing straight at
        the items, without the sun's shadows (on a section seen from the side they
        were only diagonal bands)."""
        self.two_d = bool(on)
        self.sun.cast_shadow = self._shadows(STYLES[self.style_name])
        self._shadow_fit = None
        self._fit_shadow()
        self._refresh_around()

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

    def set_orthographic(self, orthographic: bool) -> None:
        self.camera.fov = 0 if orthographic else 45

    @property
    def orthographic(self) -> bool:
        return self.camera.fov == 0

    # ------------------------------------------------------------- camera state
    def camera_state(self) -> dict:
        """The camera as plain JSON-ready values (saved with the session)."""
        state = self.camera.get_state()
        return {
            key: (np.asarray(value).tolist() if not isinstance(value, bool | str) else value)
            for key, value in state.items()
            if isinstance(value, int | float | bool | str | tuple | list | np.ndarray)
        }

    def set_camera_state(self, state: dict) -> None:
        clean = {k: (tuple(v) if isinstance(v, list) else v) for k, v in state.items()}
        self._north_known = False  # the camera as it was saved, north and all
        try:
            self.camera.set_state(clean)
            if float(self.camera.fov) > 0:
                # the depth of the view as it is (a session saved zoomed in on a
                # detail kept the whole scene's: its near clip plane cut the detail)
                from lagoonviz.render.controls import view_depth

                self.camera.depth = view_depth(self.camera.width, self.camera.height)
            self._keep_z_up()
            self._framed = True
        except (KeyError, TypeError, ValueError):
            self.frame()

    def render(self, renderer: gfx.WgpuRenderer) -> None:
        self.fit_plan_depth()
        self.face_camera()
        self.apply_effects(renderer)
        self._close_dents()
        self._update_scenery()
        hidden = [
            self._shown[i].mesh
            for i in (self.scenery.hides if self.scenery is not None else ())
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
            )
            now = raw if made is None else replace(raw, positions=made[0], normals=made[1])
            if now is not shown.display:
                geometry = shown.mesh.geometry
                _update_buffer(geometry, "positions", now.positions)
                _update_buffer(geometry, "normals", now.normals)
                shown.low, shown.high = _corners(now.positions)
                shown.display = now
                self._update_around(item_id)
            self._dents[item_id] = (raw, now, tuple(bodies))

    def _update_scenery(self) -> None:
        """What stands round the results in the Sea and Harbour looks, as the options, the
        items and the quays of the session want it."""
        from lagoonviz.render import solids

        wanted = self.sea and not self.plan and not self.two_d and solids.available()
        bodies = [
            (i, s)
            for i, s in self._shown.items()
            if s.kind == "body" and s.display is not None and s.mesh.visible
        ]
        ships = {i: getattr(s.display, "ship", "") if wanted else "" for i, s in bodies}
        land = wanted and any(self.sea_options[k] for k in ("land", "trees", "houses"))
        quays = self.quays if wanted else []
        if self.scenery is None:
            if not (land or quays or any(ships.values())):
                return
            from lagoonviz.render.harbour import Scenery

            self.scenery = Scenery()
            self.scenery.waits = self.scenery_ready is None
            if self.scenery_ready is not None:
                self.scenery.ready = self.scenery_ready
        view = self.scenery
        if view.group.parent is None:
            self.scene.add(view.group)
        view.group.visible = wanted
        if not wanted:
            view.hides.clear()
            return
        from lagoonviz.render.cinematic import environment_texture, sun_key

        preset = self.preset
        view.light = preset.env_intensity
        view.set_surroundings(
            environment_texture(preset.name, sun=sun_key(preset.sun_direction), sky=preset.sky)
        )

        def extent(s) -> float:  # of several cases the largest one counts
            return 0.0 if s.low is None else float(np.ptp([s.low[:2], s.high[:2]], axis=0).max())

        seas = [s for _, s in self._seas()]
        level = self._water_level(max(seas, key=extent)) if seas else 0.0
        for item_id in list(view.hides - set(ships)):
            view.update_ships(item_id, None, None, level, "")
        for item_id, shown in bodies:
            view.update_ships(item_id, shown.mesh, shown.display, level, ships[item_id])
        beds = [
            s
            for s in self._shown.values()
            if s.kind == "bathymetry" and s.display is not None and s.mesh.visible
        ]
        beds.sort(key=extent, reverse=True)
        view.update_quays(quays, level, beds[0].display.positions if beds else None)
        bed = beds[0] if beds and land else None
        solid = [
            (i, s)
            for i, s in self._shown.items()
            if s.kind in ("structure", "dem", "body") and s.display is not None and s.mesh.visible
        ]
        view.update_land(
            None if bed is None else bed.display.positions,
            level,
            bool(self.sea_options["land"]),
            bool(self.sea_options["trees"]),
            bool(self.sea_options["houses"]),
            ((tuple(i for i, _ in solid), repr(quays)), lambda: _keep_off(solid, quays)),
            None if bed is None else self._surface("bathymetry", bed.display)[0],
            quays,
        )

    def _camera_state(self) -> tuple:
        camera = self.camera
        return (
            tuple(np.round(np.asarray(camera.world.position, float), 9)),
            tuple(np.round(np.asarray(camera.world.forward, float), 9)),
            float(camera.fov),
        )

    def _towards_camera(self, positions: np.ndarray) -> np.ndarray:
        """Points moved :data:`FACING_SHARE` of their distance towards the camera:
        where they were on the screen (along the line of sight; in parallel
        projection against the view), just in front of the surface they lie on."""
        camera = self.camera
        eye = np.asarray(camera.world.position, np.float64)
        points = np.asarray(positions, np.float64)
        if float(camera.fov) > 0.0:
            moved = points + FACING_SHARE * (eye - points)
        else:
            forward = np.asarray(camera.world.forward, np.float64)
            distance = np.linalg.norm(points - eye, axis=1, keepdims=True)
            moved = points - FACING_SHARE * distance * forward
        return moved.astype(np.float32)

    def face_camera(self) -> None:
        """The lines drawn on a slice, moved towards the camera as it is now (before
        each draw; only when the camera moved). On the slice itself they flickered
        in and out of it; lifted off it by a fixed amount they floated clear of it
        (a long flume) or sank into it (zoomed out)."""
        if not self._facing:
            return
        state = self._camera_state()
        for key, (positions, done) in list(self._facing.items()):
            line = self._contours.get(key)
            if line is None:
                del self._facing[key]
                continue
            if done == state:
                continue
            _update_buffer(line.geometry, "positions", self._towards_camera(positions))
            self._facing[key] = (positions, state)

    def fit_plan_depth(self) -> None:
        """2D from the top: the depth range of the camera over the flat layers alone.

        There every item is a flat layer a few metres over the next (the bed at 0, the
        free surface at 3: manager.PLAN_LAYERS) and its grid and contour lines a few
        centimetres over it. The orthographic camera's own depth range reaches 100
        times the view's size to both sides: kilometres for a large model, which left
        the depth buffer too coarse to tell the lines from their surface, so they
        vanished under it once the view was moved. In 3D the camera's own again."""
        camera = self.camera
        forward = np.asarray(camera.world.forward, dtype=float)
        if self.plan and camera.fov == 0 and forward[2] < -1.0 + 1e-6:
            height = float(camera.world.position[2])
            low, high = PLAN_DEPTH
            wanted = (height - high, height - low)  # distances along the view, down
            if camera.depth_range != wanted:
                camera.depth_range = wanted
            self._plan_depth = True
        elif getattr(self, "_plan_depth", False):
            camera.depth_range = None
            self._plan_depth = False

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
        coloured = any(s.has_values and s.mesh.visible for s in self._shown.values())
        wanted = self.sea and self.sea_options["film"] and not coloured
        wanted = wanted and not self.plan and not self.two_d
        kept = tuple(p for p in passes if p is not self._film)
        if wanted:
            if self._film is None:
                from lagoonviz.render.harbour import film_class

                self._film = film_class()()
            at = 1 if self._corners is not None and kept[:1] == (self._corners,) else 0
            kept = (*kept[:at], self._film, *kept[at:])
        if kept != passes:
            renderer.effect_passes = kept
        return kept

    def apply_effects(self, renderer) -> None:
        """The look's post effects on a renderer: the depth fog of the underwater look,
        before the renderer's anti-aliasing; nothing for the other looks."""
        passes = getattr(renderer, "effect_passes", None)
        if passes is None:
            return
        passes = self._shade_corners(renderer, tuple(passes))
        passes = self._grade(renderer, passes)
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
