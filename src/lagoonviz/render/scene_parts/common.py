# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""What the renderer's parts share: styles, materials' helpers, shown items."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pygfx as gfx

from lagoonviz.core.colormaps import lut, normalize
from lagoonviz.core.data.manager import DisplaySurface
from lagoonviz.core.looks import DEFAULT_SUN
from lagoonviz.render.cinematic import PRESETS, uses_picture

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


def _look_background(
    look: dict, sun=None, weather: str | None = None, texture=None
) -> gfx.Background:
    """A look's background: its colour gradient, or a cinematic look's surroundings
    (with the sun's glow towards ``sun`` and its ``weather``, None: the look's own), or a
    ``texture`` of them."""
    name = look.get("cinematic")
    preset = PRESETS.get(name) if name else None
    if preset is not None and preset.background is None:
        from lagoonviz.render.cinematic import environment_texture, sun_key

        key = sun_key(sun if sun is not None else preset.sun_direction)
        texture = texture or environment_texture(name, sun=key, sky=weather or preset.sky)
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


def _plain_solid(shown) -> bool:
    """A structure that may be a town: not of rocks, not coloured by a result."""
    display = shown.display
    return shown.kind == "structure" and display.values is None and display.material != "rock"


def _keep_off(solid, quays, view=None, houses: bool = False) -> np.ndarray:
    """Points nothing is planted near: of the shown structures and bodies, on quays. Those of
    the houses drawn for solids (of the scenery ``view``) only with ``houses``: all over them."""
    if view is None:
        points = [
            s.display.positions[:: max(len(s.display.positions) // 4000, 1)] for _, s in solid
        ]
    else:
        points = [view.around(i, s.display) for i, s in solid]
    if houses:
        from lagoonviz.core import solid_buildings

        at = solid_buildings.places(view.houses()[1])
        points.append(np.column_stack([at, np.zeros(len(at))]))
    for q in quays:
        a, b = np.array(q["start"], float), np.array(q["end"], float)
        d = b - a
        left = np.array([-d[1], d[0]]) / max(float(np.hypot(*d)), 1e-9)
        u, v = np.meshgrid(np.linspace(0, 1, 60), np.linspace(0, q["deep"], 20))
        at = a + u.reshape(-1, 1) * d + v.reshape(-1, 1) * left
        points.append(np.column_stack([at, np.zeros(len(at))]))
    if not points:
        return np.zeros((0, 3))
    points = np.concatenate(points)
    return points[np.isfinite(points).all(axis=1)]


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


def _surface_texcoords(shown: DisplaySurface) -> np.ndarray:
    if shown.values is None:
        return np.zeros(shown.positions.shape[0], np.float32)
    unit = normalize(shown.values, shown.vmin, shown.vmax)
    return _texel_coords(unit, shown.colormap, BAND_TEXELS if shown.bands else None)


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


def _srgb_to_linear(colours: np.ndarray) -> np.ndarray:
    """Colours as in "#rrggbb" (0..1) as light, which vertex colours are."""
    c = np.asarray(colours, np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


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
    #: the points' own colours last uploaded (painted bodies)
    paint: np.ndarray | None = None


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
