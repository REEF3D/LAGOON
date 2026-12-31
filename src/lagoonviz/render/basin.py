# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The Wave basin look's own light (:mod:`lagoonviz.core.basin` has the hall it is in): the
colours of the hall's walls, windows and lamps, which the view shows and the water mirrors at
the right place; the net of light that the computed surface throws on the floor; and the tones
of the finished picture. From the film of the Istanbul tests of a floating breakwater.
"""

from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from lagoonviz.core.basin import CEILING, DECK, Hall
from lagoonviz.core.looks import LOOK_SUNS

#: the look's preset (lagoonviz.render.cinematic) and its surroundings are called so
NAME = "wave_basin"
#: what light loses in the water per unit of its way (red, green, blue), and the colour it
#: scatters back
ABSORB, SCATTER = (0.42, 0.075, 0.055), (0.010, 0.075, 0.095)
#: how bright what is mirrored may be over what a picture can hold: lamps, windows
LAMP, WINDOW_LOW, WINDOW_HIGH = (4.4, 4.2, 3.8), (0.62, 0.74, 0.82), (1.05, 1.25, 1.5)
#: how far soft light spreads that of the lamps and windows at 100 % [units of the hall]
SPREAD = 1.5
#: how fine the map of the light's net is at most
NET_CELLS = 640

#: the hall seen along a ray from inside it, in the hall's units from the basin's middle and
#: the still water; ``walls``: x, x, y, y; ``room``: the floor, the ceiling, how far
#: from the middle the lamps go, how deep the basin is. ``soft``: how wide an edge is, as a
#: share of the way to it; ``even``: how far their light is spread (0: lamps and windows as they
#: are), as much of it as before
WGSL = """
fn hall_line(x: f32, size: f32, wide: f32, soft: f32) -> f32 {
    let off = abs(x / size - floor(x / size + 0.5)) * size;
    let w = max(wide, 0.5 * soft);
    return (1.0 - smoothstep(w, w + max(0.004, soft), off)) * wide / w;
}
fn hall_within(x: f32, half: f32, soft: f32) -> f32 {
    let s = max(soft, 1e-4);
    return clamp((half - abs(x)) / s + 0.5, 0.0, 1.0);
}
fn hall_cell(x: f32, size: f32) -> f32 { return (fract(x / size) - 0.5) * size; }
// light from -half to half, spread by b. (tanh is 1 long before 9; of a large number it is not
// a number on some graphics cards, Apple's among them: what it lights would be black)
fn hall_soft(x: f32, half: f32, b: f32) -> f32 {
    let to = clamp(vec2<f32>(x + half, x - half) / b, vec2<f32>(-9.0), vec2<f32>(9.0));
    return 0.5 * (tanh(to.x) - tanh(to.y));
}
// the same of a row of them, one in each size
fn hall_row(x: f32, size: f32, half: f32, b: f32) -> f32 {
    let u = hall_cell(x, size);
    var s = 0.0;
    for (var k = -3; k <= 3; k++) { s += hall_soft(u + f32(k) * size, half, b); }
    return s;
}
// the ceiling's and the walls' colour at a place; way: 0 the ceiling, 1 a wall along y,
// 2 one along x, 3 that with the windows
fn hall_colour(q: vec3<f32>, way: i32, room: vec4<f32>, soft: f32, even: f32)
        -> vec3<f32> {
    let b = max(even, 0.6 * soft);
    if (way == 0) {
        var c = vec3<f32>(0.30, 0.31, 0.32) * 0.34;
        c *= 1.0 - 0.35 * hall_line(q.x + 1.2, 4.8, 0.12, soft) * max(1.0 - 2.0 * even, 0.0);
        if (even > 0.0) {
            return c + vec3<f32>(LAMP_COLOUR) * hall_row(q.x, 2.4, 0.14, b)
                * hall_row(q.y, 1.6, 0.72, b) * hall_soft(q.y, room.z, b);
        }
        let lamp = hall_within(hall_cell(q.x, 2.4), 0.14, soft)
            * hall_within(hall_cell(q.y, 1.6), 0.72, soft) * step(abs(q.y), room.z);
        return mix(c, vec3<f32>(LAMP_COLOUR), lamp);
    }
    let share = clamp(q.z / 5.0, 0.0, 1.0);
    let s = max(max(soft, 0.01), 0.6 * even);
    var c = mix(vec3<f32>(0.20, 0.25, 0.30), vec3<f32>(0.50, 0.51, 0.50),
        smoothstep(1.29 - s, 1.29 + s, q.z));
    c *= 1.0 - 0.12 * hall_line(select(q.x, q.y, way == 1), 2.6, 0.02, soft);
    c *= 0.40 + 0.10 * share;
    if (way == 3) {
        let top = room.y - 0.9;
        let middle = 0.5 * (1.7 + top);
        let across = hall_cell(q.x, 2.6);
        var pane = hall_within(across, 1.12, soft) * hall_within(q.z - middle, middle - 1.7, soft);
        pane *= 1.0 - max(hall_line(across, 100.0, 0.03, soft),
            hall_line(q.z - 1.7 - 0.58 * (top - 1.7), 100.0, 0.03, soft));
        if (even > 0.0) {
            pane = 0.97 * hall_row(q.x, 2.6, 1.12, b) * hall_soft(q.z - middle, middle - 1.7, b);
        }
        let sky = mix(vec3<f32>(WINDOW_LOW), vec3<f32>(WINDOW_HIGH),
            smoothstep(1.5, top + 0.1, q.z));
        c = mix(c, sky, pane);
    }
    return c;
}
fn hall_seen(q: vec3<f32>, d: vec3<f32>, walls: vec4<f32>, room: vec4<f32>, soft: f32,
        even: f32) -> vec3<f32> {
    let e = select(d, vec3<f32>(1e-6), abs(d) < vec3<f32>(1e-6));
    let tx = (select(walls.x, walls.y, e.x > 0.0) - q.x) / e.x;
    let ty = (select(walls.z, walls.w, e.y > 0.0) - q.y) / e.y;
    let tz = (room.y - q.z) / max(e.z, 1e-6);
    let t = max(min(min(tx, ty), tz), 0.0);
    let at = q + t * e;
    if (even > 0.0) {
        // (soft light knows no edges between the ceiling and the walls either: the colours on
        // both sides of a corner, that behind it as if its wall went on)
        let side = min(tx, ty);
        let up = q + min(tz, side + 2.0 * even) * e;
        let on = q + side * e;
        let high = min(on.z, room.y);
        let a = q + min(tx, side + 2.0 * even) * e;
        let b = q + min(ty, side + 2.0 * even) * e;
        let inside = select(b.x - walls.x, walls.y - b.x, e.x > 0.0);
        let beside = mix(hall_colour(vec3<f32>(a.xy, high), 1, room, soft * t, even),
            hall_colour(vec3<f32>(b.xy, high), select(2, 3, e.y > 0.0), room, soft * t, even),
            smoothstep(-even, even, inside));
        let over = hall_colour(up, 0, room, soft * t, even);
        return mix(over, beside, 1.0 - smoothstep(room.y - even, room.y + even, on.z));
    }
    // (seen flatly an edge along the way is as much softer)
    if (t == tz) { return hall_colour(at, 0, room, soft * t / max(e.z, 0.05), 0.0); }
    if (t == tx) { return hall_colour(at, 1, room, soft * t, 0.0); }
    return hall_colour(at, select(2, 3, e.y > 0.0), room, soft * t, 0.0);
}
"""
for _name, _value in (
    ("LAMP_COLOUR", LAMP),
    ("WINDOW_LOW", WINDOW_LOW),
    ("WINDOW_HIGH", WINDOW_HIGH),
):
    WGSL = WGSL.replace(_name, ", ".join(f"{v}" for v in _value))


def spread(soft_light: float) -> float:
    """How far the light is spread [units of the hall] at so much of the look's soft light."""
    return SPREAD * float(np.clip(soft_light, 0.0, 1.0)) ** 1.5


def room(hall: Hall) -> dict[str, tuple[float, ...]]:
    """What the shaders want to know of the hall: ``hall`` (where its middle is, the still
    water, the unit), ``hall_walls`` and ``hall_room``."""
    walls = hall.walls
    return {
        "hall": (*hall.middle, hall.level, hall.unit),
        "hall_walls": walls,
        "hall_room": (hall.decks, hall.ceiling, walls[3] - 1.5, hall.deep),
    }


# ======================================================================== the surroundings
def colours(d: np.ndarray, preset=None, light: float = 1.0) -> np.ndarray:
    """The hall round a basin of 16 by 12 units seen in directions ``d`` (..., 3) from its
    middle, as sRGB values: what bodies mirror and path tracing lights the scene with."""
    d = np.asarray(d, float)
    shape, d = d.shape, d.reshape(-1, 3)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    e = np.where(np.abs(d) < 1e-6, 1e-6, d)
    eye = np.array([0.0, 0.0, 1.0])
    low, high = np.array([-14.0, -10.5, DECK]), np.array([14.4, 10.5, CEILING])
    t = (np.where(e > 0, high, low) - eye) / e
    hit = t.argmin(1)
    p = eye + t[np.arange(len(e)), hit][:, None] * e
    x, y, z = p.T

    def cell(v, size):
        return ((v / size) % 1.0 - 0.5) * size

    wall = np.where(z[:, None] > 1.29, (0.50, 0.51, 0.50), (0.20, 0.25, 0.30))
    out = wall * (0.40 + 0.02 * z)[:, None]
    window = (hit == 1) & (e[:, 1] > 0) & (z > 1.7) & (z < 4.3)
    window &= (np.abs(cell(x, 2.6)) < 1.12) & (np.abs(cell(x, 2.6)) > 0.03)
    share = np.clip((z - 1.5) / 2.9, 0, 1)[:, None]
    sky = np.array(WINDOW_LOW) * (1 - share) + np.array(WINDOW_HIGH) * share
    out = np.where(window[:, None], light * sky, out)
    over, under = (hit == 2) & (e[:, 2] > 0), (hit == 2) & (e[:, 2] < 0)
    out[over] = np.array([0.30, 0.31, 0.32]) * 0.34
    lamp = over & (np.abs(cell(x, 2.4)) < 0.14) & (np.abs(cell(y, 1.6)) < 0.72) & (abs(y) < 9)
    out[lamp] = light * np.array(LAMP)
    out[under] = np.array([0.20, 0.215, 0.225]) * 0.75
    basin = under & (np.abs(x) < 8.0) & (np.abs(y) < 6.1)
    out[basin] = (0.10, 0.22, 0.27)
    return (np.clip(out, 0.0, None) ** (1 / 2.2)).reshape(shape)


# ======================================================================== the net of light
def light_in_water() -> np.ndarray:
    """Towards the light once it is in the water, a unit vector."""
    sun = np.asarray(LOOK_SUNS[NAME], float)
    sun /= np.linalg.norm(sun)
    flat = sun[:2] / 1.333
    return np.array([*flat, np.sqrt(1.0 - flat @ flat)])


class LightNet:
    """How much the computed surface bends the light together: the divergence of its slope [1/m]
    on a map over the water, from the surface's normals."""

    def __init__(self) -> None:
        self._made_for: tuple | None = None
        self._shares = None
        self.texture = None
        self.box = (0.0, 0.0, 0.0, 0.0)
        self._of = None

    def _canvas(self, points: np.ndarray):
        xy = points[np.isfinite(points).all(axis=1), :2]
        if len(xy) < 16:
            return None
        low, size = xy.min(0).astype(float), np.ptp(xy, axis=0).astype(float)
        if not (size > 0).all():
            return None
        cell = max(float(np.sqrt(size.prod() / len(xy))), float(size.max()) / NET_CELLS)
        shape = tuple(int(max(np.ceil(s / cell), 2)) for s in size[::-1])
        return SimpleNamespace(low=low, cell=cell, shape=shape)

    def at(self, points: np.ndarray, slopes: np.ndarray, wet=None, folds: bool = False):
        """The map for a surface: ``points`` (n, 3) and its slopes there (n, 2); ``folds``: one
        whose points are others at each time (CFD's). None without one."""
        if self._of is not None and self._of[0] is points and self._of[1] is wet:
            return self.texture
        there = np.isfinite(points).all(axis=1) & np.isfinite(slopes).all(axis=1)
        there = there if wet is None else there & wet
        made = self._map(points, np.where(there[:, None], slopes, 0.0), there, folds)
        self._of = (points, wet)
        if made is None:
            self.texture = None
            return None
        import pygfx as gfx

        canvas, bent = made
        texels = np.zeros((*canvas.shape, 4), np.float16)
        texels[..., 0] = np.clip(bent, -6.0e4, 6.0e4)
        self.box = (
            *map(float, canvas.low),
            canvas.shape[1] * canvas.cell,
            canvas.shape[0] * canvas.cell,
        )
        if self.texture is None or self.texture.data.shape != texels.shape:
            self.texture = gfx.Texture(texels, dim=2, colorspace="physical")
        else:
            self.texture.data[...] = texels
            self.texture.update_full()
        return self.texture

    def _map(self, points, slopes, there, folds):
        from scipy import ndimage

        if folds:
            canvas = self._canvas(points)
            if canvas is None:
                return None
            ny, nx = canvas.shape
            ij = ((points[there, :2] - canvas.low) / canvas.cell).astype(int)
            at = np.clip(ij[:, 1], 0, ny - 1) * nx + np.clip(ij[:, 0], 0, nx - 1)
            much = np.bincount(at, minlength=ny * nx).reshape(ny, nx).astype(float)
            slope = [np.bincount(at, slopes[there, k], ny * nx).reshape(ny, nx) for k in range(2)]
            soft = 1.6
        else:
            xy = points[:, :2]
            if self._made_for is None or not np.array_equal(self._made_for[0], xy, equal_nan=True):
                canvas = self._canvas(points)
                if canvas is None:
                    return None
                from lagoonviz.render.wetness import weights

                self._made_for = xy.copy(), canvas, *weights(canvas, points)
            canvas, cells, shares = self._made_for[1:]
            slope = []
            for v in (there.astype(np.float32), slopes[:, 0], slopes[:, 1]):
                full = np.zeros(canvas.shape, np.float32)
                full.flat[cells] = shares @ v.astype(np.float32)
                slope.append(full)
            much, slope = slope[0], slope[1:]
            soft = 1.0
        # (smooth where there is water only: it does not bend at a wall)
        full = ndimage.gaussian_filter(np.minimum(much, 1.0) if not folds else much, soft)
        sx, sy = (ndimage.gaussian_filter(s, soft) / np.maximum(full, 1e-3) for s in slope)
        bent = np.gradient(sx, canvas.cell, axis=1) + np.gradient(sy, canvas.cell, axis=0)
        dry = ndimage.maximum_filter(much < 0.3, 3)
        bent[dry] = 0.0
        return canvas, bent


# ======================================================================== the walls
@lru_cache(maxsize=1)
def shell_class():
    """The material of the hall's walls and ceiling, made on the first use."""
    import pygfx as gfx
    from pygfx.renderers.wgpu import register_wgpu_render_function
    from pygfx.renderers.wgpu.shaders.meshshader import MeshShader

    class ShellMaterial(gfx.MeshBasicMaterial):
        uniform_type = dict(
            gfx.MeshBasicMaterial.uniform_type,
            hall="4xf4",
            hall_walls="4xf4",
            hall_room="4xf4",
            way="i4",
            even="f4",
        )

        def set(self, **values) -> None:
            for name, value in values.items():
                self.uniform_buffer.data[name] = value
            self.uniform_buffer.update_full()

    @register_wgpu_render_function(gfx.Mesh, ShellMaterial)
    class ShellShader(MeshShader):
        def get_code(self):
            code = super().get_code()
            code = code.replace(
                "let physical_albedo = diffuse_color.rgb;",
                """
    let shell_at = (varyings.world_pos - u_material.hall.xyz) / u_material.hall.w;
    let shell_soft = 0.7 * max(length(dpdx(shell_at)), length(dpdy(shell_at)));
    let shell_light = hall_colour(shell_at, u_material.way, u_material.hall_room, shell_soft,
        select(0.0, u_material.even, u_material.way == 0));
    let physical_albedo = min(shell_light, vec3<f32>(1.0));
""",
                1,
            )
            return code.replace("@fragment", WGSL + "\n@fragment", 1)

    return ShellMaterial


#: which wall is which in :data:`WGSL`
WAYS = {"ceiling": 0, "x low": 1, "x high": 1, "y low": 2, "y high": 3}


def shell_meshes(hall: Hall) -> list:
    """The walls and the ceiling; each is seen from inside only."""
    import pygfx as gfx

    from lagoonviz.core.basin import shell

    out = []
    for name, corners in shell(hall).items():
        points = corners.reshape(-1, 3)
        geometry = gfx.Geometry(
            positions=points, indices=np.arange(len(points), dtype=np.uint32).reshape(-1, 3)
        )
        material = shell_class()(side="front")
        material.set(**room(hall), way=WAYS[name])
        mesh = gfx.Mesh(geometry, material)
        mesh.cast_shadow = mesh.receive_shadow = False
        mesh.is_shell = True
        out.append(mesh)
    return out


# ======================================================================== the picture's tones
_TONES = """
    fn tones_hash(p: vec2<f32>) -> f32 {
        let q = fract(p * vec2<f32>(0.1031, 0.1030));
        let r = q + dot(q, q.yx + 33.33);
        return fract((r.x + r.y) * r.x);
    }
    @fragment
    fn fs_main(varyings: Varyings) -> @location(0) vec4<f32> {
        let color = textureLoad(colorTex, vec2<i32>(varyings.position.xy), 0);
        let size = vec2<f32>(textureDimensions(colorTex));
        let x = max(color.rgb, vec3<f32>(0.0));
        // a film's curve, a little contrast, darker corners
        var y = x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14);
        y = pow(clamp(y, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
        let off = 2.0 * y - 1.0;
        y += 0.20 * (y - 0.45) * (1.0 - off * off);
        let at = 2.0 * varyings.position.xy / size - 1.0;
        y *= 1.0 - 0.10 * pow(dot(at, at), 1.3);
        y += 0.010 * (tones_hash(varyings.position.xy) - 0.5);
        return vec4<f32>(pow(clamp(y, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2)), color.a);
    }
"""


@lru_cache(maxsize=1)
def tones_class():
    """The pass over the finished picture, made on the first use."""
    from pygfx.renderers.wgpu import EffectPass

    class TonesPass(EffectPass):
        wgsl = _TONES

    return TonesPass
