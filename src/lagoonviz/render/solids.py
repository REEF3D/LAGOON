# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Light on what stands and floats in the Sea look: bodies, structures, stones, land.

pygfx's physical material lights a surface by the sun, its shadow and the sky it mirrors.
Outdoors by the sea there is more to it, added here to that material's own shader:

- **wet** up to where the waves reach: darker and glossier, by the material (sand and
  stone drink water in, paint hardly). Only near water of the results (:func:`shore`): low
  land that is dry there stays dry;
- **grass** on land above the beach, where it is wished for (the bed drawn as sand): in
  patches, drier towards the beach, earth where it is too steep;
- light **from the water** on what faces down to it, in the water's colour;
- **weathering** of painted bodies whose parts are known (:func:`~lagoonviz.core.coral.
  shapes.stl_rest`): plates with joints, bent in a little between their frames, dirt and
  rust running down, a deck with wet places, glass that mirrors. Drawn, in the body's own
  frame, so it moves with it;
- the **haze** of the air over a distance, the same as over the water.

:func:`solid_classes` also has a pass over the finished picture that darkens **corners**:
where a surface is hemmed in by others less of the sky reaches it (under a jetty, between
stones, where a pile meets the water). It works from the depth picture.

The shader's code is pygfx's with lines put in at places it is known by; where a pygfx
version does not have them, :func:`available` says so and the look uses the plain material.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

#: how much darker wet surfaces are (1: black), by material; others (paint) a little
WET = {"sand": 0.36, "rock": 0.36, "concrete": 0.34, "wood": 0.34, "steel": 0.10, "plain": 0.2}
WET_ELSE = 0.08

#: how high over the still water grass begins, in shares of the water's largest depth
BEACH_SHARE = 0.05

_FUNCTIONS = """
fn solid_hash(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(0.1031, 0.1030));
    let r = q + dot(q, q.yx + 33.33);
    return fract((r.x + r.y) * r.x);
}
fn solid_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    var f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(solid_hash(i), solid_hash(i + vec2<f32>(1.0, 0.0)), f.x),
        mix(solid_hash(i + vec2<f32>(0.0, 1.0)), solid_hash(i + vec2<f32>(1.0, 1.0)), f.x), f.y);
}
// noise of a size [m], about 0; none where a pixel is larger (it would flicker)
fn solid_patches(p: vec2<f32>, size: f32, pixel: f32) -> f32 {
    let turned = vec2<f32>(0.8 * p.x - 0.6 * p.y, 0.6 * p.x + 0.8 * p.y);
    let seen = 1.0 - smoothstep(0.25, 0.7, pixel / size);
    return (solid_noise(turned / size + 17.3 * size) - 0.5) * seen;
}
// tufts and hummocks: heights of the grass [m]
fn solid_tufts(p: vec2<f32>, pixel: f32) -> f32 {
    return 0.55 * solid_patches(p, 3.1, pixel) + 0.22 * solid_patches(p, 0.9, pixel)
        + 0.07 * solid_patches(p, 0.23, pixel);
}
"""

#: painted bodies: their plates, joints, dirt and rust, by the place in their own frame
_WEATHER = """
struct Worn { albedo: vec3<f32>, rough: f32, dents: f32, gloss: f32 };
fn solid_line(x: f32, period: f32, half_: f32, pixel: f32) -> f32 {
    let off = abs(fract(x / period + 0.5) - 0.5) * period;
    let w = max(half_, 0.6 * pixel);
    return (1.0 - smoothstep(0.6 * w, 1.4 * w, off)) * min(half_ / w, 1.0);
}
fn solid_worn(r: vec3<f32>, face: vec3<f32>, code: f32, paint: vec3<f32>, pixel: f32) -> Worn {
    var out: Worn;
    out.albedo = paint;
    out.rough = 0.42;
    out.dents = 0.0;
    out.gloss = 0.0;
    let kind = floor(code);
    let size = fract(code) * 1000.0;
    let ship = size > 40.0;
    let f = abs(face);
    let level = f.z > 0.75;
    let q = select(vec2<f32>(select(r.y, r.x, f.y > f.x), r.z), r.xy, level);
    let near = 1.0 - smoothstep(0.02, 0.10, pixel);
    if (kind == 1.0) {  // glass, with a rim of salt
        out.albedo = vec3<f32>(0.012, 0.016, 0.018);
        out.rough = 0.05 + 0.10 * solid_noise(q * 3.1);
        out.gloss = 1.0;
        return out;
    }
    if (kind == 3.0) {
        out.rough = 0.9;
        out.albedo = paint * (0.85 + 0.3 * solid_noise(q * 7.0));
        return out;
    }
    let broad = solid_noise(q * 0.23 + 3.7) + 0.5 * solid_noise(q * 0.61 + 1.9)
        + 0.25 * solid_noise(q * 1.7) - 0.875;
    let grain = (solid_noise(q * 5.3) - 0.5) * (1.0 - smoothstep(0.05, 0.15, pixel))
        + 0.7 * (solid_noise(q * 19.0) - 0.5) * (1.0 - smoothstep(0.015, 0.05, pixel));
    if (level && (kind == 2.0 || kind == 4.0)) {
        // a deck: a rough coat worn by wheels and feet, wet in its hollows
        let worn = solid_noise(vec2<f32>(q.x * 0.35, q.y * 1.9) + 11.0);
        out.albedo = paint
            * clamp(1.0 + 0.40 * broad + 0.30 * grain - 0.28 * worn * worn, 0.3, 1.5);
        if (kind == 4.0) {  // its markings, scuffed
            let scuffs = smoothstep(0.52, 0.80, solid_noise(q * vec2<f32>(2.1, 3.7)) + 0.45 * grain
                + 0.25 * broad);
            out.albedo = mix(out.albedo, vec3<f32>(0.10, 0.115, 0.12), 0.55 * scuffs);
        }
        let joint = solid_line(q.x + 1.1, 6.0, 0.012, pixel) + solid_line(q.y, 2.4, 0.012, pixel);
        out.albedo *= 1.0 - 0.35 * min(joint, 1.0);
        let wet = smoothstep(0.02, 0.38, broad + 0.20 * grain + 0.10);
        out.albedo *= 1.0 - 0.45 * wet;
        out.rough = mix(0.88, 0.16, wet * 0.92);
        out.dents = 0.0018 * grain * (1.0 - wet);
        return out;
    }
    // plates: a little lighter or darker each, with a joint around them
    let plate = select(vec2<f32>(1.15, 0.72), vec2<f32>(7.2, 2.3), ship);
    let row = floor(q.y / plate.y);
    let at = vec2<f32>(q.x + 0.43 * plate.x * (row - 2.0 * floor(row / 2.0)), q.y);
    let own = solid_hash(floor(at / plate) + 13.0) - 0.5;
    let half_ = select(0.004, 0.011, ship);
    let joint = min(solid_line(at.x, plate.x, half_, pixel)
        + solid_line(at.y, plate.y, half_, pixel), 1.0);
    var tone = 1.0 + 0.06 * own + 0.16 * broad + 0.05 * grain;
    // rain and spray run down: long streaks of dirt
    if (!level) {
        let run = solid_noise(vec2<f32>(q.x * 2.9, q.y * 0.21))
            + 0.6 * solid_noise(vec2<f32>(q.x * 8.3, q.y * 0.35)) - 0.8;
        tone -= select(0.05, 0.26, ship) * max(run, 0.0) * (0.45 + 0.55 * near);
    }
    out.albedo = paint * clamp(tone, 0.3, 1.4) * (1.0 - select(0.45, 0.30, ship) * joint);
    out.rough = select(0.24, 0.50, ship) + 0.16 * broad + 0.10 * grain;
    if (ship) {
        // the plates bend in between their frames (0.7 m apart)
        let way = 3.14159 * at.x / 0.70;
        out.dents = (0.0042 * abs(sin(way)) + 0.010 * (solid_noise(at / vec2<f32>(1.9, 1.3)) - 0.5))
            * (1.0 - smoothstep(0.08, 0.30, pixel));
        if (!level) {
            // rust: here and there a bolt or a weld, and what runs down from it
            let cell = vec2<f32>(1.7, 2.9);
            let c = floor(q / cell);
            let there = solid_hash(c + 71.3);
            if (there > 0.70) {
                let spot = (c + vec2<f32>(0.15 + 0.7 * solid_hash(c + 5.1),
                    0.55 + 0.4 * solid_hash(c + 9.7))) * cell;
                let down = spot.y - q.y;
                let wide = 0.025 + 0.05 * (there - 0.70) / 0.30 + 0.02 * max(down, 0.0);
                let side = (q.x - spot.x + 0.03 * sin(5.0 * q.y)) / max(wide, 0.7 * pixel);
                let long_ = 0.35 + 1.5 * solid_hash(c + 2.2);
                let run = exp(-side * side) * step(-0.03, down) * exp(-max(down, 0.0) / long_)
                    * min(wide / (0.7 * pixel), 1.0);
                out.albedo = mix(out.albedo, vec3<f32>(0.17, 0.066, 0.024), 0.62 * run);
                out.rough = mix(out.rough, 0.9, run);
            }
        }
    }
    return out;
}
"""

#: (a line of pygfx's shader, what it becomes)
_CHANGES = (
    (
        "varyings.geometry_normal = vec3<f32>(raw_normal);",
        """
    varyings.geometry_normal = vec3<f32>(raw_normal);
    $$ if weathered
    varyings.solid_rest = vec4<f32>(load_s_rest(i0));
    $$ endif""",
    ),
    (
        "let physical_albedo = diffuse_color.rgb;",
        """
    // wet from the water up to where the waves reach, with an uneven edge
    let solid_over = varyings.world_pos.z - u_material.sea_level;
    let solid_reach = max(u_material.wave_reach, 1e-6);
    let solid_edge = solid_noise(varyings.world_pos.xy / solid_reach * 0.7) - 0.5;
    let solid_at = (varyings.world_pos.xy - u_material.shore_box.xy) / u_material.shore_box.zw;
    let solid_wet = u_material.has_sea * textureSampleLevel(t_shore, s_shore, solid_at, 0.0).r
        * (1.0 - smoothstep(0.55, 1.0, solid_over / solid_reach + 0.5 * solid_edge));
    // grass above the beach
    let solid_xy = varyings.world_pos.xy - u_material.shore_box.xy;
    let solid_pixel = max(length(dpdx(solid_xy)), length(dpdy(solid_xy)));
    var solid_green = 0.0;
    var solid_ground = diffuse_color.rgb;
    if (u_material.grass_from > 0.0) {
        let large = solid_patches(solid_xy, 71.0, solid_pixel)
            + 0.6 * solid_patches(solid_xy, 23.0, solid_pixel);
        let small = solid_patches(solid_xy, 6.7, solid_pixel)
            + 0.7 * solid_patches(solid_xy, 1.9, solid_pixel);
        let fine = solid_patches(solid_xy, 0.47, solid_pixel)
            + 0.8 * solid_patches(solid_xy, 0.11, solid_pixel);
        let above = solid_over / u_material.grass_from - 1.0;
        solid_green = smoothstep(-0.15, 0.25, above + 0.9 * large + 0.9 * small + 0.5 * fine);
        let dry = clamp(0.32 + 0.9 * large + 0.6 * small + 0.55 * exp(-2.0 * max(above, 0.0)),
            0.0, 1.0);
        var grass = mix(vec3<f32>(0.070, 0.125, 0.026), vec3<f32>(0.200, 0.190, 0.075), dry);
        grass *= clamp(1.0 + 0.7 * small + 1.1 * fine, 0.35, 1.8);
        // too steep for it: earth
        let steep = 1.0 - smoothstep(0.55, 0.75, abs(surface_normal.z) + 0.15 * small);
        grass = mix(grass, vec3<f32>(0.150, 0.110, 0.070) * (1.0 + fine), steep);
        solid_ground = mix(solid_ground, grass, solid_green);
    }
    $$ if weathered
    let solid_r = varyings.solid_rest.xyz;
    let solid_dx = dpdx(solid_r);
    let solid_dy = dpdy(solid_r);
    let solid_rx = dpdx(varyings.world_pos);
    let solid_ry = dpdy(varyings.world_pos);
    let solid_own = max(length(solid_dx), length(solid_dy));
    let solid_face = cross(solid_dx, solid_dy) / max(length(cross(solid_dx, solid_dy)), 1e-20);
    var solid_look = solid_worn(solid_r, solid_face, max(varyings.solid_rest.w, 0.0),
        solid_ground, solid_own);
    let solid_hx = dpdx(solid_look.dents);
    let solid_hy = dpdy(solid_look.dents);
    let solid_known = varyings.solid_rest.w >= 0.0 && u_material.weathering > 0.5;
    if (solid_known) { solid_ground = solid_look.albedo; }
    $$ endif
    let physical_albedo = solid_ground * (1.0 - u_material.wet * solid_wet);
""",
    ),
    (
        "geometry.normal = normal;",
        """
        if (solid_green > 0.0) {
            let e = max(solid_pixel, 0.03);
            let here = solid_tufts(solid_xy, solid_pixel);
            let slope = vec2<f32>(
                solid_tufts(solid_xy + vec2<f32>(e, 0.0), solid_pixel) - here,
                solid_tufts(solid_xy + vec2<f32>(0.0, e), solid_pixel) - here) / e;
            let up = select(-surface_normal, surface_normal, surface_normal.z > 0.0);
            normal = normalize(mix(normal, normalize(up - vec3<f32>(slope, 0.0)), solid_green));
        }
        $$ if weathered
        if (solid_known) {
            // the slope of the dents (Mikkelsen's bump mapping without tangents)
            let r1 = cross(solid_ry, normal);
            let r2 = cross(normal, solid_rx);
            let det = dot(solid_rx, r1);
            let slope = sign(det) * (solid_hx * r1 + solid_hy * r2);
            if (abs(det) > 1e-12) { normal = normalize(abs(det) * normal - slope); }
        }
        $$ endif
        geometry.normal = normal;""",
    ),
    (
        "// Punctual light",
        """
        material.roughness = mix(material.roughness, 1.0, solid_green);
        $$ if weathered
        if (solid_known) {
            material.roughness = clamp(solid_look.rough, 0.05, 1.0);
            if (solid_look.gloss > 0.0) { material.specular_color = vec3<f32>(0.06); }
        }
        $$ endif
        material.roughness = mix(material.roughness, 0.30, 1.3 * u_material.wet * solid_wet);
        // Punctual light""",
    ),
    (
        "// Combine direct and indirect light",
        """
    $$ if lighting
    // light that comes back up from the water, on what looks down to it
    let solid_down = clamp(0.10 - 0.90 * normal.z, 0.0, 1.0);
    reflected_light.indirect_diffuse += u_material.has_sea * physical_albedo * solid_down
        * u_material.from_water.rgb * exp(-max(solid_over, 0.0) / (12.0 * solid_reach));
    $$ endif
    // Combine direct and indirect light""",
    ),
    (
        "// Environment mapping",
        """
    $$ if USE_IBL is defined
    if (u_material.has_sea > 0.5 && !is_orthographic()) {
        let solid_way = u_stdinfo.cam_transform_inv[3].xyz - varyings.world_pos;
        let solid_haze = 1.0 - exp(-length(solid_way) / u_material.haze);
        let solid_far = normalize(vec3<f32>(solid_way.x, -solid_way.y, 0.03 * length(solid_way)));
        let solid_air = srgb2physical(textureSampleLevel(t_env_map, s_env_map, solid_far, 3.0).rgb);
        physical_color = mix(physical_color, solid_air * 0.94, solid_haze);
    }
    $$ endif
    // Environment mapping""",
    ),
)

_CORNERS = """
    fn solid_point(at: vec2<i32>, size: vec2<f32>) -> vec3<f32> {
        let inside = clamp(at, vec2<i32>(0), vec2<i32>(size) - 1);
        let d = textureLoad(depthTex, inside, 0);
        let ndc = vec2<f32>((vec2<f32>(inside) + 0.5) / size * 2.0 - 1.0);
        let p = u_effect.back * vec4<f32>(ndc.x, -ndc.y, d, 1.0);
        return p.xyz / p.w;
    }

    @fragment
    fn fs_main(varyings: Varyings) -> @location(0) vec4<f32> {
        let at = vec2<i32>(varyings.position.xy);
        let color = textureLoad(colorTex, at, 0);
        let size = vec2<f32>(textureDimensions(depthTex));
        if (textureLoad(depthTex, at, 0) >= 0.999999) { return color; }
        let p = solid_point(at, size);  // in the camera's frame: it looks along -z
        // the surface's normal from the nearer neighbours (no slope across an edge)
        let r = solid_point(at + vec2<i32>(1, 0), size) - p;
        let l = p - solid_point(at - vec2<i32>(1, 0), size);
        let u = p - solid_point(at + vec2<i32>(0, 1), size);
        let o = solid_point(at - vec2<i32>(0, 1), size) - p;
        let dx = select(l, r, abs(r.z) < abs(l.z));
        let dy = select(o, u, abs(u.z) < abs(o.z));
        let n = normalize(cross(dx, dy));
        // as far as some pixels show, but no more than the largest corner
        let away = select(-p.z, 1.0, u_effect.parallel > 0.5);
        let metre = u_effect.pixels / max(away, 1e-6);  // pixels of a metre here
        let reach = min(u_effect.reach, 0.055 * size.y / metre);
        let wide = reach * metre;
        if (wide < 2.0) { return color; }
        let turn = 6.2831853 * fract(52.9829189 * fract(dot(
            varyings.position.xy, vec2<f32>(0.06711056, 0.00583715))));
        var hidden = 0.0;
        for (var i = 0; i < 18; i++) {
            let share = (f32(i) + 0.5) / 18.0;
            let angle = f32(i) * 2.3999632 + turn;
            let step = vec2<f32>(cos(angle), sin(angle)) * wide * sqrt(share);
            let v = solid_point(at + vec2<i32>(round(step)), size) - p;
            let far = length(v);
            let near = clamp(1.0 - far / reach, 0.0, 1.0);
            hidden += max(dot(v, n) / max(far, 1e-9) - 0.12, 0.0) * near;
        }
        let open = clamp(1.0 - u_effect.strength * hidden / 18.0, 0.25, 1.0);
        return vec4<f32>(color.rgb * open, color.a);
    }
"""


#: the map of where water is: cells across its longer side
SHORE_CELLS = 512


def shore(positions, triangles) -> tuple[tuple[float, float, float, float], np.ndarray]:
    """(box, map) of where the results have water, and close by: the box as x, y, width and
    height, the map as float16 (rows along y), 1 at the water and 0 two cells from it."""
    from scipy import ndimage

    p = np.asarray(positions)
    used = np.zeros(len(p), bool)
    used[np.asarray(triangles).ravel()] = True
    xy = p[used, :2]
    xy = xy[np.isfinite(xy).all(axis=1)]
    if not len(xy):
        return (0.0, 0.0, 1.0, 1.0), np.zeros((1, 1, 1), np.float16)
    low, size = xy.min(axis=0), np.maximum(np.ptp(xy, axis=0), 1e-9)
    spacing = float(np.sqrt(size.prod() / len(xy)))  # of the grid: no holes in the map
    cell = max(float(size.max()) / SHORE_CELLS, 1.5 * spacing)
    low = low - 4 * cell
    n = np.ceil(size / cell).astype(int) + 8
    i, j = ((xy - low) / cell).astype(int).T
    water = np.zeros((n[1], n[0]), np.float32)
    water[np.minimum(j, n[1] - 1), np.minimum(i, n[0] - 1)] = 1.0
    near = ndimage.maximum_filter(water, size=5)
    near = ndimage.gaussian_filter(near, 0.8)
    near[[0, -1]] = near[:, [0, -1]] = 0.0  # what lies past the map is dry
    box = (*map(float, low), *map(float, n * cell))
    return box, near[..., None].astype(np.float16)


@lru_cache(maxsize=1)
def _no_shore():
    import pygfx as gfx

    return gfx.Texture(np.zeros((1, 1, 1), np.float16), dim=2, colorspace="physical")


@lru_cache(maxsize=1)
def solid_classes():
    """(the solid material, the corners' pass), made when first used: pygfx is only
    imported then."""
    import pygfx as gfx
    from pygfx.renderers.wgpu import (
        Binding,
        EffectPass,
        GfxSampler,
        GfxTextureView,
        register_wgpu_render_function,
    )
    from pygfx.renderers.wgpu.shaders.meshshader import MeshPhysicalShader

    class SolidMaterial(gfx.MeshPhysicalMaterial):
        """A physical material by the sea; :meth:`set` its settings before a draw."""

        uniform_type = dict(
            gfx.MeshPhysicalMaterial.uniform_type,
            from_water="4xf4",
            shore_box="4xf4",
            sea_level="f4",
            wave_reach="f4",
            wet="f4",
            haze="f4",
            has_sea="f4",
            grass_from="f4",
            weathering="f4",
        )

        from_the_sea = True  # it wants the settings of the sea it stands in

        def __init__(self, *args, wet: float = WET_ELSE, **kwargs):
            super().__init__(*args, **kwargs)
            self._store.shore = _no_shore()
            self.set(wet=wet, has_sea=0.0, haze=1.0, wave_reach=1.0)

        @property
        def shore(self):
            """The map of where water is near (a texture over ``shore_box``)."""
            return self._store.shore

        @shore.setter
        def shore(self, texture) -> None:
            if self._store.shore is not texture:
                self._store.shore = texture

        def set(self, **values) -> None:
            for name, value in values.items():
                self.uniform_buffer.data[name] = value
            self.uniform_buffer.update_full()

    @register_wgpu_render_function(gfx.Mesh, SolidMaterial)
    class SolidShader(MeshPhysicalShader):
        def get_bindings(self, wobject, shared, scene):
            result = super().get_bindings(wobject, shared, scene)
            view = GfxTextureView(wobject.material._store.shore, view_dim="2d")
            sampler = GfxSampler("linear", "clamp-to-edge")
            group = dict(result.get(3, {}))  # (after the physical material's own)
            first = max(group, default=-1) + 1
            bindings = {
                first: Binding("s_shore", "sampler/filtering", sampler, "FRAGMENT"),
                first + 1: Binding("t_shore", "texture/auto", view, "FRAGMENT"),
            }
            self.define_bindings(3, bindings)
            result[3] = {**group, **bindings}
            rest = getattr(wobject.geometry, "rest", None)
            self["weathered"] = rest is not None
            if rest is not None:
                own = {0: Binding("s_rest", "buffer/read_only_storage", rest, "VERTEX")}
                self.define_bindings(4, own)
                result[4] = own
            return result

        def get_code(self):
            code = super().get_code()
            for line, instead in _CHANGES:
                code = code.replace(line, instead, 1)
            functions = _FUNCTIONS + (_WEATHER if self["weathered"] else "")
            return code.replace("@fragment", functions + "\n@fragment", 1)

    class CornersPass(EffectPass):
        USES_DEPTH = True
        uniform_type = dict(
            EffectPass.uniform_type,
            back="4x4xf4",
            pixels="f4",
            reach="f4",
            strength="f4",
            parallel="f4",
        )
        wgsl = _CORNERS

        def set(self, camera, height: float, reach: float, strength: float = 3.6) -> None:
            """For ``camera`` and a picture ``height`` pixels high: corners up to ``reach``
            metres wide."""
            projection = np.asarray(camera.projection_matrix, np.float64)
            self._uniform_data["back"] = np.linalg.inv(projection).T
            self._uniform_data["pixels"] = 0.5 * height * abs(projection[1, 1])
            self._uniform_data["reach"] = reach
            self._uniform_data["strength"] = strength
            self._uniform_data["parallel"] = float(projection[3, 2] == 0.0)

    return SolidMaterial, CornersPass


_LENS = """
    fn lens_hash(p: vec2<f32>) -> f32 {
        let q = fract(vec3<f32>(p.xyx) * 0.1031);
        let r = q + dot(q, q.yzx + 33.33);
        return fract((r.x + r.y) * r.z);
    }
    fn lens_light(at: vec2<f32>) -> vec3<f32> {
        return textureSampleLevel(colorTex, texSampler, at, 0.0).rgb;
    }

    @fragment
    fn fs_main(varyings: Varyings) -> @location(0) vec4<f32> {
        let size = vec2<f32>(textureDimensions(colorTex));
        let at = varyings.texCoord;
        let own = textureLoad(colorTex, vec2<i32>(varyings.position.xy), 0);
        var c = own.rgb;
        // bright light spreads a little in the glass: three rings around the pixel
        var glow = vec3<f32>(0.0);
        for (var i = 0; i < 18; i++) {
            let a = 2.3999632 * f32(i) + 0.7;
            let r = size.y * 0.030 * sqrt((f32(i) + 0.5) / 18.0);
            let s = lens_light(at + vec2<f32>(cos(a), sin(a)) * r / size);
            glow += max(s - 0.62, vec3<f32>(0.0));
        }
        c += u_effect.glow * glow / 18.0;
        // darker towards the corners
        let off = (at - 0.5) * vec2<f32>(size.x / size.y, 1.0);
        c *= 1.0 - 0.17 * smoothstep(0.35, 1.05, length(off));
        // the film's curve, on what the eye makes of the light: deep shadows, soft highlights
        c = pow(max(c * u_effect.exposure, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
        let mean = dot(c, vec3<f32>(0.30, 0.59, 0.11));
        c = mix(vec3<f32>(mean), c, u_effect.colour);
        let x = c;
        let curve = x * x * (3.0 - 2.0 * x);
        c = mix(x, curve, u_effect.contrast);
        // cool in the shadows, warm in the light
        c += (1.0 - smoothstep(0.0, 0.5, mean)) * vec3<f32>(-0.012, -0.002, 0.010)
            + smoothstep(0.5, 1.0, mean) * vec3<f32>(0.010, 0.004, -0.012);
        // grain, coarser than a pixel
        let g = floor(varyings.position.xy * 720.0 / size.y);
        let grain = lens_hash(g + u_effect.frame * vec2<f32>(37.0, 17.0)) - 0.5;
        c += u_effect.grain * grain * (1.0 - 0.6 * mean);
        c = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
        return vec4<f32>(pow(c, vec3<f32>(2.2)), own.a);
    }
"""


@lru_cache(maxsize=1)
def lens_class():
    """The pass over the finished picture that makes it look taken by a film camera."""
    from pygfx.renderers.wgpu import EffectPass

    class LensPass(EffectPass):
        uniform_type = dict(
            EffectPass.uniform_type,
            glow="f4",
            exposure="f4",
            contrast="f4",
            colour="f4",
            grain="f4",
            frame="f4",
        )
        wgsl = _LENS

        def __init__(self) -> None:
            super().__init__()
            self.set()

        def set(self, glow=0.55, exposure=1.0, contrast=0.62, colour=1.06, grain=0.022) -> None:
            values = dict(
                glow=glow, exposure=exposure, contrast=contrast, colour=colour, grain=grain
            )
            for name, value in values.items():
                self._uniform_data[name] = value

        def at(self, time: float) -> None:
            """The grain of the picture at a time of the data."""
            self._uniform_data["frame"] = (1000.0 * time) % 971.0

    return LensPass


@lru_cache(maxsize=1)
def available() -> bool:
    """This pygfx's shader has the places the light is put in at."""
    try:
        from pygfx.renderers.wgpu import load_wgsl

        code = load_wgsl("mesh.wgsl")
        solid_classes()
    except (ImportError, AttributeError, TypeError, OSError):
        return False
    return all(line in code for line, _ in _CHANGES)
