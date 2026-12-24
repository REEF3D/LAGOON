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
fn solid_fbm(p: vec2<f32>, octaves: i32) -> f32 {
    var q = p;
    var sum = 0.0;
    var share = 0.5;
    for (var i = 0; i < octaves; i++) {
        sum += share * solid_noise(q);
        q = q * 2.03 + vec2<f32>(17.1, 5.3);
        share *= 0.5;
    }
    return sum;
}
// 1 on the lines ``size`` apart, ``wide`` wide, fading where a pixel is wider
fn solid_lines(x: f32, size: f32, wide: f32, pixel: f32) -> f32 {
    let off = abs(fract(x / size + 0.5) - 0.5) * size;
    let soft = max(wide, pixel);
    return (1.0 - smoothstep(0.5 * soft, soft, off)) * min(wide / soft, 1.0);
}
// the fine detail and the weather on a surface of a kind (lagoonviz.core.scenery.DETAILS),
// at a place of its own frame: its colour, and in w how much of it is glass
fn solid_detail(kind: i32, base: vec3<f32>, at: vec3<f32>, n: vec3<f32>, pixel: f32)
        -> vec4<f32> {
    let upright = abs(n.z) < 0.6;
    let along = select(at.x, at.y, abs(n.x) > 0.7);
    var c = base;
    if (kind == 1) {  // containers: dirt, rust that runs down
        c *= 0.70 + 0.42 * solid_fbm(vec2<f32>(at.x * 0.35 + at.y, at.z * 0.5), 4);
        let rust = smoothstep(0.72, 0.95, solid_noise(vec2<f32>(along * 1.9, at.z * 0.25)))
            * (1.0 - smoothstep(0.2, 0.6, pixel));
        c = mix(c, vec3<f32>(0.20, 0.10, 0.05), 0.35 * rust);
        if (upright) { c *= 1.0 - 0.22 * solid_lines(along, 0.29, 0.10, pixel); }
    } else if (kind == 2) {  // a hull: red below the water line, a white line, plates, rust
        let worn = solid_fbm(vec2<f32>(at.x * 0.05, at.z * 0.35), 4);
        c *= 0.84 + 0.32 * worn;
        let runs = smoothstep(0.70, 0.97, solid_noise(vec2<f32>(at.x * 0.55, at.z * 0.05 + 3.0)));
        c = mix(c, vec3<f32>(0.24, 0.13, 0.07), 0.40 * runs * smoothstep(0.45, 0.7, worn));
        let e = max(0.05, pixel);
        let line = smoothstep(1.25 - e, 1.25, at.z) * (1.0 - smoothstep(1.55, 1.55 + e, at.z));
        c = mix(c, vec3<f32>(0.60, 0.60, 0.57), line);
        let red = vec3<f32>(0.27, 0.055, 0.040) * (0.8 + 0.4 * worn);
        c = mix(red, c, smoothstep(1.25 - e, 1.25, at.z));
        c *= 0.55 + 0.45 * smoothstep(-0.1, 0.8, at.z);
        c *= 1.0 - 0.16 * max(solid_lines(at.x, 11.0, 0.10, pixel),
            solid_lines(at.z, 2.6, 0.10, pixel));
    } else if (kind == 3 || kind == 4) {  // concrete, asphalt: stains, joints, wheel tracks
        let worn = solid_fbm(vec2<f32>(at.x * 0.12 + at.z, at.y * 0.12 + at.z * 0.3), 5);
        c *= 0.70 + 0.58 * worn;
        if (!upright) {
            c *= 1.0 - 0.35 * solid_lines(at.x, 10.0, 0.08, pixel);
            c *= 1.0 - 0.28 * solid_lines(at.y, 7.5, 0.08, pixel);
            let tracks = solid_noise(vec2<f32>(at.x * 0.03, at.y * 1.6));
            c *= 1.0 - 0.24 * smoothstep(0.58, 0.9, tracks);
        } else {
            let runs = solid_noise(vec2<f32>(along * 0.6, at.z * 0.10));
            c = mix(c, vec3<f32>(0.12, 0.11, 0.08), 0.45 * smoothstep(0.55, 0.9, runs));
        }
    } else if (kind == 5) {  // leaves: light and dark tufts, darker low down
        c *= 0.42 + 1.2 * solid_fbm(vec2<f32>(at.x + 0.7 * at.z, at.y - 0.6 * at.z) * 0.9, 4);
    } else if (kind == 6) {  // rows of windows
        c *= 0.86 + 0.24 * solid_fbm(vec2<f32>(along * 0.2, at.z * 0.2), 3);
        if (upright) {
            let far = smoothstep(0.22, 0.7, pixel);
            let floors = fract(at.z / 2.9);
            let across = fract(along / 2.4);
            let pane = f32(floors > 0.44 && floors < 0.72 && across > 0.33 && across < 0.67);
            let glass = mix(pane, 0.095, far);
            return vec4<f32>(mix(c, vec3<f32>(0.035, 0.045, 0.055), glass), glass);
        }
    } else if (kind == 7) {
        return vec4<f32>(vec3<f32>(0.02, 0.03, 0.035), 1.0);
    } else if (kind == 8) {  // sheds: sheet metal, gates
        c *= 0.74 + 0.42 * solid_fbm(vec2<f32>(along * 0.05, at.z * 0.22), 4);
        if (upright) {
            c *= 1.0 - 0.14 * solid_lines(along, 0.9, 0.35, pixel);
            let gate = fract(along / 14.0);
            if (gate > 0.4 && gate < 0.68 && fract(at.z / 9.0) < 0.62) { c *= 0.6; }
        }
    } else {  // paint
        c *= 0.84 + 0.30 * solid_fbm(vec2<f32>(at.x * 0.3 + at.y * 0.2, at.z * 0.3), 3);
    }
    return vec4<f32>(c, 0.0);
}
// the light that shines out of a surface after sunset: lamps, lit rooms
fn solid_shine(kind: i32, base: vec3<f32>, at: vec3<f32>, n: vec3<f32>, pixel: f32)
        -> vec3<f32> {
    if (kind == 9) { return 9.0 * base; }
    if (kind != 6 || abs(n.z) >= 0.6) { return vec3<f32>(0.0); }
    let along = select(at.x, at.y, abs(n.x) > 0.7);
    let room = vec2<f32>(along / 2.4, at.z / 2.9);
    let cell = floor(room);
    // (each wall has rooms of its own)
    let wall = floor(select(at.y, at.x, abs(n.x) > 0.7) * 0.31);
    let draw = solid_hash(cell + vec2<f32>(wall * 7.3, wall * 1.7));
    let on = f32(draw < 0.42);
    let tone = mix(vec3<f32>(1.0, 0.42, 0.12), vec3<f32>(1.0, 0.68, 0.36), fract(draw * 37.0));
    let inner = fract(room);
    let pane = f32(inner.y > 0.44 && inner.y < 0.72 && inner.x > 0.33 && inner.x < 0.67);
    let share = mix(mix(pane, 0.095, smoothstep(0.22, 0.7, pixel)) * on, 0.095 * 0.42,
        smoothstep(1.2, 4.0, pixel));
    return tone * share * (0.5 + 1.1 * fract(draw * 91.0));
}
// what a mountain side has between the land's points: heights [m]
fn solid_crags(p: vec2<f32>, pixel: f32) -> f32 {
    return 34.0 * solid_patches(p, 95.0, pixel) + 13.0 * solid_patches(p, 38.0, pixel)
        + 4.0 * solid_patches(p, 13.0, pixel) + 1.0 * solid_patches(p, 4.0, pixel);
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
    var solid_rough = 0.0;  // crags and gullies that the land's triangles do not have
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
        // banks too steep for sand: stones
        let bank = vec3<f32>(0.17, 0.155, 0.13) * (0.6 + 0.9 * solid_fbm(solid_xy * 0.8, 3));
        if (u_material.alpine.x > 0.0) {
            // a rocky coast: no sand above the water, forest, heather over the tree line,
            // rock where it is steep, snow on the tops
            let broad = solid_patches(solid_xy, 610.0, solid_pixel)
                + 0.7 * solid_patches(solid_xy, 230.0, solid_pixel);
            let up = abs(surface_normal.z);
            let grain = solid_fbm(solid_xy * 0.021 + vec2<f32>(solid_over * 0.03), 5);
            let runs = solid_noise(vec2<f32>((solid_xy.x - solid_xy.y) * 0.05, solid_over * 0.012));
            var rock = mix(vec3<f32>(0.115, 0.115, 0.118), vec3<f32>(0.300, 0.290, 0.270), grain);
            rock *= 0.72 + 0.5 * runs + 0.5 * small + 0.4 * fine;
            // dark where the water reaches
            rock *= mix(0.42, 1.0, smoothstep(0.3, 1.4, above + 1.0 + 0.5 * small));
            let tree_line = u_material.alpine.x * (1.0 + 0.30 * broad);
            let woods = solid_patches(solid_xy, 11.0, solid_pixel)
                + 0.6 * solid_patches(solid_xy, 5.0, solid_pixel);
            var forest = mix(vec3<f32>(0.026, 0.050, 0.022), vec3<f32>(0.060, 0.092, 0.030),
                clamp(0.35 + 0.8 * large + 0.5 * broad, 0.0, 1.0));
            forest *= clamp(1.0 + 1.5 * woods, 0.25, 2.0);
            var heath = mix(vec3<f32>(0.085, 0.105, 0.038), vec3<f32>(0.150, 0.105, 0.055),
                clamp(0.5 + 0.8 * large + 0.6 * broad, 0.0, 1.0));
            heath *= clamp(1.0 + 0.8 * small + 0.8 * fine, 0.4, 1.7);
            var cover = mix(grass, forest, smoothstep(12.0, 40.0, solid_over + 25.0 * large));
            cover = mix(cover, heath, smoothstep(0.85, 1.10, solid_over / tree_line));
            // the higher, the barer; none on cliffs
            let bare = smoothstep(1.0, 2.0, solid_over / tree_line + 0.6 * large);
            let holds = (1.0 - 0.75 * bare) * smoothstep(0.56 + 0.22 * bare, 0.76 + 0.16 * bare,
                up + 0.16 * large + 0.10 * small);
            let snow_line = u_material.alpine.y * (1.0 - 0.22 * broad - 0.10 * large);
            let snow = smoothstep(0.94, 1.08, solid_over / snow_line)
                * smoothstep(0.52, 0.72, up + 0.22 * large + 0.12 * small);
            solid_green = smoothstep(-0.35, 0.15, above + 0.9 * large + 0.9 * small) * holds;
            solid_ground = mix(solid_ground, rock, smoothstep(-1.5, -1.1, above + 0.15 * small));
            solid_ground = mix(solid_ground, cover, solid_green);
            solid_ground = mix(solid_ground, vec3<f32>(0.74, 0.77, 0.82), snow);
            solid_green *= 1.0 - snow;
            solid_rough = (1.0 - 0.85 * snow) * smoothstep(4.0, 60.0, solid_over);
        } else {
            solid_ground = mix(solid_ground, bank, steep);
            solid_ground = mix(solid_ground, grass, solid_green);
        }
    }
    var solid_glass = 0.0;
    // after sunset: what lamps throw on it, what shines by itself
    var solid_lamps = vec3<f32>(0.0);
    if (u_material.lamps > 0.0) {
        let there = (varyings.world_pos.xy - u_material.glow_box.xy) / u_material.glow_box.zw;
        let faces = 0.45 + 0.55 * clamp(surface_normal.z, 0.0, 1.0);
        solid_lamps = textureSampleLevel(t_glow, s_glow, there, 0.0).rgb * faces
            * (1.0 - smoothstep(0.75, 1.1, solid_over / u_material.glow_top));
    }
    var solid_light = vec3<f32>(0.0);
    if (u_material.detail > -0.5) {
        let own = u_wobject.world_transform_inv * vec4<f32>(varyings.world_pos, 1.0);
        let facing = transpose(u_wobject.world_transform) * vec4<f32>(surface_normal, 0.0);
        let made = solid_detail(i32(u_material.detail + 0.5), solid_ground, own.xyz / own.w,
            normalize(facing.xyz), solid_pixel);
        solid_ground = made.rgb;
        solid_glass = made.w;
        if (u_material.lamps > 0.0) {
            solid_light = solid_shine(i32(u_material.detail + 0.5), diffuse_color.rgb,
                own.xyz / own.w, normalize(facing.xyz), solid_pixel);
        }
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
        if (solid_rough > 0.0) {
            let e = max(solid_pixel, 0.5);
            let here = solid_crags(solid_xy, solid_pixel);
            let slope = vec2<f32>(
                solid_crags(solid_xy + vec2<f32>(e, 0.0), solid_pixel) - here,
                solid_crags(solid_xy + vec2<f32>(0.0, e), solid_pixel) - here) / e;
            let up = select(-normal, normal, surface_normal.z > 0.0);
            normal = normalize(up - solid_rough * vec3<f32>(slope, 0.0));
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
        material.roughness = mix(material.roughness, 0.08, solid_glass);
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
    reflected_light.indirect_diffuse += u_material.lamps * (physical_albedo * solid_lamps
        + solid_light);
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


def glow_map(lamps: np.ndarray, level: float, cells: int = 700):
    """(box, map, height) of the light that ``lamps`` (n, 8: lagoonviz.core.scenery.Solids)
    throw on the ground: the box as x, y, width and height, the map as float16 (rows along y;
    red, green, blue), and how high over the water the highest hangs; None without any."""
    lamps = np.asarray(lamps, float).reshape(-1, 8)
    lamps = lamps[lamps[:, 7] > 0]
    if not len(lamps):
        return None
    far = 2.2 * lamps[:, 7:]
    low, high = (lamps[:, :2] - far).min(0), (lamps[:, :2] + far).max(0)
    cell = max(float((high - low).max()) / cells, 0.5)
    nx, ny = (np.ceil((high - low) / cell).astype(int) + 1).tolist()
    made = np.zeros((ny, nx, 4), np.float32)
    for x, y, _, r, g, b, _, reach in lamps:
        i0, i1 = (
            int(v) for v in ((x - low[0] - 2.2 * reach) / cell, (x - low[0] + 2.2 * reach) / cell)
        )
        j0, j1 = (
            int(v) for v in ((y - low[1] - 2.2 * reach) / cell, (y - low[1] + 2.2 * reach) / cell)
        )
        i, j = np.arange(max(i0, 0), min(i1 + 2, nx)), np.arange(max(j0, 0), min(j1 + 2, ny))
        away = (
            ((i * cell + low[0] - x)[None] ** 2) + ((j * cell + low[1] - y)[:, None] ** 2)
        ) ** 0.5
        away = away / reach
        light = np.clip(1.0 - (away / 2.2) ** 2, 0.0, 1.0) ** 2 / (1.0 + 4.0 * away**2) ** 1.0
        made[j[0] : j[-1] + 1, i[0] : i[-1] + 1, :3] += light[..., None] * np.array([r, g, b])
    made[[0, -1]] = made[:, [0, -1]] = 0.0
    box = (*map(float, low), (nx - 1) * cell, (ny - 1) * cell)
    return box, made.astype(np.float16), float(lamps[:, 2].max() - level)


@lru_cache(maxsize=1)
def no_glow():
    """Lamps that light nothing."""
    import pygfx as gfx

    return gfx.Texture(np.zeros((1, 1, 4), np.float16), dim=2, colorspace="physical")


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
            detail="f4",  # lagoonviz.core.scenery.DETAILS; -1: none
            alpine="2xf4",  # tree line and snow line over the water [m] (0: no mountains)
            glow_box="4xf4",  # the map of the ground that lamps light: x, y, width, height
            glow_top="f4",  # how high over the water they hang
            lamps="f4",  # how strongly they are lit
            weathering="f4",
        )

        from_the_sea = True  # it wants the settings of the sea it stands in

        def __init__(self, *args, wet: float = WET_ELSE, **kwargs):
            super().__init__(*args, **kwargs)
            self._store.shore = _no_shore()
            self._store.glow = no_glow()
            self.set(wet=wet, has_sea=0.0, haze=1.0, wave_reach=1.0, detail=-1.0, glow_top=1.0)
            self.set(glow_box=(0.0, 0.0, 1.0, 1.0), lamps=0.0)

        @property
        def shore(self):
            """The map of where water is near (a texture over ``shore_box``)."""
            return self._store.shore

        @shore.setter
        def shore(self, texture) -> None:
            if self._store.shore is not texture:
                self._store.shore = texture

        @property
        def glow(self):
            """What lamps throw on the ground (a texture over ``glow_box``)."""
            return self._store.glow

        @glow.setter
        def glow(self, texture) -> None:
            if self._store.glow is not texture:
                self._store.glow = texture

        def set(self, **values) -> None:
            for name, value in values.items():
                self.uniform_buffer.data[name] = value
            self.uniform_buffer.update_full()

    @register_wgpu_render_function(gfx.Mesh, SolidMaterial)
    class SolidShader(MeshPhysicalShader):
        def get_bindings(self, wobject, shared, scene):
            result = super().get_bindings(wobject, shared, scene)
            sampler = GfxSampler("linear", "clamp-to-edge")
            group = dict(result.get(3, {}))  # (after the physical material's own)
            first = max(group, default=-1) + 1
            bindings = {}
            for name in ("shore", "glow"):
                view = GfxTextureView(getattr(wobject.material._store, name), view_dim="2d")
                bindings[first] = Binding(f"s_{name}", "sampler/filtering", sampler, "FRAGMENT")
                bindings[first + 1] = Binding(f"t_{name}", "texture/auto", view, "FRAGMENT")
                first += 2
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
