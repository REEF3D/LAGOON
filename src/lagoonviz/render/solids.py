# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Light on what stands and floats in the Sea look: bodies, structures, stones, land.

pygfx's physical material lights a surface by the sun, its shadow and the sky it mirrors.
Outdoors by the sea there is more to it, added here to that material's own shader:

- **wet** where the results had water, up to where it stood (:mod:`lagoonviz.render.wetness`),
  else up to where the waves reach: darker and glossier, by the material (sand and
  stone drink water in, paint hardly). Only near water of the results (:func:`shore`): low
  land that is dry there stays dry;
- **grass** on land above the beach, where it is wished for (the bed drawn as sand): in
  patches, drier towards the beach, earth where it is too steep;
- light **from the water** on what faces down to it, in the water's colour;
- **weathering** of painted bodies whose parts are known (:func:`~lagoonviz.core.coral.
  shapes.stl_rest`): plates with joints, bent in a little between their frames, dirt and
  rust running down, a deck with wet places, glass that mirrors. Drawn, in the body's own
  frame, so it moves with it;
- **rock, heath, forest** on a coast with mountains, from tiles of them
  (:mod:`lagoonviz.core.ground`), and what the sun and the sky's light reach of it
  (:mod:`lagoonviz.render.open_sky`);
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

from lagoonviz.render import open_sky

#: how much darker wet surfaces are (1: black), by material; others (paint) a little
WET = {"sand": 0.36, "rock": 0.36, "concrete": 0.34, "wood": 0.34, "steel": 0.10, "plain": 0.2}
WET_ELSE = 0.08

#: how high over the still water grass begins, in shares of the water's largest depth
BEACH_SHARE = 0.05
#: and of the waves' height in the run
BEACH_WAVES = 0.7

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
    } else if (kind == 10) {  // a window
        return vec4<f32>(base, 1.0);
    } else if (kind == 11) {  // boards, painted some summers ago
        let along = dot(at.xy, vec2<f32>(-n.y, n.x));
        c *= 0.86 + 0.26 * solid_fbm(vec2<f32>(along * 0.9, at.z * 0.35), 4);
        c *= 1.0 - 0.45 * solid_lines(along, 0.17, 0.022, pixel);
        let board = solid_hash(vec2<f32>(floor(along / 0.17 + 0.5), 3.0));
        c *= 0.94 + 0.12 * board * (1.0 - smoothstep(0.05, 0.2, pixel));
    } else if (kind == 12) {  // slates or tiles
        let along = dot(at.xy, normalize(vec2<f32>(-n.y, n.x) + 1e-5));
        c *= 0.70 + 0.55 * solid_fbm(vec2<f32>(along * 0.7, at.z * 1.3), 4);
        c *= 1.0 - 0.40 * max(solid_lines(at.z, 0.19, 0.03, pixel),
            0.7 * solid_lines(along, 0.31, 0.025, pixel));
    } else if (kind == 13) {  // walls of stone
        let along = dot(at.xy, vec2<f32>(-n.y, n.x));
        c *= 0.55 + 0.85 * solid_fbm(vec2<f32>(along * 2.3 + at.x, at.z * 2.9 + at.y), 4);
        c *= 1.0 - 0.30 * solid_lines(at.z, 0.32, 0.04, pixel);
    } else if (kind == 14) {  // gelcoat: polished, a little dull and yellow at the water
        c *= 0.95 + 0.08 * solid_fbm(vec2<f32>(along * 0.7, at.z * 1.1), 3);
        let grime = (1.0 - smoothstep(0.18, 0.60, at.z)) * smoothstep(-0.05, 0.12, at.z);
        c = mix(c, c * vec3<f32>(0.80, 0.74, 0.60), grime * (0.35 + 0.5 * solid_noise(
            vec2<f32>(along * 3.1, at.z * 0.8))));
    } else if (kind == 15) {  // teak: planks along the boat, dark seams, silver where it is worn
        c = mix(c, vec3<f32>(0.30, 0.27, 0.23), 0.55 * solid_fbm(at.xy * vec2<f32>(0.5, 2.0), 3));
        c *= 0.78 + 0.44 * solid_noise(vec2<f32>(at.x * 1.7, floor(at.y / 0.055) * 7.1));
        c *= 1.0 - 0.80 * solid_lines(at.y, 0.055, 0.008, pixel);
    } else if (kind == 16) {  // canvas: folds, faded on top
        c *= 0.72 + 0.50 * solid_fbm(vec2<f32>(at.x * 2.3 + at.y, at.z * 1.3 + at.x * 0.4), 4);
        c = mix(c, c + vec3<f32>(0.035), 0.6 * smoothstep(0.2, 0.9, n.z));
    } else if (kind == 17) {  // metal
        c *= 0.86 + 0.20 * solid_noise(vec2<f32>(along * 1.3, at.z * 0.4));
    } else if (kind == 20) {  // leaves, needles: the light in them, each a little its own
        c *= 0.80 + 0.42 * solid_noise(vec2<f32>(at.x + at.z, at.y - at.z) * 7.0);
        // and from tree to tree
        let tree = solid_noise(at.xy * 0.16);
        c *= vec3<f32>(0.74 + 0.62 * tree, 0.80 + 0.42 * tree, 0.92 + 0.10 * tree);
    } else if (kind == 21) {  // bark: furrows up the trunk
        let furrows = solid_fbm(vec2<f32>(along * 16.0, at.z * 2.2), 3);
        c *= 0.35 + 1.25 * furrows;
    } else if (kind == 22) {  // a birch's: white, black scars across it
        let scars = solid_noise(vec2<f32>(along * 5.0, at.z * 9.0));
        let rough = 1.0 - smoothstep(0.4, 2.2, at.z - floor(at.z / 40.0) * 40.0);
        c *= 0.86 + 0.2 * solid_noise(vec2<f32>(along * 22.0, at.z * 3.0));
        c = mix(c, vec3<f32>(0.025, 0.022, 0.020), smoothstep(0.66, 0.78, scars) * 0.9);
    } else if (kind == 24) {  // a level roof: gravel on felt, puddles that dried, seams
        c *= 0.66 + 0.60 * solid_fbm(at.xy * 0.35, 5);
        c *= 1.0 + 0.34 * (solid_noise(at.xy * 19.0) - 0.5) * (1.0 - smoothstep(0.02, 0.08, pixel));
        c *= 1.0 - 0.20 * solid_lines(at.x, 5.0, 0.06, pixel);
        c *= 1.0 - 0.25 * smoothstep(0.60, 0.85, solid_noise(at.xy * 0.33 + 4.0));
    } else if (kind >= 25 && kind <= 28) {  // in a wave basin's hall (lagoonviz.core.basin)
        let unit = max(u_material.hall.w, 1e-6);
        let q = (at - u_material.hall.xyz) / unit;
        let fine = pixel / unit;
        let broad = solid_fbm(q.xy * 0.9 + 0.7 * q.z, 4);
        let small = solid_fbm(q.xy * 4.3 + 2.0 * q.z + 7.0, 3);
        let near = (solid_noise(q.xy * 31.0) - 0.5) * (1.0 - smoothstep(0.01, 0.05, fine));
        if (kind == 25) {
            // painted, a line on it at each unit; what slopes or lies dry is of mortar
            c = vec3<f32>(0.17, 0.38, 0.47) * (0.86 + 0.18 * broad + 0.12 * (small - 0.5)
                + 0.05 * near);
            c *= 1.0 - 0.42 * max(solid_lines(q.x, 1.0, 0.012, fine),
                solid_lines(q.y, 1.0, 0.012, fine));
            let mortar = vec3<f32>(0.36, 0.36, 0.34) * (0.72 + 0.34 * broad + 0.20 * (small - 0.5)
                + 0.10 * near);
            c = mix(c, mortar, max(1.0 - smoothstep(0.985, 0.9993, abs(n.z)),
                smoothstep(-0.03, 0.02, q.z)));
        } else if (kind == 26) {
            c = vec3<f32>(0.125, 0.135, 0.142) * (0.78 + 0.34 * broad + 0.16 * (small - 0.5)
                + 0.06 * near);
            c *= 1.0 - 0.25 * max(solid_lines(q.x + 0.4, 3.0, 0.010, fine),
                solid_lines(q.y, 3.0, 0.010, fine));
        } else if (kind == 27) {
            c = vec3<f32>(0.30, 0.42, 0.47) * (0.88 + 0.16 * small);
        } else {
            // a painted model, its level top a light deck (not where it is round)
            c *= 0.93 + 0.12 * solid_noise((at.xy + at.z) / (0.3 * unit));
            let round_ = length(fwidth(n)) / max(pixel, 1e-6) * unit;
            let level_ = smoothstep(0.94, 0.965, n.z) * (1.0 - smoothstep(0.2, 0.8, round_));
            c = mix(c, vec3<f32>(0.47, 0.475, 0.465), level_);
        }
    } else if (kind == 18) {  // timber out in the weather: grey, cracked, green at the water
        let grain = vec2<f32>(dot(at.xy, vec2<f32>(9.0, 7.0)), at.z * 0.6);
        let lying = vec2<f32>(at.y * 9.0 + at.z * 9.0, at.x * 0.7);
        let lines = solid_fbm(select(lying, grain, upright), 4);
        let grey = dot(c, vec3<f32>(0.35, 0.50, 0.15));
        c = mix(c, vec3<f32>(1.02, 0.97, 0.88) * grey, 0.72) * (0.35 + 1.05 * lines);
        let cracks = solid_noise(select(lying, grain, upright) * vec2<f32>(5.3, 1.7));
        c *= 1.0 - 0.45 * smoothstep(0.66, 0.92, cracks) * (1.0 - smoothstep(0.01, 0.05, pixel));
        let over = at.z - u_material.sea_level;
        let slimy = 1.0 - smoothstep(0.15, 0.75, over + 0.5 * lines);
        c = mix(c, vec3<f32>(0.022, 0.030, 0.014), 0.85 * slimy * u_material.has_sea);
    } else if (kind == 19) {  // blocks of rock, no two alike
        let near = solid_on(0, at, n, 7.0, pixel);
        let one = solid_fbm(at.xy * 0.45 + at.z * 0.3, 3);
        c *= mix(1.0, near.w * (0.60 + 0.85 * one), 0.9);
        let over = at.z - u_material.sea_level;
        let weed = 1.0 - smoothstep(-0.1, 0.55, over + 0.6 * (one - 0.5));
        c = mix(c, vec3<f32>(0.030, 0.028, 0.013) * near.w, 0.7 * weed * u_material.has_sea);
    } else {  // paint
        c *= 0.84 + 0.30 * solid_fbm(vec2<f32>(at.x * 0.3 + at.y * 0.2, at.z * 0.3), 3);
    }
    return vec4<f32>(c, 0.0);
}
// two numbers of 0 to 1 for a tree that are its own (lagoonviz.render.groves.chances)
fn tree_chances(foot: vec3<f32>) -> vec2<f32> {
    let cell = bitcast<vec2<u32>>(vec2<i32>(floor(foot.xy * 4.0)));
    var h = (cell.x * 374761393u) ^ (cell.y * 668265263u);
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return vec2<f32>(f32(h & 0xffffu), f32(h >> 16u)) / 65536.0;
}
// how much of this version of a tree is there: they fade into each other
fn tree_there(foot: vec3<f32>) -> f32 {
    let own = tree_chances(foot);
    let away = distance(u_material.grove_eye.xyz, foot);
    let seen = away * (1.0 + u_material.grove_all.y * (2.0 * own.y - 1.0));
    let reach = u_material.grove_reach;
    let share = pow(u_material.grove_all.x / max(away, u_material.grove_all.x), 1.2);
    return clamp((seen - reach.x) / (reach.y - reach.x), 0.0, 1.0)
        * clamp((reach.w - seen) / (reach.w - reach.z), 0.0, 1.0)
        * clamp((share - own.x) / (0.12 * share), 0.0, 1.0);
}
// where the wind moves a part of a tree to [m]: ``at`` its place in a tree 1 high
fn tree_sway(at: vec3<f32>, foot: vec3<f32>, place: vec3<f32>, high: f32, leaf: f32) -> vec3<f32> {
    let beat = u_material.wind_beats;
    let to = u_material.wind.xy;
    let own = 6.2832 * tree_chances(foot).x;
    let gust = u_material.wind.z * (0.62 + 0.38 * sin(beat.x - 0.07 * dot(foot.xy, to)));
    let up = max(at.z, 0.0);
    let trunk = 0.012 * high * up * up * (0.8 + 0.6 * sin(beat.y + own));
    let limb = 0.030 * high * length(at.xy)
        * sin(beat.z + own + 9.0 * at.x + 7.0 * at.y + 5.0 * at.z);
    let flutter = leaf * 0.014 * sin(vec3<f32>(beat.w) + own
        + vec3<f32>(dot(place, vec3<f32>(5.1, 4.3, 6.7)), dot(place, vec3<f32>(-4.7, 6.1, 5.3)),
            dot(place, vec3<f32>(6.3, -5.9, 4.1))));
    return gust * (vec3<f32>(to * (trunk + 0.4 * limb), 0.9 * limb) + flutter);
}
// how far a place on a face is from the nearest leaf's middle, in leaves (1: between them)
fn solid_leaf(p: vec2<f32>, size: f32) -> f32 {
    let q = p / size;
    let cell = floor(q);
    var least = 1.0;
    for (var i = 0; i < 9; i++) {
        let c = cell + vec2<f32>(f32(i % 3) - 1.0, f32(i / 3) - 1.0);
        let h = solid_hash(c);
        let at = c + vec2<f32>(0.5) + 0.36 * vec2<f32>(cos(h * 40.0), sin(h * 71.0));
        let d = q - at;
        let turn = vec2<f32>(cos(h * 19.0), sin(h * 19.0));
        let own = vec2<f32>(dot(d, turn), 1.75 * (turn.x * d.y - turn.y * d.x));
        least = min(least, length(own));
    }
    return least;
}
// how far a place on a face is from the nearest bare twig [m]; ``size``: about how long they are
fn solid_twig(p: vec2<f32>, size: f32) -> f32 {
    let q = p / size;
    let cell = floor(q);
    var least = 1.0;
    for (var i = 0; i < 9; i++) {
        let c = cell + vec2<f32>(f32(i % 3) - 1.0, f32(i / 3) - 1.0);
        let h = solid_hash(c + 3.0);
        let d = q - c - vec2<f32>(0.5) - 0.3 * vec2<f32>(cos(h * 40.0), sin(h * 71.0));
        // (they reach upwards, more or less)
        let to = vec2<f32>(1.3 * (h - 0.5) + 0.4 * sin(h * 91.0), 1.0);
        let way = to / length(to);
        let along = clamp(dot(d, way), -0.62, 0.62);
        let bent = 0.10 * sin(4.0 * along + 40.0 * h);
        least = min(least, length(d - way * along + bent * vec2<f32>(way.y, -way.x)));
    }
    return least * size;
}
// the light that shines out of a surface after sunset: lamps, lit rooms
fn solid_shine(kind: i32, base: vec3<f32>, at: vec3<f32>, n: vec3<f32>, pixel: f32)
        -> vec3<f32> {
    if (kind == 9) { return 9.0 * base; }
    if (kind == 10) {
        let room = floor(at / vec3<f32>(2.3, 2.3, 2.6));
        let draw = solid_hash(room.xy + vec2<f32>(room.z * 5.1, room.z * 1.3));
        let tone = mix(vec3<f32>(1.0, 0.42, 0.12), vec3<f32>(1.0, 0.68, 0.36), fract(draw * 37.0));
        return f32(draw < 0.45) * tone * (0.5 + 1.1 * fract(draw * 91.0));
    }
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
    return 34.0 * solid_patches(p, 95.0, pixel) + 13.0 * solid_patches(p, 38.0, pixel);
}
// a tile of lagoonviz.core.ground, ``wide`` metres: its slopes, its light (about 1) and height
fn solid_tile(kind: i32, at: vec2<f32>, wide: f32, pixel: f32) -> vec4<f32> {
    let level = log2(max(pixel * f32(textureDimensions(t_ground).x) / wide, 1.0));
    let t = textureSampleLevel(t_ground, s_ground, at / wide, kind, level);
    let most = select(1.6, 2.4, kind == 2);
    return vec4<f32>((t.xy - 0.5) * 2.0 * most, 2.0 * t.z, t.w);
}
// laid in two sizes and directions, now the one, now the other: that they repeat does not show
fn solid_laid(kind: i32, at: vec2<f32>, wide: f32, pixel: f32) -> vec4<f32> {
    let a = solid_tile(kind, at, wide, pixel);
    let turn = mat2x2<f32>(0.788, 0.616, -0.616, 0.788);
    let c = solid_tile(kind, turn * at, 1.37 * wide, pixel);
    let b = vec4<f32>(transpose(turn) * c.xy, c.zw);
    let which = solid_noise(at / (1.9 * wide) + 7.7) + 0.35 * (b.w - a.w);
    return mix(a, b, smoothstep(0.38, 0.62, which));
}
// on ground that faces ``n``: from above, on cliffs from the sides; slopes along x, y and z,
// and the light
fn solid_on(kind: i32, p: vec3<f32>, n: vec3<f32>, wide: f32, pixel: f32) -> vec4<f32> {
    var share = pow(abs(n), vec3<f32>(5.0));
    share = share / (share.x + share.y + share.z);
    let top = solid_laid(kind, p.xy, wide, pixel);
    var made = share.z * vec4<f32>(top.xy, 0.0, top.z);
    if (share.x > 0.04) {
        let side = solid_tile(kind, p.yz, wide, pixel);
        made += share.x * vec4<f32>(0.0, side.xy, side.z);
    }
    if (share.y > 0.04) {
        let side = solid_tile(kind, p.xz + 5.3, wide, pixel);
        made += share.y * vec4<f32>(side.x, 0.0, side.y, side.z);
    }
    return made;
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

#: streets on the bed (lagoonviz.core.streets): their colour and how much of them is there,
#: the slope of the kerbs, and how much of the snow is ploughed off it
_STREETS = """
struct Street { color: vec3<f32>, there: f32, slope: vec2<f32>, swept: f32 };
fn solid_street(at: vec2<f32>, pixel: f32) -> Street {
    var out: Street;
    let here = (at - u_material.street_box.xy) / u_material.street_box.zw;
    let map = textureSampleLevel(t_streets, s_wet, here, 0.0);
    let inside = all(here > vec2<f32>(0.0)) && all(here < vec2<f32>(1.0));
    let p = max(pixel, 0.004);
    let frayed = 0.05 * (solid_noise(at * 5.0) - 0.5);
    let paved = clamp(0.5 - (map.g + 2.0 * frayed) / p, 0.0, 1.0);
    let road = clamp(0.5 - map.r / p, 0.0, 1.0);
    out.there = select(0.0, max(paved, road), inside);
    // (ploughed, not to the kerb; tracks where the wheels go)
    out.swept = smoothstep(0.35, 0.75, -map.r + 0.5 * (solid_noise(at * 0.8) - 0.5))
        * (0.55 + 0.25 * solid_noise(at * 1.9)) + 0.20 * exp(-pow((map.r + 1.6) / 0.3, 2.0));
    if (out.there <= 0.0) { return out; }
    let near = 1.0 - smoothstep(0.02, 0.09, p);
    let some = 1.0 - smoothstep(0.10, 0.45, p);
    let way = normalize(map.ba + vec2<f32>(1e-6, 0.0));
    let u = vec2<f32>(dot(at, way), dot(at, vec2<f32>(-way.y, way.x)));
    let worn = solid_fbm(at * 0.21 + 3.0, 4);
    // ---- asphalt: stones in tar, lanes worn paler, patches laid later, cracks
    var tar = vec3<f32>(0.088, 0.089, 0.092) * (0.74 + 0.52 * worn);
    tar *= 1.0 + near * 0.55 * (solid_noise(at * 61.0) - 0.5)
        + some * 0.18 * (solid_noise(at * 9.0) - 0.5);
    let lane = exp(-pow((map.r + 1.05) / 0.38, 2.0)) + exp(-pow((map.r + 2.45) / 0.38, 2.0));
    tar *= 1.0 + 0.14 * lane;
    let field = floor(at / vec2<f32>(7.3, 5.9));
    let drawn_ = solid_hash(field + 5.0);
    if (drawn_ > 0.80) {
        let q = fract(at / vec2<f32>(7.3, 5.9)) * vec2<f32>(7.3, 5.9);
        let half_ = vec2<f32>(0.5 + 1.6 * fract(drawn_ * 53.0), 0.4 + 0.9 * fract(drawn_ * 91.0));
        let e = abs(q - vec2<f32>(3.6, 2.9)) - half_;
        let patch_ = clamp(0.5 - max(e.x, e.y) / p, 0.0, 1.0);
        let seam = clamp(1.0 - abs(max(e.x, e.y)) / max(0.02, p), 0.0, 1.0) * 0.02 / max(0.02, p);
        tar = mix(tar, vec3<f32>(0.050, 0.051, 0.054) * (0.9 + 0.3 * worn), 0.75 * patch_);
        tar *= 1.0 - 0.45 * seam;
    }
    let crack = abs(solid_noise(at * 0.62) + 0.5 * solid_noise(at * 2.3 + 7.0)
        + 0.22 * solid_noise(at * 9.1) - 0.83);
    tar *= 1.0 - 0.26 * some * (1.0 - smoothstep(0.0, 0.008 + 0.3 * p, crack))
        * smoothstep(0.55, 0.7, solid_noise(at * 0.09 + 11.0));
    // the gutter: dirt and leaves; its drains, and lids over what runs under the street
    tar = mix(tar, vec3<f32>(0.105, 0.092, 0.072), 0.55 * exp(-max(-map.r, 0.0) / 0.22) * worn);
    let cell_ = floor(at / 19.0);
    let place = (cell_ + 0.2 + 0.6 * vec2<f32>(solid_hash(cell_ + 1.0), solid_hash(cell_ + 8.0)))
        * 19.0;
    let under = textureSampleLevel(t_streets, s_wet,
        (place - u_material.street_box.xy) / u_material.street_box.zw, 0.0).r;
    if (under < -0.55 && some > 0.0) {
        let r = length(at - place);
        let lid = clamp(0.5 - (r - 0.31) / p, 0.0, 1.0);
        let rim = clamp(1.0 - abs(r - 0.31) / max(0.025, p), 0.0, 1.0);
        let knobs = 0.75 + 0.5 * step(0.5, fract(at.x * 14.0)) * step(0.5, fract(at.y * 14.0));
        tar = mix(tar, vec3<f32>(0.085, 0.078, 0.072) * mix(1.0, knobs, near), lid * some);
        tar *= 1.0 - 0.6 * rim * some;
    }
    // ---- paving: slabs along the walls, no two alike, weeds in some joints
    let slab = vec2<f32>(0.50, 0.50);
    let row = floor(u.y / slab.y);
    let v = vec2<f32>(u.x + 0.25 * (row - 2.0 * floor(row * 0.5)), u.y);
    let one = solid_hash(floor(v / slab) + 13.0);
    let joint = max(solid_lines(v.x, slab.x, 0.012, p), solid_lines(v.y, slab.y, 0.012, p));
    var stone = vec3<f32>(0.255, 0.245, 0.228) * (0.76 + 0.46 * worn);
    stone *= mix(1.0, 0.84 + 0.32 * one, 1.0 - smoothstep(0.12, 0.4, p));
    stone *= 1.0 + 0.16 * near * (solid_noise(at * 43.0) - 0.5);
    let weeds = smoothstep(0.62, 0.80, solid_noise(at * 0.4 + 21.0));
    stone = mix(stone, mix(vec3<f32>(0.085, 0.080, 0.070), vec3<f32>(0.075, 0.105, 0.035), weeds),
        0.72 * joint);
    // ---- the kerb: long stones, the side to the road in the shade
    let kerb = clamp(0.5 - (abs(map.r - 0.09) - 0.09) / p, 0.0, 1.0) * min(0.18 / p, 1.0);
    let ends = solid_lines(u.x + u.y, 1.0, 0.012, p);
    let granite = vec3<f32>(0.330, 0.325, 0.315) * (0.8 + 0.4 * worn) * (1.0 - 0.4 * ends);
    out.color = mix(stone, tar, road);
    out.color = mix(out.color, granite, kerb);
    out.color *= 1.0 - 0.42 * exp(-pow((map.r + 0.03) / 0.045, 2.0)) * min(0.09 / p, 1.0);
    // (which way the kerb looks)
    let e = 0.5 * u_material.street_box.z / f32(textureDimensions(t_streets).x);
    let dx = textureSampleLevel(t_streets, s_wet, here
        + vec2<f32>(e, 0.0) / u_material.street_box.zw, 0.0).r - map.r;
    let dy = textureSampleLevel(t_streets, s_wet, here
        + vec2<f32>(0.0, e) / u_material.street_box.zw, 0.0).r - map.r;
    let up = vec2<f32>(dx, dy) / max(length(vec2<f32>(dx, dy)), 1e-5);
    out.slope = up * 0.9 * exp(-pow((map.r - 0.01) / 0.035, 2.0)) * near;
    return out;
}
"""

#: walls of buildings with their windows and doors (lagoonviz.core.buildings.packed)
_FACADES = """
struct Facade { color: vec3<f32>, glass: f32, light: vec3<f32>, tilt: vec2<f32> };
// how much of a pixel lies between -half_ and half_
fn facade_in(x: f32, half_: f32, pixel: f32) -> f32 {
    let p = max(pixel, 1e-4);
    return clamp((half_ - abs(x)) / p + 0.5, 0.0, 1.0) * min(2.0 * half_ / p, 1.0);
}
fn facade_box(at: vec2<f32>, half_: vec2<f32>, pixel: f32) -> f32 {
    return facade_in(at.x, half_.x, pixel) * facade_in(at.y, half_.y, pixel);
}
// ``view``: to the eye in the wall's own frame (along it, up, out of it)
fn solid_facade(part: vec4<f32>, base: vec3<f32>, view: vec3<f32>, pixel: f32, lit: f32) -> Facade {
    var out: Facade;
    let u = part.x;
    let v = part.y;
    let kind = floor(part.z / 1000.0 + 1e-4);
    // (to the centimetre: what is the same all over a wall comes with a little noise)
    let long_ = round(100.0 * (part.z - 1000.0 * kind)) * 0.01;
    let door_here = kind > 3.5;
    let style = i32(kind - select(0.0, 4.0, door_here) + 0.5);
    let packed = -part.w - 1.0;
    let floors = max(floor(packed / 256.0 + 1e-4), 1.0);
    let high = round(100.0 * (packed - 256.0 * floors)) * 0.01;
    let each = high / floors;
    let scale = each / 3.0;  // (heights drawn exaggerated: windows with them)
    var pitch = 2.7;
    if (style == 1) { pitch = 2.5; }
    if (style == 2) { pitch = 3.0; }
    if (style == 3) { pitch = 5.5; }
    let bays = max(floor((long_ - 0.5) / pitch + 0.004), 1.0);
    let bay = long_ / bays;
    let i = clamp(floor(u / bay), 0.0, bays - 1.0);
    let j = clamp(floor(v / each), 0.0, floors - 1.0);
    let x = u - (i + 0.5) * bay;
    let y = v - j * each;
    let wall_own = floor(long_ * 3.0 + 0.01) + 17.0 * kind;
    let own = solid_hash(vec2<f32>(i + 3.0 * wall_own, j + 7.0));
    // the opening: half its width, its sill and its head
    var half_ = min(0.52, 0.34 * bay);
    var sill = 0.95 * scale;
    var head = 2.35 * scale;
    var frame = vec3<f32>(0.60, 0.59, 0.56);
    if (style == 1) { frame = vec3<f32>(0.55, 0.54, 0.51); }
    var shop = false;
    if (style == 2 && j < 0.5) {  // shops, wide panes
        half_ = 0.5 * bay - 0.35;
        sill = 0.45 * scale;
        head = 2.65 * scale;
        frame = vec3<f32>(0.055, 0.060, 0.065);
        shop = true;
    }
    if (style == 3) {  // a hall: a band of windows high up
        half_ = 0.5 * bay - 0.55;
        sill = 0.68 * each;
        head = 0.86 * each;
        frame = vec3<f32>(0.22, 0.23, 0.24);
    }
    let middle = floor(0.5 * bays);
    var is_door = door_here && j < 0.5 && abs(i - middle) < 0.5;
    if (is_door) {
        half_ = select(0.62, min(1.9, 0.5 * bay - 0.4), style == 3);
        sill = 0.0;
        head = select(2.25 * scale, 0.72 * each, style == 3);
    }
    let there = select(1.0, 0.0, bay < 1.5 || v < 0.0 || long_ < 1.6);
    let centre = 0.5 * (sill + head);
    let size = vec2<f32>(half_, 0.5 * (head - sill));
    let near = 1.0 - smoothstep(0.05, 0.16, pixel);
    // ---- the wall
    var wall = base;
    let worn = solid_fbm(vec2<f32>(u * 0.35 + wall_own, v * 0.22), 4);
    if (style == 1) {
        let row = floor(v / 0.077);
        let brick = vec2<f32>(u / 0.25 + 0.5 * fract(row * 0.5) * 2.0, v / 0.077);
        let one = solid_hash(floor(brick) + wall_own);
        let joint = max(solid_lines(v, 0.077, 0.011, pixel),
            solid_lines(u + 0.125 * fract(row * 0.5) * 2.0, 0.25, 0.011, pixel));
        wall *= mix(1.0, 0.78 + 0.44 * one, 1.0 - smoothstep(0.03, 0.12, pixel));
        wall = mix(wall, vec3<f32>(0.40, 0.38, 0.34), 0.55 * joint);
        wall *= 0.80 + 0.36 * worn;
    } else if (style == 3) {
        wall *= 0.80 + 0.32 * worn;
        wall *= 1.0 - 0.16 * solid_lines(u, 0.33, 0.12, pixel);
    } else {
        wall *= 0.84 + 0.28 * worn;
        wall *= 1.0 + 0.10 * (solid_noise(vec2<f32>(u, v) * 23.0) - 0.5) * near;
    }
    // a course between the floors, a band under the eaves, a plinth of stone
    if (style != 3) {
        let course = facade_in(v - each * max(round(v / each), 1.0), 0.07, pixel)
            * step(0.6 * each, v) * step(v, high - 0.5 * each);
        wall *= 1.0 + 0.16 * course * f32(style != 1);
    }
    let plinth = 1.0 - smoothstep(0.42 * scale - pixel, 0.42 * scale, v);
    wall = mix(wall, vec3<f32>(0.235, 0.225, 0.21) * (0.75 + 0.5 * worn), plinth);
    // dirt runs down from the sills, damp comes up from the ground, shade under the eaves
    let runs = solid_noise(vec2<f32>(u * 5.0, v * 0.5));
    wall *= 1.0 - 0.13 * runs * smoothstep(0.0, 0.7, there)
        * facade_in(x, half_ + 0.1, pixel) * smoothstep(sill - 1.0, sill, y) * step(y, sill);
    wall *= 1.0 - 0.26 * exp(-max(v, 0.0) / 0.55) * (0.5 + worn);
    wall *= 1.0 - 0.42 * exp(-abs(high - v) / 0.40);
    out.color = wall;
    out.glass = 0.0;
    out.light = vec3<f32>(0.0);
    out.tilt = vec2<f32>(0.0);
    if (there < 0.5) { return out; }
    // ---- the opening, set back into the wall
    let at = vec2<f32>(x, y - centre);
    let open_ = facade_box(at, size, pixel);
    let round_ = facade_box(at, size + 0.13, pixel) - open_;
    var trim = frame;
    if (style == 1) { trim = base * 1.25; }
    if (style != 3 && !shop) { out.color = mix(out.color, trim * (0.9 + 0.2 * worn), round_); }
    let ledge = facade_box(at + vec2<f32>(0.0, size.y + 0.05), vec2<f32>(half_ + 0.16, 0.05),
        pixel);
    if (!is_door) {
        out.color = mix(out.color, vec3<f32>(0.42, 0.41, 0.39), ledge);
        // (its shadow under it)
        let under = -(at.y + size.y + 0.10);
        out.color *= 1.0 - 0.45 * facade_in(x, half_ + 0.16, pixel) * step(0.0, under)
            * exp(-max(under, 0.0) / 0.09) * near;
    }
    if (open_ <= 0.0) { return out; }
    let deep = select(0.17, 0.10, shop) * near;
    let back = at - deep * view.xy / max(view.z, 0.12);
    let seen = facade_box(back, size, pixel);  // of what lies at the back; else its cheeks
    let cheek = wall * select(0.52, 0.80, abs(back.y) > size.y && back.y < 0.0);
    var inside = vec3<f32>(0.0);
    var glass = 1.0;
    var glow = vec3<f32>(0.0);
    if (is_door) {
        glass = 0.0;
        let tone = solid_hash(vec2<f32>(wall_own, 5.0));
        inside = mix(vec3<f32>(0.10, 0.055, 0.030), vec3<f32>(0.035, 0.070, 0.060),
            step(0.5, tone));
        if (tone > 0.8) { inside = vec3<f32>(0.16, 0.03, 0.025); }
        if (style == 3) { inside = vec3<f32>(0.20, 0.21, 0.22); }
        let panel = abs(vec2<f32>(abs(back.x) - 0.5 * half_, abs(back.y) - 0.45 * size.y))
            - vec2<f32>(0.32 * half_, 0.32 * size.y);
        let groove = 1.0 - smoothstep(0.012, 0.030 + pixel, abs(max(panel.x, panel.y)));
        inside *= (1.0 - 0.5 * groove * near) * (0.85 + 0.3 * worn);
        if (style != 3 && back.y > 0.62 * size.y) {  // a light over it
            inside = vec3<f32>(0.022, 0.028, 0.032);
            glass = 1.0;
            glow = vec3<f32>(1.0, 0.62, 0.30) * 0.8;
        }
    } else {
        // panes in their frame, a mullion and a transom
        let bar = select(0.035, 0.03, shop);
        var panes = facade_box(back, size - 0.07, pixel);
        if (!shop && style != 3) {
            panes *= 1.0 - facade_in(back.x, bar, pixel);
            panes *= 1.0 - facade_in(back.y - 0.38 * size.y, 0.8 * bar, pixel);
        } else {
            let n = max(round(2.0 * half_ / 1.6), 1.0);
            let w = 2.0 * half_ / n;
            let q = back.x + half_;
            panes *= 1.0 - facade_in(q - w * round(q / w), bar, pixel);
        }
        // behind it: a dark room, curtains here and there, blinds, goods
        var room = vec3<f32>(0.020, 0.024, 0.028) * (0.8 + 0.9 * own);
        let cloth = solid_hash(vec2<f32>(i * 1.7 + wall_own, j * 3.1 + 11.0));
        if (!shop && style != 3 && cloth < 0.55) {
            let folds = 0.85 + 0.15 * sin(back.x * 62.0) * near;
            let drawn_ = select(0.30, 0.62, cloth < 0.18);
            let hangs = smoothstep(size.x * (1.0 - drawn_) - 0.03, size.x * (1.0 - drawn_) + 0.03,
                abs(back.x));
            room = mix(room, vec3<f32>(0.20, 0.19, 0.17) * folds, 0.75 * hangs);
        } else if (!shop && cloth > 0.86) {
            let down = size.y * (1.0 - 1.6 * fract(own * 7.0));
            room = mix(room, vec3<f32>(0.24, 0.23, 0.21), 0.8 * step(down, back.y));
        } else if (shop) {
            let goods = solid_noise(vec2<f32>(back.x * 2.3 + 9.0 * i + wall_own, back.y * 3.0));
            room = mix(room, vec3<f32>(0.10, 0.08, 0.06) * (0.4 + own),
                smoothstep(0.45, 0.75, goods)
                    * (1.0 - smoothstep(-size.y, 0.5 * size.y, back.y)));
        }
        inside = mix(frame * 0.85, room, panes);
        glass = panes;
        let draw = solid_hash(vec2<f32>(i + 31.0 * j + wall_own, 2.0 + j));
        let tone = mix(vec3<f32>(1.0, 0.45, 0.14), vec3<f32>(1.0, 0.70, 0.40), fract(draw * 37.0));
        let on = f32(draw < select(0.40, 0.75, shop));
        glow = tone * on * panes * (0.45 + 1.0 * fract(draw * 91.0))
            * select(1.0, 0.55, cloth < 0.18) * (0.75 + 0.35 * back.y / size.y);
    }
    // the head of the opening throws its shadow on it
    inside *= 1.0 - 0.45 * exp(-max(size.y - back.y, 0.0) / 0.12) * near;
    let what = mix(cheek, inside, seen);
    out.color = mix(out.color, what, open_);
    out.glass = open_ * seen * glass;
    out.light = lit * open_ * seen * glow;
    return out;
}
"""

#: (a line of pygfx's shader, what it becomes)
_CHANGES = (
    # trees sway, and fade from one version into the other
    (
        "let world_pos = world_transform * vec4<f32>(raw_pos, 1.0);",
        """
    var world_pos = world_transform * vec4<f32>(raw_pos, 1.0);
    let solid_rest = world_pos.xyz / world_pos.w;
    var solid_there = 1.0;
    $$ if instanced
        if (u_material.grove_eye.w > 0.0) {
            let foot = instance_info.transform[3].xyz;
            solid_there = tree_there(foot);
            if (solid_there <= 0.0) {  // nothing to draw
                var nothing: Varyings;
                nothing.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
                return nothing;
            }
            if (u_material.wind.z > 0.0 && raw_pos.z > 0.0
                && distance(u_material.grove_eye.xyz, foot) < 600.0) {
                world_pos += vec4<f32>(tree_sway(raw_pos, foot, solid_rest,
                    length(instance_info.transform[2].xyz),
                    select(0.0, 1.0, i32(u_material.detail + 0.5) == 20)), 0.0);
            }
        }
    $$ endif
""",
    ),
    (
        "varyings.world_pos = vec3<f32>(world_pos.xyz / world_pos.w);",
        """varyings.world_pos = vec3<f32>(world_pos.xyz / world_pos.w);
    varyings.solid_rest = vec3<f32>(solid_rest);
    varyings.solid_there = f32(solid_there);
""",
    ),
    (
        "varyings.geometry_normal = vec3<f32>(raw_normal);",
        """
    varyings.geometry_normal = vec3<f32>(raw_normal);
    $$ if weathered
    varyings.solid_part = vec4<f32>(load_s_rest(i0));
    $$ endif""",
    ),
    (
        "let physical_albedo = diffuse_color.rgb;",
        """
    // wet from the water up to where the waves reach, with an uneven edge
    let solid_over = varyings.world_pos.z - u_material.sea_level;
    let solid_reach = max(u_material.wave_reach, 1e-6);
    let solid_ragged = select(1.0, 0.0, u_material.hall.w > 0.0);  // (even on paint)
    let solid_edge = solid_ragged * (solid_noise(varyings.world_pos.xy / solid_reach * 0.7) - 0.5);
    let solid_at = (varyings.world_pos.xy - u_material.shore_box.xy) / u_material.shore_box.zw;
    let solid_near = u_material.has_sea * textureSampleLevel(t_shore, s_shore, solid_at, 0.0).r;
    var solid_wet = solid_near
        * (1.0 - smoothstep(0.55, 1.0, solid_over / solid_reach + 0.5 * solid_edge));
    var solid_drank = 0.0;
    var solid_lace = 0.0;
    var solid_film = 0.0;  // water that still stands on it: it mirrors
    if (u_material.wet_box.z > 0.0) {
        // where the results had water, and up to where (lagoonviz.render.wetness)
        let there = (varyings.world_pos.xy - u_material.wet_box.xy) / u_material.wet_box.zw;
        let was = textureSampleLevel(t_wet, s_wet, there, 0.0);
        let inside = select(0.0, 1.0, all(there > vec2<f32>(0.0)) && all(there < vec2<f32>(1.0)));
        let grain = solid_ragged * (solid_noise(varyings.world_pos.xy * 1.7) - 0.5);
        let soft = 0.10 * solid_reach + 0.02 * mix(min(u_material.hall.w, 1.0), 1.0, solid_ragged)
            * mix(0.4, 1.0, solid_ragged);
        let steep = 1.0 - abs(surface_normal.z);
        let below = inside * smoothstep(-soft, soft,
            was.g - solid_over + soft * (1.2 * solid_edge + (0.6 + 2.0 * steep) * grain));
        // it dries in patches, thin places first
        let patchy = 0.30 * (solid_noise(varyings.world_pos.xy * 0.31) - 0.5) + 0.16 * grain;
        let damp = below * smoothstep(0.10, 0.42, was.r + patchy);
        // (what stands in the water is damp a little over it at any time)
        solid_wet = max(damp, 0.45 * solid_wet * (1.0 - inside * (1.0 - was.r)));
        solid_film = damp * smoothstep(0.72, 0.97, was.r + 0.35 * patchy);
        // out of the water it looks darker than in it; and lace of foam is left on it
        solid_drank = damp * (1.0 - smoothstep(0.965, 0.995, was.r));
        let lace_at = varyings.world_pos.xy * 2.3;
        let lace = abs(solid_noise(lace_at) + 0.6 * solid_noise(2.7 * lace_at + 5.1) - 0.8);
        let here = max(length(dpdx(lace_at)), length(dpdy(lace_at)));
        solid_lace = solid_drank * clamp(1.6 * was.b, 0.0, 1.0) * (1.0 - smoothstep(0.4, 1.2, here))
            * (1.0 - smoothstep(0.02 + 0.10 * was.b, 0.07 + 0.16 * was.b + here, lace));
    }
    // grass above the beach
    let solid_xy = varyings.world_pos.xy - u_material.shore_box.xy;
    let solid_pixel = max(length(dpdx(solid_xy)), length(dpdy(solid_xy)));
    var solid_green = 0.0;
    var solid_rough = 0.0;  // crags and gullies that the land's triangles do not have
    var solid_slope = vec3<f32>(0.0);  // of the ground's own small shapes
    var solid_ground = diffuse_color.rgb;
    if (u_material.grass_from > 0.0) {
        let place = vec3<f32>(solid_xy, varyings.world_pos.z);
        let up = abs(surface_normal.z);
        // (a pixel on ground seen flatly is long and narrow: not as blurred as it is long)
        let pixel_x = length(dpdx(place));
        let pixel_y = length(dpdy(place));
        let fine_pixel = max(min(pixel_x, pixel_y), 0.22 * max(pixel_x, pixel_y));
        let large = solid_patches(solid_xy, 71.0, solid_pixel)
            + 0.6 * solid_patches(solid_xy, 23.0, solid_pixel);
        let small = solid_patches(solid_xy, 6.7, solid_pixel)
            + 0.7 * solid_patches(solid_xy, 1.9, solid_pixel);
        let above = solid_over / u_material.grass_from - 1.0;
        let dry = clamp(0.32 + 0.9 * large + 0.6 * small + 0.55 * exp(-2.0 * max(above, 0.0)),
            0.0, 1.0);
        let tufts = solid_laid(1, solid_xy, 5.0, fine_pixel);
        let tufts_light = 0.30 + 0.70 * tufts.z;
        let grass = mix(vec3<f32>(0.070, 0.125, 0.026), vec3<f32>(0.200, 0.190, 0.075), dry)
            * mix(vec3<f32>(1.0), vec3<f32>(1.45, 0.98, 0.85), 0.8 * u_material.weather.z)
            * tufts_light * (1.0 + 0.7 * small);
        // sand: grains, coarser patches, little ridges the wind and the last wave left
        let ridges = solid_xy + 0.5 * vec2<f32>(small, large);
        let sandy = solid_patches(solid_xy, 0.021, fine_pixel)
            + 0.8 * solid_patches(solid_xy, 0.09, fine_pixel)
            + 0.55 * solid_patches(solid_xy, 0.45, fine_pixel);
        solid_ground *= 1.0 + 0.19 * sandy + 0.08 * small;
        let shells = solid_noise(solid_xy * 17.0) * (1.0 - smoothstep(0.01, 0.05, fine_pixel));
        solid_ground = mix(solid_ground, vec3<f32>(0.62, 0.58, 0.52),
            0.5 * smoothstep(0.93, 0.97, shells));
        let dune = 0.5 * sin(ridges.x * 21.0 + 5.0 * solid_patches(solid_xy, 1.1, fine_pixel))
            * (1.0 - smoothstep(0.03, 0.12, fine_pixel)) * (1.0 - solid_film);
        // too steep for it: earth
        let steep = 1.0 - smoothstep(0.55, 0.75, up + 0.15 * small);
        if (u_material.alpine.x > 0.0) {
            // a rocky coast: no sand above the water, forest, heather over the tree line,
            // rock where it is steep, snow on the tops
            let island = u_material.alpine.x < 20.0;
            let broad = solid_patches(solid_xy, 610.0, solid_pixel)
                + 0.7 * solid_patches(solid_xy, 230.0, solid_pixel);
            let near = solid_on(0, place, surface_normal, 11.0, fine_pixel);
            let far = solid_on(0, place + 40.0, surface_normal, 97.0, fine_pixel);
            let runs = solid_noise(vec2<f32>((solid_xy.x - solid_xy.y) * 0.05, solid_over * 0.012));
            let tone = clamp(0.5 + 0.8 * large + 0.6 * small + 0.5 * (far.w - 1.0), 0.0, 1.0);
            var rock = mix(vec3<f32>(0.165, 0.160, 0.158), vec3<f32>(0.330, 0.300, 0.270), tone);
            rock *= near.w * (0.45 + 0.55 * far.w) * (0.78 + 0.44 * runs);
            // lichen: grey green spots, yellow ones where the spray comes; black where the
            // water reaches, brown weed at the water itself
            let spots = smoothstep(1.15, 1.45, near.w);
            rock = mix(rock, vec3<f32>(0.27, 0.27, 0.20), 0.45 * spots);
            let wave = solid_over + 1.1 * small + 0.8 * large;
            let spray = smoothstep(0.9, 1.6, wave) * (1.0 - smoothstep(2.2, 4.4, wave));
            let yellow = 0.42 * spray * smoothstep(1.02, 1.3, near.w);
            rock = mix(rock, vec3<f32>(0.34, 0.20, 0.045), yellow);
            rock *= mix(0.30, 1.0, smoothstep(0.5, 1.7, wave));
            let weed = vec3<f32>(0.050, 0.040, 0.016) * near.w;
            rock = mix(weed, rock, smoothstep(-0.2, 0.45, wave));
            let tree_line = u_material.alpine.x * (1.0 + 0.30 * broad);
            let crowns = solid_laid(2, solid_xy, 95.0, fine_pixel);
            var forest = mix(vec3<f32>(0.022, 0.044, 0.019), vec3<f32>(0.052, 0.082, 0.026),
                clamp(0.35 + 0.8 * large + 0.5 * broad, 0.0, 1.0));
            forest *= crowns.z * crowns.z;
            // where single trees stand there is the forest's floor: moss, needles, heather
            let camera_at = u_stdinfo.cam_transform_inv[3].xyz;
            let trees_drawn = (1.0 - smoothstep(900.0, 2200.0,
                distance(camera_at, varyings.world_pos))) * u_material.trees;
            let floor_ = mix(vec3<f32>(0.034, 0.050, 0.016), vec3<f32>(0.056, 0.050, 0.024),
                clamp(0.45 + 0.9 * small + 0.5 * large, 0.0, 1.0)) * (0.35 + 0.65 * tufts.z);
            forest = mix(forest, floor_, trees_drawn);
            var heath = mix(vec3<f32>(0.080, 0.100, 0.034), vec3<f32>(0.150, 0.098, 0.052),
                clamp(0.5 + 0.8 * large + 0.6 * broad, 0.0, 1.0));
            heath *= tufts_light * (1.0 + 0.8 * small);
            let wooded = smoothstep(12.0, 40.0, solid_over + 25.0 * large)
                * (1.0 - smoothstep(0.85, 1.10, solid_over / tree_line));
            var cover = mix(grass, forest, wooded);
            cover = mix(cover, heath, smoothstep(0.85, 1.10, solid_over / tree_line));
            // the higher, the barer; none on cliffs
            let bare = smoothstep(1.0, 2.0, solid_over / tree_line + 0.6 * large);
            var holds = (1.0 - 0.75 * bare) * smoothstep(0.56 + 0.22 * bare, 0.76 + 0.16 * bare,
                up + 0.16 * large + 0.10 * small);
            if (island) {
                // heath and grass in the hollows, the backs bare
                let hollow = 1.5 * solid_patches(solid_xy, 31.0, solid_pixel)
                    + 0.8 * solid_patches(solid_xy, 11.0, solid_pixel) + 0.6 * small
                    + 0.35 * (1.0 - far.w) + 0.02 * (solid_over - 6.0);
                holds = smoothstep(0.10, 0.22, hollow) * smoothstep(0.80, 0.93, up);
                cover = mix(grass, heath, smoothstep(-0.25, 0.35, large + 0.5 * small));
            }
            let snow_line = u_material.alpine.y * (1.0 - 0.22 * broad - 0.10 * large);
            let snow = smoothstep(0.94, 1.08, solid_over / snow_line)
                * smoothstep(0.52, 0.72, up + 0.22 * large + 0.12 * small);
            solid_green = smoothstep(-0.35, 0.15, above + 0.9 * large + 0.9 * small) * holds;
            // (plants fill the joints first and leave the high spots)
            let edge = 4.0 * solid_green * (1.0 - solid_green);
            solid_green = clamp(solid_green + 0.8 * edge * (1.0 - near.w), 0.0, 1.0);
            let rocky = smoothstep(-1.5, -1.1, above + 0.15 * small);
            solid_ground = mix(solid_ground, rock, rocky);
            solid_ground = mix(solid_ground, cover, solid_green);
            solid_ground = mix(solid_ground, vec3<f32>(0.74, 0.77, 0.82), snow);
            solid_slope = mix(rocky * (near.xyz + 0.8 * far.xyz),
                vec3<f32>(mix(tufts.xy, 0.8 * crowns.xy, wooded * (1.0 - trees_drawn)), 0.0),
                solid_green)
                * (1.0 - 0.85 * snow);
            solid_green *= 1.0 - snow;
            solid_rough = (1.0 - 0.85 * snow) * smoothstep(4.0, 60.0, solid_over);
        } else {
            solid_green = smoothstep(-0.15, 0.25, above + 0.9 * large + 0.9 * small
                + 0.25 * (tufts.w - 0.5));
            // banks too steep for sand: stones
            let near = solid_on(0, place, surface_normal, 5.0, fine_pixel);
            let bank = vec3<f32>(0.21, 0.19, 0.16) * near.w * near.w;
            let earth = mix(grass, vec3<f32>(0.150, 0.110, 0.070) * near.w, steep);
            solid_ground = mix(solid_ground, bank, steep);
            solid_ground = mix(solid_ground, earth, solid_green);
            solid_slope = mix(steep * near.xyz + vec3<f32>((1.0 - steep) * (0.10 * dune
                + 0.12 * sandy * vec2<f32>(0.7, 0.4)), 0.0), vec3<f32>(tufts.xy, 0.0),
                solid_green * (1.0 - steep));
        }
    }
    var solid_paved = 0.0;  // streets between the buildings of the run
    var solid_swept = 0.0;  // of snow
    $$ if streets
    {
        let along_x = length(dpdx(varyings.world_pos));
        let along_y = length(dpdy(varyings.world_pos));
        let made = solid_street(varyings.world_pos.xy,
            max(min(along_x, along_y), 0.30 * max(along_x, along_y)));
        // (also where the bed begins to rise to a wall: the drawn wall stands there)
        solid_paved = made.there * step(0.05, abs(surface_normal.z));
        solid_ground = mix(solid_ground, made.color, solid_paved);
        solid_slope = mix(solid_slope, vec3<f32>(made.slope, 0.0), solid_paved);
        solid_swept = solid_paved * made.swept;
        solid_green *= 1.0 - solid_paved;
        solid_rough *= 1.0 - solid_paved;
    }
    $$ endif
    // the shadows of mountains and clouds, and how much of the sky is seen from here
    let solid_sky = solid_open(varyings.world_pos.xy, varyings.world_pos.z);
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
        let own = u_wobject.world_transform_inv * vec4<f32>(varyings.solid_rest, 1.0);
        if (varyings.solid_there < 1.0) {
            // leaf by leaf, or evenly all over
            let e = varyings.elementIndex;
            let even = fract(52.9829189
                * fract(dot(varyings.position.xy, vec2<f32>(0.06711056, 0.00583715))));
            let leaf = solid_hash(vec2<f32>(f32(e % 97u), f32(e / 97u)));
            let by_leaf = u_material.grove_eye.w > 1.5 && i32(u_material.detail + 0.5) == 20;
            if (select(even, leaf, by_leaf) >= varyings.solid_there) { discard; }
        }
        let facing = transpose(u_wobject.world_transform) * vec4<f32>(surface_normal, 0.0);
        if (i32(u_material.detail + 0.5) == 20 && solid_pixel < 2.0) {
            // a spray of leaves is cut out of each face
            let level_ = normalize(cross(dpdx(varyings.solid_rest), dpdy(varyings.solid_rest)));
            let w = abs(level_);
            var on = own.xy;
            if (w.x > w.y && w.x > w.z) { on = own.yz; } else if (w.y > w.z) { on = own.xz; }
            // (far off whole sprays: what is as small as a pixel only flickers)
            let size = 0.115 * exp2(ceil(log2(max(solid_pixel * 3.0 / 0.115, 1.0))));
            var open = mix(0.52, 0.74, smoothstep(0.03, 0.14, solid_pixel));
            if (u_material.wind.w > 0.5 && u_material.weather.y > 0.5) {
                // bare in winter: of the crown its twigs are left, from afar a haze
                open = select(0.22, 0.46, u_material.wind.w > 1.5);
                if (solid_pixel < 0.045) {
                    let wide = max(0.0045, 0.45 * solid_pixel);
                    let twigs = min(solid_twig(on, 0.34),
                        solid_twig(vec2<f32>(on.y + 7.0, on.x), 0.17));
                    if (twigs > wide) { discard; }
                    open = 2.0;
                }
            }
            // (nor is one seen from its edge: a streak)
            let view_way = normalize(u_stdinfo.cam_transform_inv[3].xyz - varyings.world_pos);
            let edge_on = abs(dot(level_, view_way)) < 0.20 && solid_pixel < 0.2;
            if (edge_on || solid_leaf(on, size) > open) { discard; }
        }
        if (i32(u_material.detail + 0.5) == 5 && solid_pixel < 0.35) {
            // leaves end raggedly
            let view_way = normalize(u_stdinfo.cam_transform_inv[3].xyz - varyings.world_pos);
            let edge = abs(dot(normalize(cross(dpdx(varyings.world_pos), dpdy(varyings.world_pos))),
                view_way));
            let leaf = solid_noise(vec2<f32>(own.x + 0.7 * own.z, own.y - 0.6 * own.z) * 5.0
                / max(solid_pixel * 4.0, 0.12));
            if (edge < 0.75 * leaf * (1.0 - solid_pixel / 0.35)) { discard; }
        }
        let made = solid_detail(i32(u_material.detail + 0.5), solid_ground, own.xyz / own.w,
            normalize(facing.xyz), solid_pixel);
        solid_ground = made.rgb;
        if (i32(u_material.detail + 0.5) == 20) {
            if (u_material.wind.w > 0.5) {
                // autumn: each tree has got its own way, and each branch
                let one = solid_noise(own.xy * 0.16 + 31.0);
                let some = solid_noise(vec2<f32>(own.x + own.z, own.y - own.z) * 0.9);
                let turned = clamp(1.5 * one + 0.5 * some - 0.25, 0.0, 1.0);
                let bright = dot(solid_ground, vec3<f32>(0.5, 0.45, 0.05));
                var gold = mix(vec3<f32>(2.9, 1.95, 0.22), vec3<f32>(2.7, 1.05, 0.16), turned);
                gold = mix(gold, vec3<f32>(1.75, 0.60, 0.20), smoothstep(0.72, 1.0, turned));
                let share = u_material.weather.z * smoothstep(0.0, 0.25, turned + 0.12);
                solid_ground = mix(solid_ground, bright * gold, share);
                let twigs = vec3<f32>(0.085, 0.062, 0.050) * (0.7 + 0.6 * some);
                solid_ground = mix(solid_ground, twigs, u_material.weather.y);
            }
        }
        solid_glass = made.w;
        if (u_material.lamps > 0.0) {
            solid_light = solid_shine(i32(u_material.detail + 0.5), diffuse_color.rgb,
                own.xyz / own.w, normalize(facing.xyz), solid_pixel);
        }
    }
    $$ if weathered
    if (i32(u_material.detail + 0.5) == 23) {
        let along = normalize(vec3<f32>(-surface_normal.y, surface_normal.x, 0.0));
        let eye = normalize(u_stdinfo.cam_transform_inv[3].xyz - varyings.world_pos);
        let own = vec2<f32>(varyings.solid_part.x, varyings.solid_part.y);
        let foot = max(length(dpdx(own)), length(dpdy(own)));
        let least = min(length(dpdx(own)), length(dpdy(own)));
        let made = solid_facade(varyings.solid_part, diffuse_color.rgb,
            vec3<f32>(dot(eye, along), eye.z, abs(dot(eye, surface_normal))),
            max(0.35 * foot, least), min(u_material.lamps, 1.0));
        solid_ground = made.color;
        solid_glass = made.glass;
        solid_light = made.light;
    }
    let solid_r = varyings.solid_part.xyz;
    let solid_dx = dpdx(solid_r);
    let solid_dy = dpdy(solid_r);
    let solid_rx = dpdx(varyings.world_pos);
    let solid_ry = dpdy(varyings.world_pos);
    let solid_own = max(length(solid_dx), length(solid_dy));
    let solid_face = cross(solid_dx, solid_dy) / max(length(cross(solid_dx, solid_dy)), 1e-20);
    var solid_look = solid_worn(solid_r, solid_face, max(varyings.solid_part.w, 0.0),
        solid_ground, solid_own);
    let solid_hx = dpdx(solid_look.dents);
    let solid_hy = dpdy(solid_look.dents);
    let solid_known = varyings.solid_part.w >= 0.0 && u_material.weathering > 0.5;
    if (solid_known) { solid_ground = solid_look.albedo; }
    $$ endif
    // muddy water leaves silt where it has been, thickest at its highest line on a wall
    if (u_material.mud > 0.0 && u_material.wet_box.z > 0.0) {
        let there = (varyings.world_pos.xy - u_material.wet_box.xy) / u_material.wet_box.zw;
        let size = vec2<f32>(textureDimensions(t_wet));
        // (the highest of the places round it: a wall's own is dry)
        var high = -3.0e4;
        for (var k = 0; k < 9; k++) {
            let at = there + 1.6 * vec2<f32>(f32(k % 3) - 1.0, f32(k / 3) - 1.0) / size;
            high = max(high, textureSampleLevel(t_wet, s_wet, at, 0.0).a);
        }
        let ragged = 0.05 * (solid_noise(varyings.world_pos.xy * 2.1 + varyings.world_pos.z) - 0.5)
            + 0.03 * (solid_noise(varyings.world_pos.xy * 9.0 + 3.0) - 0.5);
        let under = high - solid_over + ragged;
        let flat_ = abs(surface_normal.z);
        let line = exp(-max(under, 0.0) / 0.10);
        let cloudy = 0.7 + 0.6 * solid_noise(varyings.world_pos.xy * 0.6);
        let silt = u_material.mud * smoothstep(-0.015, 0.02, under)
            * clamp(mix(0.34 + 0.45 * line, 0.72, flat_) * cloudy, 0.0, 0.92);
        solid_ground = mix(solid_ground, vec3<f32>(0.150, 0.108, 0.066), silt);
    }
    // rain: all is wet, water stands in the hollows of what is level and hard
    let solid_kind = i32(u_material.detail + 0.5);
    if (u_material.weather.x > 0.0) {
        let much = clamp(u_material.weather.x * 1.6, 0.0, 1.0);
        let level_ = smoothstep(0.96, 0.995, abs(surface_normal.z));
        let hollow = solid_noise(varyings.world_pos.xy * 0.23)
            + 0.5 * solid_noise(varyings.world_pos.xy * 0.71 + 9.0);
        let hard = max(solid_paved, select(0.0, 1.0, u_material.grass_from <= 0.0
            && solid_kind != 20 && solid_kind != 5));
        solid_wet = max(solid_wet, 0.8 * much * (0.6 + 0.4 * abs(surface_normal.z)));
        solid_film = max(solid_film, much * hard * level_ * smoothstep(0.72, 0.95, hollow));
        solid_ground *= 1.0 - 0.22 * much * (1.0 - solid_drank);
    }
    // winter: snow on what looks up, not where waves come or where it is steep
    var solid_snow = 0.0;
    if (u_material.weather.y > 0.5) {
        let uneven = solid_noise(varyings.world_pos.xy * 0.9)
            + 0.5 * solid_noise(varyings.world_pos.xy * 3.7);
        let up = surface_normal.z * select(-1.0, 1.0, surface_normal.z >= 0.0 || solid_kind < 0);
        let above = smoothstep(0.35, 0.60, solid_over / solid_reach + 0.12 * (uneven - 0.75))
            * smoothstep(0.7, 1.0, solid_over / max(0.55 * u_material.grass_from, 1e-3));
        solid_snow = smoothstep(0.50, 0.78, up + 0.22 * (uneven - 0.75));
        if (solid_kind == 20) {
            // on needles in lumps, on twigs hardly
            let lumps = solid_noise(varyings.world_pos.xy * 3.1 + 2.3 * varyings.world_pos.z);
            solid_snow = 0.85 * smoothstep(0.42, 0.62, surface_normal.z + 0.8 * (lumps - 0.5));
            solid_snow = mix(solid_snow, 0.35 + 0.35 * solid_snow,
                smoothstep(0.1, 0.5, solid_pixel))
                * (1.0 - 0.75 * step(0.5, u_material.wind.w));
        } else if (solid_kind == 21 || solid_kind == 22) {
            solid_snow *= 0.5;
        }
        solid_snow *= above * (1.0 - 0.9 * solid_wet) * u_material.weather.y
            * (1.0 - clamp(solid_swept, 0.0, 0.95));
        let drift = 0.93 + 0.10 * (solid_noise(varyings.world_pos.xy * 0.21) - 0.5);
        solid_ground = mix(solid_ground, vec3<f32>(0.70, 0.75, 0.83) * drift, solid_snow);
        solid_slope *= 1.0 - 0.8 * solid_snow;
    }
    let solid_dark = u_material.wet * solid_wet * (1.0 + 0.45 * solid_drank);
    // (earth and sand get richer in colour too)
    let solid_rich = mix(solid_ground, solid_ground * solid_ground * 1.6, 0.35 * solid_drank
        * min(2.5 * u_material.wet, 1.0));
    let physical_albedo = mix(solid_rich * (1.0 - solid_dark), vec3<f32>(0.80), 0.8 * solid_lace);
""",
    ),
    (
        "geometry.normal = normal;",
        """
        if (u_material.grass_from > 0.0 || solid_paved > 0.0) {
            let up = select(-normal, normal, surface_normal.z > 0.0);
            let across = (solid_slope - dot(solid_slope, up) * up)
                * (1.0 - 0.85 * solid_film);
            normal = normalize(up - across);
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
        material.roughness = mix(material.roughness, 0.07, solid_film * (1.0 - solid_green)
            * min(3.0 * u_material.wet, 1.0));
        material.roughness = mix(material.roughness, 0.08, solid_glass);
        material.roughness = mix(material.roughness,
            mix(0.32, 0.07, solid_film), select(0.0, 0.75, u_material.weather.x > 0.0)
            * (1.0 - solid_green) * select(1.0, 0.25, solid_kind == 20));
        material.roughness = mix(material.roughness, 0.92, solid_snow);
        // Punctual light""",
    ),
    (
        "// Combine direct and indirect light",
        """
    $$ if lighting
    reflected_light.direct_diffuse *= solid_sky.x;
    if (u_material.hall.w > 0.0 && solid_over < 0.0) {
        // in the water of a basin there is less light than over it
        let solid_sunk = smoothstep(0.0, 0.05 * u_material.hall.w, -solid_over);
        reflected_light.direct_diffuse *= 1.0 - 0.36 * solid_sunk;
        reflected_light.indirect_diffuse *= 1.0 - 0.25 * solid_sunk;
    }
    if (u_material.net.x > 0.0 && solid_over < 0.0) {
        // the light that the waves over it gather and spread (lagoonviz.render.basin)
        let solid_down_ = -solid_over;
        let from_ = (varyings.world_pos.xy + u_material.net.yz * solid_down_
            - u_material.glow_box.xy) / u_material.glow_box.zw;
        let bent = textureSampleLevel(t_glow, s_glow, from_, 0.0).r;
        let gathers = 1.0 + 0.34 * u_material.net.w * solid_down_ * bent;
        reflected_light.direct_diffuse *= mix(1.0, clamp(1.0 / max(gathers, 0.35),
            0.45, 2.3), u_material.net.x * smoothstep(0.0, 0.05 * u_material.hall.w, solid_down_));
    }
    // (what is under water does not shine: the glints of wet sand came up through the sea as
    // bright blue flakes)
    reflected_light.direct_specular *= solid_sky.x * (1.0 - u_material.sunk);
    reflected_light.indirect_diffuse *= solid_sky.y;
    reflected_light.indirect_specular *= solid_sky.y * (1.0 - u_material.sunk);
    $$ if num_dir_lights > 0
    if (i32(u_material.detail + 0.5) == 20) {
        // the sun shines through leaves
        let solid_sun = normalize(-u_directional_lights[0].direction.xyz);
        let through = max(-dot(normal, solid_sun), 0.0) + 0.25;
        reflected_light.indirect_diffuse += physical_albedo * vec3<f32>(1.25, 1.35, 0.55)
            * srgb2physical(u_directional_lights[0].color.rgb) * through * solid_sky.x * 0.16
            * (1.0 - solid_snow);
    }
    $$ endif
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
    // bright light runs into white softly, as on the water
    let solid_soft = 1.0 - exp(-(physical_color - 0.55) / 0.45) * 0.45;
    physical_color = select(physical_color, solid_soft,
        (physical_color > vec3<f32>(0.55)) & vec3<bool>(u_material.has_sea > 0.5));
    $$ if USE_IBL is defined
    if (u_material.has_sea > 0.5 && !is_orthographic()) {
        let solid_way = u_stdinfo.cam_transform_inv[3].xyz - varyings.world_pos;
        let solid_haze = 1.0 - exp(-length(solid_way) / u_material.haze);
        let solid_far = normalize(vec3<f32>(solid_way.x, -solid_way.y, 0.03 * length(solid_way)));
        let solid_air = srgb2physical(textureSampleLevel(t_env_map, s_env_map, solid_far, 5.0).rgb);
        // a little air scatters blue, much of it is white; lit by a low sun it is golden
        // (yellow on dark woods would look green)
        let solid_red = max(solid_air.r, 1e-4);
        let solid_warm = (1.0 - smoothstep(0.55, 1.0, solid_air.b / solid_red))
            * smoothstep(0.35, 0.75, solid_air.g / solid_red);
        let solid_thin = (1.0 - solid_haze) * (1.0 - smoothstep(0.6, 0.95, solid_air.g));
        let solid_blue = mix(mix(vec3<f32>(0.94), vec3<f32>(0.74, 0.92, 1.16), solid_thin),
            vec3<f32>(0.97, 0.74, 0.72), solid_warm);
        physical_color = mix(physical_color, solid_air * solid_blue, solid_haze);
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
def ground_tiles():
    """The tiles of rock, heath and forest (:mod:`lagoonviz.core.ground`), as one texture."""
    import pygfx as gfx

    from lagoonviz.core import ground

    made = ground.tiles()
    return gfx.Texture(
        made,
        dim=2,
        size=(*made.shape[1:3], len(made)),
        colorspace="physical",
        generate_mipmaps=True,
    )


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
            wet_box="4xf4",  # the map of what the water made wet (width 0: none)
            sea_level="f4",
            wave_reach="f4",
            wet="f4",
            haze="f4",
            has_sea="f4",
            sunk="f4",  # 1: as seen through the water, 0: in the air
            grass_from="f4",
            detail="f4",  # lagoonviz.core.scenery.DETAILS; -1: none
            trees="f4",  # single trees stand in the forests
            alpine="2xf4",  # tree line and snow line over the water [m] (0: no mountains)
            glow_box="4xf4",  # the map of the ground that lamps light: x, y, width, height
            glow_top="f4",  # how high over the water they hang
            lamps="f4",  # how strongly they are lit
            weathering="f4",
            grove_eye="4xf4",  # trees: the camera's place; 0: none, 2: fades leaf by leaf
            grove_reach="4xf4",  # this version comes in from, to, goes from, to [m]
            grove_all="2xf4",  # all stand to so far [m]; how differently far they seem
            wind="4xf4",  # where to (x, y), how strong; a tree that loses its leaves: 1, 2
            weather="4xf4",  # rain, winter, autumn, the time [s]
            mud="f4",  # the water leaves silt
            street_box="4xf4",  # the map of the streets: x, y, width, height
            hall="4xf4",  # of a wave basin: its middle, the still water, its unit (else 0)
            net="4xf4",  # the net of light: how much of it, how far aside per depth, its way
            wind_beats="4xf4",  # lagoonviz.render.groves.gusts
            **open_sky.UNIFORMS,
        )

        from_the_sea = True  # it wants the settings of the sea it stands in

        def __init__(self, *args, wet: float = WET_ELSE, **kwargs):
            super().__init__(*args, **kwargs)
            self._store.shore = _no_shore()
            self._store.glow = no_glow()
            self._store.wet = no_glow()
            self._store.streets = None
            self._store.ground = ground_tiles()
            open_sky.nothing(self)
            self.set(wet=wet, has_sea=0.0, haze=1.0, wave_reach=1.0, detail=-1.0, glow_top=1.0)
            self.set(glow_box=(0.0, 0.0, 1.0, 1.0), lamps=0.0, trees=0.0, wet_box=0.0)
            self.set(weather=0.0, mud=0.0, hall=0.0, net=0.0)
            self.takes_snow = True

        @property
        def shore(self):
            """The map of where water is near (a texture over ``shore_box``)."""
            return self._store.shore

        @shore.setter
        def shore(self, texture) -> None:
            if self._store.shore is not texture:
                self._store.shore = texture

        def set_wet(self, box, texture) -> None:
            """The map of what the water made wet, over ``box``."""
            if self._store.wet is not texture:
                self._store.wet = texture
            self.uniform_buffer.data["wet_box"] = box

        def set_streets(self, box, texture) -> None:
            """The map of the streets on it, over ``box``; texture None: it has none."""
            if self._store.streets is not texture:
                self._store.streets = texture
                self.uniform_buffer.data["street_box"] = box
                self.uniform_buffer.update_full()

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
            for name in ("shore", "glow", "wet"):
                view = GfxTextureView(getattr(wobject.material._store, name), view_dim="2d")
                bindings[first] = Binding(f"s_{name}", "sampler/filtering", sampler, "FRAGMENT")
                bindings[first + 1] = Binding(f"t_{name}", "texture/auto", view, "FRAGMENT")
                first += 2
            tiles = GfxTextureView(wobject.material._store.ground, view_dim="2d-array")
            repeat = GfxSampler("linear", "repeat")
            bindings[first] = Binding("s_ground", "sampler/filtering", repeat, "FRAGMENT")
            bindings[first + 1] = Binding("t_ground", "texture/auto", tiles, "FRAGMENT")
            sky = open_sky.bindings(wobject.material, first + 2)
            bindings.update(sky)
            streets = wobject.material._store.streets
            self["streets"] = streets is not None
            if streets is not None:  # (sampled as the wet map is)
                view = GfxTextureView(streets, view_dim="2d")
                bindings[max(sky) + 1] = Binding("t_streets", "texture/auto", view, "FRAGMENT")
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
            functions = open_sky.WGSL + _FUNCTIONS
            functions += _WEATHER + _FACADES if self["weathered"] else ""
            functions += _STREETS if self["streets"] else ""
            code = code.replace(_SHADOWS, _soft_edged_shadows(), 1)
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


_SHADOWS = "{$ include 'pygfx.light_shadow.wgsl' $}"


@lru_cache(maxsize=1)
def _soft_edged_shadows() -> str:
    """pygfx's shadows, but fading out towards the edge of the map: it covers what is near
    only, and a tree's long shadow would end there in a line."""
    from pygfx.renderers.wgpu import load_wgsl

    return load_wgsl("light_shadow.wgsl").replace(
        "return shadow;",
        """let to_edge = min(min(light_local.x, 1.0 - light_local.x),
        min(light_local.y, 1.0 - light_local.y));
    return mix(1.0, shadow, smoothstep(0.0, 0.10, to_edge));""",
        1,
    )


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
