# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Clouds with a body for the Sea look's sky: a layer of broken cumulus, marched through on
the GPU.

The clouds are a field of water in the air, made of noise: heaps over a flat base, frayed at
their edges. Along every line of sight the light they scatter to the eye is summed up: that of
the sun, weakened on its way through the cloud (and scattered on more than once, which keeps
thick clouds from turning black), and that of the sky from above and of the sea from below. Far
off they go under in the haze.

    colour, through = clouds(directions, sun, cover=0.6)   # None without a GPU

``colour`` are shares of the sun's light (first) and of the sky's (second), ``through`` how
much of what lies behind is seen. The sky is made once and kept, so its clouds stand still.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

#: the noise's grid, and the rays computed in one go
NOISE, RAYS = 96, 262144

_WGSL = """
struct Settings { sun: vec4<f32>, cover: f32, base: f32, top: f32, dense: f32,
    count: u32, seed: f32, wind: vec2<f32> };
@group(0) @binding(0) var<uniform> s: Settings;
@group(0) @binding(1) var<storage, read> rays: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> seen: array<vec4<f32>>;
@group(0) @binding(3) var noise: texture_3d<f32>;
@group(0) @binding(4) var smooth_: sampler;

const EARTH = 6.371e6;

fn at(p: vec3<f32>) -> vec4<f32> { return textureSampleLevel(noise, smooth_, p, 0.0); }

// the water in the air [1: as dense as it gets] at a place: x, y along the sea, z the height
fn water(p: vec3<f32>, fine: bool) -> f32 {
    let h = clamp((p.z - s.base) / (s.top - s.base), 0.0, 1.0);
    let q = vec3<f32>(p.xy + s.seed * 9000.0, p.z);
    // where the heaps are, and the wide gaps between their fields
    let wide = at(vec3<f32>(q.xy / 47000.0, 0.37)).x;
    let heap = at(vec3<f32>(q.xy / 11000.0 + 0.21, 0.11 + q.z / 21000.0)).x;
    var here = 0.66 * heap + 0.34 * wide - (1.0 - s.cover);
    if (here <= 0.0) { return 0.0; }
    // flat below, rounded and thinner above: tall only where there is much of it
    let tall = clamp(0.22 + 2.4 * here, 0.0, 1.0);
    here = 3.4 * here * smoothstep(0.0, 0.06, h) * (1.0 - smoothstep(0.35 * tall, tall, h));
    let a = at(q / 2700.0).y;
    let b = at(q / 1010.0 + 0.4).y;
    here -= 0.36 * a + 0.34 * b;
    if (here <= 0.0) { return 0.0; }
    if (fine) {
        let e = at(q / 390.0 + 0.7).y;
        let f = at(q / 137.0 + 0.2).y;
        here -= (0.40 * e + 0.24 * f) * (1.0 - 0.75 * clamp(here, 0.0, 1.0));
    }
    return clamp(3.0 * here, 0.0, 1.0);
}

fn hg(c: f32, g: f32) -> f32 {
    return (1.0 - g * g) / (12.566 * pow(max(1.0 + g * g - 2.0 * g * c, 1e-4), 1.5));
}

// how far along a ray a height is reached, over a round earth
fn reach(up: f32, height: f32) -> f32 {
    let b = EARTH * up;
    return -b + sqrt(b * b + 2.0 * EARTH * height + height * height);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= s.count) { return; }
    let d = normalize(rays[id.x].xyz);
    let up = max(d.z, 0.0);
    let from_ = reach(up, s.base);
    let to = min(reach(up, s.top), from_ + 22000.0);
    let steps = 260;
    let dt = (to - from_) / f32(steps);
    let c = dot(d, s.sun.xyz);
    var through = 1.0;
    var sunlit = 0.0;
    var skylit = 0.0;
    var way = 0.0;
    var weight = 0.0;
    for (var i = 0; i < steps; i++) {
        let t = from_ + dt * (f32(i) + 0.5);
        // the height over the round sea
        let z = d.z * t + 0.5 * t * t * (1.0 - d.z * d.z) / EARTH;
        let p = vec3<f32>(d.xy * t + s.wind, z);
        let w = water(p, true);
        if (w <= 0.003) {
            // well outside of the clouds: on in longer steps
            if (w == 0.0 && water(p + d * dt * 2.0, false) == 0.0) { i += 1; }
            continue;
        }
        let sigma = s.dense * w;
        // the water between here and the sun
        var over = 0.0;
        var last = 0.0;
        for (var k = 0; k < 6; k++) {
            let far = 60.0 * pow(1.95, f32(k));
            over += water(p + s.sun.xyz * (0.5 * (last + far)), k < 2) * (far - last);
            last = far;
        }
        over *= s.dense;
        // scattered once, twice, ...: each time weaker, more evenly, and deeper in
        var light = 0.0;
        var a = 1.0;
        for (var n = 0; n < 4; n++) {
            let g = pow(0.55, f32(n));
            let phase = 0.72 * hg(c, 0.80 * g) + 0.28 * hg(c, -0.25 * g);
            light += a * phase * exp(-over * a);
            a *= 0.42;
        }
        light *= 1.0 - 0.35 * exp(-2.0 * over - 4.0 * w);
        let h = clamp((p.z - s.base) / (s.top - s.base), 0.0, 1.0);
        let around = 0.30 + 0.70 * pow(h, 0.7) + 0.10 * (1.0 - h);
        let step_ = exp(-sigma * dt);
        let part = through * (1.0 - step_);
        sunlit += part * light * 12.566;
        skylit += part * around;
        way += part * t;
        weight += part;
        through *= step_;
        if (through < 0.01) { through = 0.0; break; }
    }
    // the farther off, the more of the air's own light lies before it
    let far = way / max(weight, 1e-5);
    let clear = exp(-far / 46000.0);
    seen[id.x] = vec4<f32>(sunlit * clear, skylit * clear, 1.0 - (1.0 - through) * clear, far);
}
"""


@lru_cache(maxsize=1)
def _noise(n: int = NOISE) -> np.ndarray:
    """(n, n, n, 4) uint8, tiling: heaps (cells rounded off by smooth noise), and their
    billows (cells of three sizes, 0 in their middles)."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(23)
    axis = (np.arange(n) + 0.5) / n
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
    places = np.stack([x.ravel(), y.ravel(), z.ravel()], 1)

    def cells(count: int) -> np.ndarray:
        # one point in every box of a grid: evenly spread, no holes
        box = np.stack(np.meshgrid(*[np.arange(count)] * 3, indexing="ij"), -1).reshape(-1, 3)
        points = (box + rng.random(box.shape)) / count
        far, _ = cKDTree(points % 1.0, boxsize=1.0).query(places, workers=-1)
        return np.clip(far.reshape(n, n, n) * count / 1.05, 0.0, 1.0)

    k = np.fft.fftfreq(n, 1.0 / n)
    size = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2)
    band = np.where((size >= 2) & (size <= 26), np.maximum(size, 1.0) ** -2.6, 0.0)
    even = np.fft.ifftn(np.fft.fftn(rng.normal(size=(n, n, n))) * band).real
    order = np.empty(even.size)
    order[np.argsort(even, axis=None)] = np.linspace(0, 1, even.size)
    even = order.reshape(even.shape)
    a, b, c = cells(5), cells(11), cells(23)
    billow = 0.58 * a + 0.28 * b + 0.14 * c
    heap = np.clip(0.70 * even + 0.42 * (1.0 - a) - 0.05, 0.0, 1.0)
    out = np.zeros((n, n, n, 4), np.uint8)
    out[..., 0], out[..., 1], out[..., 3] = heap * 255, billow * 255, 255
    return out


def clouds(d: np.ndarray, sun, cover: float = 0.6, seed: float = 1.0):
    """The clouds in directions ``d`` (n, 3), z >= 0: (n, 2) the light they send, as shares of
    the sun's and the sky's, and (n,) how much of what is behind them is seen. None where no
    GPU (nor a driver that computes in its place) is found."""
    try:
        import wgpu
        from pygfx.renderers.wgpu import get_shared

        device = get_shared().device
        return _march(wgpu, device, np.asarray(d, np.float32), sun, cover, seed)
    except Exception:  # noqa: BLE001 (whatever a driver says: the sky then has its flat clouds)
        return None


def _march(wgpu, device, d: np.ndarray, sun, cover: float, seed: float):
    n = NOISE
    use = wgpu.BufferUsage
    texture = device.create_texture(
        size=(n, n, n),
        dimension="3d",
        format="rgba8unorm",
        usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
    )
    device.queue.write_texture(
        {"texture": texture}, _noise().tobytes(), {"bytes_per_row": 4 * n, "rows_per_image": n},
        (n, n, n),
    )  # fmt: skip
    sampler = device.create_sampler(
        address_mode_u="repeat", address_mode_v="repeat", address_mode_w="repeat",
        mag_filter="linear", min_filter="linear",
    )  # fmt: skip
    pipeline = device.create_compute_pipeline(
        layout="auto",
        compute={"module": device.create_shader_module(code=_WGSL), "entry_point": "main"},
    )
    sun = np.asarray(sun, float) / float(np.linalg.norm(sun))
    parts = []
    for first in range(0, len(d), RAYS):
        some = np.zeros((len(d[first : first + RAYS]), 4), np.float32)
        some[:, :3] = d[first : first + RAYS]
        head = np.array([*sun, 0, cover, 1050.0, 2900.0, 0.011], np.float32).tobytes()
        head += np.uint32(len(some)).tobytes()
        head += np.array([seed, 2300.0, 800.0], np.float32).tobytes()
        settings = device.create_buffer_with_data(data=head, usage=use.UNIFORM)
        rays = device.create_buffer_with_data(data=some.tobytes(), usage=use.STORAGE)
        seen = device.create_buffer(size=some.nbytes, usage=use.STORAGE | use.COPY_SRC)
        group = device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": settings}},
                {"binding": 1, "resource": {"buffer": rays}},
                {"binding": 2, "resource": {"buffer": seen}},
                {"binding": 3, "resource": texture.create_view()},
                {"binding": 4, "resource": sampler},
            ],
        )
        encoder = device.create_command_encoder()
        work = encoder.begin_compute_pass()
        work.set_pipeline(pipeline)
        work.set_bind_group(0, group)
        work.dispatch_workgroups((len(some) + 63) // 64)
        work.end()
        device.queue.submit([encoder.finish()])
        parts.append(np.frombuffer(device.queue.read_buffer(seen), np.float32).reshape(-1, 4))
    out = np.concatenate(parts)
    return out[:, :2], out[:, 2]
