# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The sea as LAGOON's own 3D view draws it in the Sea look, on the GPU and without
Blender: the water of the REEF3D::CORAL films (sailing yacht, marine operations).

The surface itself (its shape and its normals) is REEF3D's. What this adds is light,
and small ripples:

* the sky mirrored in the water, more of it the flatter the view (Fresnel), broken up
  by the ripples, with the sun's glitter;
* the water's own colour: dark from above, green-blue where light comes through the
  crests, and the bed and hulls under water seen through it, the fainter the longer
  the way through the water;
* bodies, structures and land mirrored in it (drawn once more from under the surface);
* the sea beyond the domain, out to the horizon: the waves at the edge die out into
  the still water level, as the path traced coast has it.

The **ripples** are drawn, not computed: short waves below what the grid resolves, a
random wind sea (:class:`Ripples`) as slopes in a texture that tiles. They only tilt
the light, the surface keeps its heights. Their size follows the grid (a flume gets
millimetres, a coast metres), and they move with the time of the data, so a film looks
the same however its frames are made. Where ripples are smaller than a pixel, what is
lost of their slopes makes the water rougher instead, so nothing flickers far off.

The NumPy part (:class:`Ripples`, :class:`SeaAround`, :func:`mirror_matrices`) has no
pygfx; the rest makes the pygfx objects, on the first use.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

#: how strong the ripples are, by the free surface's "ripples" setting
RIPPLE_AMOUNTS = {"none": 0.0, "light": 0.5, "medium": 1.0, "strong": 1.6}
DEFAULT_RIPPLES = "medium"
#: the ripples' tile: texels across, grid cells across, and at most this many metres
RIPPLE_TEXELS = 256
RIPPLE_CELLS = 24.0
RIPPLE_TILE_MOST = 60.0
#: the ripples' slope (root mean square) at sea: a fresh breeze, as in the yacht film
RIPPLE_SLOPE = 0.15
#: the colours of the water: light from inside it (crests, shallows); the deep water is
#: this many times darker, and bluer
DEEP_SHADE = np.array([0.36, 0.29, 0.46])
#: how much of red, green and blue light is lost over the look's absorption length
ABSORB = np.array([1.9, 0.85, 0.75])
#: the absorption length: this share of the water's depth, at most so many metres
CLEAR_SHARE = 0.35
CLEAR_MOST = 5.0
#: the haze over the sea: half thick after this many domain sizes, never nearer [m]
HAZE_EXTENTS = 25.0
#: the sea reaches this many domain sizes out
REACH = 400.0
#: a height under the water that says "nothing there"
NOTHING = -3.0e4


# ======================================================================== ripples
def ripple_tile(cell: float) -> float:
    """The size [m] of the ripples' tile over a grid of cells ``cell`` wide: waves up to
    a few cells long, those the grid cannot carry."""
    return float(np.clip(RIPPLE_CELLS * max(float(cell), 1e-9), 1e-6, RIPPLE_TILE_MOST))


def ripple_slope(tile: float) -> float:
    """The ripples' slope (root mean square) for a tile: the sea's, less in a flume,
    where no wind blows."""
    return RIPPLE_SLOPE * float(np.clip((tile / 17.0) ** 0.25, 0.35, 1.0))


def ripple_time(time: float, interval: float | None, tile: float) -> float:
    """The ripples' own time at the time ``time`` of the data. Outputs ``interval``
    apart by more than ripples keep their shape would make them jump from frame to
    frame: then they run slower, by a fixed factor, so a time has one picture."""
    keep = 0.08 * math.sqrt(max(tile, 1e-9) / 9.81)
    if interval is None or not interval > keep:
        return float(time)
    return float(time) * keep / float(interval)


class Ripples:
    """A random wind sea of short waves on a tile, travelling along x (REEF3D's usual
    wave direction): slopes with a root mean square of 1, at any time."""

    def __init__(self, size: int = RIPPLE_TEXELS, seed: int = 5) -> None:
        self.size = int(size)
        rng = np.random.default_rng(seed)
        i = np.fft.fftfreq(self.size, 1.0 / self.size)
        kx, ky = np.meshgrid(i, i)  # waves to a tile along x (columns) and y (rows)
        k = np.hypot(kx, ky)
        # from a few waves to a tile up to those of four texels, tapered at both ends
        low, high = 4.6, 0.47 * self.size
        taper = _smooth(low, 7.0, k) * (1.0 - _smooth(0.29 * self.size, high, k))
        along = np.divide(kx, k, out=np.zeros_like(k), where=k > 0)
        spread = np.where(along > 0, along**2 + 0.06, 0.05)
        amplitude = np.sqrt(spread) * np.divide(1.0, k**2, out=np.zeros_like(k), where=k > 0)
        noise = rng.normal(size=k.shape) + 1j * rng.normal(size=k.shape)
        self.heights = noise * amplitude * taper
        self.kx, self.ky, self.k = kx, ky, k
        # the slope's variance does not change in time: a real field is half of e + e*
        variance = 0.5 * float((np.abs(self.heights) ** 2 * k**2).sum())
        self.heights /= math.sqrt(variance)

    def slopes(self, time: float, tile: float) -> np.ndarray:
        """(n, n, 4) float32: slope in x, slope in y, and their squares' sum and 1; for a
        tile of ``tile`` metres at ``time`` (rows along y). Deep water waves:
        omega^2 = g k."""
        omega = np.sqrt(9.81 * 2.0 * np.pi * self.k / tile)
        e = self.heights * np.exp(-1j * np.mod(omega * time, 2.0 * np.pi))
        n2 = self.size**2
        sx = (np.fft.ifft2(1j * self.kx * e) * n2).real
        sy = (np.fft.ifft2(1j * self.ky * e) * n2).real
        out = np.ones((self.size, self.size, 4), np.float32)
        out[..., 0], out[..., 1] = sx, sy
        out[..., 2] = sx * sx + sy * sy
        return out


def _smooth(a: float, b: float, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ======================================================================== the sea around
def cell_size(
    positions: np.ndarray, triangles: np.ndarray, share: float = 0.5, most: int = 4000
) -> float:
    """The size of a surface's cells seen from above, from the sides of some of its
    triangles: the middle one, or that which ``share`` of them stay under."""
    t = np.asarray(triangles).reshape(-1, 3)
    if not len(t):
        return 1.0
    t = t[:: max(len(t) // most, 1)]
    p = np.asarray(positions, np.float64)[:, :2][t]
    edges = np.linalg.norm(p - np.roll(p, 1, axis=1), axis=2)
    edges = np.sort(edges, axis=1)[:, 1]  # the middle one: a cell's side, not a sliver's
    edges = edges[np.isfinite(edges) & (edges > 0)]
    return float(np.quantile(edges, share)) if len(edges) else 1.0


class SeaAround:
    """The sea around a free surface out to the horizon, frame after frame: rings of
    corners out from its outer edge, the edge's waves dying out into the still water
    level (the geometry of the path traced coast, :mod:`lagoonviz.render.pathtrace`)."""

    def __init__(self) -> None:
        self._triangles: np.ndarray | None = None
        self._edge: np.ndarray | None = None  # x, y of the edge the rings were made for
        self._loop: np.ndarray | None = None
        self._rings = self._distances = self._faces = None
        self._extent = 1.0
        #: the outline has no single clear edge: the flat sea, made once
        self._flat: tuple | None = None

    def __call__(self, positions, triangles, normals, level: float, bed=None):
        """(positions, triangles, normals) of the sea around the surface, its inner edge
        on the surface's outer one; a flat sea around the surface and the ``bed`` (its
        points) where that edge is no single loop (a coast, rivers); None for nothing."""
        from lagoonviz.render.pathtrace import (
            outward_rings,
            rim_loop,
            ring_distances,
            ring_triangles,
        )

        if self._flat is not None and self._flat[0] == (len(positions), level):
            return self._flat[1]
        p = np.asarray(positions, np.float64)
        if triangles is not self._triangles:
            self._triangles = triangles
            self._loop = rim_loop(p, triangles)
            self._edge = None
        loop = self._loop
        if loop is None:
            return self._flat_sea(p, triangles, level, bed)
        xy = p[loop, :2]
        if self._edge is None or not np.array_equal(self._edge, xy):
            self._edge = xy
            self._extent = max(float(np.ptp(xy, axis=0).max()), 1e-6)
            step = float(np.median(np.linalg.norm(np.roll(xy, -1, 0) - xy, axis=1)))
            self._step = step
            self._distances = ring_distances(step, REACH * self._extent, 1.3)
            self._rings = outward_rings(xy, self._distances, self._extent)
            m = len(loop)
            self._faces = ring_triangles(np.arange(m), m, len(self._distances)).astype(np.uint32)
        d = self._distances
        decay = np.exp(-d / max(3 * self._step, 0.2 * self._extent))[:, None]
        z = level + (p[loop, 2] - level)[None, :] * decay
        rings = np.concatenate([self._rings, z[..., None]], axis=2)
        grid = np.concatenate([p[loop][None], rings])
        n = _ring_normals(grid)
        n[0] = np.asarray(normals, np.float64)[loop]  # no crease along the edge
        return (
            grid.reshape(-1, 3).astype(np.float32),
            self._faces,
            n.reshape(-1, 3).astype(np.float32),
        )

    def _flat_sea(self, p: np.ndarray, triangles, level: float, bed):
        wet = p[np.unique(np.asarray(triangles))]
        points = wet if bed is None else np.concatenate([wet, np.asarray(bed, np.float64)])
        if not len(points):
            return None
        extent = max(float(np.nanmax(np.ptp(points[:, :2], axis=0))), 1e-6)
        cell = cell_size(p, triangles, share=0.99)
        q, faces = flat_sea(points, cell, level, REACH * extent)
        up = np.tile(np.array([0.0, 0.0, 1.0], np.float32), (len(q), 1))
        self._flat = ((len(p), level), (q, faces, up))
        return self._flat[1]


#: the flat sea around a footprint: at most so many squares across it
FOOTPRINT_CELLS = 384


def flat_sea(points: np.ndarray, cell: float, level: float, reach: float):
    """The sea around a domain of any outline (a coast, rivers, blocks of grids), flat at
    the still water level: squares wherever none of the domain's ``points`` lie, and a
    ring from there out to ``reach``. ``cell``: the size of the domain's large cells.
    Returns positions and triangles, facing up."""
    from scipy import ndimage

    from lagoonviz.render.pathtrace import ocean_ring

    p = np.asarray(points, np.float64)[:, :2]
    p = p[np.isfinite(p).all(axis=1)]
    low, high = p.min(axis=0), p.max(axis=0)
    size = max(float((high - low).max()) / FOOTPRINT_CELLS, 1.5 * float(cell), 1e-9)
    low = low - 3 * size
    n = np.ceil((high - low) / size).astype(int) + 3
    i, j = ((p - low) / size).astype(int).T
    covered = np.zeros(n, bool)
    covered[i, j] = True
    covered = ndimage.binary_closing(covered, iterations=1)
    covered = ndimage.binary_fill_holes(covered)
    # a square less all around, so the sea starts under the domain's edge: no gap
    open_ = ~ndimage.binary_erosion(covered, structure=np.ones((3, 3)))
    a, b = np.nonzero(open_)
    corner = np.arange((n[0] + 1) * (n[1] + 1)).reshape(n[0] + 1, n[1] + 1)
    c0, c1, c2, c3 = corner[a, b], corner[a + 1, b], corner[a + 1, b + 1], corner[a, b + 1]
    x, y = np.meshgrid(*(low[k] + size * np.arange(n[k] + 1) for k in (0, 1)), indexing="ij")
    positions = np.stack([x.ravel(), y.ravel(), np.full(x.size, float(level))], 1)
    ring, faces = ocean_ring(low, low + size * n, level, reach)
    triangles = np.concatenate(
        [np.stack([c0, c1, c2], 1), np.stack([c0, c2, c3], 1), faces.astype(int) + len(positions)]
    )
    return np.concatenate([positions, ring]).astype(np.float32), triangles.astype(np.uint32)


def _ring_normals(grid: np.ndarray) -> np.ndarray:
    """Normals (up) of a grid of rings (k, m, 3), closed along m."""
    along = np.roll(grid, -1, axis=1) - np.roll(grid, 1, axis=1)
    out = np.empty_like(grid)
    out[1:-1] = grid[2:] - grid[:-2]
    out[0], out[-1] = grid[1] - grid[0], grid[-1] - grid[-2]
    n = np.cross(out, along)
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-300)
    return np.where(n[..., 2:3] < 0, -n, n)


# ======================================================================== mirror
def mirror_matrices(world: np.ndarray, projection: np.ndarray, level: float):
    """The camera that sees what the water mirrors: ``world`` (4 x 4, camera to world)
    turned over at z = ``level``, and ``projection`` with its near plane laid into the
    water (Lengyel's oblique near plane, depth 0 to 1), so nothing under water shows.
    Its picture belongs to a point of the water where that point projects to."""
    m = np.asarray(world, np.float64).copy()
    m[2, :3] *= -1.0
    m[2, 3] = 2.0 * level - m[2, 3]
    m[:3, 1] *= -1.0  # the camera's up turned back: right-handed again
    plane = np.array([0.0, 0.0, 1.0, -level])  # what is over the water is kept
    c = m.T @ plane  # in the camera's own frame
    p = np.asarray(projection, np.float64).copy()
    corner = np.linalg.inv(p) @ np.array([_sign(c[0]), _sign(c[1]), 1.0, 1.0])
    reach = float(c @ corner)
    if abs(reach) > 1e-12:
        p[2] = c * (float(p[3] @ corner) / reach)
    return m, p


def _sign(x: float) -> float:
    return -1.0 if x < 0 else 1.0


# ======================================================================== shader
_VERTEX = """
{$ include 'pygfx.std.wgsl' $}
$$ if use_colormap is defined
    {$ include 'pygfx.colormap.wgsl' $}
$$ endif
{{ light_definitions }}
$$ if receive_shadow
    {$ include 'pygfx.light_shadow.wgsl' $}
$$ endif

struct VertexInput { @builtin(vertex_index) vertex_index : u32, };

@vertex
fn vs_main(in: VertexInput) -> Varyings {
    let index = i32(in.vertex_index);
    let face_index = index / 3;
    let sub_index = index % 3;
    let vii = load_s_indices(face_index);
    let i0 = i32(vii[sub_index]);
    let world_pos = u_wobject.world_transform * vec4<f32>(load_s_positions(i0), 1.0);
    var varyings: Varyings;
    varyings.world_pos = vec3<f32>(world_pos.xyz / world_pos.w);
    let ndc = u_stdinfo.projection_transform * u_stdinfo.cam_transform * world_pos;
    varyings.position = vec4<f32>(ndc);
    let normal_matrix = transpose(u_wobject.world_transform_inv);
    varyings.normal = vec3<f32>((normal_matrix * vec4<f32>(load_s_normals(i0), 0.0)).xyz);
    $$ if use_map
    varyings.texcoord = f32(load_s_texcoords(i0));
    $$ endif
    varyings.pick_id = u32(u_wobject.global_id);
    varyings.pick_idx = u32(face_index);
    var corners = array<vec3<f32>, 3>(
        vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    varyings.pick_coords = vec3<f32>(corners[sub_index]);
    return varyings;
}
"""

_FRAGMENT = """
fn hash2(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(0.1031, 0.1030));
    let r = q + dot(q, q.yx + 33.33);
    return fract((r.x + r.y) * r.x);
}
fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    var f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash2(i), hash2(i + vec2<f32>(1.0, 0.0)), f.x),
               mix(hash2(i + vec2<f32>(0.0, 1.0)), hash2(i + vec2<f32>(1.0, 1.0)), f.x), f.y);
}
// the look's surroundings in a world direction, blurred for rough water
fn sky(d: vec3<f32>, blur: f32) -> vec3<f32> {
    return srgb2physical(textureSampleLevel(t_sky, s_sky, vec3<f32>(-d.x, d.y, d.z), blur).rgb);
}

@fragment
fn fs_main(varyings: Varyings, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    {$ include 'pygfx.clipping_planes.wgsl' $}
    let m = u_material;
    let p = varyings.world_pos;
    let eye = u_stdinfo.cam_transform_inv[3].xyz;
    let parallel = is_orthographic();
    let away = p - eye;
    let distance = length(away);
    let v = select(normalize(-away), normalize(u_stdinfo.cam_transform_inv[2].xyz), parallel);
    // the surface's normal faces up; a wave that folds over keeps its own side
    var n0 = normalize(varyings.normal);
    let under_water = eye.z < m.level - 0.5 * m.wave_height && !parallel;
    let above = dot(n0, v) >= select(0.0, 0.15, under_water) || (n0.z > 0.0 && v.z > 0.0);

    // ripples: two layers of the tile, the second finer and turned; as fine as a pixel
    // shows them (foot: a pixel on the water), the rest of their slope is roughness
    let grazing = max(abs(dot(n0, v)), 0.12);
    let foot = select(distance * m.pixel_angle, m.pixel_size, parallel) / grazing * 0.55;
    let texels = f32(textureDimensions(t_ripples).x);
    let last = log2(texels);
    let q1 = p.xy / m.ripple_tile;
    let turn = mat2x2<f32>(0.8, -0.6, 0.6, 0.8);
    let q2 = (turn * q1) * 2.7 + vec2<f32>(0.29, 0.18);
    let level1 = clamp(log2(max(foot * texels / m.ripple_tile, 1.0)), 0.0, last);
    let level2 = clamp(log2(max(foot * 2.7 * texels / m.ripple_tile, 1.0)), 0.0, last);
    let r1 = textureSampleLevel(t_ripples, s_ripples, q1, level1);
    let r2 = textureSampleLevel(t_ripples, s_ripples, q2, level2);
    let gust = 0.65 + 0.7 * value_noise(p.xy / m.ripple_tile * vec2<f32>(0.51, 0.37));
    let strength = m.ripple_slope * gust;
    let slope = strength * (r1.xy + 0.42 * (transpose(turn) * r2.xy));
    let lost = strength * strength * (max(r1.z - dot(r1.xy, r1.xy), 0.0)
        + 0.176 * max(r2.z - dot(r2.xy, r2.xy), 0.0));
    let rough = clamp(sqrt(lost) / 0.2, 0.0, 1.0);

    let side = select(-1.0, 1.0, n0.z >= 0.0);
    var n = normalize(n0 + side * vec3<f32>(-slope, 0.0) * abs(n0.z));
    if (!above) { n = -n; }
    var nv = dot(n, v);
    if (nv < 0.02) { n = normalize(n + v * (0.03 - nv)); nv = max(dot(n, v), 0.02); }

    // a metre on the water, as a share of the view's height
    let per_metre = 1.0 / select(distance * m.pixel_angle, m.pixel_size, parallel)
        / u_stdinfo.physical_size.y;

    // the sun, and what stands in its light
    let sun = normalize(m.sun_direction.xyz);
    var lit = 1.0;
    $$ if receive_shadow and num_dir_lights > 0
    for (var i = 0; i < {{num_dir_lights}}; i++) {
        let light = u_directional_lights[i];
        if (light.cast_shadow != 0) {
            let coords = light.light_view_proj_matrix * vec4<f32>(p, 1.0);
            let bias = light.shadow_bias;
            lit *= get_shadow(u_shadow_map_dir_light, u_shadow_sampler, i, coords, bias);
        }
    }
    $$ endif

    // what is mirrored: the sky, and over it bodies and land
    var r = reflect(-v, n);
    if (r.z < 0.02) { r.z = 0.02 + (0.02 - r.z) * 0.3; }
    r = normalize(r + vec3<f32>(0.0, 0.0, 0.14 * rough));
    var mirrored = sky(r, 1.0 + 3.0 * rough);
    if (m.has_mirror > 0.5) {
        let at = m.mirror * vec4<f32>(p.xy, m.level, 1.0);
        let uv = at.xy / at.w * vec2<f32>(0.5, -0.5) + 0.5;
        // the ripples throw the picture about by as much as what stands there is high
        let tilt = (n.xy - n0.xy * 0.4) * min(2.0 * m.mirror_height * per_metre, 0.25);
        // the camera's own right and up on the water
        let right = u_stdinfo.cam_transform_inv[0].xy;
        let ahead = -normalize(v.xy + vec2<f32>(1e-6, 0.0));
        let shift = vec2<f32>(dot(tilt, right), 1.8 * dot(tilt, ahead));
        let spread = 0.004 + 0.02 * rough;
        var seen = vec4<f32>(0.0);
        for (var k = -2; k <= 2; k++) {
            let a = uv + shift + vec2<f32>(0.0, f32(k) * spread);  // (clamped by the sampler)
            seen += 0.2 * textureSampleLevel(t_mirror, s_mirror, a, 0.0);
        }
        mirrored = mirrored * (1.0 - seen.a) + seen.rgb;
    }

    // the water's own colour: dark and blue, green where the crests let light through
    let crest = clamp(0.5 + (p.z - m.level) / m.wave_height, 0.0, 1.3);
    let flat_v = normalize(vec2<f32>(-v.x, -v.y) + vec2<f32>(1e-6, 0.0));
    let flat_s = normalize(sun.xy + vec2<f32>(1e-6, 0.0));
    let behind = pow(max(dot(flat_v, flat_s), 0.0), 2.0) * (1.0 - abs(v.z));
    let light = 0.35 + 0.65 * lit;
    var body = m.deep.rgb * (0.50 + 0.35 * lit)
        + m.scatter.rgb * ((0.04 + 0.50 * crest * crest) * (0.40 + 0.60 * behind) * light + 0.03);

    $$ if use_map
    // coloured by a variable: its colours, lit as a matt surface under a thin gloss
    $$ if use_colormap is defined
    let shown = sample_colormap(varyings.texcoord);
    $$ else
    let shown = u_material.color;
    $$ endif
    let matt = 0.52 + 0.50 * max(dot(n, sun), 0.0) * lit;
    body = srgb2physical(shown.rgb) * matt;
    $$ endif

    // what lies under it, seen through it
    if (m.has_below > 0.5 && above) {
        let size = vec2<f32>(textureDimensions(t_below));  // the picture's: the view's
        let screen = varyings.position.xy / size;
        let straight = textureLoad(t_below, vec2<i32>(screen * size), 0);
        let depth0 = max(p.z - m.level - straight.a, 0.0);
        // light bends at the surface: the picture under water shifts with the ripples
        let bend = (n.xy - n0.xy) * 0.25 * min(depth0, 1.0 / m.absorb.a) * per_metre;
        let bent = clamp(screen + vec2<f32>(bend.x, -bend.y), vec2<f32>(0.0), vec2<f32>(0.999));
        var under = textureLoad(t_below, vec2<i32>(bent * size), 0);
        // not past the edge of what is there, nor onto what stands over the water
        if (p.z - m.level - under.a < 0.0 || under.a < -2.9e4 || straight.a < -2.9e4) {
            under = straight;
        }
        let down = max(p.z - m.level - under.a, 0.0);
        let inside = refract(-v, n, 0.752);
        let path = down / max(-inside.z, 0.35);
        var clear = exp(-m.absorb.rgb * (path + 0.6 * down));
        $$ if use_map
        clear = vec3<f32>(0.0);
        $$ endif
        clear = mix(vec3<f32>(1.0), clear, u_material.opacity);
        if (under.a < -2.9e4) { clear = vec3<f32>(0.0); }
        body = body * (1.0 - clear) + under.rgb * clear;
    }

    let fresnel = (0.02 + 0.98 * pow(1.0 - nv, 5.0)) * (1.0 - 0.35 * rough);
    var color = vec3<f32>(0.0);
    if (above) {
        color = body * (1.0 - fresnel) + mirrored * fresnel;
        // the sun's glitter (GGX), broader where the ripples are finer than a pixel
        let h = normalize(v + sun);
        let nh = max(dot(n, h), 0.0);
        let alpha = 0.055 + 0.20 * rough;
        let a2 = alpha * alpha;
        let dn = nh * nh * (a2 - 1.0) + 1.0;
        let facing = 0.02 + 0.98 * pow(1.0 - max(dot(v, h), 0.0), 5.0);
        let glint = a2 / (PI * dn * dn) * facing * 0.25 / max(nv, 0.08)
            * max(dot(n, sun), 0.0) / max(sun.z, 0.1);
        var shine = lit * min(glint * 1.5, 5.0) * (1.0 - 0.45 * rough);
        $$ if use_map
        shine *= 0.3;  // its colours stay readable
        $$ endif
        color += m.sun_color.rgb * shine;
        // bright light runs into white softly
        let soft = 1.0 - exp(-(color - 0.55) / 0.45) * 0.45;
        color = select(color, soft, color > vec3<f32>(0.55));
        // haze: far off the sea takes the colour of the sky over the horizon
        if (!parallel) {
            let haze = 1.0 - exp(-distance / m.haze);
            color = mix(color, sky(normalize(vec3<f32>(-v.xy, 0.015)), 3.0) * 0.94, haze);
        }
    } else {
        // from under water: the sky through Snell's window, the deep around it
        let out = refract(-v, n, 1.33);
        let passes = 1.0 - 1.77 * (1.0 - nv * nv);
        color = m.scatter.rgb * 0.8 + m.deep.rgb;
        if (passes > 0.0) { color = mix(color, sky(out, 1.0), 0.85 * (1.0 - fresnel)); }
    }

    var out_: FragmentOutput;
    out_.color = vec4<f32>(color, 1.0);
    $$ if write_pick
    out_.pick = (
        pick_pack(varyings.pick_id, 20) +
        pick_pack(varyings.pick_idx, 26) +
        pick_pack(u32(varyings.pick_coords.x * 511.0), 9) +
        pick_pack(u32(varyings.pick_coords.y * 511.0), 9)
    );
    $$ endif
    return out_;
}
"""

#: a picture taken for the water: the colours, and in alpha how much of the pixel is
#: covered (the mirror) or the height of what is seen over the still water (below)
_CAPTURE = """
    @fragment
    fn fs_main(varyings: Varyings) -> @location(0) vec4<f32> {
        let at = vec2i(varyings.position.xy);
        let color = textureLoad(colorTex, at, 0);
        if (u_effect.heights < 0.5) { return color; }
        let d = textureLoad(depthTex, at, 0);
        if (color.a <= 0.0 || d >= 1.0) { return vec4<f32>(0.0, 0.0, 0.0, -3.0e4); }
        let c = varyings.texCoord;
        let ndc = vec4<f32>(c.x * 2.0 - 1.0, 1.0 - c.y * 2.0, d, 1.0);
        let z = dot(u_effect.row_z, ndc) / dot(u_effect.row_w, ndc);
        return vec4<f32>(color.rgb, z);
    }
"""


@lru_cache(maxsize=1)
def water_classes():
    """(WaterMaterial, CapturePass), made and registered with pygfx on the first use."""
    import pygfx as gfx
    from pygfx.renderers.wgpu import (
        Binding,
        EffectPass,
        GfxSampler,
        GfxTextureView,
        register_wgpu_render_function,
    )
    from pygfx.renderers.wgpu.shaders.meshshader import MeshShader

    class WaterMaterial(gfx.MeshBasicMaterial):
        """The sea: the sky, the ripples and the two pictures as textures, the rest as
        uniforms (:meth:`set`)."""

        uniform_type = dict(
            gfx.MeshBasicMaterial.uniform_type,
            mirror="4x4xf4",
            deep="4xf4",
            scatter="4xf4",
            absorb="4xf4",
            sun_direction="4xf4",
            sun_color="4xf4",
            level="f4",
            wave_height="f4",
            ripple_tile="f4",
            ripple_slope="f4",
            haze="f4",
            mirror_height="f4",
            pixel_angle="f4",
            pixel_size="f4",
            has_mirror="f4",
            has_below="f4",
        )

        def __init__(self, sky, ripples, mirror, below, **kwargs):
            super().__init__(side="both", **kwargs)
            self._store.sky = sky
            self._store.ripples = ripples
            self._store.mirror_picture = mirror
            self._store.below_picture = below

        @property
        def surroundings(self):
            """The cube map the water mirrors (``env_map`` of a physical material)."""
            return self._store.sky

        @surroundings.setter
        def surroundings(self, value) -> None:
            self._store.sky = value

        def pictures(self, mirror, below) -> None:
            """The textures of the mirror image and of what lies under water."""
            if self._store.mirror_picture is not mirror:
                self._store.mirror_picture = mirror
            if self._store.below_picture is not below:
                self._store.below_picture = below

        def set(self, **values) -> None:
            data = self.uniform_buffer.data
            for name, value in values.items():
                data[name] = value
            self.uniform_buffer.update_full()

    @register_wgpu_render_function(gfx.Mesh, WaterMaterial)
    class WaterShader(MeshShader):
        def get_bindings(self, wobject, shared, scene):
            result = super().get_bindings(wobject, shared, scene)
            store = wobject.material._store
            bindings = []
            for name, texture, view, wrap in (
                ("sky", store.sky, "cube", "clamp-to-edge"),
                ("ripples", store.ripples, "2d", "repeat"),
                ("mirror", store.mirror_picture, "2d", "clamp-to-edge"),
                ("below", store.below_picture, "2d", "clamp-to-edge"),
            ):
                texture = getattr(texture, "texture", texture)  # a TextureMap's own
                bindings.append(
                    Binding(
                        f"s_{name}", "sampler/filtering", GfxSampler("linear", wrap), "FRAGMENT"
                    )
                )
                bindings.append(
                    Binding(
                        f"t_{name}",
                        "texture/auto",
                        GfxTextureView(texture, view_dim=view),
                        "FRAGMENT",
                    )
                )
            bindings = dict(enumerate(bindings))
            self.define_bindings(2, bindings)
            result[2] = bindings
            return result

        def get_code(self):
            return _VERTEX + _FRAGMENT

    class CapturePass(EffectPass):
        """Puts a picture of the scene into a texture of the water's."""

        USES_DEPTH = True
        uniform_type = dict(EffectPass.uniform_type, row_z="4xf4", row_w="4xf4", heights="f4")
        wgsl = _CAPTURE

        def __init__(self):
            super().__init__()
            self.view = None

        def render(self, command_encoder, color_tex, depth_tex, target_tex):
            # into the water's own texture (half floats), not the renderer's
            super().render(command_encoder, color_tex, depth_tex, self.view)

    return WaterMaterial, CapturePass


@lru_cache(maxsize=1)
def available() -> bool:
    """This pygfx has what the water needs (else the Sea look draws smooth water, as the
    other cinematic looks do)."""
    try:
        water_classes()
        return True
    except (ImportError, AttributeError, TypeError):
        return False


def is_water_material(material) -> bool:
    return available() and isinstance(material, water_classes()[0])


class _Picture:
    """A picture of the scene for the water: a renderer without a window, and the
    texture (half floats) its colours and heights go to."""

    def __init__(self, size: tuple[int, int]) -> None:
        import pygfx as gfx
        import wgpu
        from pygfx.renderers.wgpu import GfxTextureView
        from pygfx.renderers.wgpu.engine.update import ensure_wgpu_object

        self.size = size
        usage = wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING
        # the renderer writes its result here too; the water does not use it
        target = gfx.Texture(dim=2, size=(*size, 1), format="rgba8unorm", usage=usage)
        self.texture = gfx.Texture(
            dim=2, size=(*size, 1), format="rgba16float", colorspace="physical", usage=usage
        )
        self.renderer = gfx.WgpuRenderer(
            target, pixel_ratio=1, ppaa="none", pixel_filter="nearest", enable_events=False
        )
        self.effect = water_classes()[1]()
        self.effect.view = ensure_wgpu_object(GfxTextureView(self.texture))
        self.renderer.effect_passes = (self.effect,)

    def take(self, scene, camera, level: float | None = None) -> None:
        """The scene from ``camera``; ``level``: with the heights over it in alpha."""
        data = self.effect._uniform_data
        data["heights"] = 0.0 if level is None else 1.0
        if level is not None:
            back = np.asarray(camera.world.matrix, np.float64) @ np.linalg.inv(
                np.asarray(camera.projection_matrix, np.float64)
            )
            data["row_z"] = back[2] - level * back[3]
            data["row_w"] = back[3]
        self.renderer.render(scene, camera)


class WaterView:
    """What the water of a scene shares: the ripples' texture, the two pictures and the
    settings of the frame. The scene renderer keeps one and calls :meth:`prepare`
    before every draw."""

    def __init__(self) -> None:
        import pygfx as gfx

        self.ripples = Ripples()
        self.texture = gfx.Texture(
            np.zeros((RIPPLE_TEXELS, RIPPLE_TEXELS, 4), np.float16),
            dim=2,
            colorspace="physical",
            generate_mipmaps=True,
        )
        empty = np.zeros((1, 1, 4), np.float16)
        self.no_picture = gfx.Texture(empty, dim=2, colorspace="physical")
        self.below: _Picture | None = None
        self.mirror: _Picture | None = None
        self._mirror_camera = _mirror_camera()
        self._made: tuple | None = None

    def material(self, sky, **kwargs):
        return water_classes()[0](sky, self.texture, self.no_picture, self.no_picture, **kwargs)

    def set_ripples(self, time: float, tile: float) -> None:
        """The ripples at ``time`` on a tile of ``tile`` metres."""
        key = (round(float(time), 6), float(tile))
        if key == self._made:
            return
        self._made = key
        self.texture.data[...] = self.ripples.slopes(time, tile)
        self.texture.update_full()

    @staticmethod
    def _picture(kept: _Picture | None, size: tuple[int, int]) -> _Picture:
        return kept if kept is not None and kept.size == size else _Picture(size)

    def prepare(self, renderer, camera, scene, level: float, mirrors: bool, shows: bool) -> dict:
        """Take the pictures the water needs for the next draw of ``scene`` (its water,
        lines and background hidden by the caller). ``mirrors``: something stands over
        the water; ``shows``: something lies under it. Returns the water's uniforms."""
        width, height = (max(int(v), 1) for v in renderer.physical_size)
        camera.set_view_size(*renderer.logical_size)
        projection = np.asarray(camera.projection_matrix, np.float64)
        parallel = projection[3, 2] == 0.0
        values: dict = {
            "has_below": 0.0,
            "has_mirror": 0.0,
            "pixel_angle": 2.0 / (abs(projection[1, 1]) * height),
            "pixel_size": 2.0 / (abs(projection[1, 1]) * height),
        }
        if shows:
            self.below = self._picture(self.below, (width, height))
            self.below.take(scene, camera, level)
            values["has_below"] = 1.0
        eye = float(camera.world.position[2])
        if mirrors and not parallel and eye > level:
            size = (max(width // 2, 1), max(height // 2, 1))
            self.mirror = self._picture(self.mirror, size)
            world, oblique = mirror_matrices(camera.world.matrix, projection, level)
            self._mirror_camera.place(world, oblique)
            self.mirror.take(scene, self._mirror_camera)
            values["has_mirror"] = 1.0
            values["mirror"] = (oblique @ np.linalg.inv(world)).T
        return values

    @property
    def pictures(self) -> tuple:
        return (
            self.mirror.texture if self.mirror is not None else self.no_picture,
            self.below.texture if self.below is not None else self.no_picture,
        )


def _mirror_camera():
    import pygfx as gfx

    class MirrorCamera(gfx.Camera):
        """A camera with a projection given to it."""

        def __init__(self) -> None:
            self._projection = np.eye(4)
            super().__init__()

        def place(self, world: np.ndarray, projection: np.ndarray) -> None:
            self.local.matrix = world
            self._projection = np.array(projection)
            self.flag_update()

        def _update_projection_matrix(self) -> np.ndarray:
            matrix = self._projection.copy()
            matrix.flags.writeable = False
            return matrix

    return MirrorCamera()


def water_colours(color: str) -> tuple[np.ndarray, np.ndarray]:
    """(deep, scatter) physical colours of water of the look's colour ``color``."""
    from lagoonviz.render.cinematic import _rgb, physical

    light = np.asarray(physical((*_rgb(color), 1.0))[:3])
    return light * DEEP_SHADE, light
