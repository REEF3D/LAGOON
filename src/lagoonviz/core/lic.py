# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Line integral convolution (LIC): the flow as a texture of streaks.

Noise smeared along the flow (Cabral & Leedom 1993): every pixel of a texture is
the mean of the noise along the streamline through it, a few dozen pixels up and
down stream, so the streaks follow the flow everywhere at once - its eddies,
separation, rip currents - where arrows sample it and streamlines pick a few lines.

It is made in a plane: the x-y plane for a surface over it (the free surface, the
bed: a height field, the horizontal flow), the plane of a slice (its two axes, the
flow in it). The surface's points and the flow are put on a grid of pixels
(:func:`rasterize`, the triangles filled, outside them transparent), the streaks
traced through it (:func:`lic`), and :func:`overlay` makes the texture laid over
the item: darker and lighter streaks over its own colours.

"Flowing" streaks (``phase``): the noise is weighted by a ripple along the
streamline that moves downstream as the phase goes round (Cabral & Leedom's
animated LIC); a film then shows which way the water goes, which still streaks
do not. NumPy and SciPy only."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

#: pixels along the longer side of a texture
RESOLUTION = 800
#: how far the streaks reach up and down stream, in pixels (by default)
LENGTH = 24


@dataclass
class LicTexture:
    """A texture laid over an item: its mesh (positions as shown, triangles), the
    texture coordinates of its points, the RGBA image (rows from the bottom: v = 0)."""

    item_id: str
    positions: np.ndarray  # (n, 3) float32
    triangles: np.ndarray  # (m, 3) uint32
    texcoords: np.ndarray  # (n, 2) float32
    image: np.ndarray  # (h, w, 4) uint8
    visible: bool = True


def grid_size(extent_a: float, extent_b: float, resolution: int = RESOLUTION) -> tuple[int, int]:
    """(width, height) in pixels of a texture over a plane of these extents."""
    extent_a, extent_b = max(float(extent_a), 1e-12), max(float(extent_b), 1e-12)
    if extent_a >= extent_b:
        width = int(resolution)
        height = int(round(resolution * extent_b / extent_a))
    else:
        height = int(resolution)
        width = int(round(resolution * extent_a / extent_b))
    return max(width, 8), max(height, 8)


def rasterize(
    a: np.ndarray,
    b: np.ndarray,
    triangles: np.ndarray,
    values: np.ndarray,
    bounds: tuple[float, float, float, float],
    size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Values at the points (a, b) of triangles, linear over each, on a grid of
    pixels over ``bounds`` (a0, a1, b0, b1) of ``size`` (width, height): the grid's
    values (height, width, components) and where a triangle covers it (mask)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    values = np.asarray(values, float)
    values = values.reshape(len(values), -1)
    width, height = size
    a0, a1, b0, b1 = bounds
    # pixel coordinates of the points: pixel centres at integers
    x = (a - a0) / max(a1 - a0, 1e-300) * width - 0.5
    y = (b - b0) / max(b1 - b0, 1e-300) * height - 0.5
    t = np.asarray(triangles, np.int64).reshape(-1, 3)
    xs, ys = x[t], y[t]
    area = (xs[:, 1] - xs[:, 0]) * (ys[:, 2] - ys[:, 0]) - (xs[:, 2] - xs[:, 0]) * (
        ys[:, 1] - ys[:, 0]
    )
    keep = np.abs(area) > 1e-12
    keep &= np.isfinite(xs).all(axis=1) & np.isfinite(ys).all(axis=1)
    t, xs, ys, area = t[keep], xs[keep], ys[keep], area[keep]
    grid = np.zeros((height, width, values.shape[1]))
    mask = np.zeros((height, width), bool)
    if not len(t):
        return grid, mask
    low_x = np.clip(np.ceil(xs.min(axis=1)), 0, width - 1).astype(np.int64)
    high_x = np.clip(np.floor(xs.max(axis=1)), 0, width - 1).astype(np.int64)
    low_y = np.clip(np.ceil(ys.min(axis=1)), 0, height - 1).astype(np.int64)
    high_y = np.clip(np.floor(ys.max(axis=1)), 0, height - 1).astype(np.int64)
    span = np.maximum(high_x - low_x, high_y - low_y) + 1
    # (a triangle smaller than a pixel holding no pixel centre: none to fill)
    inside_grid = (high_x >= low_x) & (high_y >= low_y)
    inside_grid &= (xs.max(axis=1) >= 0) & (xs.min(axis=1) <= width - 1)
    inside_grid &= (ys.max(axis=1) >= 0) & (ys.min(axis=1) <= height - 1)
    # triangles grouped by how many pixels they span: a stencil of that size each
    for k in np.unique(span[inside_grid]):
        chosen = np.flatnonzero(inside_grid & (span == k))
        for start in range(0, len(chosen), max(1, 2_000_000 // int(k * k))):
            part = chosen[start : start + max(1, 2_000_000 // int(k * k))]
            off_x, off_y = np.meshgrid(np.arange(k), np.arange(k), indexing="xy")
            px = low_x[part, None] + off_x.ravel()[None, :]
            py = low_y[part, None] + off_y.ravel()[None, :]
            tx, ty = xs[part], ys[part]
            d = area[part][:, None]
            # barycentric weights of the pixel centres
            w1 = (
                (px - tx[:, [0]]) * (ty[:, [2]] - ty[:, [0]])
                - (tx[:, [2]] - tx[:, [0]]) * (py - ty[:, [0]])
            ) / d
            w2 = (
                (tx[:, [1]] - tx[:, [0]]) * (py - ty[:, [0]])
                - (px - tx[:, [0]]) * (ty[:, [1]] - ty[:, [0]])
            ) / d
            w0 = 1.0 - w1 - w2
            eps = -1e-9
            hit = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
            hit &= (px <= high_x[part, None]) & (py <= high_y[part, None])
            rows, cols = np.nonzero(hit)
            if not len(rows):
                continue
            corner = t[part][rows]  # (h, 3) point numbers
            weights = np.stack([w0[rows, cols], w1[rows, cols], w2[rows, cols]], axis=1)
            sample = np.einsum("hk,hkc->hc", weights, values[corner])
            gy, gx = py[rows, cols], px[rows, cols]
            grid[gy, gx] = sample
            mask[gy, gx] = True
    return grid, mask


def lic(
    flow: np.ndarray,
    mask: np.ndarray,
    length: int = LENGTH,
    phase: float | None = None,
    seed: int = 7,
) -> np.ndarray:
    """The streak texture (height, width) in [0, 1] of a flow on a grid (height,
    width, 2: along the width and the height, in pixels), where ``mask``: the noise
    averaged along the streamline through each pixel, ``length`` pixels up and down
    stream. ``phase`` (radians): flowing streaks, a ripple moving downstream as it
    goes round; None: still ones. Outside the mask: 0.5."""
    height, width = mask.shape
    rng = np.random.default_rng(seed)
    noise = rng.random((height, width))
    u = np.where(mask, flow[..., 0], 0.0)
    v = np.where(mask, flow[..., 1], 0.0)
    speed = np.hypot(u, v)
    moving = speed > 1e-9 * max(float(speed.max(initial=0.0)), 1e-300)
    u = np.where(moving, u / np.where(moving, speed, 1.0), 0.0)
    v = np.where(moving, v / np.where(moving, speed, 1.0), 0.0)
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return np.full((height, width), 0.5)
    # the direction, the noise and the mask side by side: one look-up a step
    field = np.stack([u, v, noise, mask], axis=-1).reshape(-1, 4).astype(np.float32)
    steps = max(int(length), 1)

    def sample(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Bilinear values of the field at (x, y) pixels: (n, 4) float32 (the grid is
        8 pixels a side at least, so the next row and column are there)."""
        x = np.clip(x, 0.0, width - 1.001)
        y = np.clip(y, 0.0, height - 1.001)
        x0 = x.astype(np.int32)
        y0 = y.astype(np.int32)
        fx = (x - x0).astype(np.float32)[:, None]
        fy = (y - y0).astype(np.float32)[:, None]
        at = y0 * width + x0
        bottom = field[at]
        bottom += fx * (field[at + 1] - bottom)
        top = field[at + width]
        top += fx * (field[at + width + 1] - top)
        bottom += fy * (top - bottom)
        return bottom

    def kernel(s: float) -> float:
        """The weight at s pixels along (negative: upstream): a Hann window, times a
        ripple moving downstream for flowing streaks."""
        window = 0.5 * (1.0 + math.cos(math.pi * s / (steps + 1)))
        if phase is None:
            return window
        return window * 0.5 * (1.0 + math.cos(2.0 * math.pi * s / steps * 2.0 - phase))

    start = field.reshape(height, width, 4)[rows, cols]
    total = start[:, 2] * kernel(0.0)
    weight = np.full(len(rows), kernel(0.0))
    for sign in (1.0, -1.0):
        x, y = cols.astype(float), rows.astype(float)
        here = start
        alive = np.ones(len(rows), bool)
        for n in range(1, steps + 1):
            # a pixel along the flow, then the noise and the next direction there
            x = x + sign * here[:, 0]
            y = y + sign * here[:, 1]
            alive &= (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
            here = sample(x, y)
            alive &= here[:, 3] > 0.5  # still over the item
            if not alive.any():
                break
            w = kernel(sign * n)
            total += np.where(alive, here[:, 2] * w, 0.0)
            weight += np.where(alive, w, 0.0)
    value = total / np.maximum(weight, 1e-12)
    # contrast: the mean of many samples is grey; spread to use the range
    mean, spread = float(value.mean()), float(value.std()) or 1.0
    value = np.clip(0.5 + (value - mean) / spread * 0.18, 0.0, 1.0)
    image = np.full((height, width), 0.5)
    image[rows, cols] = value
    return image


def overlay(streaks: np.ndarray, mask: np.ndarray, strength: float = 0.7) -> np.ndarray:
    """An RGBA image (height, width, 4) uint8 laid over an item: black where the
    streaks are dark, white where they are light (less), as strong as ``strength``;
    transparent outside the mask. Rows as given (the first: v = 0)."""
    s = float(min(max(strength, 0.0), 1.0))
    dark = np.clip((0.5 - streaks) * 2.0, 0.0, 1.0)
    light = np.clip((streaks - 0.5) * 2.0, 0.0, 1.0)
    alpha = np.where(dark > 0, dark, 0.6 * light) * s * mask
    colour = np.where(dark > 0, 0.0, 1.0)
    image = np.empty((*streaks.shape, 4), np.uint8)
    image[..., 0] = image[..., 1] = image[..., 2] = np.round(colour * 255)
    image[..., 3] = np.round(np.clip(alpha, 0.0, 1.0) * 255)
    return image


def plane_axes(kind: str, normal: str | None = None) -> tuple[int, int] | None:
    """The two axes of the plane a texture is made in: x-y for surfaces over the bed,
    the other two for a slice square to ``normal``; None when it has none."""
    if kind in ("free_surface", "bathymetry", "amr"):
        return 0, 1
    if kind == "slice":
        return {"x": (1, 2), "y": (0, 2), "z": (0, 1)}.get(str(normal))
    return None


def make(
    item_id: str,
    positions: np.ndarray,
    triangles: np.ndarray,
    flow: np.ndarray,
    axes: tuple[int, int],
    *,
    length: int = LENGTH,
    strength: float = 0.7,
    phase: float | None = None,
    resolution: int = RESOLUTION,
    lift: np.ndarray | None = None,
    visible: bool = True,
) -> LicTexture | None:
    """The streak texture over an item as shown: its points and triangles, the flow
    at its points (shown: vertical parts exaggerated as the surface), the plane's
    axes. ``lift``: (n, 3) offsets of the texture's mesh off the item (towards the
    viewer). None without a flow."""
    p = np.asarray(positions, float)
    flow = np.asarray(flow, float)
    t = np.asarray(triangles, np.int64).reshape(-1, 3)
    t = t[~((t[:, 0] == t[:, 1]) & (t[:, 1] == t[:, 2]))]  # hidden: one point
    if not len(t) or flow.shape != p.shape:
        return None
    i, j = axes
    used = np.unique(t)
    a, b = p[:, i], p[:, j]
    a0, a1 = float(np.nanmin(a[used])), float(np.nanmax(a[used]))
    b0, b1 = float(np.nanmin(b[used])), float(np.nanmax(b[used]))
    if not (a1 > a0 and b1 > b0):
        return None
    size = grid_size(a1 - a0, b1 - b0, resolution)
    values = np.nan_to_num(flow[:, [i, j]])
    grid, mask = rasterize(a, b, t, values, (a0, a1, b0, b1), size)
    if not mask.any():
        return None
    # the flow in pixels: the axes' scales differ when the plane is not square
    scale_a = size[0] / (a1 - a0)
    scale_b = size[1] / (b1 - b0)
    pixels = np.stack([grid[..., 0] * scale_a, grid[..., 1] * scale_b], axis=-1)
    streaks = lic(pixels, mask, length, phase)
    image = overlay(streaks, mask, strength)
    texcoords = np.column_stack([(a - a0) / (a1 - a0), (b - b0) / (b1 - b0)]).astype(np.float32)
    shown = p + (lift if lift is not None else 0.0)
    return LicTexture(
        item_id,
        np.ascontiguousarray(shown, np.float32),
        np.ascontiguousarray(t, np.uint32),
        np.nan_to_num(texcoords),
        image,
        visible,
    )
