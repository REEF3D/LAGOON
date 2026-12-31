# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The pictures of the shapes and structures in the gallery of *Build a solid*:

    python tools/solid_pictures.py        # writes src/lagoonviz/gui/resources/solids/*.png

Each is the shape as LAGOON adds it, in a domain of 20 x 10 x 8 m with 4 m of water, seen from
above and before, on a transparent ground. Run it again when a shape is new or looks different.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "lagoon-format" / "src")]
OUT = ROOT / "src" / "lagoonviz" / "gui" / "resources" / "solids"
#: size of a picture [pixels] (twice what is shown), and how much finer it is drawn
SIZE, FINER = (240, 170), 3
COLOUR, EDGE = np.array([128, 160, 192.0]), np.array([52, 74, 98.0])
DOMAIN, WATER = (0.0, 20.0, 0.0, 10.0, 0.0, 8.0), 4.0
#: what shows a shape better than its usual values
BETTER = {
    "box": {"z2": 2.5},
    "wedge_x": {"z1": 0.0, "z2": 3.0},
    "wedge_y": {"z1": 0.0, "z2": 3.0},
    "cylinder": {"z2": 5.0},
    "cone": {"z2": 4.0, "r1": 1.8},
    "pipe": {"r1": 0.4, "r2": 0.4, "z1": 0.0, "z2": 4.0},
    "outline": {
        "points": [[0, 0], [6, 0], [8, 3], [5, 3], [5, 6], [2, 7], [0, 5]],
        "z1": 0.0,
        "z2": 2.0,
    },
    "profile": {
        "profile": [[-2, 0], [2, 0], [0.5, 1.6], [-0.5, 1.6]],
        "line": [[0, 0], [5, 0], [9, 4], [9, 9]],
    },
    "tetrapods": {"rows": 1, "units": 2},
}


def picture(corners: np.ndarray) -> Image.Image:
    """Triangles as a shaded picture with their sharp edges, by a depth buffer."""
    a, b = np.radians(-58.0), np.radians(28.0)  # round z, then up
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    ahead = np.array([-np.cos(a) * np.cos(b), -np.sin(a) * np.cos(b), -np.sin(b)])
    up = np.cross(right, ahead)
    seen = corners @ np.stack([right, up, ahead], 1)
    w, h = SIZE[0] * FINER, SIZE[1] * FINER
    low, high = seen.reshape(-1, 3).min(0), seen.reshape(-1, 3).max(0)
    scale = 0.9 * min(w / (high[0] - low[0]), h / (high[1] - low[1]))
    middle = 0.5 * (low + high)
    xy = np.stack(
        [
            0.5 * w + (seen[..., 0] - middle[0]) * scale,
            0.5 * h - (seen[..., 1] - middle[1]) * scale,
        ],
        -1,
    )
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-30)[:, None]
    light = np.array([0.35, -0.55, 0.76])
    shade = 0.52 + 0.55 * np.clip(normal @ (light / np.linalg.norm(light)), 0, 1)
    depth = np.full((h, w), np.inf)
    face = np.full((h, w), -1)
    for n, (p, z) in enumerate(zip(xy, seen[..., 2], strict=True)):
        if normal[n] @ ahead > 0:
            continue
        x0, y0 = np.maximum(np.floor(p.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int) + 1, (w, h))
        d = (p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * (p[1, 1] - p[0, 1])
        if x1 <= x0 or y1 <= y0 or abs(d) < 1e-12:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        u = ((gx - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * (gy - p[0, 1])) / d
        v = ((p[1, 0] - p[0, 0]) * (gy - p[0, 1]) - (gx - p[0, 0]) * (p[1, 1] - p[0, 1])) / d
        at = z[0] + u * (z[1] - z[0]) + v * (z[2] - z[0])
        part = depth[y0:y1, x0:x1]
        near = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (at < part)
        part[near] = at[near]
        face[y0:y1, x0:x1][near] = n
    there = face >= 0
    image = np.zeros((h, w, 4))
    image[there, :3] = COLOUR * shade[face[there], None]
    image[there, 3] = 255
    # edges: where the depth jumps or the face turns
    size = high[2] - low[2]
    n = np.zeros((h, w, 3))
    n[there] = normal[face[there]]
    line = np.zeros((h, w), bool)
    for axis in (0, 1):
        for step in (1, -1):
            other = np.roll(face, step, axis) >= 0
            turned = (n * np.roll(n, step, axis)).sum(-1) < 0.88
            with np.errstate(invalid="ignore"):
                jump = np.abs(depth - np.roll(depth, step, axis)) > 0.06 * size
            line |= there & (~other | turned | jump)
    image[line, :3] = EDGE
    # down to size, the colour weighed by what covers a pixel
    small = image.reshape(SIZE[1], FINER, SIZE[0], FINER, 4)
    cover = small[..., 3:].sum((1, 3))
    colour = (small[..., :3] * small[..., 3:]).sum((1, 3)) / np.maximum(cover, 1e-9)
    out = np.concatenate([colour, cover / FINER**2], -1)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGBA")


def main() -> int:
    from lagoonviz.core import solid_builder as sb

    OUT.mkdir(parents=True, exist_ok=True)
    for shape in (*sb.SHAPES, *sb.TEMPLATES):
        if shape.word == "stl":
            continue
        part = sb.default_part(shape.word, DOMAIN, water=WATER)
        better = {k: v for k, v in BETTER.get(shape.word, {}).items() if k in part.values}
        if better:
            part = part.changed(values=better)
        corners = sb.Recipe([part]).build().corners
        picture(corners).quantize(128).save(OUT / f"{shape.word}.png", optimize=True)
        print(shape.word, len(corners))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
