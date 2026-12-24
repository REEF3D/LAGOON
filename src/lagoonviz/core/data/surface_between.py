# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A level set around a free surface that is written as triangles (CFD's ``P 180``).

Such a surface has other triangles at every output, and no volume to cut a picture between
two of them from. :func:`level_set` makes one: the distance to the surface, positive in the
water, and the velocity of the surface next to it, on the grid lines of the run's volume
(or, without one, on some as fine as its triangles). What follows is as for a volume
(:mod:`lagoonviz.core.data.volume_between`).
"""

from __future__ import annotations

import numpy as np

from lagoonviz.core.data.mesh import SurfaceMesh, vertex_normals

#: cells around the surface with the distance to its triangles; beyond, counted in cells
BAND = 3
#: nodes a grid made for a surface has at most
NODES = 12_000_000


def grid_lines(meshes: list[SurfaceMesh], known=None) -> tuple[np.ndarray, ...] | None:
    """Grid lines (x, y, z) for surfaces: the run's own (``known``) as far up and down as
    these need, else even ones as fine as the grid they were cut on."""
    meshes = [m for m in meshes if m.n_points]
    if not meshes:
        return None
    low = np.min([m.points.min(axis=0) for m in meshes], axis=0).astype(np.float64)
    high = np.max([m.points.max(axis=0) for m in meshes], axis=0).astype(np.float64)
    if known is not None:
        x, y, z = (np.asarray(a, np.float64) for a in known)
        first = max(np.searchsorted(z, low[2]) - 3, 0)
        last = min(np.searchsorted(z, high[2]) + 4, len(z))
        if last - first > 1:
            return x, y, z[first:last]
    cell = _cell(meshes[0])
    size = np.maximum(high - low, 0.0)
    cell = max(cell, float((np.prod(size + 4 * cell) / NODES) ** (1 / 3)))
    lines = []
    for d in range(3):
        top = high[d] + (2 * cell if d == 2 else 0.0)  # (up: a crest between two outputs)
        count = max(int(round((top - low[d]) / cell)), 1)
        lines.append(np.linspace(low[d], max(top, low[d] + 1e-6), count + 1))
    return lines[0], lines[1], lines[2]


def _cell(mesh: SurfaceMesh) -> float:
    """The size of the cells a surface was cut on: nine in ten edges are no longer."""
    a, b, _ = (mesh.points[mesh.triangles[:, n]].astype(np.float64) for n in range(3))
    return max(float(np.percentile(np.linalg.norm(b - a, axis=1), 90)), 1e-6)


def level_set(mesh: SurfaceMesh, lines, velocity: str = "velocity") -> dict[str, np.ndarray]:
    """``phi`` and the velocity (nz, ny, nx[, 3]) on grid lines around a surface whose
    triangles face the water."""
    from scipy.ndimage import binary_dilation, distance_transform_edt
    from scipy.spatial import cKDTree

    shape = tuple(len(a) for a in reversed(lines))
    if not mesh.n_triangles:
        return {
            "phi": np.full(shape, -1e3, np.float32),
            velocity: np.zeros((*shape, 3), np.float32),
        }
    corners = np.asarray(mesh.points, np.float64)
    speed = np.nan_to_num(np.asarray(mesh.point_data[velocity], np.float32))
    a, b, c = (mesh.triangles[:, n] for n in range(3))
    faces = np.cross(corners[b] - corners[a], corners[c] - corners[a])
    length = np.linalg.norm(faces, axis=1)
    good = length > 0
    a, b, c, faces = a[good], b[good], c[good], faces[good] / length[good, None]
    points = np.concatenate([corners, (corners[a] + corners[b] + corners[c]) / 3])
    normals = np.concatenate([vertex_normals(mesh.points, mesh.triangles), faces])
    speeds = np.concatenate([speed, (speed[a] + speed[b] + speed[c]) / 3])

    near = np.zeros(shape, bool)
    at = []
    for d in (2, 1, 0):
        line = lines[d]
        at.append(np.clip(np.searchsorted(line, points[:, d], "right") - 1, 0, len(line) - 2))
    k, j, i = at
    for dk in (0, 1):
        for dj in (0, 1):
            for di in (0, 1):
                near[k + dk, j + dj, i + di] = True
    near = binary_dilation(near, np.ones((3, 3, 3), bool), BAND - 1)
    kk, jj, ii = np.nonzero(near)
    nodes = np.stack([lines[0][ii], lines[1][jj], lines[2][kk]], axis=1)
    count = min(4, len(points))
    away, which = cKDTree(points).query(nodes, k=count, workers=-1)
    away, which = away.reshape(len(nodes), count), which.reshape(len(nodes), count)
    weight = 1.0 / np.maximum(away, 1e-9 + 0.05 * away[:, :1]) ** 2
    weight /= weight.sum(axis=1, keepdims=True)
    height = np.einsum("nkd,nkd->nk", nodes[:, None] - points[which], normals[which])
    phi = np.einsum("nk,nk->n", weight, height)
    # past the rim of the surface: as far as it is, not as high over it
    beside = np.abs(phi) < 0.5 * away[:, 0]
    cell = min(float(np.median(np.diff(line))) for line in lines if len(line) > 2)
    beside &= away[:, 0] > 1.5 * cell
    phi = np.where(beside, np.where(height[:, 0] < 0, -1.0, 1.0) * away[:, 0], phi)

    level = np.zeros(shape, np.float32)
    flow = np.zeros((*shape, 3), np.float32)
    level[near] = phi
    flow[near] = np.einsum("nk,nkd->nd", weight, speeds[which])
    if not near.all():
        steps = [float(np.median(np.diff(line))) for line in reversed(lines)]
        far, nearest = distance_transform_edt(~near, sampling=steps, return_indices=True)
        out = ~near
        from_there = tuple(n[out] for n in nearest)
        edge = level[from_there]
        level[out] = edge + np.where(edge < 0, -1.0, 1.0) * far[out]
        flow[out] = flow[from_there]
    return {"phi": level, velocity: flow}


__all__ = ["grid_lines", "level_set"]
