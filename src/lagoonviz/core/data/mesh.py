# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Plain-NumPy meshes and the geometry steps between files and the renderer.

* :class:`SurfaceMesh` is what every renderer draws: points, triangles and point
  data. It is independent of any GPU or plotting library.
* :func:`triangulate` turns VTK polygons (REEF3D writes triangles; ParaView may
  write quads or larger polygons) into triangles.
* :class:`PieceMerger` joins the MPI pieces of one time step into one mesh, merging
  the points that neighbouring ranks both write. The merge plan depends only on
  the topology, so it is computed once per dataset and reused for every time step.
* :func:`boundary_faces` finds the outer surface of a volume mesh.
"""

from __future__ import annotations

import math
import os
import threading
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np

from lagoonviz.core.data.vtkxml import (
    VTK_HEXAHEDRON,
    VTK_QUAD,
    VTK_TETRA,
    VTK_TRIANGLE,
    VTK_WEDGE,
    Piece,
)


def corners(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The lowest and highest of each column of (n, 3) points (NaN where there is one), as
    ``min(axis=0)`` and ``max(axis=0)`` say, ten times as fast for millions: many points
    side by side in a row, which NumPy compares at once."""
    points = np.asarray(points)
    width, columns = 1024, points.shape[1]
    whole = len(points) // width * width
    if whole < 8 * width:
        return points.min(axis=0), points.max(axis=0)
    rows = points[:whole].reshape(-1, width * columns)
    low = rows.min(axis=0).reshape(-1, columns).min(axis=0)
    high = rows.max(axis=0).reshape(-1, columns).max(axis=0)
    rest = points[whole:]
    if len(rest):
        low, high = np.minimum(low, rest.min(axis=0)), np.maximum(high, rest.max(axis=0))
    return low, high


@dataclass
class SurfaceMesh:
    """A triangle surface with point data. All renderers draw this."""

    points: np.ndarray  # (n, 3) float32
    triangles: np.ndarray  # (m, 3) int32 (pygfx and VTK both use 32 bit indices)
    point_data: dict[str, np.ndarray] = field(default_factory=dict)
    #: (n, 3) float32 unit vertex normals; computed by the reader (in a worker thread)
    normals: np.ndarray | None = None
    #: (k, 2) uint32 line segments (mooring lines, rods); drawn as lines
    segments: np.ndarray | None = None
    #: (k, 2) uint32 point pairs of lines drawn over the surface (AMR patch borders)
    outlines: np.ndarray | None = None
    #: (n, 3) float32 colours of its own, 0..1 as in "#rrggbb" (a painted body)
    paint: np.ndarray | None = None
    #: (n, 4) float32 a painted body's points in its own frame, at rest [m], and what each is
    #: made of (:func:`lagoonviz.core.coral.shapes.stl_rest`)
    rest: np.ndarray | None = None
    #: (n,) the points with the same number share their normal (a painted body: points at
    #: one place, one per triangle that meets there, where it is round)
    joined: np.ndarray | None = None

    def with_normals(self) -> SurfaceMesh:
        if self.normals is None and self.joined is not None:
            self.normals = _joined_normals(self.points, self.triangles, self.joined)
        elif self.normals is None:
            self.normals = vertex_normals(self.points, self.triangles)
        return self

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])

    @property
    def n_triangles(self) -> int:
        return int(self.triangles.shape[0])

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if self.n_points == 0:
            return np.zeros(3, np.float32), np.zeros(3, np.float32)
        return corners(self.points)

    def sample(
        self, triangle: int, weights: tuple[float, float, float]
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Point and values inside a triangle (barycentric weights), e.g. a mouse pick.

        Vector arrays give their magnitude and components (``velocity``,
        ``velocity.x``, ...), like the colour-by choices.
        """
        nodes = self.triangles[int(triangle)].astype(np.int64)
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum() if w.sum() > 0 else np.full(3, 1 / 3)
        point = (self.points[nodes].astype(np.float64) * w[:, None]).sum(axis=0)
        values: dict[str, float] = {}
        for name, array in self.point_data.items():
            corner = array[nodes].astype(np.float64)
            if corner.ndim == 1:
                values[name] = float(corner @ w)
            else:
                vector = (corner * w[:, None]).sum(axis=0)
                values[name] = float(np.linalg.norm(vector))
                for axis, component in zip("xyz", vector, strict=False):
                    values[f"{name}.{axis}"] = float(component)
        return point, values

    def scalar(self, variable: str) -> np.ndarray | None:
        """Values to colour by: ``"eta"``, ``"velocity"`` (magnitude) or ``"velocity.x"``."""
        return scalar_values(self.point_data, variable)


#: scalars that are a y component (they change sign in the mirror image)
Y_COMPONENTS = frozenset({"v", "V", "vy", "Vy", "v_top", "v_bed", "velocity y"})
#: scalars that are the x or z component of a pseudo-vector (vorticity: a mirror in
#: y turns its x and z components, not its y)
PSEUDO_XZ = frozenset({"vorticity x", "vorticity z", "omega_x", "omega_z"})
#: vectors that are pseudo-vectors
PSEUDO_VECTORS = frozenset({"vorticity"})


def widened_y(mesh: SurfaceMesh, low: float, high: float, to_low: float, to_high: float):
    """A 2D case's output (a strip one cell wide in y, the same at every y) stretched
    across y from ``low`` - ``high`` to ``to_low`` - ``to_high`` (a coupled 3D case's
    width). Normals follow the stretch (those of a surface the same along y stay)."""
    if high <= low or to_high <= to_low:
        return mesh
    scale = (to_high - to_low) / (high - low)
    points = np.array(mesh.points, dtype=np.float32, copy=True)
    points[:, 1] = to_low + (points[:, 1].astype(np.float64) - low) * scale
    normals = None
    if mesh.normals is not None:
        normals = np.array(mesh.normals, dtype=np.float32, copy=True)
        normals[:, 1] /= scale
        size = np.linalg.norm(normals, axis=1)
        normals /= np.where(size > 0, size, 1.0)[:, None]
    return replace(mesh, points=points, normals=normals)


def without_x_range(mesh: SurfaceMesh, low: float, high: float) -> SurfaceMesh:
    """The mesh without its triangles (and lines) whose middle lies between x = low
    and x = high: a widened 2D case where the 3D cases beside it show theirs."""
    if high <= low:
        return mesh
    x = np.asarray(mesh.points[:, 0], np.float64)

    def outside(cells):
        if cells is None or not len(cells):
            return cells
        cells = np.asarray(cells)
        middle = x[cells.astype(np.int64)].mean(axis=1)
        return cells[(middle < low) | (middle > high)]

    return replace(
        mesh,
        triangles=np.ascontiguousarray(outside(mesh.triangles)),
        segments=outside(mesh.segments),
        outlines=outside(mesh.outlines),
    )


def mirrored_y(mesh: SurfaceMesh, plane: float) -> SurfaceMesh:
    """The mesh and its mirror image about the plane y = ``plane`` (a run of half a
    symmetric domain shown whole): the image's triangles wound the other way (its
    faces still face out), its normals and its vectors' y components turned (a
    pseudo-vector's x and z: vorticity), its scalars that are y components turned,
    and its particles' ids made their own (-id - 1), so trails stay apart."""
    n = mesh.n_points
    image = np.array(mesh.points, dtype=np.float32, copy=True)
    image[:, 1] = 2.0 * plane - image[:, 1]
    data = {}
    for name, values in mesh.point_data.items():
        values = np.asarray(values)
        other = values.copy()
        if values.ndim == 2 and values.shape[1] >= 2:
            if name in PSEUDO_VECTORS and values.shape[1] == 3:
                other[:, 0] *= -1
                other[:, 2] *= -1
            else:
                other[:, 1] *= -1
        elif name in Y_COMPONENTS or name in PSEUDO_XZ:
            other = -other
        elif name == "id":
            other = -values - 1
        data[name] = np.concatenate([values, other])
    triangles = np.asarray(mesh.triangles)
    if triangles.size:
        strip = _strip_to_image(mesh.points, triangles, plane)
        triangles = np.concatenate(
            [triangles.astype(np.int64), triangles[:, ::-1].astype(np.int64) + n, strip]
        )
    normals = None
    if mesh.normals is not None:
        flipped = np.array(mesh.normals, dtype=np.float32, copy=True)
        flipped[:, 1] *= -1
        normals = np.concatenate([mesh.normals, flipped]).astype(np.float32, copy=False)

    def doubled(pairs):
        if pairs is None:
            return None
        pairs = np.asarray(pairs)
        if not pairs.size:
            return pairs
        return np.concatenate([pairs, pairs.astype(np.int64) + n]).astype(pairs.dtype)

    return SurfaceMesh(
        np.concatenate([np.asarray(mesh.points, np.float32), image]),
        np.ascontiguousarray(triangles, dtype=np.asarray(mesh.triangles).dtype)
        if triangles.size
        else mesh.triangles,
        data,
        normals=normals,
        segments=doubled(mesh.segments),
        outlines=doubled(mesh.outlines),
    )


def _strip_to_image(points, triangles, plane: float) -> np.ndarray:
    """Triangles that close the gap between a surface and its mirror image (its
    points the first n, the image's the next n) when its edge next to the plane is
    not on it: points at the cells' centres, a grid that stops short of the wall.
    For each open edge a -> b along that side: (b, a, a') and (b, a', b'), wound as
    the surface. Empty when that edge is on the plane or the surface ends farther
    from it than two of its cells."""
    empty = np.zeros((0, 3), np.int64)
    t = np.asarray(triangles, np.int64)
    p = np.asarray(points, np.float64)
    n = len(p)
    if not len(t) or not n:
        return empty
    distance = np.abs(p[:, 1] - plane)
    finite = np.isfinite(distance)
    if not finite.any():
        return empty
    nearest = float(distance[finite].min())
    # the cell size from a sample of edges (all of them took a second for 1e6)
    sample = t[:: max(len(t) // 4096, 1)]
    lengths = np.linalg.norm(p[sample[:, 0]] - p[sample[:, 1]], axis=1)
    lengths = lengths[np.isfinite(lengths) & (lengths > 0)]
    spacing = float(np.median(lengths)) if len(lengths) else 0.0
    if spacing <= 0 or nearest <= 1e-6 * spacing or nearest > 2.0 * spacing:
        return empty  # on the plane, or farther than two cells from it
    near = distance <= nearest + 0.25 * spacing
    edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    edges = edges[near[edges[:, 0]] & near[edges[:, 1]]]  # along the side next to it
    if not len(edges):
        return empty
    _, inverse, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    open_edges = edges[counts[inverse.ravel()] == 1]  # in one triangle only
    a, b = open_edges[:, 0], open_edges[:, 1]
    return np.concatenate([np.stack([b, a, a + n], 1), np.stack([b, a + n, b + n], 1)])


def scalar_values(point_data: dict[str, np.ndarray], variable: str) -> np.ndarray | None:
    """One float32 value per point for a variable name, or ``None`` for ``"none"``."""
    if not variable or variable == "none":
        return None
    name, _, component = variable.partition(".")
    if name not in point_data:
        raise KeyError(f"no variable {name!r}; available: {', '.join(point_data) or 'none'}")
    values = point_data[name]
    if values.ndim == 1:
        return values.astype(np.float32, copy=False)
    if component:
        index = "xyz".find(component)
        if index < 0 or index >= values.shape[1]:
            raise KeyError(f"no component {component!r} of {name!r}")
        return np.ascontiguousarray(values[:, index], dtype=np.float32)
    return np.linalg.norm(values, axis=1).astype(np.float32)


def variable_names(point_data_components: dict[str, int]) -> list[str]:
    """Colour-by choices for arrays with the given number of components."""
    names: list[str] = []
    for name, components in point_data_components.items():
        names.append(name)
        if components == 3:
            names += [f"{name}.x", f"{name}.y", f"{name}.z"]
    return names


# ----------------------------------------------------------------- polygons
def triangulate(connectivity: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Fan-triangulate VTK polygons given as connectivity and end offsets."""
    if offsets.size == 0:
        return np.zeros((0, 3), np.int64)
    starts = np.concatenate(([0], offsets[:-1]))
    sizes = offsets - starts
    if np.all(sizes == 3):
        return connectivity.reshape(-1, 3)
    parts = []
    for size in np.unique(sizes):
        if size < 3:
            continue
        first = starts[sizes == size]
        for k in range(1, size - 1):
            parts.append(
                np.stack(
                    [connectivity[first], connectivity[first + k], connectivity[first + k + 1]],
                    axis=1,
                )
            )
    return np.concatenate(parts) if parts else np.zeros((0, 3), np.int64)


def line_segments(connectivity: np.ndarray, offsets: np.ndarray | None) -> np.ndarray:
    """Two-point segments of VTK line cells given as connectivity and end offsets,
    (k, 2). A polyline (a, b, c, ...) gives (a, b), (b, c), ...: CORAL writes each
    mooring line as one cell of all its points. Without offsets the connectivity is
    taken as pairs already."""
    connectivity = np.asarray(connectivity).reshape(-1)
    if offsets is None or np.size(offsets) == 0:
        if connectivity.size % 2:
            raise ValueError(f"{connectivity.size} line nodes without cell offsets: not pairs")
        return connectivity.reshape(-1, 2)
    offsets = np.asarray(offsets, np.int64).reshape(-1)
    if offsets[-1] != connectivity.size or np.any(np.diff(offsets) < 0) or offsets[0] < 0:
        raise ValueError(
            f"line cells end at {int(offsets[-1])} of {connectivity.size} nodes: offsets broken"
        )
    starts = np.concatenate(([0], offsets[:-1]))
    if np.all(offsets - starts == 2):
        return connectivity.reshape(-1, 2)
    if connectivity.size < 2:
        return np.zeros((0, 2), connectivity.dtype)
    pairs = np.stack([connectivity[:-1], connectivity[1:]], axis=1)
    keep = np.ones(len(pairs), bool)
    ends = offsets[:-1] - 1  # the pair from a cell's last node to the next cell's first
    keep[ends[(ends >= 0) & (ends < len(pairs))]] = False
    return pairs[keep]


def crease_edges(triangles: np.ndarray, angle: float = 20.0) -> np.ndarray:
    """The edges of a triangle soup (n, 3, 3) where its faces meet at a crease of more
    than ``angle`` degrees, or at a border (an edge of one face, or of more than two):
    a solid's outline without the lines across its flat faces. (k, 2, 3)."""
    t = np.asarray(triangles, np.float64).reshape(-1, 3, 3)
    if not len(t):
        return np.zeros((0, 2, 3))
    scale = max(float(np.ptp(t.reshape(-1, 3), axis=0).max()), 1e-9)
    keys = np.round(t / (1e-6 * scale)).astype(np.int64)  # (corners that meet: equal)
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    size = np.linalg.norm(normal, axis=1)
    normal = normal / np.where(size > 0, size, 1.0)[:, None]
    first = np.array([0, 1, 2])
    second = np.array([1, 2, 0])
    a = keys[:, first].reshape(-1, 3)  # every face's three edges, (3n, 3) each end
    b = keys[:, second].reshape(-1, 3)
    lower = (a[:, 0] < b[:, 0]) | (
        (a[:, 0] == b[:, 0]) & ((a[:, 1] < b[:, 1]) | ((a[:, 1] == b[:, 1]) & (a[:, 2] <= b[:, 2])))
    )
    ends = np.where(lower[:, None], np.concatenate([a, b], axis=1), np.concatenate([b, a], axis=1))
    _, edge, count = np.unique(ends, axis=0, return_inverse=True, return_counts=True)
    edge = edge.reshape(-1)
    face = np.repeat(np.arange(len(t)), 3)
    keep = count[edge] != 2  # borders and edges of more than two faces
    pair = np.flatnonzero(count[edge] == 2)
    if len(pair):
        order = pair[np.argsort(edge[pair], kind="stable")]
        one, other = order[0::2], order[1::2]
        crease = np.einsum("ij,ij->i", normal[face[one]], normal[face[other]]) <= math.cos(
            math.radians(angle)
        )
        keep[one[crease]] = True  # each crease once (from its first face)
    corner = np.repeat(np.arange(len(t)), 3)
    starts = t[corner, np.tile(first, len(t))]
    stops = t[corner, np.tile(second, len(t))]
    return np.stack([starts[keep], stops[keep]], axis=1)


def inside_mesh(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Whether points (n, 3) lie inside a closed triangle mesh (m, 3, 3): an upward
    ray from each crosses it an odd number of times (only the triangles above a
    point are looked at). The rays pass a hair off the mesh's corners and edges."""
    from scipy.spatial import cKDTree

    points = np.asarray(points, np.float64).reshape(-1, 3)
    t = np.asarray(triangles, np.float64).reshape(-1, 3, 3)
    crossed = np.zeros(len(points), np.int64)
    if not len(points) or not len(t):
        return crossed.astype(bool)
    scale = max(float(np.ptp(t.reshape(-1, 3), axis=0).max()), 1e-9)
    xy = points[:, :2] + scale * np.array([1.234567e-7, 2.345671e-7])
    centres = t[:, :, :2].mean(axis=1)
    radius = np.linalg.norm(t[:, :, :2] - centres[:, None, :], axis=2).max(axis=1) * (1 + 1e-9)
    tree = cKDTree(xy)
    for start in range(0, len(t), 4096):
        stop = min(start + 4096, len(t))
        found = tree.query_ball_point(centres[start:stop], radius[start:stop])
        sizes = np.fromiter((len(f) for f in found), np.int64, len(found))
        if not sizes.sum():
            continue
        p = np.concatenate([np.asarray(f, np.int64) for f in found if len(f)])
        k = np.repeat(np.arange(start, stop), sizes)
        a, b, c = t[k, 0], t[k, 1], t[k, 2]
        q = xy[p]
        d = _turn(a, b, c)  # (barycentric coordinates, seen from above)
        flat = np.abs(d) < 1e-300
        d = np.where(flat, 1.0, d)
        u = _turn(q, b, c) / d
        v = _turn(q, c, a) / d
        w = 1.0 - u - v
        hit = ~flat & (u >= 0) & (v >= 0) & (w >= 0)
        z = u * a[:, 2] + v * b[:, 2] + w * c[:, 2]
        hit &= z > points[p, 2]
        np.add.at(crossed, p[hit], 1)
    return crossed % 2 == 1


def _turn(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Twice the signed area of triangles p, q, r seen from above (x and y)."""
    return (q[:, 0] - p[:, 0]) * (r[:, 1] - p[:, 1]) - (r[:, 0] - p[:, 0]) * (q[:, 1] - p[:, 1])


def polygon_edges(connectivity: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """The edges of VTK polygons (each once): the grid lines of a surface, (k, 2)."""
    if offsets.size == 0:
        return np.zeros((0, 2), np.uint32)
    starts = np.concatenate(([0], offsets[:-1])).astype(np.int64)
    sizes = offsets - starts
    parts = []
    for size in np.unique(sizes):
        if size < 2:
            continue
        first = starts[sizes == size]
        nodes = connectivity[first[:, None] + np.arange(size)]
        parts.append(np.stack([nodes, np.roll(nodes, -1, axis=1)], axis=2).reshape(-1, 2))
    return unique_edges(np.concatenate(parts) if parts else np.zeros((0, 2), np.int64))


def grid_edges(triangles: np.ndarray, points: np.ndarray, across: bool = True) -> np.ndarray:
    """The grid lines of a surface made of triangles, two per grid cell (as REEF3D
    writes them, as LAGOON splits a grid's cells): their edges without the cells'
    diagonals (an edge that is the longest of both triangles sharing it; measured
    across, in x and y, with ``across``, else in 3D), each once."""
    triangles = np.asarray(triangles, np.int64)
    if not len(triangles):
        return np.zeros((0, 2), np.uint32)
    p = np.asarray(points, np.float64)
    p = p[:, :2] if across else p
    edges = np.stack([triangles, np.roll(triangles, -1, axis=1)], axis=2)  # (m, 3, 2)
    length = np.linalg.norm(p[edges[..., 0]] - p[edges[..., 1]], axis=2)
    span = int(triangles.max()) + 1
    longest = edges[np.arange(len(triangles)), length.argmax(axis=1)]
    keys = _edge_keys(longest, span)
    keys.sort()
    twice = keys[1:][keys[1:] == keys[:-1]]  # diagonals: the longest edge of two triangles
    every = np.unique(_edge_keys(edges.reshape(-1, 2), span))
    if len(twice):
        every = every[~np.isin(every, twice, assume_unique=False)]
    return np.stack([every // span, every % span], axis=1).astype(np.uint32)


def _edge_keys(edges: np.ndarray, span: int) -> np.ndarray:
    """One int64 per edge, whichever way round (sorting rows of pairs is slow)."""
    a, b = edges[:, 0].astype(np.int64), edges[:, 1].astype(np.int64)
    return np.minimum(a, b) * span + np.maximum(a, b)


def face_edges(faces: np.ndarray) -> np.ndarray:
    """The edges of (k, 4) faces (triangles repeat their last node), each once."""
    faces = np.asarray(faces, np.int64)
    if not len(faces):
        return np.zeros((0, 2), np.uint32)
    edges = np.stack([faces, np.roll(faces, -1, axis=1)], axis=2).reshape(-1, 2)
    return unique_edges(edges[edges[:, 0] != edges[:, 1]])


def unique_edges(edges: np.ndarray) -> np.ndarray:
    """Point pairs each once, whichever way round, (k, 2) uint32."""
    if not len(edges):
        return np.zeros((0, 2), np.uint32)
    edges = np.asarray(edges, np.int64)
    span = int(edges.max()) + 1
    keys = np.unique(_edge_keys(edges, span))
    return np.stack([keys // span, keys % span], axis=1).astype(np.uint32)


# ----------------------------------------------------------------- volumes
# Faces of the linear cells REEF3D writes, in VTK's node order. Faces are listed
# with outward normals (right-hand rule) so the extracted surface shades correctly.
CELL_FACES: dict[int, tuple[int, list[tuple[int, ...]]]] = {
    VTK_HEXAHEDRON: (
        8,
        [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)],
    ),
    VTK_WEDGE: (6, [(0, 1, 2), (3, 5, 4), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)]),
    VTK_TETRA: (4, [(0, 1, 3), (1, 2, 3), (2, 0, 3), (0, 2, 1)]),
    VTK_QUAD: (4, [(0, 1, 2, 3)]),
    VTK_TRIANGLE: (3, [(0, 1, 2)]),
}


def outer_faces(connectivity: np.ndarray, offsets: np.ndarray, types: np.ndarray) -> np.ndarray:
    """Faces that belong to exactly one cell, as (k, 4) node ids.

    Triangular faces repeat their last node. Faces are compared by their sorted node
    ids packed into two 64-bit keys, which keeps memory low on large grids.
    """
    starts = np.concatenate(([0], offsets[:-1])).astype(np.int64)
    blocks: list[np.ndarray] = []
    for cell_type in np.unique(types):
        if int(cell_type) not in CELL_FACES:
            continue
        n_nodes, faces = CELL_FACES[int(cell_type)]
        first = starts[types == cell_type]
        nodes = connectivity[first[:, None] + np.arange(n_nodes)].astype(np.int64)
        for face in faces:
            padded = face if len(face) == 4 else (*face, face[-1])
            blocks.append(nodes[:, list(padded)])
    if not blocks:
        return np.zeros((0, 4), np.int64)
    faces = np.concatenate(blocks)
    del blocks
    key = np.sort(faces, axis=1)
    high = (key[:, 0] << 32) | key[:, 1]
    low = (key[:, 2] << 32) | key[:, 3]
    del key
    order = np.lexsort((low, high))
    high, low = high[order], low[order]
    same_as_next = (high[1:] == high[:-1]) & (low[1:] == low[:-1])
    shared = np.zeros(order.size, bool)
    shared[1:] |= same_as_next
    shared[:-1] |= same_as_next
    return faces[order[~shared]]


def faces_to_triangles(faces: np.ndarray) -> np.ndarray:
    """Split (k, 4) faces (triangles repeat their last node) into triangles."""
    is_triangle = faces[:, 2] == faces[:, 3]
    quad = faces[~is_triangle]
    return np.concatenate([faces[is_triangle][:, :3], quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]])


def boundary_faces(connectivity: np.ndarray, offsets: np.ndarray, types: np.ndarray) -> np.ndarray:
    """Triangles of the faces that belong to exactly one cell (the outer surface)."""
    return faces_to_triangles(outer_faces(connectivity, offsets, types))


@dataclass(frozen=True)
class VolumePlan:
    """Outer surface of a volume split into MPI pieces, planned piece by piece.

    Each piece's outer faces are found on its own (small memory), only their points
    are merged across pieces, and faces between two pieces (which appear twice
    after merging) are dropped. Applying the plan to a frame reads nothing but the
    points and arrays of the surface.
    """

    sizes: tuple[int, ...]
    take: tuple[np.ndarray, ...]  # per piece: local ids of the surface points
    first: np.ndarray  # stacked surface point -> merged point (unique, in order)
    triangles: np.ndarray  # (m, 3) uint32 on merged points

    @classmethod
    def build(cls, pieces: list[Piece], decimals: int = 5) -> VolumePlan:
        def outside(piece: Piece) -> tuple[np.ndarray, np.ndarray]:
            faces = outer_faces(piece.connectivity, piece.offsets, piece.types)
            used, compact = np.unique(faces, return_inverse=True)
            return used, compact.reshape(faces.shape)

        # the pieces side by side (sorting their faces is most of the work of the
        # first frame of a volume), a few at a time: each needs memory for its faces
        if len(pieces) > 1 and sum(len(p.offsets) for p in pieces) >= BAND_POINTS:
            with ThreadPoolExecutor(min(4, os.cpu_count() or 2, len(pieces))) as pool:
                found = list(pool.map(outside, pieces))
        else:
            found = [outside(piece) for piece in pieces]
        takes = [used for used, _ in found]
        local_faces = [faces for _, faces in found]
        del found
        stacked = np.concatenate([p.points[t] for p, t in zip(pieces, takes, strict=True)])
        rounded = np.round(stacked.astype(np.float64), decimals)
        _, first, inverse = np.unique(rounded, axis=0, return_index=True, return_inverse=True)
        inverse = inverse.reshape(-1)
        order = np.argsort(first)
        rank = np.empty_like(order)
        rank[order] = np.arange(order.size)
        inverse = rank[inverse]
        shift = np.cumsum([0] + [t.size for t in takes[:-1]])
        faces = np.concatenate([inverse[f + s] for f, s in zip(local_faces, shift, strict=True)])
        # faces on the boundary between two pieces now appear twice: drop them
        key = np.sort(faces, axis=1)
        _, index, counts = np.unique(key, axis=0, return_index=True, return_counts=True)
        faces = faces[np.sort(index[counts == 1])]
        # points that were only on faces between pieces are not needed any more
        kept, compact = np.unique(faces, return_inverse=True)
        faces = compact.reshape(faces.shape)
        triangles = np.ascontiguousarray(faces_to_triangles(faces), dtype=np.uint32)
        sizes = tuple(p.points.shape[0] for p in pieces)
        return cls(sizes, tuple(takes), first[order][kept], triangles)

    def accepts(self, pieces: list[Piece]) -> bool:
        return tuple(p.points.shape[0] for p in pieces) == self.sizes

    def apply(self, pieces: list[Piece]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        # (np.take: a third of the time of a[index] for the rows of a 2D array)
        points = np.take(
            np.concatenate(
                [np.take(p.points, t, axis=0) for p, t in zip(pieces, self.take, strict=True)]
            ),
            self.first,
            axis=0,
        )
        data = {
            name: np.take(
                np.concatenate(
                    [
                        np.take(p.point_data[name], t, axis=0)
                        for p, t in zip(pieces, self.take, strict=True)
                    ]
                ),
                self.first,
                axis=0,
            )
            for name in pieces[0].point_data
        }
        return points, data


# ----------------------------------------------------------------- merging
@dataclass(frozen=True)
class MergePlan:
    """How the stacked points of the pieces map to merged points (topology only)."""

    sizes: tuple[int, ...]  # points per piece
    first: np.ndarray  # stacked index of each merged point
    connectivity: np.ndarray  # cells in merged point ids
    offsets: np.ndarray
    types: np.ndarray | None

    def apply(self, pieces: list[Piece]) -> Piece:
        """Merge pieces (read with or without cells) of the sizes this plan was made for."""
        points = np.take(np.concatenate([p.points for p in pieces]), self.first, axis=0)
        data = {
            name: np.take(np.concatenate([p.point_data[name] for p in pieces]), self.first, axis=0)
            for name in pieces[0].point_data
        }
        return Piece(pieces[0].kind, points, self.connectivity, self.offsets, self.types, data)


class PieceMerger:
    """Join the MPI pieces of one time step into a single mesh.

    Neighbouring ranks both write the points on their shared boundary. Merging them
    gives one connected surface (smooth shading, no seams, correct outer faces).
    The plan is keyed on the piece sizes and reused while they stay the same. Plans
    are immutable, so worker threads can apply one while another is being made.

    ``mode`` chooses how points are matched: ``"xy"`` for 2.5D surfaces whose height
    changes in time (free surface, bed), ``"xyz"`` for volumes and fixed geometry.
    """

    def __init__(self, mode: str = "xyz", decimals: int = 5):
        if mode not in ("xy", "xyz"):
            raise ValueError("mode must be 'xy' or 'xyz'")
        self.mode = mode
        self.decimals = decimals
        self.plan: MergePlan | None = None

    def make_plan(self, pieces: list[Piece]) -> MergePlan:
        if any(p.offsets.size == 0 and p.points.shape[0] for p in pieces):
            raise RuntimeError("a merge plan needs pieces read with their cells")
        stacked = np.concatenate([p.points for p in pieces])
        columns = stacked[:, :2] if self.mode == "xy" else stacked
        rounded = np.round(columns.astype(np.float64), self.decimals)
        _, first, inverse = np.unique(rounded, axis=0, return_index=True, return_inverse=True)
        inverse = inverse.reshape(-1)
        # keep the merged points in their original order (pieces stay contiguous)
        order = np.argsort(first)
        rank = np.empty_like(order)
        rank[order] = np.arange(order.size)
        inverse = rank[inverse]

        shift = np.cumsum([0] + [p.points.shape[0] for p in pieces[:-1]])
        connectivity = np.concatenate(
            [inverse[p.connectivity + s] for p, s in zip(pieces, shift, strict=True)]
        )
        cell_shift = np.cumsum([0] + [int(p.offsets[-1]) if p.offsets.size else 0 for p in pieces])
        offsets = np.concatenate(
            [p.offsets + s for p, s in zip(pieces, cell_shift[:-1], strict=True)]
        )
        types = None
        if pieces[0].types is not None:
            types = np.concatenate([p.types for p in pieces])
        plan = MergePlan(self._sizes(pieces), first[order], connectivity, offsets, types)
        self.plan = plan
        return plan

    def reset(self) -> None:
        """Forget the plan (e.g. when a run was restarted with another grid)."""
        self.plan = None

    @staticmethod
    def _sizes(pieces: list[Piece]) -> tuple[int, ...]:
        return tuple(p.points.shape[0] for p in pieces)

    def accepts(self, pieces: list[Piece]) -> bool:
        """True if a plan exists for pieces of these sizes (cells need not be read)."""
        plan = self.plan
        return plan is not None and self._sizes(pieces) == plan.sizes

    def merge(self, pieces: list[Piece]) -> Piece:
        """Merge one time step. Pieces need cells unless :meth:`accepts` them."""
        plan = self.plan if self.accepts(pieces) else self.make_plan(pieces)
        return plan.apply(pieces)


def exaggerate_normals(normals: np.ndarray, factor: float) -> np.ndarray:
    """Normals of a surface whose heights are scaled by ``factor`` about a level.

    Scaling z by s transforms normals by diag(s, s, 1) (the inverse transpose,
    up to a factor), so the normals need not be recomputed from the geometry.
    """
    scaled = normals * np.array([factor, factor, 1.0], np.float32)
    length = np.linalg.norm(scaled, axis=1, keepdims=True)
    return (scaled / np.where(length > 0, length, 1.0)).astype(np.float32)


def grid_triangles(ny: int, nx: int, missing: np.ndarray | None = None) -> np.ndarray:
    """Two triangles (m, 3) per cell of a structured grid of ny x nx points (x
    fastest), leaving out cells with a ``missing`` corner (a (ny, nx) mask)."""
    if ny < 2 or nx < 2:
        return np.zeros((0, 3), np.uint32)
    base = (
        np.arange(ny - 1, dtype=np.uint32)[:, None] * np.uint32(nx)
        + np.arange(nx - 1, dtype=np.uint32)[None, :]
    )
    if missing is not None:
        m = np.asarray(missing, bool)
        gone = m[:-1, :-1] | m[:-1, 1:] | m[1:, :-1] | m[1:, 1:]
        base = base[~gone] if gone.any() else base.ravel()
    else:
        base = base.ravel()
    n = len(base)
    out = np.empty((2 * n, 3), np.uint32)
    out[:n, 0] = base
    np.add(base, 1, out=out[:n, 1])
    np.add(base, nx + 1, out=out[:n, 2])
    out[n:, 0] = base
    out[n:, 1] = out[:n, 2]
    np.add(base, nx, out=out[n:, 2])
    return out


def grid_points(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Points (ny * nx, 3) float32 of a surface of heights z (ny, nx) over a
    rectilinear grid, filled in place (no coordinate grids made first)."""
    z = np.asarray(z)
    out = np.empty((*z.shape, 3), np.float32)
    out[..., 0] = np.asarray(x, np.float32)[None, :]
    out[..., 1] = np.asarray(y, np.float32)[:, None]
    out[..., 2] = z
    return out.reshape(-1, 3)


def plan_points(xc: np.ndarray, yc: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Points (ny * nx, 3) float32 of a surface of heights z (ny, nx) over a
    curvilinear grid whose points lie at (xc, yc), each (ny, nx)."""
    z = np.asarray(z)
    out = np.empty((*z.shape, 3), np.float32)
    out[..., 0] = xc
    out[..., 1] = yc
    out[..., 2] = z
    return out.reshape(-1, 3)


def plan_normals(points: np.ndarray) -> np.ndarray:
    """Unit normals (ny, nx, 3) of a surface on a curvilinear grid, its points
    (ny, nx, 3): the cross product of the grid lines' directions (central
    differences, one-sided at the edges), turned to point up. Points without a
    height give (0, 0, 1)."""
    p = np.asarray(points, np.float32)
    ny, nx = p.shape[:2]
    if ny < 2 or nx < 2:
        return np.broadcast_to(np.array((0.0, 0.0, 1.0), np.float32), (ny, nx, 3)).copy()
    along_i = np.gradient(p, axis=1)
    along_j = np.gradient(p, axis=0)
    out = np.cross(along_i, along_j).astype(np.float32)
    length = np.linalg.norm(out, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        out /= length
    bad = ~np.isfinite(out).all(axis=-1) | (length[..., 0] == 0)
    out[bad] = (0.0, 0.0, 1.0)
    if float(np.mean(out[..., 2])) < 0.0:  # a grid numbered clockwise
        out *= -1.0
    return out


def grid_normals(z: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Unit normals (ny, nx, 3) of a surface given as heights z (ny, nx) on a
    rectilinear grid (x along the columns, y along the rows), pointing up: from the
    slopes, with central differences (one-sided at the edges). In single precision,
    a few passes over the grid, large grids in bands on several threads: a surface
    of 10 million points takes a fraction of a second."""
    z = np.asarray(z, np.float32)
    ny, nx = z.shape
    out = np.empty((ny, nx, 3), np.float32)
    if ny < 2 or nx < 2:
        out[...] = (0.0, 0.0, 1.0)
        return out
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    inv_x = np.empty(nx, np.float32)
    inv_x[1:-1] = 1.0 / (x[2:] - x[:-2])
    inv_x[0], inv_x[-1] = 1.0 / (x[1] - x[0]), 1.0 / (x[-1] - x[-2])
    inv_y = np.empty(ny, np.float32)
    inv_y[1:-1] = 1.0 / (y[2:] - y[:-2])
    inv_y[0], inv_y[-1] = 1.0 / (y[1] - y[0]), 1.0 / (y[-1] - y[-2])
    bands = _bands(ny, nx)
    if len(bands) > 1:
        list(_pool().map(lambda band: _normals_band(z, inv_x, inv_y, out, *band), bands))
    else:
        _normals_band(z, inv_x, inv_y, out, 0, ny)
    return out


def _normals_band(z, inv_x, inv_y, out, r0: int, r1: int) -> None:
    """:func:`grid_normals` for rows r0..r1 (the rows around read from ``z``)."""
    ny = z.shape[0]
    band = out[r0:r1]
    zb = z[r0:r1]
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        sx = band[..., 0]  # dz/dx, then the normal's x
        np.subtract(zb[:, 2:], zb[:, :-2], out=sx[:, 1:-1])
        sx[:, 0] = zb[:, 1] - zb[:, 0]
        sx[:, -1] = zb[:, -1] - zb[:, -2]
        sx *= inv_x
        sy = band[..., 1]  # dz/dy, then the normal's y
        below = np.maximum(np.arange(r0, r1) - 1, 0)
        above = np.minimum(np.arange(r0, r1) + 1, ny - 1)
        lo, hi = max(r0 - 1, 0), min(r1 + 1, ny)
        rows = z[lo:hi]
        np.subtract(rows[above - lo], rows[below - lo], out=sy)
        sy *= inv_y[r0:r1, None]
        scale = band[..., 2]  # 1 / |(-dz/dx, -dz/dy, 1)|, then the normal's z
        np.multiply(sx, sx, out=scale)
        scale += sy * sy
        scale += 1.0
        np.sqrt(scale, out=scale)
        np.divide(1.0, scale, out=scale)
        sx *= -scale
        sy *= -scale
    bad = ~np.isfinite(scale)
    if bad.any():
        band[bad] = (0.0, 0.0, 1.0)  # dry points, holes


#: points from which a grid is worked on in bands on several threads
BAND_POINTS = 1_000_000
_POOL: ThreadPoolExecutor | None = None


def _pool() -> ThreadPoolExecutor:
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(min(8, os.cpu_count() or 2), thread_name_prefix="mesh")
    return _POOL


def _bands(ny: int, nx: int) -> list[tuple[int, int]]:
    """Row bands of a large grid, one per thread (one band for a small grid)."""
    count = min(8, os.cpu_count() or 2) if ny * nx >= BAND_POINTS else 1
    edges = np.linspace(0, ny, count + 1).round().astype(int)
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:], strict=True) if b > a]


#: who shares each triangle's normal, of the triangle sets seen lately: id of the
#: triangles -> [the triangles (weakly), a few of their rows, points, the matrix
#: (points x triangles, a one for each corner) or None, its bytes]. The triangles of
#: a VTK output, a volume's outer surface or a vertical slice stay from output to
#: output: adding the normals up with the matrix takes a tenth of the time of adding
#: them corner by corner, which was most of the time such a frame took to read. A
#: set seen once gets none (a surface read from a store makes its own triangles for
#: every output: the matrix would cost more than it saves), and none is kept with
#: memory use "low memory" or "streaming".
_CORNERS: OrderedDict = OrderedDict()
_CORNERS_LOCK = threading.Lock()
#: at most so many bytes of matrices, and no matrix for fewer triangles than this
CORNERS_BYTES = 256 << 20
CORNERS_MIN = 20_000
#: triangles from which the normals' three components are added up on three threads
NORMALS_THREADED = 200_000


def _rows_sample(triangles: np.ndarray) -> bytes:
    """A few rows spread over the triangles: they tell a set changed in place."""
    step = max(1, len(triangles) // 64)
    return triangles[::step][:65].tobytes()


def _corner_matrix(triangles: np.ndarray, n_points: int):
    """The matrix that adds the triangles' normals up at their corners, for
    triangles met before (see ``_CORNERS``); None: add them up corner by corner."""
    if len(triangles) < CORNERS_MIN:
        return None
    from lagoonviz.core import memory

    if not memory.current().keep_cells:  # low memory, streaming: nothing kept
        return None
    key = id(triangles)
    sample = _rows_sample(triangles)
    with _CORNERS_LOCK:
        entry = _CORNERS.get(key)
        known = (
            entry is not None
            and entry[0]() is triangles
            and entry[1] == sample
            and entry[2] == n_points
        )
        if known and entry[3] is not None:
            _CORNERS.move_to_end(key)
            return entry[3]
        if not known:  # the first time: remembered, nothing made
            try:
                seen = weakref.ref(triangles)
            except TypeError:
                return None
            _CORNERS[key] = [seen, sample, n_points, None, 0]
            _CORNERS.move_to_end(key)
            for other in [k for k, v in _CORNERS.items() if v[0]() is None]:
                del _CORNERS[other]  # their triangles are gone
            while len(_CORNERS) > 256:
                _CORNERS.popitem(last=False)
            return None
    try:
        from scipy.sparse import csr_matrix
    except ImportError:  # SciPy is there with LAGOON; without it, corner by corner
        return None
    count = len(triangles)
    if count >= 2**31 // 3 or n_points >= 2**31:
        return None
    rows = np.ascontiguousarray(triangles.T, dtype=np.int32).reshape(-1)
    columns = np.tile(np.arange(count, dtype=np.int32), 3)
    matrix = csr_matrix((np.ones(3 * count, np.float32), (rows, columns)), (n_points, count))
    size = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    with _CORNERS_LOCK:
        entry = _CORNERS.get(key)
        if entry is not None and entry[0]() is triangles:
            entry[3], entry[4] = matrix, size
            _CORNERS.move_to_end(key)
            while len(_CORNERS) > 1 and sum(v[4] for v in _CORNERS.values()) > CORNERS_BYTES:
                _CORNERS.popitem(last=False)
    return matrix


def _joined_normals(points, triangles, joined) -> np.ndarray:
    """Area-weighted normals (n, 3) of points of which those with the same number share
    one (:attr:`SurfaceMesh.joined`)."""
    t = triangles.astype(np.intp)
    p = points[t].astype(np.float32, copy=False)
    face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    groups = joined[t].reshape(-1)
    total = np.stack(
        [np.bincount(groups, np.repeat(face[:, c], 3), int(joined.max()) + 1) for c in range(3)],
        axis=1,
    )
    total /= np.maximum(np.linalg.norm(total, axis=1), 1e-30)[:, None]
    return total[joined].astype(np.float32)


def vertex_normals(positions: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals, (n, 3) float32 and unit length."""
    n = positions.shape[0]
    if not triangles.size:
        normals = np.zeros((n, 3), np.float32)
        normals[:, 2] = 1.0
        return normals
    if triangles.dtype.kind not in "iu":
        triangles = triangles.astype(np.intp)
    p = positions.astype(np.float32, copy=False)
    # (np.take: a third of the time of p[index] for rows of a 2D array)
    p0 = np.take(p, triangles[:, 0], axis=0)
    face = np.cross(
        np.take(p, triangles[:, 1], axis=0) - p0, np.take(p, triangles[:, 2], axis=0) - p0
    )
    del p0
    matrix = _corner_matrix(triangles, n)
    if matrix is not None:
        normals = matrix @ face  # single precision: each a sum of a few normals
    else:
        corners = [np.ascontiguousarray(triangles[:, c], dtype=np.intp) for c in range(3)]
        normals = np.empty((n, 3), np.float64)

        def add_up(c: int) -> None:
            weights = face[:, c]
            total = np.bincount(corners[0], weights, n)
            total += np.bincount(corners[1], weights, n)
            total += np.bincount(corners[2], weights, n)
            normals[:, c] = total

        if len(triangles) >= NORMALS_THREADED and (os.cpu_count() or 1) > 1:
            list(_pool().map(add_up, range(3)))  # x, y and z side by side
        else:
            for c in range(3):
                add_up(c)
    length = np.sqrt(np.einsum("ij,ij->i", normals, normals))
    flat = length == 0
    length[flat] = 1.0
    normals /= length[:, None]
    if flat.any():
        normals[flat] = (0.0, 0.0, 1.0)
    return normals.astype(np.float32, copy=False)


# ----------------------------------------------------------------- slicing
#: linear cells split into tetrahedra (VTK node order)
CELL_TETS: dict[int, tuple[int, list[tuple[int, int, int, int]]]] = {
    VTK_HEXAHEDRON: (
        8,
        [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)],
    ),
    VTK_WEDGE: (6, [(0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)]),
    VTK_TETRA: (4, [(0, 1, 2, 3)]),
}
#: tetrahedron edges as vertex pairs
_TET_EDGES = np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
#: marching tetrahedra: for each sign case, the cut polygon as edge indices
_CUT_CASES: dict[int, tuple[int, ...]] = {}
for _case, _poly in (
    (1, (0, 1, 2)),
    (2, (0, 4, 3)),
    (4, (1, 3, 5)),
    (8, (2, 5, 4)),
    (3, (1, 3, 4, 2)),
    (5, (0, 3, 5, 2)),
    (6, (0, 1, 5, 4)),
):
    _CUT_CASES[_case] = _poly
    _CUT_CASES[15 - _case] = _poly


@dataclass(frozen=True)
class CutPlan:
    """Where a plane cuts a volume mesh: for every cut point, an edge and a weight.

    Planning finds the crossing cells; applying interpolates points and data. For a
    plane whose position along its axis does not change between frames (vertical
    slices of REEF3D's σ-grids, any slice of a fixed grid) one plan serves all
    frames, and a frame costs only the interpolation.

    ``line_a``, ``line_b``, ``line_t``: the cells' edges in the plane (the grid
    lines of a slice), two points per segment, given the same way; applying puts
    them after the surface's points and their pairs in the mesh's ``outlines``.
    """

    a: np.ndarray  # (k,) first node of the cut edge of each output point
    b: np.ndarray  # (k,) second node
    t: np.ndarray  # (k,) weight: point = a + t (b - a)
    triangles: np.ndarray  # (m, 3) uint32
    line_a: np.ndarray | None = None  # (2q,) the grid lines' points, as a, b, t
    line_b: np.ndarray | None = None
    line_t: np.ndarray | None = None
    #: an iso-surface's grid lines (where it crosses the cells' faces): pairs of its
    #: own points (see :func:`with_grid_lines`)
    outline_pairs: np.ndarray | None = None

    @property
    def n_points(self) -> int:
        return int(self.a.size)

    def apply(self, points: np.ndarray, point_data: dict[str, np.ndarray]) -> SurfaceMesh:
        a, b, weight = self.a, self.b, self.t
        lines = self.line_a is not None and self.line_a.size > 0
        if lines:
            a = np.concatenate([a, self.line_a])
            b = np.concatenate([b, self.line_b])
            weight = np.concatenate([weight, self.line_t])
        t = weight[:, None]
        pa = np.take(points, a, axis=0)
        cut = pa + t * (np.take(points, b, axis=0) - pa)
        del pa
        data = {}
        for name, values in point_data.items():
            va, vb = np.take(values, a, axis=0), np.take(values, b, axis=0)
            data[name] = (va + (t if va.ndim == 2 else weight) * (vb - va)).astype(np.float32)
        outlines = None
        if self.line_a is not None:  # a slice: its grid lines (none in a piece it misses)
            count = self.line_a.size
            outlines = (self.n_points + np.arange(count, dtype=np.uint32)).reshape(-1, 2)
        elif self.outline_pairs is not None:  # an iso-surface: its grid lines
            outlines = self.outline_pairs.astype(np.uint32)
        return SurfaceMesh(cut.astype(np.float32), self.triangles, data, outlines=outlines)


def plan_cell_edges(
    distance: np.ndarray, connectivity: np.ndarray, offsets: np.ndarray, types: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The grid lines where the zero level of ``distance`` (a plane) cuts the cells'
    faces: a segment per face crossed (a face two cells share once), as (a, b, t)
    with two points per segment (see :class:`CutPlan`)."""
    distance = np.asarray(distance, dtype=np.float64)
    starts = np.concatenate(([0], offsets[:-1])).astype(np.int64)
    by_size: dict[int, list[np.ndarray]] = {}
    for cell_type in np.unique(types):
        if int(cell_type) not in CELL_FACES or int(cell_type) in (VTK_QUAD, VTK_TRIANGLE):
            continue
        n_nodes, faces = CELL_FACES[int(cell_type)]  # (the cells' faces, as above)
        first = starts[types == cell_type]
        nodes = connectivity[first[:, None] + np.arange(n_nodes)]
        signs = distance[nodes]
        nodes = nodes[(signs.min(axis=1) <= 0) & (signs.max(axis=1) > 0)]
        for face in faces:
            by_size.setdefault(len(face), []).append(nodes[:, list(face)])
    found_a, found_b = [], []
    for size, groups in by_size.items():
        faces = np.concatenate(groups).astype(np.int64)
        if not len(faces):
            continue
        # a face shared by two cells once
        _, first = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
        faces = faces[np.sort(first)]
        above = distance[faces] > 0
        crossed = above != np.roll(above, -1, axis=1)  # edge e: node e to node e + 1
        two = crossed.sum(axis=1) >= 2
        faces, crossed = faces[two], crossed[two]
        if not len(faces):
            continue
        # the first two crossed edges of each face: the segment across it
        order = np.argsort(~crossed, axis=1, kind="stable")[:, :2]
        rows = np.arange(len(faces))[:, None]
        start = faces[rows, order]
        end = faces[rows, (order + 1) % size]
        found_a.append(start.ravel())
        found_b.append(end.ravel())
    if not found_a:
        none = np.zeros(0, np.int64)
        return none, none, np.zeros(0)
    a, b = np.concatenate(found_a), np.concatenate(found_b)
    da, db = distance[a], distance[b]
    return a, b, da / np.where(da == db, 1.0, da - db)


def plan_cut(
    points: np.ndarray,
    connectivity: np.ndarray,
    offsets: np.ndarray,
    types: np.ndarray,
    axis: int,
    position: float,
) -> CutPlan:
    """Plan the section of a volume mesh with the plane ``x[axis] = position``.

    Cells are split into tetrahedra and cut with marching tetrahedra. Only cells
    that cross the plane are processed, so a slice of a large grid is cheap.
    """
    distance = points[:, axis].astype(np.float64) - position
    plan = plan_level(distance, connectivity, offsets, types)
    line_a, line_b, line_t = plan_cell_edges(distance, connectivity, offsets, types)
    return replace(plan, line_a=line_a, line_b=line_b, line_t=line_t)


#: the corner nodes of each cell, by cell type, of the cell sets cut lately (a
#: volume's cells stay from output to output: gathered once, not for every cut)
_CELL_NODES: OrderedDict = OrderedDict()
_CELL_NODES_LOCK = threading.Lock()
#: at most so many bytes of them
CELL_NODES_BYTES = 512 << 20


def _cells_by_type(connectivity, offsets, types) -> list[tuple[int, tuple, np.ndarray]]:
    """(corners, split into tetrahedra, (cells, corners) nodes) for each cell type of
    a cell set that marching tetrahedra cuts; kept for the last few cell sets."""
    count = len(types)
    if count and len(connectivity) == 8 * count and len(offsets) == count:
        # hexahedra only (a structured block, a CFD grid): their nodes are the cells'
        # list itself, eight in a row; nothing gathered, nothing kept
        if int(types.min()) == VTK_HEXAHEDRON == int(types.max()) and int(offsets[-1]) == 8 * count:
            n_nodes, split = CELL_TETS[VTK_HEXAHEDRON]
            return [(n_nodes, split, connectivity.reshape(count, 8))]
    key = (id(connectivity), id(offsets), id(types), len(connectivity), len(offsets))
    with _CELL_NODES_LOCK:
        found = _CELL_NODES.get(key)
        if found is not None and found[0] is connectivity:
            _CELL_NODES.move_to_end(key)
            return found[1]
    starts = np.concatenate(([0], offsets[:-1])).astype(np.int64)
    groups = []
    for cell_type in np.unique(types):
        if int(cell_type) not in CELL_TETS:
            continue
        n_nodes, split = CELL_TETS[int(cell_type)]
        first = starts[types == cell_type]
        groups.append((n_nodes, split, connectivity[first[:, None] + np.arange(n_nodes)]))
    size = sum(g[2].nbytes for g in groups)
    with _CELL_NODES_LOCK:
        _CELL_NODES[key] = (connectivity, groups, size)  # held: its id stays its own
        while len(_CELL_NODES) > 1 and sum(v[2] for v in _CELL_NODES.values()) > CELL_NODES_BYTES:
            _CELL_NODES.popitem(last=False)
    return groups


def _some_not_all(flags: np.ndarray) -> np.ndarray:
    """For each row of booleans (cells x corners): some are set, but not all."""
    count = flags.shape[1]
    if count == 8 and flags.flags.c_contiguous:  # hexahedra: a row as one number
        row = flags.view(np.uint64).reshape(-1)
        return (row != 0) & (row != np.uint64(0x0101010101010101))
    set_ = flags.sum(axis=1, dtype=np.intp)
    return (set_ > 0) & (set_ < count)


def _same_edges(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The edges (a[i], b[i]), whichever way round, each once: (the first of each,
    for every edge which of them it is), in the order of their lower and then their
    higher point, as np.unique gives them for the edges as keys.

    Edge and position are packed into one number where they fit (the edge by its
    lower point and the difference to the higher, small in a grid) and those are
    sorted: a plain sort of numbers is several times faster than the sort that
    keeps track of the positions, which was a quarter of an iso-surface's time."""
    low, high = np.minimum(a, b), np.maximum(a, b)
    high -= low  # the difference
    span = int(high.max()) + 1
    count = low.size
    bits = max(count - 1, 1).bit_length()
    if int(low.min()) < 0 or (int(low.max()) * span + span).bit_length() + bits > 63:
        keys = low * span + high
        _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
        return first, inverse.reshape(-1)
    low *= span
    low += high
    low <<= bits
    low += np.arange(count, dtype=np.int64)
    low.sort()
    position = low & ((1 << bits) - 1)
    low >>= bits  # the keys, sorted
    new = np.empty(count, bool)
    new[0] = True
    np.not_equal(low[1:], low[:-1], out=new[1:])
    inverse = np.empty(count, np.intp)
    inverse[position] = np.cumsum(new) - 1
    return position[new], inverse


def plan_level(
    distance: np.ndarray,
    connectivity: np.ndarray,
    offsets: np.ndarray,
    types: np.ndarray,
    merge: bool = False,
) -> CutPlan:
    """Plan the surface where a field given at the points is zero (marching
    tetrahedra): a plane for slices, ``field - value`` for iso-surfaces.

    With ``merge``, a point shared by neighbouring tetrahedra (the same cut edge) is
    made once, so the surface is connected and shades smoothly.
    """
    distance = np.asarray(distance, dtype=np.float64)
    positive = distance > 0
    tets: list[np.ndarray] = []
    for _, split, nodes in _cells_by_type(connectivity, offsets, types):
        # cut: some corners above, some not (as min <= 0 < max, on booleans)
        nodes = nodes[_some_not_all(np.take(positive, nodes))]
        for tet in split:
            tets.append(nodes[:, list(tet)])
    none = np.zeros(0, np.int64)
    if not tets:
        return CutPlan(none, none, np.zeros(0), np.zeros((0, 3), np.uint32))
    tet_nodes = np.concatenate(tets).astype(np.int64, copy=False)
    above = np.take(positive, tet_nodes)
    case = above[:, 0] + (above[:, 1] << 1) + (above[:, 2] << 2) + (above[:, 3] << 3)
    del above
    # the tetrahedra by their case, each case's in their order (a stable sort of
    # small numbers; picking each of the 14 cases out went through them 14 times)
    by_case = np.take(tet_nodes, np.argsort(case.astype(np.uint8), kind="stable"), axis=0)
    ends = np.cumsum(np.bincount(case, minlength=16))
    del tet_nodes, case
    edges_a, edges_b, triangles = [], [], []
    count = 0
    for code, polygon in _CUT_CASES.items():
        chosen = by_case[ends[code - 1] : ends[code]]
        n = chosen.shape[0]
        if n == 0:
            continue
        # output point of corner c of polygon i: count + c * n + i
        for edge in polygon:
            edges_a.append(chosen[:, _TET_EDGES[edge, 0]])
            edges_b.append(chosen[:, _TET_EDGES[edge, 1]])
        index = count + np.arange(n)
        fan = [(0, 1, 2)] if len(polygon) == 3 else [(0, 1, 2), (0, 2, 3)]
        for i, j, k in fan:
            triangles.append(np.stack([index + i * n, index + j * n, index + k * n], axis=1))
        count += len(polygon) * n
    if not edges_a:
        return CutPlan(none, none, np.zeros(0), np.zeros((0, 3), np.uint32))
    a = np.concatenate(edges_a)
    b = np.concatenate(edges_b)
    triangles = np.concatenate(triangles)
    if merge and a.size:
        first, inverse = _same_edges(a, b)
        a, b = a[first], b[first]
        triangles = inverse[triangles]
        keep = (
            (triangles[:, 0] != triangles[:, 1])
            & (triangles[:, 1] != triangles[:, 2])
            & (triangles[:, 0] != triangles[:, 2])
        )
        if not keep.all():
            triangles = triangles[keep]
    da, db = distance[a], distance[b]
    denominator = np.where(da == db, 1.0, da - db)
    t = da / denominator
    return CutPlan(a, b, t, np.ascontiguousarray(triangles, dtype=np.uint32))


def orient_by_field(plan: CutPlan, points: np.ndarray, field: np.ndarray) -> CutPlan:
    """Turn every triangle of an iso-surface to face the rising field.

    Marching tetrahedra makes triangles in either winding. Averaged vertex normals
    of mixed windings cancel, and the surface shaded in dark and light speckles and
    stripes. Facing one way, they shade smoothly.
    """
    if not len(plan.triangles):
        return plan
    corners = [np.ascontiguousarray(plan.triangles[:, c], dtype=np.intp) for c in range(3)]
    # (np.take, and the sums written out: a third of the time of a[index] and
    # .sum(axis=1) on arrays of three columns)
    pa = np.take(points, plan.a, axis=0).astype(np.float64)
    along = np.take(points, plan.b, axis=0).astype(np.float64)
    along -= pa  # each cut edge, from a to b
    cut = along * plan.t[:, None]
    cut += pa
    del pa
    falling = np.take(field, plan.b) <= np.take(field, plan.a)
    np.negative(along, out=along, where=falling[:, None])  # towards the higher value
    c0 = np.take(cut, corners[0], axis=0)
    e1 = np.take(cut, corners[1], axis=0)
    e1 -= c0
    e2 = np.take(cut, corners[2], axis=0)
    e2 -= c0
    del cut, c0
    up = np.take(along, corners[0], axis=0)
    up += np.take(along, corners[1], axis=0)
    up += np.take(along, corners[2], axis=0)
    del along
    facing = (e1[:, 1] * e2[:, 2] - e1[:, 2] * e2[:, 1]) * up[:, 0]
    facing += (e1[:, 2] * e2[:, 0] - e1[:, 0] * e2[:, 2]) * up[:, 1]
    facing += (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) * up[:, 2]
    flip = facing < 0
    triangles = np.empty(plan.triangles.shape, np.uint32)
    triangles[:, 0] = plan.triangles[:, 0]
    triangles[:, 1] = np.where(flip, plan.triangles[:, 2], plan.triangles[:, 1])
    triangles[:, 2] = np.where(flip, plan.triangles[:, 1], plan.triangles[:, 2])
    return replace(plan, triangles=triangles)


def with_grid_lines(
    plan: CutPlan,
    distance: np.ndarray,
    connectivity: np.ndarray,
    offsets: np.ndarray,
    types: np.ndarray,
) -> CutPlan:
    """An iso-surface's plan (merged: one point per cut edge) with its grid lines:
    where the surface crosses the faces of the cells (:func:`plan_cell_edges`), as
    pairs of the surface's own points, so they lie on it and shade with it."""
    none = np.zeros((0, 2), np.uint32)
    if not plan.a.size:
        return replace(plan, outline_pairs=none)
    a, b, _ = plan_cell_edges(distance, connectivity, offsets, types)
    if not a.size:
        return replace(plan, outline_pairs=none)
    span = int(max(plan.a.max(), plan.b.max(), a.max(), b.max())) + 1
    own = np.minimum(plan.a, plan.b) * span + np.maximum(plan.a, plan.b)
    order = np.argsort(own)
    wanted = np.minimum(a, b) * span + np.maximum(a, b)
    at = np.searchsorted(own[order], wanted)
    at = np.minimum(at, own.size - 1)
    found = own[order][at] == wanted
    index = order[at]
    pairs = index.reshape(-1, 2)
    keep = found.reshape(-1, 2).all(axis=1) & (pairs[:, 0] != pairs[:, 1])
    pairs = np.sort(pairs[keep], axis=1)
    pairs = np.unique(pairs, axis=0) if len(pairs) else pairs
    return replace(plan, outline_pairs=pairs.astype(np.uint32))


def iso_lines(mesh: SurfaceMesh, field: np.ndarray, level: float) -> SurfaceMesh:
    """The lines on a triangle surface where ``field`` equals ``level`` (the iso-
    surface of a surface: a contour line), as segments with the point data
    interpolated along them; triangles with a missing value (NaN) and hidden
    (degenerate) ones give none."""
    triangles = np.asarray(mesh.triangles, np.int64)
    values = np.asarray(field, np.float64)
    names = list(mesh.point_data)
    empty = SurfaceMesh(
        np.zeros((0, 3), np.float32),
        np.zeros((0, 3), np.uint32),
        {n: np.zeros((0,) + np.asarray(mesh.point_data[n]).shape[1:], np.float32) for n in names},
        segments=np.zeros((0, 2), np.uint32),
    )
    if not len(triangles):
        return empty
    corner = values[triangles]
    usable = np.isfinite(corner).all(axis=1)
    usable &= ~((triangles[:, 0] == triangles[:, 1]) & (triangles[:, 1] == triangles[:, 2]))
    above = corner >= level
    count = above.sum(axis=1)
    crossing = usable & ((count == 1) | (count == 2))
    if not crossing.any():
        return empty
    t, v, a = triangles[crossing], corner[crossing], above[crossing]
    # the corner alone on its side of the level, then its two edges
    lone = np.where(a.sum(axis=1) == 1, np.argmax(a, axis=1), np.argmin(a, axis=1))
    rows = np.arange(len(t))
    i0, i1, i2 = t[rows, lone], t[rows, (lone + 1) % 3], t[rows, (lone + 2) % 3]
    v0, v1, v2 = v[rows, lone], v[rows, (lone + 1) % 3], v[rows, (lone + 2) % 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        s1 = np.nan_to_num(np.clip((level - v0) / (v1 - v0), 0.0, 1.0))
        s2 = np.nan_to_num(np.clip((level - v0) / (v2 - v0), 0.0, 1.0))
    start = (i0, i1, s1)
    end = (i0, i2, s2)

    def along(data: np.ndarray, edge) -> np.ndarray:
        a_, b_, w = edge
        data = np.asarray(data)
        w = w.reshape((-1,) + (1,) * (data.ndim - 1))
        return data[a_] + w * (data[b_].astype(np.float64) - data[a_])

    n = len(t)
    points = np.empty((2 * n, 3), np.float64)
    points[0::2] = along(mesh.points, start)
    points[1::2] = along(mesh.points, end)
    point_data = {}
    for name in names:
        data = np.asarray(mesh.point_data[name])
        joined = np.empty((2 * n,) + data.shape[1:], np.float64)
        joined[0::2] = along(data, start)
        joined[1::2] = along(data, end)
        point_data[name] = joined.astype(np.float32)
    segments = np.arange(2 * n, dtype=np.uint32).reshape(-1, 2)
    return SurfaceMesh(
        points.astype(np.float32), np.zeros((0, 3), np.uint32), point_data, segments=segments
    )


def clip_surface(
    mesh: SurfaceMesh, field: np.ndarray, level: float, keep: str, crossing=None
) -> SurfaceMesh:
    """The part of a triangle surface where ``field`` is at least (``keep`` "above")
    or at most ("below") ``level``: triangles across the level are cut on their
    edges (points and data interpolated, cut points shared by neighbours). Its
    ``outlines`` (a slice's grid lines, edges of its triangles) are kept as far as
    they reach: an outline across the level ends at the cut point of its edge.
    ``crossing(a, b)``: where the edges from points a to b (index arrays) cross, as
    t along them (default: where the field, linear along them, does)."""
    d = np.asarray(field, np.float64) - float(level)
    if keep == "below":
        d = -d
    triangles = np.asarray(mesh.triangles, np.int64)
    inside = d[triangles] >= 0
    count = inside.sum(axis=1)
    whole = triangles[count == 3]
    partial = triangles[(count == 1) | (count == 2)]
    one = count[(count == 1) | (count == 2)] == 1
    if not len(partial):
        kept, compact = np.unique(whole, return_inverse=True)
        surface = SurfaceMesh(
            mesh.points[kept],
            compact.reshape(-1, 3).astype(np.uint32),
            {name: values[kept] for name, values in mesh.point_data.items()},
        ).with_normals()
        return _with_outlines(surface, _clipped_outlines(mesh, d, crossing))
    # the odd corner first (inside of one, outside of two), the winding kept
    flags = inside[(count == 1) | (count == 2)]
    odd = np.where(one, flags.argmax(axis=1), (~flags).argmax(axis=1))
    order = (odd[:, None] + np.arange(3)) % 3
    corners = np.take_along_axis(partial, order, axis=1)
    v0, v1, v2 = corners[:, 0], corners[:, 1], corners[:, 2]
    # the cut points on the edges v0-v1 and v0-v2, each edge once
    a = np.concatenate([v0, v0])
    b = np.concatenate([v1, v2])
    low, high = np.minimum(a, b), np.maximum(a, b)
    keys, first, inverse = np.unique(
        low * (int(high.max()) + 1) + high, return_index=True, return_inverse=True
    )
    a, b = a[first], b[first]
    t = d[a] / np.where(d[a] == d[b], 1.0, d[a] - d[b])
    if crossing is not None:
        t = np.asarray(crossing(a, b), np.float64)
    n = mesh.n_points
    cut01 = n + inverse[: len(v0)]
    cut02 = n + inverse[len(v0) :]
    made = [whole]
    made.append(np.stack([v0, cut01, cut02], axis=1)[one])  # one corner inside
    two = ~one  # two corners inside: a quad, two triangles
    made.append(np.stack([cut01, v1, v2], axis=1)[two])
    made.append(np.stack([cut01, v2, cut02], axis=1)[two])
    triangles = np.concatenate(made)
    w = t[:, None]
    points = np.concatenate(
        [mesh.points, (mesh.points[a] + w * (mesh.points[b] - mesh.points[a])).astype(np.float32)]
    )
    data = {}
    for name, values in mesh.point_data.items():
        va, vb = values[a], values[b]
        mixed = va + (w if va.ndim == 2 else t) * (vb - va)
        data[name] = np.concatenate([values, mixed.astype(values.dtype)])
    kept, compact = np.unique(triangles, return_inverse=True)
    surface = SurfaceMesh(
        points[kept].astype(np.float32),
        compact.reshape(-1, 3).astype(np.uint32),
        {name: values[kept] for name, values in data.items()},
    ).with_normals()
    return _with_outlines(surface, _clipped_outlines(mesh, d, crossing))


def _clipped_outlines(mesh: SurfaceMesh, d: np.ndarray, crossing=None):
    """A surface's outlines (point pairs, e.g. a slice's grid lines) where ``d`` >= 0:
    whole, or up to where they cross 0; as points of their own (two per segment)
    with their data. None without outlines."""
    if mesh.outlines is None or not len(mesh.outlines):
        return None
    pairs = np.asarray(mesh.outlines, np.int64).reshape(-1, 2)
    da, db = d[pairs[:, 0]], d[pairs[:, 1]]
    keep = (da >= 0) | (db >= 0)
    pairs, da, db = pairs[keep], da[keep], db[keep]
    # an end outside moves to where the segment crosses: t along a -> b
    t = da / np.where(da == db, 1.0, da - db)
    across = (da >= 0) != (db >= 0)
    if crossing is not None and across.any():
        t = t.copy()
        t[across] = crossing(pairs[across, 0], pairs[across, 1])
    ta = np.where(da >= 0, 0.0, t)
    tb = np.where(db >= 0, 1.0, t)
    a, b = pairs[:, 0], pairs[:, 1]

    def along(values, w):
        va, vb = values[a], values[b]
        return va + (w[:, None] if va.ndim == 2 else w) * (vb - va)

    points = np.stack([along(mesh.points, ta), along(mesh.points, tb)], axis=1).reshape(-1, 3)
    data = {
        name: np.stack([along(v, ta), along(v, tb)], axis=1).reshape(-1, *v.shape[1:])
        for name, v in mesh.point_data.items()
    }
    return points.astype(np.float32), data


def _with_outlines(surface: SurfaceMesh, lines) -> SurfaceMesh:
    """A clipped surface with its outlines' points after its own."""
    if lines is None or not len(lines[0]):
        return surface
    points, data = lines
    n = surface.n_points
    return SurfaceMesh(
        np.concatenate([surface.points, points]).astype(np.float32),
        surface.triangles,
        {
            name: np.concatenate([v, data[name].astype(v.dtype)])
            for name, v in surface.point_data.items()
            if name in data
        },
        outlines=(n + np.arange(len(points), dtype=np.uint32)).reshape(-1, 2),
    ).with_normals()


def cut_cells(
    points: np.ndarray,
    connectivity: np.ndarray,
    offsets: np.ndarray,
    types: np.ndarray,
    point_data: dict[str, np.ndarray],
    axis: int,
    position: float,
) -> SurfaceMesh:
    """The section of a volume mesh with a plane (see :func:`plan_cut`)."""
    plan = plan_cut(points, connectivity, offsets, types, axis, position)
    return plan.apply(points, point_data)


def tubes(
    points: np.ndarray,
    segments: np.ndarray,
    radius: np.ndarray,
    point_data: dict[str, np.ndarray],
    sides: int = 8,
) -> SurfaceMesh:
    """Line segments as round tubes (rod trees, cylinders): a ring of ``sides``
    points at each end, of the radius given at that end; the end points' values
    carried to their rings."""
    segments = np.asarray(segments, dtype=np.int64).reshape(-1, 2)
    if not len(segments):
        return SurfaceMesh(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32), {})
    p = np.asarray(points, dtype=np.float64)
    a, b = p[segments[:, 0]], p[segments[:, 1]]
    axis = b - a
    length = np.linalg.norm(axis, axis=1)
    axis = axis / np.where(length > 0, length, 1.0)[:, None]
    # two directions across each segment
    helper = np.where(np.abs(axis[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    u = np.cross(axis, helper)
    u /= np.maximum(np.linalg.norm(u, axis=1), 1e-12)[:, None]
    v = np.cross(axis, u)
    angle = np.linspace(0.0, 2 * np.pi, sides, endpoint=False)
    ring = (
        np.cos(angle)[None, :, None] * u[:, None, :] + np.sin(angle)[None, :, None] * v[:, None, :]
    )
    r = np.asarray(radius, dtype=np.float64)
    ends = []
    for end, centre in ((0, a), (1, b)):
        ends.append(centre[:, None, :] + r[segments[:, end]][:, None, None] * ring)
    vertices = np.concatenate([ends[0], ends[1]], axis=1).reshape(-1, 3)  # (n * 2 sides, 3)
    n = len(segments)
    base = (np.arange(n) * 2 * sides)[:, None]
    k = np.arange(sides)[None, :]
    k2 = (k + 1) % sides
    a0, a1 = base + k, base + k2
    b0, b1 = base + sides + k, base + sides + k2
    triangles = np.concatenate(
        [
            np.stack([a0, a1, b1], axis=-1).reshape(-1, 3),
            np.stack([a0, b1, b0], axis=-1).reshape(-1, 3),
        ]
    )
    data = {}
    for name, values in point_data.items():
        values = np.asarray(values)
        at_end = [
            np.repeat(values[segments[:, end]], sides, axis=0).reshape(n, sides, *values.shape[1:])
            for end in (0, 1)
        ]
        data[name] = np.concatenate(at_end, axis=1).reshape(n * 2 * sides, *values.shape[1:])
    mesh = SurfaceMesh(vertices.astype(np.float32), triangles.astype(np.uint32), data)
    return mesh.with_normals()
