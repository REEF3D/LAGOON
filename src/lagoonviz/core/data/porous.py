# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""REEF3D's porous structures (VRANS, ctrl.txt) as surfaces, layer by layer: CFD's and NHFLOW's.

REEF3D::CFD gives every porous structure its own material on its line
(vrans_f::structure_cell)::

    B 270 xs xe ys ye zs ze     n d50 α β    box
    B 274 xc yc zs ze r         n d50 α β    vertical cylinder
    B 281 xs xe ys ye zs ze     n d50 α β    wedge along x: the top from zs at xs to ze at xe
    B 282 xs xe ys ye zs ze     n d50 α β    wedge along y
    B 291 xs xe ys ye zs ze d   n d50 α β    plate along x: the band d thick above that line

and sets the cells of each in that order, the boxes first, then the cylinders, the
wedges and the plates, each command's lines one after the other: where structures
overlap, the later one's material holds. A rubble mound breakwater is set up so:
the armour layer's outline first, the filter inside it, the core inside that.

Each structure is drawn as what is left of it in the flow (:func:`porous_mesh`):
its faces without the parts inside a later structure, so the layers lie side by
side as REEF3D's cells have them (a flume's side shows armour, filter and core as
bands) instead of one inside the other. Its outline is its edges, without the
parts inside a later structure: where one layer ends and the next begins. The
points carry the material: ``porosity`` (n), ``d50`` (m) and ``layer`` (the
materials numbered in the order they first appear, from 1).

**NHFLOW** (:func:`nhflow_mesh`) makes one porous body of its shapes (B 210 box,
B 212 cylinder along y, B 213 vertical cylinder, B 214 jacket member, B 215 sphere,
B 217 - B 219 wedges; nhflow_geometry::objects_vrans) and gives it layers by the
depth below its exposed surface (nhflow_geometry_layer.cpp, vrans_nhflow.cpp)::

    B 201 n d50 α β            the core
    B 202 t n d50 α β          a layer t thick, the first the outermost (armour)
    B 203 1                    faces resting on the bed expose nothing (default)
    B 230 1                    solid.stl a part of the body too (placed by A 591 - A 593)

The exposed surface is the body's outside without its faces on the domain's sides,
without the faces between its shapes, in 2D without the y-ends, and (B 203 1)
without the faces facing down onto the bed. A body that is the same at every y (a
breakwater's trunk: boxes, wedges and cylinders across y over one y-range, its ends
not exposed) shows its layers on its ends; another, only its outside (the armour:
depth 0). REEF3D blends the materials over B 209 cells at each layer's boundary;
LAGOON draws the boundary where the blend is half way. The STL (B 230, closed, any
shape) joins the body: its faces without what a shape covers, the shapes' faces
without what lies in it (a face partly in it is kept or left out whole, by its
middle), coloured by their depth like the rest.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lagoonviz.core.data import origin
from lagoonviz.core.data.mesh import SurfaceMesh

log = logging.getLogger(__name__)

#: segments around a cylinder
SEGMENTS = 48
#: edges between faces turned less than this are no edges (a cylinder's side)
SMOOTH_DEGREES = 25.0
#: REEF3D's order of the commands (vrans_f::structure_cell) and their shape values
COMMANDS = {270: 6, 274: 5, 281: 6, 282: 6, 291: 7}
#: the material values after the shape: porosity, d50, alpha, beta
MATERIAL = 4


@dataclass(frozen=True)
class Porous:
    """A porous structure of ctrl.txt: its command, shape values and material."""

    code: int
    shape: tuple[float, ...]
    porosity: float
    d50: float
    alpha: float
    beta: float

    @property
    def material(self) -> tuple[float, float, float, float]:
        return (self.porosity, self.d50, self.alpha, self.beta)

    def label(self) -> str:
        return f"B {self.code}: n {self.porosity:g}, d50 {self.d50:g} m"


def read_porous(ctrl: str | Path) -> list[Porous]:
    """The porous structures of a CFD ctrl.txt (B 270 - B 291), in REEF3D's order:
    by command (:data:`COMMANDS`), each command's lines in the file's order. An
    empty list for another module's ctrl.txt (A 10 not 6)."""
    try:
        text = Path(ctrl).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    found: dict[int, list[Porous]] = {code: [] for code in COMMANDS}
    module = None
    for line in text.splitlines():
        words = line.split("//")[0].split()
        if len(words) < 3:
            continue
        try:
            code = int(words[1])
            values = [float(w) for w in words[2:]]
        except ValueError:
            continue
        if words[0] == "A" and code == 10:
            module = int(values[0])
        if words[0] != "B" or code not in COMMANDS:
            continue
        n = COMMANDS[code]
        if len(values) < n + MATERIAL:
            log.info("%s: B %d with %d values, not drawn", ctrl, code, len(values))
            continue
        shape, material = values[:n], values[n : n + MATERIAL]
        found[code].append(Porous(code, tuple(shape), *material))
    if module is not None and module != 6:
        return []
    return [structure for code in COMMANDS for structure in found[code]]


def find_porous(case_dir: str | Path) -> Path | None:
    """A case's ctrl.txt if it sets up porous structures (CFD or NHFLOW), else None."""
    ctrl = Path(case_dir) / "ctrl.txt"
    if not ctrl.is_file():
        return None
    return ctrl if read_porous(ctrl) or read_nhflow_porous(ctrl) is not None else None


# ======================================================================== shapes
def corners(structure: Porous) -> np.ndarray:
    """The corners of a structure (each is convex), as REEF3D fills it."""
    v = structure.shape
    if structure.code == 270:
        xs, xe, ys, ye, zs, ze = v
        return np.array([(x, y, z) for x in (xs, xe) for y in (ys, ye) for z in (zs, ze)])
    if structure.code == 274:
        xc, yc, zs, ze, r = v
        phi = np.linspace(0.0, 2.0 * math.pi, SEGMENTS, endpoint=False)
        ring = np.stack([xc + r * np.cos(phi), yc + r * np.sin(phi)], axis=1)
        return np.concatenate([np.column_stack([ring, np.full(SEGMENTS, z)]) for z in (zs, ze)])
    xs, xe, ys, ye, zs, ze = v[:6]
    if structure.code == 282:  # along y: the top from zs at ys to ze at ye
        low = min(zs, ze)
        section = [(ys, low), (ye, low), (ye, ze), (ys, zs)]
        return np.array([(x, a, b) for a, b in section for x in (xs, xe)])
    if structure.code == 281:
        low = min(zs, ze)
        section = [(xs, low), (xe, low), (xe, ze), (xs, zs)]
    else:  # 291: the band d thick above the line from (xs, zs) to (xe, ze)
        d = v[6]
        section = [(xs, zs), (xe, ze), (xe, ze + d), (xs, zs + d)]
    return np.array([(a, y, b) for a, b in section for y in (ys, ye)])


@dataclass
class Convex:
    """A convex solid: its faces (rings of corners, facing out) and the planes they
    lie in (outward normal n, offset d: inside where n · x <= d)."""

    faces: list[np.ndarray]
    normals: np.ndarray
    offsets: np.ndarray
    low: np.ndarray
    high: np.ndarray

    @classmethod
    def hull(cls, points: np.ndarray) -> Convex | None:
        """The convex hull of corners; None when they span no volume."""
        from scipy.spatial import ConvexHull, QhullError

        points = np.unique(np.round(np.asarray(points, np.float64), 12), axis=0)
        try:
            hull = ConvexHull(points)
        except (QhullError, ValueError):
            return None
        scale = max(float(np.ptp(points, axis=0).max()), 1e-12)
        planes: dict[tuple, list[int]] = {}
        for simplex, equation in zip(hull.simplices, hull.equations, strict=True):
            key = tuple(np.round(equation[:3], 6)) + (round(float(equation[3]) / scale, 6),)
            planes.setdefault(key, []).extend(int(i) for i in simplex)
        faces, normals, offsets = [], [], []
        for key, indices in planes.items():
            normal = np.array(key[:3], np.float64)
            normal /= np.linalg.norm(normal)
            ring = _ordered(points[sorted(set(indices))], normal)
            faces.append(ring)
            normals.append(normal)
            offsets.append(float(np.mean(ring @ normal)))
        return cls(faces, np.array(normals), np.array(offsets), points.min(0), points.max(0))

    def edges(self) -> list[np.ndarray]:
        """Its edges (pairs of points): where two faces meet at an angle."""
        found: dict[tuple, list] = {}
        for ring, normal in zip(self.faces, self.normals, strict=True):
            for a, b in zip(ring, np.roll(ring, -1, axis=0), strict=True):
                key = tuple(sorted((tuple(np.round(a, 9)), tuple(np.round(b, 9)))))
                found.setdefault(key, [a, b, []])[2].append(normal)
        smooth = math.cos(math.radians(SMOOTH_DEGREES))
        edges = []
        for a, b, normals in found.values():
            if len(normals) == 2 and float(normals[0] @ normals[1]) > smooth:
                continue
            edges.append(np.array([a, b]))
        return edges


def _ordered(points: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """The corners of a flat convex polygon in turn, facing ``normal``."""
    centre = points.mean(axis=0)
    u = points[0] - centre
    if np.linalg.norm(u) < 1e-15:
        u = points[-1] - centre
    u /= max(np.linalg.norm(u), 1e-300)
    v = np.cross(normal, u)
    angle = np.arctan2((points - centre) @ v, (points - centre) @ u)
    return points[np.argsort(angle)]


def _clip(ring: np.ndarray, distance: np.ndarray, keep_below: bool) -> np.ndarray:
    """A convex polygon cut where ``distance`` (at its corners) is 0: the part below
    (``keep_below``) or above."""
    s = distance if keep_below else -distance
    out = []
    count = len(ring)
    for k in range(count):
        a, b = ring[k], ring[(k + 1) % count]
        sa, sb = s[k], s[(k + 1) % count]
        if sa <= 0.0:
            out.append(a)
        if (sa < 0.0 < sb) or (sb < 0.0 < sa):
            out.append(a + (b - a) * (sa / (sa - sb)))
    return np.array(out) if len(out) >= 3 else np.zeros((0, 3))


def _area(ring: np.ndarray) -> float:
    if len(ring) < 3:
        return 0.0
    total = np.zeros(3)
    for k in range(1, len(ring) - 1):
        total += np.cross(ring[k] - ring[0], ring[k + 1] - ring[0])
    return 0.5 * float(np.linalg.norm(total))


def without(ring: np.ndarray, solid: Convex, tol: float) -> list[np.ndarray]:
    """A flat convex polygon without its part in a convex solid (its faces count as
    inside): the convex pieces left."""
    if (ring.min(axis=0) > solid.high + tol).any() or (ring.max(axis=0) < solid.low - tol).any():
        return [ring]
    pieces = []
    rest = ring
    for normal, offset in zip(solid.normals, solid.offsets, strict=True):
        distance = rest @ normal - (offset + tol)
        if (distance <= 0.0).all():
            continue
        outside = _clip(rest, distance, keep_below=False)
        if _area(outside) > tol * tol:
            pieces.append(outside)
        rest = _clip(rest, distance, keep_below=True)
        if _area(rest) <= tol * tol:
            return pieces
    return pieces  # the rest lies in the solid


def _crossings(a: np.ndarray, b: np.ndarray, solid: Convex, tol: float) -> list[float]:
    """Where a segment (a + t (b - a), t in 0 - 1) enters and leaves a convex solid."""
    t0, t1 = 0.0, 1.0
    for normal, offset in zip(solid.normals, solid.offsets, strict=True):
        sa = float(a @ normal) - offset - tol
        sb = float(b @ normal) - offset - tol
        if sa > 0.0 and sb > 0.0:
            return []
        if sa > 0.0 or sb > 0.0:
            t = sa / (sa - sb)
            if sa > 0.0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
    return [t for t in (t0, t1) if 0.0 < t < 1.0] if t0 < t1 else []


class Layers:
    """Which material (layer, from 1; 0: none) REEF3D gives a point: the last of
    the structures holding it."""

    #: directions round an edge it is looked at in (see :meth:`is_edge`)
    AROUND = 24

    def __init__(self, solids: list[tuple[int, Convex]], reach: float) -> None:
        self.solids = solids
        self.reach = reach
        angle = (np.arange(self.AROUND) + 0.5) * 2.0 * math.pi / self.AROUND
        self.circle = np.stack([np.cos(angle), np.sin(angle)], axis=1)

    def at(self, points: np.ndarray) -> np.ndarray:
        found = np.zeros(len(points), np.int64)
        for layer, solid in self.solids:
            inside = ((points @ solid.normals.T) < solid.offsets).all(axis=1)
            found[inside] = layer
        return found

    def is_edge(self, point: np.ndarray, direction: np.ndarray) -> bool:
        """Whether a line through ``point`` along ``direction`` is an edge of the
        layers there: where the layers round it are not those of a plain face (one
        layer on one side of a flat face, another or none on the other) or of the
        inside of one layer."""
        direction = direction / max(float(np.linalg.norm(direction)), 1e-300)
        helper = np.array([1.0, 0.0, 0.0]) if abs(direction[0]) < 0.9 else np.array([0, 1.0, 0])
        u = np.cross(direction, helper)
        u /= np.linalg.norm(u)
        w = np.cross(direction, u)
        around = point + self.reach * (self.circle[:, :1] * u + self.circle[:, 1:] * w)
        labels = self.at(around)
        changes = np.flatnonzero(labels != np.roll(labels, 1))
        if not len(changes):
            return False
        flat = len(changes) == 2 and changes[1] - changes[0] == self.AROUND // 2
        return not flat


# ======================================================================== mesh
def porous_mesh(structures: list[Porous], where: origin.Origin = origin.NONE) -> SurfaceMesh:
    """The structures as REEF3D fills its cells with them (module doc): triangles,
    three points each; ``outlines`` their edges (points of their own, after the
    triangles'); ``porosity``, ``d50`` and ``layer`` at every point."""
    solids = [(s, Convex.hull(corners(s))) for s in structures]
    solids = [(s, c) for s, c in solids if c is not None]
    if not solids:
        return _assembled([], [], [])
    extent = np.ptp(np.concatenate([np.array([c.low, c.high]) for _, c in solids]), axis=0).max()
    tol = 1e-7 * max(float(extent), 1e-9)
    layers: dict[tuple, int] = {}
    numbered = [layers.setdefault(s.material, len(layers) + 1) for s, _ in solids]
    # each layer's edges: where it meets another, a corner of it (not where two
    # structures of the same material meet, e.g. a crest's box and a slope's wedge)
    near = neighbours([c for _, c in solids], 40.0 * tol)  # (all a structure can touch)
    triangles, lines, values = [], [], []
    for number, (structure, solid) in enumerate(solids):
        layer = numbered[number]
        later = [solids[j][1] for j in near[number] if j > number]
        # the materials round its edges: it and those it touches, in REEF3D's order
        close = sorted([number, *near[number]])
        layers = Layers([(numbered[j], solids[j][1]) for j in close], 20.0 * tol)
        value = (structure.porosity, structure.d50, float(layer))
        for ring in solid.faces:
            pieces = [ring]
            for other in later:
                pieces = [p for piece in pieces for p in without(piece, other, tol)]
            for piece in pieces:
                for k in range(1, len(piece) - 1):
                    triangles.append((piece[0], piece[k], piece[k + 1]))
                    values.append(value)
        for a, b in solid.edges():
            crossed = (t for j in close for t in _crossings(a, b, solids[j][1], tol))
            cuts = sorted({0.0, 1.0, *crossed})
            for t0, t1 in zip(cuts[:-1], cuts[1:], strict=False):
                if (t1 - t0) * float(np.linalg.norm(b - a)) <= 100.0 * tol:
                    continue  # (a sliver where two cuts lie a rounding apart)
                p, q = a + t0 * (b - a), a + t1 * (b - a)
                if layers.is_edge(0.5 * (p + q), b - a):
                    lines.append((p, q, value))
    return _assembled(triangles, values, _merged(lines, tol), where)


def _assembled(
    triangles: list, values: list, lines: list, where: origin.Origin = origin.NONE
) -> SurfaceMesh:
    """Triangles (three corners each) with their (porosity, d50, layer), and
    outlines (two ends and their values) as one surface."""
    if not triangles:
        return SurfaceMesh(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32), {})
    faces = np.asarray(triangles, np.float64).reshape(-1, 3)
    ends = np.array([[p, q] for p, q, _ in lines], np.float64).reshape(-1, 3)
    per_point = np.concatenate(
        [np.repeat(np.asarray(values, np.float64).reshape(-1, 3), 3, axis=0),
         np.repeat(np.array([v for _, _, v in lines], np.float64).reshape(-1, 3), 2, axis=0)]
    )  # fmt: skip
    points = where.points(np.concatenate([faces, ends])).astype(np.float32)
    first = len(faces)
    data = {
        name: per_point[:, k].astype(np.float32)
        for k, name in enumerate(("porosity", "d50", "layer"))
    }
    mesh = SurfaceMesh(
        points=points,
        triangles=np.arange(first, dtype=np.uint32).reshape(-1, 3),
        point_data=data,
        outlines=(first + np.arange(len(ends), dtype=np.uint32)).reshape(-1, 2),
    )
    return mesh.with_normals()


def _merged(lines: list[tuple], tol: float) -> list[tuple]:
    """Segments on one line that overlap as one (an edge of two structures, each
    cut elsewhere: drawn once)."""
    groups: dict[tuple, list] = {}
    for p, q, value in lines:
        if float(np.linalg.norm(q - p)) <= tol:
            continue
        d = q - p
        d = d / np.linalg.norm(d)
        k = int(np.argmax(np.abs(d)))
        if d[k] < 0:
            d = -d
        foot = p - (p @ d) * d
        digits = max(int(-math.log10(max(tol, 1e-300))) - 1, 0)
        key = (*np.round(d, 6), *np.round(foot, digits))
        groups.setdefault(key, []).append((float(p @ d), float(q @ d), d, foot, value))
    merged = []
    for parts in groups.values():
        spans = sorted(
            ((min(a, b), max(a, b), d, foot, v) for a, b, d, foot, v in parts),
            key=lambda span: span[:2],
        )
        start, end, d, foot, value = spans[0]
        for a, b, *_ in spans[1:]:
            if a <= end + tol:
                end = max(end, b)
                continue
            merged.append((foot + start * d, foot + end * d, value))
            start, end = a, b
        merged.append((foot + start * d, foot + end * d, value))
    return merged


def porous_from_ctrl(ctrl: str | Path) -> SurfaceMesh:
    """The porous structures of a case's ctrl.txt as a surface: CFD's
    (:func:`porous_mesh`) or NHFLOW's (:func:`nhflow_mesh`, with the domain, the
    cell size and 2D or not of the case's control.txt)."""
    structures = read_porous(ctrl)
    if structures:
        return porous_mesh(structures, origin.of(ctrl))
    nhflow = read_nhflow_porous(ctrl)
    if nhflow is None:
        return _assembled([], [], [])
    from lagoonviz.core.data.setup import read_setup

    setup = read_setup(Path(ctrl).parent)
    spacing = setup.spacing
    dx = spacing[0] if spacing else None
    return nhflow_mesh(nhflow, setup.domain, setup.two_d, dx, origin.of(ctrl))


# ======================================================================== NHFLOW
#: NHFLOW's porous shapes in its order (objects_vrans) and their values
NHFLOW_COMMANDS = {210: 6, 212: 5, 213: 5, 214: 8, 215: 4, 217: 6, 218: 6, 219: 6}
#: the same shapes as NHFLOW's direct forcing solids (forcing.SHAPES)
_AS_FORCING = {210: 581, 212: 583, 213: 584, 214: 585, 215: 586, 217: 587, 218: 588, 219: 589}
#: shapes the same at every y (their section across x and z): box, cylinder along y,
#: wedges across x; and where their y-range is in their values
_ALONG_Y = {210: 2, 212: 2, 217: 2, 219: 2}


@dataclass(frozen=True)
class NhflowPorous:
    """NHFLOW's porous body (module doc): its shapes, its core's material (B 201),
    its layers from the outside in (B 202: t, n, d50, α, β), B 203 and B 209."""

    shapes: tuple[tuple[int, tuple[float, ...]], ...]
    core: tuple[float, float, float, float]
    layers: tuple[tuple[float, float, float, float, float], ...] = ()
    on_bed: bool = True
    heaviside: float = 1.1
    #: B 230 1: the triangles of solid.stl as REEF3D places them (n, 3, 3), or None
    stl: np.ndarray | None = field(default=None, compare=False, repr=False)

    def materials(self) -> list[tuple[float, float, float]]:
        """(porosity, d50, layer) of the layers from the outside in, the core last."""
        found = [(n, d50, float(k + 1)) for k, (_, n, d50, _, _) in enumerate(self.layers)]
        return [*found, (self.core[0], self.core[1], float(len(self.layers) + 1))]

    def depths(self) -> list[float]:
        """The depth of each layer's inner boundary below the exposed surface."""
        total, found = 0.0, []
        for layer in self.layers:
            total += max(layer[0], 0.0)
            found.append(total)
        return found

    def layer_at(self, depth: np.ndarray) -> np.ndarray:
        """The number of the layer (from 1; the core last) at depths below the surface."""
        bounds = [t for t, (thick, *_) in zip(self.depths(), self.layers, strict=True) if thick > 0]
        number = [k + 1 for k, (thick, *_) in enumerate(self.layers) if thick > 0]
        found = np.full(np.shape(depth), len(self.layers) + 1, np.int64)
        for bound, k in reversed(list(zip(bounds, number, strict=True))):
            found[np.asarray(depth) < bound] = k
        return found


def read_nhflow_porous(ctrl: str | Path) -> NhflowPorous | None:
    """NHFLOW's porous body of a ctrl.txt (A 10 5, shapes B 210 - B 219, solid.stl by
    B 230 and B 201); None for another module or without them."""
    try:
        text = Path(ctrl).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    module, core, on_bed, heaviside, with_stl = None, None, True, 1.1, False
    shapes: dict[int, list] = {code: [] for code in NHFLOW_COMMANDS}
    layers = []
    for line in text.splitlines():
        words = line.split("//")[0].split()
        if len(words) < 3:
            continue
        try:
            code = int(words[1])
            values = [float(w) for w in words[2:]]
        except ValueError:
            continue
        if words[0] == "A" and code == 10:
            module = int(values[0])
        if words[0] != "B":
            continue
        if code == 201 and len(values) >= 4:
            core = tuple(values[:4])
        elif code == 202 and len(values) >= 5:
            layers.append(tuple(values[:5]))
        elif code == 203:
            on_bed = int(values[0]) == 1
        elif code == 209:
            heaviside = values[0]
        elif code == 230:
            with_stl = int(values[0]) == 1
        elif code in NHFLOW_COMMANDS and len(values) >= NHFLOW_COMMANDS[code]:
            shapes[code].append(tuple(values[: NHFLOW_COMMANDS[code]]))
    ordered = tuple((code, v) for code in NHFLOW_COMMANDS for v in shapes[code])
    stl = None
    if module == 5 and with_stl:
        from lagoonviz.core.data.forcing import stl_placed

        try:
            stl = stl_placed(Path(ctrl))
        except (OSError, ValueError) as error:
            log.warning("%s: B 230 1, but solid.stl not read: %s", ctrl, error)
        if stl is not None and not len(stl):
            stl = None
    if module != 5 or not (ordered or stl is not None):
        return None
    if core is None:  # REEF3D without B 201: n = 1, no porous media
        core = (1.0, 0.01, 0.0, 0.0)
    return NhflowPorous(ordered, core, tuple(layers), on_bed, heaviside, stl)


def _nhflow_corners(code: int, values: tuple[float, ...]) -> np.ndarray:
    from lagoonviz.core.data.forcing import SHAPES

    triangles = SHAPES[_AS_FORCING[code]][1](list(values))
    return np.asarray(triangles, np.float64).reshape(-1, 3)


def _inside(solid: Convex, point: np.ndarray, tol: float) -> bool:
    return bool((solid.normals @ point <= solid.offsets + tol).all())


def distance_to_triangles(
    points: np.ndarray, triangles: np.ndarray, limit: float | None = None
) -> np.ndarray:
    """The distance of each point (n, 3) to the nearest of the triangles (m, 3, 3).
    ``limit``: only distances up to it are needed; a point farther from every
    triangle gets inf.

    Exact, and quick for many of both: a first guess from the triangles whose
    middles are nearest, then only the triangles that could be nearer than it
    (their middle within the guess plus their size), looked up by size class, so
    a fine STL beside large shapes is not searched with the large ones' reach."""
    from scipy.spatial import cKDTree

    points = np.asarray(points, np.float64).reshape(-1, 3)
    triangles = np.asarray(triangles, np.float64).reshape(-1, 3, 3)
    best = np.full(len(points), np.inf)
    if not len(points) or not len(triangles):
        return best
    centres = triangles.mean(axis=1)
    size = np.linalg.norm(triangles - centres[:, None, :], axis=2).max(axis=1)
    # the first guess: the nearest few middles
    k = min(8, len(triangles))
    _, guess = cKDTree(centres).query(points, k)
    guess = np.asarray(guess).reshape(len(points), k)
    for column in guess.T:
        best = np.minimum(best, _to_triangles(points, triangles[column]))
    bound = best if limit is None else np.minimum(best, limit)
    # then the triangles that could be nearer, size class by size class
    smallest = max(float(size.min()), 1e-12 * max(float(size.max()), 1e-300))
    classes = np.floor(np.log2(np.maximum(size, smallest) / smallest)).astype(np.int64)
    for number in np.unique(classes):
        members = np.flatnonzero(classes == number)
        tree = cKDTree(centres[members])
        reach = bound + float(size[members].max())
        for start in range(0, len(points), 20_000):
            stop = min(start + 20_000, len(points))
            found = tree.query_ball_point(points[start:stop], reach[start:stop])
            sizes = np.fromiter((len(f) for f in found), np.int64, len(found))
            if not sizes.sum():
                continue
            near = members[np.concatenate([np.asarray(f, np.int64) for f in found if len(f)])]
            which = np.repeat(np.arange(start, stop), sizes)
            for first in range(0, len(near), 1_000_000):
                part = slice(first, first + 1_000_000)
                d = _to_triangles(points[which[part]], triangles[near[part]])
                np.minimum.at(best, which[part], d)
    if limit is not None:
        best[best > limit] = np.inf
    return best


def _to_triangles(p: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Distances of points (k, 3) to triangles (k, 3, 3), pair by pair (the closest
    point by its regions; a degenerate triangle by its edges)."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    area = np.einsum("ij,ij->i", normal, normal)
    w = p - a
    d00 = np.einsum("ij,ij->i", ab, ab)
    d01 = np.einsum("ij,ij->i", ab, ac)
    d11 = np.einsum("ij,ij->i", ac, ac)
    d20 = np.einsum("ij,ij->i", w, ab)
    d21 = np.einsum("ij,ij->i", w, ac)
    denom = d00 * d11 - d01 * d01
    flat = area < 1e-30
    safe = np.where(flat | (denom == 0.0), 1.0, denom)
    v = (d11 * d20 - d01 * d21) / safe
    u = (d00 * d21 - d01 * d20) / safe
    inside = ~flat & (v >= 0) & (u >= 0) & (v + u <= 1)
    plane = np.abs(np.einsum("ij,ij->i", w, normal)) / np.sqrt(np.where(flat, 1.0, area))
    edges = np.minimum(
        np.minimum(_to_segments(p, a, b), _to_segments(p, b, c)), _to_segments(p, a, c)
    )
    return np.where(inside, plane, edges)


def _to_segments(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distances of points to segments, pair by pair."""
    d = b - a
    length = np.einsum("ij,ij->i", d, d)
    t = np.clip(np.einsum("ij,ij->i", p - a, d) / np.maximum(length, 1e-300), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * d), axis=1)


def _to_segment(p: np.ndarray, a, b) -> np.ndarray:
    d = b - a
    t = np.clip((p - a) @ d / max(float(d @ d), 1e-300), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * d), axis=1)


def neighbours(solids: list[Convex], margin: float) -> list[np.ndarray]:
    """For each solid, the others whose boxes come within ``margin`` of its box (in
    order): the only ones it can touch. A harbour's moles are hundreds of shapes,
    each touching a few; every shape against every other took minutes."""
    low = np.array([c.low for c in solids]) - margin
    high = np.array([c.high for c in solids]) + margin
    found = []
    for i in range(len(solids)):
        touch = (low <= high[i]).all(axis=1) & (high >= low[i]).all(axis=1)
        touch[i] = False
        found.append(np.flatnonzero(touch))
    return found


def nhflow_mesh(
    porous: NhflowPorous,
    domain: tuple | None = None,
    two_d: bool = False,
    dx: float | None = None,
    where: origin.Origin = origin.NONE,
) -> SurfaceMesh:
    """NHFLOW's porous body as a surface, coloured by its layers (module doc):
    ``domain`` (xs, xe, ys, ye, zs, ze) and ``dx`` the case's (the faces on the
    domain's sides and on the bed expose nothing), ``two_d`` a 2D case (no y-ends)."""
    from lagoonviz.core.data.mesh import inside_mesh

    shapes = [(code, v, Convex.hull(_nhflow_corners(code, v))) for code, v in porous.shapes]
    shapes = [(code, v, c) for code, v, c in shapes if c is not None]
    stl = _closed_stl(porous.stl)
    if not shapes and stl is None:
        return _assembled([], [], [])
    solids = [c for *_, c in shapes]
    boxes = [(c.low, c.high) for c in solids]
    if stl is not None:
        boxes.append((stl.reshape(-1, 3).min(axis=0), stl.reshape(-1, 3).max(axis=0)))
    low = np.min([b[0] for b in boxes], axis=0)
    high = np.max([b[1] for b in boxes], axis=0)
    extent = max(float(np.ptp(np.array([low, high]), axis=0).max()), 1e-9)
    tol = 1e-7 * extent
    step = 1e-4 * extent  # off a face, to see what is beyond it
    near = neighbours(solids, step + 2.0 * tol) if solids else []  # (all a shape can touch)
    # the body's outside: each shape's faces without what a later shape covers and
    # without those between two shapes
    outside = []  # (ring, outward normal)
    for i, solid in enumerate(solids):
        later = [solids[j] for j in near[i] if j > i]
        others = [solids[j] for j in near[i]]
        for ring, normal in zip(solid.faces, solid.normals, strict=True):
            parts = [ring]
            for other in later:
                parts = [q for part in parts for q in without(part, other, tol)]
            for part in parts:
                beyond = part.mean(axis=0) + step * normal
                if any(_inside(o, beyond, tol) for o in others):
                    continue
                outside.append((part, normal))
    # the STL's faces that no shape touches: kept as arrays (an STL has many)
    plain, plain_normals = np.zeros((0, 3, 3)), np.zeros((0, 3))
    if stl is not None:  # without what lies in the STL; and the STL's own faces
        if outside:
            beyond = np.array([r.mean(axis=0) + step * n for r, n in outside])
            hidden = inside_mesh(beyond, stl)
            outside = [f for f, inside in zip(outside, hidden, strict=True) if not inside]
        cut, plain, plain_normals = _stl_outside(stl, solids, step, tol)
        outside += cut
    bed = domain[4] if domain is not None else float(low[2])
    bed_tol = max(porous.heaviside * (dx or 0.0), 1e3 * tol)

    def exposed(middle: np.ndarray, normal: np.ndarray, lowest: np.ndarray) -> np.ndarray:
        """Which faces (their middles, normals, lowest corners) expose the body."""
        beyond = middle + step * normal
        found = np.ones(len(middle), bool)
        if domain is not None:
            found &= (beyond[:, 0] >= domain[0]) & (beyond[:, 0] <= domain[1])
            if not two_d:
                found &= (beyond[:, 1] >= domain[2]) & (beyond[:, 1] <= domain[3])
        if two_d:
            found &= np.abs(normal[:, 1]) <= 0.9
        down = normal[:, 2] < -math.sqrt(0.5)
        return found & ~(porous.on_bed & down & (lowest <= bed + bed_tol))

    def facts(faces: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not faces:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
        middle = np.array([r.mean(axis=0) for r, _ in faces])
        normal = np.array([n for _, n in faces])
        return middle, normal, np.array([r[:, 2].min() for r, _ in faces])

    open_mask = exposed(*facts(outside))
    plain_open = exposed(plain.mean(axis=1), plain_normals, plain[:, :, 2].min(axis=1))
    open_ = [face for face, shown in zip(outside, open_mask, strict=True) if shown]
    surface = np.concatenate(
        [
            np.array(
                [(r[0], r[k], r[k + 1]) for r, _ in open_ for k in range(1, len(r) - 1)],
                np.float64,
            ).reshape(-1, 3, 3),
            plain[plain_open],
        ]
    )

    # only depths up to the core's boundary matter (deeper is core): measured only
    # that far (every face against every exposed triangle took minutes)
    reach = 2.0 * max(porous.depths(), default=0.0) + 1e3 * tol

    def depth(points: np.ndarray) -> np.ndarray:
        if not len(surface):  # nothing exposed: REEF3D gives the body its core
            return np.full(len(points), np.inf)
        return distance_to_triangles(points, surface, limit=reach)

    materials = porous.materials()
    triangles, values, lines = [], [], []

    def add(ring: np.ndarray, layer: int) -> None:
        value = materials[layer - 1]
        for k in range(1, len(ring) - 1):
            triangles.append((ring[0], ring[k], ring[k + 1]))
            values.append(value)

    ys = {v[_ALONG_Y[code]] for code, v, _ in shapes if code in _ALONG_Y}
    ye = {v[_ALONG_Y[code] + 1] for code, v, _ in shapes if code in _ALONG_Y}
    trunk = (
        stl is None
        and all(code in _ALONG_Y for code, *_ in shapes)
        and len(ys) == 1
        and len(ye) == 1
        and not any(abs(n[1]) > 0.9 for _, n in open_)  # its ends expose nothing
    )
    # each face's layer by its depth: 0 on the exposed surface (the outermost layer),
    # measured for the others (on the bed, at the domain's sides)
    outermost = int(porous.layer_at(np.zeros(1))[0])

    def layers(middle: np.ndarray, normal: np.ndarray, shown: np.ndarray) -> np.ndarray:
        found = np.full(len(middle), outermost, np.int64)
        hidden = np.flatnonzero(~shown)
        if len(hidden):
            inner = middle[hidden] - 1e3 * tol * normal[hidden]
            found[hidden] = porous.layer_at(depth(inner))
        return found

    keep = [k for k, (_, n) in enumerate(outside) if not (trunk and abs(n[1]) > 0.9)]
    faces = [outside[k] for k in keep]  # (a trunk's ends: below)
    if faces:
        middle, normal, _ = facts(faces)
        for (ring, _), layer in zip(faces, layers(middle, normal, open_mask[keep]), strict=True):
            add(ring, int(layer))
    if len(plain):
        found = layers(plain.mean(axis=1), plain_normals, plain_open)
        triangles.extend(plain)
        values.extend(materials[layer - 1] for layer in found)
    # the body's edges (where its outside bends, not where two shapes meet)
    for i, solid in enumerate(solids):
        close = [solid, *(solids[j] for j in near[i])]
        round_it = Layers([(1, c) for c in close], 20.0 * tol)
        for a, b in solid.edges():
            cuts = sorted({0.0, 1.0, *(t for c in close for t in _crossings(a, b, c, tol))})
            for t0, t1 in zip(cuts[:-1], cuts[1:], strict=False):
                if (t1 - t0) * float(np.linalg.norm(b - a)) <= 100.0 * tol:
                    continue
                p, q = a + t0 * (b - a), a + t1 * (b - a)
                if round_it.is_edge(0.5 * (p + q), b - a):
                    lines.append((p, q, materials[0]))
    if stl is not None:  # the shapes' edges in the STL are none; the STL's own
        if lines:
            middles = np.array([0.5 * (p + q) for p, q, _ in lines])
            hidden = inside_mesh(middles, stl)
            lines = [line for line, inside in zip(lines, hidden, strict=True) if not inside]
        lines += [(p, q, materials[0]) for p, q in _stl_edges(stl, solids, tol)]
    if trunk:
        y0, y1 = float(next(iter(ys))), float(next(iter(ye)))
        for ring, layer, contour in _trunk_ends(porous, solids, low, high, depth, y0, y1):
            if ring is not None:
                add(ring, layer)
            if contour is not None:
                lines.append((*contour, materials[min(layer, len(materials)) - 1]))
    return _assembled(triangles, values, _merged(lines, tol), where)


def _closed_stl(stl: np.ndarray | None) -> np.ndarray | None:
    """The STL's triangles that have an area (None: none)."""
    if stl is None or not len(stl):
        return None
    t = np.asarray(stl, np.float64).reshape(-1, 3, 3)
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    scale = max(float(np.ptp(t.reshape(-1, 3), axis=0).max()), 1e-9)
    t = t[area > 1e-14 * scale * scale]
    return t if len(t) else None


def _touching(stl: np.ndarray, solids: list[Convex], margin: float) -> dict[int, list[int]]:
    """For each STL triangle, the shapes whose boxes it comes within ``margin`` of."""
    found: dict[int, list[int]] = {}
    low, high = stl.min(axis=1) - margin, stl.max(axis=1) + margin
    for j, solid in enumerate(solids):
        hits = np.flatnonzero((low <= solid.high).all(axis=1) & (high >= solid.low).all(axis=1))
        for i in hits:
            found.setdefault(int(i), []).append(j)
    return found


def _stl_outside(stl: np.ndarray, solids: list[Convex], step: float, tol: float):
    """The STL's faces without what a shape covers: turned to face out (those that
    look into the STL), as REEF3D does not mind their turn; not those with the STL on
    both sides. Those a shape touches as (ring, outward normal) pieces, the others as
    triangles (k, 3, 3) and their normals (k, 3)."""
    from lagoonviz.core.data.mesh import inside_mesh

    normal = np.cross(stl[:, 1] - stl[:, 0], stl[:, 2] - stl[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    centre = stl.mean(axis=1)
    ahead = inside_mesh(centre + step * normal, stl)
    behind = inside_mesh(centre - step * normal, stl)
    keep = ~(ahead & behind)  # (a face with the body on both sides: two boxes meeting)
    turn = ahead & ~behind
    normal[turn] *= -1.0
    stl = stl.copy()
    stl[turn] = stl[turn][:, ::-1]
    stl, normal = stl[keep], normal[keep]
    touching = _touching(stl, solids, step + 2.0 * tol)
    found = []
    for i, near in touching.items():
        ring, n = stl[i], normal[i]
        parts = [ring]
        for j in near:
            parts = [q for part in parts for q in without(part, solids[j], tol)]
        for part in parts:
            beyond = part.mean(axis=0) + step * n
            if not any(_inside(solids[j], beyond, tol) for j in near):
                found.append((part, n))
    alone = np.ones(len(stl), bool)
    alone[list(touching)] = False
    return found, stl[alone], normal[alone]


def _stl_edges(stl: np.ndarray, solids: list[Convex], tol: float) -> list:
    """The STL's creases and borders, without their parts inside a shape."""
    from lagoonviz.core.data.mesh import crease_edges

    edges = crease_edges(stl, SMOOTH_DEGREES)
    if not len(edges) or not solids:
        return [(a, b) for a, b in edges]
    touching = _touching(edges, solids, 2.0 * tol)
    found = []
    for i, (a, b) in enumerate(edges):
        near = [solids[j] for j in touching.get(i, [])]
        cuts = sorted({0.0, 1.0, *(t for c in near for t in _crossings(a, b, c, tol))})
        for t0, t1 in zip(cuts[:-1], cuts[1:], strict=False):
            p, q = a + t0 * (b - a), a + t1 * (b - a)
            middle = 0.5 * (p + q)
            if not any(((c.normals @ middle) < c.offsets - tol).all() for c in near):
                found.append((p, q))
    return found


#: points across a trunk's end at most (its layers drawn on a grid this fine)
END_POINTS = 250_000


def _trunk_ends(porous, solids, low, high, depth, y0: float, y1: float):
    """A trunk's two ends (y0, y1) with its layers: (triangle, layer, None) for each
    triangle, (None, layer, (p, q)) for each piece of a layer's inner boundary."""
    from lagoonviz.core.data.mesh import grid_triangles, iso_lines

    thick = [t for t, *_ in porous.layers if t > 0]
    size = np.array([high[0] - low[0], high[2] - low[2]])
    step = min(min(thick) / 6.0 if thick else size.max() / 100.0, size.max() / 100.0)
    step = max(step, math.sqrt(size[0] * size[1] / END_POINTS))
    pad = 2.0 * step
    x = np.arange(low[0] - pad, high[0] + pad + step, step)
    z = np.arange(low[2] - pad, high[2] + pad + step, step)
    gx, gz = np.meshgrid(x, z)
    middle = 0.5 * (y0 + y1)
    points = np.stack([gx.ravel(), np.full(gx.size, middle), gz.ravel()], axis=1)
    inside = np.zeros(len(points), bool)
    for solid in solids:
        inside |= ((points @ solid.normals.T) <= solid.offsets).all(axis=1)
    # the signed distance to the body's outline across x and z (inside positive)
    edges = []
    for solid in solids:
        for ring, normal in zip(solid.faces, solid.normals, strict=True):
            if normal[1] < -0.9:  # (the other end has the same outline)
                xz = ring[:, [0, 2]]
                edges += [(xz[k], xz[(k + 1) % len(xz)]) for k in range(len(xz))]
    flat = points[:, [0, 2]]
    outline = _to_outline(flat, edges)
    signed = np.where(inside, outline, -outline)
    deep = depth(points)
    grid = SurfaceMesh(
        points.astype(np.float32),
        grid_triangles(len(z), len(x)),
        {"signed": signed.astype(np.float32), "depth": np.minimum(deep, 1e6).astype(np.float32)},
    )
    body = clip_surface_of(grid, "signed", 0.0, "above")
    bounds = [0.0, *porous.depths()]
    for k in range(len(porous.layers) + 1):
        part = body
        if k > 0:
            part = clip_surface_of(part, "depth", bounds[k], "above")
        if k < len(porous.layers):
            if porous.layers[k][0] <= 0:
                continue
            part = clip_surface_of(part, "depth", bounds[k + 1], "below")
            line = iso_lines(body, body.point_data["depth"], bounds[k + 1])
            for y in (y0, y1):
                ends = np.asarray(line.points, np.float64)
                ends[:, 1] = y
                for a, b in np.asarray(line.segments, np.int64):
                    yield None, k + 1, (ends[a], ends[b])
        for y, flip in ((y0, False), (y1, True)):
            corners = np.asarray(part.points, np.float64)[np.asarray(part.triangles, np.int64)]
            corners[..., 1] = y
            facing = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 1]
            turn = (facing > 0) if not flip else (facing < 0)  # y0 faces -y, y1 +y
            corners[turn] = corners[turn][:, ::-1]
            for triangle in corners:
                yield triangle, k + 1, None


def _to_outline(flat: np.ndarray, edges: list) -> np.ndarray:
    """The distance of points across x and z to the nearest of the edges."""
    if not edges:
        return np.full(len(flat), np.inf)
    best = np.full(len(flat), np.inf)
    for a, b in edges:
        best = np.minimum(best, _to_segment(flat, a, b))
    return best


def clip_surface_of(mesh: SurfaceMesh, name: str, level: float, keep: str) -> SurfaceMesh:
    """:func:`~lagoonviz.core.data.mesh.clip_surface` by one of the mesh's arrays."""
    from lagoonviz.core.data.mesh import clip_surface

    if not mesh.n_triangles:
        return mesh
    return clip_surface(mesh, mesh.point_data[name], level, keep)
