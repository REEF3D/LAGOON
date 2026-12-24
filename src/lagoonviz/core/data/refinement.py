# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The mesh refinement a case's input asks for, laid out as REEF3D lays it out.

REEF3D refines in tiles of ``G 4`` cells of the refined level, not exactly in the boxes
of ctrl.txt: every tile a box touches is refined, each level lies inside the next
coarser one with some of its cells around it, and nothing is refined next to an in- or
outflow boundary nor (2D modules) in a relaxation zone. :func:`plan_refinement` does the
same with the input files, before a run:

* **SFLOW, FNPF, NHFLOW, SEASTATE** (``reefamr``): columns; boxes ``G 10`` up to the
  finest level ``G 1``, ``G 11`` boxes kept coarse;
* **CFD** (``reefamr3d``): 3D blocks; boxes ``G 15`` up to the finest level, ``G 16``
  boxes up to a level of their own.

What the run flags itself (a body, the free surface, breaking, a solid) depends on the
solution: it is only named (:attr:`Refinement.flagged`). So are the few tiles REEF3D
adds where the edge of a level would lie on the edge between two processes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from lagoonviz.core.data.setup import CaseSetup

#: modules whose refinement is in columns (G 10, G 11), and in blocks (G 15, G 16)
COLUMN_SOLVERS = ("SFLOW", "FNPF", "NHFLOW", "SEASTATE")
SOLVERS = (*COLUMN_SOLVERS, "CFD")
#: kinds of sides (C 1x) with an in- or outflow boundary
OPEN_SIDES = (1, 2, 6, 7, 8)
#: the outlines of the levels: level 1, 2, ... (the last one for all finer ones)
LEVEL_COLORS = ("#e07bb0", "#b0246c", "#5f1a8c", "#25104f")
#: tiles laid out at most (one byte each)
LIMIT = 40_000_000
#: level-0 cells no level reaches next to an in- or outflow boundary (reefamr: ioband)
IO_BAND = 4


def level_color(level: int) -> str:
    return LEVEL_COLORS[min(max(level, 1), len(LEVEL_COLORS)) - 1]


@dataclass
class Level:
    """One level of a refined grid."""

    level: int
    #: its cell size: the smallest and the largest (a stretched grid) [m]
    size: float
    size_max: float
    #: columns (2D modules) or cells (CFD) it computes, those under a finer level too
    cells: int
    where: str  # "whole domain", "in the boxes", ...
    #: the refined tiles (x, y, z), and the nodes of the tiles along each axis
    tiles: np.ndarray | None = None
    edges: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None


@dataclass
class Refinement:
    """The mesh refinement of a case (ctrl.txt G 1 with its boxes)."""

    solver: str
    levels: list[Level]
    #: the boxes as given: (code, occurrence, level, (xs, xe, ys, ye[, zs, ze]))
    boxes: list[tuple[str, int, int, tuple[float, ...]]]
    #: the run refines more where it flags cells (a body, the free surface, ...)
    flagged: list[str]
    #: what a uniform grid as fine as the finest level would have
    uniform: int
    uniform_cells: tuple[int, ...]
    #: what the plan could not take in, for the user
    notes: list[str] = field(default_factory=list)
    #: level-0 nodes along x and y, for a curvilinear grid the nodes themselves
    curvilinear: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def unit(self) -> str:
        return "cells" if self.solver == "CFD" else "columns"

    @property
    def total(self) -> int:
        return sum(level.cells for level in self.levels)

    @property
    def refined(self) -> bool:
        """The boxes refine something."""
        return any(level.cells for level in self.levels[1:])


# ======================================================================== the plan
class _Axis:
    """One direction: its level-0 nodes, tiles and nesting on every level."""

    def __init__(self, nodes: np.ndarray, tile: int, nest: int, finest: int, single: int = 0):
        self.nodes = np.asarray(nodes, float)
        self.n0 = max(len(self.nodes) - 1, 1)
        #: a direction of one cell is not refined (``single``: its tile size)
        self.refines = self.n0 > 1
        self.ratio = 2 if self.refines else 1
        self.tile = tile if self.refines else max(single, 1)
        self.nest = nest if self.refines else 0
        self.tiles = [self._count(level) for level in range(finest + 1)]

    def cells(self, level: int) -> int:
        return self.n0 * self.ratio**level

    def _count(self, level: int) -> int:
        return -(-self.cells(level) // self.tile)

    def at(self, index, level: int) -> np.ndarray:
        """Coordinates of nodes of a level (its cells halve those of the coarser one)."""
        return np.interp(np.asarray(index, float) / self.ratio**level, np.arange(self.n0 + 1.0),
                         self.nodes)  # fmt: skip

    def tile_nodes(self, level: int) -> np.ndarray:
        """The node numbers (of the level) at the edges of its tiles."""
        return np.minimum(np.arange(self.tiles[level] + 1) * self.tile, self.cells(level))

    def tile_cells(self, level: int) -> np.ndarray:
        return np.diff(self.tile_nodes(level))

    def parents(self, level: int, nest: int) -> tuple[np.ndarray, np.ndarray]:
        """For each tile of a level the first and the last tile of the next coarser one
        its cells and ``nest`` cells around them lie in."""
        t = np.arange(self.tiles[level])
        nest = nest if self.refines else 0
        low = (t * self.tile) // self.ratio - nest
        high = ((t + 1) * self.tile - 1) // self.ratio + nest
        last = self.cells(level - 1) - 1
        return np.clip(low, 0, last) // self.tile, np.clip(high, 0, last) // self.tile

    def inside(self, low: float, high: float, level: int) -> tuple[int, int]:
        """The first and the last cell of a level whose centre lies in low..high."""
        if not self.refines:
            return 0, self.cells(level) - 1
        edges = self.at(np.arange(self.cells(level) + 1), level)
        found = np.flatnonzero((0.5 * (edges[1:] + edges[:-1]) >= low)
                               & (0.5 * (edges[1:] + edges[:-1]) <= high))  # fmt: skip
        return (int(found[0]), int(found[-1])) if found.size else (0, -1)


def _window(mask: np.ndarray, axis: int, first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """How many are set from ``first`` to ``last`` along an axis (one entry each)."""
    total = np.cumsum(mask, axis=axis, dtype=np.int64)
    zero = np.zeros_like(np.take(total, [0], axis=axis))
    total = np.concatenate([zero, total], axis=axis)
    last = np.maximum(last, first - 1)
    return np.take(total, last + 1, axis=axis) - np.take(total, first, axis=axis)


def _around(mask: np.ndarray, ranges) -> np.ndarray:
    """For each tile whether any of the tiles in its ranges (one per axis) is set."""
    for axis, (first, last) in enumerate(ranges):
        mask = _window(mask, axis, first, last) > 0
    return mask


def _cover(mask: np.ndarray, axes: list[_Axis], level: int) -> np.ndarray:
    """The tiles of the next coarser level a level's tiles need: their parents and the
    nesting cells around them."""
    ranges = []
    for axis in axes:
        first, last = axis.parents(level, axis.nest)
        u = np.arange(axis.tiles[level - 1])
        ranges.append((np.searchsorted(last, u, "left"), np.searchsorted(first, u, "right") - 1))
    return _around(mask, ranges)


def _nested(mask: np.ndarray, coarser: np.ndarray, axes: list[_Axis], level: int, nest=None):
    """The tiles of a level whose parents (and nesting cells) are all refined."""
    ranges = [axis.parents(level, axis.nest if nest is None else nest) for axis in axes]
    return mask & ~_around(~coarser, ranges)


def _numbers(control, code: str, count: int) -> list[tuple[int, tuple[float, ...]]]:
    out = []
    for occurrence, values in enumerate(control.all(code)):
        try:
            if len(values) >= count:
                out.append((occurrence, tuple(float(v) for v in values[:count])))
        except (TypeError, ValueError):
            continue
    return out


def _flags(ctrl, solver: str) -> list[str]:
    """What the run refines by itself, in words."""
    cfd = solver == "CFD"
    named = [("G 12", "around the body")]
    if cfd:
        named += [
            ("G 24", "the free surface"),
            ("G 25", "near solids and the bed"),
            ("G 26", "vorticity"),
            ("G 27", "sediment near the bed"),
        ]
    elif solver != "SEASTATE":
        named += [
            ("G 20", "surface jumps"),
            ("G 21", "surface curvature"),
            ("G 22", "the shoreline"),
            ("G 23", "breaking"),
        ]
        if solver == "SFLOW":
            named += [("G 61", "the shoreline of the fine bed")]
    return [f"{what} ({code})" for code, what in named if (ctrl.value(code) or 0) > 0]


def _extra_cells(ctrl, solver: str) -> int:
    """The cells a patch computes beyond its box (reefamr_param.ext)."""
    if solver in ("FNPF", "NHFLOW"):
        return 3
    if solver == "SFLOW":
        ext = 3 if ctrl.int("B 60", 0) >= 1 else 2
        kind = ctrl.int("A 220", 0)
        if 1 <= kind <= 3 and ctrl.int("A 221", 0) == 0:
            ext = 4
        if kind == 3 and (ctrl.value("A 224") or 0.0) > 1.0:
            ext += 2
        return 6 if kind == 4 else ext
    return 1


def _nest_cells(ctrl, solver: str) -> int:
    """The cells of the coarser level around a finer one (reefamr_param.nest)."""
    margin = 3  # the lexer's margin
    ext = _extra_cells(ctrl, solver)
    if solver in ("FNPF", "NHFLOW") or (solver == "SFLOW" and ext > 4):
        return max(3, (ext + margin + 1) // 2)
    return 3


def plan_refinement(setup: CaseSetup) -> Refinement | None:
    """The refined levels of a case; None without refinement (G 1) or without a grid."""
    ctrl = setup.ctrl
    solver = setup.solver
    finest = ctrl.int("G 1", 0)
    if finest <= 0 or solver not in SOLVERS or setup.domain is None or setup.cells is None:
        return None
    cfd = solver == "CFD"
    notes: list[str] = []
    nodes = _level0(setup, notes)
    if nodes is None:
        return None
    x, y, z, curvilinear = nodes
    tile = max(ctrl.int("G 4", 8), 2 if cfd else 4)
    tile += 0 if solver == "SEASTATE" else tile % 2
    nest = _nest_cells(ctrl, solver)
    axes = [
        _Axis(x, tile, nest, finest, 1 if cfd else tile),
        _Axis(y, tile, nest, finest, 1 if cfd else tile),
    ]
    if cfd:
        axes.append(_Axis(z, tile, nest, finest, 1))
    boxes: list[tuple[str, int, int, tuple[float, ...]]] = []
    if cfd:
        boxes += [("G 15", k, finest, box) for k, box in _numbers(ctrl, "G 15", 6)]
        boxes += [
            ("G 16", k, max(1, min(int(v[0] + 0.5), finest)), v[1:])
            for k, v in _numbers(ctrl, "G 16", 7)
        ]
    else:
        boxes += [("G 10", k, finest, box) for k, box in _numbers(ctrl, "G 10", 4)]
    shapes = [tuple(axis.tiles[level] for axis in axes) for level in range(finest + 1)]
    if np.prod(shapes[-1], dtype=float) > LIMIT:
        notes.append("the grid is too large to lay out its refined tiles here")
        masks = None
    elif cfd:
        masks = _blocks(setup, axes, shapes, boxes)
    else:
        masks = _columns(setup, axes, shapes, boxes, curvilinear)
    spacing = _spacing(axes, curvilinear, cfd)
    levels = [Level(0, *spacing, int(np.prod([a.n0 for a in axes])), "whole domain")]
    reach = {box[2] for box in boxes}
    for level in range(1, finest + 1):
        mask = None if masks is None else masks[level]
        cells = 0
        if mask is not None:
            weights = [axis.tile_cells(level).astype(float) for axis in axes]
            total = mask.astype(float)
            for weight in reversed(weights):
                total = total @ weight
            cells = int(round(float(total)))
        where = "in the boxes" if level in reach else f"around level {level + 1}"
        if level in reach and any(r > level for r in reach):
            where = f"in the boxes, around level {level + 1}"
        if not boxes:
            where = "where the run flags cells"
        elif mask is not None and not cells:
            where = "nowhere: the boxes refine nothing"
        edges = tuple(axis.at(axis.tile_nodes(level), level) for axis in axes)
        if not cfd:
            zs, ze = setup.domain[4], setup.domain[5]
            edges = (*edges, np.array([zs, ze]))
            mask = None if mask is None else mask[:, :, None]
        size = tuple(v / 2**level for v in spacing)
        levels.append(Level(level, *size, cells, where, mask, edges))
    uniform = tuple(axis.cells(finest) for axis in axes)
    plan = Refinement(
        solver,
        levels,
        boxes,
        _flags(ctrl, solver),
        int(np.prod(uniform, dtype=np.int64)),
        uniform,
        notes,
    )
    if curvilinear is not None:
        plan.curvilinear = curvilinear
        for level in levels[1:]:  # their edges in cells of level 0: placed on the grid
            level.edges = (
                axes[0].tile_nodes(level.level) / axes[0].ratio ** level.level,
                axes[1].tile_nodes(level.level) / axes[1].ratio ** level.level,
                level.edges[2],
            )
    return plan


def _level0(setup: CaseSetup, notes: list[str]):
    """The nodes of the level-0 grid along x, y and z, and those of a curvilinear grid
    (x, y: (nx + 1, ny + 1)): DIVEMesh's grid where it fits the input, else uniform."""
    from lagoonviz.core.data.divemesh_grid import read_preview

    nx, ny, nz = setup.cells
    if setup.blocksgrid and len(setup.blocksgrid) > 1:
        notes.append("a grid of several blocks: its refined tiles are not laid out")
        return None
    xs, xe, ys, ye, zs, ze = setup.domain
    if setup.curvgrid is not None:
        gx, gy = (np.asarray(g, float) for g in setup.curvgrid[:2])
        if gx.ndim != 2:
            return None
        gx, gy = gx.T, gy.T  # (x, y) first
        n, m = gx.shape[0] - 1, gx.shape[1] - 1
        return np.arange(n + 1.0), np.arange(m + 1.0), np.array([zs, ze]), (gx, gy)
    boxes = [v for v in setup.control.all("B 10") if len(v) >= 6]
    if setup.solver == "CFD" and boxes:
        zs, ze = min(float(b[4]) for b in boxes), max(float(b[5]) for b in boxes)
    uniform = [
        np.linspace(xs, xe, nx + 1),
        np.linspace(ys, ye, ny + 1),
        np.linspace(zs, ze, nz + 1),
    ]
    if setup.stretched:  # (stretched towards a cell size: DIVEMesh finds the number of cells)
        grid = read_preview(setup.path)
        if grid is not None:
            axes = [grid.axis(k) for k in range(3)]
            fits = all(
                abs(a[0] - u[0]) + abs(a[-1] - u[-1]) < 1e-3 * max(abs(u[-1] - u[0]), 1e-9)
                for a, u in zip(axes[:2], uniform[:2], strict=True)
            )
            if fits:
                return *axes, None
        notes.append("the grid is stretched: run DIVEMesh to see the refinement on it exactly")
    return *uniform, None


def _spacing(axes, curvilinear, cfd: bool) -> tuple[float, float]:
    if curvilinear is not None:
        gx, gy = curvilinear
        sides = [np.hypot(np.diff(gx, axis=k), np.diff(gy, axis=k)) for k in range(2)]
        sizes = np.concatenate([s.ravel() for s in sides if s.size])
        return float(sizes.min()), float(sizes.max())
    parts = [np.diff(axis.nodes) for axis in axes if axis.refines]
    sizes = np.concatenate(parts) if parts else np.diff(axes[0].nodes)
    return float(sizes.min()), float(sizes.max())


def _boxes_kept_coarse(setup: CaseSetup, x: tuple[float, float]) -> list[tuple[float, ...]]:
    """Where the 2D modules refine nothing: G 11 and the relaxation zones."""
    ctrl = setup.ctrl
    far = 1.0e20
    out = [box for _, box in _numbers(ctrl, "G 11", 4)]
    if setup.solver == "SEASTATE":
        return out
    lengths = [float(v) for v in ctrl.values("B 96") or []] + [0.0, 0.0]
    if ctrl.int("B 98", 0) == 2 and lengths[0] > 0:
        out.append((-far, x[0] + lengths[0], -far, far))
    if ctrl.int("B 99", 0) in (1, 2) and lengths[1] > 0:
        out.append((x[1] - lengths[1], far, -far, far))
    return out


def _columns(setup, axes, shapes, boxes, curvilinear) -> list[np.ndarray]:
    """The refined tiles of the 2D modules (reefamr::regrid)."""
    ax, ay = axes
    finest = len(shapes) - 1
    if curvilinear is None:
        cx = 0.5 * (ax.nodes[1:] + ax.nodes[:-1])[:, None]
        cy = 0.5 * (ay.nodes[1:] + ay.nodes[:-1])[None, :]
        extent = (float(ax.nodes[0]), float(ax.nodes[-1]))
    else:
        cx, cy = (0.25 * (g[1:, 1:] + g[:-1, 1:] + g[1:, :-1] + g[:-1, :-1]) for g in curvilinear)
        extent = (float(curvilinear[0].min()), float(curvilinear[0].max()))

    def cells_in(rects) -> np.ndarray:
        inside = np.zeros((ax.n0, ay.n0), bool)
        for xs, xe, ys, ye in rects:
            inside |= (cx >= xs) & (cx <= xe) & (cy >= ys) & (cy <= ye)
        return inside

    wanted = cells_in([box[3] for box in boxes])
    barred = cells_in(_boxes_kept_coarse(setup, extent))
    if setup.solver != "SEASTATE":
        band = IO_BAND + 1
        for side, where in ((1, np.s_[:band, :]), (4, np.s_[-band:, :]),
                            (3, np.s_[:, :band]), (2, np.s_[:, -band:])):  # fmt: skip
            if setup.sides.get(side, 21) in OPEN_SIDES and (side in (1, 4) or ay.refines):
                barred[where] = True

    def over(cells: np.ndarray, level: int) -> np.ndarray:
        """The tiles of a level over any of these level-0 cells."""
        ranges = []
        for axis in axes:
            step = axis.ratio**level
            edges = axis.tile_nodes(level)
            ranges.append((edges[:-1] // step, (edges[1:] - 1) // step))
        return _around(cells, ranges)

    masks: list[np.ndarray] = [np.ones(shapes[0], bool)] * (finest + 1)
    for level in range(finest, 0, -1):
        mask = over(wanted, level)
        if level < finest:
            mask |= _cover(masks[level + 1], axes, level + 1)
        masks[level] = mask & ~over(barred, level)
    for level in range(2, finest + 1):
        masks[level] = _nested(masks[level], masks[level - 1], axes, level)
    if setup.solver == "SFLOW" and setup.ctrl.int("G 14", 2) not in (0, 1):
        extra = _extra_cells(setup.ctrl, "SFLOW") + 1.0
        for level in range(1, finest + 1):
            allowed = ~over(barred, level)
            if level >= 2:
                everywhere = np.ones(shapes[level], bool)
                allowed &= _nested(everywhere, masks[level - 1], axes, level)
            masks[level] = _joined(masks[level], masks[level] | allowed, axes, level, extra)
    return masks


#: rectangles and distinct rows or columns of tiles joined at most (SFLOW): beyond, left as is
_JOINED = 60


def _joined(tiles: np.ndarray, allowed: np.ndarray, axes, level: int, extra: float) -> np.ndarray:
    """SFLOW's patches (G 14 2, its default): neighbouring rectangles of tiles become one
    patch, with the tiles between them, where that one computes fewer cells
    (reefamr::cluster_tiles)."""
    rects = _rectangles(tiles)
    if rects is None or len(rects) < 2:
        return tiles
    ax, ay = axes
    nx, ny = ax.tile_nodes(level), ay.tile_nodes(level)
    along_y = 2.0 * extra if ay.refines else 0.0

    def cost(r) -> float:
        return (nx[r[1] + 1] - nx[r[0]] + 2.0 * extra) * (ny[r[3] + 1] - ny[r[2]] + along_y)

    while len(rects) <= 4 * _JOINED:
        best, chosen = 0.5, None
        for i, a in enumerate(rects):
            for b in rects[i + 1 :]:
                if max(a[0], b[0]) - min(a[1], b[1]) > 3 or max(a[2], b[2]) - min(a[3], b[3]) > 3:
                    continue
                box = (min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]))
                inside = [_within(r, box) for r in rects]
                if any(
                    not held
                    and not (r[1] < box[0] or r[0] > box[1] or r[3] < box[2] or r[2] > box[3])
                    for r, held in zip(rects, inside, strict=True)
                ):
                    continue
                gain = sum(cost(r) for r, held in zip(rects, inside, strict=True) if held)
                gain -= cost(box)
                if gain > best and allowed[box[0] : box[1] + 1, box[2] : box[3] + 1].all():
                    best, chosen = gain, box
        if chosen is None:
            break
        rects = [r for r in rects if not _within(r, chosen)] + [chosen]
    out = tiles.copy()
    for a, b, c, d in rects:
        out[a : b + 1, c : d + 1] = True
    return out


def _within(r, box) -> bool:
    return r[0] >= box[0] and r[1] <= box[1] and r[2] >= box[2] and r[3] <= box[3]


def _rectangles(tiles: np.ndarray) -> list[tuple[int, int, int, int]] | None:
    """The marked tiles as rectangles (first and last tile in x and in y), the largest
    first (reefamr's tile_rects); None: too many to look at here."""
    if not tiles.any():
        return []
    # equal neighbouring rows and columns together: few are left of a map made of boxes
    cut_x = np.r_[0, np.flatnonzero((tiles[1:] != tiles[:-1]).any(axis=1)) + 1, tiles.shape[0]]
    cut_y = np.r_[
        0, np.flatnonzero((tiles[:, 1:] != tiles[:, :-1]).any(axis=0)) + 1, tiles.shape[1]
    ]
    if max(len(cut_x), len(cut_y)) > _JOINED:
        return None
    left = tiles[np.ix_(cut_x[:-1], cut_y[:-1])].copy()
    out = []
    while left.any() and len(out) <= _JOINED:
        best, chosen = (0, 0), None
        for d in range(left.shape[1]):  # the last row of the rectangle
            for c in range(d, -1, -1):
                rows = left[:, c : d + 1].all(axis=1)
                height = int(cut_y[d + 1] - cut_y[c])
                edges = np.flatnonzero(np.diff(np.r_[0, rows.astype(np.int8), 0]))
                for a, b in edges.reshape(-1, 2):
                    width = int(cut_x[b] - cut_x[a])
                    size = (width * height, min(width, height))
                    if size > best:
                        best, chosen = size, (a, b, c, d + 1)
        a, b, c, d = chosen
        left[a:b, c:d] = False
        out.append((int(cut_x[a]), int(cut_x[b]) - 1, int(cut_y[c]), int(cut_y[d]) - 1))
    return out if not left.any() else None


def _blocks(setup, axes, shapes, boxes) -> list[np.ndarray]:
    """The refined tiles of CFD (reefamr3d::mark_tiles)."""
    ctrl = setup.ctrl
    finest = len(shapes) - 1
    masks = [np.zeros(shape, bool) for shape in shapes]
    for _, _, level, box in boxes:
        ranges = [axis.inside(box[2 * d], box[2 * d + 1], level) for d, axis in enumerate(axes)]
        if any(low > high for low, high in ranges):
            continue
        masks[level][
            tuple(
                slice(low // axis.tile, high // axis.tile + 1)
                for (low, high), axis in zip(ranges, axes, strict=True)
            )
        ] = True
    for level in range(finest - 1, 0, -1):
        masks[level] |= _cover(masks[level + 1], axes, level + 1)

    # tiles whose block with its 3 cells around would reach an in- or outflow boundary
    open_sides = [
        (setup.sides.get(a, 21) in OPEN_SIDES, setup.sides.get(b, 21) in OPEN_SIDES)
        for a, b in ((1, 4), (3, 2), (5, 6))
    ]
    barred = [np.zeros(shape, bool) for shape in shapes]
    for level in range(1, finest + 1):
        for d, axis in enumerate(axes):
            if not axis.refines:
                continue
            edges = axis.tile_nodes(level)
            near = np.zeros(axis.tiles[level], bool)
            if open_sides[d][0]:
                near |= edges[:-1] - 3 < 0
            if open_sides[d][1]:
                near |= edges[1:] + 3 > axis.cells(level)
            shape = [1, 1, 1]
            shape[d] = -1
            barred[level] |= near.reshape(shape)
        if level >= 2:
            ranges = [axis.parents(level, axis.nest) for axis in axes]
            barred[level] |= _around(barred[level - 1], ranges)

    # the relaxation zones: refined too, but for the tiles at the edge of the domain;
    # kept coarse where the blocks cannot relax (B 95, a wavemaker, zones of their own)
    ax = axes[0]
    lengths = [float(v) for v in ctrl.values("B 96") or []] + [0.0, 0.0]
    kept = (
        (ctrl.value("B 95") or 0.0) != 0.0
        or 20 <= ctrl.int("B 92", 0) <= 29
        or any(ctrl.all(code) for code in ("B 520", "B 521", "B 522", "B 523", "B 524"))
        or ctrl.int("B 90", 0) <= 0
    )
    x0, x1 = float(ax.nodes[0]), float(ax.nodes[-1])
    tiny = 1.0e-9 * (x1 - x0)
    start, end = -np.inf, np.inf
    if ctrl.int("B 98", 0) == 2 and lengths[0] > 0:
        start = x0 + (lengths[0] if kept else tiny)
    if ctrl.int("B 99", 0) in (1, 2) and lengths[1] > 0:
        end = x1 - (lengths[1] if kept else tiny)
    for level in range(1, finest + 1):
        edges = ax.tile_nodes(level)
        low = ax.at(np.maximum(edges[:-1] - 3, 0), level)
        high = ax.at(np.minimum(edges[1:] + 3, ax.cells(level)), level)
        masks[level] &= ~barred[level] & ~((low < start) | (high > end))[:, None, None]
        if level >= 2:
            masks[level] = _nested(masks[level], masks[level - 1], axes, level, nest=1)
    return masks


# ======================================================================== outlines
def outline(plan: Refinement, level: int, view: str = "3d") -> np.ndarray:
    """The outline of a level's refined tiles as segments (n, 2, 3): ``"3d"`` the edges
    of its body, ``"plan"`` seen from above (at z = 0), ``"side"`` from the side (at
    y = 0). A curvilinear grid's follow its lines."""
    entry = plan.levels[level]
    if entry.tiles is None or not entry.tiles.any():
        return np.zeros((0, 2, 3))
    tiles, (x, y, z) = entry.tiles, entry.edges
    if view == "plan":
        tiles, z = tiles.any(axis=2, keepdims=True), np.zeros(2)
    elif view == "side":
        if plan.curvilinear is not None:
            return np.zeros((0, 2, 3))
        tiles, y = tiles.any(axis=1, keepdims=True), np.zeros(2)
    whole = plan.curvilinear is None
    padded = np.pad(tiles, 1)
    out = []
    edges = (x, y, z)
    for axis in range(3):
        others = [a for a in range(3) if a != axis]
        if view != "3d" and len(np.unique(edges[axis])) == 1:
            continue
        # the four tiles around each line of nodes along this axis
        body = np.moveaxis(padded, axis, 0)[1:-1]
        a, b, c, d = body[:, :-1, :-1], body[:, 1:, :-1], body[:, :-1, 1:], body[:, 1:, 1:]
        count = a.astype(np.int8) + b + c + d
        edge = (count == 1) | (count == 3) | ((count == 2) & (a == d))
        where = np.argwhere(np.moveaxis(edge, 0, 2))  # (other 1, other 2, along)
        if not len(where):
            continue
        if whole:  # one segment per run along the line
            new = np.ones(len(where), bool)
            new[1:] = (np.diff(where[:, :2], axis=0) != 0).any(axis=1) | (np.diff(where[:, 2]) != 1)
            starts = np.flatnonzero(new)
            ends = np.r_[starts[1:], len(where)] - 1
        else:
            starts = ends = np.arange(len(where))
        segment = np.zeros((len(starts), 2, 3))
        for column, other in enumerate(others):
            segment[:, :, other] = edges[other][where[starts, column]][:, None]
        segment[:, 0, axis] = edges[axis][where[starts, 2]]
        segment[:, 1, axis] = edges[axis][where[ends, 2] + 1]
        out.append(segment)
    if not out:
        return np.zeros((0, 2, 3))
    segments = np.concatenate(out)
    if view == "plan":  # the bottom and the top lie on each other
        segments = np.unique(segments, axis=0)
    elif view == "side":
        segments = np.unique(segments, axis=0)
    segments = segments[np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1) > 0]
    return segments if whole else _on_grid(segments, plan.curvilinear)


def corners(plan: Refinement, level: int, view: str = "plan") -> tuple[np.ndarray, np.ndarray]:
    """The corners of a level's tiles seen in plan (x, y) or from the side (x, z), as
    grids to fill (across, along)."""
    x, y, z = plan.levels[level].edges
    a, b = np.meshgrid(x, y if view == "plan" else z)
    if plan.curvilinear is None:
        return a, b
    placed = _on_grid(np.stack([a, b, np.zeros_like(a)], axis=-1), plan.curvilinear)
    return placed[..., 0], placed[..., 1]


def _on_grid(segments: np.ndarray, grid) -> np.ndarray:
    """Segments in numbers of level-0 cells, placed on a curvilinear grid."""
    gx, gy = grid
    n, m = gx.shape
    i = np.clip(segments[..., 0], 0, n - 1)
    j = np.clip(segments[..., 1], 0, m - 1)
    i0 = np.minimum(i.astype(int), max(n - 2, 0))
    j0 = np.minimum(j.astype(int), max(m - 2, 0))
    a, b = i - i0, j - j0
    out = segments.copy()
    for column, g in ((0, gx), (1, gy)):
        out[..., column] = (
            (1 - a) * (1 - b) * g[i0, j0]
            + a * (1 - b) * g[i0 + 1, j0]
            + (1 - a) * b * g[i0, j0 + 1]
            + a * b * g[i0 + 1, j0 + 1]
        )
    return out


# ======================================================================== the check
def check_refinement(setup: CaseSetup, plan: Refinement | None = None) -> list[tuple[str, str]]:
    """What is wrong with a case's refinement boxes: (the command, what)."""
    ctrl, solver = setup.ctrl, setup.solver
    if solver not in SOLVERS:
        return []
    found: list[tuple[str, str]] = []
    mine, other = (("G 15", "G 16"), ("G 10", "G 11")) if solver == "CFD" else (
        ("G 10", "G 11"), ("G 15", "G 16"))  # fmt: skip
    for code in other:
        count = len(ctrl.all(code))
        if count:
            use = "G 15 or G 16 (with zs, ze)" if solver == "CFD" else "G 10 (without heights)"
            found.append((code, f"{solver} does not read these boxes: use {use}"))
    count = sum(len(ctrl.all(code)) for code in mine if code != "G 11")
    if ctrl.int("G 1", 0) <= 0:
        if count:
            found.append(
                ("G 1", "refinement boxes are given but no level (G 1): nothing is refined")
            )
        return found
    if solver == "CFD":
        why = _cfd_without(setup)
        if why:
            found.append(("G 1", f"REEF3D runs without mesh refinement here: it needs {why}"))
    plan = plan or setup.refinement()
    if plan is None:
        return found
    if not count and not plan.flagged:
        found.append(("G 1", f"no box ({mine[0]}) and no criterion says where to refine"))
    domain = setup.domain
    for code, occurrence, _, box in plan.boxes:
        name = f"{code} (box {occurrence + 1})"
        if any(box[k] >= box[k + 1] for k in range(0, len(box), 2)):
            found.append((name, "an end of the box is not after its start: it refines nothing"))
        elif any(
            box[k + 1] <= domain[k] or box[k] >= domain[k + 1]
            for k in range(0, 4 if not (setup.two_d) else 2, 2)
        ):
            found.append((name, "the box lies outside the domain"))
        elif solver != "CFD" and _in_zone(setup, box):
            found.append(
                (name, "the box lies in a relaxation zone or a G 11 box, which stays coarse")
            )
    if plan.boxes and not found and plan.levels[-1].tiles is not None:
        if not plan.refined:
            found.append(
                (
                    mine[0],
                    "the boxes refine nothing: too close to an in- or outflow side, or smaller "
                    "than a cell",
                )
            )
        elif not plan.levels[-1].cells and max(b[2] for b in plan.boxes) == len(plan.levels) - 1:
            found.append(
                (
                    mine[0],
                    f"level {len(plan.levels) - 1} fits nowhere: the coarser level around it "
                    "needs more room to an in- or outflow side or a relaxation zone",
                )
            )
    return found


def _cfd_without(setup: CaseSetup) -> str:
    """What CFD's refinement needs and the case does not have (cfd_amr::scope: the
    common ones); REEF3D then says so in its output and runs on level 0 alone."""
    ctrl = setup.ctrl

    def value(code: str, default: int) -> int:
        return ctrl.int(code, default)

    if value("N 40", 3) not in (2, 3, 5, 6):
        return "N 40 2, 3, 5 or 6"
    if value("N 40", 3) == 6 and value("G 7", 0) != 0:
        return "G 7 0 with N 40 6"
    if value("F 80", 0) != 0 or value("F 300", 0) != 0:
        return "the level set (F 30) or the single phase flow, no VOF (F 80) or multiphase (F 300)"
    if value("T 10", 0) not in (0, 1, 2, 21, 22):
        return "laminar flow or a RANS model (T 10 0, 1, 2, 21, 22)"
    if value("X 10", 0) > 1:
        return "floating bodies X 10 0 or 1"
    if value("E 10", 0) > 0:
        return "no DEM particles (E 10)"
    if not 1 <= value("D 30", 1) <= 3:
        return "the pressure projection D 30 1 - 3"
    if value("F 30", 3) > 0 and value("F 40", 3) != 3:
        return "the reinitialisation F 40 3"
    if not (value("D 20", 2) in (0, 1, 2) or (value("D 20", 2) == 3 and not setup.two_d)):
        return "the diffusion D 20 0, 1 or 2 (3 only in 3D)"
    return ""


def _in_zone(setup: CaseSetup, box) -> bool:
    x = (setup.domain[0], setup.domain[1])
    return any(
        z[0] <= box[0] and z[1] >= box[1] and z[2] <= box[2] and z[3] >= box[3]
        for z in _boxes_kept_coarse(setup, x)
    )


# ======================================================================== a new box
def default_box(setup: CaseSetup, area=None) -> list[float]:
    """The values of a refinement box over a plan area (x0, x1, y0, y1; default the
    middle of the domain, clear of the relaxation zones), snapped to the cells: G 10's
    xs, xe, ys, ye; in CFD, for G 15, zs and ze too: with waves a band around the still
    water, else the whole height."""
    if setup.domain is None or setup.cells is None:
        raise ValueError("the case has no domain yet (B 10 in control.txt)")
    ctrl = setup.ctrl
    xs, xe, ys, ye, zs, ze = setup.domain
    nx, ny, nz = setup.cells
    if area is None:
        lengths = [float(v) for v in ctrl.values("B 96") or []] + [0.0, 0.0]
        start = xs + (lengths[0] if ctrl.int("B 98", 0) == 2 else 0.0)
        end = xe - (lengths[1] if ctrl.int("B 99", 0) in (1, 2) else 0.0)
        if end <= start:
            start, end = xs, xe
        third = (end - start) / 3.0
        quarter = (ye - ys) / 4.0
        area = (start + third, end - third, ys + quarter, ye - quarter)

    def snapped(low, high, a, b, cells) -> list[float]:
        size = (high - low) / max(cells, 1)
        first = min(max(round((a - low) / size), 0), max(cells - 1, 0))
        last = min(max(round((b - low) / size), first + 1), cells)
        return [round(low + first * size, 6), round(low + last * size, 6)]

    x0, x1, y0, y1 = (float(v) for v in area)
    box = snapped(xs, xe, min(x0, x1), max(x0, x1), nx)
    box += [ys, ye] if setup.two_d else snapped(ys, ye, min(y0, y1), max(y0, y1), ny)
    if setup.solver == "CFD":
        z0, z1 = zs, ze
        wave = ctrl.values("B 93")
        water = setup.water_level
        if setup.waves and wave and water is not None:
            z0, z1 = water - 1.5 * float(wave[0]), water + 1.5 * float(wave[0])
        box += snapped(zs, ze, z0, z1, nz)
    return box
