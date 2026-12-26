# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The part of a stored surface round some places, read without the rest of it.

A LAGOON store keeps every output in small tiles, each readable by itself. Gauges and
sections need the cells they lie in and a few beside them; of a surface of four million
points that is one tile in some hundred. The part is a mesh as the whole one is: the same
points with the same values, the same triangles in the same order, only fewer, so what is
worked out from it is the same.
"""

from __future__ import annotations

import numpy as np

from lagoonviz.core.data.mesh import SurfaceMesh

#: cells kept round the one a place lies in, each way (the water's edge looks at neighbours)
BESIDE = 3
#: a surface smaller than this is read whole
LEAST = 40_000
#: ... and one of which more than this share of the tiles would be needed
SHARE = 0.5


class Near:
    """The cells of a store's surface round places (n, 2) in the model's coordinates."""

    def __init__(self, dataset, places: np.ndarray) -> None:
        self.output = output = dataset.output
        self.names = set(output.variables)
        nx, ny = len(output.x), len(output.y)
        places = np.asarray(places, np.float64)[:, :2]
        # the cell each lies in (one beyond the rim: the nearest)
        i = np.clip(np.searchsorted(output.x, places[:, 0], "right") - 1, 0, nx - 2)
        j = np.clip(np.searchsorted(output.y, places[:, 1], "right") - 1, 0, ny - 2)
        cells = np.unique(j * nx + i)
        j, i = cells // nx, cells % nx
        beside = np.arange(-BESIDE, BESIDE + 1)
        jj = (j[:, None, None] + beside[None, :, None]).repeat(len(beside), axis=2)
        ii = (i[:, None, None] + beside[None, None, :]).repeat(len(beside), axis=1)
        inside = (jj >= 0) & (jj < ny - 1) & (ii >= 0) & (ii < nx - 1)
        base = np.unique(jj[inside] * nx + ii[inside])
        # their corners, in the order of the whole grid, and the triangles as it has them
        corners = np.concatenate([base, base + 1, base + nx, base + nx + 1])
        self.points = np.unique(corners)
        a, b, c, d = (
            np.searchsorted(self.points, base + k).astype(np.uint32) for k in (0, 1, nx + 1, nx)
        )
        self.triangles = np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)])
        self.j, self.i = self.points // nx, self.points % nx
        self.tiles, self.share = self._tiles()
        self._whole: np.ndarray | None = None

    def _tiles(self):
        """The tiles to read: (block, its rows, its columns, which points, where in the
        tile), the lowest numbered block last, as it counts where blocks overlap."""
        output = self.output
        sample = output.array(output.blocks[0], "z")
        inner = sample.inner or sample.chunks
        ty, tx = int(inner[1]), int(inner[2])
        found, count, total = [], 0, 0
        for block in sorted(output.blocks, key=lambda b: -b.number):
            (i0, j0), (i1, j1) = block.start, block.stop
            total += -(-(j1 - j0) // ty) * -(-(i1 - i0) // tx)
            mine = np.flatnonzero((self.i >= i0) & (self.i < i1) & (self.j >= j0) & (self.j < j1))
            if not len(mine):
                continue
            row, col = self.j[mine] - j0, self.i[mine] - i0
            tile = (row // ty) * 1_000_000 + col // tx
            for name in np.unique(tile):
                these = tile == name
                r0, c0 = int(name // 1_000_000) * ty, int(name % 1_000_000) * tx
                rows = slice(r0, min(r0 + ty, j1 - j0))
                cols = slice(c0, min(c0 + tx, i1 - i0))
                found.append((block, rows, cols, mine[these], row[these] - r0, col[these] - c0))
                count += 1
        return found, count / max(total, 1)

    def _values(self, name: str, t: int) -> np.ndarray:
        output = self.output
        width = 1 if name == "z" else output.variables[name]
        shape = (len(self.points), width) if width > 1 else (len(self.points),)
        out = np.full(shape, np.nan, np.float32)
        for block, rows, cols, mine, r, c in self.tiles:
            if output.has(name, block.number):
                out[mine] = output.array(block, name).get((t, rows, cols), False)[r, c]
        return out

    def read(self, index: int, names: list[str]) -> SurfaceMesh:
        """The part at an output, with the arrays named."""
        missing = [n for n in names if n not in self.names]
        if missing:
            raise KeyError(f"{self.output.name}: no variable {missing[0]!r}")
        z = self._values("z", index)
        points = np.column_stack(
            [
                np.asarray(self.output.x, np.float32)[self.i],
                np.asarray(self.output.y, np.float32)[self.j],
                z,
            ]
        )
        if self._whole is None:  # (cells without all their points are none, as in the whole)
            there = np.isfinite(z if index == 0 else self._values("z", 0))
            n = len(self.triangles) // 2
            keep = there[self.triangles[:n]].all(axis=1) & there[self.triangles[n:]].all(axis=1)
            self._whole = self.triangles[np.concatenate([keep, keep])]
        return SurfaceMesh(points, self._whole, {n: self._values(n, index) for n in names})


def near(dataset, places: np.ndarray) -> Near | None:
    """The part of a dataset round some places; None where it is read whole: no stored
    surface, a small one, a curvilinear or moving grid, or places nearly everywhere."""
    output = getattr(dataset, "output", None)
    if (
        output is None
        or not hasattr(dataset, "parts")
        or dataset.role not in ("free_surface", "bed")
        or output.grid != "surface"
        or output.moving
        or output.xc is not None
        or len(output.y) < 4  # (a flume: FNPF's elevation is set right from all of it)
        or len(output.x) < 4
        or len(output.x) * len(output.y) < LEAST
        or not len(places)
    ):
        return None
    if not (np.diff(output.x) > 0).all() or not (np.diff(output.y) > 0).all():
        return None
    found = Near(dataset, places)
    return found if found.share <= SHARE else None
