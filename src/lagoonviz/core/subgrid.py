# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The bed inside SFLOW's cells (A 237): ``subgrid-topo.asc``, bed levels on a raster
finer than the grid, made from the points of geo.dat (no Qt).

SFLOW then takes the volume of a cell and the area of a face from the raster: narrow
channels and dikes count on a coarse grid. That needs a geo.dat finer than the grid
(the Map tool's *finest the data has*); :func:`facts` says what a case has.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FILE = "subgrid-topo.asc"
NODATA = -9999.0
#: cells of a raster at most (REEF3D reads it on every process; text)
MOST = 25_000_000


@dataclass
class Raster:
    """Bed levels on square cells; ``z[0]`` the southern row, NaN: no data."""

    z: np.ndarray
    x0: float
    y0: float
    cell: float

    def text(self) -> str:
        """As an ESRI ASCII grid (the northern row first)."""
        ny, nx = self.z.shape
        head = (
            f"ncols {nx}\nnrows {ny}\nxllcorner {self.x0:.10g}\nyllcorner {self.y0:.10g}\n"
            f"cellsize {self.cell:.10g}\nNODATA_value {NODATA:g}\n"
        )
        rows = np.where(np.isfinite(self.z), self.z, NODATA)[::-1]
        return (
            head
            + "\n".join(
                " ".join(f"{v:.4g}" if v == NODATA else f"{v:.3f}" for v in row) for row in rows
            )
            + "\n"
        )


def read_header(path: str | Path) -> dict[str, float]:
    """The header of an ESRI ASCII grid: ncols, nrows, xllcorner, yllcorner, cellsize."""
    out: dict[str, float] = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for _ in range(6):
            parts = f.readline().split()
            if len(parts) != 2 or not parts[0][:1].isalpha():
                break
            out[parts[0].lower()] = float(parts[1])
    return out


def grid(points: np.ndarray, domain, cell: float) -> Raster:
    """Points (x, y, z) onto cells of ``cell`` over the domain (x1, x2, y1, y2): a plane
    through the three points around each centre, no data outside the points."""
    from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator

    x1, x2, y1, y2 = (float(v) for v in domain[:4])
    nx, ny = max(1, math.ceil((x2 - x1) / cell - 1e-6)), max(1, math.ceil((y2 - y1) / cell - 1e-6))
    if nx * ny > MOST:
        raise ValueError(f"{nx * ny / 1e6:.0f} million cells: take larger ones")
    points = np.asarray(points, float)
    points = points[np.isfinite(points).all(axis=1)]
    margin = 3 * cell
    near = (
        (points[:, 0] >= x1 - margin)
        & (points[:, 0] <= x2 + margin)
        & (points[:, 1] >= y1 - margin)
        & (points[:, 1] <= y2 + margin)
    )
    points = points[near]
    if len(points) < 4:
        raise ValueError("geo.dat has no points in the domain")
    x, y = x1 + (np.arange(nx) + 0.5) * cell, y1 + (np.arange(ny) + 0.5) * cell
    ax, i = np.unique(np.round(points[:, 0], 6), return_inverse=True)
    ay, j = np.unique(np.round(points[:, 1], 6), return_inverse=True)
    if len(ax) > 1 and len(ay) > 1 and len(ax) * len(ay) == len(points):  # a regular grid
        z = np.full((len(ay), len(ax)), np.nan)
        z[j, i] = points[:, 2]
        if np.isfinite(z).all():
            f = RegularGridInterpolator((ay, ax), z, bounds_error=False, fill_value=np.nan)
            yy, xx = np.meshgrid(y, x, indexing="ij")
            return Raster(f(np.stack([yy.ravel(), xx.ravel()], 1)).reshape(ny, nx), x1, y1, cell)
    f = LinearNDInterpolator(points[:, :2], points[:, 2])
    yy, xx = np.meshgrid(y, x, indexing="ij")
    return Raster(f(xx, yy), x1, y1, cell)


def spacing_of(setup) -> float | None:
    """The spacing of geo.dat's points (the finer direction), None without geo.dat."""
    from lagoonviz.core.data.setup import geo_spacing

    points = setup.geo_points(limit=10**9)
    if len(points) < 4:
        return None
    found = geo_spacing(points)
    if found is None:
        return None
    return float(min(found)) if isinstance(found, tuple) else float(found)


def from_setup(setup, cell: float | None = None) -> Raster:
    """The raster of a case from its geo.dat (``cell``: default the points' spacing)."""
    if cell is None:
        cell = spacing_of(setup)
        if cell is None:
            raise ValueError("the case has no geo.dat: make it in the Map tool")
        cell = float(f"{cell:.4g}")
    if not (math.isfinite(cell) and cell > 0):
        raise ValueError("the cell size must be larger than 0")
    points = setup.geo_points(limit=10**9)
    if len(points) < 4:
        raise ValueError("the case has no geo.dat: make it in the Map tool")
    return grid(points, setup.domain, cell)


def facts(setup) -> list[tuple[str, str, bool]]:
    """What a case has for the subgrid: [(name, text, is it a problem)]."""
    out = []
    size = setup.control.value("B 1") if setup.control is not None else None
    if size:
        out.append(("Cells of the grid", f"{size:g} m", False))
    geo = spacing_of(setup)
    if geo is None:
        out.append(("geo.dat", "none: make it in the Map tool", True))
    else:
        coarse = bool(size) and geo > 0.51 * size
        text = f"a point every {geo:.3g} m"
        if coarse:
            text += ": not finer than the grid; make it again with a finer spacing"
        out.append(("geo.dat", text, coarse))
    path = setup.path / FILE
    if path.is_file():
        try:
            head = read_header(path)
            cell = head["cellsize"]
            text = f"{int(head['ncols'])} × {int(head['nrows'])} cells of {cell:g} m"
            if size:
                text += f", {(size / cell) ** 2:.3g} per cell of the grid"
            out.append((FILE, text, bool(size) and cell > 0.51 * size))
        except (OSError, KeyError, ValueError):
            out.append((FILE, "not readable", True))
    return out
