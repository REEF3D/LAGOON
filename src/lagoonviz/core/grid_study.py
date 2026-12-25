# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Grid convergence: the same case on coarser and finer grids, and what the results on
them say about the grid's error (no Qt).

:func:`with_cell_size` writes a case's grid anew with another cell size, all directions
alike. In a campaign it is the parameter *Cell size of the whole grid* (dx);
:func:`cell_sizes` gives the sizes of a study.

:func:`convergence` takes a number from three or more grids and fits
φ(h) = φ0 + α h^p to it: the observed order p, the value φ0 without grid error and the
uncertainty of the finest grid. The way is that of Eça and Hoekstra (J. Comput. Phys.
262, 2014) in short, with three grids the grid convergence index of Roache and of Celik
et al. (J. Fluids Eng. 130, 2008): the uncertainty is 1.25 times the estimated error,
where the order is as it should be (0.5 to 2.1), else 3 times, with an order not above 2;
where the values do not converge one way, 3 times their range.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from lagoonviz.core.data.controlfile import CONTROL, ControlFile, catalog_for

#: grids stretched in a way that has cell sizes of its own (B 101 - B 103)
_OWN_SIZES = {8, 9, 10, 11}


def grid_of(control: ControlFile) -> tuple[tuple[float, ...], tuple[int, int, int]] | None:
    """(domain, cells) of a control.txt with one box (B 10) and B 1 or B 2; None for
    other grids (several blocks, a corridor, the extent from geo.dat)."""
    boxes = [v for v in control.all("B 10") if len(v) >= 6]
    if len(boxes) != 1 or control.int("G 50", 0) or control.int("G 20", 0):
        return None
    xs, xe, ys, ye, zs, ze = box = tuple(boxes[0][:6])
    if min(xe - xs, ye - ys, ze - zs) <= 0:
        return None
    counts = control.values("B 2")
    if counts and len(counts) >= 3 and min(counts[:3]) > 0:
        return box, (int(counts[0]), int(counts[1]), int(counts[2]))
    dx = control.value("B 1")
    if not dx or dx <= 0:
        return None
    return box, tuple(max(1, round((b - a) / dx)) for a, b in ((xs, xe), (ys, ye), (zs, ze)))


def cell_size(control: ControlFile) -> float | None:
    """The cell size along x (None: a grid :func:`with_cell_size` cannot change)."""
    grid = grid_of(control)
    if grid is None:
        return None
    (xs, xe, *_), (nx, _ny, _nz) = grid
    return (xe - xs) / nx


def with_cell_size(files: dict[str, ControlFile], dx: float) -> None:
    """Change the grid of ``files`` (ctrl.txt, control.txt) to cells of ``dx`` along x,
    the others in proportion (layers in z too). A 2D case stays one cell wide: its width
    goes with the cells, and so does every y in it (gauges, structures)."""
    control = files[CONTROL]
    grid = grid_of(control)
    if grid is None:
        raise ValueError("the cell size can only vary for a grid of one box (B 10 with B 1 or B 2)")
    for code in ("B 101", "B 102", "B 103"):
        if control.int(code, 0) in _OWN_SIZES:
            raise ValueError(f"the grid's stretching ({code}) has cell sizes of its own")
    if not dx > 0:
        raise ValueError("the cell size must be above 0")
    (xs, xe, ys, ye, zs, ze), (nx, ny, nz) = grid
    was = (xe - xs) / nx
    factor = was / dx
    if abs(factor - 1.0) < 1e-9:
        return
    new = [max(round(n * factor), 1) for n in (nx, ny, nz)]
    if new[0] < 4:
        raise ValueError(f"cells of {dx:g} m: {new[0]} along the whole domain")
    if ny == 1:
        new[1] = 1
        scale = ((xe - xs) / new[0]) / was
        for name, file in files.items():
            _scale_y(file, catalog_for(name), ys, scale)
    control.set("B 2", new)


def _scale_y(file: ControlFile, catalog, origin: float, scale: float) -> None:
    """Every y of a file's commands, from ``origin`` on in proportion."""
    for code in file.codes():
        info = catalog.get(code)
        names = info.names() if info is not None else []
        places = [k for k, name in enumerate(names) if name.lower().startswith("y")]
        if not places:
            continue
        for number, entry in enumerate(file.entries(code)):
            values = entry.numbers()
            if values is None:
                continue
            for k in places:
                if k < len(values):
                    values[k] = float(f"{origin + (values[k] - origin) * scale:.9g}")
            file.set(code, values, number)


def cell_sizes(control: ControlFile, grids: int = 3, ratio: float = 1.5, finer: int = 0) -> list:
    """The cell sizes of a study, from the coarsest to the finest: ``ratio`` between
    them, ``finer`` of them finer than the case's own; each fits the domain's length."""
    grid = grid_of(control)
    if grid is None:
        raise ValueError("a grid study needs a grid of one box (B 10 with B 1 or B 2)")
    (xs, xe, *_), (nx, _ny, _nz) = grid
    out = []
    for k in range(grids - 1, -1, -1):
        cells = max(round(nx * ratio ** (finer - k)), 4)
        out.append(float(f"{(xe - xs) / cells:.7g}"))
    return list(dict.fromkeys(out))


# ======================================================================== the analysis
@dataclass
class Convergence:
    """What the values on several grids say."""

    #: from the finest to the coarsest
    sizes: list[float]
    values: list[float]
    #: "converges", "slow", "fast" (an order out of 0.5 - 2.1), "none"
    kind: str = "none"
    order: float = math.nan
    #: the value without grid error (φ0); nan when they do not converge
    limit: float = math.nan
    #: α of φ0 + α h^p, for the curve
    slope: float = math.nan
    #: the order of the curve (the observed one, or 2 where that is above it)
    used: float = math.nan
    #: of the finest grid's value, as large as the value itself is
    uncertainty: float = math.nan

    @property
    def percent(self) -> float:
        """The uncertainty of the finest grid in % of its value."""
        value = self.values[0]
        return 100.0 * self.uncertainty / abs(value) if value else math.nan

    def curve(self, count: int = 60) -> tuple[list[float], list[float]]:
        """(h, φ) of the fit from h = 0 to the coarsest grid; empty without one."""
        if self.kind == "none":
            return [], []
        h = np.linspace(0.0, max(self.sizes), count)
        return h.tolist(), (self.limit + self.slope * h**self.used).tolist()

    def text(self, unit: str = "") -> str:
        unit = f" {unit}" if unit else ""
        share = f" ({self.percent:.2g} %)" if self.percent < 100.0 else ""
        finest = f"{self.values[0]:.4g}{unit} on the finest grid ({self.sizes[0]:.3g} m)"
        if self.kind == "none":
            return (
                f"{finest} ± {self.uncertainty:.2g}{share}: the values do not "
                "converge one way, so it is three times their range"
            )
        note = {
            "converges": "",
            "slow": "; an order below 0.5: the grids are too coarse for a safe estimate",
            "fast": "; an order above 2.1: more grids would make it safer",
        }[self.kind]
        return (
            f"{finest} ± {self.uncertainty:.2g}{share}, without grid error "
            f"{self.limit:.4g}{unit}, observed order {self.order:.2g}{note}"
        )


def convergence(sizes, values) -> Convergence:
    """The analysis of values on three grids or more (module doc). ValueError with
    fewer, or when the grids differ too little."""
    pairs = sorted((float(h), float(v)) for h, v in zip(sizes, values, strict=True))
    if len({h for h, _ in pairs}) < 3:
        raise ValueError("three grids or more are needed")
    h = np.array([p[0] for p in pairs])
    phi = np.array([p[1] for p in pairs])
    if h[-1] / h[0] < 1.2:
        raise ValueError("the grids are too alike: the coarsest at least 1.2 times the finest")
    out = Convergence(h.tolist(), phi.tolist())
    span = float(np.ptp(phi))
    if span <= 1e-12 * max(abs(phi).max(), 1e-300):
        out.kind, out.order, out.used = "converges", 2.0, 2.0
        out.limit, out.slope, out.uncertainty = float(phi[0]), 0.0, 0.0
        return out
    order, misfit = _observed(h, phi)
    if order is None or misfit > 0.5 * span / math.sqrt(len(h)):
        out.uncertainty = 3.0 * span
        return out
    out.order = order
    out.kind = "slow" if order < 0.5 else "fast" if order > 2.1 else "converges"
    out.used = min(order, 2.0) if out.kind == "fast" else order
    limit, slope, sigma = _fit(h, phi, out.used)
    out.limit, out.slope = limit, slope
    error = abs(slope) * h[0] ** out.used
    if out.kind == "slow":  # (a small order makes the error estimate run away)
        error = min(error, span * 1.25)
    safety = 1.25 if out.kind == "converges" else 3.0
    left = abs(phi[0] - (limit + slope * h[0] ** out.used))
    out.uncertainty = float(safety * error + sigma + left)
    return out


def _fit(h: np.ndarray, phi: np.ndarray, order: float) -> tuple[float, float, float]:
    """φ0 and α for an order, by least squares, and the standard deviation left."""
    a = np.column_stack([np.ones_like(h), h**order])
    (limit, slope), *_ = np.linalg.lstsq(a, phi, rcond=None)
    left = phi - a @ np.array([limit, slope])
    free = max(len(h) - 3, 1)
    return float(limit), float(slope), float(math.sqrt((left @ left) / free))


def _observed(h: np.ndarray, phi: np.ndarray) -> tuple[float | None, float]:
    """(the order that fits best, the misfit left); None where none does: values that
    go up and down, or that differ more the finer the grid."""
    if len(h) == 3 and (phi[1] - phi[0]) * (phi[2] - phi[1]) <= 0:
        return None, math.inf
    scaled = h / h[-1]

    def left(order: float) -> float:
        return _fit(scaled, phi, order)[2]

    orders = np.linspace(0.05, 10.0, 400)
    best = int(np.argmin([left(p) for p in orders]))
    if best in (0, len(orders) - 1):
        return None, math.inf
    low, high = orders[best - 1], orders[best + 1]
    for _ in range(60):  # golden section
        a, b = high - 0.618034 * (high - low), low + 0.618034 * (high - low)
        low, high = (low, b) if left(a) < left(b) else (a, high)
    order = 0.5 * (low + high)
    return float(order), left(order)


__all__ = [
    "Convergence",
    "cell_size",
    "cell_sizes",
    "convergence",
    "grid_of",
    "with_cell_size",
]
