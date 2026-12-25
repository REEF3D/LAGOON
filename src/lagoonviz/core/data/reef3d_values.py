# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Values and pieces as REEF3D writes them: cut, joined and read at the water's side."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import numpy as np

from lagoonviz.core.data.mesh import (
    SurfaceMesh,
    orient_by_field,
    plan_level,
    scalar_values,
    with_grid_lines,
)

log = logging.getLogger("lagoonviz.core.data.reef3d")


def _lines_mesh(lines: list[np.ndarray], grid) -> SurfaceMesh:
    """Polylines as one mesh of segments, with every field of ``grid`` sampled."""
    if not lines:
        empty = np.zeros((0, 3), np.float32)
        return SurfaceMesh(
            empty, np.zeros((0, 3), np.uint32), {}, segments=np.zeros((0, 2), np.uint32)
        )
    points = np.concatenate(lines)
    starts = np.cumsum([0] + [len(line) for line in lines[:-1]])
    segments = np.concatenate(
        [
            np.stack([s + np.arange(len(line) - 1), s + np.arange(1, len(line))], axis=1)
            for s, line in zip(starts, lines, strict=True)
        ]
    )
    data = {name: grid.sample(name, points)[0].astype(np.float32) for name in grid.fields}
    return SurfaceMesh(
        points.astype(np.float32),
        np.zeros((0, 3), np.uint32),
        data,
        segments=segments.astype(np.uint32),
    )


def _cut_piece(cut: tuple, variable: str, value: float, grid_lines: bool) -> SurfaceMesh:
    """The iso-surface where ``variable`` is ``value`` in one piece (``cut``: the
    piece and its cells, :meth:`Dataset._iso_piece`), facing the rising field."""
    piece, connectivity, offsets, types = cut
    field = scalar_values(piece.point_data, variable)
    if field is None:
        raise ValueError("an iso-surface needs a variable")
    distance = field.astype(np.float64) - value
    plan = plan_level(distance, connectivity, offsets, types, True)
    plan = orient_by_field(plan, piece.points, field)
    if grid_lines:
        plan = with_grid_lines(plan, distance, connectivity, offsets, types)
    return plan.apply(piece.points, piece.point_data)


def whole_eta(points: np.ndarray, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The arrays of an FNPF free surface with the elevation and the potential as they are:
    in a flume of one cell across, FNPF until late 2026 wrote ``eta`` and ``Fifsf`` as half
    of theirs (3/4 at its two ends: ghost cells of 0 in the mean), while the surface itself
    was right. Seen by the heights: they change twice as much as ``eta``."""
    eta = data.get("eta")
    if eta is None or eta.ndim != 1 or len(eta) < 6:
        return data
    x, y = points[:, 0], points[:, 1]
    if not np.all((y == y.min()) | (y == y.max())):  # (more than one cell across)
        return data
    e, z = eta.astype(np.float64), points[:, 2].astype(np.float64)
    ok = np.isfinite(e) & np.isfinite(z) & (x > x.min()) & (x < x.max())
    if ok.sum() < 6:
        return data
    moves = float(np.abs(e[ok]).max())
    if moves < 1e-5 * max(float(np.abs(z[ok]).max()), 1e-3):
        return data  # (still water: nothing to see it by)
    level = float(np.median(z[ok] - 2.0 * e[ok]))
    ok &= np.abs(e) > 0.1 * moves  # (where the waves are by now)
    if np.median(np.abs(z[ok] - level - 2.0 * e[ok])) > 0.01 * moves:
        return data
    factor = np.where((x > x.min()) & (x < x.max()), 2.0, 4.0 / 3.0).astype(np.float32)
    return {n: (v * factor if n in ("eta", "Fifsf") else v) for n, v in data.items()}


def _empty_surface() -> SurfaceMesh:
    return SurfaceMesh(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32), {})


#: arrays of the free surface that stay its own (where it is, which grid), not the water's
OWN_ARRAYS = ("phi", "elevation", "level", "covered")


def water_side_values(
    surface: SurfaceMesh, below: SurfaceMesh, deeper: SurfaceMesh | None, depth: float
) -> SurfaceMesh:
    """``surface`` (phi at 0) with the values of the water under it, taken at phi =
    ``depth`` (``below``) and 2 ``depth`` (``deeper``). The points of each layer are
    lifted against their normals (an iso-surface faces the rising phi, into the water)
    onto the free surface, and each point of ``surface`` gets the inverse distance
    weighted values of the four nearest lifted points of each layer.

    The pressure is extrapolated linearly up to phi = 0 (2 p(depth) - p(2 depth)): the
    hydrostatic pressure of the layer taken out. The velocity and the other variables
    are those at ``depth``, not extrapolated: in a thin, fast layer (a spillway's
    chute, a jet) 2 ``depth`` lies near the bed or across the layer, where the flow is
    another, and 2 v(depth) - v(2 depth) doubled the velocity. Points without the
    layers they need within twice ``depth`` keep their own values (``deeper`` None: the
    pressure its own)."""
    first, close = _lifted_values(surface, below, depth, 2.0 * depth)
    second, close_too = {}, close
    if deeper is not None:
        second, close_too = _lifted_values(surface, deeper, 2.0 * depth, 2.0 * depth)
    data = dict(surface.point_data)
    for name, value in first.items():
        if name in OWN_ARRAYS or name not in data:
            continue
        if _is_pressure(name):
            if name not in second:
                continue
            guess, near = 2.0 * value - second[name], close & close_too
        else:
            guess, near = value, close
        own = np.array(data[name], copy=True)
        own[near] = guess[near].astype(own.dtype, copy=False)
        data[name] = own
    return replace(surface, point_data=data)


def _by_level(cuts: list[tuple]) -> dict[int, list[tuple]]:
    """The pieces an iso-surface is cut from by their grid level (their ``level``
    array; without it, or a volume's own pieces: 0)."""
    groups: dict[int, list[tuple]] = {}
    for cut in cuts:
        levels = cut[0].point_data.get("level")
        level = 0
        if levels is not None and len(levels):
            top = float(np.nanmax(levels))
            level = int(round(top)) if np.isfinite(top) else 0
        groups.setdefault(level, []).append(cut)
    return groups


def _group_height(cuts: list[tuple], level: float) -> float:
    """The cell height of a grid level's pieces: a refined block's (even), the
    volume's own at ``level`` (the free surface's middle height; the tallest)."""
    heights = []
    for cut in cuts:
        points = cut[0].points
        if getattr(cut[0], "block", False):
            z = np.unique(np.round(points[:, 2].astype(np.float64), 7))
            heights.append(float(np.min(np.diff(z))) if len(z) > 1 else 0.0)
        else:
            heights.append(_cell_height(points, level))
    return max(heights, default=0.0)


def _is_pressure(name: str) -> bool:
    """A pressure (hydrostatic in the water: extrapolated up to the surface)."""
    return "pressure" in name.lower()


def _lifted_values(surface: SurfaceMesh, layer: SurfaceMesh, lift: float, reach: float):
    """The values of ``layer`` at the points of ``surface``, ``layer`` lifted by
    ``lift`` against its normals; and where a lifted point lies within ``reach``."""
    from scipy.spatial import cKDTree

    layer.with_normals()
    lifted = layer.points.astype(np.float64) - lift * layer.normals.astype(np.float64)
    k = min(4, len(lifted))
    # on every core (the nearest points of a large free surface: a third of its time)
    distance, index = cKDTree(lifted).query(surface.points.astype(np.float64), k=k, workers=-1)
    if k == 1:
        distance, index = distance[:, None], index[:, None]
    weight = 1.0 / np.maximum(distance, 1e-6 * reach)
    weight /= weight.sum(axis=1, keepdims=True)
    mixed = {
        name: np.einsum("nk,nk...->n...", weight, np.asarray(values, np.float64)[index])
        for name, values in layer.point_data.items()
        if name not in OWN_ARRAYS
    }
    return mixed, distance[:, 0] <= reach


def _cell_height(points: np.ndarray, level: float) -> float:
    """The height of a grid's cells at ``level`` (0: the grid does not reach it)."""
    heights = np.unique(np.round(points[:, 2].astype(np.float64), 7))
    above = int(np.searchsorted(heights, level))
    if above <= 0 or above >= len(heights):
        return 0.0
    return float(heights[above] - heights[above - 1])


_CTRL: dict[Path, dict[str, list[str]]] = {}


def _ctrl(folder: Path) -> dict[str, list[str]]:
    """The commands of the case's ctrl.txt (in ``folder`` or up to two folders above,
    as a store's output groups lie in it): "F 45" -> its first line's values."""
    folder = Path(folder)
    if folder not in _CTRL:
        found: dict[str, list[str]] = {}
        for where in (folder, *list(folder.parents)[:2]):
            ctrl = where / "ctrl.txt"
            if ctrl.is_file():
                try:
                    for line in ctrl.read_text(errors="replace").splitlines():
                        words = line.split()
                        if len(words) > 2 and words[0].isalpha() and words[1].isdigit():
                            found.setdefault(f"{words[0]} {words[1]}", words[2:])
                except OSError:
                    pass
                break
        _CTRL[folder] = found
    return _CTRL[folder]


def plic_case(folder: Path) -> bool:
    """A CFD run with VOF-PLIC (F 80 4 in its ctrl.txt): a sharp interface, no level
    set band."""
    words = _ctrl(folder).get("F 80")
    try:
        return bool(words) and int(float(words[0])) == 4
    except ValueError:
        return False


def _interface_cells(folder: Path) -> float:
    """The interface band in cells: F 45 of the case's ctrl.txt, default 2.1; a
    VOF-PLIC run (F 80 4): half a cell, its density is not smoothed over a band."""
    if plic_case(folder):
        return 0.5
    words = _ctrl(folder).get("F 45")
    try:
        return float(words[0]) if words else 2.1
    except ValueError:
        return 2.1


def plic_marker_phi(dataset) -> bool:
    """A VOF-PLIC run (F 80 4) whose phi is REEF3D's phase marker (+1 water, -1 air,
    (vof - 0.5) dz in the interface cells), as REEF3D wrote it before it printed the
    distance to the PLIC planes: phi = 0 of the marker lies at the cell centres (flat
    terraces); the free surface of such a run is drawn at VOF = 0.5. Known from a
    sample of phi: the marker is exactly 1 or -1 almost everywhere (at least 60 % of
    the values: a level set nowhere)."""
    components = getattr(dataset, "components", {}) or {}
    if "phi" not in components or "VOF" not in components:
        return False
    if not plic_case(dataset.folder):
        return False
    try:
        values = dataset.sample_values(0, "phi")
    except (OSError, ValueError, KeyError, IndexError) as error:
        log.debug("%s: phi not sampled (%s)", dataset.folder, error)
        return False
    if values is None:
        return False
    values = np.asarray(values, np.float64).ravel()
    values = values[np.isfinite(values)]
    return values.size > 0 and float(np.mean(np.abs(values) == 1.0)) >= 0.6


def _joined(parts: list[SurfaceMesh]) -> SurfaceMesh:
    """The surfaces cut from each MPI piece as one mesh."""
    points = np.concatenate([p.points for p in parts])
    shift = np.cumsum([0] + [p.points.shape[0] for p in parts[:-1]])
    triangles = np.concatenate(
        [p.triangles.astype(np.int64) + s for p, s in zip(parts, shift, strict=True)]
    )
    names = set.intersection(*(set(p.point_data) for p in parts)) if parts else set()
    data = {name: np.concatenate([p.point_data[name] for p in parts]) for name in names}
    outlines = None
    if parts and all(p.outlines is not None for p in parts):  # a slice's grid lines
        outlines = np.concatenate(
            [p.outlines.astype(np.int64) + s for p, s in zip(parts, shift, strict=True)]
        ).astype(np.uint32)
    normals = None
    if parts and all(p.normals is not None for p in parts):  # known: not made again
        normals = np.concatenate([p.normals for p in parts]).astype(np.float32, copy=False)
    mesh = SurfaceMesh(
        points,
        np.ascontiguousarray(triangles, dtype=np.uint32),
        data,
        outlines=outlines,
        normals=normals,
    )
    return mesh.with_normals()
