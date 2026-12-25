# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The difference of two runs as a map: the run minus the reference, on the run's grid.

What a dike, a breakwater, another grid or a new version of the code changes. The runs may
have other grids, output intervals and solvers: the reference is looked up at the run's
points (:class:`lagoonviz.core.sampling.Places`) and between its two outputs around the
time shown. At every output, or over the whole run (the statistics maps of both,
:mod:`lagoonviz.core.statistics`, one minus the other).

A difference has, of every variable ``v`` that both have, ``v`` of the run, ``v_ref`` of the
reference and ``v_diff``; of a vector also the difference of the magnitudes, ``speed_diff``
for the velocity. A surface has ``level_diff``, how much higher it is, where both are wet;
with a water depth ``depth_diff``, dry land counting as 0 m, and ``flooded``: 1 where only
the run has water, -1 where only the reference has, 0 where both have. Where a run says
nothing (outside its domain, dry in both) there is no value.

CFD's free surface is cut from its volume and laid over the plan of its bed first
(:class:`WaterOverPlan`), so it is compared as the depth-averaged solvers' are.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from lagoonviz.core.data.mesh import SurfaceMesh
from lagoonviz.core.data.reef3d import Dataset, Frame
from lagoonviz.core.sampling import Places, _level
from lagoonviz.core.statistics import (
    ABOVE_BED,
    WET_DEPTH,
    depth_names,
    depth_of,
    edge_mended,
    wet_share,
)

#: what a difference can be of, the first there is unless asked
ROLES = ("amr", "free_surface", "water_surface", "volume", "bed", "seastate")
#: "at each output" or "over the whole run"
OVER = ("the time shown", "the whole run")
LEVEL, DEPTH, FLOODED, WET = "level", "depth", "flooded", "either_wet"
#: the statistics maps whose value is 0 where the water never came
_ZERO_DRY = ("max_depth", "wet_duration", "Hs", "eta_range", "velocity_max", "velocity_mean")

UNITS = {LEVEL: "m", DEPTH: "m", "eta": "m", "velocity": "m/s", "speed": "m/s", "Hs": "m"}


def sources(case) -> list[Dataset]:
    """The surfaces of a case that can be compared, the one taken unless asked first."""
    if case is None:
        return []
    main = case.main_datasets()
    found: list[Dataset] = []
    for role in ROLES:
        lead = main.get(role) or case.by_role(role)
        for dataset in [lead, *(d for d in case.datasets.values() if d.role == role)]:
            if dataset is None or dataset in found or dataset.role != role:
                continue
            if role in ("volume", "water_surface") and _plan(case, dataset) is None:
                continue
            if role == "volume" and not _level(dataset):
                continue
            found.append(dataset)
    return found


def partner(case, dataset) -> Dataset | None:
    """What of the reference goes with an output of the run: the same output, else the
    first that is water too (a bed: its bed)."""
    offered = sources(case)
    for same in (
        lambda d: d.key == dataset.key,
        lambda d: d.role == dataset.role and d.solver == dataset.solver,
        lambda d: d.role == dataset.role,
        lambda d: (
            (d.role in ("bed", "seastate")) == (dataset.role in ("bed", "seastate"))
            and d.role != "seastate"
        ),
    ):
        for one in offered:
            if same(one):
                return one
    return None


def _plan(case, dataset) -> Dataset | None:
    """The bed under a CFD surface, whose plan it is laid over."""
    beds = [d for d in case.datasets.values() if d.role == "bed"]
    own = [d for d in beds if d.solver == dataset.solver]
    return next(iter(own or beds), None)


def surface(case, dataset, still: float | None = None) -> Dataset:
    """A dataset with one height at every place: itself, or CFD's water over its plan
    (``still``: its still water level, for the elevation ``eta``; None: not known)."""
    if dataset.role not in ("volume", "water_surface"):
        return dataset
    key = f"{dataset.key}_plan"
    kept = case.__dict__.setdefault("_plans", {})
    found = kept.get(key)
    if found is None or len(found) != len(dataset):
        found = kept[key] = WaterOverPlan(key, dataset, _plan(case, dataset), still)
    return found


class WaterOverPlan(Dataset):
    """CFD's free surface (cut from its volume, or its P 180 surface) as a height over the
    plan of the bed: the highest water at each place, ``WL`` its depth (0: none)."""

    derived = True

    def __init__(self, key: str, water: Dataset, bed: Dataset, still: float | None = None) -> None:
        self.water, self.bed, self.still = water, bed, still
        self.level = _level(water)
        self._places: Places | None = None
        self._base: SurfaceMesh | None = None
        self._making = threading.Lock()
        super().__init__(key, water.solver, "free_surface", list(water.frames), water.folder)
        self.times = water.own_times
        self.time_offset = water.time_offset
        self.run_id = water.run_id

    def _describe(self, first: Frame) -> tuple[str, dict[str, int]]:
        own = {n: c for n, c in self.water.components.items() if c in (1, 3)}
        for name in ("phi", "VOF", "elevation", "topo", "solid"):
            own.pop(name, None)
        return "PolyData", {**own, "WL": 1, **({} if self.still is None else {"eta": 1})}

    @property
    def label(self) -> str:
        return self.water.label

    def written_span(self) -> tuple[float, float]:
        return self.water.written_span()

    def read(self, index: int, variables: list[str] | None = None, **_options) -> SurfaceMesh:
        names = self.components if variables is None else variables
        wanted = {v.partition(".")[0] for v in names}
        arrays = sorted(wanted & (set(self.components) - {"WL", "eta"}))
        if self.level is not None:
            name, value = self.level
            options = {"grid_lines": False, "water_side": name == "phi"}
            mesh = self.water.read_iso(index, name, value, arrays, **options)
        else:
            mesh = self.water.read(index, arrays)
        with self._making:
            if self._base is None:
                self._base = self.bed.read(0, [])
                self._places = Places(self._base.points[:, :2])
            base, places = self._base, self._places
            data = {n: np.full(len(base.points), np.nan) for n in arrays}
            z = np.full(len(base.points), np.nan)
            if mesh.n_triangles:
                places.look(mesh)
                z = places.values(mesh.points[:, 2])
                data = {n: places.values(mesh.point_data[n]) for n in arrays}
        depth = np.nan_to_num(z - base.points[:, 2], nan=0.0)
        points = base.points.copy()
        points[:, 2] = np.where(np.isfinite(z), z, points[:, 2])
        data["WL"] = np.maximum(depth, 0.0)
        if self.still is not None:
            data["eta"] = z - self.still
        found = {n: np.asarray(v, np.float32) for n, v in data.items()}
        return SurfaceMesh(points, base.triangles, found).with_normals()


# ======================================================================== the map
def _depth(values: dict[str, np.ndarray], names: tuple[str, ...]) -> np.ndarray:
    """The water depth from the arrays of :func:`depth_names` and the heights ``z``."""
    if names == ABOVE_BED:
        return values["z"] - values["bed"]
    return sum(values[n] for n in names)


class DifferenceDataset(Dataset):
    """A run's surface with the reference's values on it and their difference.

    ``times`` and ``reference_times``: the time of every output of both, the second as the
    first counts (shifted); None: maps over the whole run, one of each. ``known``: these are
    seconds, not output numbers."""

    def __init__(
        self,
        key: str,
        run: Dataset,
        reference: Dataset,
        times=None,
        reference_times=None,
        wet_depth: float = WET_DEPTH,
        known: bool = True,
        names: tuple[str, str] = ("the run", "the reference"),
    ) -> None:
        self.run, self.reference, self.names = run, reference, names
        self.still = times is None
        self._times = None if times is None else np.asarray(times, np.float64)
        self._others = None if reference_times is None else np.asarray(reference_times, np.float64)
        self.wet_depth = float(wet_depth)
        self._looking = threading.Lock()
        self._places: Places | None = None
        self._same: bool | None = None
        frames = [run.frames[0]] if self.still else list(run.frames)
        super().__init__(key, run.solver, "difference", frames, run.folder)
        if not self.still and known:
            self.times = self._times - run.time_offset
            self.time_offset = run.time_offset

    def _describe(self, first: Frame) -> tuple[str, dict[str, int]]:
        mine, other = self.run.components, self.reference.components
        hidden = {"wetdry", "ever_wet", "wet", *(("depth",) if depth_names(self.run) else ())}
        #: what both have
        self.common = {
            n: c for n, c in mine.items() if c in (1, 3) and other.get(n) == c and n not in hidden
        }
        self.depths = () if self.still else (depth_names(self.run), depth_names(self.reference))
        self.watery = bool(self.depths and all(self.depths))
        if self.run.role in ("bed", "seastate") or self.reference.role in ("bed", "seastate"):
            self.watery = False
        found: dict[str, int] = {}
        if not self.still:
            found |= {f"{LEVEL}_diff": 1, LEVEL: 1, f"{LEVEL}_ref": 1}
        if self.watery:
            found |= {f"{DEPTH}_diff": 1, DEPTH: 1, f"{DEPTH}_ref": 1}
        if self.watery or (self.still and "ever_wet" in mine and "ever_wet" in other):
            found |= {FLOODED: 1, WET: 1}
        for name, count in self.common.items():
            found |= {f"{name}_diff": count, name: count, f"{name}_ref": count}
            if count == 3:
                found[_magnitude(name)] = 1
        return "PolyData", found

    # ------------------------------------------------------------- what it is
    @property
    def surface_like(self) -> bool:
        return self.run.role != "amr"

    @property
    def label(self) -> str:
        what = f" ({self.run.label})" if self.still else f": {self.run.label}"
        return f"{self.names[0]} minus {self.names[1]}{what}"

    def written_span(self) -> tuple[float, float]:
        return self.run.written_span()

    def variables(self) -> list[str]:
        return [v for v in super().variables() if v != WET]

    def default_variable(self) -> str:
        order = [f"{LEVEL}_diff", "max_depth_diff", "Hs_diff", "elevation_change_diff"]
        if self.still and "Hs_diff" in self.components and not self._floods():
            order.insert(0, "Hs_diff")
        for name in order:
            if name in self.components:
                return name
        return next((n for n in self.components if n.endswith("_diff")), "none")

    def _floods(self) -> bool:
        """Whether a map over the run has land that stayed dry."""
        wet = self.run.read(0, ["ever_wet"]).point_data.get("ever_wet")
        return wet is not None and bool((np.asarray(wet) < 0.5).any())

    # ------------------------------------------------------------- reading
    def _around(self, index: int) -> list[tuple[int, float]]:
        """The reference's outputs at an output of the run, with their shares; none: the
        reference has none at that time."""
        if self.still:
            return [(0, 1.0)]
        time, others = float(self._times[index]), self._others
        step = float(np.median(np.diff(others))) if len(others) > 1 else 0.0
        near = 1e-3 * step + 1e-9
        k = int(np.searchsorted(others, time + near, "right")) - 1
        if k < 0:
            return [(0, 1.0)] if others[0] - time <= step else []
        if k == len(others) - 1:
            return [(k, 1.0)] if time - others[k] <= 1.001 * step + 1e-9 else []
        share = (time - others[k]) / (others[k + 1] - others[k])
        if share <= 1e-3:
            return [(k, 1.0)]
        return [(k, 1.0 - share), (k + 1, share)]

    def between(self, index: int) -> bool:
        """Whether the reference is taken between two of its outputs there."""
        return len(self._around(index)) > 1

    def _on(self, points, mesh: SurfaceMesh, names, depths) -> dict[str, np.ndarray]:
        """Arrays of the reference (and its height, ``z``) at the run's points."""
        data = {n: mesh.point_data[n] for n in names}
        data["z"] = mesh.points[:, 2]
        if mesh.points.shape == points.shape and np.array_equal(mesh.points[:, :2], points[:, :2]):
            return {n: np.asarray(v, np.float64) for n, v in data.items()}
        with self._looking:
            places = self._places
            if places is None or not np.array_equal(places.plan, points[:, :2]):
                places = Places(points[:, :2])
                places.plan = points[:, :2].copy()
                self._places = places
            places.look(mesh)
            found = {n: places.values(v) for n, v in data.items()}
            nodes, weights = places.nodes, places.weights
        if depths:  # at the water's edge the level of the wet corners, not the land's
            depth = np.nan_to_num(depth_of(mesh, depths))
            share = weights * (depth > self.wet_depth)[nodes]
            total = share.sum(axis=1)
            edge = np.flatnonzero((nodes[:, 0] >= 0) & (total > 1e-6) & (total < 1 - 1e-6))
            for name in {"z", "eta"} & set(found):
                corners = np.asarray(data[name], np.float64)[nodes[edge]]
                corners = np.where(share[edge] > 0, corners, 0.0)
                found[name][edge] = (corners * share[edge]).sum(axis=1) / total[edge]
        return found

    def read(self, index: int = 0, variables: list[str] | None = None, **_options) -> SurfaceMesh:
        wanted = set(self.components)
        if variables is not None:
            wanted &= {v.partition(".")[0] for v in variables}
            wanted |= {WET} & set(self.components)
        base = {
            n for n in self.common
            if wanted & {n, f"{n}_ref", f"{n}_diff", *((_magnitude(n),) * (self.common[n] == 3))}
        }  # fmt: skip
        extra = {"ever_wet"} if self.still and FLOODED in self.components else set()
        mine_depth, other_depth = self.depths if self.watery else ((), ())
        mine_edge = wet_share(self.run) if mine_depth else ()
        other_edge = wet_share(self.reference) if other_depth else ()
        names = sorted({*base, *mine_depth, *mine_edge, *extra})
        mesh = self.run.read(0 if self.still else index, names)
        mesh = edge_mended(mesh, mine_depth, mine_edge, self.wet_depth)
        points = mesh.points
        a = {n: np.asarray(mesh.point_data[n], np.float64) for n in {*base, *mine_depth, *extra}}
        a["z"] = points[:, 2].astype(np.float64)
        parts = []
        for k, share in self._around(index):
            names = sorted({*base, *other_depth, *extra})
            theirs = self.reference.read(k, sorted({*names, *other_edge}))
            theirs = edge_mended(theirs, other_depth, other_edge, self.wet_depth)
            parts.append((share, self._on(points, theirs, names, other_depth)))
        if not parts:
            empty = np.full(len(points), np.nan)
            b = {n: np.full_like(v, np.nan) for n, v in a.items()}
            b |= {n: empty for n in other_depth}
        else:
            b = _mixed(parts)
        data = self._made(a, b, base, mine_depth, other_depth)
        found = {n: np.asarray(v, np.float32) for n, v in data.items() if n in wanted}
        return SurfaceMesh(points, mesh.triangles, found).with_normals()

    def _made(self, a, b, base, mine_depth, other_depth) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        there = np.isfinite(b["z"])  # the reference has this place
        wet_a = wet_b = None
        if self.watery:
            depth_a = np.nan_to_num(_depth(a, mine_depth), nan=0.0)
            depth_b = np.where(there, np.nan_to_num(_depth(b, other_depth)), np.nan)
            wet = self.wet_depth
            if ABOVE_BED in (mine_depth, other_depth):  # (two heights in single precision)
                wet += 8.0 * float(np.spacing(np.float32(np.nanmax(np.abs(a["z"])))))
            wet_a, wet_b = depth_a > wet, depth_b > wet
            depth_a, depth_b = np.where(wet_a, depth_a, 0.0), np.where(there & ~wet_b, 0.0, depth_b)
        elif self.still and "ever_wet" in a and "ever_wet" in b:
            wet_a, wet_b = a["ever_wet"] > 0.5, b["ever_wet"] > 0.5
        either = np.ones(len(there), bool) if wet_a is None else wet_a | wet_b
        both = there if wet_a is None else wet_a & wet_b
        if wet_a is not None:
            out[WET] = either.astype(float)
            flooded = wet_a.astype(float) - wet_b
            out[FLOODED] = np.where(there & either, flooded, np.nan)
        if self.watery:
            out[DEPTH] = np.where(either, depth_a, np.nan)
            out[f"{DEPTH}_ref"] = np.where(either, depth_b, np.nan)
            out[f"{DEPTH}_diff"] = out[DEPTH] - out[f"{DEPTH}_ref"]
        if not self.still:
            out[LEVEL] = a["z"] if wet_a is None else np.where(wet_a, a["z"], np.nan)
            out[f"{LEVEL}_ref"] = b["z"] if wet_b is None else np.where(wet_b, b["z"], np.nan)
            out[f"{LEVEL}_diff"] = np.where(both, a["z"] - b["z"], np.nan)
        for name in base:
            va, vb = a[name], b[name]
            if wet_a is not None:
                zero = name in ("velocity", "WL", "waterlevel") or name.startswith(_ZERO_DRY)
                va = _where_dry(va, wet_a, there | True, either, zero)
                vb = _where_dry(vb, wet_b, there, either, zero)
            out[name], out[f"{name}_ref"], out[f"{name}_diff"] = va, vb, va - vb
            if self.common[name] == 3:
                out[_magnitude(name)] = np.linalg.norm(va, axis=1) - np.linalg.norm(vb, axis=1)
        return out


def _magnitude(name: str) -> str:
    return "speed_diff" if name == "velocity" else f"{name}_magnitude_diff"


def _where_dry(values, wet, there, either, zero: bool) -> np.ndarray:
    """A run's values: nothing where it is dry, or 0 for what dry land has none of, where
    the other has water."""
    dry = np.where(there & either, 0.0, np.nan) if zero else np.full(len(wet), np.nan)
    if values.ndim == 2:
        return np.where(wet[:, None], values, dry[:, None])
    return np.where(wet, values, dry)


def _mixed(parts) -> dict[str, np.ndarray]:
    """The reference between two outputs: each value linearly (dry land has the height of
    its bed and no depth, so water that arrives between them rises from there)."""
    if len(parts) == 1:
        return parts[0][1]
    return {n: sum(share * found[n] for share, found in parts) for n in parts[0][1]}


# ======================================================================== numbers
@dataclass
class Numbers:
    """A difference in numbers, every place counting by its area."""

    variable: str
    mean: float = float("nan")
    rms: float = float("nan")
    highest: float = float("nan")
    highest_at: tuple[float, float] = (float("nan"), float("nan"))
    lowest: float = float("nan")
    lowest_at: tuple[float, float] = (float("nan"), float("nan"))
    #: the area compared [m2]
    area: float = 0.0
    #: water in the run and in the reference, in the run alone, in the reference alone [m2]
    wet: float | None = None
    wet_reference: float | None = None
    only_run: float | None = None
    only_reference: float | None = None

    def lines(self, shift=(0.0, 0.0)) -> list[str]:
        """What to say of it."""
        if not self.area:
            return [f"{self.variable}: nothing to compare at this time"]

        def at(place) -> str:
            far = zip(place, shift, strict=True)
            return ", ".join(f"{v + s:.1f}" if s else f"{v:.6g}" for v, s in far)

        out = [
            f"{self.variable}: mean {self.mean:.3g}, rms {self.rms:.3g}",
            f"highest {self.highest:.3g} at ({at(self.highest_at)}), "
            f"lowest {self.lowest:.3g} at ({at(self.lowest_at)})",
        ]
        if self.variable == FLOODED:  # (1 and -1: their mean says nothing)
            out = []
        if self.wet is not None and (self.only_run or self.only_reference or not out):
            out.append(
                f"flooded: {_area(self.wet)}, reference {_area(self.wet_reference)}; "
                f"only the run {_area(self.only_run)}, only the reference "
                f"{_area(self.only_reference)}"
            )
        return out


def _area(value: float) -> str:
    if value >= 1e6:
        return f"{value / 1e6:.4g} km²"
    return f"{value:,.0f} m²" if value >= 1000 else f"{value:.3g} m²"


def numbers(mesh: SurfaceMesh, variable: str) -> Numbers:
    """The numbers of a difference map's ``variable`` (a vector: of its magnitude)."""
    p = mesh.points.astype(np.float64)
    t = mesh.triangles.astype(np.int64)
    u, v = p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]
    third = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / 6.0
    weight = np.bincount(t.ravel(), np.repeat(third, 3), minlength=len(p))
    values = np.asarray(mesh.scalar(variable), np.float64)
    ok = np.isfinite(values) & (weight > 0)
    out = Numbers(variable)
    if FLOODED in mesh.point_data:
        flooded = mesh.point_data[FLOODED]
        only_run, only_ref = (float(weight[flooded == s].sum()) for s in (1, -1))
        both = float(weight[flooded == 0].sum())
        out.wet, out.wet_reference = both + only_run, both + only_ref
        out.only_run, out.only_reference = only_run, only_ref
    if not ok.any():
        return out
    w, found = weight[ok], values[ok]
    out.area = float(w.sum())
    out.mean = float((w * found).sum() / out.area)
    out.rms = float(np.sqrt((w * found**2).sum() / out.area))
    where = np.flatnonzero(ok)
    for name, k in (("highest", np.argmax(found)), ("lowest", np.argmin(found))):
        setattr(out, name, float(found[k]))
        setattr(out, f"{name}_at", (float(p[where[k], 0]), float(p[where[k], 1])))
    return out


def over_time(dataset: DifferenceDataset, variable: str, times, progress=None) -> str:
    """The numbers at every output as a CSV table."""
    rows = ["time [s],mean,rms,lowest,highest,flooded [m2],flooded in the reference [m2]"]
    for k in range(len(dataset.frames)):
        if progress is not None:
            progress(k / len(dataset.frames), f"Output {k + 1} of {len(dataset.frames)}")
        known = [variable, *((FLOODED,) if FLOODED in dataset.components else ())]
        n = numbers(dataset.read(k, known), variable)
        cells = (times[k], n.mean, n.rms, n.lowest, n.highest, n.wet, n.wet_reference)
        rows.append(",".join("" if v is None or v != v else f"{v:.7g}" for v in cells))
    return "\n".join(rows) + "\n"


__all__ = [
    "DifferenceDataset", "Numbers", "OVER", "WaterOverPlan", "numbers", "over_time", "partner",
    "sources", "surface",
]  # fmt: skip
