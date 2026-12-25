# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Statistics over time as maps: every point of a surface output (free surface, bed)
over a time window, as MIKE's and SMS's result statistics or Crayfish's temporal
aggregation:

- per variable (a vector: its magnitude): ``<v>_max``, ``<v>_min``, ``<v>_mean``,
  ``<v>_time_of_max`` (the simulation time) and ``<v>_change`` (last minus first:
  the bed's erosion and deposition);
- with the free surface's ``eta``: ``Hs`` = 4 times its standard deviation over the
  window (the significant wave height Hm0: wave penetration, harbour agitation),
  ``eta_range`` (highest crest to lowest trough) and ``setup`` (its mean);
- with a water depth (NHFLOW's WL, SFLOW's waterlevel, FNPF's depth + eta; or
  wetdry): ``first_wet`` (when the water first arrives, NaN where it never does),
  ``wet_duration`` [s], ``ever_wet`` (1/0: the maximum inundation), ``max_depth`` and
  ``max_level`` (the highest water level: run-up).

Waves and velocities count only while a point is wet, where the output says. The
map lies at the mean of the surface's heights over the window. The result is kept
in the case's ``LAGOON_Statistics`` folder (an .npz file per source and window), so a
session opens it again without reading the run.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from lagoonviz.core.data.mesh import SurfaceMesh, scalar_values

FOLDER = "LAGOON_Statistics"
#: a water depth above this [m] is wet (the default of an item)
WET_DEPTH = 0.01
#: variables of a free surface or bed taken without being asked for (those it has)
AUTO = {
    "free_surface": ("eta", "velocity"),
    "bed": ("elevation", "velocity", "bedload", "suspended", "shields"),
    "seastate": ("Hs", "Tp", "Tm01"),
}

Progress = Callable[[float, str], None]


@dataclass
class Recipe:
    """What a statistics map is made of: the source output, the window [s] (``end`` 0:
    to the last output), the variables (empty: :data:`AUTO`) and the wet depth."""

    source: str
    start: float = 0.0
    end: float = 0.0
    variables: list[str] = field(default_factory=list)
    wet_depth: float = WET_DEPTH

    def name(self) -> str:
        """The file name of its result."""
        text = json.dumps(asdict(self), sort_keys=True)
        digest = hashlib.sha1(text.encode()).hexdigest()[:10]
        safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in self.source)
        return f"{safe}-{digest}.npz"


def default_variables(dataset) -> list[str]:
    """The variables :data:`AUTO` names that a dataset has."""
    wanted = AUTO.get(dataset.role, ())
    found = [v for v in wanted if v in dataset.components]
    if not found:  # an output of its own kind: its scalars and vectors
        found = [n for n, c in dataset.components.items() if c in (1, 3)][:6]
    return found


#: the water depth of an output: NHFLOW's WL, SFLOW's waterlevel, FNPF's depth + eta
DEPTHS = (("WL",), ("waterlevel",), ("depth", "eta"))
#: ... or of a refined surface without these: its height above the bed it has with it
ABOVE_BED = ("bed",)


def depth_names(dataset) -> tuple[str, ...]:
    """The arrays an output's water depth is made of (:func:`depth_of`); () for none."""
    for names in DEPTHS:
        if all(dataset.components.get(n) == 1 for n in names):
            return names
    if dataset.role == "amr" and dataset.components.get("bed") == 1:
        return ABOVE_BED
    return ()


def depth_of(mesh: SurfaceMesh, names: tuple[str, ...]) -> np.ndarray:
    """The water depth at the points of an output read with :func:`depth_names`."""
    if names == ABOVE_BED:
        z = mesh.points[:, 2].astype(np.float64)
        return z - np.asarray(mesh.point_data["bed"], np.float64)
    return _water_depth(mesh.point_data, names)


def wet_share(dataset) -> tuple[str, ...]:
    """The array that says how many of the cells round a point are wet, if there is one."""
    return tuple(n for n in ("wetdry", "wet") if dataset.components.get(n) == 1)[:1]


def water_level(mesh: SurfaceMesh, depth: np.ndarray, wet: float, share=None) -> np.ndarray:
    """The water level at the points of a surface, NaN where it is dry.

    REEF3D writes a point's height as the mean of the cells round it: at the water's edge
    of wet ones and of dry land, which is no level. With ``share`` (:func:`wet_share`) such a
    point takes the mean of the wholly wet ones beside it, or of those that have theirs from
    these; one far from any keeps its own."""
    z = mesh.points[:, 2].astype(np.float64)
    level = np.where(depth > wet, z, np.nan)
    if share is None:
        return level
    share = np.nan_to_num(np.asarray(share, np.float64))
    edge = np.isfinite(level) & (share < 0.99)
    if not edge.any():
        return level
    whole = np.isfinite(level) & ~edge
    t = mesh.triangles[edge[mesh.triangles].any(axis=1)]
    a, b = t[:, [0, 1, 2, 1, 2, 0]].ravel(), t[:, [1, 2, 0, 0, 1, 2]].ravel()
    use = edge[a] & np.isfinite(level[b])
    a, b = a[use], b[use]
    for _step in range(12):
        use = ~whole[a] & whole[b]
        if not use.any():
            break
        count = np.bincount(a[use], minlength=len(z))
        some = count > 0
        level[some] = np.bincount(a[use], level[b[use]], len(z))[some] / count[some]
        whole |= some
    return level


def edge_mended(mesh: SurfaceMesh, depths, share, wet: float) -> SurfaceMesh:
    """A surface whose points at the water's edge lie at the level of the water beside them
    (:func:`water_level`; ``depths``, ``share``: the names of the arrays); dry land stays."""
    if not depths or not share or not mesh.n_points:
        return mesh
    data = mesh.point_data
    level = water_level(mesh, np.nan_to_num(depth_of(mesh, depths)), wet, data[share[0]])
    z = mesh.points[:, 2]
    changed = np.isfinite(level) & (level != z)
    if not changed.any():
        return mesh
    points = mesh.points.copy()
    points[changed, 2] = level[changed]
    return SurfaceMesh(points, mesh.triangles, data)


def wet_from(ctrl) -> float:
    """The water depth [m] above which land counts as wet: 1 cm, or a little more than the
    film a run leaves on its dry cells, its threshold of wetting and drying (A 244 of
    SFLOW, A 544 of NHFLOW in the control file ``ctrl``)."""
    try:
        film = max(float(ctrl.value(key, 0.0) or 0.0) for key in ("A 244", "A 544"))
    except (AttributeError, TypeError, ValueError):
        film = 0.0
    return WET_DEPTH if film < WET_DEPTH else round(1.05 * film, 9)


def uncertain(mesh: SurfaceMesh, names: tuple[str, ...]) -> float:
    """How far off a depth may be that is the difference of two heights in single
    precision [m]; 0 for one written as such."""
    if (names and names != ABOVE_BED) or not mesh.n_points:
        return 0.0
    return 8.0 * float(np.spacing(np.float32(np.abs(mesh.points[:, 2]).max())))


def _wetness(dataset) -> tuple[str, ...] | None:
    """How a dataset says where it is wet: the arrays of its water depth (DEPTHS),
    ("wetdry",), or None."""
    if dataset.role in ("free_surface", "seastate"):
        for names in DEPTHS:
            if all(dataset.components.get(n) == 1 for n in names):
                return names
    if "wetdry" in dataset.components:
        return ("wetdry",)
    return None


def _water_depth(point_data, names: tuple[str, ...]) -> np.ndarray:
    values = [np.asarray(point_data[n], np.float64) for n in names]
    return values[0] if len(values) == 1 else values[0] + values[1]


def compute(
    dataset, times: np.ndarray, recipe: Recipe, progress: Progress | None = None
) -> tuple[SurfaceMesh, dict]:
    """The statistics map of a dataset over the recipe's window: (the map, facts).
    ``times``: the simulation time of every frame of the dataset."""
    times = np.asarray(times, np.float64)
    end = recipe.end if recipe.end > 0 else float(times[-1])
    chosen = [k for k, t in enumerate(times) if recipe.start - 1e-9 <= t <= end + 1e-9]
    if len(chosen) < 2:
        raise ValueError(
            f"the window {recipe.start:g}–{end:g} s holds {len(chosen)} output(s): "
            "statistics need two at least"
        )
    variables = [v for v in (recipe.variables or default_variables(dataset))]
    unknown = [v for v in variables if v.partition(".")[0] not in dataset.components]
    if unknown:
        raise ValueError(f"{dataset.label} has no {', '.join(unknown)}")
    wet_by = _wetness(dataset)
    eta = "eta" if "eta" in dataset.components and dataset.role == "free_surface" else None
    share = wet_share(dataset) if wet_by and wet_by != ("wetdry",) else ()
    arrays = sorted({*variables, *(wet_by or ()), *([eta] if eta else []), *share})
    # how long each output stands for: half-way to its neighbours
    t = times[chosen]
    edges = np.concatenate([[t[0]], 0.5 * (t[1:] + t[:-1]), [t[-1]]])
    weight = np.diff(edges)
    first = None
    acc: dict[str, dict[str, np.ndarray]] = {}
    z_sum = None
    for number, (k, w) in enumerate(zip(chosen, weight, strict=True)):
        if progress is not None:
            progress(number / len(chosen), f"Output {number + 1} of {len(chosen)}")
        mesh = dataset.read(k, arrays)
        n = mesh.n_points
        if first is None:
            first = mesh
            z_sum = np.zeros(n)
            wet_time = np.zeros(n)
            wet_count = np.zeros(n)
            first_wet = np.full(n, np.nan)
            max_depth = np.full(n, -np.inf)
            max_level = np.full(n, -np.inf)
        elif n != first.n_points:
            raise ValueError(
                f"{dataset.label}: its points change from output to output (AMR, a "
                "restart with another grid): statistics need the same points throughout"
            )
        z = mesh.points[:, 2].astype(np.float64)
        z_sum += z
        if wet_by and wet_by != ("wetdry",):
            depth = _water_depth(mesh.point_data, wet_by)
            wet = depth > recipe.wet_depth
            max_depth = np.maximum(max_depth, np.where(np.isfinite(depth), depth, -np.inf))
            if share:
                level = water_level(mesh, depth, recipe.wet_depth, mesh.point_data[share[0]])
                z = np.where(wet, level, z)
        elif wet_by:
            wet = np.asarray(mesh.point_data["wetdry"], np.float64) > 0.5
        else:
            wet = np.ones(n, bool)
        if wet_by:
            first_wet = np.where(np.isnan(first_wet) & wet, times[k], first_wet)
            wet_time += np.where(wet, w, 0.0)
            max_level = np.maximum(max_level, np.where(wet, z, -np.inf))
        wet_count += wet
        series = {v: scalar_values(mesh.point_data, v) for v in variables}
        if eta and eta not in series:
            series[eta] = scalar_values(mesh.point_data, eta)
        for name, values in series.items():
            values = np.asarray(values, np.float64)
            a = acc.get(name)
            if a is None:
                a = acc[name] = {
                    "max": np.full(n, -np.inf),
                    "min": np.full(n, np.inf),
                    "sum": np.zeros(n),
                    "sq": np.zeros(n),
                    "weight": np.zeros(n),
                    "tmax": np.full(n, np.nan),
                    "first": values.copy(),
                    "last": values.copy(),
                }
            # waves and velocities only while wet (the depth itself always)
            always = name in ("WL", "waterlevel", "depth", "elevation")  # depths: always
            use = (np.ones(n, bool) if always else wet) & (np.isfinite(values))
            higher = use & (values > a["max"])
            a["tmax"] = np.where(higher, times[k], a["tmax"])
            a["max"] = np.where(higher, values, a["max"])
            a["min"] = np.where(use & (values < a["min"]), values, a["min"])
            a["sum"] += np.where(use, values * w, 0.0)
            a["sq"] += np.where(use, values * values * w, 0.0)
            a["weight"] += np.where(use, w, 0.0)
            a["last"] = np.where(np.isfinite(values), values, a["last"])
    if progress is not None:
        progress(1.0, "Statistics")
    data: dict[str, np.ndarray] = {}
    for name, a in acc.items():
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(a["weight"] > 0, a["sum"] / a["weight"], np.nan)
            var = np.where(a["weight"] > 0, a["sq"] / a["weight"] - mean * mean, np.nan)
        never = a["weight"] <= 0
        base = name.replace(".", "_")
        if name in variables:
            data[f"{base}_max"] = np.where(never, np.nan, a["max"])
            data[f"{base}_min"] = np.where(never, np.nan, a["min"])
            data[f"{base}_mean"] = mean
            data[f"{base}_time_of_max"] = np.where(never, np.nan, a["tmax"])
            data[f"{base}_change"] = a["last"] - a["first"]
        if name == eta:
            data["Hs"] = 4.0 * np.sqrt(np.clip(var, 0.0, None))
            data["eta_range"] = np.where(never, np.nan, a["max"] - a["min"])
            data["setup"] = mean
    if wet_by:
        data["first_wet"] = first_wet
        data["wet_duration"] = wet_time
        data["ever_wet"] = (wet_count > 0).astype(np.float64)
        data["max_level"] = np.where(np.isfinite(max_level), max_level, np.nan)
        if wet_by != ("wetdry",):
            data["max_depth"] = np.where(np.isfinite(max_depth), max_depth, np.nan)
    points = first.points.copy()
    points[:, 2] = (z_sum / len(chosen)).astype(points.dtype)
    out = SurfaceMesh(
        points,
        first.triangles.copy(),
        {k: np.asarray(v, np.float32) for k, v in data.items()},
    )
    facts = {
        "source": recipe.source,
        "label": dataset.label,
        "start": float(t[0]),
        "end": float(t[-1]),
        "outputs": len(chosen),
        "variables": variables,
        "wetness": " + ".join(wet_by or ()),
    }
    return out, facts


def save(path: Path, mesh: SurfaceMesh, facts: dict, recipe: Recipe) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"data_{k}": v for k, v in mesh.point_data.items()}
    # written beside, then put in place: a map read while it is written (the item
    # shown meanwhile) was half a file
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as handle:
        np.savez_compressed(
            handle,
            points=mesh.points,
            triangles=mesh.triangles,
            facts=np.array(json.dumps({**facts, "recipe": asdict(recipe)})),
            **arrays,
        )
    os.replace(part, path)
    return path


def load(path: Path) -> tuple[SurfaceMesh, dict]:
    with np.load(path, allow_pickle=False) as found:
        data = {k[5:]: np.asarray(found[k]) for k in found.files if k.startswith("data_")}
        mesh = SurfaceMesh(np.asarray(found["points"]), np.asarray(found["triangles"]), data)
        facts = json.loads(str(found["facts"]))
    return mesh, facts


# ======================================================================== as a dataset
from lagoonviz.core.data.reef3d import Dataset, Frame  # noqa: E402

#: roles a statistics map can be made of
SOURCE_ROLES = ("free_surface", "bed", "seastate")


class StatisticsDataset(Dataset):
    """A statistics map kept in its .npz file: one frame, shown at any time."""

    def __init__(self, key: str, path: Path) -> None:
        self._mesh, self.facts = load(path)
        super().__init__(key, "LAGOON", "statistics", [Frame(0, path, [path])], path.parent)

    def _describe(self, first: Frame) -> tuple[str, dict[str, int]]:
        return "PolyData", {n: 1 for n in self._mesh.point_data}

    @property
    def surface_like(self) -> bool:
        return True

    @property
    def label(self) -> str:
        f = self.facts
        return f"Statistics of {f.get('label', '')} {f.get('start', 0):g}–{f.get('end', 0):g} s"

    def default_variable(self) -> str:
        for name in ("Hs", "max_depth", "elevation_change", "ever_wet"):
            if name in self.components:
                return name
        return next((n for n in self.components if n.endswith("_max")), "none")

    def read(self, index: int = 0, variables: list[str] | None = None, **_) -> SurfaceMesh:
        data = self._mesh.point_data
        if variables is not None:
            names = {v.partition(".")[0] for v in variables}
            data = {k: v for k, v in data.items() if k in names or k == "ever_wet"}
        return SurfaceMesh(self._mesh.points, self._mesh.triangles, dict(data)).with_normals()

    def point_series(self, variable: str, x: float, y: float):
        mesh = self._mesh
        k = int(np.argmin((mesh.points[:, 0] - x) ** 2 + (mesh.points[:, 1] - y) ** 2))
        value = mesh.scalar(variable)
        return tuple(float(v) for v in mesh.points[k]), np.array([float(value[k])])

    def written_span(self) -> tuple[float, float]:
        stamp = self.frames[0].path.stat().st_mtime
        return stamp, stamp
