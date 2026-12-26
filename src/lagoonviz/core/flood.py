# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Discharge, water balance and flooded land of a finished run, without a window: for the
post-processing of many runs (:mod:`lagoonviz.render.post`) and the case report::

    found = work_out("~/runs/Q100", Recipe(flows=lines_of("~/runs/Q50"), balance=True))
    found.flows[0]["highest"], found.flood["area"]

- **Lines and areas** (:mod:`lagoonviz.core.discharge`): those placed in the run itself, or the
  same ones for every run (:func:`lines_of` takes them from a case). They are kept in the
  case's ``LAGOON_Gauges`` like those drawn in the 3D view, so that the case opens with them.
- **Flooded land**: what is dry at the first output and under water at a later one, its area,
  the greatest depth and the highest speed on it (:mod:`lagoonviz.core.gis_export`, whose maps
  can be written with it).

:func:`table` puts several runs side by side.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lagoonviz.core import discharge, sampling
from lagoonviz.core import gis_export as gis
from lagoonviz.core.data.series import PLACED

log = logging.getLogger(__name__)
#: the balance of the whole domain is called
DOMAIN = "Domain"
#: when the land that was flooded is looked at: in runs without waves, always, never
FLOOD = ("auto", "yes", "no")

#: the numbers of a line or an area that need more than one output, and their times
OVER_TIME = ("volume", "inflow", "stored", "unaccounted", "unsure")

Progress = Callable[[float, str], None]


@dataclass
class Found:
    """What was worked out. ``flows``: a row of numbers per line or area; ``flood``: those of
    the flooded land; ``curves``: (name, kind, table) for figures."""

    flows: list[dict] = field(default_factory=list)
    flood: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    files: list[Path] = field(default_factory=list)
    curves: list[tuple[str, str, discharge.Flows]] = field(default_factory=list)
    flooded: gis.Flooded | None = None
    #: the coordinates of the files less those of the model (core.data.origin)
    shift: tuple[float, float] = (0.0, 0.0)

    def __bool__(self) -> bool:
        return bool(self.flows or self.flood or self.files)


# ======================================================================== the lines
def as_dict(recipe: sampling.Recipe) -> dict:
    """A line or an area as a recipe of the post-processing keeps it."""
    out = {"kind": recipe.kind, "name": recipe.name, "points": [list(p) for p in recipe.points]}
    if recipe.spacing:
        out["spacing"] = recipe.spacing
    if recipe.turned:
        out["turned"] = True
    return out


def as_recipe(line: dict) -> sampling.Recipe:
    """The other way; ``ValueError`` says what is wrong with it."""
    if not isinstance(line, dict):
        raise ValueError(f"a line is {{name, kind, points}}, not {line!r}")
    kind = line.get("kind", "discharge")
    if kind not in sampling.FLOWS:
        raise ValueError(f"{kind!r} is none of {', '.join(sampling.FLOWS)}")
    try:
        return sampling.Recipe(
            kind,
            line.get("points") or [],
            spacing=float(line.get("spacing") or 0.0),
            name=str(line.get("name") or sampling.KINDS[kind][0]),
            turned=bool(line.get("turned", False)),
        )
    except TypeError:
        raise ValueError(f"{line.get('name', kind)}: points are [[x, y], [x, y]]") from None


def placed(folder: str | Path) -> list[sampling.Recipe]:
    """The discharge lines and balanced areas kept in a case folder."""
    found = []
    where = Path(folder).expanduser() / sampling.GAUGES
    for path in sorted(where.glob("*.dat")) if where.is_dir() else []:
        line = discharge.line_of(path)
        if line is not None:
            recipe = line[0]
            recipe.name = recipe.name or path.stem.partition("-")[2]
            if recipe.name == DOMAIN and not recipe.points:
                continue  # (made by ``balance``, not placed)
            if all(recipe.name != other.name for other in found):  # (of two solvers)
                found.append(recipe)
    return found


def lines_of(folder: str | Path) -> list[dict]:
    """The lines and areas placed in a case, for other runs."""
    return [as_dict(recipe) for recipe in placed(folder)]


def _asked(folder: Path, recipe) -> list[sampling.Recipe]:
    """The lines and areas to work out in a case."""
    own = placed(folder)
    if not recipe.lines:
        asked = []
    elif not recipe.flows:
        asked = list(own)
    else:
        asked = [as_recipe(line) for line in recipe.flows]
        kept = {one.name: one for one in own}
        for one in asked:
            mine = kept.get(one.name)
            if mine is not None and (mine.kind, mine.points) != (one.kind, one.points):
                one.name += " (series)"  # (the case has another one of this name)
    whole = any(one.kind == "balance" and not one.points for one in asked)
    if recipe.balance and not whole:
        asked.append(sampling.Recipe("balance", [], name=DOMAIN))
    return asked


# ======================================================================== a case
def _times(session, dataset, ctrl) -> tuple[np.ndarray, bool]:
    """(the times of an output's frames, whether they are seconds). Without a run log the
    surfaces have an interval of their own (P 182)."""
    if dataset.times is None and dataset.kind == "PolyData":
        own = ctrl.value("P 182") or 0.0
        if own > 0:
            steps = np.array([frame.step for frame in dataset.frames], np.float64)
            return steps * own, True
    known = dataset.times is not None or bool(session.data.print_interval())
    return session.data.dataset_times(dataset), known


def makes_waves(setup) -> bool:
    """Whether a run generates waves (B 90 with a theory, B 92)."""
    return setup.ctrl.int("B 90", 0) > 0 and setup.ctrl.int("B 92", 0) > 0


def _looked_at(recipe, setup, dataset) -> bool:
    """Whether the flooded land is wanted."""
    if recipe.gis or recipe.flood == "yes":
        return dataset is not None
    if recipe.flood == "no" or dataset is None:
        return False
    across = setup.cells is None or min(setup.cells[:2]) > 1
    return not makes_waves(setup) and across and dataset.solver in ("SFLOW", "NHFLOW", "FNPF")


def work_out(
    folder: str | Path,
    recipe,
    out: str | Path | None = None,
    keep: bool = True,
    progress: Progress | None = None,
) -> Found:
    """The discharges, balances and the flooded land of the run in ``folder`` as the
    ``recipe`` (:class:`lagoonviz.core.nwt.Recipe`) asks for. ``out``: where GIS maps go;
    ``keep``: the tables of the lines into the case folder. What cannot be is in the notes."""
    from lagoonviz.core import Session
    from lagoonviz.core.data.setup import read_setup

    folder = Path(folder).expanduser().resolve()
    found, setup = Found(), read_setup(folder)
    asked = _asked(folder, recipe)
    if not asked and recipe.flood == "no" and not recipe.gis:
        return found
    session = Session()
    item = session.open_case(folder)
    case = session.data.case(item)
    surface = next(iter(gis.sources(case)), None) if case is not None else None
    found.shift = tuple(float(v) for v in session.data.origin(item).shift)
    maps = _looked_at(recipe, setup, surface)
    tell = progress or (lambda _f, _t: None)
    if asked:
        share = 0.5 if maps else 1.0
        _flows(session, item, case, setup, asked, found, keep, lambda f, t: tell(share * f, t))
    elif surface is None and (recipe.gis or recipe.flood == "yes"):
        found.notes.append("no flooded land: no outputs of the water's surface")
    if maps:
        start = 0.5 if asked else 0.0
        _land(
            session, item, surface, setup, recipe, found, out,
            lambda f, t: tell(start + (1 - start) * f, t),
        )  # fmt: skip
    return found


def _flows(session, item, case, setup, asked, found: Found, keep: bool, tell) -> None:
    sources = discharge.sources(case)
    if not sources:
        found.notes.append("no discharge: no outputs with the velocity and the depth of water")
        return
    groups: dict[str, list[sampling.Recipe]] = {}
    for one in asked:
        if one.source not in case.datasets:
            one.source = ""  # (another case's)
        groups.setdefault(one.source or sources[0].key, []).append(one)
    by_name: dict[str, tuple[sampling.Recipe, object, bool]] = {}
    for number, (key, recipes) in enumerate(groups.items()):
        dataset = case.datasets[key]
        times, seconds = _times(session, dataset, setup.ctrl)

        def told(f, text, number=number):
            tell((number + f) / len(groups), f"Discharge: {text}")

        made = discharge.measure_all(
            dataset, times, recipes, told, session.data.origin(item), session.data.wet_depth(item)
        )
        for one, flows in zip(recipes, made, strict=True):
            by_name[one.name] = (one, flows, seconds)
    for name in dict.fromkeys(one.name for one in asked):
        one, flows, seconds = by_name[name]
        if isinstance(flows, ValueError):
            found.notes.append(f"{name}: {flows}")
            continue
        if keep:
            discharge.write(one, flows, folder=Path(case.path))
        notes = list(flows.notes)
        if not seconds:
            notes.append("the times of the outputs are not known: no volumes")
        found.flows.append({**_numbers(one, flows, seconds), "notes": notes})
        found.curves.append((name, one.kind, flows))
        found.notes += [f"{name}: {note}" for note in notes]


def _numbers(recipe: sampling.Recipe, flows: discharge.Flows, seconds: bool) -> dict:
    """The numbers of a line or an area for a table."""
    c, times = flows.columns, flows.times
    row: dict = {"name": recipe.name, "kind": recipe.kind}
    if recipe.kind == "discharge":
        k = int(np.argmax(np.abs(c["Q"])))
        row |= {
            "highest": float(c["Q"][k]),
            "time": float(times[k]) if seconds else math.nan,
            "last": float(c["Q"][-1]),
            "volume": float(c["volume"][-1]),
        }
    else:
        row |= {
            "inflow": float(c["inflow volume"][-1]),
            "stored": float(c["storage"][-1] - c["storage"][0]),
            "unaccounted": float(c["unaccounted volume"][-1]),
        }
    row["unsure"] = float(flows.unsure)
    if not seconds or len(times) < 2:  # (nothing passes in no time)
        row |= {k: math.nan for k in OVER_TIME if k in row}
    return row


def _land(session, item, dataset, setup, recipe, found: Found, out, tell) -> None:
    asked = recipe.gis or recipe.flood == "yes"
    try:
        job = session.gis_job(
            out or ".", case=item, source=dataset.key, when=gis.RUN,
            maps=None if recipe.gis else [], crs=recipe.crs, cell=recipe.cell,
            depths=recipe.depths, write=bool(recipe.gis and out),
        )  # fmt: skip
        job.times, job.seconds = _times(session, dataset, setup.ctrl)
        made = job.run(lambda f, t: tell(f, f"Flooded land: {t}"))
    except ValueError as error:
        if asked:  # (a flume one cell across, say)
            found.notes.append(f"no flooded land: {error}")
        return
    found.files += made.files
    found.files += [q for f in made.files if (q := f.with_suffix(".qml")).is_file()]
    land = made.flooded if len(job.outputs) > 1 else None
    found.flooded = land
    notes = [n for n in made.notes if recipe.gis or "pixels" not in n and "coord" not in n]
    found.notes += notes
    if land is None:
        if asked and len(job.outputs) > 1:
            found.notes.append("no flooded land: the outputs have no water depth")
        return
    most = int(np.argmax(land.water))
    found.flood = {
        "area": land.area,
        "depth": land.depth,
        "speed": land.speed,
        "water": float(land.water[most]),
        "water_time": float(land.times[most]) if job.seconds else math.nan,
        "wet_from": job.wet,
        "output": dataset.label,
        "notes": [n for n in notes if "flooded land" in n],
    }


# ======================================================================== several runs
#: the numbers of a line, an area and the flooded land in a table: key -> (name, unit)
LINE = {
    "highest": ("highest discharge", "m3/s"),
    "time": ("at", "s"),
    "last": ("discharge at the end", "m3/s"),
    "volume": ("volume", "m3"),
    "unsure": ("volume +/-", "m3"),
}
AREA = {
    "inflow": ("net inflow", "m3"),
    "stored": ("change of storage", "m3"),
    "unaccounted": ("unaccounted", "m3"),
}
LAND = {
    "area": ("flooded land", "m2"),
    "depth": ("greatest depth on it", "m"),
    "speed": ("highest speed on it", "m/s"),
    "water": ("largest area under water", "m2"),
    "water_time": ("largest area under water at", "s"),
}


def has_flood(result) -> bool:
    """Whether a run's post-processing found something for :func:`table`."""
    return bool(result.flows or result.flood)


def _parameters(results) -> tuple[list[str], dict[str, list]]:
    """What the campaigns of the runs varied: (columns, a run's folder -> its values)."""
    from lagoonviz.core.campaigns import campaign_table

    names: list[str] = []
    values: dict[str, dict] = {}
    seen: set[Path] = set()
    for result in results:
        for folder in list(Path(result.case).parents)[:2]:
            if folder in seen:
                continue
            seen.add(folder)
            try:
                parameters, runs, rows = campaign_table(folder)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            heads = [
                f"{p['label'] or p['key']} [{p['unit']}]" if p["unit"] else p["label"] or p["key"]
                for p in parameters
            ]
            names += [h for h in heads if h not in names]
            for run, row in zip(runs, rows, strict=True):
                values[str(run)] = dict(zip(heads, row, strict=False))
    return names, {
        run: [_number(row.get(name)) for name in names] for run, row in values.items()
    }  # fmt: skip


def _number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return text


def table(results) -> tuple[list[str], list[list]]:
    """A row per run: what its campaign varied, the discharge lines, the areas, the flooded
    land, the notes. A column that no run has a number for is left out."""
    results = [r for r in results if has_flood(r)]
    varied, values = _parameters(results)
    columns = ["case", *varied]
    rows = [[r.name, *(values.get(str(r.case)) or [None] * len(varied))] for r in results]

    def add(name: str, unit: str, found: list) -> None:
        numbers = [v if v is not None and math.isfinite(v) else None for v in found]
        if any(v is not None for v in numbers):
            columns.append(f"{name} [{unit}]")
            for row, value in zip(rows, numbers, strict=True):
                row.append(value)

    lines = dict.fromkeys((f["name"], f["kind"]) for r in results for f in r.flows)
    for line, kind in lines:
        listed = LINE if kind == "discharge" else AREA
        mine = [next((f for f in r.flows if f["name"] == line), {}) for r in results]
        for key, (name, unit) in listed.items():
            add(f"{line}: {name}", unit, [one.get(key) for one in mine])
    for key, (name, unit) in LAND.items():
        add(name, unit, [r.flood.get(key) for r in results])
    columns.append("notes")
    for row, result in zip(rows, results, strict=True):
        row.append("; ".join(result.notes))
    return columns, rows


def in_words(result) -> list[str]:
    """A run's numbers in a few words each."""
    words = []
    for one in result.flows:
        if one["kind"] == "discharge":
            words.append(f"{one['name']} {said(one.get('highest'))} m³/s at most")
        else:
            words.append(f"{one['name']} {said(one.get('unaccounted'))} m³ unaccounted")
    if result.flood:
        words.append(f"{said(result.flood.get('area'))} m² of land flooded")
    return words


def said(value) -> str:
    """Four figures of a number, a dash without one: 36,770 rather than 3.677e+04."""
    if value is None or not math.isfinite(value):
        return "–"
    short = float(f"{value:.4g}")
    return f"{short:,.0f}" if 1000 <= abs(short) < 1e10 else f"{short:g}"


__all__ = [
    "Found", "LAND", "PLACED", "as_dict", "as_recipe", "has_flood", "in_words", "lines_of",
    "placed", "said", "table", "work_out",
]  # fmt: skip
