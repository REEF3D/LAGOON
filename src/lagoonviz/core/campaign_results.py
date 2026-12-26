# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The results of a campaign: a row per run with the numbers chosen (no Qt).

A :class:`Results` reads a campaign's folder (``lagoonviz.core.campaigns``) and works
out numbers from what its finished runs wrote::

    results = Results("~/runs/periods")
    results.numbers = results.defaults()         # wave heights, Kr, forces, run-up
    results.numbers.append(results.number("Force box 1", "Fx", "absmax"))
    results.formulas["Cf"] = "Fx_max / (1000 * 9.81 * H * d)"
    results.compute()
    results.table()                              # columns: the parameters, the numbers
    results.save_table("~/results.xlsx")

A number is a statistic (:data:`STATISTICS`) of a column of a time series REEF3D wrote
(wave gauges, force boxes, run-up gauges, floating bodies, probes ...), a reflection
coefficient or a share of spurious waves from the wave gauges, the land that was flooded as
the post-processing found it (:mod:`lagoonviz.core.flood`), or a fact of the run (how long
it took). It is taken over the :class:`Window`; by default the last eight periods of
regular waves, all but the first quarter of irregular ones, else the whole run. The
reflection and the spurious waves are those of :mod:`lagoonviz.core.nwt`, by default from
when the waves have passed the last gauge; without gauges named, those in front of a
structure are used.

Formulas use the columns by their short names (H, T, H_P2, Fx_max), and the values of
the scenario the runs were made from (d, H, T; L: the wavelength) and swl, the still
water level, as ``lagoonviz.core.tables`` reads them.

What is chosen is kept in the campaign's folder (``results.json``, :meth:`Results.keep`).
"""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from lagoonviz.core.analysis import spectrum, wave_parameters
from lagoonviz.core.campaigns import CTRL, GRID, campaign_table, case_scenario
from lagoonviz.core.data.controlfile import ControlFile
from lagoonviz.core.data.series import PLACED, SeriesFile, TimeSeries, find_series
from lagoonviz.core.grid_study import Convergence, convergence
from lagoonviz.core.motion import decay, motion_name
from lagoonviz.core.scenario_fields import FIELDS
from lagoonviz.core.scenarios import SCENARIOS
from lagoonviz.core.tables import evaluate
from lagoonviz.core.waves import zero_crossing

CHOICE = "results.json"
#: a larger misfit of the gauges is no incident and reflected wave
MOST_MISFIT = 0.1
#: B 92: the theories by how their waves are
REGULAR = {1, 2, 3, 4, 5, 6, 7, 8, 11, 21, 22, 23, 70}
IRREGULAR = {31, 32, 33, 51, 52, 53}


@dataclass(frozen=True)
class Statistic:
    label: str
    symbol: str  # "H" for "H_P1"; "" for the column's own name
    kind: str = "value"  # "value": the column's unit, "time": s, "ratio": none


#: what can be taken from a time series
STATISTICS: dict[str, Statistic] = {
    "height": Statistic("mean wave height", "H"),
    "h13": Statistic("significant wave height H1/3", "H13"),
    "hmax": Statistic("largest wave height", "Hmax"),
    "hm0": Statistic("spectral wave height Hm0", "Hm0"),
    "period": Statistic("mean period", "T", "time"),
    "tp": Statistic("peak period", "Tp", "time"),
    "max": Statistic("maximum", "max"),
    "min": Statistic("minimum", "min"),
    "absmax": Statistic("largest, either sign", "peak"),
    "mean": Statistic("mean", "mean"),
    "amplitude": Statistic("mean amplitude", "amp"),
    "std": Statistic("standard deviation", "std"),
    "decay_period": Statistic("natural period (a decay test)", "Tn", "time"),
    "decay_damping": Statistic("damping ratio (a decay test)", "zeta", "ratio"),
}
#: of the run itself
RUN_FACTS = {
    "wall": ("Computing time", "h", "t_wall"),
    "simulated": ("Simulated time", "s", "t_sim"),
    "cells": ("Cells", "", "cells"),
}
#: the land that was flooded, as the post-processing found it: key of its numbers
FLOODED = {
    "area": ("Flooded land", "m2", "A_flood"),
    "depth": ("Greatest depth on flooded land", "m", "d_flood"),
    "speed": ("Highest speed on flooded land", "m/s", "u_flood"),
    "water": ("Largest area under water", "m2", "A_water"),
}
#: REEF3D's deepest erosion of a sediment bed over time (P 122)
SCOUR = ("Maximum bed change", "maximum erosion")
REFLECTION = {
    "kr": ("Reflection coefficient Kr", "", "Kr"),
    "incident": ("Incident wave height", "m", "Hi"),
    "spread": ("Spread of Kr (a gauge less, half the window)", "", "dKr"),
    "decay": ("Wave height lost per wave length", "", "decay"),
    "free2": ("Free (spurious) second harmonic, of the wave", "", "free2"),
    "freelong": ("Free (spurious) long waves, of Hs", "", "freelong"),
}
#: where they are in a wave tank's analysis (core.nwt)
TANK = {
    "kr": ("reflection", "Kr"),
    "incident": ("reflection", "H_incident"),
    "spread": ("reflection", "Kr_spread"),
    "decay": ("reflection", "decay"),
    "free2": ("spurious", "free_2nd"),
    "freelong": ("spurious", "free_long"),
}


@dataclass(frozen=True)
class Number:
    """A column of the table: what is taken from each run."""

    source: str  # "Wave gauges", "Force box 1", "reflection", "run"
    column: str = ""  # "P1", "Fx"; reflection: the gauges, "P1 P2 P3" ("": all)
    statistic: str = ""  # a key of STATISTICS, REFLECTION or RUN_FACTS

    @property
    def symbol(self) -> str:
        """Its short name, for formulas and the table's head."""
        if self.source == "run":
            return RUN_FACTS[self.statistic][2]
        if self.source == "flood":
            return FLOODED[self.statistic][2]
        if self.source == "reflection":
            gauges = "_" + self.column.replace(" ", "") if self.column else ""
            return REFLECTION[self.statistic][2] + gauges
        found = re.search(r"(\d+)$", self.source)
        if self.column in ("Q", "volume") and "discharge" not in self.source.lower():
            return f"{self.column}_{name_of(self.source)}"  # (a line's own name)
        number = f"{found[1]}" if found and found[1] != "1" else ""
        name = re.sub(r"\W", "", self.column) + number
        if self.source == SCOUR[0] and self.statistic == "min":
            return "scour"
        body = re.fullmatch(r"Body (\d+) motion", self.source)
        if body and motion_name(self.column):  # "heave", of the second body "heave1"
            name = motion_name(self.column) + (body[1] if body[1] != "0" else "")
            if self.statistic == "amplitude":
                return name
        if "theory" in self.source.lower():
            name += "_theory"
        if "run-up" in self.source.lower():
            name = f"R_{name}"
        if self.statistic in ("height", "h13", "hmax", "hm0", "period", "tp"):
            return f"{STATISTICS[self.statistic].symbol}_{name}"
        return f"{name}_{STATISTICS[self.statistic].symbol}"

    @property
    def label(self) -> str:
        if self.source == "run":
            return RUN_FACTS[self.statistic][0]
        if self.source == "flood":
            return FLOODED[self.statistic][0]
        if self.source == "reflection":
            return REFLECTION[self.statistic][0] + (f" ({self.column})" if self.column else "")
        if self.source == SCOUR[0] and self.statistic == "min":
            return "Deepest scour"
        body = re.fullmatch(r"Body (\d+) motion", self.source)
        if body and motion_name(self.column):
            which = f" of body {body[1]}" if body[1] != "0" else ""
            name = motion_name(self.column).capitalize()
            return f"{name}{which}: {STATISTICS[self.statistic].label}"
        return f"{self.source}, {self.column}: {STATISTICS[self.statistic].label}"


@dataclass
class Window:
    """The part of each run the numbers are taken over."""

    #: "auto", "all", "periods" (the last ``value`` wave periods), "last" (the last
    #: ``value`` seconds), "from" (``value`` seconds on)
    kind: str = "auto"
    value: float = 8.0

    def describe(self) -> str:
        return {
            "auto": "the settled part of each run",
            "all": "the whole run",
            "periods": f"the last {self.value:g} wave periods",
            "last": f"the last {self.value:g} s",
            "from": f"from {self.value:g} s on",
        }[self.kind]


@dataclass
class Source:
    """A time series the runs wrote: what can be chosen."""

    name: str
    group: str
    columns: list[str]
    units: dict[str, str]
    #: the gauges' places in the first run that has them
    locations: dict[str, tuple[float, ...]] = field(default_factory=dict)


@dataclass
class Column:
    """A column of the table: a parameter, a number or a formula."""

    symbol: str
    label: str
    unit: str
    kind: str  # "parameter", "number", "formula"
    values: list  # floats (NaN: none) or, a parameter that is a choice, texts
    #: why there is no value, by row
    reasons: dict[int, str] = field(default_factory=dict)

    @property
    def title(self) -> str:
        return f"{self.symbol} [{self.unit}]" if self.unit else self.symbol

    @property
    def numeric(self) -> bool:
        return all(isinstance(v, int | float) for v in self.values)


@dataclass
class Group:
    """Points of the plot that belong together."""

    label: str
    x: list[float]
    y: list[float]
    rows: list[int]  # of the runs
    line: bool  # joined
    #: over the cell size, on three grids or more: what they say of the grid's error
    fit: Convergence | None = None


def name_of(text: str) -> str:
    """A symbol as formulas can use it: "B93.1_" -> "B93_1"."""
    name = re.sub(r"\W", "_", text).strip("_")
    return name if name and not name[0].isdigit() else f"p{name}"


# ======================================================================== one run
class Run:
    """A run's output, read once for all its numbers."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.ctrl = ControlFile.read(folder / CTRL)
        self.files: dict[str, SeriesFile] = {}
        for one in sorted(find_series(folder).values(), key=lambda f: (f.name, f.solver)):
            name = one.name if one.name not in self.files else f"{one.name} ({one.solver})"
            self.files[name] = one
        self._read: dict[str, TimeSeries | None] = {}
        self._tanks: dict[tuple, object] = {}

    def series(self, name: str) -> TimeSeries | None:
        if name not in self._read:
            table = None
            if name in self.files:
                try:
                    table = self.files[name].read_own()
                except (OSError, ValueError, IndexError):
                    table = None
            self._read[name] = table if table is not None and len(table) else None
        return self._read[name]

    # --------------------------------------------------------------- its waves
    @property
    def waves(self) -> str:
        """ "regular", "irregular" or "" (none, a solitary or focused wave)."""
        if self.ctrl.int("B 90", 0) <= 0 or self.ctrl.value("B 93", 1.0) == 0.0:
            return ""  # (height 0: zones that take waves out, a decay test)
        theory = self.ctrl.int("B 92", 0)
        return "regular" if theory in REGULAR else "irregular" if theory in IRREGULAR else ""

    @property
    def depth(self) -> float | None:
        """The water depth at the wave maker: B 94, else F 60 over z = 0."""
        depth = self.ctrl.value("B 94") or self.ctrl.value("F 60")
        return depth if depth and depth > 0 else None

    @property
    def period(self) -> float | None:
        """The period of its waves (peak period of irregular ones)."""
        period = self.ctrl.value("B 93", None, 1)
        if period and period > 0:
            return period
        length, depth = self.ctrl.value("B 91", None, 1), self.depth
        if length and length > 0 and depth:
            k = 2.0 * math.pi / length
            return 2.0 * math.pi / math.sqrt(9.81 * k * math.tanh(k * depth))
        return None

    def window(self, chosen: Window, time: np.ndarray) -> tuple[float, float]:
        """(start, end) of the numbers for a series with these times."""
        first, last = float(np.nanmin(time)), float(np.nanmax(time))
        kind, value = chosen.kind, chosen.value
        if kind == "auto":
            if self.waves == "regular" and self.period:
                kind, value = "periods", 8.0
            elif self.waves == "irregular":
                return first + 0.25 * (last - first), last
            else:
                kind = "all"
        if kind == "periods":
            if not self.period:
                raise ValueError("this run has no wave period (B 93)")
            start = last - value * self.period
            if chosen.kind == "auto":  # a short run: at least its first half left out
                start = max(start, first + 0.5 * (last - first))
        elif kind == "last":
            start = last - value
        elif kind == "from":
            start = value
        else:
            start = first
        if not start < last:
            raise ValueError(f"the run ends at {last:.4g} s, before the window")
        return max(start, first), last

    # --------------------------------------------------------------- its numbers
    def number(self, number: Number, window: Window) -> float:
        """The number; ValueError says why there is none."""
        if number.source == "run":
            return self._fact(number.statistic)
        if number.source == "reflection":
            return self._reflection(number, window)
        if number.source == "flood":
            return self._flooded(number.statistic)
        table = self.series(number.source)
        if table is None:
            raise ValueError(f"no {number.source.lower()} in this run")
        if number.column not in table.columns:
            raise ValueError(f"no {number.column} among the {number.source.lower()}")
        time, values = _clean(table.time, table.columns[number.column])
        start, end = self.window(window, time)
        # a spectrum's pieces: twenty periods each, as many as the window has
        pieces = max(1, int((end - start) / (20.0 * self.period))) if self.period else 4
        return _statistic(number.statistic, time, values, start, end, pieces)

    def _fact(self, what: str) -> float:
        if what == "cells":
            from lagoonviz.core.data.setup import read_setup

            setup = read_setup(self.folder)
            if setup.cells is None:
                raise ValueError("the number of cells is not known")
            nx, ny, nz = setup.cells
            return float(nx * ny * (1 if setup.solver == "SFLOW" else nz))
        if what == "wall":
            run = self.folder / "LAGOON_Run"
            try:
                seconds = (run / "exit").stat().st_mtime - (run / "run.sh").stat().st_mtime
            except OSError:
                raise ValueError("it was not run in LAGOON") from None
            return seconds / 3600.0
        for name in self.files:
            table = self.series(name)
            if table is not None and "theor" not in name.lower():
                return float(np.nanmax(table.time))
        raise ValueError("no time series in this run")

    def _flooded(self, what: str) -> float:
        from lagoonviz.core.nwt import read_result

        result = read_result(self.folder)
        value = result.flood.get(what) if result is not None else None
        if value is None or not math.isfinite(value):
            raise ValueError("not post-processed with its flooded land (Post-processing…)")
        return value

    def _reflection(self, number: Number, window: Window) -> float:
        result = self._tank(number.column, window)
        part, key = TANK[number.statistic]
        value = getattr(result, part).get(key)
        if value is not None and math.isfinite(value):
            return value
        if key == "free_2nd" and not result.regular:
            raise ValueError("irregular waves: their free long waves are looked at instead")
        if key == "free_long" and result.regular:
            raise ValueError("regular waves: their free second harmonic is looked at instead")
        said = [n for n in result.notes if "given" in n or "separate" in n or "need" in n]
        raise ValueError((said or result.notes or ["the gauges do not tell it"])[0])

    def _tank(self, gauges: str, window: Window):
        """The analysis of the run's wave tank, kept for the numbers of the same gauges
        and window."""
        from lagoonviz.core.nwt import Recipe, analyse

        key = (gauges, window.kind, window.value)
        if key not in self._tanks:
            recipe = Recipe(gauges=gauges.split(), spectra=False)
            if window.kind != "auto":
                table = self.series("Wave gauges")
                if table is None:
                    raise ValueError("no wave gauges in this run")
                recipe.start, recipe.end = self.window(window, table.time)
            try:
                self._tanks[key] = analyse(self.folder, recipe)
            except ValueError as error:
                self._tanks[key] = error
        if isinstance(self._tanks[key], ValueError):
            raise ValueError(str(self._tanks[key]))
        return self._tanks[key]


def _moves(run: Run, name: str, column: str) -> bool:
    """Whether a body moves in this way in a run."""
    table = run.series(name)
    if not motion_name(column) or table is None or column not in table.columns:
        return False
    values = table.columns[column]
    values = values[np.isfinite(values)]
    least = 1e-3 if motion_name(column) in ("roll", "pitch", "yaw") else 1e-6
    return values.size > 1 and float(np.ptp(values)) > least


def _clean(time: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    good = np.isfinite(time) & np.isfinite(values) & (np.abs(values) < 1e15)
    if not good.any():
        raise ValueError("no values")
    return time[good], values[good]


def _statistic(what: str, time, values, start: float, end: float, pieces: int = 4) -> float:
    inside = (time >= start) & (time <= end)
    part = values[inside]
    if part.size < 2:
        raise ValueError("no values in the window")
    if what in ("max", "min", "absmax"):
        return float({"max": part.max(), "min": part.min(), "absmax": np.abs(part).max()}[what])
    if what in ("mean", "std", "hm0"):  # over time: the steps are not even
        t = time[inside]
        integrate = getattr(np, "trapezoid", None) or np.trapz
        mean = float(integrate(part, t) / (t[-1] - t[0]))
        if what == "mean":
            return mean
        std = math.sqrt(integrate((part - mean) ** 2, t) / (t[-1] - t[0]))
        return 4.0 * std if what == "hm0" else std
    if what in ("decay_period", "decay_damping"):
        return decay(time[inside], part)[0 if what == "decay_period" else 1]
    if what == "tp":
        value = wave_parameters(*spectrum(time, values, pieces, start, end)).tp
    else:
        waves = zero_crossing(time, values, start, end)
        if waves.n < 1:
            raise ValueError("no whole wave in the window")
        value = {
            "height": waves.hmean,
            "amplitude": 0.5 * waves.hmean,
            "h13": waves.h13,
            "hmax": waves.hmax,
            "period": waves.tmean,
        }[what]
    if not math.isfinite(value):
        raise ValueError("no waves in the window")
    return float(value)


def series_sources(runs: list[Run]) -> list[Source]:
    """The time series that runs wrote, wave gauges first."""
    found: dict[str, Source] = {}
    for one in runs:
        for name, file in one.files.items():
            table = one.series(name)
            if table is None or not table.names:
                continue
            places = dict(table.locations) if file.group in ("wave gauges", PLACED) else {}
            source = found.setdefault(name, Source(name, file.group, [], dict(table.units), places))
            source.columns += [c for c in table.names if c not in source.columns]
    order = {"wave gauges": 0, "forces": 1, "run-up": 2, "6DOF": 3}
    return sorted(
        found.values(),
        key=lambda s: ("theor" in s.name.lower(), order.get(s.group, 9), s.name),
    )


def default_numbers(first: Run, sources: list[Source]) -> list[Number]:
    """The numbers to start with for runs like ``first`` (:meth:`Results.defaults`)."""
    try:
        scenario = case_scenario(first.folder)
    except (OSError, ValueError):
        scenario = None
    out: list[Number] = []
    for source in sources:
        if "theor" in source.name.lower():
            continue
        if source.group == "wave gauges":
            what = {"regular": "height", "irregular": "hm0"}.get(first.waves, "max")
            mine = scenario.result_gauges() if scenario is not None else ()
            shown = [f"P{k}" for k in mine if f"P{k}" in source.columns]
            out += [Number(source.name, c, what) for c in shown or source.columns[:3]]
            row = {round(p[0], 6) for p in source.locations.values()}
            before = scenario.reflection_gauges() if scenario is not None else ()
            if first.waves == "regular" and len(row) > 2 and before is not None:
                out.append(Number("reflection", " ".join(f"P{k}" for k in before), "kr"))
        elif source.group in ("forces", "VRANS forces"):
            out += [Number(source.name, c, "absmax") for c in ("Fx", "Fz") if c in source.columns]
        elif source.group == "run-up":
            levels = [c for c in source.columns if not c.startswith("X")]  # (X: how far)
            out += [Number(source.name, c, "max") for c in levels[:6]]
        elif source.group == "6DOF" and source.name.endswith("motion"):
            free = [c for c in source.columns if _moves(first, source.name, c)]
            if first.waves:
                out += [Number(source.name, c, "amplitude") for c in free]
            else:
                out += [
                    Number(source.name, c, what)
                    for c in free
                    for what in ("decay_period", "decay_damping")
                ]
        elif source.group == PLACED and "Q" in source.columns:
            out += [Number(source.name, c, "absmax") for c in ("Q", "volume")]
        elif (source.name, SCOUR[1]) == SCOUR and SCOUR[1] in source.columns:
            out.append(Number(*SCOUR, "min"))
    try:
        first.number(Number("flood", "", "area"), Window())
        out.insert(0, Number("flood", "", "area"))
    except ValueError:
        pass
    return out[:12]


def single_run_numbers(folder: str | Path, window: Window) -> list[tuple[Number, float, str, str]]:
    """What a table would start with, of one run: (number, value, unit, why there is no
    value)."""
    run = Run(Path(folder))
    sources = series_sources([run])
    by_name = {s.name: s for s in sources}
    out = []
    for number in default_numbers(run, sources):
        value, why = math.nan, ""
        try:
            with np.errstate(all="ignore"):
                value = float(run.number(number, window))
        except (ValueError, ZeroDivisionError, OverflowError, IndexError) as error:
            why = str(error)
        out.append((number, value, _unit(number, by_name.get(number.source)), why))
    return out


# ======================================================================== the campaign
class Results:
    """A campaign's runs and the numbers taken from them (module doc)."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder).expanduser().resolve()
        self.numbers: list[Number] = []
        self.formulas: dict[str, str] = {}
        self.window = Window()
        #: what the plot shows: {"x": symbol, "y": symbol, "by": symbol}
        self.plot: dict[str, str] = {}
        self._values: dict[tuple, tuple[float, str]] = {}
        self._sources: tuple | None = None
        self._scenarios: dict[Path, tuple] = {}
        self.reload()
        self._take(self._kept())

    def reload(self) -> None:
        """The runs as they are now (runs added since)."""
        self.parameters, self.runs, self.cells = campaign_table(self.folder)

    # --------------------------------------------------------------- what is chosen
    def _kept(self) -> dict:
        try:
            data = json.loads((self.folder / CHOICE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _take(self, data: dict) -> None:
        for one in data.get("numbers", []):
            try:
                number = Number(str(one["source"]), str(one["column"]), str(one["statistic"]))
                number.symbol, number.label  # noqa: B018 - a statistic that is not known
            except (KeyError, TypeError):
                continue
            self.numbers.append(number)
        formulas = data.get("formulas")
        if isinstance(formulas, dict):
            self.formulas = {str(k): str(v) for k, v in formulas.items()}
        window = data.get("window")
        if isinstance(window, dict):
            try:
                self.window = Window(str(window["kind"]), float(window["value"]))
                self.window.describe()
            except (KeyError, TypeError, ValueError):
                self.window = Window()
        plot = data.get("plot")
        if isinstance(plot, dict):
            self.plot = {str(k): str(v) for k, v in plot.items()}

    @property
    def chosen(self) -> bool:
        """Whether numbers were ever chosen for this campaign."""
        return bool(self.numbers or self.formulas) or (self.folder / CHOICE).is_file()

    def keep(self) -> None:
        """What is chosen into the campaign's folder."""
        data = {
            "version": 1,
            "numbers": [asdict(n) for n in self.numbers],
            "formulas": self.formulas,
            "window": asdict(self.window),
            "plot": self.plot,
        }
        new = self.folder / f".{CHOICE}.new"
        new.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        new.replace(self.folder / CHOICE)

    def finished(self) -> list[Path]:
        return [run for run in self.runs if _exit(run) == 0]

    def sources(self) -> list[Source]:
        """The time series the finished runs wrote (looked up in the first run of each
        solver, and in the first and the last)."""
        done = self.finished()
        if self._sources is not None and self._sources[0] == len(done):
            return self._sources[1]
        look: dict = {}
        for run in done:
            look.setdefault(ControlFile.read(run / CTRL).int("A 10", 6), run)
        runs = dict.fromkeys([*look.values(), *done[:1], *done[-1:]])
        out = series_sources([Run(run) for run in runs])
        self._sources = (len(done), out)
        return out

    def number(self, source: str, column: str = "", statistic: str = "") -> Number:
        """A number to choose; ValueError when there is no such statistic."""
        known = {"run": RUN_FACTS, "reflection": REFLECTION, "flood": FLOODED}.get(
            source, STATISTICS
        )
        if statistic not in known:
            raise ValueError(f"{statistic!r} is none of {', '.join(known)}")
        return Number(source, column, statistic)

    def defaults(self) -> list[Number]:
        """What a table starts with: the wave height at up to three gauges, the
        reflection, the largest force of each force file, the run-up, a body's heave."""
        done = self.finished()
        if not done:
            return []
        return default_numbers(Run(done[0]), self.sources())

    # --------------------------------------------------------------- working it out
    def compute(self, progress=None) -> int:
        """Work out the numbers of the finished runs that are not there yet;
        ``progress(done of 1, text)`` may raise to stop. Returns how many runs were read."""
        done = self.finished()
        # as chosen now: a window changed meanwhile must not get this one's numbers
        window, numbers = replace(self.window), list(self.numbers)
        read = 0
        for index, folder in enumerate(done):
            stamp = _stamp(folder)
            wanted = [n for n in numbers if self._key(folder, stamp, n, window) not in self._values]
            if not wanted:
                continue
            if progress is not None:
                progress(index / len(done), folder.name)
            run = Run(folder)
            read += 1
            for number in wanted:
                try:
                    with np.errstate(all="ignore"):
                        value, why = run.number(number, window), ""
                    if not math.isfinite(value):
                        value, why = math.nan, "not a number"
                except (ValueError, ZeroDivisionError, OverflowError, IndexError) as error:
                    value, why = math.nan, str(error)
                self._values[self._key(folder, stamp, number, window)] = (value, why)
        return read

    def default_formulas(self) -> dict[str, str]:
        """The formulas the runs' scenario starts with (a floating body's response), those
        that the columns there are can work out."""
        done = self.finished()
        try:
            scenario = case_scenario(done[0]) if done else None
        except (OSError, ValueError):
            scenario = None
        symbols = {n.symbol for n in self.numbers}
        out = {}
        for name, text in (scenario.result_formulas() if scenario is not None else {}).items():
            if any(re.search(rf"\b{re.escape(s)}\b", text) for s in symbols):
                out[name] = text
        return out

    def _key(self, folder: Path, stamp: float, number: Number, window: Window) -> tuple:
        return str(folder), stamp, window.kind, window.value, number

    def columns(self) -> list[Column]:
        """The table: the campaign's parameters, the numbers, the formulas; a row per
        run, NaN where a run has not finished or has no such number."""
        out: list[Column] = []
        taken: set[str] = set()

        def unique(symbol: str) -> str:
            name, k = symbol, 2
            while name in taken:
                name, k = f"{symbol}_{k}", k + 1
            taken.add(name)
            return name

        for k, one in enumerate(self.parameters):
            texts = [row[k] for row in self.cells]
            values: list = [_float(t) for t in texts]
            if any(v is None for v in values):
                values = texts
            symbol = unique(name_of(one["symbol"] or one["label"]))
            out.append(Column(symbol, one["label"], one["unit"], "parameter", values))
        done = {run: _stamp(run) for run in self.finished()}
        units = {s.name: s for s in self.sources()} if self.numbers else {}
        for number in self.numbers:
            values, reasons = [], {}
            for row, run in enumerate(self.runs):
                if run not in done:
                    values.append(math.nan)
                    reasons[row] = "not finished"
                    continue
                key = self._key(run, done[run], number, self.window)
                value, why = self._values.get(key, (math.nan, "not worked out yet"))
                values.append(value)
                if why:
                    reasons[row] = why
            unit = _unit(number, units.get(number.source))
            out.append(Column(unique(number.symbol), number.label, unit, "number", values, reasons))
        names = {c.symbol: np.asarray(c.values, float) for c in out if c.numeric}
        for name, values in self._scenario_values().items():
            names.setdefault(name, values)
        for symbol, text in self.formulas.items():
            reasons = {}
            try:
                with np.errstate(all="ignore"):
                    value = np.asarray(evaluate(text, names), float)
                values = np.broadcast_to(value, (len(self.runs),)).astype(float)
                names[symbol] = values
            except (ValueError, KeyError, TypeError, ZeroDivisionError, SyntaxError) as error:
                why = str(error.args[0]) if error.args else str(error)
                values = np.full(len(self.runs), math.nan)
                reasons = dict.fromkeys(range(len(self.runs)), why)
            clean = [float(v) if math.isfinite(v) else math.nan for v in values]
            out.append(Column(unique(symbol), text, "", "formula", clean, reasons))
        return out

    def _scenario_values(self) -> dict[str, np.ndarray]:
        """What formulas can use besides the columns: swl, the still water level (F 60);
        for runs made from a scenario its values by their symbols (d, H, T, Q ...) and L,
        the wavelength of waves."""
        found: dict[str, list[float]] = {}
        for row, run in enumerate(self.runs):
            stamp = (run / CTRL).stat().st_mtime_ns if (run / CTRL).is_file() else 0
            if self._scenarios.get(run, (None,))[0] != stamp:
                level = ControlFile.read(run / CTRL).value("F 60", math.nan)
                self._scenarios[run] = (stamp, case_scenario(run), level)
            _stamp, scenario, level = self._scenarios[run]
            found.setdefault("swl", [math.nan] * len(self.runs))[row] = level
            if scenario is None:
                continue
            name = next(n for n, kind in SCENARIOS.items() if kind is type(scenario))
            values = {
                f.symbol: float(getattr(scenario, f.name))
                for f in FIELDS[name]
                if f.symbol and f.kind != "bool"
            }
            if hasattr(scenario, "wavelength"):
                values["L"] = float(scenario.wavelength)
            for symbol, value in values.items():
                found.setdefault(symbol, [math.nan] * len(self.runs))[row] = value
        return {k: np.asarray(v) for k, v in found.items()}

    def formula_names(self) -> list[str]:
        """What a formula can use."""
        names = [c.symbol for c in self.columns() if c.numeric]
        return names + [n for n in self._scenario_values() if n not in names]

    def add_formula(self, name: str, text: str) -> None:
        """One more formula; ValueError when it cannot be worked out."""
        name = name.strip()
        if not re.fullmatch(r"[A-Za-z]\w*", name):
            raise ValueError(f"{name!r} is not a name: letters, digits and _, as in Cf")
        taken = [c.symbol for c in self.columns() if c.symbol not in self.formulas]
        if name in taken:
            raise ValueError(f"{name} is a column already")
        before = self.formulas.get(name)
        self.formulas[name] = text.strip()
        column = next(c for c in self.columns() if c.kind == "formula" and c.symbol == name)
        if len(column.reasons) == len(self.runs) and self.runs:
            why = column.reasons[0]
            if before is None:
                del self.formulas[name]
            else:
                self.formulas[name] = before
            raise ValueError(why)

    def states(self) -> list[str]:
        """Of each run: "done", "failed" or "" (not run, or going on)."""
        out = []
        for run in self.runs:
            code = _exit(run)
            out.append("" if code is None else "done" if code == 0 else "failed")
        return out

    # --------------------------------------------------------------- the plot
    def plot_choice(self, columns: list[Column] | None = None) -> tuple[str, str, str]:
        """(x, y, one line per) of the plot: as chosen where that is there, else the
        first parameter that varies, the first number, the next parameter that varies."""
        columns = self.columns() if columns is None else columns
        numeric = [c.symbol for c in columns if c.numeric]
        parameters = [c for c in columns if c.kind == "parameter"]
        varies = [c.symbol for c in parameters if len(set(c.values)) > 1]
        varies = varies or [c.symbol for c in parameters]
        results = [c.symbol for c in columns if c.kind != "parameter"]
        x, y = self.plot.get("x", ""), self.plot.get("y", "")
        if x not in numeric:
            x = next((s for s in varies if s in numeric), numeric[0] if numeric else "")
        if y not in numeric:
            y = results[0] if results else ""
        by = self.plot.get("by")
        if by is None or (by and by not in [c.symbol for c in columns]):
            by = next((s for s in varies if s != x), "")
        return x, y, "" if by == x else by

    def grid_symbol(self, columns: list[Column] | None = None) -> str:
        """The column of the cell size, where the campaign has at least three ("": none)."""
        columns = self.columns() if columns is None else columns
        for one, column in zip(self.parameters, columns, strict=False):
            if one["key"] == GRID and column.numeric and len(set(column.values)) > 2:
                return column.symbol
        return ""

    def grid_convergence(
        self, y: str, columns: list[Column] | None = None
    ) -> list[tuple[dict, Convergence | str]]:
        """Of a number, the order and the uncertainty on the grids there are: for each set
        of the other parameters' values ({symbol: value}, those that vary) the analysis,
        or why there is none. Empty for a campaign that does not vary the grid."""
        columns = self.columns() if columns is None else columns
        grid = self.grid_symbol(columns)
        table = {c.symbol: c for c in columns}
        if not grid or y not in table or table[y].kind == "parameter" or not table[y].numeric:
            return []
        others = self.others(grid, "", columns)
        sets: dict[tuple, list[int]] = {}
        for row in range(len(self.runs)):
            sets.setdefault(tuple(c.values[row] for c in others), []).append(row)
        out = []
        for key, rows in sets.items():
            here = [k for k in rows if not _missing(table[y].values[k])]
            sizes = [table[grid].values[k] for k in here]
            try:
                found = convergence(sizes, [table[y].values[k] for k in here])
            except ValueError as error:
                found = str(error)
            out.append(({c.symbol: v for c, v in zip(others, key, strict=True)}, found))
        return out

    def others(self, x: str, by: str, columns: list[Column] | None = None) -> list[Column]:
        """The parameters that vary besides those of the plot."""
        columns = self.columns() if columns is None else columns
        return [
            c
            for c in columns
            if c.kind == "parameter" and c.symbol not in (x, by) and len(set(c.values)) > 1
        ]

    def groups(
        self,
        x: str,
        y: str,
        by: str = "",
        columns: list[Column] | None = None,
        only: tuple[str, object] | None = None,
    ) -> list[Group]:
        """The points of a plot of ``y`` over ``x``, a :class:`Group` per value of ``by``
        (in the order of the values), each sorted along x; ``only``: of the runs where a
        parameter has this value."""
        table = {c.symbol: c for c in (self.columns() if columns is None else columns)}
        if x not in table or y not in table:
            return []
        keys = table[by].values if by in table else [""] * len(self.runs)
        try:
            order = sorted(set(keys))
        except TypeError:
            order = list(dict.fromkeys(keys))
        others = self.others(x, by, list(table.values()))
        grid = self.grid_symbol(list(table.values()))
        runs = range(len(self.runs))
        if only is not None and only[0] in table:
            runs = [k for k in runs if table[only[0]].values[k] == only[1]]
        out = []
        for key in order:
            points = sorted(
                (table[x].values[k], table[y].values[k], k)
                for k in runs
                if keys[k] == key
                and not _missing(table[x].values[k])
                and not _missing(table[y].values[k])
            )
            if not points:
                continue
            label = str(key)
            if isinstance(key, float):
                label = f"{by} = {key:g} {table[by].unit}".strip()
            xs, ys, rows = (list(v) for v in zip(*points, strict=True))
            # joined only where nothing but x changes from point to point
            alone = all(len({c.values[k] for k in rows}) == 1 for c in others)
            line = alone and len(set(xs)) == len(xs) > 1
            fit = None
            if line and x == grid:
                try:
                    fit = convergence(xs, ys)
                except ValueError:  # fewer than three grids have finished
                    pass
            out.append(Group(label, xs, ys, rows, line, fit))
        return out

    # --------------------------------------------------------------- out of LAGOON
    def rows(self) -> tuple[list[str], list[list]]:
        """(head, rows) of the whole table, the runs' names first."""
        columns = self.columns()
        head = ["run", *(c.title for c in columns)]
        rows = [[run.name, *(c.values[k] for c in columns)] for k, run in enumerate(self.runs)]
        return head, rows

    def save_table(self, path: str | Path) -> Path:
        """The table as CSV, or as Excel (.xlsx) with a second sheet that says what each
        column is."""
        path = Path(path).expanduser()
        head, rows = self.rows()
        if path.suffix.lower() == ".xlsx":
            from openpyxl import Workbook
            from openpyxl.styles import Font

            book = Workbook()
            sheet = book.active
            sheet.title = "Results"
            sheet.append(head)
            for row in rows:
                sheet.append([None if _missing(v) else v for v in row])
            about = book.create_sheet("Columns")
            about.append(["column", "what it is", "unit"])
            for column in self.columns():
                about.append([column.symbol, column.label, column.unit])
            about.append([])
            about.append(["taken over", self.window.describe()])
            for page in (sheet, about):
                for cell in page[1]:
                    cell.font = Font(bold=True)
                page.freeze_panes = "A2"
            sheet.column_dimensions["A"].width = 28
            about.column_dimensions["B"].width = 60
            book.save(path)
            return path
        with open(path, "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file)
            writer.writerow(head)
            writer.writerows(
                ["" if _missing(v) else f"{v:.8g}" if isinstance(v, float) else v for v in row]
                for row in rows
            )
        return path


def _missing(value) -> bool:
    return isinstance(value, float) and not math.isfinite(value)


def _float(text) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _exit(run: Path) -> int | None:
    try:
        return int((run / "LAGOON_Run" / "exit").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def _stamp(run: Path) -> float:
    """When the run ended, or what was worked out of it since: then it is read anew."""
    newest = 0.0
    for path in (run / "LAGOON_Run" / "exit", run / "LAGOON_Gauges", run / "LAGOON_Post"):
        try:
            newest = max(newest, path.stat().st_mtime)
        except OSError:
            pass
    return newest


def _unit(number: Number, source: Source | None) -> str:
    if number.source == "run":
        return RUN_FACTS[number.statistic][1]
    if number.source == "flood":
        return FLOODED[number.statistic][1]
    if number.source == "reflection":
        return REFLECTION[number.statistic][1]
    if STATISTICS[number.statistic].kind == "time":
        return "s"
    if STATISTICS[number.statistic].kind == "ratio":
        return ""
    if source is None:
        return ""
    unit = source.units.get(number.column, "")
    if unit:
        return unit
    if source.group in ("wave gauges", "run-up", "sediment"):
        return "" if "shear" in source.name.lower() else "m"
    if source.group == "6DOF" and motion_name(number.column):
        return "°" if motion_name(number.column) in ("roll", "pitch", "yaw") else "m"
    if source.group in ("forces", "VRANS forces"):
        return "Nm" if number.column.startswith("M") else "N" if number.column[:1] == "F" else ""
    return ""


__all__ = [
    "Column",
    "Group",
    "Number",
    "REFLECTION",
    "RUN_FACTS",
    "Results",
    "Run",
    "STATISTICS",
    "Source",
    "Window",
]
