# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The numbers of a run, from what REEF3D wrote (no Qt).

A :class:`Number` is a statistic (:data:`STATISTICS`) of a column of a time series (wave
gauges, force boxes, run-up gauges, floating bodies, probes ...), a reflection coefficient
or a share of spurious waves from the wave gauges, the land that was flooded as the
post-processing found it (:mod:`lagoonviz.core.flood`), or a fact of the run (how long it
took). It is taken over the :class:`Window`; by default the last eight periods of regular
waves, all but the first quarter of irregular ones, else the whole run::

    run = Run(Path("~/runs/flume").expanduser())
    run.number(Number("Force box 1", "Fx", "absmax"), Window())
    single_run_numbers("~/runs/flume", Window())      # those a report starts with

The reflection and the spurious waves are those of :mod:`lagoonviz.core.nwt`, by default
from when the waves have passed the last gauge; without gauges named, those in front of a
structure are used.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lagoonviz.core.analysis import spectrum, wave_parameters
from lagoonviz.core.data.controlfile import ControlFile
from lagoonviz.core.data.series import PLACED, SeriesFile, TimeSeries, find_series
from lagoonviz.core.motion import decay, motion_name
from lagoonviz.core.run_sets import CTRL, case_scenario
from lagoonviz.core.waves import zero_crossing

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
        out.append((number, value, unit_of(number, by_name.get(number.source)), why))
    return out


def unit_of(number: Number, source: Source | None) -> str:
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
    "FLOODED",
    "Number",
    "REFLECTION",
    "RUN_FACTS",
    "Run",
    "STATISTICS",
    "Source",
    "Window",
    "default_numbers",
    "name_of",
    "series_sources",
    "single_run_numbers",
    "unit_of",
]
