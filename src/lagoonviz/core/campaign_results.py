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

from lagoonviz.core.campaigns import GRID
from lagoonviz.core.data.controlfile import ControlFile
from lagoonviz.core.grid_study import Convergence, convergence
from lagoonviz.core.run_numbers import (
    FLOODED,
    REFLECTION,
    RUN_FACTS,
    STATISTICS,
    Number,
    Run,
    Source,
    Window,
    default_numbers,
    name_of,
    series_sources,
    unit_of,
)
from lagoonviz.core.run_sets import CTRL, campaign_table, case_scenario
from lagoonviz.core.scenario_fields import FIELDS
from lagoonviz.core.scenarios import SCENARIOS
from lagoonviz.core.tables import evaluate

CHOICE = "results.json"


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
        for symbol, label, unit, values in self.more_parameters():
            out.append(Column(unique(symbol), label, unit, "parameter", values))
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
            unit = unit_of(number, units.get(number.source))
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

    def more_parameters(self) -> list[tuple[str, str, str, list[float]]]:
        """(symbol, label, unit, a value per run) of more columns beside the parameters: none
        here, for programs that use LAGOON and know more of the runs."""
        return []

    def more_values(self) -> list[dict[str, float]]:
        """Of each run, more values for formulas by their names: none here, as
        :meth:`more_parameters`."""
        return [{} for _run in self.runs]

    def _scenario_values(self) -> dict[str, np.ndarray]:
        """What formulas can use besides the columns: swl, the still water level (F 60);
        :meth:`more_values`; for runs made from a scenario its values by their symbols
        (d, H, T, Q ...) and L, the wavelength of waves."""
        found: dict[str, list[float]] = {}
        more = self.more_values()
        for row, run in enumerate(self.runs):
            stamp = (run / CTRL).stat().st_mtime_ns if (run / CTRL).is_file() else 0
            if self._scenarios.get(run, (None,))[0] != stamp:
                level = ControlFile.read(run / CTRL).value("F 60", math.nan)
                self._scenarios[run] = (stamp, case_scenario(run), level)
            _stamp, scenario, level = self._scenarios[run]
            found.setdefault("swl", [math.nan] * len(self.runs))[row] = level
            for symbol, value in more[row].items():
                found.setdefault(symbol, [math.nan] * len(self.runs))[row] = value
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
