# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Campaigns: many runs from one case and a table of parameters (no Qt).

A :class:`Campaign` is a case, the parameters that vary (the table's columns) and a
row of values for each run. Creating it makes a folder beside the case with a case
folder for each row, ready for the Run mode's queue::

    campaign = Campaign("~/runs/flume", "periods")
    campaign.add_column("Wave height")
    campaign.add_column("B 93:2")               # ctrl.txt, B 93, its second value
    campaign.combine({"Wave height": "0.05, 0.1", "B 93:2": "1.5 to 3 step 0.5"})
    campaign.problems()                          # what is wrong with the table
    campaign.check(0)                            # the input check of the first run
    folders = campaign.create()                  # ~/runs/periods/001_H0.05_T1.5, ...
    queue.add_many(folders, campaign.folder)

Two kinds of parameters (:func:`parameters` lists those of a case):

- **of the scenario** the case was made from (File › New case from a scenario): the
  wave height, the depth, the discharge ... Each run is set up anew for its values,
  so the grid, the zones, the gauges and the simulated time follow. What was changed
  by hand in the files since (:func:`hand_changes`) is kept in every run.
- **a value of ctrl.txt or control.txt**: this value changes, nothing else does.

The campaign's folder keeps the table (``campaign.csv``), the parameters
(``campaign.json``) and the case as it was (``000_case``), so that runs can be added
later, whatever has become of the case::

    campaign = Campaign.open("~/runs/periods")
    campaign.combine({"Wave height": "0.15", "B 93:2": "2, 3"})   # added to the table
    campaign.create()                                             # only the new ones

Runs are made in a folder of their own and moved in place at the end: a full disk, a
cancelled or killed LAGOON leaves no half made campaign.
"""

from __future__ import annotations

import copy
import csv
import glob
import io
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from lagoonviz.core.coupling import coupled_above, model_folders
from lagoonviz.core.data.controlfile import ControlFile, catalog_for
from lagoonviz.core.data.plain import plain
from lagoonviz.core.grid_study import cell_size, cell_sizes, with_cell_size
from lagoonviz.core.scenario_fields import FIELDS
from lagoonviz.core.scenarios import SCENARIOS, SOLVER_CODES, Scenario, recorded_scenario

CTRL, CONTROL = "ctrl.txt", "control.txt"
TABLE, RECORD, BASE = "campaign.csv", "campaign.json", "000_case"
#: more runs than this are taken for a mistake (a range with too small a step)
MOST_RUNS = 2000
#: what is not copied from the case into the runs: results, films, programs
OUTPUT_FOLDERS = re.compile(r"^(REEF3D_|DIVEMesh_|LAGOON_Run|\.)")
OUTPUT_FILES = re.compile(
    r"(^\.|\.(mp4|mov|png|jpg|log|lagoonviz|vtu|vtp|pvd)$|^REEF3D$|^DiveMESH$)", re.I
)
#: input files above this are cloned instead of copied where the disk can [bytes]
CLONE = 5_000_000


# ======================================================================== parameters
@dataclass(frozen=True)
class Parameter:
    """A value that can vary: of the case's scenario, or of its files."""

    #: "scenario:height", "ctrl.txt:B 93:2", "ctrl.txt:P 51#2:1", "both:M 10:1"
    key: str
    label: str
    unit: str = ""
    kind: str = "float"  # "float", "int", "choice"
    #: its value in the case, as text
    value: str = ""
    #: short, for a run's name: "H", "N47_"
    symbol: str = ""
    help: str = ""
    low: float = -math.inf
    high: float = math.inf
    options: tuple[str, ...] = ()
    #: what it is written for the value the scenario works out itself (0)
    zero: str = ""

    @property
    def of_scenario(self) -> bool:
        return self.key.startswith("scenario:")

    @property
    def title(self) -> str:
        return f"{self.label} [{self.unit}]" if self.unit else self.label

    def parse(self, text: str) -> str:
        """The value of a cell as it is kept; ValueError says what is wrong."""
        text = str(text).strip()
        if not text:
            raise ValueError(f"{self.label}: no value")
        if self.kind == "choice":
            for option in self.options:
                if option.lower() == text.lower():
                    return option
            raise ValueError(f"{self.label}: {', '.join(self.options)}, not {text}")
        if re.fullmatch(r"[-+]?\d*,\d+", text):  # 0,5
            text = text.replace(",", ".")
        try:
            number = float(text)
        except ValueError:
            raise ValueError(f"{self.label}: {text!r} is not a number") from None
        if not math.isfinite(number):
            raise ValueError(f"{self.label}: {text!r} is not a number")
        if self.kind == "int":
            if number != int(number):
                raise ValueError(f"{self.label}: a whole number, not {text}")
            number = int(number)
        if not self.low <= number <= self.high:
            raise ValueError(f"{self.label}: {text} is not within {self.low:g} to {self.high:g}")
        return repr(number).removesuffix(".0")  # (every digit: UTM coordinates)


#: the parameter that makes the whole grid finer or coarser (core.grid_study)
GRID = "grid:dx"


def _address(key: str) -> tuple[str, str, int, int]:
    """(file, code, line, value) of a file parameter's key, line and value from 0."""
    file, code, value = key.split(":")
    code, _, line = code.partition("#")
    return file, code, int(line or 1) - 1, int(value) - 1


#: where a scenario's values stand in ctrl.txt: (command, value), in case they were
#: changed there after the case was made
STANDS_IN = {
    "WaveFlume": {"height": ("B 93", 0), "period": ("B 93", 1), "depth": ("F 60", 0)},
    "IrregularWaves": {
        "height": ("B 93", 0),
        "period": ("B 93", 1),
        "depth": ("F 60", 0),
        "gamma": ("B 88", 0),
        "seed": ("B 139", 0),
    },
    "SolitaryWave": {"height": ("B 91", 0), "depth": ("F 60", 0)},
    "WavesOnBeach": {"height": ("B 93", 0), "period": ("B 93", 1), "depth": ("F 60", 0)},
    "WavesOnPile": {"height": ("B 93", 0), "period": ("B 93", 1), "depth": ("F 60", 0)},
    "WavesOnBreakwater": {"height": ("B 93", 0), "period": ("B 93", 1), "depth": ("F 60", 0)},
    "OpenChannel": {"discharge": ("W 10", 0), "depth": ("F 60", 0), "roughness": ("B 50", 0)},
    "ChannelPier": {"discharge": ("W 10", 0), "depth": ("F 60", 0), "roughness": ("B 50", 0)},
    "ChannelWeir": {"discharge": ("W 10", 0), "depth": ("F 60", 0), "roughness": ("B 50", 0)},
    "ChannelGroyne": {"discharge": ("W 10", 0), "depth": ("F 60", 0), "roughness": ("B 50", 0)},
    "RiverReach": {"discharge": ("W 10", 0), "roughness": ("B 50", 0)},
    "DamBreak": {"tailwater": ("F 60", 0)},
    "DecayTest": {"depth": ("F 60", 0)},
    "FloatingBox": {"height": ("B 93", 0), "period": ("B 93", 1), "depth": ("F 60", 0)},
    "PierScour": {"discharge": ("W 10", 0), "depth": ("F 60", 0)},
}


def _base(case: str | Path) -> tuple[Scenario | None, list[tuple[str, str]]]:
    """(the scenario a case was made from, the commands changed by hand since). A wave
    height, depth ... changed in the file is the scenario's own value from then on."""
    case = Path(case)
    now = {name: ControlFile.read(case / name) for name in (CTRL, CONTROL)}
    recorded = recorded_scenario(now[CTRL].text())
    if recorded is None:
        return None, []
    first = _generated(recorded)
    values = {}
    solver = next((n for n, k in SOLVER_CODES.items() if k == now[CTRL].int("A 10")), "")
    if solver in recorded.solvers:
        values["solver"] = solver
    for name, (code, index) in STANDS_IN.get(type(recorded).__name__, {}).items():
        was, is_ = first[CTRL].value(code, None, index), now[CTRL].value(code, None, index)
        if was and is_ and abs(is_ - was) > 1e-9 * abs(was):
            # (in proportion: a channel's slice has its share of the discharge)
            values[name] = float(f"{getattr(recorded, name) * is_ / was:.6g}")
    scenario = recorded.with_values(**values)
    try:
        second = _generated(scenario)
    except (ValueError, ZeroDivisionError, OverflowError):
        scenario, second = recorded, first
    changed = []
    for name, file in now.items():
        for code in dict.fromkeys([*first[name].codes(), *second[name].codes(), *file.codes()]):
            there = _values(file, code)
            if there not in (_values(first[name], code), _values(second[name], code)):
                changed.append((name, code))
    return scenario, changed


def case_scenario(case: str | Path) -> Scenario | None:
    """The scenario a case was made from, with its values as they are now."""
    return _base(case)[0]


def parameters(case: str | Path) -> list[Parameter]:
    """What can vary in a case: its scenario's values first, then each number in
    ctrl.txt and control.txt (M 10 once, for both)."""
    case = Path(case)
    found = []
    scenario = case_scenario(case)
    if scenario is not None:
        name = next(n for n, kind in SCENARIOS.items() if kind is type(scenario))
        found.append(
            Parameter(
                "scenario:solver",
                "Solver",
                kind="choice",
                value=scenario.solver,
                symbol="",
                help="The same case with another module of REEF3D",
                options=tuple(type(scenario).solvers),
            )
        )
        for spec in FIELDS[name]:
            if spec.kind == "bool" or spec.name == "processes":
                continue
            value = getattr(scenario, spec.name)
            found.append(
                Parameter(
                    f"scenario:{spec.name}",
                    spec.label,
                    spec.unit,
                    spec.kind,
                    value if spec.kind == "choice" else f"{value:.10g}",
                    spec.symbol,
                    spec.help,
                    spec.low,
                    spec.high,
                    zero=spec.zero,
                    options=tuple(name for name, _ in spec.options),
                )
            )
    dx = cell_size(ControlFile.read(case / CONTROL))
    if dx is not None:
        found.append(
            Parameter(
                GRID,
                "Cell size of the whole grid",
                "m",
                value=f"{dx:.6g}",
                symbol="dx",
                help="The same case on a coarser or finer grid, all directions alike, for the "
                "error the grid makes. The time step follows (N 47)",
                low=1e-9,
            )
        )
    for file in (CTRL, CONTROL):
        there = ControlFile.read(case / file)
        for code in there.codes():
            if code == "M 10" and file == CONTROL and any(p.key.startswith("both:") for p in found):
                continue
            for line, entry in enumerate(there.entries(code)):
                for index in range(len(entry.values)):
                    one = _of_file(there, file, code, line, index)
                    if one is not None:
                        found.append(one)
    return found


def _of_file(there: ControlFile, file: str, code: str, line: int, index: int) -> Parameter | None:
    """A value of a file as a parameter; None when it is not a number."""
    entries = there.entries(code)
    info = catalog_for(file).get(code)
    words = plain(file, code)
    if line < len(entries):
        values = entries[line].values
    elif line == 0 and info is not None:  # not in the file: from the guide's defaults
        count = info.count or len(info.params) or 1
        values = list(info.default) if len(info.default) == count else [""] * count
    else:
        return None
    if index >= len(values):
        return None
    try:
        if values[index]:
            float(values[index])
    except ValueError:
        return None
    label = words.label if words else (info.title if info and info.title else code)
    name = words.name(index) if words else ""
    if not name and len(values) > 1:
        names = info.names() if info else []
        name = names[index] if index < len(names) else f"value {index + 1}"
    if name:
        label = f"{label}: {name}"
    if len(entries) > 1:
        label = f"{label} (line {line + 1})"
    kinds = info.kinds(len(values)) if info else ["double"] * len(values)
    if kinds[index] not in ("int", "double", "float"):
        return None
    where = "both" if code == "M 10" else file
    at = code + (f"#{line + 1}" if len(entries) > 1 else "")
    symbol = _symbol(file, code, index, len(values))
    return Parameter(
        f"{where}:{at}:{index + 1}",
        f"{label} ({'' if where == 'both' else file.split('.')[0] + ' '}{code})",
        words.unit(index) if words else "",
        "int" if kinds[index] == "int" else "float",
        values[index],
        symbol,
        words.help if words else (info.text[:300] if info else ""),
    )


#: letters for a few values of ctrl.txt, as the scenarios have them
SYMBOLS = {"B 93": ("H", "T"), "B 91": ("H", "L"), "W 10": ("Q",), "F 60": ("swl",)}


def _symbol(file: str, code: str, index: int, count: int) -> str:
    """Short for a run's name: "H", else the command: "N47_", "B2.1_"."""
    letters = SYMBOLS.get(code, ()) if file == CTRL else ()
    if index < len(letters):
        return letters[index]
    return code.replace(" ", "") + (f".{index + 1}" if count > 1 else "") + "_"


_COMMAND = re.compile(
    r"^(?:(ctrl|control|both)(?:\.txt)?[\s:]+)?([A-Z])\s*(\d+)(?:#(\d+))?"
    r"(?:\s*[:\[(]\s*(\d+)\s*[\])]?|\s+(\d+))?$",
    re.I,
)


def find_parameter(case: str | Path, text: str) -> Parameter:
    """The parameter a column is named after: its key, its label (with or without the
    unit), its symbol (H, T) or a command ("N 47", "B 93:2", "control B 1", also one
    that is not in the file yet). ValueError when there is none, or several."""
    known = parameters(case)
    wanted = " ".join(str(text).split())
    low = wanted.lower()
    for one in known:
        if low == one.key.lower() or low in (one.label.lower(), one.title.lower()):
            return one
        if one.key == GRID and low in ("dx", "dx [m]", "cell size", "cell size [m]"):
            return one
    bare = re.sub(r"\s*[\[(][^\])]*[\])]\s*$", "", low)
    for one in known:
        if one.of_scenario and (
            bare in (one.label.lower(), one.key.split(":")[1]) or wanted == one.symbol
        ):
            return one
    match = _COMMAND.match(wanted)
    if match is None:
        same = [p for p in known if bare and bare == p.label.rsplit(" (", 1)[0].lower()]
        if len(same) == 1:
            return same[0]
        raise ValueError(f"{text!r} is no parameter of this case")
    where, letter, number, line, first, second = match.groups()
    code = f"{letter.upper()} {int(number)}"
    if code == "M 10":
        files = [CTRL]
    elif where:
        files = [f"{where.lower()}.txt"]
    else:
        files = [f for f in (CTRL, CONTROL) if code in ControlFile.read(Path(case) / f)]
        files = files or [f for f in (CTRL, CONTROL) if code in catalog_for(f)]
        if len(files) > 1:
            raise ValueError(f"{code} is in both files: write ctrl {code} or control {code}")
    if not files:
        raise ValueError(f"{code} is no command of ctrl.txt or control.txt")
    there = ControlFile.read(Path(case) / files[0])
    index = int(first or second or 1) - 1
    one = _of_file(there, files[0], code, int(line or 1) - 1, index) if index >= 0 else None
    if one is None:
        raise ValueError(f"{text!r}: {files[0]} has no such value")
    return one


def parse_values(text: str) -> list[str]:
    """The values typed for one parameter: "0.05, 0.1, 0.15", "1 to 3 step 0.5" (the
    end included), "5 values from 1 to 3", or both kinds mixed with commas; with
    decimal commas they are separated by semicolons or spaces: "0,05; 0,1"."""
    text = text.strip()
    if ";" in text or re.search(r"\d,\d+(\s|$)", text) and not re.search(r",\s", text):
        if ";" in text or " " in text:
            text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    number = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
    out: list[str] = []
    for part in re.split(r"[;,\n\t]+", text):
        part = part.strip()
        if not part:
            continue
        span = re.fullmatch(rf"{number}\s*(?:to|–|\.\.)\s*{number}\s+(?:step|by)\s+{number}", part)
        spread = re.fullmatch(rf"(\d+)\s+(?:values\s+)?from\s+{number}\s+to\s+{number}", part)
        if span:
            start, end, step = (float(v) for v in span.groups())
            if step == 0 or (end - start) * step < 0:
                raise ValueError(f"{part!r}: this step does not lead from {start:g} to {end:g}")
            count = int(math.floor((end - start) / step + 1e-9)) + 1
            if count > MOST_RUNS:
                raise ValueError(f"{part!r} is {count:,} values")
            out += [f"{start + k * step:.10g}" for k in range(count)]
        elif spread:
            count, start, end = int(spread[1]), float(spread[2]), float(spread[3])
            if not 2 <= count <= MOST_RUNS:
                raise ValueError(f"{part!r}: 2 to {MOST_RUNS} values")
            out += [f"{start + k * (end - start) / (count - 1):.6g}" for k in range(count)]
        elif " to " in part:
            raise ValueError(f"{part!r}: as in 1 to 3 step 0.5")
        else:
            out += part.split()
    return out


def parse_table(text: str) -> tuple[list[str], list[list[str]]]:
    """(header, rows) of a pasted or CSV table: separated by tabs (Excel), semicolons
    or commas. The header is empty when the first line is all numbers."""
    lines = [line for line in text.splitlines() if line.strip() and line.strip()[0] not in "#%"]
    if not lines:
        return [], []
    separator = next((s for s in "\t;," if s in lines[0]), None)
    if separator is None:
        separator = next((s for s in "\t;," if any(s in line for line in lines)), None)
    if separator is None:
        rows = [[line.strip()] for line in lines]
    else:
        rows = list(csv.reader(io.StringIO("\n".join(lines)), delimiter=separator))
    return _with_header([[cell.strip() for cell in row] for row in rows])


def _with_header(rows: list[list[str]]) -> tuple[list[str], list[list[str]]]:
    """(header, rows): lines above the names (a title) and empty columns at the end are
    left out."""
    while rows and rows[0] and all(not row[-1] for row in rows if len(row) == len(rows[0])):
        width = len(rows[0]) - 1
        rows = [row[:width] for row in rows]
    widest = max((sum(map(bool, row)) for row in rows), default=0)
    while len(rows) > 1 and sum(map(bool, rows[0])) == 1 < widest:
        rows = rows[1:]
    if not rows or all(_is_number(c) for c in rows[0] if c):
        return [], rows
    return rows[0], rows[1:]


def read_table_file(path: str | Path) -> tuple[list[str], list[list[str]]]:
    """(header, rows) of a CSV, text or Excel file (its first sheet)."""
    path = Path(path).expanduser()
    if path.suffix.lower() not in (".xlsx", ".xlsm"):
        data = path.read_bytes()
        encoding = "utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
        try:
            return parse_table(data.decode(encoding))
        except UnicodeDecodeError:  # Excel's plain CSV
            return parse_table(data.decode("cp1252", errors="replace"))
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = []
        for values in book.worksheets[0].iter_rows(values_only=True):
            cells = [
                "" if v is None else f"{v:.10g}" if isinstance(v, float) else str(v).strip()
                for v in values
            ]
            if any(cells):
                rows.append(cells)
    finally:
        book.close()
    return _with_header(rows)


def _is_number(text: str) -> bool:
    try:
        float(text.replace(",", "."))
    except ValueError:
        return False
    return True


# ======================================================================== the files
def _values(file: ControlFile, code: str) -> list[list]:
    out = []
    for entry in file.entries(code):
        numbers = entry.numbers()
        out.append([round(n, 9) for n in numbers] if numbers is not None else entry.values)
    return out


def _generated(scenario: Scenario) -> dict[str, ControlFile]:
    return {name: ControlFile(name, text) for name, text in scenario.files().items()}


def hand_changes(case: str | Path) -> list[tuple[str, str]]:
    """(file, code) of the commands changed by hand since the case's scenario wrote it:
    every run of a campaign keeps them."""
    return _base(case)[1]


def _replace(target: ControlFile, code: str, source: ControlFile) -> None:
    """All lines of a command as in another file, comments too, in their place."""
    entries = [copy.deepcopy(line) for line in source.entries(code)]
    places = [k for k, line in enumerate(target.lines) if line.code == code]
    if not places:
        for entry in entries:
            target._insert(entry)
        return
    rest = [line for line in target.lines[places[0] :] if line.code != code]
    target.lines = target.lines[: places[0]] + entries + rest


@dataclass
class Checked:
    """What the input check says of a run: errors stop it."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    cells: int = 0
    processes: int = 1
    #: seconds on one process and bytes of output, roughly; None: not known
    work: float | None = None
    output: float | None = None


# ======================================================================== the campaign
class Campaign:
    """A case, the parameters that vary and a row of values per run (module doc)."""

    def __init__(self, case: str | Path, name: str = "", parent: str | Path | None = None) -> None:
        self.case = Path(case).expanduser().resolve()
        if coupled_above(self.case) or model_folders(self.case):
            raise ValueError(
                f"{self.case.name} is a coupled run: a campaign varies one model's files, not "
                "two that have to fit"
            )
        if not (self.case / CTRL).is_file():
            raise FileNotFoundError(f"{self.case} has no {CTRL}")
        self.name = name or f"{self.case.name}_campaign"
        self.parent = Path(parent).expanduser() if parent else self.case.parent
        if parent is None and (self.parent / RECORD).is_file():  # a run of a campaign
            self.parent = self.parent.parent
        self.columns: list[Parameter] = []
        self.rows: list[list[str]] = []
        #: the runs that are there already (:meth:`open`), the first rows of the table
        self.made: list[str] = []

    @classmethod
    def open(cls, folder: str | Path) -> Campaign:
        """A campaign that was made: its table, to add runs to it."""
        folder = Path(folder).expanduser().resolve()
        record = _record(folder)
        kept = folder / BASE
        case = kept if (kept / CTRL).is_file() else Path(record["case"])
        try:
            campaign = cls(case, folder.name, folder.parent)
        except FileNotFoundError:
            raise ValueError(f"{folder.name}: the case it was made from is gone ({case})") from None
        for one in record["parameters"]:
            campaign.add_column(one["key"])
        campaign.rows = [[str(v) for v in run["values"]] for run in record["runs"]]
        campaign.made = [run["folder"] for run in record["runs"]]
        return campaign

    @property
    def folder(self) -> Path:
        return self.parent / self.name

    @property
    def new(self) -> range:
        """The rows of the runs still to be made."""
        return range(len(self.made), len(self.rows))

    # --------------------------------------------------------------- the table
    def add_column(self, what: str | Parameter) -> Parameter:
        """One more parameter, with the case's value in the runs that are there."""
        one = what if isinstance(what, Parameter) else find_parameter(self.case, what)
        if any(c.key == one.key for c in self.columns):
            raise ValueError(f"{one.label} is in the table already")
        self.columns.append(one)
        for row in self.rows:
            row.append(one.value)
        return one

    def remove_column(self, index: int) -> None:
        if self.made:
            raise ValueError("the runs that are there differ by this parameter")
        del self.columns[index]
        for row in self.rows:
            del row[index]
        if not self.columns:
            self.rows.clear()

    def add_row(self, values: list[str] | None = None) -> None:
        self.rows.append(list(values) if values else [c.value for c in self.columns])

    def combine(self, values: dict[str, str]) -> int:
        """Every combination of the values given for the parameters (by key, label or
        what :func:`find_parameter` knows; as :func:`parse_values` reads them), the
        last one changing fastest; parameters not given keep the case's value. The
        table is these runs then (those that are there already stay before them, and are
        not made twice); returns how many runs it has."""
        given = {}
        for name, text in values.items():
            one = next((c for c in self.columns if name in (c.key, c.label)), None)
            if one is None:
                wanted = find_parameter(self.case, name)
                one = next((c for c in self.columns if c.key == wanted.key), wanted)
            given[one.key] = [one.parse(v) for v in parse_values(text)] or [one.value]
        lists = [given.get(c.key, [c.value]) for c in self.columns]
        count = math.prod(len(v) for v in lists)
        if count > MOST_RUNS:
            raise ValueError(f"these are {count:,} runs (at most {MOST_RUNS:,})")
        rows = [list(row) for row in itertools.product(*lists)] if lists else []
        there = self.rows[: len(self.made)]
        have = {tuple(c.parse(v) for c, v in zip(self.columns, r, strict=True)) for r in there}
        self.rows = there + [row for row in rows if tuple(row) not in have]
        return len(self.rows)

    def take_table(self, header: list[str], rows: list[list[str]]) -> int:
        """The table from a file or the clipboard: a header names its parameters (new
        columns; one called run, name or nr is left out), without one the values go
        into the columns that are there. Returns how many runs came in."""
        if header:
            keep = [
                k
                for k, name in enumerate(header)
                if name and name.lower() not in ("run", "name", "nr", "nr.", "no", "no.", "#")
            ]
            columns = [find_parameter(self.case, header[k]) for k in keep]
            twice = {c.label for c in columns if sum(o.key == c.key for o in columns) > 1}
            if twice:
                raise ValueError(f"{', '.join(sorted(twice))}: twice in the table")
        else:
            columns, keep = self.columns, list(range(len(self.columns)))
            if not columns:
                raise ValueError("the first line must name the parameters")
            widest = max((len(r) for r in rows), default=0)
            if widest != len(columns):
                raise ValueError(f"{widest} columns for {len(columns)} parameters")
        if len(rows) > MOST_RUNS:
            raise ValueError(f"{len(rows):,} runs (at most {MOST_RUNS:,})")
        taken = [[row[k] if k < len(row) else "" for k in keep] for row in rows]
        if header and self.made:  # added to the runs that are there, in their order
            keys = [c.key for c in columns]
            for one in columns:
                if all(c.key != one.key for c in self.columns):
                    self.add_column(one)
            self.rows += [
                [row[keys.index(c.key)] if c.key in keys else c.value for c in self.columns]
                for row in taken
            ]
        elif header:
            self.columns, self.rows = columns, taken
        else:
            self.rows += taken
        return len(taken)

    def names(self) -> list[str]:
        """The runs' folder names: a number and the values that differ between runs."""
        digits = max(3, len(str(len(self.rows))))
        varies = [
            k for k in range(len(self.columns)) if len({row[k] for row in self.rows}) > 1
        ] or range(len(self.columns))
        out = []
        for number, row in enumerate(self.rows, 1):
            parts = []
            for k in varies:
                try:
                    value = self.columns[k].parse(row[k])
                except ValueError:
                    value = "?"
                parts.append(self.columns[k].symbol + value)
            name = re.sub(r"[^\w.+-]", "", "_".join([f"{number:0{digits}d}", *parts]))
            out.append(name[:80].rstrip("."))
        return self.made + out[len(self.made) :]

    def problems(self) -> dict[int, str]:
        """What is wrong with the rows (by row): a cell that is no value, a run that is
        there twice."""
        out: dict[int, str] = {}
        seen: dict[tuple, int] = {}
        for index, row in enumerate(self.rows):
            try:
                values = tuple(c.parse(v) for c, v in zip(self.columns, row, strict=True))
            except ValueError as error:
                out[index] = str(error)
                continue
            if values in seen:
                out[index] = f"the same as run {seen[values] + 1}"
            seen.setdefault(values, index)
        return out

    def kept(self) -> dict[str, list[str]]:
        """By parameter, the commands changed by hand in the case that would follow it
        and do not (every run keeps them): "N 41", "control B 10"."""
        scenario, hand = _base(self.case)
        out: dict[str, list[str]] = {}
        if scenario is None or not hand:
            return out
        for k, one in enumerate(self.columns):
            if not one.of_scenario:
                continue
            made = []
            for text in dict.fromkeys(row[k] for row in self.rows):
                try:
                    values = self._scenario_values([(one, text)])
                    made.append(_generated(scenario.with_values(**values)))
                except (ValueError, ZeroDivisionError, OverflowError):
                    continue
            for name, code in hand:
                if any(_values(m[name], code) != _values(made[0][name], code) for m in made[1:]):
                    at = code if name == CTRL else f"control {code}"
                    out.setdefault(one.label, []).append(at)
        return out

    # --------------------------------------------------------------- a run's files
    @staticmethod
    def _scenario_values(row) -> dict:
        values = {}
        for one, text in row:
            if one.of_scenario:
                kind = {"choice": str, "int": int}.get(one.kind, float)
                values[one.key.split(":")[1]] = kind(one.parse(text))
        return values

    def scenario(self, index: int) -> Scenario | None:
        """The scenario of a run (None: the case has none)."""
        scenario = case_scenario(self.case)
        if scenario is None:
            return None
        row = zip(self.columns, self.rows[index], strict=True)
        return scenario.with_values(**self._scenario_values(row))

    def files(self, index: int) -> dict[str, ControlFile]:
        """ctrl.txt and control.txt of a run."""
        files = {n: ControlFile.read(self.case / n) for n in (CTRL, CONTROL)}
        row = list(zip(self.columns, self.rows[index], strict=True))
        if any(one.of_scenario for one, _ in row):
            made = _generated(self.scenario(index))
            for name, code in hand_changes(self.case):
                _replace(made[name], code, files[name])
            files = made
        size = None
        for one, text in row:
            if one.of_scenario:
                continue
            text = one.parse(text)
            if one.key == GRID:  # (last: of the grid as the others leave it)
                size = float(text)
                continue
            where, code, line, value = _address(one.key)
            for name in (CTRL, CONTROL) if where == "both" else (where,):
                entries = files[name].entries(code)
                info = catalog_for(name).get(code)
                if line < len(entries):
                    values = list(entries[line].values)
                else:
                    default = _of_file(files[name], name, code, 0, value)
                    count = max(info.count or len(info.params) or 1, value + 1) if info else 1
                    values = list(info.default) if info else []
                    if len(values) != count:
                        values = [""] * count
                    if default is None:
                        raise ValueError(f"{one.label}: not in this run's {name}")
                if value >= len(values):
                    raise ValueError(f"{one.label}: not in this run's {name}")
                values[value] = text
                if not all(values):
                    raise ValueError(f"{one.label}: {code} is not in {name}: give all its values")
                files[name].set(code, values, line)
        if size is not None:
            with_cell_size(files, size)
        return files

    def data(self, index: int) -> dict[str, str]:
        """The other input files a run's scenario makes for its values (a river's
        geo.dat); one changed by hand in the case stays as it is there."""
        if not any(one.of_scenario for one in self.columns):
            return {}
        made = self.scenario(index).data_files()
        if not made:
            return {}
        recorded = recorded_scenario(ControlFile.read(self.case / CTRL).text())
        first = recorded.data_files() if recorded is not None else {}
        out = {}
        for name, text in made.items():
            path = self.case / name
            try:
                own = path.is_file() and path.read_text(encoding="utf-8") != first.get(name)
            except (OSError, UnicodeDecodeError):
                own = True
            if not own:
                out[name] = text
        return out

    def _inputs(self) -> list[Path]:
        """The case's other input files (geo.dat, STL, wave files ...), and the saved
        states when it starts from one (I 40)."""
        restart = ControlFile.read(self.case / CTRL).int("I 40", 0) > 0
        found = []
        for path in sorted(self.case.iterdir()):
            if path.name in (CTRL, CONTROL) or OUTPUT_FILES.search(path.name):
                continue
            if path.is_symlink() and not path.exists():
                raise ValueError(f"{path.name} is a link to a file that is not there")
            if path.is_file():
                found.append(path)
            elif path.is_dir() and restart and "STATE" in path.name.upper():
                found.append(path)
        return found

    def grid_study(self, grids: int = 3, ratio: float = 1.5, finer: int = 0) -> int:
        """The table for a grid study: every run there is now on ``grids`` grids, their
        cells ``ratio`` apart, ``finer`` of them finer than the case's own."""
        sizes = cell_sizes(ControlFile.read(self.case / CONTROL), grids, ratio, finer)
        at = next((k for k, c in enumerate(self.columns) if c.key == GRID), None)
        if at is None:
            self.add_column(GRID)
            at = len(self.columns) - 1
        rows = [row[:at] + row[at + 1 :] for row in self.rows[len(self.made) :]] or [
            [c.value for k, c in enumerate(self.columns) if k != at]
        ]
        rows = [list(r) for r in dict.fromkeys(map(tuple, rows))]
        there = {tuple(r) for r in self.rows[: len(self.made)]}
        new = [r[:at] + [f"{size:.7g}"] + r[at:] for r in rows for size in sizes]
        self.rows = self.rows[: len(self.made)] + [r for r in new if tuple(r) not in there]
        return len(self.rows)

    def check(self, index: int) -> Checked:
        """The input check of a run as it would be made (nothing stays on the disk)."""
        from lagoonviz.core.data.setup import read_setup
        from lagoonviz.core.input_check import GRID_FOLDER, check_case

        out = Checked()
        try:
            files, data = self.files(index), self.data(index)
        except (ValueError, ZeroDivisionError, OverflowError) as error:
            out.errors.append(str(error))
            return out
        with tempfile.TemporaryDirectory(prefix="lagoon-campaign-") as folder:
            place = Path(folder)
            for name, file in files.items():
                if file:
                    file.write(place / name)
            try:
                inputs = self._inputs()
            except (OSError, ValueError) as error:
                out.errors.append(str(error))
                return out
            for path in inputs:
                if path.name not in data:
                    (place / path.name).symlink_to(path)
            for name, text in data.items():
                (place / name).write_text(text, encoding="utf-8")
            report = check_case(place)
            for finding in report.problems:
                if finding.where == GRID_FOLDER or "run DIVEMesh" in finding.message:
                    continue
                text = f"{finding.where}: {finding.message}"
                if finding.level == "error":
                    out.errors.append(text)
                elif finding.level == "warning":
                    out.warnings.append(text)
            setup = read_setup(place)
            out.processes = max(files[CTRL].int("M 10", 1), 1)
            if setup.cells is not None:
                nx, ny, nz = setup.cells
                out.cells = int(nx * ny * (1 if setup.solver == "SFLOW" else nz))
        try:
            scenario = self.scenario(index)
            if scenario is not None:
                alone = scenario.with_values(processes=1)
                out.work, out.output = alone.run_time(), alone.output_size()
                if out.cells and any(c.key == GRID for c in self.columns):
                    finer = out.cells / max(alone.grid().count, 1)
                    was = cell_size(_generated(alone)[CONTROL])
                    now = cell_size(files[CONTROL])
                    out.work *= finer * (was / now if was and now else 1.0)
                    out.output *= finer
        except (ValueError, ZeroDivisionError, OverflowError):
            pass
        return out

    # --------------------------------------------------------------- made
    def create(self, progress=None) -> list[Path]:
        """Make the campaign's folder with a case folder per run, or the runs added to
        one that is there (:meth:`open`); returns the new ones. ``progress(done of 1,
        text)`` may raise to cancel. All of them or none."""
        from lagoonviz.core.remote import refuse_to_write

        if not self.new:
            raise ValueError("the table has no new runs" if self.made else "the table has no runs")
        wrong = self.problems()
        if wrong:
            index, text = next(iter(wrong.items()))
            raise ValueError(f"run {index + 1}: {text}")
        if not re.fullmatch(r"[\w.+ -]+", self.name) or self.name.strip(". ") == "":
            raise ValueError(f"{self.name!r} is not a name for a folder")
        folder = self.folder
        refuse_to_write(folder / TABLE)
        if self.made:
            if [r["folder"] for r in _record(folder)["runs"]] != self.made:
                raise ValueError(f"{self.name} was changed meanwhile: open it again")
        elif folder.exists() and any(p.name != ".DS_Store" for p in folder.iterdir()):
            raise FileExistsError(f"{folder} is there already: choose another name")
        names = self.names()
        texts = {k: self.files(k) for k in self.new}  # all, before any is made
        inputs = self._inputs()
        if not self.parent.is_dir():
            raise FileNotFoundError(f"{self.parent} is not there")
        _room_for(self.parent, inputs, len(texts) + 1)
        making = self._making()
        try:
            making.mkdir()
            if not self.made:
                self._make(making / BASE, inputs, self._case_files())
            for done, (index, files) in enumerate(texts.items()):
                if progress is not None:
                    progress(done / len(texts), names[index])
                self._make(making / names[index], inputs, files, self.data(index))
            if self.made:
                for index in texts:
                    if (folder / names[index]).exists():
                        raise FileExistsError(f"{folder / names[index]} is there already")
                moved = []
                try:
                    for index in texts:
                        (making / names[index]).rename(folder / names[index])
                        moved.append(names[index])
                    self._write_table(folder, names)
                except BaseException:
                    for name in moved:
                        (folder / name).rename(making / name)
                    raise
            else:
                self._write_table(making, names)
                if folder.exists():  # empty
                    shutil.rmtree(folder)
                making.rename(folder)
        finally:
            shutil.rmtree(making, ignore_errors=True)
        self.made = names
        return [folder / names[k] for k in texts]

    def _making(self) -> Path:
        """Where the runs are made; what a LAGOON that was killed left there goes."""
        for left in self.parent.glob(f".{glob.escape(self.name)}.making-*"):
            pid = left.name.rsplit("-", 1)[1]
            if pid.isdigit() and not _alive(int(pid)):
                shutil.rmtree(left, ignore_errors=True)
        return self.parent / f".{self.name}.making-{os.getpid()}"

    def _case_files(self) -> dict[str, ControlFile]:
        return {n: ControlFile.read(self.case / n) for n in (CTRL, CONTROL)}

    @staticmethod
    def _make(
        run: Path,
        inputs: list[Path],
        files: dict[str, ControlFile],
        data: dict[str, str] | None = None,
    ) -> None:
        run.mkdir()
        for path in inputs:
            if not data or path.name not in data:
                _copy(path, run / path.name)
        for name, text in (data or {}).items():
            (run / name).write_text(text, encoding="utf-8")
        for name, file in files.items():
            if file:
                file.write(run / name)

    def _write_table(self, folder: Path, names: list[str]) -> None:
        rows = [[c.parse(v) for c, v in zip(self.columns, row, strict=True)] for row in self.rows]
        table = io.StringIO()
        writer = csv.writer(table, lineterminator="\n")
        writer.writerow(["run", *(c.title for c in self.columns)])
        writer.writerows([name, *row] for name, row in zip(names, rows, strict=True))
        source = self.case
        if self.made:
            source = _record(folder)["case"]
        record = {
            "version": 1,
            "case": str(source),
            "parameters": [
                {"key": c.key, "label": c.label, "unit": c.unit, "symbol": c.symbol}
                for c in self.columns
            ],
            "runs": [{"folder": n, "values": row} for n, row in zip(names, rows, strict=True)],
        }
        texts = {
            TABLE: table.getvalue(),
            RECORD: json.dumps(record, indent=1, ensure_ascii=False),
        }
        for name, text in texts.items():
            new = folder / f".{name}.new"
            new.write_text(text, encoding="utf-8")
            new.replace(folder / name)


def _record(folder: Path) -> dict:
    """What a campaign's folder says of itself; ValueError when it is none."""
    try:
        record = json.loads((folder / RECORD).read_text(encoding="utf-8"))
        assert all(isinstance(r["folder"], str) for r in record["runs"])
        assert all(isinstance(p["key"], str) for p in record["parameters"])
    except OSError:
        raise ValueError(f"{folder} is no campaign (it has no {RECORD})") from None
    except (ValueError, KeyError, TypeError, AssertionError):
        raise ValueError(f"{folder / RECORD} does not read") from None
    return record


def campaign_runs(folder: str | Path) -> list[Path]:
    """The case folders of a campaign's runs that are there, in their order."""
    folder = Path(folder).expanduser().resolve()
    runs = [folder / r["folder"] for r in _record(folder)["runs"]]
    return [run for run in runs if (run / CTRL).is_file()]


def campaign_table(folder: str | Path) -> tuple[list[dict], list[Path], list[list[str]]]:
    """(parameters: key, label, unit, symbol; the runs' folders; a row of values each) of
    a campaign, for its runs that are there."""
    folder = Path(folder).expanduser().resolve()
    record = _record(folder)
    parameters = [
        {k: str(p.get(k, "")) for k in ("key", "label", "unit", "symbol")}
        for p in record["parameters"]
    ]
    for one in parameters:  # (campaigns made before these letters)
        if one["key"].startswith(CTRL) and "#" not in one["key"]:
            _file, code, _line, index = _address(one["key"])
            if index < len(SYMBOLS.get(code, ())):
                one["symbol"] = SYMBOLS[code][index]
    there = [r for r in record["runs"] if (folder / r["folder"] / CTRL).is_file()]
    rows = [[str(v) for v in r["values"]] for r in there]
    return parameters, [folder / r["folder"] for r in there], rows


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def _room_for(folder: Path, inputs: list[Path], copies: int) -> None:
    """OSError when the copies of the input files do not fit on the disk (large ones
    are cloned on a Mac and take none)."""
    one = 0
    for path in inputs:
        files = path.rglob("*") if path.is_dir() else [path]
        for file in files:
            size = file.stat().st_size if file.is_file() else 0
            one += 0 if sys.platform == "darwin" and size > CLONE else size
    free = shutil.disk_usage(folder).free
    if one * copies > free - 1e8:
        raise OSError(
            f"the input files of {copies} runs take {one * copies / 1e9:.3g} GB, "
            f"{free / 1e9:.3g} GB are free"
        )


def _copy(source: Path, target: Path) -> None:
    """A copy; a large file as a clone where the disk can (APFS: no more space until
    one of them is changed)."""
    if source.is_dir():
        shutil.copytree(source, target)
        return
    if source.stat().st_size > CLONE:
        clone = ["cp", "-c"] if sys.platform == "darwin" else ["cp", "--reflink=auto"]
        try:
            done = subprocess.run([*clone, str(source), str(target)], capture_output=True)
            if done.returncode == 0:
                return
        except OSError:
            pass
    shutil.copy2(source, target)


__all__ = [
    "Campaign",
    "Checked",
    "Parameter",
    "campaign_runs",
    "campaign_table",
    "case_scenario",
    "find_parameter",
    "hand_changes",
    "parameters",
    "parse_table",
    "parse_values",
    "read_table_file",
]
