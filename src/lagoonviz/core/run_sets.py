# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Sets of runs: folders with several case folders and a record of them (no Qt).

A set is a folder with ``campaign.json`` (its runs and what varies between them), such as
a validation (``lagoonviz.core.validation``) or the runs another program has made for the
queue of the Run mode. :func:`campaign_runs` gives its case folders, :func:`campaign_table`
what varies between them. :func:`case_scenario` is the scenario a case was made from, with
its values as they are now.
"""

from __future__ import annotations

import json
from pathlib import Path

from lagoonviz.core.data.controlfile import ControlFile
from lagoonviz.core.scenarios import SOLVER_CODES, Scenario, recorded_scenario

CTRL, CONTROL = "ctrl.txt", "control.txt"
TABLE, RECORD = "campaign.csv", "campaign.json"

SYMBOLS = {"B 93": ("H", "T"), "B 91": ("H", "L"), "W 10": ("Q",), "F 60": ("swl",)}


def address(key: str) -> tuple[str, str, int, int]:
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


def scenario_and_changes(case: str | Path) -> tuple[Scenario | None, list[tuple[str, str]]]:
    """(the scenario a case was made from, the commands changed by hand since). A wave
    height, depth ... changed in the file is the scenario's own value from then on."""
    case = Path(case)
    now = {name: ControlFile.read(case / name) for name in (CTRL, CONTROL)}
    recorded = recorded_scenario(now[CTRL].text())
    if recorded is None:
        return None, []
    first = scenario_files(recorded)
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
        second = scenario_files(scenario)
    except (ValueError, ZeroDivisionError, OverflowError):
        scenario, second = recorded, first
    changed = []
    for name, file in now.items():
        for code in dict.fromkeys([*first[name].codes(), *second[name].codes(), *file.codes()]):
            there = command_values(file, code)
            if there not in (command_values(first[name], code), command_values(second[name], code)):
                changed.append((name, code))
    return scenario, changed


def case_scenario(case: str | Path) -> Scenario | None:
    """The scenario a case was made from, with its values as they are now."""
    return scenario_and_changes(case)[0]


def command_values(file: ControlFile, code: str) -> list[list]:
    out = []
    for entry in file.entries(code):
        numbers = entry.numbers()
        out.append([round(n, 9) for n in numbers] if numbers is not None else entry.values)
    return out


def scenario_files(scenario: Scenario) -> dict[str, ControlFile]:
    return {name: ControlFile(name, text) for name, text in scenario.files().items()}


def set_record(folder: Path) -> dict:
    """What a campaign's folder says of itself; ValueError when it is none."""
    try:
        record = json.loads((folder / RECORD).read_text(encoding="utf-8"))
        assert all(isinstance(r["folder"], str) for r in record["runs"])
        assert all(isinstance(p["key"], str) for p in record["parameters"])
    except OSError:
        raise ValueError(f"{folder} is no set of runs (it has no {RECORD})") from None
    except (ValueError, KeyError, TypeError, AssertionError):
        raise ValueError(f"{folder / RECORD} does not read") from None
    return record


def campaign_runs(folder: str | Path) -> list[Path]:
    """The case folders of a campaign's runs that are there, in their order."""
    folder = Path(folder).expanduser().resolve()
    runs = [folder / r["folder"] for r in set_record(folder)["runs"]]
    return [run for run in runs if (run / CTRL).is_file()]


def campaign_table(folder: str | Path) -> tuple[list[dict], list[Path], list[list[str]]]:
    """(parameters: key, label, unit, symbol; the runs' folders; a row of values each) of
    a campaign, for its runs that are there."""
    folder = Path(folder).expanduser().resolve()
    record = set_record(folder)
    parameters = [
        {k: str(p.get(k, "")) for k in ("key", "label", "unit", "symbol")}
        for p in record["parameters"]
    ]
    for one in parameters:  # (campaigns made before these letters)
        if one["key"].startswith(CTRL) and "#" not in one["key"]:
            _file, code, _line, index = address(one["key"])
            if index < len(SYMBOLS.get(code, ())):
                one["symbol"] = SYMBOLS[code][index]
    there = [r for r in record["runs"] if (folder / r["folder"] / CTRL).is_file()]
    rows = [[str(v) for v in r["values"]] for r in there]
    return parameters, [folder / r["folder"] for r in there], rows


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


__all__ = [
    "STANDS_IN",
    "SYMBOLS",
    "address",
    "campaign_runs",
    "campaign_table",
    "case_scenario",
    "command_values",
    "grid_of",
    "scenario_and_changes",
    "scenario_files",
    "set_record",
]
