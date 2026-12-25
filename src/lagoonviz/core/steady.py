# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Whether a running case has settled: its gauges and forces say the same over and over
(no Qt). The Run mode ends a run then, if it was told to.

Regular waves: once they have passed the last gauge, the mean wave height at every gauge
and the force of each force box over the last five periods against the five before. A flow
without waves: after the water has passed through once, the mean levels and forces over the
last fifth of the run against the fifth before. Irregular waves, a single wave and a decay
test never settle: their run ends at its end time.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from lagoonviz.core.campaign_results import Run, _clean, series_sources
from lagoonviz.core.data import origin
from lagoonviz.core.data.setup import read_setup
from lagoonviz.core.motion import motion_name
from lagoonviz.core.scenarios.base import group_velocity
from lagoonviz.core.waves import zero_crossing

#: periods compared with as many before
PERIODS = 5
#: at most so many gauges and forces are looked at
MOST = 12


def can_settle(folder: str | Path) -> str:
    """Why a case cannot settle; "" when it can."""
    run = Run(Path(folder))
    ctrl = run.ctrl
    if ctrl.int("B 90", 0) > 0:
        if ctrl.value("B 93", 1.0) == 0.0:
            return "nothing drives it: it comes to rest"
        if not run.waves:
            return "a single wave does not settle"
        if run.waves == "irregular":
            return "irregular waves do not settle: their numbers need the whole run"
        return ""
    if ctrl.int("B 60", 0) > 0 or ctrl.value("W 10"):
        return ""
    return "nothing drives it: it comes to rest"


def settled(folder: str | Path, tolerance: float = 2.0) -> tuple[bool, str]:
    """(whether the case has settled within ``tolerance`` %, what was looked at or why
    not yet)."""
    folder = Path(folder)
    why = can_settle(folder)
    if why:
        return False, why
    run = Run(folder)
    series = _series(run)
    if not series:
        return False, "no wave gauge (P 51) and no force (P 81) to go by"
    now = max(float(time[-1]) for _n, time, _v, _s in series)
    if run.waves:
        start = _arrival(run, folder)
        if now < start + 2 * PERIODS * run.period:
            return False, "the waves have not passed the last gauge long enough"
        parts = [
            (now - PERIODS * run.period, now),
            (now - 2 * PERIODS * run.period, now - PERIODS * run.period),
        ]
    else:
        through = _through(run, folder)
        if now < 1.5 * through:
            return False, "the water has not passed through yet"
        parts = [(0.8 * now, now), (0.6 * now, 0.8 * now)]
    worst, where = 0.0, ""
    for name, time, values, scale in series:
        late, before = (_level(run, time, values, a, b) for a, b in parts)
        if late is None or before is None:
            return False, f"{name}: too few values yet"
        size = max(abs(before), scale)
        change = 100.0 * abs(late - before) / size if size > 0 else 0.0
        if change > worst:
            worst, where = change, name
    if worst > tolerance:
        return False, f"{where} still changes by {worst:.2g} %"
    count = len(series)
    return True, f"its {count} gauges, forces and motions change by less than {tolerance:g} %"


def _series(run: Run) -> list[tuple[str, np.ndarray, np.ndarray, float]]:
    """(name, times, values, the size a change is measured against at least)."""
    wave = run.ctrl.value("B 93", 0.0) or 0.0
    depth = run.depth or 0.0
    out = []
    for source in series_sources([run]):
        if "theor" in source.name.lower():
            continue
        if source.group == "wave gauges":
            columns, scale = source.columns, 0.2 * wave if run.waves else 0.2 * depth
        elif source.group in ("forces", "VRANS forces"):
            columns, scale = [c for c in ("Fx",) if c in source.columns], 0.0
        elif source.group == "6DOF" and source.name.endswith("motion") and run.waves:
            columns = [c for c in source.columns if motion_name(c) in ("heave", "pitch")]
            scale = 0.0
        else:
            continue
        table = run.series(source.name)
        for column in columns:
            try:
                time, values = _clean(table.time, table.columns[column])
            except ValueError:
                continue
            if time.size > 10 and np.ptp(values) > 0:
                least = scale
                if source.group == "6DOF":  # m, or degrees
                    least = 0.2 * wave if motion_name(column) == "heave" else 1.0
                name = motion_name(column) or f"{source.name}, {column}"
                out.append((name, time, values, least))
    if len(out) > MOST:
        out = [out[round(k)] for k in np.linspace(0, len(out) - 1, MOST)]
    return out


def _level(run: Run, time, values, start: float, end: float) -> float | None:
    """The mean wave height (or force range) of a stretch; without waves the mean."""
    inside = (time >= start) & (time <= end)
    if inside.sum() < 5:
        return None
    if not run.waves:
        t, v = time[inside], values[inside]
        integrate = getattr(np, "trapezoid", None) or np.trapz
        return float(integrate(v, t) / (t[-1] - t[0])) if t[-1] > t[0] else None
    found = zero_crossing(time, values, start, end)
    if found.n < 1:  # no waves there (yet): still water, or behind a wall
        return float(np.ptp(values[inside]))
    return found.hmean


def _arrival(run: Run, folder: Path) -> float:
    """When the waves have passed the gauge farthest along x."""
    table = run.series("Wave gauges")
    domain = read_setup(folder).domain
    if domain is not None:  # (the gauges are where the results are shown)
        domain = origin.of(folder).box(domain)
    first = domain[0] if domain is not None else 0.0
    far = max((p[0] for p in table.locations.values()), default=first) if table else first
    if far <= first and domain is not None:
        far = domain[1]
    depth = run.depth or 1.0
    if domain is not None and domain[4] < run.ctrl.value("F 60", 0.0):
        depth = max(run.ctrl.value("F 60", depth) - domain[4], 1e-3)
    return (far - first) / max(group_velocity(run.period, depth), 1e-6)


def _through(run: Run, folder: Path) -> float:
    """How long the water takes from the inflow to the outflow."""
    domain = read_setup(folder).domain
    flow = run.ctrl.value("W 10", 0.0) or 0.0
    if domain is None or not flow or not run.depth:
        return math.inf if not flow else 0.0
    speed = flow / max((domain[3] - domain[2]) * run.depth, 1e-9)
    return (domain[1] - domain[0]) / max(speed, 1e-9)


__all__ = ["can_settle", "settled"]
