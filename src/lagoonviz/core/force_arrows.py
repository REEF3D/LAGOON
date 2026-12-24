# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The water's force on floating bodies as arrows over them, for the Sea and Harbour looks.

Read from the run: REEF3D's 6DOF bodies (``REEF3D_6DOF_forces_<k>.dat`` with their position)
and the ships of REEF3D::CORAL that take their load from the flow (``flow_<body>_Fx``). The
horizontal force alone: the vertical one is mostly the weight carried. Each body has its own
scale, its largest force the longest arrow; the number at the arrow says how much.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

#: the longest arrow, of the size of the body seen from above
LONGEST = 0.45
_ORIGIN = re.compile(r"^\s*fluid_coupling\b.*?\borigin\s+(\S+)\s+(\S+)\s+(\S+)", re.M)


@dataclass(frozen=True)
class Load:
    """A body whose force is known: the columns of its force and of its place."""

    name: str
    force: object  # TimeSeries
    columns: tuple[str, str]
    place: object  # TimeSeries
    at: tuple[str, str, str]
    origin: tuple[float, float, float]
    most: float  # the largest horizontal force of the record [N]


@dataclass(frozen=True)
class Arrow:
    """An arrow to draw: from a point, along a horizontal direction, ``share`` (0 to 1) of
    the longest one, with its number."""

    name: str
    at: tuple[float, float, float]
    direction: tuple[float, float]
    share: float
    text: str


def coral_origin(folder) -> tuple[float, float, float]:
    """The point of REEF3D's grid that is CORAL's origin (coral.txt, ``fluid_coupling``)."""
    try:
        found = _ORIGIN.search((folder / "coral.txt").read_text(errors="replace"))
        return tuple(float(v) for v in found.groups()) if found else (0.0, 0.0, 0.0)
    except (OSError, ValueError):
        return (0.0, 0.0, 0.0)


def _most(series, columns) -> float:
    total = np.hypot(*(np.nan_to_num(series.columns[c]) for c in columns))
    # not the jolt of the start
    total = total[len(total) // 20 :]
    return float(total.max()) if len(total) else 0.0


def loads(session) -> list[Load]:
    """The bodies of the session's visible cases whose force is in the results."""
    out = []
    for item in session.scene:
        if item.kind != "case" or not item.visible:
            continue
        case = session.data.case(item.id)
        for key, found in (case.series if case is not None and case.series else {}).items():
            try:
                if re.search(r"6dof_forces_(\d+)$", key):
                    place = case.series.get(key.replace("forces", "position"))
                    if place is None:
                        continue
                    f, p = found.read(), place.read()
                    if {"Fx", "Fy"} <= set(f.columns) and {"XG", "YG", "ZG"} <= set(p.columns):
                        out.append(
                            Load(
                                f"Body {key.rsplit('_', 1)[1]}",
                                f,
                                ("Fx", "Fy"),
                                p,
                                ("XG", "YG", "ZG"),
                                (0.0, 0.0, 0.0),
                                _most(f, ("Fx", "Fy")),
                            )
                        )
                elif found.group == "CORAL":
                    f = found.read()
                    for name in f.names:
                        body = re.fullmatch(r"flow_(.+)_Fx", name)
                        at = tuple(f"{body[1]}_{c}" for c in "xyz") if body else ()
                        if not body or not {name[:-1] + "y", *at} <= set(f.columns):
                            continue
                        columns = (name, name[:-1] + "y")
                        origin = coral_origin(case.path)
                        out.append(Load(body[1], f, columns, f, at, origin, _most(f, columns)))
            except (OSError, ValueError):
                continue
    return [load for load in out if load.most > 0]


def force_text(newton: float) -> str:
    """A force as people say it: 850 kN, 1.2 MN."""
    size = abs(newton)
    for unit, name in ((1e6, "MN"), (1e3, "kN"), (1.0, "N")):
        if size >= unit or name == "N":
            value = size / unit
            return f"{value:.0f} {name}" if value >= 100 else f"{value:.3g} {name}"
    return ""


def arrows(found: list[Load], time: float) -> list[Arrow]:
    """The arrows of these bodies at a time (none before or after their record)."""
    out = []
    for load in found:
        fx, fy = (load.force.value_at(c, time) for c in load.columns)
        at = [load.place.value_at(c, time) for c in load.at]
        size = math.hypot(fx, fy)
        if not all(map(math.isfinite, (fx, fy, *at))) or size <= 0:
            continue
        where = tuple(a + o for a, o in zip(at, load.origin, strict=True))
        way = (fx / size, fy / size)
        out.append(Arrow(load.name, where, way, min(size / load.most, 1.0), force_text(size)))
    return out
