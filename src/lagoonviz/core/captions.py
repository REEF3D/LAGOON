# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Captions of films and saved images: a title, a line under it, a note, and numbers of
the run that go with the time, such as a ship's speed or the highest load in her lines;
and a logo in a corner.

The session keeps them (``Scene.captions``, set with :meth:`Session.set_captions`). A number
is read from a time series of the run (a file of REEF3D or REEF3D::CORAL), interpolated to
the time of the picture:

- ``label``: what stands over it
- ``source``: the time series, as the scene names it (``session.data.case(id).series``)
- ``columns``: the column; several, by commas or with ``*``, give the highest of them
- ``factor`` and ``unit``: 0.001 and "kN" for a column in N
- ``decimals``
- ``from_start``: the change since the start of the record
- ``signs``: ("forward", "aft"): the number without its sign, and the word after the unit
- ``value``: a fixed number instead of a time series

The logo is one of LAGOON's own (:data:`LOGOS`) or a picture file, in the corner
``logo_corner``, ``logo_size`` times as wide as by default, on a light plate or without one
(``logo_plate``).

No Qt here.
"""

from __future__ import annotations

import math
from fnmatch import fnmatchcase

import numpy as np

from lagoonviz.core.legend import CORNERS

#: all captions, as by default: none
CAPTIONS: dict = {
    "title": "",
    "subtitle": "",
    "note": "",
    "size": 1.0,
    "numbers": [],
    "logo": "",
    "logo_corner": "upper right",
    "logo_size": 1.0,
    "logo_plate": True,
}
#: the logos that come with LAGOON; any other name is a picture file
LOGOS = ("REEF3D", "LAGOON")
#: a number, as by default
NUMBER: dict = {
    "label": "",
    "source": "",
    "columns": "",
    "value": None,
    "factor": 1.0,
    "unit": "",
    "decimals": 1,
    "from_start": False,
    "signs": None,
}
SIZE_LIMITS = (0.4, 3.0)
LOGO_LIMITS = (0.3, 4.0)


def captions(values: dict | None = None) -> dict:
    """Full, checked captions from some settings (the rest as :data:`CAPTIONS`)."""
    values = dict(values or {})
    unknown = set(values) - set(CAPTIONS)
    if unknown:
        raise ValueError(
            f"captions have no {', '.join(sorted(unknown))}; known: {', '.join(CAPTIONS)}"
        )
    out = {k: str(values.get(k) or "") for k in ("title", "subtitle", "note")}
    size = values.get("size", 1.0)
    out["size"] = min(max(float(size), SIZE_LIMITS[0]), SIZE_LIMITS[1])
    out["numbers"] = [_number(n) for n in values.get("numbers") or []]
    out["logo"] = str(values.get("logo") or "").strip()
    corner = str(values.get("logo_corner") or CAPTIONS["logo_corner"])
    if corner not in CORNERS:
        raise ValueError(f"logo_corner: one of {', '.join(CORNERS)}, got {corner!r}")
    out["logo_corner"] = corner
    out["logo_size"] = min(max(float(values.get("logo_size", 1.0)), LOGO_LIMITS[0]), LOGO_LIMITS[1])
    out["logo_plate"] = bool(values.get("logo_plate", True))
    return out


def _number(given: dict) -> dict:
    unknown = set(given) - set(NUMBER)
    if unknown:
        raise ValueError(
            f"a number of the captions has no {', '.join(sorted(unknown))}; "
            f"known: {', '.join(NUMBER)}"
        )
    n = NUMBER | given
    signs = n["signs"]
    if signs is not None:
        signs = [str(s) for s in signs]
        if len(signs) != 2:
            raise ValueError("signs: two words, for a value above and below 0")
    return {
        "label": str(n["label"]),
        "source": str(n["source"]),
        "columns": str(n["columns"]),
        "value": None if n["value"] is None else float(n["value"]),
        "factor": float(n["factor"]),
        "unit": str(n["unit"]),
        "decimals": min(max(int(n["decimals"]), 0), 6),
        "from_start": bool(n["from_start"]),
        "signs": signs,
    }


def any_captions(values: dict | None) -> bool:
    """Whether there is something to write."""
    return bool(values) and any(
        values.get(k) for k in ("title", "subtitle", "note", "numbers", "logo")
    )


def make_room(layout: dict, said: dict | None) -> dict:
    """A legend layout (lagoonviz.core.legend) whose time and colour bars stand clear of the
    captions: upper right then, or in another corner that is free. Under the logo
    (:func:`~lagoonviz.core.legend.place`) where all are taken."""
    if not any_captions(said):
        return layout
    taken = []
    if said.get("title") or said.get("subtitle"):
        taken.append("upper left")
    if said.get("numbers"):
        taken += ["lower left", "lower right"]
    elif said.get("note"):
        taken.append("lower right")
    logo = said.get("logo_corner", CAPTIONS["logo_corner"]) if said.get("logo") else None
    free = [c for c in ("upper right", "lower right", "upper left", "lower left")
            if c not in taken and c != logo]  # fmt: skip
    # (the bars on their own side where they can)
    to = free[0] if free else logo if logo not in taken else "upper right"
    return layout | {k: to for k in ("bars", "time") if layout[k] in (*taken, logo)}


# ======================================================================== the numbers
def columns_of(text: str, names) -> list[str]:
    """The columns a text names: by commas, ``*`` for any letters; "" the first."""
    names = list(names)
    wanted = [w.strip() for w in text.split(",") if w.strip()]
    if not wanted:
        return names[:1]
    return [n for n in names if any(n == w or fnmatchcase(n, w) for w in wanted)]


def value_of(number: dict, series, time: float) -> float:
    """The number at a time (NaN: none): of its columns the highest. ``series``: the
    TimeSeries it is read from. Outside the record: none."""
    if number["value"] is not None:
        return number["value"] * number["factor"]
    if series is None or not len(series):
        return math.nan
    t = series.time
    if not t[0] - 1e-9 <= time <= t[-1] + 1e-9:
        return math.nan
    found = []
    for name in columns_of(number["columns"], series.names):
        values = series.columns[name]
        value = float(np.interp(time, t, values))
        found.append(value - float(values[0]) if number["from_start"] else value)
    found = [v for v in found if math.isfinite(v)]
    return max(found) * number["factor"] if found else math.nan


def written(number: dict, value: float) -> tuple[str, str]:
    """(the number, the unit after it) as they are written; a dash where there is none."""
    unit = number["unit"]
    if not math.isfinite(value):
        return "\u2013", unit
    text = f"{value:.{number['decimals']}f}"
    if float(text) == 0:
        return text.lstrip("-"), unit
    if number["signs"]:
        word = number["signs"][0 if value > 0 else 1]
        return text.lstrip("-"), f"{unit} {word}".strip()
    return text.replace("-", "\u2212"), unit


def sources(session) -> dict[str, str]:
    """The time series there are: name -> how it is called in the window."""
    out: dict[str, str] = {}
    for item in session.scene:
        if item.kind == "case":
            case = session.data.case(item.id)
            for key, found in (case.series if case is not None and case.series else {}).items():
                out.setdefault(key, found.label)
    return out


def series_named(session, source: str):
    """The time series of this name among the session's cases, or None."""
    data = session.data
    for item in session.scene:
        if item.kind != "case":
            continue
        case = data.case(item.id)
        found = case.series.get(source) if case is not None and case.series else None
        if found is not None:
            try:
                return found.read()
            except (OSError, ValueError):
                return None
    return None


def numbers_at(session, time: float, said: dict | None = None) -> list[tuple[str, str, str]]:
    """(label, number, unit) of the session's captions, or of ``said``, at a time."""
    out = []
    for number in (session.scene.captions if said is None else said).get("numbers", []):
        series = None if number["value"] is not None else series_named(session, number["source"])
        out.append((number["label"], *written(number, value_of(number, series, time))))
    return out
