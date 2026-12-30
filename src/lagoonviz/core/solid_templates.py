# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Whole structures for the solid builder (``core.solid_builder``), each one part of the
list with the numbers an engineer has for it:

- an ogee weir with piers, a lock chamber, a road embankment with culverts, a caisson, a
  monopile with its scour protection: put together from the builder's own shapes
  (:func:`pieces`), so they can be taken apart into them;
- a ship's hull from its main dimensions (:func:`hull_surface`).

The water runs along x, waves come along it; *turn* the part for another direction. Heights
are levels of the case, not sizes. What cannot be built is a ValueError that says why.
NumPy only, no Qt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# ------------------------------------------------------------------ the ogee crest
#: the standard crest (WES) for a deep approach and a vertical face, in design heads: the
#: half axes of the ellipse before the crest, and K and n of xⁿ = K Hⁿ⁻¹ y behind it
ELLIPSE = (0.28, 0.164)
CREST_K, CREST_N = 2.0, 1.85
#: corners of each curve
CURVE = 32


@dataclass(frozen=True)
class Piece:
    """A piece of a template: a part's name, operation, shape, values and the rest."""

    name: str
    operation: str
    shape: str
    values: dict
    options: dict


def _piece(name: str, operation: str, shape: str, /, turn=None, copies=1, step=None, **values):
    options: dict = {}
    if turn is not None and any(turn):
        options["turn"] = tuple(turn)
    if copies > 1:
        options |= {"copies": copies, "step": tuple(step)}
    return Piece(name, operation, shape, values, options)


def _box(name, operation, x, y, z, **options):
    return _piece(
        name,
        operation,
        "box",
        **{"x1": x[0], "x2": x[1], "y1": y[0], "y2": y[1], "z1": z[0], "z2": z[1]},
        **options,
    )


def _want(true: bool, text: str) -> None:
    if not true:
        raise ValueError(text)


def ogee_profile(foot: float, crest: float, head: float, slope: float, toe: float):
    """The cross-section of an ogee weir, (along the flow from the crest axis, level): the
    vertical face, the ellipse up to the crest, the curve of the falling nappe down to
    where it is as steep as the slope (``slope`` across per one down), the slope, and an
    arc of radius ``toe`` that turns it into the floor."""
    a, b = (k * head for k in ELLIPSE)
    _want(head > 0, "the design head must be larger than 0")
    _want(crest - foot > b, f"the crest must be more than {b:.4g} m above the foot")
    _want(slope > 0, "the slope behind the crest must be larger than 0")
    _want(toe >= 0, "the radius at the toe cannot be negative")
    high = crest - foot
    t = np.linspace(0.0, 0.5 * math.pi, CURVE + 1)
    points = [(-a, foot)]
    points += list(zip(-a * np.cos(t), crest - b + b * np.sin(t), strict=True))
    # y = xⁿ / (K Hⁿ⁻¹): as steep as the slope at x_t
    n, k = CREST_N, CREST_K * head ** (CREST_N - 1.0)
    xt = (k / (n * slope)) ** (1.0 / (n - 1.0))
    xe = min(xt, (k * high) ** (1.0 / n))  # (the floor may come before)
    x = xe * np.linspace(0.0, 1.0, CURVE + 1)[1:]
    points += list(zip(x, crest - x**n / k, strict=True))
    left = high - xe**n / k
    if left <= 1e-9 * high:
        points[-1] = (points[-1][0], foot)
        return _rounded(points)
    end = xe + slope * left
    if toe > 0:
        angle = math.atan(1.0 / slope)
        size = math.hypot(slope, 1.0)
        reach = toe * math.tan(0.5 * angle)  # from the corner to where the arc begins
        _want(
            reach <= left * size,
            f"the radius at the toe is at most {left * size / math.tan(0.5 * angle):.4g} m here",
        )
        turn = angle * np.linspace(1.0, 0.0, CURVE // 2 + 1)
        points += list(
            zip(end + reach - toe * np.sin(turn), foot + toe * (1.0 - np.cos(turn)), strict=True)
        )
    else:
        points.append((end, foot))
    return _rounded(points)


def _rounded(points) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for x, z in points:
        p = (round(float(x), 9), round(float(z), 9))
        if not out or p != out[-1]:
            out.append(p)
    return out


def _nose(kind: str, x1: float, x2: float, y1: float, t: float) -> list[tuple[float, float]]:
    """A pier's plan between x1 and x2, t thick from y1: its nose upstream."""
    half = 0.5 * t
    _want(x2 - x1 > half, "the piers must be longer than half their thickness")
    if kind == "square":
        start = [(x1, y1 + t), (x1, y1)]
    elif kind == "pointed":
        start = [(x1 + half, y1 + t), (x1, y1 + half), (x1 + half, y1)]
    else:
        angle = np.linspace(0.5 * math.pi, 1.5 * math.pi, 25)
        x, y = x1 + half + half * np.cos(angle), y1 + half + half * np.sin(angle)
        start = list(zip(x.tolist(), y.tolist(), strict=True))
    return _rounded([*start, (x2, y1), (x2, y1 + t)])


def _ogee(v: dict) -> list[Piece]:
    x, y1, y2, foot, crest = v["x"], v["y1"], v["y2"], v["z1"], v["crest"]
    _want(y2 > y1, "y: the end must be larger than the start")
    profile = ogee_profile(foot, crest, v["head"], v["slope"], v["toe"])
    # along the line towards +y, right of it is downstream (+x)
    weir = _piece("weir", "add", "profile", profile=profile, line=[(x, y1), (x, y2)])
    count, t = v["piers"], v["thick"]
    if not count:
        return [weir]
    _want(t > 0, "the thickness of the piers must be larger than 0")
    bay = (y2 - y1 - count * t) / (count + 1)
    _want(bay > 0, f"{count} piers of {t:g} m leave no opening between them")
    _want(v["top"] > crest, "the top of the piers must be above the crest")
    plan = _nose(v["nose"], x - v["before"], x + v["behind"], y1 + bay, t)
    piers = _piece(
        "pier",
        "add",
        "outline",
        copies=count,
        step=(0.0, bay + t, 0.0),
        points=plan,
        z1=foot,
        z2=v["top"],
    )
    return [weir, piers]


def _lock(v: dict) -> list[Piece]:
    x1, x2, head = v["x1"], v["x2"], v["head"]
    y, half, wall = v["y"], 0.5 * v["wide"], v["wall"]
    z1, floor, top = v["z1"], v["floor"], v["top"]
    _want(x2 > x1, "x: the end must be larger than the start")
    _want(half > 0 and wall > 0, "the chamber's width and its walls must be larger than 0")
    _want(floor >= z1, "the floor cannot be below the foot of the walls")
    _want(top > floor, "the top of the walls must be above the floor")
    _want(head > 0 and 2 * head < x2 - x1, "the two heads must leave a chamber between them")
    out = y + half + wall
    pieces = [
        _box("wall, right", "add", (x1, x2), (y - half - wall, y - half), (z1, top)),
        _box("wall, left", "add", (x1, x2), (y + half, out), (z1, top)),
    ]
    inside = (y - half, y + half)
    if floor > z1:
        pieces.append(_box("floor", "add", (x1, x2), inside, (z1, floor)))
    ends = (("upper", x1, x1 + head, v["sill1"]), ("lower", x2 - head, x2, v["sill2"]))
    for name, a, b, sill in ends:
        _want(floor <= sill < top, f"the {name} sill must lie between the floor and the top")
        if sill > floor:
            pieces.append(_box(f"{name} sill", "add", (a, b), inside, (z1, sill)))
    gate = v["gate"]
    if v["gates"] != "open":
        _want(0 < gate <= head, "a gate must be thicker than 0 and fit into its head")
    for name, a, b, sill in ends:
        if v["gates"] in (name, "both"):
            middle = 0.5 * (a + b)
            pieces.append(
                _box(
                    f"{name} gate",
                    "add",
                    (middle - 0.5 * gate, middle + 0.5 * gate),
                    inside,
                    (sill, top),
                )
            )
    return pieces


def _culvert(v: dict) -> list[Piece]:
    x, y1, y2, z1, crest = v["x"], v["y1"], v["y2"], v["z1"], v["crest"]
    m, count, d, wide = v["slope"], v["count"], v["high"], v["wide"]
    _want(y2 > y1, "y: the end must be larger than the start")
    _want(crest > z1, "the crest must be above the foot")
    _want(v["top"] > 0 and m >= 0, "the crest's width must be larger than 0, its slope 0 or more")
    _want(count >= 1, "a culvert needs one barrel or more")
    _want(d > 0, "the height of the barrels must be larger than 0")
    round_ = v["barrel"] == "round"
    if round_:
        wide = d
    _want(wide > 0, "the width of the barrels must be larger than 0")
    apart = v["apart"]
    _want(count == 1 or apart > wide, "the barrels must be further apart than they are wide")
    in_, out = v["in"], v["out"]
    _want(min(in_, out) >= z1, "the barrels cannot lie below the foot of the embankment")
    _want(max(in_, out) + d < crest, "the barrels must lie below the crest")
    half, high = 0.5 * v["top"], crest - z1
    toe = half + m * high
    bank = [(-toe, z1), (toe, z1), (half, crest), (-half, crest)]
    if m == 0:
        bank = [(-half, z1), (half, z1), (half, crest), (-half, crest)]
    pieces = [_piece("embankment", "add", "profile", profile=bank, line=[(x, y1), (x, y2)])]
    group = (count - 1) * apart
    middle = 0.5 * (y1 + y2)
    first = middle - 0.5 * group
    walls = [toe, toe]  # how far from the axis the barrels begin and end
    if v["ends"] == "headwall" and m > 0:
        # an upright face where the bank covers the barrels by a quarter of their height
        cover = min(0.25 * d, 0.5 * (crest - max(in_, out) - d))
        cut = group + 2.0 * wide
        _want(cut < y2 - y1, "the headwalls are wider than the embankment is long")
        sides = (middle - 0.5 * cut, middle + 0.5 * cut)
        for i, (name, sign, invert) in enumerate((("inlet", -1, in_), ("outlet", 1, out))):
            walls[i] = half + m * (crest - invert - d - cover)
            across = sorted((x + sign * walls[i], x + sign * (toe + d)))
            pieces.append(_box(f"{name}'s headwall", "subtract", across, sides, (invert, crest)))
    # on the line of the inverts, and a little beyond: by its height at a slope; at a
    # headwall just so far that its slanting end is through (no groove in the apron)
    fall = (in_ - out) / (walls[0] + walls[1])
    beyond = d if walls[0] == toe else (0.01 + 0.5 * abs(fall)) * d
    a, b = x - walls[0] - beyond, x + walls[1] + beyond
    up, low = in_ + fall * beyond, out - fall * beyond
    if round_:
        pieces.append(
            _piece(
                "barrel",
                "subtract",
                "pipe",
                copies=count,
                step=(0.0, apart, 0.0),
                **{"x1": a, "y1": first, "z1": up + 0.5 * d},
                **{"x2": b, "y2": first, "z2": low + 0.5 * d, "r1": 0.5 * d, "r2": 0.5 * d},
            )
        )
    else:
        angle = math.atan(fall)
        xc, zc = 0.5 * (a + b), 0.5 * (up + low + d)
        long, thick = 0.5 * (b - a) / math.cos(angle), 0.5 * d * math.cos(angle)  # (d: upright)
        pieces.append(
            _box(
                "barrel",
                "subtract",
                (xc - long, xc + long),
                (first - 0.5 * wide, first + 0.5 * wide),
                (zc - thick, zc + thick),
                turn=(0.0, math.degrees(angle), 0.0),
                copies=count,
                step=(0.0, apart, 0.0),
            )
        )
    return pieces


def _caisson(v: dict) -> list[Piece]:
    x1, x2, y1, y2, base, top = (v[k] for k in ("x1", "x2", "y1", "y2", "base", "top"))
    for name, a, b in (("x", x1, x2), ("y", y1, y2)):
        _want(b > a, f"{name}: the end must be larger than the start")
    _want(top > base, "the top must be above the base")
    pieces = []
    if v["mound"] > 0:
        berm, m, foot = v["berm"], v["slope"], base - v["mound"]
        _want(berm >= 0 and m >= 0, "the berm and the slope of the mound cannot be negative")
        middle, half = 0.5 * (x1 + x2), 0.5 * (x2 - x1) + berm
        toe = half + m * v["mound"]
        bank = [(-toe, foot), (toe, foot), (half, base), (-half, base)]
        line = [(middle, y1), (middle, y2)]
        pieces.append(_piece("mound", "add", "profile", profile=bank, line=line))
    pieces.append(_box("caisson", "add", (x1, x2), (y1, y2), (base, top)))
    rows, cells = v["rows"], v["cells"]
    _want(bool(rows) == bool(cells), "cells need a number along x and one along y (0 and 0: solid)")
    if rows:
        t, slab = v["wall"], v["slab"]
        _want(t > 0 and slab > 0, "the walls and the slab must be thicker than 0")
        _want(base + slab < top, "the slab is thicker than the caisson is high")
        a = (x2 - x1 - (rows + 1) * t) / rows
        b = (y2 - y1 - (cells + 1) * t) / cells
        _want(min(a, b) > 0, "the walls leave no room for so many cells")
        deep = (base + slab, top + 0.1 * (top - base))  # (open at the top)
        for row in range(rows):
            x = x1 + t + row * (a + t)
            pieces.append(
                _box(
                    "cells" if rows == 1 else f"cells, row {row + 1}",
                    "subtract",
                    (x, x + a),
                    (y1 + t, y1 + t + b),
                    deep,
                    copies=cells,
                    step=(0.0, b + t, 0.0),
                )
            )
        if v["slots"]:
            s, wide = v["slots"], v["slot"]
            low, up = v["slot1"], v["slot2"]
            _want(wide > 0 and s * wide < b, f"the slots of a cell must fit into its {b:.4g} m")
            _want(base + slab <= low < up, "the slots must lie above the slab, their top higher")
            _want(up < top, "the slots must end below the top")
            gap = (b - s * wide) / (s + 1)
            for i in range(s):
                y = y1 + t + gap + i * (wide + gap)
                pieces.append(
                    _box(
                        "slots" if s == 1 else f"slots {i + 1}",
                        "subtract",
                        (x1 - t, x1 + 1.5 * t),
                        (y, y + wide),
                        (low, up),
                        copies=cells,
                        step=(0.0, b + t, 0.0),
                    )
                )
    elif v["slots"]:
        raise ValueError("slots need cells behind them")
    if v["parapet"] > 0:
        thick = v["parapet_wide"]
        _want(0 < thick <= x2 - x1, "the parapet must be thicker than 0 and stand on the caisson")
        _want(
            not rows or thick <= v["wall"] + 1e-12,
            "above open cells the parapet stands on the front wall: no thicker than it",
        )
        crown = (top, top + v["parapet"])
        pieces.append(_box("parapet", "add", (x1, x1 + thick), (y1, y2), crown))
    return pieces


def _monopile(v: dict) -> list[Piece]:
    x, y, z1, z2, bed = (v[k] for k in ("x", "y", "z1", "z2", "bed"))
    d1, d2, low, up = v["d1"], v["d2"], v["cone1"], v["cone2"]
    _want(min(d1, d2) > 0, "the diameters must be larger than 0")
    _want(z2 > z1, "the top must be above the lower end")
    at = {"x": x, "y": y}
    if d1 == d2:
        pieces = [_piece("pile", "add", "cylinder", **at, z1=z1, z2=z2, r=0.5 * d1)]
    else:
        _want(z1 < low < up <= z2, "the cone must lie between the lower end and the top")
        pieces = [
            _piece("pile", "add", "cylinder", **at, z1=z1, z2=low, r=0.5 * d1),
            _piece("cone", "add", "cone", **at, z1=low, z2=up, r1=0.5 * d1, r2=0.5 * d2),
        ]
        if up < z2:
            pieces.append(_piece("upper pile", "add", "cylinder", **at, z1=up, z2=z2, r=0.5 * d2))
    if v["scour"] > 0:
        thick, m, r = v["scour"], v["slope"], 0.5 * v["wide"]
        _want(m >= 0, "the slope of the scour protection cannot be negative")
        _want(r > 0.5 * d1, "the scour protection must be wider than the pile")
        _want(z1 <= bed and bed + thick < z2, "the scour protection must lie along the pile")
        pieces.append(
            _piece(
                "scour protection",
                "add",
                "cone",
                **at,
                **{"z1": bed, "z2": bed + thick, "r1": r + m * thick, "r2": r},
            )
        )
    return pieces


_PIECES = {
    "ogee": _ogee,
    "lock": _lock,
    "culvert": _culvert,
    "caisson": _caisson,
    "monopile": _monopile,
}


def pieces(word: str, values: dict) -> list[Piece]:
    """What a template is put together from, in order; ValueError: it cannot be built."""
    return _PIECES[word](values)


def can_be_taken_apart(word: str) -> bool:
    return word in _PIECES


# ------------------------------------------------------------------ the hull
#: stations of half the length, levels under water, levels of the side above it
STATIONS, LEVELS, SIDES = 48, 28, 2


def hull_exponents(cb: float, cm: float) -> tuple[float, float]:
    """n and m of y = B/2 (1 - |2x/L|ⁿ) (1 - (depth/T)ᵐ): block coefficient cb, midship
    section coefficient cm. Both 2: Wigley's hull (cb 4/9, cm 2/3)."""
    _want(0 < cm < 1, "the midship section coefficient must lie between 0 and 1")
    _want(0 < cb < cm, "the block coefficient must be larger than 0 and below the midship one")
    cw = cb / cm
    return cw / (1.0 - cw), cm / (1.0 - cm)


def hull_surface(v: dict) -> tuple[np.ndarray, np.ndarray]:
    """A ship's hull as points and triangles, turned outwards: bow and stern alike, the
    side upright above the waterline, a flat deck. Its bow points to +x."""
    long, beam, draught, freeboard = v["long"], v["beam"], v["draught"], v["freeboard"]
    _want(min(long, beam, draught) > 0, "length, beam and draught must be larger than 0")
    _want(freeboard > 0, "the freeboard must be larger than 0")
    n, m = hull_exponents(v["cb"], v["cm"])

    def spread(count, power):
        """0 - 1, close where 1 - sᵖ falls off."""
        s = np.linspace(0.0, 1.0, count + 1)
        return np.unique(np.round(np.r_[s, (1.0 - s) ** (1.0 / power)], 9))

    side = spread(STATIONS // 2, n)
    along = np.unique(np.r_[-side, side])
    deep = spread(LEVELS // 2, m)[::-1]  # keel to waterline
    z = np.r_[-draught * deep, freeboard * np.linspace(0.0, 1.0, SIDES + 1)[1:]]
    section = np.r_[1.0 - deep**m, np.ones(SIDES)]
    half = 0.5 * beam * np.outer(1.0 - np.abs(along) ** n, section)
    half[[0, -1], :] = 0.0  # the stems
    half[:, 0] = 0.0  # the keel
    x = 0.5 * long * along
    ni, nk = half.shape
    points, number = [], np.empty((2, ni, nk), np.int64)
    for i in range(ni):
        for k in range(nk):
            y = float(half[i, k])
            number[0, i, k] = number[1, i, k] = len(points)
            points.append((x[i], y, z[k]))
            if y > 0:
                number[1, i, k] = len(points)
                points.append((x[i], -y, z[k]))
    triangles = []
    for i in range(ni - 1):
        for k in range(nk - 1):
            for s in (0, 1):
                a, b = number[s, i, k], number[s, i + 1, k]
                c, d = number[s, i + 1, k + 1], number[s, i, k + 1]
                new = [(a, c, b), (a, d, c)]  # port (+y) looks to +y
                # (a stem's or the keel's corner is one point: that triangle goes)
                triangles += new if s == 0 else [t[::-1] for t in new]
        a, b = number[0, i, -1], number[0, i + 1, -1]  # the deck
        c, d = number[1, i + 1, -1], number[1, i, -1]
        triangles += [(a, c, b), (a, d, c)]
    t = np.array(triangles)
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
    # both sides of the keel and the stems lie on one line: no face between them
    return np.array(points) + (v["x"], v["y"], v["water"]), t


# ------------------------------------------------------------------ in a case
def defaults(word: str, domain, water: float, two_d: bool, area=None) -> dict:
    """A template's usual values: over ``area`` (x0, x1, y0, y1) or, without one, as large
    as goes well with the domain; levels by the still water ``water``."""
    x0, x1, y0, y1, z0, z1 = (float(c) for c in domain[:6])
    if not z0 < water:  # (no water level: the middle of the domain)
        water = 0.5 * (z0 + z1)
    deep = water - z0
    top = min(water + 0.4 * deep, z1) if z1 > water else water + 0.4 * deep
    if area is None:
        middle, reach = 0.5 * (x0 + x1), 0.5 * (x1 - x0)
        xa, xb, ya, yb = middle - 0.3 * reach, middle + 0.3 * reach, y0, y1
    else:
        xa, xb, ya, yb = (float(c) for c in area)
    xc, yc, w = 0.5 * (xa + xb), 0.5 * (ya + yb), yb - ya

    if word == "ogee":
        head = 0.25 * deep
        piers = 0 if two_d else 2
        values = {
            "x": xc if area is None else xa + ELLIPSE[0] * head,
            **{"y1": ya, "y2": yb, "z1": z0, "crest": z0 + 0.7 * deep, "head": head},
            **{"slope": 0.75, "toe": 0.5 * deep, "piers": piers, "thick": 0.06 * w},
            **{"nose": "round", "before": 1.0 * head, "behind": 3.0 * head, "top": top},
        }
    elif word == "lock":
        if area is None:
            xa, xb = x0 + 0.1 * (x1 - x0), x1 - 0.1 * (x1 - x0)
        wide = 0.5 * w
        floor = z0 + 0.1 * deep
        values = {
            **{"x1": xa, "x2": xb, "y": yc, "wide": wide, "wall": 0.5 * (w - wide)},
            **{"z1": z0, "floor": floor, "top": top, "head": 0.12 * (xb - xa)},
            **{"sill1": z0 + 0.4 * deep, "sill2": z0 + 0.2 * deep, "gates": "open"},
            "gate": 0.02 * (xb - xa),
        }
    elif word == "culvert":
        crest = min(water + 0.25 * deep, top)
        high = 0.4 * deep
        values = {
            **{"x": xc, "y1": ya, "y2": yb, "z1": z0, "crest": crest, "top": 0.8 * deep},
            **{"slope": 1.5, "barrel": "round", "count": 1, "high": high, "wide": high},
            **{"apart": 2.0 * high, "in": z0 + 0.1 * deep, "out": z0 + 0.05 * deep},
            "ends": "headwall",
        }
        if two_d or w < 3.0 * high:
            values["ends"] = "slope"
        if two_d:  # (an opening over all of the width)
            values |= {"barrel": "box", "wide": 2.0 * w}
    elif word == "caisson":
        if area is None:
            xa, xb = xc - 0.6 * deep, xc + 0.6 * deep
        high = top - z0
        values = {
            **{"x1": xa, "x2": xb, "y1": ya, "y2": yb, "base": z0 + 0.25 * deep, "top": top},
            **{"parapet": 0.0, "parapet_wide": 0.08 * high, "mound": 0.25 * deep},
            **{"berm": 0.3 * deep, "slope": 2.0, "rows": 0, "cells": 0},
            **{"wall": 0.08 * high, "slab": 0.08 * high, "slots": 0},
            **{"slot": 0.1 * high, "slot1": water - 0.25 * deep, "slot2": water + 0.1 * deep},
        }
    elif word == "monopile":
        d = 0.25 * min(xb - xa, w) if area is None else min(xb - xa, w) / 5.8
        if two_d:
            d = 0.25 * (xb - xa)
        d = min(d, 0.6 * deep) if area is None else d
        thick = min(0.1 * deep, 0.3 * d)
        values = {
            **{"x": xc, "y": yc, "z1": z0, "z2": top, "d1": d, "d2": d},
            **{"cone1": z0 + 0.5 * deep, "cone2": z0 + 0.8 * deep, "bed": z0},
            **{"wide": 4.0 * d, "scour": thick, "slope": 3.0},
        }
    elif word == "hull":
        long = xb - xa if area is not None else min(0.5 * (x1 - x0), 3.0 * w)
        beam = w if area is not None else long / 6.0
        if area is None and not two_d:
            beam = min(beam, 0.8 * w)
        draught = min(beam / 2.5, 0.5 * deep)
        values = {
            **{"x": xc, "y": yc, "water": water, "long": long, "beam": beam},
            **{"draught": draught, "freeboard": 0.5 * draught, "cb": 0.8, "cm": 0.98},
        }
    else:
        raise ValueError(f"{word!r} is not a template")
    return {k: float(f"{v:.6g}") if isinstance(v, float) else v for k, v in values.items()}


def describe(word: str, v: dict) -> str:
    """A template in a line of the list."""
    g = "{:g}".format
    if word == "ogee":
        text = f"at x {g(v['x'])}, crest {g(v['crest'])}, design head {g(v['head'])} m"
        return text + (f", {v['piers']} piers" if v["piers"] else "")
    if word == "lock":
        return f"x {g(v['x1'])} – {g(v['x2'])}, {g(v['wide'])} m wide, floor {g(v['floor'])} m"
    if word == "culvert":
        size = "" if v["barrel"] == "round" else f"{g(v['wide'])} × "
        return f"at x {g(v['x'])}, {v['count']} × {v['barrel']} {size}{g(v['high'])} m"
    if word == "caisson":
        text = f"x {g(v['x1'])} – {g(v['x2'])}, z {g(v['base'])} – {g(v['top'])} m"
        return text + (f", {v['rows']} × {v['cells']} cells" if v["rows"] else "")
    if word == "monopile":
        return f"at ({g(v['x'])}, {g(v['y'])}), D {g(v['d1'])}, z {g(v['z1'])} – {g(v['z2'])} m"
    return (
        f"at ({g(v['x'])}, {g(v['y'])}), {g(v['long'])} × {g(v['beam'])} × "
        f"{g(v['draught'])} m, CB {g(v['cb'])}"
    )
