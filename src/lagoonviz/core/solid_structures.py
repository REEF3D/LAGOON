# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""More whole structures for the solid builder, beside those of ``core.solid_templates``:
bridge piers with their deck, a stepped spillway, a piano key weir, a vertical slot fish
pass, a broad-crested weir, a rubble mound breakwater, a semi-submersible, a jacket and
tetrapods. Each is put together from the builder's own shapes (:data:`PIECES`).

The water runs along x, waves come along it. Heights are levels of the case. What cannot be
built is a ValueError that says why.
"""

from __future__ import annotations

import math

import numpy as np

from lagoonviz.core.solid_pieces import FACE, Piece, Room, box, crest_curve, piece, rounded, want

#: the baffles of the fish pass T1 of Puertas, Pena and Teijeiro (2004) in slots: how far the
#: short one reaches in, how far apart across and along the pass the two end, the hook of
#: the long one from its end, and how far upstream it reaches
SLOT = {k: v / 0.160 for k, v in (("short", 0.217), ("across", 0.090), ("along", 0.121))}
HOOK = {"from": 0.086 / 0.160, "long": 0.243 / 0.160}
#: UMaine VolturnUS-S (IEA 15 MW; Allen et al. 2020), full size [m]
VOLTURNUS = {"radius": 51.75, "d": 12.5, "dc": 10.0, "wide": 12.5, "high": 7.0}
VOLTURNUS |= {"draught": 20.0, "freeboard": 15.0}
#: a tetrapod in heights: from its middle to a leg's end, the leg's radius there and, going
#: on inwards, at the middle: so that its volume is the 0.280 H³ of the Shore Protection Manual
LEG, TIP, ROOT = 0.644, 0.151, 0.2647
#: tetrapods of one pattern at most
MOST_UNITS = 400


def _across(v: dict) -> tuple[float, float, float]:
    x, y1, y2 = v["x"], v["y1"], v["y2"]
    want(y2 > y1, "y: the end must be larger than the start")
    return x, y1, y2


def _section(name: str, x: float, y1: float, y2: float, points, **options) -> Piece:
    """A cross-section (from x along the flow, level) from y1 to y2."""
    return piece(
        name, "add", "profile", profile=rounded(points), line=[(x, y1), (x, y2)], **options
    )


def _bridge(v: dict) -> list[Piece]:
    x, y1, y2 = _across(v)
    foot, soffit, count = v["z1"], v["soffit"], v["piers"]
    long, t, over, reach = v["long"], v["thick"], v["over"], v["abutment"]
    want(soffit > foot, "the deck must lie above the foot")
    want(count or v["deck"] > 0, "a bridge needs piers or a deck")
    want(min(over, reach, v["deck"]) >= 0, "footing, abutments and deck cannot be negative")
    pieces = []
    if count:
        want(t > 0 and long >= t, "the piers must be thicker than 0 and at least as long as thick")
        bay = (y2 - y1 - 2.0 * reach - count * t) / (count + 1)
        want(bay > 0, f"{count} piers of {t:g} m leave no opening between them")
        y = y1 + reach + bay + 0.5 * t
        row = {"turn": (0.0, 0.0, v["skew"]), "copies": count, "step": (0.0, bay + t, 0.0)}
        if over > 0:
            want(foot < v["footing"] < soffit, "the footings' top must lie between foot and deck")
            half = (0.5 * long + over, 0.5 * t + over)
            pieces.append(
                box(
                    "footing",
                    "add",
                    (x - half[0], x + half[0]),
                    (y - half[1], y + half[1]),
                    (foot, v["footing"]),
                    **row,
                )
            )
        plan = _pier(v["nose"], x, y, long, t)
        pieces.append(piece("pier", "add", "outline", points=plan, z1=foot, z2=soffit, **row))
    wide = v["wide"]
    if v["deck"] > 0 or reach > 0:
        want(wide > 0, "the deck must be wider than 0")
    if reach > 0:
        want(2 * reach < y2 - y1, "the abutments leave no opening")
        along = max(wide, long if count else 0.0)
        for name, a, b in (("right", y1, y1 + reach), ("left", y2 - reach, y2)):
            across = (x - 0.5 * along, x + 0.5 * along)
            pieces.append(box(f"abutment, {name}", "add", across, (a, b), (foot, soffit)))
    if v["deck"] > 0:
        across = (x - 0.5 * wide, x + 0.5 * wide)
        pieces.append(box("deck", "add", across, (y1, y2), (soffit, soffit + v["deck"])))
    return pieces


def _pier(kind: str, x: float, y: float, long: float, t: float) -> list[tuple[float, float]]:
    """A pier's plan about (x, y), both noses alike."""
    a, h = 0.5 * long, 0.5 * t
    if kind == "square":
        half = [(a, -h), (a, h)]
    elif kind == "pointed":
        half = [(a - h, -h), (a, 0.0), (a - h, h)]
    else:
        angle = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 25)
        half = [(a - h + h * math.cos(s), h * math.sin(s)) for s in angle]
    ring = rounded([(x + p, y + q) for p, q in (*half, *((-p, -q) for p, q in half))])
    return ring[:-1] if ring[0] == ring[-1] else ring


def _stepped(v: dict) -> list[Piece]:
    x, y1, y2 = _across(v)
    foot, step, slope = v["z1"], v["step"], v["slope"]
    want(step > 0, "the steps must be higher than 0")
    points, xe = crest_curve(foot, v["crest"], v["head"], slope)
    want(xe is not None, "the crest's curve reaches the foot: no slope for steps")
    left = points[-1][1] - foot
    count = int(left / step + 1e-9)
    want(count >= 1, f"the slope is {left:.4g} m high: no room for a step of {step:g} m")
    end = xe + slope * left
    smooth = [*points, (end, foot)]
    edges = [(end - slope * step * i, foot + step * i) for i in range(count, -1, -1)]
    if edges[0][1] < points[-1][1] - 1e-9 * left:
        points.append(edges[0])
    for (_xa, _za), (xb, zb) in zip(edges[:-1], edges[1:], strict=True):
        points += [(_xa, zb), (xb, zb)]
    # (the last tread lies on the floor: the last riser ends the weir)
    pieces = [_section("weir with steps", x, y1, y2, points[:-1])]
    if v["wall"] > 0:
        t = v["wall_thick"]
        want(0 < 2 * t < y2 - y1, "the side walls leave no width between them")
        up = v["wall"]
        crest = [(a, b) for a, b in smooth[1:] if a >= 0]
        walls = [(-FACE[0] * v["head"], foot), (-FACE[0] * v["head"], v["crest"] + up)]
        walls += [(a, b + up) for a, b in crest] + [(end, foot)]
        pieces.append(_section("side wall, right", x, y1, y1 + t, walls))
        pieces.append(_section("side wall, left", x, y2 - t, y2, walls))
    return pieces


def _pianokey(v: dict) -> list[Piece]:
    x, y1, y2 = _across(v)
    foot, base, crest, over = v["z1"], v["base"], v["crest"], v["parapet"]
    long, up, down, t, units = v["long"], v["up"], v["down"], v["wall"], v["units"]
    want(base >= foot, "the base cannot lie below the foot")
    want(over >= 0 and min(up, down) >= 0, "parapet and overhangs cannot be negative")
    high = crest - over - base
    want(high > 0, "the crest must lie above the base by more than the parapet")
    want(up + down < long, "the overhangs leave nothing of the length to stand on")
    want(units >= 1, "a piano key weir needs one unit or more")
    want(v["ratio"] > 0 and t > 0, "Wi / Wo and Ts must be larger than 0")
    unit = (y2 - y1) / units
    keys = unit - 2.0 * t
    want(keys > 0, f"units of {unit:.4g} m leave no room beside their walls")
    wo = keys / (1.0 + v["ratio"])
    wi = keys - wo
    want(t < min(long - up, long - down), "the walls are thicker than the keys are long")

    def floor(lower: float) -> list[tuple[float, float]]:
        """A key's floor, its crest at 0 and its lower end at ``lower`` along the flow."""
        rise = high / (lower - t)
        thick = t * math.hypot(1.0, rise)
        end = lower - thick / rise
        want(end > 0, "the floors are too thick for the height of the keys")
        return [(0.0, base + high + rise * t - thick), (end, base), (lower, base)] + [
            (t, base + high),
            (0.0, base + high),
        ]

    outlet = floor(long - down)
    inlet = [(long - a, z) for a, z in floor(long - up)]
    wall = [
        *[(0.0, outlet[0][1]), (min(up, outlet[1][0]), base)],
        *[(max(long - down, inlet[1][0]), base), (long, inlet[0][1])],
        *[(long, crest), (0.0, crest)],
    ]
    pieces = []
    if base > foot:
        pieces.append(box("base", "add", (x + up, x + long - down), (y1, y2), (foot, base)))
    each = {"copies": units, "step": (0.0, unit, 0.0)}
    a = y1 + 0.5 * wo  # the first wall
    b = a + t + wi  # the second one
    pieces.append(_section("wall, right of an inlet", x, a, a + t, wall, **each))
    pieces.append(_section("wall, left of an inlet", x, b, b + t, wall, **each))
    into = 0.5 * t  # (the floors end within the walls)
    keys_ = [("inlet", inlet, (long - t, long), a + t - into, b + into, each)]
    middle = {"copies": units - 1, "step": (0.0, unit, 0.0)}
    keys_.append(("outlet, first half", outlet, (0.0, t), y1, a + into, {}))
    if units > 1:
        c = b + t - into
        keys_.append(("outlet", outlet, (0.0, t), c, c + wo + 2 * into, middle))
    keys_.append(("outlet, last half", outlet, (0.0, t), y2 - 0.5 * wo - into, y2, {}))
    for name, shape, end, low, far, more in keys_:
        pieces.append(_section(name, x, low, far, shape, **more))
        if over > 0:
            across = (x + end[0], x + end[1])
            low_z = base + high - min(t, 0.5 * high)  # (down into the floor's end)
            low_z = max(low_z, shape[0][1])
            pieces.append(
                box(f"{name}: parapet", "add", across, (low, far), (low_z, crest), **more)
            )
    return pieces


def _fishpass(v: dict) -> list[Piece]:
    x, y, foot, upper = v["x"], v["y"], v["z1"], v["upper"]
    pools, long, wide, slot = v["pools"], v["long"], v["wide"], v["slot"]
    drop, high, side, t = v["drop"], v["high"], v["wall"], v["baffle"]
    want(pools >= 1, "a fish pass needs one pool or more")
    want(min(long, wide, slot, high, side, t) > 0, "lengths and thicknesses must be larger than 0")
    want(drop >= 0, "the drop cannot be negative")
    full = (pools + 1) * long
    lower = upper - (pools + 1) * drop
    want(lower > foot, f"the floor falls to {lower:.4g} m: the foot must lie below that")
    short = wide - SLOT["short"] * slot  # where the short one begins
    tip = short - SLOT["across"] * slot  # where the long one ends
    hook = tip - HOOK["from"] * slot
    want(hook > t, "the slot is too wide for the pool")
    reach = HOOK["long"] * slot
    want(reach > t and t < SLOT["along"] * slot, "the baffles are too thick for the slot")
    want(long > reach + SLOT["along"] * slot + t, "the pools are too short for the baffles")
    y0, y1 = y - 0.5 * wide, y + 0.5 * wide
    floor = [(0.0, foot), (full, foot), (full, lower), (0.0, upper)]
    wall = [(0.0, foot), (full, foot), (full, lower + high), (0.0, upper + high)]
    pieces = [
        _section("floor", x, y0, y1, floor),
        _section("side wall, right", x, y0 - side, y0, wall),
        _section("side wall, left", x, y1, y1 + side, wall),
    ]
    first = x + 0.5 * long  # the downstream face of the first long baffle
    level = upper - 0.5 * drop
    # (down into the floor, wherever the baffle stands on its slope)
    z = (level - 0.5 * drop - 0.5 * (lower - foot), level + high)
    row = {"copies": pools + 1, "step": (long, 0.0, -drop)}
    into = 0.5 * side
    along = SLOT["along"] * slot
    pieces += [
        box("long baffle", "add", (first - t, first), (y0 - into, y0 + tip), z, **row),
        box("its hook", "add", (first - reach, first), (y0 + hook - t, y0 + hook), z, **row),
        box(
            "short baffle",
            "add",
            (first + along, first + along + t),
            (y0 + short, y1 + into),
            z,
            **row,
        ),
    ]
    return pieces


def _broadcrest(v: dict) -> list[Piece]:
    x, y1, y2 = _across(v)
    high, long, before, behind, r = (v[k] - v["z1"] if k == "crest" else v[k] for k in _BROAD)
    want(high > 0, "the crest must be above the foot")
    want(long > 0, "the crest must be longer than 0")
    want(min(before, behind, r) >= 0, "the ramps and the radius cannot be negative")
    foot, crest = v["z1"], v["crest"]
    points = [(-before * high, foot)]
    if r > 0:
        turn = math.atan2(1.0, before)
        reach = r * math.tan(0.5 * turn)  # from the corner to where the arc begins and ends
        most = min(long, high * math.hypot(1.0, before))
        want(reach <= most, f"the radius is at most {most / math.tan(0.5 * turn):.4g} m here")
        for a in np.linspace(turn, 0.0, 13):
            points.append((reach - r * math.sin(a), crest - r * (1.0 - math.cos(a))))
    else:
        points.append((0.0, crest))
    points += [(long, crest), (long + behind * high, foot)]
    return [_section("weir", x, y1, y2, points)]


_BROAD = ("crest", "long", "before", "behind", "round")


def _rubble(v: dict) -> list[Piece]:
    x, y1, y2 = _across(v)
    foot, crest, half = v["z1"], v["crest"], 0.5 * v["wide"]
    want(crest > foot, "the crest must be above the foot")
    want(half > 0, "the crest must be wider than 0")
    want(min(v["sea"], v["lee"], v["berm"], v["toe"]) >= 0, "slopes and widths cannot be negative")
    # the seaward side from the crest down: (distance from the axis, level)
    side = [(half, crest)]
    below = crest
    for name in ("berm", "toe"):
        if v[name] > 0:
            z = v[f"{name}_z"]
            want(foot < z < below, f"the {name} must lie above the foot and below what is over it")
            r = side[-1][0] + v["sea"] * (below - z)
            side += [(r, z), (r + v[name], z)]
            below = z
    side.append((side[-1][0] + v["sea"] * (below - foot), foot))
    trunk = [(-r, z) for r, z in reversed(side)]
    trunk += [(half, crest), (half + v["lee"] * (crest - foot), foot)]
    pieces = [_section("trunk", x, y1, y2, trunk)]
    ends = {"start": (y1,), "end": (y2,), "both": (y1, y2)}.get(v["heads"], ())
    for y in ends:
        name = "head" if len(ends) == 1 else f"head at y {y:g}"
        for (r2, z2), (r1, z1) in zip(side[:-1], side[1:], strict=True):
            if z2 > z1:
                at = {"x": x, "y": y, "z1": z1, "z2": z2, "r1": r1, "r2": r2}
                pieces.append(piece(name, "add", "cone", **at))
    return pieces


def _semisub(v: dict) -> list[Piece]:
    x, y, water, count, radius = v["x"], v["y"], v["water"], v["columns"], v["radius"]
    d, dc, wide, high, brace = v["d"], v["dc"], v["wide"], v["high"], v["brace"]
    want(count >= 3, "it needs three outer columns or more")
    want(min(v["draught"], v["freeboard"], d, radius) > 0, "draught, freeboard, the distance and "
         "the diameter of the columns must be larger than 0")  # fmt: skip
    want(min(dc, brace, v["plate"]) >= 0, "diameters cannot be negative")
    keel, top = water - v["draught"], water + v["freeboard"]
    want(radius > 0.5 * (d + dc), "the outer columns stand in the centre one")
    angle = [math.radians(v["first"]) + 2.0 * math.pi * i / count for i in range(count)]
    at = [(x + radius * math.cos(a), y + radius * math.sin(a)) for a in angle]
    apart = 2.0 * radius * math.sin(math.pi / count)
    want(apart > d, "the outer columns stand in one another")
    pieces = [
        piece(f"column {i + 1}", "add", "cylinder", x=a, y=b, z1=keel, z2=top, r=0.5 * d)
        for i, (a, b) in enumerate(at)
    ]
    if dc > 0:
        pieces.append(
            piece("centre column", "add", "cylinder", x=x, y=y, z1=keel, z2=top, r=0.5 * dc)
        )
    star = [((x, y), p) for p in at] if v["layout"] in ("star", "both") else []
    ring = [(p, at[(i + 1) % count]) for i, p in enumerate(at)]
    if v["layout"] != "none":
        want(wide > 0 and 0 < high < top - keel, "the pontoons must be wider and higher than 0, "
             "and lower than the columns")  # fmt: skip
        for i, (p, q) in enumerate(star + (ring if v["layout"] in ("ring", "both") else [])):
            way = np.subtract(q, p) / math.dist(p, q)
            n = 0.5 * wide * np.array([-way[1], way[0]])
            plan = rounded([p - n, q - n, q + n, p + n])
            name = f"pontoon {i + 1}"
            pieces.append(piece(name, "add", "outline", points=plan, z1=keel, z2=keel + high))
    if v["plate"] > 0:
        want(v["plate"] > d, "the heave plates must be wider than the columns")
        want(0 < v["plate_high"] < top - keel, "the heave plates must be lower than the columns")
        for i, (a, b) in enumerate(at):
            level = {"z1": keel, "z2": keel + v["plate_high"]}
            pieces.append(
                piece(
                    f"heave plate {i + 1}", "add", "cylinder", x=a, y=b, **level, r=0.5 * v["plate"]
                )
            )
    if brace > 0:
        want(brace < min(d, dc or d) and brace < v["freeboard"], "the braces are too thick")
        z = top - brace
        spans = ring + ([((x, y), p) for p in at] if dc > 0 else [])
        for i, (p, q) in enumerate(spans):
            pieces.append(_bar(f"brace {i + 1}", (*p, z), (*q, z), brace))
    return pieces


def _bar(name: str, p, q, d: float) -> Piece:
    ends = {f"{c}{i}": float(v) for i, e in ((1, p), (2, q)) for c, v in zip("xyz", e, strict=True)}
    return piece(name, "add", "pipe", **ends, r1=0.5 * d, r2=0.5 * d)


def _jacket(v: dict) -> list[Piece]:
    z1, z2, count, bays = v["z1"], v["z2"], v["legs"], v["bays"]
    s1, s2, d, brace, low, up = (v[k] for k in ("side1", "side2", "d", "brace", "low", "up"))
    want(z2 > z1, "the top must be above the foot")
    want(count >= 3, "a jacket needs three legs or more")
    want(d > 0 and min(s1, s2) > d, "the legs must be thicker than 0 and stand apart")
    if bays or v["level"] != "none":
        want(0 < brace <= d, "the braces must be thicker than 0 and no thicker than the legs")
        want(z1 <= low < up <= z2, "the braces must lie between the foot and the top")

    def corner(i: int, z: float) -> tuple[float, float, float]:
        side = s1 + (s2 - s1) * (z - z1) / (z2 - z1)
        r = 0.5 * side / math.sin(math.pi / count)
        a = math.radians(v["first"]) + 2.0 * math.pi * (i % count) / count
        return v["x"] + r * math.cos(a), v["y"] + r * math.sin(a), z

    pieces = [_bar(f"leg {i + 1}", corner(i, z1), corner(i, z2), d) for i in range(count)]
    # bays as high as the jacket is wide there: the braces lean alike in all of them
    a, b = (s1 + (s2 - s1) * (z - z1) / (z2 - z1) for z in (low, up))
    n = max(bays, 1)
    if abs(b / a - 1.0) < 1e-6:
        levels = np.linspace(low, up, n + 1)
    else:
        levels = low + (up - low) * (a - a * (b / a) ** (np.arange(n + 1) / n)) / (a - b)
    for k in range(bays):
        for i in range(count):
            for j, (p, q) in enumerate(((i, i + 1), (i + 1, i))):
                name = f"brace {k + 1}.{2 * i + j + 1}"
                pieces.append(_bar(name, corner(p, levels[k]), corner(q, levels[k + 1]), brace))
    flat = {"ends": (levels[0], levels[-1]), "all": levels}.get(v["level"], ())
    for k, z in enumerate(flat):
        for i in range(count):
            pieces.append(
                _bar(f"level brace {k + 1}.{i + 1}", corner(i, z), corner(i + 1, z), brace)
            )
    return pieces


def _tetrapods(v: dict) -> list[Piece]:
    size, rows, units, m = v["size"], v["rows"], v["units"], v["slope"]
    want(size > 0, "the height of a unit must be larger than 0")
    want(rows >= 1 and units >= 1, "one row and one unit in it are the least")
    want(rows * units <= MOST_UNITS, f"at most {MOST_UNITS} units in a pattern")
    want(m >= 0, "the slope cannot be negative")
    want(units == 1 and rows == 1 or min(v["apart"], v["up"]) > 0, "the units need a distance")
    lean = math.atan2(1.0, m) if m > 0 else 0.0
    along = np.array([math.cos(lean), 0.0, math.sin(lean)])
    out = np.array([-math.sin(lean), 0.0, math.cos(lean)])
    side = np.array([0.0, 1.0, 0.0])
    reach = math.sqrt(8.0) / 3.0
    pieces = []
    for row in range(rows):
        turned = row % 2
        shift = 0.5 * v["apart"] * turned if units > 1 else 0.0
        middle = (
            np.array([v["x"], v["y"] - 0.5 * (units - 1) * v["apart"] + shift, v["z"]])
            - (0.25 * v["apart"] * side if units > 1 and rows > 1 else 0.0)
            + row * v["up"] * along
            + (1.0 - LEG) * size * out
        )
        legs = [out]
        for i in range(3):
            a = 2.0 * math.pi * i / 3.0 + math.pi * turned
            legs.append(reach * (math.cos(a) * along + math.sin(a) * side) - out / 3.0)
        for i, leg in enumerate(legs):
            tip = middle + LEG * size * leg
            ends = dict(zip(("x1", "y1", "z1", "x2", "y2", "z2"), (*middle, *tip), strict=True))
            pieces.append(
                piece(
                    f"row {row + 1}, leg {i + 1}",
                    "add",
                    "pipe",
                    copies=units,
                    step=(0.0, v["apart"], 0.0),
                    **{k: float(c) for k, c in ends.items()},
                    r1=ROOT * size,
                    r2=TIP * size,
                )
            )
    return pieces


#: what each is put together from
PIECES = {
    "bridge": _bridge,
    "stepped": _stepped,
    "pianokey": _pianokey,
    "fishpass": _fishpass,
    "broadcrest": _broadcrest,
    "rubble": _rubble,
    "semisub": _semisub,
    "jacket": _jacket,
    "tetrapods": _tetrapods,
}


# ------------------------------------------------------------------ in a case
def usual(word: str, room: Room) -> dict:
    """The usual values of a structure in the room a case has for it."""
    (x, y), w, deep, z0, water = room.middle, room.wide, room.deep, room.z0, room.water
    across = {"y1": room.ya, "y2": room.yb, "z1": z0}
    plan = min(room.xb - room.xa, w)
    if room.two_d:
        plan = room.xb - room.xa
    if word == "bridge":
        t = min(0.05 * w, 0.3 * deep)
        if room.given:
            t = min(t, 0.2 * (room.xb - room.xa))
        piers = 0 if room.two_d else 2
        return {
            **{"x": x, **across, "soffit": water + 0.2 * deep, "piers": piers},
            **{"long": 5.0 * t, "thick": t, "nose": "round", "skew": 0.0, "over": 0.5 * t},
            **{"footing": z0 + 0.1 * deep, "abutment": 0.0 if room.two_d else t},
            **{"deck": 0.1 * deep, "wide": deep if room.two_d else 6.0 * t},
        }
    if word == "stepped":
        head = 0.2 * deep
        return {
            "x": room.xa + FACE[0] * head if room.given else x,
            **{**across, "crest": z0 + 0.75 * deep, "head": head, "slope": 0.75},
            **{"step": 0.08 * deep, "wall": 0.0, "wall_thick": 0.03 * w},
        }
    if word == "pianokey":
        high = 0.5 * deep
        units = 1 if room.two_d else min(max(round(w / (1.2 * high)), 1), 8)
        long = 2.4 * high
        return {
            "x": room.xa if room.given else x - 0.5 * long,
            **{**across, "base": z0 + 0.25 * deep, "crest": z0 + 0.75 * deep, "long": long},
            **{"up": 0.25 * long, "down": 0.25 * long, "units": units, "ratio": 1.3},
            **{"wall": min(0.06 * high, 0.06 * w / units), "parapet": 0.0},
        }
    if word == "fishpass":
        run = room.xb - room.xa if room.given else 0.8 * (room.x1 - room.x0)
        wide = min(0.6 * w, 0.4 * run, 1.2 * deep)
        long = 1.225 * wide
        pools = min(max(int(run / long + 1e-9) - 1, 1), 8)
        drop = 0.08 * long
        return {
            **{"x": x - 0.5 * (pools + 1) * long, "y": y, "z1": z0},
            **{"upper": z0 + (pools + 2) * drop, "pools": pools, "long": long, "wide": wide},
            **{"slot": 0.16 * wide, "drop": drop, "high": 0.8 * wide, "wall": 0.06 * wide},
            "baffle": 0.03 * wide,
        }
    if word == "broadcrest":
        return {
            **{"x": x - 0.75 * deep, **across, "crest": z0 + 0.4 * deep, "long": 1.5 * deep},
            **{"before": 0.0, "behind": 3.0, "round": 0.1 * deep},
        }
    if word == "rubble":
        return {
            **{"x": x, **across, "crest": room.top, "wide": 0.5 * deep, "sea": 2.0, "lee": 1.5},
            **{"berm": 0.0, "berm_z": water, "toe": 0.4 * deep, "toe_z": z0 + 0.2 * deep},
            "heads": "none",
        }
    if word == "semisub":
        full = VOLTURNUS["radius"] + 0.5 * VOLTURNUS["d"]
        size = min(0.5 * plan / full, 0.6 * deep / VOLTURNUS["draught"])
        return {
            **{"x": x, "y": y, "water": water, "columns": 3, "first": 180.0, "layout": "star"},
            **{k: size * v for k, v in VOLTURNUS.items()},
            **{"plate": 0.0, "plate_high": 0.3 * VOLTURNUS["high"] * size, "brace": 0.0},
        }
    if word == "jacket":
        side = min((0.68 if room.given else 0.5) * plan, deep)
        return {
            **{"x": x, "y": y, "z1": z0, "z2": room.top, "legs": 4, "side1": side},
            **{"side2": 0.5 * side, "first": 45.0, "d": 0.06 * side, "bays": 3},
            **{"low": z0 + 0.06 * deep, "up": water + 0.5 * (room.top - water)},
            **{"brace": 0.035 * side, "level": "none"},
        }
    size = min(0.25 * deep, 0.3 * plan)
    units = 1 if room.two_d else min(max(int((w - 1.6 * size) / (1.3 * size)), 1), 6)
    return {
        **{"x": x - 1.3 * size, "y": y, "z": z0, "size": size, "rows": 3, "units": units},
        **{"apart": 1.3 * size, "up": (1.3 if units > 1 else 1.6) * size, "slope": 1.5},
    }


def describe(word: str, v: dict) -> str:
    """One in a line of the list."""
    g = "{:g}".format
    if word == "bridge":
        text = f"at x {g(v['x'])}, {v['piers']} piers {g(v['long'])} × {g(v['thick'])} m"
        return text + (f", turned by {g(v['skew'])}°" if v["skew"] else "")
    if word == "stepped":
        return f"at x {g(v['x'])}, crest {g(v['crest'])}, steps of {g(v['step'])} m"
    if word == "pianokey":
        return f"at x {g(v['x'])}, crest {g(v['crest'])} m, {v['units']} units"
    if word == "fishpass":
        return f"{v['pools']} pools {g(v['long'])} × {g(v['wide'])}, slot {g(v['slot'])} m"
    if word == "broadcrest":
        return f"at x {g(v['x'])}, crest {g(v['crest'])}, {g(v['long'])} m long"
    if word == "rubble":
        return f"at x {g(v['x'])}, crest {g(v['crest'])} m, slopes 1:{g(v['sea'])}, 1:{g(v['lee'])}"
    if word == "semisub":
        return (
            f"{v['columns']} columns D {g(v['d'])} at {g(v['radius'])}, draught {g(v['draught'])} m"
        )
    if word == "jacket":
        return f"{v['legs']} legs D {g(v['d'])}, z {g(v['z1'])} – {g(v['z2'])} m, {v['bays']} bays"
    return f"{v['rows']} × {v['units']} of {g(v['size'])} m"
