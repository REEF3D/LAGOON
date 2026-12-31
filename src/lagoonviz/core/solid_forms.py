# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The shapes and the whole structures of the solid builder (``core.solid_builder``) and the
values each of them has, as the form shows them and solids.json holds them."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Value:
    """A value of a shape: its key in solids.json and its name in the form."""

    key: str
    name: str
    tip: str = ""
    #: "number", "count" (a whole number), "choice", "points" (a list of pairs) or "file"
    kind: str = "number"
    #: of a choice: (word, its name in the form)
    choices: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Shape:
    word: str
    title: str
    tip: str
    values: tuple[Value, ...]
    #: how it is drawn in the 2D top view: "area", "outline", "line" ("": not)
    drawn: str = ""
    #: a whole structure (``core.solid_templates``)
    template: bool = False

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(v.key for v in self.values)


def _numbers(*pairs) -> tuple[Value, ...]:
    return tuple(Value(k, n) for k, n in pairs)


_BOX = _numbers(
    ("x1", "x start [m]"),
    ("x2", "x end [m]"),
    ("y1", "y start [m]"),
    ("y2", "y end [m]"),
)
_HEIGHTS = _numbers(("z1", "z start [m]"), ("z2", "z end [m]"))
_CENTRE = _numbers(("x", "x centre [m]"), ("y", "y centre [m]"))

SHAPES = (
    Shape("box", "Box", "A box along the axes; turn it below", (*_BOX, *_HEIGHTS), "area"),
    Shape(
        "cylinder",
        "Cylinder",
        "An upright cylinder: a pile, a column",
        (*_CENTRE, *_HEIGHTS, Value("r", "radius [m]")),
        "area",
    ),
    Shape(
        "cone",
        "Cone",
        "An upright cone or a piece of one: a transition piece, a scour protection",
        (
            *_CENTRE,
            *_HEIGHTS,
            *_numbers(("r1", "radius at start [m]"), ("r2", "radius at end [m]")),
        ),
        "area",
    ),
    Shape(
        "pipe",
        "Pipe or brace",
        "A round bar between two points: a brace of a jacket; subtracted, a culvert",
        _numbers(
            ("x1", "x from [m]"),
            ("y1", "y from [m]"),
            ("z1", "z from [m]"),
            ("x2", "x to [m]"),
            ("y2", "y to [m]"),
            ("z2", "z to [m]"),
            ("r1", "radius from [m]"),
            ("r2", "radius to [m]"),
        ),
    ),
    Shape(
        "sphere",
        "Sphere",
        "A sphere",
        (*_CENTRE, *_numbers(("z", "z centre [m]"), ("r", "radius [m]"))),
        "area",
    ),
    Shape(
        "wedge_x",
        "Wedge along x",
        "A slope: its top runs from the first height at x start to the second at x end, "
        "its base is at the lower of the two",
        (*_BOX, *_numbers(("z1", "z at x start [m]"), ("z2", "z at x end [m]"))),
        "area",
    ),
    Shape(
        "wedge_y",
        "Wedge along y",
        "A slope: its top runs from the first height at y start to the second at y end, "
        "its base is at the lower of the two",
        (*_BOX, *_numbers(("z1", "z at y start [m]"), ("z2", "z at y end [m]"))),
        "area",
    ),
    Shape(
        "outline",
        "Outline, pulled up",
        "A plan of any form between two heights: a pier, a quay, a caisson",
        (Value("points", "outline: x y, x y, ... [m]", "Its corners in plan", "points"), *_HEIGHTS),
        "outline",
    ),
    Shape(
        "profile",
        "Profile along a line",
        "A cross-section pulled along a line in plan: a weir, a dike, a breakwater",
        (
            Value(
                "profile",
                "profile: s z, s z, ... [m]",
                "Its corners: s across the line, positive to the right of its direction, and "
                "the height z",
                "points",
            ),
            Value("line", "line: x y, x y, ... [m]", "The line it follows in plan", "points"),
        ),
        "line",
    ),
    Shape(
        "stl",
        "STL file",
        "A closed surface from another program, a file of the case folder",
        (Value("file", "file", "In the case folder", "file"), Value("scale", "scale")),
    ),
)


def _count(key: str, name: str, tip: str = "") -> Value:
    return Value(key, name, tip, "count")


def _choice(key: str, name: str, *choices, tip: str = "") -> Value:
    return Value(key, name, tip, "choice", choices)


_ACROSS = _numbers(("y1", "y start [m]"), ("y2", "y end [m]"))

_NOSES = (("round", "Round"), ("pointed", "Pointed"), ("square", "Square"))

TEMPLATES = (
    Shape(
        "ogee",
        "Ogee weir with piers",
        "A spillway across the flow (along x) with the standard crest shape (WES, vertical "
        "face, deep approach), a slope, a rounded toe, and piers in equal openings",
        (
            Value("x", "x of the crest [m]"),
            *_ACROSS,
            Value("z1", "level of the foot [m]"),
            Value("crest", "level of the crest [m]"),
            Value("head", "design head [m]", "Water over the crest that its shape is made for"),
            Value("slope", "slope behind it, 1 down to [m]", "0.75: 1 down on 0.75 across"),
            Value("toe", "radius at the toe [m]", "0: a sharp corner"),
            _count("piers", "piers", "0: none; else in equal openings between y start and end"),
            Value("thick", "thickness of a pier [m]"),
            _choice("nose", "nose", *_NOSES),
            Value("before", "from before the crest [m]", "Where the piers begin, upstream of it"),
            Value("behind", "to behind the crest [m]", "Where the piers end, downstream of it"),
            Value("top", "level of the piers' top [m]"),
        ),
        "area",
        True,
    ),
    Shape(
        "lock",
        "Lock chamber",
        "A ship lock along x: walls, floor, an upper and a lower head with their sills, "
        "gates if wanted",
        (
            Value("x1", "x start, upper end [m]"),
            Value("x2", "x end, lower end [m]"),
            Value("y", "y of its axis [m]"),
            Value("wide", "width between the walls [m]"),
            Value("wall", "thickness of a wall [m]"),
            Value("z1", "level of the foot [m]"),
            Value("floor", "level of the floor [m]", "As the foot: no floor of its own"),
            Value("top", "level of the walls' top [m]"),
            Value("head", "length of a head [m]", "Where the sills and the gates are"),
            Value("sill1", "level of the upper sill [m]"),
            Value("sill2", "level of the lower sill [m]"),
            _choice(
                "gates",
                "gates closed",
                ("open", "None"),
                ("upper", "Upper"),
                ("lower", "Lower"),
                ("both", "Both"),
                tip="A closed gate is a solid wall; NHFLOW's lock.txt moves gates of its own",
            ),
            Value("gate", "thickness of a gate [m]"),
        ),
        "area",
        True,
    ),
    Shape(
        "culvert",
        "Embankment with culvert",
        "A road or a dam across the flow (along x) with round or box barrels through it",
        (
            Value("x", "x of its axis [m]"),
            *_ACROSS,
            Value("z1", "level of the foot [m]"),
            Value("crest", "level of the crest [m]"),
            Value("top", "width of the crest [m]"),
            Value("slope", "slope, 1 up on [m]", "2: 1 up on 2 across; 0: upright walls"),
            _choice("barrel", "barrels", ("round", "Round"), ("box", "Box")),
            _count("count", "how many barrels"),
            Value("high", "diameter or height [m]"),
            Value("wide", "width of a box [m]", "Of a box barrel; a round one has its diameter"),
            Value("apart", "from one to the next [m]", "Between the middles of two barrels"),
            Value("in", "invert at the inlet [m]", "Level of the barrel's lowest line upstream"),
            Value("out", "invert at the outlet [m]", "Level of its lowest line downstream"),
            _choice(
                "ends",
                "ends",
                ("headwall", "Headwall"),
                ("slope", "Cut to the slope"),
                tip="Headwall: the bank is cut back to an upright face around the barrels",
            ),
        ),
        "area",
        True,
    ),
    Shape(
        "caisson",
        "Caisson",
        "A vertical breakwater along y, waves from the x start side: solid or with cells "
        "open at the top, slots in the front wall, a parapet, on a mound",
        (
            *_BOX,
            Value("base", "level of the base [m]"),
            Value("top", "level of the top [m]"),
            Value("parapet", "height of the parapet [m]", "On the front edge; 0: none"),
            Value("parapet_wide", "thickness of the parapet [m]"),
            Value("mound", "height of the mound [m]", "Under the base; 0: none"),
            Value("berm", "berm of the mound [m]", "Before and behind the caisson"),
            Value("slope", "slope of the mound, 1 up on [m]"),
            _count("rows", "cells along x", "0: solid"),
            _count("cells", "cells along y", "0: solid"),
            Value("wall", "thickness of the walls [m]"),
            Value("slab", "thickness of the slab [m]", "Under the cells"),
            _count("slots", "slots per cell", "Upright, through the front wall; 0: closed"),
            Value("slot", "width of a slot [m]"),
            Value("slot1", "slots from level [m]"),
            Value("slot2", "slots to level [m]"),
        ),
        "area",
        True,
    ),
    Shape(
        "monopile",
        "Monopile with scour protection",
        "An upright pile, with a cone to a smaller diameter if the two differ, and a round "
        "layer of rock on the bed",
        (
            *_CENTRE,
            Value("z1", "level of its lower end [m]"),
            Value("z2", "level of its top [m]"),
            Value("d1", "diameter at the bed [m]"),
            Value("d2", "diameter at the top [m]", "As at the bed: no cone"),
            Value("cone1", "cone from level [m]"),
            Value("cone2", "cone to level [m]"),
            Value("bed", "level of the bed [m]"),
            Value("wide", "scour protection: diameter [m]", "Of its top"),
            Value("scour", "scour protection: thickness [m]", "0: none"),
            Value("slope", "scour protection: slope, 1 up on [m]"),
        ),
        "area",
        True,
    ),
    Shape(
        "hull",
        "Simple hull",
        "A ship from its main dimensions, bow and stern alike, the bow to +x; build it as "
        "floating.stl for a body that moves. CB 0.4444 and CM 0.6667: Wigley's hull",
        (
            Value("x", "x amidships [m]"),
            Value("y", "y of its axis [m]"),
            Value("water", "level of the waterline [m]"),
            Value("long", "length [m]"),
            Value("beam", "beam [m]"),
            Value("draught", "draught [m]"),
            Value("freeboard", "freeboard [m]", "From the waterline to the deck"),
            Value("cb", "block coefficient CB", "Displacement / (length · beam · draught)"),
            Value("cm", "midship coefficient CM", "Midship section / (beam · draught)"),
        ),
        "area",
        True,
    ),
    Shape(
        "bridge",
        "Bridge piers with deck",
        "Piers in equal openings across the flow (along x), turned to it if it comes askew, "
        "with footings, abutments and a deck",
        (
            Value("x", "x of the piers' middle [m]"),
            *_ACROSS,
            Value("z1", "level of the foot [m]"),
            Value("soffit", "level under the deck [m]", "The top of the piers"),
            _count("piers", "piers"),
            Value("long", "length of a pier [m]", "Along the flow"),
            Value("thick", "thickness of a pier [m]", "Round noses, as long as thick: a column"),
            _choice("nose", "noses", *_NOSES, tip="Upstream and downstream alike"),
            Value("skew", "turned by [°]", "About the upright, anticlockwise from above"),
            Value("over", "footing wider by [m]", "All round the pier; 0: no footing"),
            Value("footing", "level of the footings' top [m]"),
            Value("abutment", "abutments [m]", "How far they reach in from both ends; 0: none"),
            Value("deck", "thickness of the deck [m]", "0: no deck"),
            Value("wide", "width of the deck [m]", "Along the flow"),
        ),
        "area",
        True,
    ),
    Shape(
        "stepped",
        "Stepped spillway",
        "The ogee weir's crest, and behind it steps whose edges lie on the slope, with side "
        "walls if wanted",
        (
            Value("x", "x of the crest [m]"),
            *_ACROSS,
            Value("z1", "level of the foot [m]"),
            Value("crest", "level of the crest [m]"),
            Value("head", "design head [m]", "Water over the crest that its shape is made for"),
            Value("slope", "slope behind it, 1 down to [m]", "0.75: 1 down on 0.75 across"),
            Value("step", "height of a step [m]", "Whole steps, counted from the foot up"),
            Value("wall", "side walls above the slope [m]", "Upright; 0: none"),
            Value("wall_thick", "thickness of a side wall [m]"),
        ),
        "area",
        True,
    ),
    Shape(
        "pianokey",
        "Piano key weir",
        "Inlet and outlet keys side by side over a base, their sloping floors overhanging "
        "upstream and downstream (type A; names of Pralong et al. 2011)",
        (
            Value("x", "x of the upstream crest [m]"),
            *_ACROSS,
            Value("z1", "level of the foot [m]"),
            Value("base", "level of the base [m]", "The lowest point of the keys"),
            Value("crest", "level of the crest [m]"),
            Value("long", "length B [m]", "Along the flow, from crest to crest"),
            Value("up", "upstream overhang Bo [m]", "Of the outlet keys"),
            Value("down", "downstream overhang Bi [m]", "Of the inlet keys"),
            _count("units", "units", "Each an inlet key, two walls and two halves of outlet keys"),
            Value("ratio", "inlet to outlet width Wi / Wo"),
            Value("wall", "thickness Ts [m]", "Of walls and floors"),
            Value(
                "parapet", "parapet R [m]", "Upright top of the crest, part of its height; 0: none"
            ),
        ),
        "area",
        True,
    ),
    Shape(
        "fishpass",
        "Fish pass, vertical slot",
        "A sloping channel along x with pools between baffles of a long and a short wall "
        "(design T1 of Puertas et al. 2004, in proportion to the slot)",
        (
            Value("x", "x of the upper end [m]"),
            Value("y", "y of its axis [m]"),
            Value("z1", "level of the foot [m]"),
            Value("upper", "floor at the upper end [m]"),
            _count("pools", "pools", "Half a pool is added above the first and below the last"),
            Value("long", "length of a pool [m]"),
            Value("wide", "width of a pool [m]"),
            Value("slot", "slot [m]", "Its clear width; the baffles are in proportion to it"),
            Value("drop", "drop from pool to pool [m]"),
            Value("high", "height of the walls [m]", "Above the floor"),
            Value("wall", "thickness of the side walls [m]"),
            Value("baffle", "thickness of the baffles [m]"),
        ),
        "area",
        True,
    ),
    Shape(
        "broadcrest",
        "Broad-crested weir or sill",
        "A level crest across the flow with a ramp or an upright face on both sides",
        (
            Value("x", "x where the crest begins [m]"),
            *_ACROSS,
            Value("z1", "level of the foot [m]"),
            Value("crest", "level of the crest [m]"),
            Value("long", "length of the crest [m]", "Along the flow"),
            Value("before", "ramp up, 1 up on [m]", "0: an upright face"),
            Value("behind", "ramp down, 1 down on [m]", "0: an upright face"),
            Value("round", "rounded upstream edge, radius [m]", "0: a sharp edge"),
        ),
        "area",
        True,
    ),
    Shape(
        "rubble",
        "Rubble mound breakwater",
        "A mound along y, the sea on the x start side: crest, slopes, a berm, a toe, and round "
        "heads at its ends. For NHFLOW it can be porous (read by B 230)",
        (
            Value("x", "x of the crest's middle [m]"),
            *_ACROSS,
            Value("z1", "level of the foot [m]"),
            Value("crest", "level of the crest [m]"),
            Value("wide", "width of the crest [m]"),
            Value("sea", "seaward slope, 1 up on [m]"),
            Value("lee", "leeward slope, 1 up on [m]"),
            Value("berm", "width of a seaward berm [m]", "0: none"),
            Value("berm_z", "level of the berm [m]"),
            Value("toe", "width of the seaward toe [m]", "0: none"),
            Value("toe_z", "level of the toe's top [m]"),
            _choice(
                "heads",
                "round heads",
                ("none", "None"),
                ("start", "At y start"),
                ("end", "At y end"),
                ("both", "At both ends"),
                tip="Beyond the end of the crest, with the seaward side all round",
            ),
        ),
        "area",
        True,
    ),
    Shape(
        "semisub",
        "Semi-submersible",
        "Columns on pontoons, for a floating turbine; build it as floating.stl. In proportion "
        "it begins as the UMaine VolturnUS-S",
        (
            Value("x", "x of its centre [m]"),
            Value("y", "y of its centre [m]"),
            Value("water", "level of the waterline [m]"),
            Value("draught", "draught [m]"),
            Value("freeboard", "freeboard [m]", "From the waterline to the columns' top"),
            _count("columns", "outer columns", "3 or more"),
            Value("radius", "from the centre to a column [m]"),
            Value("first", "first column at [°]", "From +x anticlockwise; 180: against the waves"),
            Value("d", "diameter of the outer columns [m]"),
            Value("dc", "diameter of the centre column [m]", "0: none"),
            _choice(
                "layout",
                "pontoons",
                ("star", "From the centre out"),
                ("ring", "From column to column"),
                ("both", "Both"),
                ("none", "None"),
            ),
            Value("wide", "width of the pontoons [m]"),
            Value("high", "height of the pontoons [m]"),
            Value("plate", "heave plates: diameter [m]", "Under the outer columns; 0: none"),
            Value("plate_high", "heave plates: height [m]"),
            Value("brace", "braces: diameter [m]", "Level, near the columns' top; 0: none"),
        ),
        "area",
        True,
    ),
    Shape(
        "jacket",
        "Jacket",
        "Leaning legs with X-braces between them",
        (
            Value("x", "x of its axis [m]"),
            Value("y", "y of its axis [m]"),
            Value("z1", "level of the legs' foot [m]"),
            Value("z2", "level of the legs' top [m]"),
            _count("legs", "legs", "3 or more"),
            Value("side1", "leg to leg at the foot [m]", "Between the axes of two neighbours"),
            Value("side2", "leg to leg at the top [m]"),
            Value("first", "first leg at [°]", "From +x anticlockwise"),
            Value("d", "diameter of the legs [m]"),
            _count("bays", "bays", "X-braces above each other on every side"),
            Value("low", "braces from level [m]"),
            Value("up", "braces to level [m]"),
            Value("brace", "diameter of the braces [m]"),
            _choice(
                "level",
                "level braces",
                ("none", "None"),
                ("ends", "Lowest and highest"),
                ("all", "At every bay"),
            ),
        ),
        "area",
        True,
    ),
    Shape(
        "tetrapods",
        "Tetrapods",
        "One or a regular pattern on a slope that rises along x, each on three legs, every "
        "other row turned and set between the ones below. Units packed at random: DEM",
        (
            Value("x", "x of the lowest row [m]"),
            Value("y", "y of the pattern's middle [m]"),
            Value("z", "level of the slope there [m]"),
            Value("size", "height H of a unit [m]", "Its volume is 0.28 H³"),
            _count("rows", "rows up the slope"),
            _count("units", "units in a row"),
            Value("apart", "from unit to unit [m]", "Along a row"),
            Value("up", "from row to row [m]", "Along the slope"),
            Value("slope", "slope, 1 up on [m]", "0: a level bed"),
        ),
        "area",
        True,
    ),
)
BY_WORD = {s.word: s for s in (*SHAPES, *TEMPLATES)}
