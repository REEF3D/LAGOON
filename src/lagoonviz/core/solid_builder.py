# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Solids built from parts: shapes added to, cut out of and cut with each other, one
closed surface in the end, written as the STL files DIVEMesh and REEF3D read.

DIVEMesh and REEF3D tell the inside of an STL by counting how often a ray meets its
surface. Parts that overlap in one file are counted twice there, so the overlap is
water. Here the parts are joined first (Manifold, Apache licence), and the file holds
the outside of the whole only.

The parts are kept beside the STL files in ``solids.json``, so a solid can be changed
later; it belongs to the case and is read again with it. A case can have several::

    solid.stl                          DIVEMesh (S 1), or NHFLOW (A 590, B 230)
    floating.stl, floating-1.stl ...   the hulls of the floating bodies (X 180)

A part has a shape with its values, an operation (*add*, *subtract*, *intersect*, done
in the order of the list), a turn about its middle (degrees about x, then y, then z), a
move, and copies in a row. Some shapes are whole structures with their own numbers
(``core.solid_templates``): an ogee weir, a lock chamber, a hull. Lengths are metres,
coordinates those of the case::

    pier = Part("outline", {"points": [[2, 0], [5, 0], [5, 1], [2, 1]], "z1": 0, "z2": 4})
    hole = Part("pipe", {"x1": 0, "y1": 0.5, "z1": 1, "x2": 8, "y2": 0.5, "z2": 1,
                         "r1": 0.2, "r2": 0.2}, operation="subtract")
    built = Recipe([pier, hole]).build()
    built.volume, built.corners      # m3, (n, 3, 3)

NumPy and SciPy, no Qt; Manifold is loaded when something is built.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from lagoonviz.core import solid_templates

#: the parts of a case's solids, in the case folder
FILE = "solids.json"
FORMAT = 1
SOLID, FLOATING = "solid.stl", "floating.stl"
#: the first line of an STL written here: what tells it from one made elsewhere
HEADER = "solid LAGOON"
OPERATIONS = ("add", "subtract", "intersect")
#: what reads solid.stl: the command, its file, the modules (empty: every one), in words
READERS = {
    "S 1": ("control.txt", (), "DIVEMesh, for every module"),
    "A 590": ("ctrl.txt", ("NHFLOW",), "NHFLOW, direct forcing"),
    "B 230": ("ctrl.txt", ("NHFLOW",), "NHFLOW, porous"),
}
#: what reads a floating body's hull
HULL_READER = "X 180"
#: commands that scale, move or turn the STL once more, by what reads it: a solid built
#: here is in the case's coordinates, they are taken out
PLACING = {
    "S 1": ("S 4", "S 7", "S 8"),
    "A 590": ("A 591", "A 592", "A 593"),
    "B 230": ("A 591", "A 592", "A 593"),
    "X 180": ("X 181", "X 182", "X 183"),
}
#: segments of a full circle
SEGMENTS = 96
#: copies of a part at most, and triangles of a solid
MOST_COPIES, MOST_TRIANGLES = 1000, 2_000_000


class BuildError(ValueError):
    """A solid that cannot be built; ``part``: the index of the part it is about."""

    def __init__(self, text: str, part: int | None = None):
        super().__init__(text)
        self.part = part


# ======================================================================== shapes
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
            _choice(
                "nose", "nose", ("round", "Round"), ("pointed", "Pointed"), ("square", "Square")
            ),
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
)
BY_WORD = {s.word: s for s in (*SHAPES, *TEMPLATES)}


def _point_list(value) -> list[tuple[float, float]]:
    points = np.asarray(value, float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points are pairs of numbers")
    return [(float(a), float(b)) for a, b in points]


def points_text(points) -> str:
    """Points as the form shows them: "0 0, 1 0, 1 2"."""
    return ", ".join(f"{a:.10g} {b:.10g}" for a, b in points)


def parse_points(text: str) -> list[tuple[float, float]]:
    """Points from what is typed: pairs, separated by commas, semicolons or lines."""
    pairs = [p.split() for p in re.split(r"[,;\n]", text) if p.strip()]
    if not pairs or any(len(p) != 2 for p in pairs):
        raise ValueError("points are pairs of numbers with a comma between them: 0 0, 1 0, 1 2")
    points = [(float(a), float(b)) for a, b in pairs]
    if not np.isfinite(points).all():
        raise ValueError("points must be finite numbers")
    return points


# ======================================================================== parts
@dataclass(frozen=True)
class Part:
    """One part of a solid (see the module docstring)."""

    shape: str
    values: dict
    operation: str = "add"
    name: str = ""
    turn: tuple[float, float, float] = (0.0, 0.0, 0.0)
    move: tuple[float, float, float] = (0.0, 0.0, 0.0)
    #: how many there are, and from one to the next
    copies: int = 1
    step: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self):
        shape = BY_WORD.get(self.shape)
        if shape is None:
            raise ValueError(f"{self.shape!r} is not a shape ({', '.join(BY_WORD)})")
        if self.operation not in OPERATIONS:
            raise ValueError(f"{self.operation!r} is not one of {', '.join(OPERATIONS)}")
        values = dict(self.values)
        if self.shape == "stl":
            values.setdefault("scale", 1.0)
        missing = [k for k in shape.keys if k not in values]
        unknown = [k for k in values if k not in shape.keys]
        if missing or unknown:
            what = f"needs {', '.join(missing)}" if missing else f"has no {', '.join(unknown)}"
            raise ValueError(f"{shape.title}: it {what}")
        for value in shape.values:
            given = values[value.key]
            if value.kind == "points":
                values[value.key] = _point_list(given)
            elif value.kind == "file":
                values[value.key] = str(given)
            elif value.kind == "count":
                if int(given) != given or not 0 <= given <= MOST_COPIES:
                    raise ValueError(f"{value.name}: a whole number from 0 to {MOST_COPIES}")
                values[value.key] = int(given)
            elif value.kind == "choice":
                words = [word for word, _name in value.choices]
                if given not in words:
                    raise ValueError(f"{value.name}: {given!r} is not one of {', '.join(words)}")
            else:
                values[value.key] = float(given)
        put = object.__setattr__
        put(self, "values", values)
        for name in ("turn", "move", "step"):
            triple = tuple(float(v) for v in getattr(self, name))
            if len(triple) != 3:
                raise ValueError(f"{name}: three numbers")
            put(self, name, triple)
        if int(self.copies) != self.copies or not 1 <= self.copies <= MOST_COPIES:
            raise ValueError(f"copies: a whole number from 1 to {MOST_COPIES}")
        put(self, "copies", int(self.copies))
        numbers = [*self.turn, *self.move, *self.step]
        for v in values.values():
            if isinstance(v, float):
                numbers.append(v)
            elif isinstance(v, list):
                numbers.extend(c for p in v for c in p)
        if not np.isfinite(numbers).all():
            raise ValueError(f"{shape.title}: its values must be finite numbers")

    @property
    def title(self) -> str:
        return self.name or BY_WORD[self.shape].title

    def describe(self) -> str:
        """Where it is, in a line."""
        v = self.values
        g = "{:g}".format
        if self.shape in ("box", "wedge_x", "wedge_y"):
            text = (
                f"x {g(v['x1'])} – {g(v['x2'])}, y {g(v['y1'])} – {g(v['y2'])}, "
                f"z {g(v['z1'])} – {g(v['z2'])} m"
            )
        elif self.shape == "cylinder":
            text = f"at ({g(v['x'])}, {g(v['y'])}), r {g(v['r'])}, z {g(v['z1'])} – {g(v['z2'])} m"
        elif self.shape == "cone":
            text = (
                f"at ({g(v['x'])}, {g(v['y'])}), r {g(v['r1'])} – {g(v['r2'])}, "
                f"z {g(v['z1'])} – {g(v['z2'])} m"
            )
        elif self.shape == "pipe":
            text = (
                f"({g(v['x1'])}, {g(v['y1'])}, {g(v['z1'])}) – "
                f"({g(v['x2'])}, {g(v['y2'])}, {g(v['z2'])}), r {g(v['r1'])} m"
            )
        elif self.shape == "sphere":
            text = f"at ({g(v['x'])}, {g(v['y'])}, {g(v['z'])}), r {g(v['r'])} m"
        elif self.shape == "outline":
            text = f"{len(v['points'])} corners, z {g(v['z1'])} – {g(v['z2'])} m"
        elif self.shape == "profile":
            text = f"{len(v['profile'])} corners along {len(v['line'])} points"
        elif BY_WORD[self.shape].template:
            text = solid_templates.describe(self.shape, v)
        else:
            text = v["file"]
        if self.copies > 1:
            text += f"; {self.copies} times"
        return text

    def to_dict(self) -> dict:
        """As solids.json has it: without what is as usual."""
        data = {"shape": self.shape, "operation": self.operation}
        if self.name:
            data["name"] = self.name
        data["values"] = {
            k: [list(p) for p in v] if isinstance(v, list) else v for k, v in self.values.items()
        }
        for key in ("turn", "move"):
            if any(getattr(self, key)):
                data[key] = list(getattr(self, key))
        if self.copies > 1:
            data["copies"], data["step"] = self.copies, list(self.step)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> Part:
        known = ("shape", "values", "operation", "name", "turn", "move", "copies", "step")
        unknown = [k for k in data if k not in known]
        if unknown:
            raise ValueError(f"a part has no {', '.join(unknown)}")
        return cls(**data)

    def pieces(self) -> list[Part]:
        """The parts a template is put together from, moved as it is (not turned, not
        copied); a shape that is none: ValueError."""
        if not solid_templates.can_be_taken_apart(self.shape):
            raise ValueError(f"{BY_WORD[self.shape].title}: it is one piece")
        return [
            Part(p.shape, p.values, p.operation, p.name, move=self.move, **p.options)
            for p in solid_templates.pieces(self.shape, self.values)
        ]

    def changed(self, **changes) -> Part:
        """The part with other values: ``values`` only those that change."""
        if "values" in changes:
            changes["values"] = {**self.values, **changes["values"]}
        return replace(self, **changes)


def default_part(word: str, domain, two_d: bool = False, area=None, water=None) -> Part:
    """A part of usual size over ``area`` (x0, x1, y0, y1; default: the middle of the
    domain, across all of a 2D one), from the domain's floor to its top (a sphere and a
    lying pipe in the middle of that). A template takes its levels from the still
    ``water`` (default: halfway up)."""
    from lagoonviz.core.structures import default_area

    if word in BY_WORD and BY_WORD[word].template:
        whole = [*domain[:4], *(domain[4:6] if len(domain) > 5 else (0.0, 1.0))]
        level = -math.inf if water is None else float(water)
        return Part(word, solid_templates.defaults(word, whole, level, two_d, area))

    x0, x1, y0, y1 = (float(v) for v in (area if area is not None else default_area(domain, two_d)))
    zb, zt = (float(domain[4]), float(domain[5])) if len(domain) > 5 else (0.0, 1.0)
    if zt <= zb:
        zt = zb + 1.0
    xc, yc, zc = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (zb + zt)
    r = 0.5 * min(x1 - x0, y1 - y0)
    box = {"x1": x0, "x2": x1, "y1": y0, "y2": y1, "z1": zb, "z2": zt}
    upright = {"x": xc, "y": yc, "z1": zb, "z2": zt}
    if word == "pipe":
        r = min(r, 0.25 * (zt - zb))
    values = {
        "box": box,
        "wedge_x": box,
        "wedge_y": box,
        "cylinder": {**upright, "r": r},
        "cone": {**upright, "r1": r, "r2": 0.5 * r},
        "pipe": {
            **{"x1": x0, "y1": yc, "z1": zc, "x2": x1, "y2": yc, "z2": zc},
            **{"r1": r, "r2": r},
        },
        "sphere": {"x": xc, "y": yc, "z": zc, "r": min(r, 0.5 * (zt - zb))},
        "outline": {"points": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "z1": zb, "z2": zt},
        "profile": {
            "profile": default_profile(x1 - x0, zb, zt),
            "line": [[xc, y0], [xc, y1]],
        },
    }.get(word)
    if values is None:
        raise ValueError(f"{word!r} needs its values")

    def tidy(v):
        return [[round(c, 6) for c in p] for p in v] if isinstance(v, list) else round(v, 6)

    return Part(word, {k: tidy(v) for k, v in values.items()})


def default_profile(width: float, low: float, high: float) -> list[list[float]]:
    """A trapezoid: a dike's or a breakwater's cross-section."""
    half = 0.5 * width
    return [[-half, low], [half, low], [0.3 * half, high], [-0.3 * half, high]]


# ======================================================================== building
def _manifold():
    try:
        import manifold3d
    except ImportError as error:
        raise BuildError(
            "building solids needs the package manifold3d: install LAGOON again "
            "(setup_lagoon.command), or pip install manifold3d"
        ) from error
    return manifold3d


def _checked(solid, what: str):
    m3 = _manifold()
    if solid.status() != m3.Error.NoError:
        raise ValueError(f"{what} makes no closed solid")
    if solid.is_empty() or solid.volume() <= 0.0:
        raise ValueError(f"{what} has no volume")
    return solid


def _made(vertices, triangles):
    m3 = _manifold()
    mesh = m3.Mesh64(
        vert_properties=np.ascontiguousarray(vertices, np.float64),
        tri_verts=np.ascontiguousarray(triangles, np.uint64),
    )
    return m3.Manifold(mesh)


def _between(low, high, what: str) -> tuple[float, float]:
    if high <= low:
        raise ValueError(f"{what}: the end must be larger than the start")
    return low, high


def _ring(points, what: str) -> np.ndarray:
    """The corners of an area, anticlockwise, checked: three or more, no crossing."""
    ring = np.asarray(points, float)
    keep = np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1) > 0
    ring = ring[keep]
    if len(ring) < 3:
        raise ValueError(f"{what} needs three corners or more")
    origin = ring[0]
    p = ring - origin  # (large map coordinates: the products keep their digits)
    q = np.roll(p, -1, axis=0)
    area = 0.5 * float((p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum())
    if abs(area) <= 1e-12 * float(np.ptp(ring, axis=0).max()) ** 2:
        raise ValueError(f"{what} has no area")
    if _crosses(p):
        raise ValueError(f"{what} crosses itself")
    return ring if area > 0 else ring[::-1]


def _crosses(ring: np.ndarray) -> bool:
    """Whether two sides of a closed ring that are not neighbours meet."""
    n = len(ring)
    a, b = ring, np.roll(ring, -1, axis=0)

    def side(p, q, r):
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (
            r[..., 0] - p[..., 0]
        )

    for i in range(n - 2):
        last = n - 1 if i == 0 else n
        j = np.arange(i + 2, last)
        if not len(j):
            continue
        d1, d2 = side(a[i], b[i], a[j]), side(a[i], b[i], b[j])
        d3, d4 = side(a[j], b[j], a[i]), side(a[j], b[j], b[i])
        if ((d1 * d2 <= 0) & (d3 * d4 <= 0) & (np.abs(d1) + np.abs(d2) > 0)).any():
            return True
    return False


def _prism(ring: np.ndarray, start: np.ndarray, end: np.ndarray):
    """The solid between two copies of a ring (each (n, 3)), the ring's plane cut into
    triangles by its own corners (n, 2), anticlockwise seen from the end."""
    m3 = _manifold()
    n = len(ring)
    caps = np.asarray(m3.triangulate([ring - ring[0]]), np.int64)
    i, j = np.arange(n), (np.arange(n) + 1) % n
    sides = np.concatenate([np.c_[i, j, j + n], np.c_[i, j + n, i + n]])
    return _made(np.concatenate([start, end]), np.concatenate([caps[:, ::-1], caps + n, sides]))


def _round_bar(a, b, r1: float, r2: float, segments: int, what: str):
    a, b = np.asarray(a, float), np.asarray(b, float)
    axis = b - a
    length = float(np.linalg.norm(axis))
    if length <= 0:
        raise ValueError(f"{what}: its two ends are the same point")
    if r1 < 0 or r2 < 0 or max(r1, r2) <= 0:
        raise ValueError(f"{what}: the radius must be larger than 0")
    axis /= length
    e1 = np.cross(axis, [0.0, 1.0, 0.0] if abs(axis[1]) < 0.9 else [0.0, 0.0, 1.0])
    if abs(axis[2]) > 1 - 1e-12:  # upright: a corner on the x axis
        e1 = np.array([1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    t = 2.0 * math.pi * np.arange(segments) / segments
    circle = np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2
    i, j = np.arange(segments), (np.arange(segments) + 1) % segments
    if r1 > 0 and r2 > 0:
        flat = np.c_[np.cos(t), np.sin(t)]
        return _prism(flat, a + r1 * circle, b + r2 * circle)
    foot, tip, r = (a, b, r1) if r1 > 0 else (b, a, r2)  # a cone with a point
    vertices = np.concatenate([foot + r * circle, [foot], [tip]])
    k, m = np.full(segments, segments), np.full(segments, segments + 1)
    triangles = np.concatenate([np.c_[j, i, k], np.c_[i, j, m]])
    return _made(vertices, triangles if r1 > 0 else triangles[:, ::-1])


def _swept(profile, line):
    """A profile (across, height) pulled along a line in plan, mitred at its corners: a
    prism for each piece of the line, joined. A closed line (its last point the first)
    makes a ring."""
    m3 = _manifold()
    ring = _ring(profile, "the profile")
    path = np.asarray(line, float)
    keep = np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 0]
    path = path[keep]
    if len(path) < 2:
        raise ValueError("the line needs two points or more")
    closed = len(path) > 3 and np.allclose(path[0], path[-1], rtol=0, atol=1e-9)
    way = np.diff(path, axis=0)
    length = np.linalg.norm(way, axis=1)
    way /= length[:, None]
    right = np.c_[way[:, 1], -way[:, 0]]

    def mitre(before, after):
        both = right[before] + right[after]
        size = float(both @ both)
        if size < 0.05:  # sharper than about 13 degrees
            raise ValueError("the line turns back on itself")
        return 2.0 * both / size

    count = len(way)
    joints = [right[0], *(mitre(i, i + 1) for i in range(count - 1)), right[-1]]
    if closed:
        joints[0] = joints[-1] = mitre(count - 1, 0)
    across, height = ring[:, 0], ring[:, 1]
    pieces = []
    for i in range(count):
        plan = [path[i + k] + across[:, None] * joints[i + k] for k in (0, 1)]
        if (((plan[1] - plan[0]) @ way[i]) <= 1e-9 * length[i]).any():
            raise ValueError(
                f"the line bends too tightly for the width of the profile (at its point {i + 1})"
            )
        ends = [np.c_[p, height] for p in plan]
        # (across to the right, up): anticlockwise seen from the start, looking back
        pieces.append(_prism(ring[::-1], ends[0][::-1], ends[1][::-1]))
        _checked(pieces[-1], "the profile along the line")
    return pieces[0] if len(pieces) == 1 else m3.Manifold.batch_boolean(pieces, m3.OpType.Add)


def _shape(part: Part, folder: Path | None, segments: int):
    m3 = _manifold()
    v, title = part.values, BY_WORD[part.shape].title
    if part.shape == "box":
        for a in "xyz":
            _between(v[a + "1"], v[a + "2"], f"{title}, {a}")
        low = [v[a + "1"] for a in "xyz"]
        size = [v[a + "2"] - v[a + "1"] for a in "xyz"]
        return m3.Manifold.cube(size).translate(low)
    if part.shape in ("cylinder", "cone"):
        _between(v["z1"], v["z2"], f"{title}, z")
        r1, r2 = (v["r"], v["r"]) if part.shape == "cylinder" else (v["r1"], v["r2"])
        return _round_bar(
            (v["x"], v["y"], v["z1"]), (v["x"], v["y"], v["z2"]), r1, r2, segments, title
        )
    if part.shape == "pipe":
        a, b = ((v["x" + n], v["y" + n], v["z" + n]) for n in "12")
        return _round_bar(a, b, v["r1"], v["r2"], segments, title)
    if part.shape == "sphere":
        if v["r"] <= 0:
            raise ValueError(f"{title}: the radius must be larger than 0")
        return m3.Manifold.sphere(v["r"], segments).translate((v["x"], v["y"], v["z"]))
    if part.shape in ("wedge_x", "wedge_y"):
        for a in "xy":
            _between(v[a + "1"], v[a + "2"], f"{title}, {a}")
        z1, z2 = v["z1"], v["z2"]
        if z1 == z2:
            raise ValueError(f"{title}: its two heights are the same")
        along, over = ("x", "y") if part.shape == "wedge_x" else ("y", "x")
        s1, s2 = v[along + "1"], v[along + "2"]
        ring = _ring(
            [(s1, min(z1, z2)), (s2, min(z1, z2)), (s2, z2) if z2 > z1 else (s1, z1)], title
        )

        def put(t):
            c = np.full(len(ring), t)
            order = (ring[:, 0], c) if along == "x" else (c, ring[:, 0])
            return np.c_[order[0], order[1], ring[:, 1]]

        solid = _prism(ring, put(v[over + "1"]), put(v[over + "2"]))
        return solid if solid.volume() > 0 else _prism(ring, put(v[over + "2"]), put(v[over + "1"]))
    if part.shape == "outline":
        _between(v["z1"], v["z2"], f"{title}, z")
        ring = _ring(v["points"], "the outline")
        flat = np.ones(len(ring))
        return _prism(ring, np.c_[ring, v["z1"] * flat], np.c_[ring, v["z2"] * flat])
    if part.shape == "profile":
        return _swept(v["profile"], v["line"])
    if part.shape == "hull":
        return _made(*solid_templates.hull_surface(v))
    if BY_WORD[part.shape].template:
        return _together(replace(part, move=(0.0, 0.0, 0.0)).pieces(), segments)
    if v["scale"] <= 0:
        raise ValueError(f"{title}: the scale must be larger than 0")
    if folder is None:
        raise ValueError(f"{v['file']}: the case folder is needed to read it")
    return _imported(Path(folder) / v["file"], v["scale"])


def _together(pieces: list[Part], segments: int):
    """The pieces of a template joined."""
    whole = None
    for piece in pieces:
        solid = part_solid(piece, None, segments)
        if whole is None:
            whole = solid
        else:
            whole = whole + solid if piece.operation == "add" else whole - solid
    return whole


#: STL parts read before, by path, time and size (the same file for every change)
_read: dict[tuple, object] = {}


def _imported(path: Path, scale: float):
    from lagoonviz.core.data.divemesh import read_stl

    try:
        stat = path.stat()
    except OSError:
        raise ValueError(f"{path.name}: not in the case folder") from None
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if key not in _read:
        while len(_read) > 8:
            _read.pop(next(iter(_read)))
        _read[key] = joined(read_stl(path), path.name)
    solid = _read[key]
    return solid.scale((scale,) * 3) if scale != 1.0 else solid


def part_solid(part: Part, folder=None, segments: int = SEGMENTS):
    """A part as a Manifold: its shape turned, moved, copied."""
    m3 = _manifold()
    what = part.title
    solid = _checked(_shape(part, folder, segments), what)
    if any(part.turn):
        box = np.asarray(solid.bounding_box(), float)
        middle = 0.5 * (box[:3] + box[3:])
        solid = solid.translate(-middle).rotate(part.turn).translate(middle)
    if any(part.move):
        solid = solid.translate(part.move)
    if part.copies > 1:
        if not any(part.step):
            raise ValueError(f"{what}: its copies need a step from one to the next")
        if solid.num_tri() * part.copies > MOST_TRIANGLES:
            raise ValueError(f"{what}: too many copies of so fine a surface")
        step = np.asarray(part.step)
        solid = m3.Manifold.batch_boolean(
            [solid.translate(n * step) for n in range(part.copies)], m3.OpType.Add
        )
    return solid


def _corners(solid) -> np.ndarray:
    mesh = solid.to_mesh64()
    points = np.asarray(mesh.vert_properties, float)[:, :3]
    return points[np.asarray(mesh.tri_verts, np.int64)]


@dataclass
class Built:
    """A solid that was built: its closed surface, and what it is."""

    corners: np.ndarray
    volume: float
    box: tuple[float, float, float, float, float, float]
    #: how many separate bodies it has
    bodies: int
    #: each part's own surface, turned, moved and copied
    parts: list[np.ndarray]

    def describe(self) -> str:
        x0, y0, z0, x1, y1, z1 = self.box
        text = (
            f"{self.volume:.4g} m³, {x1 - x0:.4g} × {y1 - y0:.4g} × {z1 - z0:.4g} m, "
            f"{len(self.corners):,} triangles, closed"
        )
        return text + (f", {self.bodies} bodies" if self.bodies > 1 else "")


@dataclass
class Recipe:
    """The parts of one solid, in the order they are put together."""

    parts: list[Part] = field(default_factory=list)
    #: what reads it (solid.stl: one of :data:`READERS`; a hull: X 180)
    reader: str = "S 1"
    #: segments of a full circle
    segments: int = SEGMENTS

    def build(self, folder=None) -> Built:
        """The parts joined (:class:`BuildError` names the part that is wrong)."""
        if not self.parts:
            raise BuildError("no parts yet")
        whole, shown = None, []
        for index, part in enumerate(self.parts):
            try:
                solid = part_solid(part, folder, self.segments)
            except BuildError:
                raise
            except (ValueError, OverflowError) as error:
                raise BuildError(str(error), index) from error
            shown.append(_corners(solid))
            if whole is None:
                if part.operation != "add":
                    raise BuildError(
                        f"{part.title}: the first part is added, there is nothing to "
                        f"{'cut it out of' if part.operation == 'subtract' else 'cut it with'}",
                        index,
                    )
                whole = solid
            elif part.operation == "add":
                whole = whole + solid
            elif part.operation == "subtract":
                whole = whole - solid
            else:
                whole = whole ^ solid
            if whole.is_empty() or whole.volume() <= 0:
                raise BuildError(f"{part.title}: nothing of the solid is left after it", index)
            if whole.num_tri() > MOST_TRIANGLES:
                raise BuildError(f"{part.title}: more than {MOST_TRIANGLES:,} triangles", index)
        return Built(
            _corners(whole),
            float(whole.volume()),
            tuple(float(v) for v in whole.bounding_box()),
            len(whole.decompose()),
            shown,
        )


#: solids built before: (folder, what they are made of) -> Built or the error
_built: dict[tuple, Built | BuildError] = {}


def built(recipe: Recipe, folder) -> Built:
    """:meth:`Recipe.build`, kept: drawing, checking and writing a solid build it once."""
    files = []
    for part in recipe.parts:
        if part.shape == "stl":
            try:
                stat = (Path(folder) / part.values["file"]).stat()
                files.append((part.values["file"], stat.st_mtime_ns, stat.st_size))
            except OSError:
                files.append((part.values["file"], 0, 0))
    what = json.dumps([p.to_dict() for p in recipe.parts])
    key = (str(folder) if files else "", what, recipe.segments, tuple(files))
    if key not in _built:
        while len(_built) >= 8:
            _built.pop(next(iter(_built)))
        try:
            _built[key] = recipe.build(folder)
        except BuildError as error:
            _built[key] = error
    found = _built[key]
    if isinstance(found, BuildError):
        raise BuildError(str(found), found.part)
    return found


def is_target(name: str) -> bool:
    """Whether REEF3D or DIVEMesh reads an STL file of this name."""
    return bool(re.fullmatch(r"solid\.stl|floating(-[1-9]\d*)?\.stl", name))


@dataclass
class Solids:
    """The solids of a case: what solids.json holds, by STL file."""

    recipes: dict[str, Recipe] = field(default_factory=dict)

    def __post_init__(self):
        for name, recipe in self.recipes.items():
            if not is_target(name):
                raise ValueError(f"{name!r}: solid.stl, floating.stl or floating-<n>.stl")
            if name != SOLID:
                recipe.reader = HULL_READER
            elif recipe.reader not in READERS:
                raise ValueError(f"{recipe.reader!r} does not read solid.stl")

    def to_dict(self) -> dict:
        out = {}
        for name, recipe in self.recipes.items():
            entry: dict = {} if name != SOLID else {"reader": recipe.reader}
            if recipe.segments != SEGMENTS:
                entry["segments"] = recipe.segments
            entry["parts"] = [p.to_dict() for p in recipe.parts]
            out[name] = entry
        return {"format": FORMAT, "solids": out}

    def text(self) -> str:
        return json.dumps(self.to_dict(), indent=1, ensure_ascii=False) + "\n"

    def copy(self) -> Solids:
        return Solids({n: replace(r, parts=list(r.parts)) for n, r in self.recipes.items()})

    @classmethod
    def from_dict(cls, data: dict) -> Solids:
        if not isinstance(data, dict) or not isinstance(data.get("solids"), dict):
            raise ValueError(f"not a {FILE}")
        if int(data.get("format", 1)) > FORMAT:
            raise ValueError(f"{FILE} is from a newer LAGOON")
        recipes = {}
        for name, entry in data["solids"].items():
            segments = int(entry.get("segments", SEGMENTS))
            if not 8 <= segments <= 720:
                raise ValueError("segments of a circle: 8 to 720")
            recipes[name] = Recipe(
                [Part.from_dict(p) for p in entry.get("parts", ())],
                entry.get("reader", "S 1"),
                segments,
            )
        return cls(recipes)

    @classmethod
    def read(cls, folder: str | Path) -> Solids | None:
        """The solids of a case folder; None: it has none. ValueError: not readable."""
        path = Path(folder) / FILE
        if not path.is_file():
            return None
        try:
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (ValueError, TypeError, AttributeError, KeyError) as error:
            raise ValueError(f"{FILE}: {error}") from error


# ======================================================================== STL
def stl_text(corners: np.ndarray, name: str = "") -> str:
    """Triangles as an ASCII STL, the only one REEF3D reads. The numbers have the digits
    that keep neighbours together in map coordinates."""
    corners = np.asarray(corners, float)
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    size = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.where(size > 0, size, 1.0)
    row = (
        "facet normal %.6g %.6g %.6g\nouter loop\nvertex %.12g %.12g %.12g\n"
        "vertex %.12g %.12g %.12g\nvertex %.12g %.12g %.12g\nendloop\nendfacet\n"
    )
    rows = np.concatenate([normals, corners.reshape(-1, 9)], axis=1) + 0.0  # (no -0)
    head = f"{HEADER} {name}".rstrip()
    return head + "\n" + "".join(row % tuple(r) for r in rows.tolist()) + "end" + head + "\n"


def made_here(path: str | Path) -> bool:
    """Whether an STL file was written by the solid builder."""
    try:
        with open(path, "rb") as file:
            return file.read(len(HEADER)) == HEADER.encode()
    except OSError:
        return False


# ======================================================================== other STLs
def _welded(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A triangle soup as points and triangles: corners within a millionth of the size
    are one, triangles without an area are left out."""
    flat = np.asarray(corners, float).reshape(-1, 3)
    low = flat.min(axis=0)
    size = float(np.ptp(flat, axis=0).max()) or 1.0
    grid = np.round((flat - low) / (1e-6 * size)).astype(np.int64)
    _, first, index = np.unique(grid, axis=0, return_index=True, return_inverse=True)
    triangles = index.reshape(-1, 3)
    a, b, c = triangles.T
    return flat[first], triangles[(a != b) & (b != c) & (c != a)]


def open_edges(triangles: np.ndarray) -> np.ndarray:
    """The edges (m, 2) that an odd number of triangles share: there a ray's count of
    the surfaces goes wrong."""
    edges = np.sort(
        np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    )
    edges, count = np.unique(edges, axis=0, return_counts=True)
    return edges[count % 2 == 1]


def _shells(points: np.ndarray, triangles: np.ndarray) -> list:
    """The connected surfaces of a closed mesh, each turned outwards; ValueError when
    one of them is no closed solid."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(points)
    i = np.concatenate([triangles[:, 0], triangles[:, 1]])
    j = np.concatenate([triangles[:, 1], triangles[:, 2]])
    _, label = connected_components(coo_matrix((np.ones(len(i)), (i, j)), (n, n)), directed=False)
    of = label[triangles[:, 0]]
    order = np.argsort(of, kind="stable")
    cuts = np.flatnonzero(np.diff(of[order])) + 1
    shells = []
    for mine in np.split(triangles[order], cuts):
        used, index = np.unique(mine, return_inverse=True)
        p, t = points[used], index.reshape(-1, 3)
        q = p - p[0]
        volume = np.einsum("ij,ij->i", q[t[:, 0]], np.cross(q[t[:, 1]], q[t[:, 2]])).sum() / 6.0
        if volume < 0:
            t = t[:, ::-1]
        shells.append(_checked(_made(p, t), "its surface"))
    return shells


def joined(corners: np.ndarray, what: str = "the STL"):
    """The solid of a closed STL surface as DIVEMesh and REEF3D would have it without
    overlaps: separate shells joined, a shell within another a hollow."""
    m3 = _manifold()
    if not len(corners):
        raise ValueError(f"{what}: no triangles")
    points, triangles = _welded(corners)
    loose = open_edges(triangles)
    if len(loose):
        x, y, z = points[loose[0]].mean(axis=0)
        raise ValueError(
            f"{what}: its surface is not closed, {len(loose)} open edges, "
            f"the first at ({x:.4g}, {y:.4g}, {z:.4g})"
        )
    try:
        shells = _shells(points, triangles)
    except ValueError as error:
        raise ValueError(f"{what}: {error}") from None
    if len(shells) == 1:
        return shells[0]
    shells.sort(key=lambda s: -s.volume())
    depth = _depths(shells)
    whole = m3.Manifold()
    for level in range(max(depth) + 1):
        same = m3.Manifold.batch_boolean(
            [s for s, d in zip(shells, depth, strict=True) if d == level], m3.OpType.Add
        )
        whole = whole - same if level % 2 else whole + same
    return _checked(whole, what)


def _depths(shells: list) -> list[int]:
    """In how many of the others each shell lies as a whole (largest first)."""
    boxes = [np.asarray(s.bounding_box(), float) for s in shells]
    depth = []
    for i, shell in enumerate(shells):
        inside = 0
        for j in range(i):
            if (boxes[i][:3] < boxes[j][:3]).any() or (boxes[i][3:] > boxes[j][3:]).any():
                continue
            if (shell - shells[j]).volume() <= 1e-9 * shell.volume():
                inside += 1
        depth.append(inside)
    return depth


@dataclass
class StlReport:
    """What is wrong with an STL for DIVEMesh and REEF3D (:func:`examine`)."""

    triangles: int = 0
    #: open edges and where the first is
    open: int = 0
    open_at: tuple[float, float, float] | None = None
    #: volume two parts have in common [m3], and the middle of it
    overlap: float = 0.0
    overlap_at: tuple[float, float, float] | None = None
    #: the thinnest plate found [m] and where (None: not looked for)
    thinnest: float | None = None
    thin_at: tuple[float, float, float] | None = None
    #: the share of the surface that is on plates thinner than what was asked
    thin_share: float = 0.0
    #: not all could be looked at: why
    note: str = ""


#: rays through a solid to find its thin plates; triangles the shells are looked at up to
RAYS, MOST_EXAMINED = 400, 400_000


def examine(corners: np.ndarray, thin: float = 0.0, two_d: bool = False) -> StlReport:
    """Look an STL surface over: edges that are open, parts that overlap, plates thinner
    than ``thin`` (0: not looked for; ``two_d``: the width in y does not count)."""
    corners = np.asarray(corners, float)
    report = StlReport(len(corners))
    if not len(corners):
        return report
    points, triangles = _welded(corners)
    loose = open_edges(triangles)
    if len(loose):
        report.open = len(loose)
        report.open_at = tuple(float(v) for v in points[loose[0]].mean(axis=0))
        return report  # (no inside: the rest cannot be told)
    if len(triangles) > MOST_EXAMINED:
        report.note = "too many triangles to look for overlaps and thin walls"
        return report
    try:
        m3 = _manifold()
        shells = _shells(points, triangles)
    except ValueError as error:
        report.note = str(error)
        return report
    if len(shells) > 1:
        _overlaps(shells, report)
    if thin > 0:
        _thin(m3, shells, corners, (1 - 1e-6) * thin, two_d, report)
    return report


def _overlaps(shells: list, report: StlReport) -> None:
    shells = sorted(shells, key=lambda s: -s.volume())
    boxes = np.array([s.bounding_box() for s in shells], float)
    for i, shell in enumerate(shells):
        near = np.flatnonzero(
            (boxes[:i, :3] < boxes[i, 3:]).all(axis=1) & (boxes[:i, 3:] > boxes[i, :3]).all(axis=1)
        )
        for j in near:
            both = shell ^ shells[j]
            volume = both.volume()
            # nearly nothing: they touch; nearly all of it: a hollow, meant so
            if volume <= 1e-6 * shell.volume() or volume >= (1 - 1e-6) * shell.volume():
                continue
            report.overlap += volume
            if report.overlap_at is None:
                box = np.asarray(both.bounding_box(), float)
                report.overlap_at = tuple(float(v) for v in 0.5 * (box[:3] + box[3:]))


def _thin(m3, shells, corners, thin: float, two_d: bool, report: StlReport) -> None:
    """Rays inwards from the middle of the largest triangles and of others drawn by their
    area; a plate is where the ray leaves through a face back to back with the first (a
    slope of 1:50 is none)."""
    solid = shells[0]
    if len(shells) > 1:
        try:
            solid = joined(corners)
        except ValueError:
            return
    surface = _corners(solid)
    a, b, c = surface[:, 0], surface[:, 1], surface[:, 2]
    normal = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(normal, axis=1)
    good = area > 0
    surface, normal, area = surface[good], normal[good] / (2.0 * area[good, None]), area[good]
    draw = np.random.default_rng(1)
    chosen = draw.choice(len(area), RAYS, p=area / area.sum())
    w = draw.dirichlet((1.0, 1.0, 1.0), RAYS)
    at = np.einsum("ij,ijk->ik", w, surface[chosen])
    reach = float(np.ptp(surface.reshape(-1, 3), axis=0).max()) or 1.0
    skin = 1e-6 * reach
    thinnest, where, count = math.inf, None, 0
    for p, n in zip(at, normal[chosen], strict=True):
        if two_d and abs(n[1]) > 0.9:
            continue
        hits = solid.ray_cast(p - skin * n, p - 2.0 * thin * n)
        for hit in hits:
            if float(np.dot(np.asarray(hit.normal, float), n)) > -0.9998:
                break  # (a corner or a slope, no plate)
            depth = float(np.dot(p - np.asarray(hit.position, float), n))
            if depth < thin:
                count += 1
            if depth < thinnest:
                thinnest, where = depth, p
            break
    if where is not None and thinnest < thin:
        report.thinnest = thinnest
        report.thin_at = tuple(float(v) for v in where)
        report.thin_share = count / RAYS
