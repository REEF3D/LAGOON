# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The input files of REEF3D that list things in blocks: hydraulic structures
(``structures.dat``, A 238), vegetation (``vegetation.dat``, A 239) and the substances
of the transport model, water quality and mud (``transport.dat``, A 245); no Qt.

A block goes from its keyword and name to ``end``, a statement per line::

    weir dam
        line 400 0 400 250
        crest 12.5
        breach 400 120
        level 13.1
    end

``KINDS`` says which statements each block may have, with the names, units and usual
values of their numbers: the set-up's forms are made from it. :class:`BlockFile` reads
and writes a file; comments, blank lines and statements it does not know stay as they
are, so a file written by hand is not changed where it is not edited::

    file = BlockFile.parse(text, "structures.dat")
    weir = file.add("weir", "dam", line=[400, 0, 400, 250], crest=[12.5])
    weir.set("crest", ["12.8"])
    file.problems()            # [(block or None, "error", "gate g1: no opening")]
    file.text()

The formats are described in REEF3D's headers sflow_structures.h, vegetation_map.h and
sflow_transport.h.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

STRUCTURES, VEGETATION, TRANSPORT = "structures.dat", "vegetation.dat", "transport.dat"
#: per file: the command of ctrl.txt that switches it on, and the solvers that read it
SWITCHES = {STRUCTURES: "A 238", VEGETATION: "A 239", TRANSPORT: "A 245"}
SOLVERS = {STRUCTURES: ("SFLOW",), VEGETATION: ("SFLOW", "NHFLOW"), TRANSPORT: ("SFLOW",)}
#: the block of the statements outside the blocks (transport.dat's diffusion, weather ...)
GENERAL = "general"


@dataclass(frozen=True)
class Value:
    """One value of a statement: its name, unit and usual value (text; "": none)."""

    name: str
    unit: str = ""
    usual: str = ""
    #: "number", "series" (a number or a file with lines "t value"), "file" or "name"
    kind: str = "number"
    optional: bool = False

    @property
    def label(self) -> str:
        return f"{self.name} [{self.unit}]" if self.unit else self.name


@dataclass(frozen=True)
class Statement:
    """A line a block may have: its keyword, a title, its values."""

    word: str
    title: str
    values: tuple[Value, ...] = ()
    tip: str = ""
    #: may be given more than once
    repeat: bool = False
    #: added with a new block
    first: bool = False
    #: any number of points or values more than ``values`` ("line", "polygon", "crest")
    more: bool = False

    @property
    def flag(self) -> bool:
        return not self.values


@dataclass(frozen=True)
class Kind:
    """A block: its keyword, title and statements; how it lies in the plan: "line"
    (across the flow), "ends" (from, to), "area" (box, polygon) or ""."""

    word: str
    title: str
    file: str
    statements: tuple[Statement, ...]
    shape: str = ""
    named: bool = True
    #: groups of statements of which one is needed: (("circular", "box"), ...)
    needs: tuple[tuple[str, ...], ...] = ()
    #: at most one in a file
    single: bool = False
    tip: str = ""

    def statement(self, word: str) -> Statement | None:
        return next((s for s in self.statements if s.word == word), None)


def _v(name, unit="", usual="", kind="number", optional=False):
    return Value(name, unit, str(usual), kind, optional)


def _s(word, title, *values, tip="", repeat=False, first=False, more=False):
    return Statement(word, title, tuple(values), tip, repeat, first, more)


_LINE = _s(
    "line",
    "Line across the flow",
    _v("x1", "m"),
    _v("y1", "m"),
    _v("x2", "m"),
    _v("y2", "m"),
    first=True,
    more=True,
    tip="Two points or more; Draw traces it in the 2D view",
)
_FROM = _s("from", "Inlet", _v("x", "m"), _v("y", "m"), _v("invert z", "m"), first=True)
_TO = _s("to", "Outlet", _v("x", "m"), _v("y", "m"), _v("invert z", "m"), first=True)

_STRUCTURES = (
    Kind(
        "weir",
        "Weir, dam or embankment",
        STRUCTURES,
        (
            _LINE,
            _s(
                "crest",
                "Crest level",
                _v("z", "m"),
                first=True,
                more=True,
                tip="One level, or one per point of the line",
            ),
            _s("coef", "Discharge coefficient", _v("c", "", 1), tip="1: broad crest, 1.705 h^1.5"),
            _s(
                "breach",
                "Breach at",
                _v("x", "m"),
                _v("y", "m"),
                tip="The crest fails around the point of the line next to this one",
            ),
            _s("start", "Breach starts at time", _v("t", "s")),
            _s(
                "level",
                "Breach starts at water level",
                _v("z", "m"),
                tip="When the water at the breach is higher than this",
            ),
            _s("bottom", "Lowest level of the breach", _v("z", "m")),
            _s(
                "prescribed",
                "Breach grows to",
                _v("width B", "m"),
                _v("in T", "s"),
                tip="Width and bottom reached in this time",
            ),
            _s(
                "erosion",
                "Breach erodes",
                _v("width B0", "m", 10),
                _v("bottom reached in T0", "s", 600),
                _v("critical velocity", "m/s", 0.2),
                tip="Then widening after Verheij and van der Knaap (2003): sand 0.2, clay 0.5 to 1",
            ),
        ),
        "line",
        needs=(("line",), ("crest",)),
        tip="Water flows over the crest; the crest may fail (breach)",
    ),
    Kind(
        "gate",
        "Gate",
        STRUCTURES,
        (
            _LINE,
            _s("sill", "Sill level", _v("z", "m"), first=True),
            _s(
                "opening",
                "Opening",
                _v("a", "m", 1, "series"),
                first=True,
                tip="A number, or a file with lines: time opening",
            ),
            _s("width", "Clear width", _v("b", "m"), tip="Without it the length of the line"),
            _s("top", "Top of the leaf", _v("z", "m"), tip="Water flows over it above this level"),
            _s("contraction", "Contraction coefficient", _v("c", "", 0.61)),
            _s("coef", "Coefficient of the weir law", _v("c", "", 1)),
            _s(
                "control",
                "Controlled by a water level",
                _v("x", "m"),
                _v("y", "m"),
                _v("z low", "m"),
                _v("z high", "m"),
                _v("rate", "m/s", 0.001),
                _v("smallest opening", "m", 0),
                _v("largest opening", "m"),
                tip="The gate opens while the water at (x, y) is above z high, closes below z low",
            ),
        ),
        "line",
        needs=(("line",), ("sill",), ("opening",)),
    ),
    Kind(
        "bridge",
        "Bridge",
        STRUCTURES,
        (
            _LINE,
            _s("deck", "Deck", _v("low chord z", "m"), _v("top z", "m"), first=True),
            _s("piers", "Share of the width taken by piers", _v("a", "", 0.05), first=True),
            _s(
                "loss",
                "Pier loss",
                _v("K", "velocity heads"),
                tip="Without it Yarnell (1934), round piers",
            ),
            _s("coef", "Coefficient of the weir law", _v("c", "", 1)),
        ),
        "line",
        needs=(("line",), ("deck",)),
    ),
    Kind(
        "culvert",
        "Culvert",
        STRUCTURES,
        (
            _FROM,
            _TO,
            _s("circular", "Pipe", _v("diameter D", "m", 1), first=True),
            _s("box", "Box", _v("width B", "m", 2), _v("height D", "m", 1)),
            _s("barrels", "Barrels", _v("n", "", 1)),
            _s("length", "Length", _v("L", "m"), tip="Without it the distance of the ends"),
            _s("manning", "Manning n", _v("n", "", 0.013)),
            _s("entrance", "Entrance loss", _v("k", "", 0.5)),
            _s("flap", "Flap gate", tip="No flow back"),
        ),
        "ends",
        needs=(("from",), ("to",), ("circular", "box")),
    ),
    Kind(
        "pump",
        "Pump, turbine or intake",
        STRUCTURES,
        (
            _s("from", "Intake", _v("x", "m"), _v("y", "m"), first=True),
            _s("to", "Outlet", _v("x", "m"), _v("y", "m"), first=True),
            _s(
                "capacity",
                "Capacity",
                _v("q", "m³/s", 1, "series"),
                first=True,
                tip="A number, or a file with lines: time discharge",
            ),
            _s("start", "Starts above water level", _v("z", "m")),
            _s("stop", "Stops below water level", _v("z", "m")),
        ),
        "ends",
        needs=(("from",), ("to",), ("capacity",)),
    ),
)

_VEGETATION = (
    Kind(
        "patch",
        "Plants",
        VEGETATION,
        (
            _s(
                "polygon",
                "Area (points around it)",
                _v("x1", "m"),
                _v("y1", "m"),
                _v("x2", "m"),
                _v("y2", "m"),
                _v("x3", "m"),
                _v("y3", "m"),
                more=True,
            ),
            _s(
                "box",
                "Area (box)",
                _v("x1", "m"),
                _v("x2", "m"),
                _v("y1", "m"),
                _v("y2", "m"),
                first=True,
            ),
            _s(
                "raster",
                "Density from a raster",
                _v("file", "", "", "file"),
                tip="Stems per m² on an ESRI ASCII grid",
            ),
            _s("height", "Height", _v("h", "m", 1), first=True),
            _s("diameter", "Stem diameter", _v("D", "m", 0.01), first=True),
            _s("density", "Density", _v("stems", "1/m²", 100), first=True),
            _s("cd", "Drag coefficient", _v("C", "", 1), first=True),
            _s("waves", "In waves", tip="SFLOW: the plants see the depth mean speed"),
        ),
        "area",
        needs=(
            ("polygon", "box", "raster"),
            ("height",),
            ("diameter",),
            ("density", "raster"),
        ),
        tip="Where patches overlap the last one counts",
    ),
)

_WHERE = (
    _v("in", "", "", "name", True),
    _v("x1", "m", "", "number", True),
    _v("x2", "m", "", "number", True),
    _v("y1", "m", "", "number", True),
    _v("y2", "m", "", "number", True),
)
_THETA = _v("temperature factor", "", "", "number", True)


def _common(unit: str) -> tuple[Statement, ...]:
    return (
        _s(
            "initial",
            "At the start",
            _v("concentration", unit, 0),
            *_WHERE,
            repeat=True,
            first=True,
            tip="Everywhere, or only in a box: c in x1 x2 y1 y2",
        ),
        _s(
            "inflow",
            "In the inflow",
            _v("concentration", unit, 0, "series"),
            *_WHERE,
            repeat=True,
            first=True,
            tip="Of the water that enters over an open boundary; a number or a file t value",
        ),
        _s("rain", "In the rain", _v("concentration", unit, 0, "series")),
        _s("runoff", "In the runoff", _v("concentration", unit, 0, "series")),
        _s(
            "source",
            "In a point source",
            _v("ID of R 40", "", 1),
            _v("concentration", unit, 0, "series"),
            repeat=True,
        ),
        _s(
            "load",
            "Load without water",
            _v("x", "m"),
            _v("y", "m"),
            _v("load", f"{unit} m³/s", 0, "series"),
            repeat=True,
        ),
    )


_DECAY = _s("decay", "Decay", _v("k at 20 °C", "1/day", 0.2), _THETA)
_SETTLE = _s("settling", "Settling", _v("w", "m/day", 0.1))
_PRODUCT = _s(
    "product",
    "What decays becomes",
    _v("substance", "", "", "name"),
    _v("yield", "", 1, "number", True),
    repeat=True,
)

_TRANSPORT = (
    Kind(
        GENERAL,
        "For all substances",
        TRANSPORT,
        (
            _s(
                "diffusion",
                "Mixing",
                _v("K", "m²/s", 0),
                _v("a", "u* h", "", "number", True),
                tip="K + a u* h; about 0.15 to 0.6 across a river",
                first=True,
            ),
            _s(
                "weather",
                "Weather file",
                _v("file", "", "weather.dat", "file"),
                tip="Lines: time, air °C, humidity 0-1, cloud 0-1, wind m/s, sun W/m²",
            ),
            _s("water_temperature", "Water temperature of the rates", _v("T", "°C", 15)),
            _s("salinity", "Salinity", _v("S", "psu", 0, "name")),
        ),
        named=False,
        single=True,
    ),
    Kind(
        "substance",
        "Substance",
        TRANSPORT,
        (_s("unit", "Unit", _v("text", "", "g/m3", "name"), first=True),)
        + _common("unit")
        + (_DECAY, _SETTLE, _PRODUCT),
        tip="A tracer, nutrient or pollutant",
    ),
    Kind(
        "temperature",
        "Water temperature",
        TRANSPORT,
        _common("°C")
        + (
            _s(
                "excess",
                "Exchange with an equilibrium",
                _v("K", "W/m²/K", 25),
                _v("T", "°C", 15),
                tip="Without it the heat budget of the weather file",
            ),
        ),
        named=False,
        single=True,
    ),
    Kind(
        "oxygen",
        "Oxygen",
        TRANSPORT,
        _common("g/m³")
        + (
            _s(
                "oxidation",
                "Oxygen taken by a substance",
                _v("substance", "", "", "name"),
                _v("k at 20 °C", "1/day", 0.2),
                _v("oxygen per unit", "", "", "number", True),
                _THETA,
                repeat=True,
            ),
            _s("saturation_half", "Oxidation slows below", _v("oxygen", "g/m³", 0.5)),
            _s("sediment", "Oxygen demand of the bed", _v("s", "g/m²/day", 1), _THETA),
            _s(
                "production",
                "Plants",
                _v("production", "g/m³/day", 0),
                _v("respiration", "g/m³/day", 0),
            ),
            _s(
                "reaeration",
                "Reaeration",
                _v("law or rate", "", "covar", "name"),
                first=True,
                tip="covar, oconnor, churchill, owens, or a rate in 1/day",
            ),
        ),
        named=False,
        single=True,
    ),
    Kind(
        "bacteria",
        "Bacteria",
        TRANSPORT,
        _common("1/m³")
        + (_s("light", "Extinction of the light", _v("ke", "1/m", 1), first=True), _SETTLE),
        tip="Decay after Mancini (1978) with temperature, salinity and the sun",
    ),
    Kind(
        "mud",
        "Mud",
        TRANSPORT,
        _common("kg/m³")
        + (
            _s("settling", "Settling", _v("w", "m/s", 0.0005), first=True),
            _s(
                "floc",
                "Settling of flocs",
                _v("k", "", 0.001),
                _v("m", "", 1),
                _v("cf", "kg/m³", "", "number", True),
                _v("cgel", "kg/m³", "", "number", True),
                tip="w = k C^m up to cf, hindered above",
            ),
            _s("turbulence", "Flocs in turbulence", _v("a", "", 0.3), _v("b", "", 0.09)),
            _s("deposition", "Deposition below", _v("critical stress", "N/m²", 0.1)),
            _s("teeter", "Near-bed concentration after Teeter (1986)"),
        ),
        needs=(("settling", "floc"),),
        tip="Fine sediment that settles and erodes; the bed level does not change",
    ),
    Kind(
        "bed",
        "Mud of the bed",
        TRANSPORT,
        (
            _s(
                "layer",
                "Layer, from the top",
                _v("mass", "kg/m²", 10),
                _v("critical stress", "N/m²", 0.3),
                _v("erosion rate", "kg/m²/s", 0.0001),
                _v("dry density", "kg/m³", 400),
                _v("consolidates", "1/day", "", "number", True),
                repeat=True,
                first=True,
            ),
            _s("roughness", "Manning n of the skin", _v("n", "", 0.012)),
            _s(
                "area",
                "Only in a box",
                _v("x1", "m"),
                _v("x2", "m"),
                _v("y1", "m"),
                _v("y2", "m"),
                repeat=True,
            ),
            _s("map", "Factor on the masses", _v("file", "", "", "file")),
            _s(
                "waves",
                "Stress of waves",
                _v("height H", "m", "", "series", True),
                _v("period T", "s", "", "series", True),
                tip="Empty: the waves of REEF3D::SEASTATE (A 750)",
            ),
        ),
        "",
        named=False,
        single=True,
        needs=(("layer",),),
    ),
)

KINDS: dict[str, tuple[Kind, ...]] = {
    STRUCTURES: _STRUCTURES,
    VEGETATION: _VEGETATION,
    TRANSPORT: _TRANSPORT,
}


def kind_of(file: str, word: str) -> Kind | None:
    return next((k for k in KINDS[file] if k.word == word), None)


def _is_number(text: str) -> bool:
    try:
        return math.isfinite(float(text))
    except ValueError:
        return False


def numbers(words) -> list[float]:
    """The numbers at the start of a statement's words."""
    out = []
    for word in words:
        if not _is_number(word):
            break
        out.append(float(word))
    return out


def number_text(value) -> str:
    """A number as the file writes it (text stays)."""
    if isinstance(value, str):
        return value
    return f"{value:.10g}"


@dataclass
class Line:
    """A line of a file as it was read; ``word`` its keyword ("" for a comment)."""

    raw: str
    word: str = ""
    words: list[str] = field(default_factory=list)
    comment: str = ""

    @classmethod
    def read(cls, raw: str) -> Line:
        text, mark, comment = raw.partition("#")
        parts = text.split()
        return cls(
            raw, parts[0] if parts else "", parts[1:], (mark + comment).rstrip() if mark else ""
        )

    def change(self, words: list[str], indent: str = "    ") -> None:
        self.words = list(words)
        head = re.match(r"\s*", self.raw).group(0) if self.raw else indent
        self.raw = f"{head}{' '.join([self.word, *self.words])}" + (
            f"   {self.comment}" if self.comment else ""
        )


class Block:
    """A block of a file: ``word`` its keyword, ``name``, its lines."""

    def __init__(self, file: str, word: str, name: str = "") -> None:
        self.file = file
        self.word = word
        self.name = name
        self.lines: list[Line] = []
        #: the comment behind the keyword and the name
        self.comment = ""
        #: a block without its "end"
        self.open = False

    @property
    def kind(self) -> Kind | None:
        return kind_of(self.file, self.word)

    @property
    def title(self) -> str:
        kind = self.kind
        return kind.title if kind is not None else self.word

    @property
    def label(self) -> str:
        """ "weir dam"; "oxygen"."""
        if self.word == GENERAL:
            return self.title
        return f"{self.word} {self.name}".strip()

    # ---------------------------------------------------------------- statements
    def all(self, word: str) -> list[list[str]]:
        return [line.words for line in self.lines if line.word == word]

    def get(self, word: str) -> list[str] | None:
        """The words of the last ``word`` (REEF3D takes that one), None without it."""
        found = self.all(word)
        return found[-1] if found else None

    def number(self, word: str, index: int = 0) -> float | None:
        words = self.get(word)
        if words is None or index >= len(words) or not _is_number(words[index]):
            return None
        return float(words[index])

    def set(self, word: str, values, occurrence: int = -1) -> None:
        """Give a statement its values (numbers or text); added when it is not there."""
        words = [number_text(v) for v in values]
        found = [line for line in self.lines if line.word == word]
        if found and -len(found) <= occurrence < len(found):
            found[occurrence].change(words)
        else:
            self.append(word, words)

    def append(self, word: str, values=()) -> None:
        line = Line("", word)
        line.change([number_text(v) for v in values], "" if self.word == GENERAL else "    ")
        self.lines.append(line)

    def remove(self, word: str, occurrence: int = -1) -> None:
        found = [n for n, line in enumerate(self.lines) if line.word == word]
        if found:
            del self.lines[found[occurrence]]

    # ---------------------------------------------------------------- the plan
    def points(self) -> list[tuple[float, float]]:
        """Its line, its two ends or the corners of its area in the plan."""
        if self.word in ("weir", "gate", "bridge"):
            values = numbers(self.get("line") or ())
        elif self.word in ("culvert", "pump"):
            a, b = numbers(self.get("from") or ()), numbers(self.get("to") or ())
            values = [*a[:2], *b[:2]] if len(a) >= 2 and len(b) >= 2 else []
        elif self.word == "patch":
            box = numbers(self.get("box") or ())
            if len(box) >= 4:
                x1, x2, y1, y2 = box[:4]
                return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            values = numbers(self.get("polygon") or ())
        else:
            values = []
        return list(zip(values[::2], values[1::2], strict=False))

    def set_points(self, points) -> None:
        """Lay its line, its ends (the first and the last point) or its polygon."""
        points = [(float(x), float(y)) for x, y in points]
        shape = self.kind.shape if self.kind is not None else ""
        if shape == "line":
            self.set("line", [v for p in points for v in p])
        elif shape == "ends" and len(points) >= 2:
            for word, point in (("from", points[0]), ("to", points[-1])):
                old = self.get(word) or []
                self.set(word, [*point, *old[2:]])
        elif shape == "area" and len(points) >= 3:
            self.remove_all("box")
            self.set("polygon", [v for p in points for v in p])

    def remove_all(self, word: str) -> None:
        self.lines = [line for line in self.lines if line.word != word]

    def describe(self) -> str:
        """A short text of what it is: "crest 12.5 m, 250 m long, breach"."""
        parts = []
        pts = self.points()
        length = sum(math.dist(a, b) for a, b in zip(pts, pts[1:], strict=False))
        if self.word == "weir":
            crest = numbers(self.get("crest") or ())
            if crest:
                parts.append(
                    f"crest {crest[0]:g} m"
                    if min(crest) == max(crest)
                    else f"crest {min(crest):g} – {max(crest):g} m"
                )
            parts.append(f"{length:.3g} m long")
            if self.get("breach") is not None:
                parts.append("breach")
        elif self.word == "gate":
            parts += [f"sill {' '.join(self.get('sill') or ['?'])} m"]
            parts += [f"opening {' '.join(self.get('opening') or ['?'])}"]
            parts.append(f"{self.number('width') or length:.3g} m wide")
        elif self.word == "bridge":
            deck = numbers(self.get("deck") or ())
            parts += [f"deck {deck[0]:g} – {deck[1]:g} m"] if len(deck) > 1 else []
            parts.append(f"{length:.3g} m long")
        elif self.word == "culvert":
            if self.get("box") is not None:
                parts.append("box " + " × ".join(self.get("box")[:2]) + " m")
            else:
                parts.append(f"D {' '.join(self.get('circular') or ['?'])} m")
            count = self.number("barrels")
            parts += [f"{count:g} barrels"] if count and count != 1 else []
            parts.append(f"{length:.3g} m apart")
        elif self.word == "pump":
            parts.append(f"{' '.join(self.get('capacity') or ['?'])} m³/s")
        elif self.word == "patch":
            for word, unit in (("height", "m high"), ("density", "stems/m²")):
                value = self.number(word)
                parts += [f"{value:g} {unit}"] if value is not None else []
        elif self.word == "bed":
            layers = self.all("layer")
            parts.append(f"{len(layers)} layer{'s' if len(layers) != 1 else ''}")
        else:
            for word in ("diffusion", "initial", "inflow", "decay", "settling", "floc"):
                words = self.get(word)
                if words:
                    parts.append(f"{word} {' '.join(words[: 2 if word == 'floc' else 1])}")
        return ", ".join(parts)

    def text(self) -> str:
        body = "".join(line.raw.rstrip() + "\n" for line in self.lines)
        if self.word == GENERAL:
            return body
        head = f"{self.word} {self.name}".strip() + (f"   {self.comment}" if self.comment else "")
        return f"{head}\n{body}" + ("" if self.open else "end\n")


class BlockFile:
    """structures.dat, vegetation.dat or transport.dat (module doc)."""

    def __init__(self, file: str) -> None:
        self.file = file
        #: the blocks, and the lines between them (text)
        self.parts: list[Block | str] = []

    # ---------------------------------------------------------------- read, write
    @classmethod
    def parse(cls, text: str, file: str) -> BlockFile:
        out = cls(file)
        words = {k.word for k in KINDS[file]} - {GENERAL}
        general = kind_of(file, GENERAL)
        block: Block | None = None
        for raw in text.splitlines():
            line = Line.read(raw)
            if block is not None:
                if line.word == "end":
                    block = None
                else:
                    block.lines.append(line)
            elif line.word in words:
                block = Block(file, line.word, " ".join(line.words))
                block.comment = line.comment
                out.parts.append(block)
            elif general is not None and general.statement(line.word) is not None:
                found = out.of(GENERAL)
                if found is None:
                    found = Block(file, GENERAL)
                    out.parts.append(found)
                found.lines.append(line)
            else:
                out.parts.append(raw)
        if block is not None:
            block.open = True
        return out

    @classmethod
    def read(cls, folder: str | Path, file: str) -> BlockFile | None:
        path = Path(folder) / file
        if not path.is_file():
            return None
        return cls.parse(path.read_text(encoding="utf-8", errors="replace"), file)

    def text(self) -> str:
        return "".join(p.text() if isinstance(p, Block) else p.rstrip() + "\n" for p in self.parts)

    # ---------------------------------------------------------------- the blocks
    @property
    def blocks(self) -> list[Block]:
        return [p for p in self.parts if isinstance(p, Block)]

    def of(self, word: str) -> Block | None:
        return next((b for b in self.blocks if b.word == word), None)

    def free_name(self, word: str) -> str:
        """The next name nobody has: weir1, weir2 ..."""
        taken = {b.name for b in self.blocks}
        n = 1
        while f"{word}{n}" in taken:
            n += 1
        return f"{word}{n}"

    def add(self, word: str, name: str = "", **statements) -> Block:
        """A new block with the statements a first one needs at their usual values, and
        the ones given (a list of values each)."""
        kind = kind_of(self.file, word)
        if kind is None:
            raise ValueError(f"{self.file} has no block {word!r}")
        if kind.single and self.of(word) is not None:
            raise ValueError(f"{self.file} has a block {word} already")
        name = re.sub(r"\s+", "_", name.strip())
        if kind.named:
            name = name or self.free_name(word)
            if any(b.name == name for b in self.blocks):
                raise ValueError(f"the name {name} is taken")
        block = Block(self.file, word, name if kind.named else "")
        for statement in kind.statements:
            if statement.word in statements:
                block.append(statement.word, statements.pop(statement.word))
            elif statement.first:
                usual = [v.usual for v in statement.values if not v.optional]
                if all(usual):
                    block.append(statement.word, usual)
        if statements:
            raise ValueError(f"a {word} has no {', '.join(statements)}")
        if word == GENERAL:
            self.parts.insert(0, block)
        else:
            if self.parts and self.parts[-1] != "":
                self.parts.append("")
            self.parts.append(block)
        return block

    def remove(self, block: Block) -> None:
        index = next(n for n, p in enumerate(self.parts) if p is block)
        del self.parts[index]
        if 0 < index <= len(self.parts) and self.parts[index - 1] == "":
            del self.parts[index - 1]

    # ---------------------------------------------------------------- the check
    def problems(self, domain=None, folder: str | Path | None = None):
        """What REEF3D would stop at ("error") or what is likely not meant ("warning"):
        [(block or None, level, message)]. ``domain`` (x1, x2, y1, y2, ...): is it in
        there; ``folder``: are the files there."""
        out: list[tuple[Block | None, str, str]] = []
        seen: set[str] = set()
        names = {b.name or b.word for b in self.blocks}
        for block in self.blocks:
            kind = block.kind

            def say(text, level="error", block=block):
                out.append((block, level, f"{block.label}: {text}"))

            if block.open:
                say("no end")
            if kind.named and not block.name:
                say("no name")
            if block.name and block.name in seen:
                say("another block has this name")
            if block.name:
                seen.add(block.name)
            for group in kind.needs:
                if not any(block.get(word) is not None for word in group):
                    say(f"no {' or '.join(group)}")
            for line in block.lines:
                if not line.word:
                    continue
                statement = kind.statement(line.word)
                if statement is None:
                    say(f"{line.word} is not a statement of a {block.word}")
                    continue
                self._check_line(statement, line, say, folder, names)
            self._check_plan(block, say, domain)
            if block.word == "weir" and block.get("breach") is not None:
                if block.get("bottom") is None:
                    say("a breach needs its lowest level (bottom)")
                if block.get("prescribed") is None and block.get("erosion") is None:
                    say("a breach needs prescribed or erosion")
                if block.get("start") is None and block.get("level") is None:
                    say("a breach needs its start (a time or a level)")
            if block.word == "bridge":
                deck = numbers(block.get("deck") or ())
                if len(deck) > 1 and deck[1] < deck[0]:
                    say("the top of the deck is below its low chord")
        if self.file == TRANSPORT:
            mud, bed = self.of("mud"), self.of("bed")
            if bed is not None and mud is None:
                out.append((bed, "error", "bed: there is no mud block"))
        return out

    @staticmethod
    def _check_line(statement: Statement, line: Line, say, folder, names) -> None:
        needed = [v for v in statement.values if not v.optional]
        words = line.words
        if statement.word == "initial" and words[:1] == ["raster"]:
            if len(words) < 2:
                say("initial raster: no file")
            return
        if len(words) < len(needed):
            missing = ", ".join(v.name for v in needed[len(words) :])
            say(f"{statement.word}: {missing} missing")
            return
        for value, word in zip(statement.values, words, strict=False):
            number = _is_number(word)
            if value.kind == "number" and not number:
                say(f"{statement.word}: {value.name} must be a number, not {word!r}")
            elif value.kind == "file" or (value.kind == "series" and not number):
                if folder is not None and not (Path(folder) / word).is_file():
                    say(f"{statement.word}: the file {word} is not in the case folder")
            elif value.name == "substance" and word not in names:
                say(f"{statement.word}: there is no substance {word}")

    @staticmethod
    def _check_plan(block: Block, say, domain) -> None:
        if block.word in ("weir", "gate", "bridge"):
            values = numbers(block.get("line") or ())
            if block.get("line") is not None and len(values) % 2:
                say("line: an odd number of values (x y for each point)")
            crest = numbers(block.get("crest") or ())
            if len(crest) > 1 and len(crest) != len(values) // 2:
                say(f"crest: {len(crest)} levels for {len(values) // 2} points of the line")
        points = block.points()
        if domain is None or not points:
            return
        x1, x2, y1, y2 = domain[:4]
        inside = [x1 <= x <= x2 and y1 <= y <= y2 for x, y in points]
        if not any(inside):
            say("outside the domain", "error" if block.word in ("culvert", "pump") else "warning")
        elif not all(inside) and block.word in ("culvert", "pump"):
            say("one end is outside the domain")


def new_block(
    file: BlockFile, word: str, points=None, name: str = "", bed=None, water=None
) -> Block:
    """A block laid at ``points`` with levels that make sense: a weir's crest at the
    still water, a gate's sill and a culvert's inverts at the bed (``bed(x, y)``; None:
    not known), a bridge's deck 1 m above the water."""
    kind = kind_of(file.file, word)
    points = [(round(float(x), 3), round(float(y), 3)) for x, y in points or ()]
    water = 0.0 if water is None else float(water)

    def level(x, y):
        value = bed(x, y) if bed is not None else None
        return round(float(value), 3) if value is not None and math.isfinite(value) else 0.0

    given: dict[str, list] = {}
    if kind.shape == "line" and len(points) >= 2:
        given["line"] = [v for p in points for v in p]
        middle = points[len(points) // 2]
        if len(points) == 2:
            middle = tuple(0.5 * (a + b) for a, b in zip(*points, strict=True))
        if word == "weir":
            given["crest"] = [round(water, 3)]
        elif word == "gate":
            given["sill"] = [level(*middle)]
        else:
            given["deck"] = [round(water + 1.0, 3), round(water + 2.0, 3)]
    elif kind.shape == "ends" and len(points) >= 2:
        a, b = points[0], points[-1]
        given["from"], given["to"] = list(a), list(b)
        if word == "culvert":
            given["from"].append(level(*a))
            given["to"].append(level(*b))
    elif kind.shape == "area" and len(points) >= 3:
        xs, ys = sorted({x for x, _ in points}), sorted({y for _, y in points})
        if len(points) == 4 and len(xs) == 2 and len(ys) == 2:
            given["box"] = [*xs, *ys]
        else:
            given["polygon"] = [v for p in points for v in p]
    block = file.add(word, name, **given)
    if "polygon" in given:
        block.remove_all("box")
    return block


def middle_points(kind: Kind, domain) -> list[tuple[float, float]]:
    """Where a new one stands without being drawn: a line across the middle of the
    domain, two ends a tenth of it apart, a box of a fifth."""
    x1, x2, y1, y2 = domain[:4]
    xm, ym, dx, dy = 0.5 * (x1 + x2), 0.5 * (y1 + y2), x2 - x1, y2 - y1
    if kind.shape == "line":
        return [(xm, y1), (xm, y2)]
    if kind.shape == "ends":
        return [(xm - 0.05 * dx, ym), (xm + 0.05 * dx, ym)]
    if kind.shape == "area":
        a, b = 0.1 * dx, 0.1 * dy
        return [(xm - a, ym - b), (xm + a, ym - b), (xm + a, ym + b), (xm - a, ym + b)]
    return []
