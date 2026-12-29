# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Any CORAL model, part by part (no Qt).

The other kinds describe one kind of structure by what an engineer knows about it
and write coral.txt from that. :class:`Parts` is coral.txt itself: its items
(bodies, joints, sections, members, hydrodynamic databases, mooring lines,
rotors, ...) as parts that are added, changed, renamed and removed one by one,
through the catalog of the keywords (:mod:`.keywords`). It reads any coral.txt,
also one written by hand, and writes it back with only the changed items
written anew (:mod:`.statements`); a template's model becomes one with
:meth:`Parts.from_model` (one way: afterwards it is edited part by part)::

    parts = Parts.from_text(Path("coral.txt").read_text())
    parts.objects()["body"]          # name -> item index
    parts = parts.with_option(4, "mass", ["2.0e6"])
    parts = parts.renamed(4, "hull")  # and every reference to it
    parts.check(), parts.text()
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path
from typing import ClassVar

from lagoonviz.core.coral.base import Finding, Model, is_absolute, register, where
from lagoonviz.core.coral.keywords import KEYWORDS, OBJECTS
from lagoonviz.core.coral.statements import (
    Item,
    all_keys,
    number,
    parse,
    references,
    write,
)

#: bodies and joints a rotor makes (its hub, generator, pitch bearings)
_ROTOR_BODY = re.compile(r"^(.+)_(hub|gen|pitch\d+)$")
_ROTOR_JOINT = re.compile(r"^(.+)_(shaft|pitch\d+)$")
#: a member's node used as a body: "<member>:<k>"
_NODE = re.compile(r"^(.+):(\d+)$")
#: the point where two sections of a mooring line meet: "<line>.p<k>"
_JUNCTION = re.compile(r"^(.+)\.p(\d+)$")
#: keywords of the coupling to REEF3D's fluid
FLUID = ("fluid_coupling", "fluid_kinematics", "fluid_body", "fluid_member")

EXAMPLE = """\
# A floating cylinder on three mooring lines in REEF3D's waves
time dt 0.01 end 100
output dt 0.05 file coral.dat
fluid_coupling origin 0 0 0
fluid_kinematics
waves regular H 2 T 8
body buoy mass 1.6e5 inertia 2.5e6 2.5e6 2.5e5 cog 0 0 -4
strip_member hull body buoy p1 0 0 -8 p2 0 0 4 D 5 Cd 1 Ca 1 end1
line_type chain d 0.1 mass 60 EA 6e8 Cdn 1.2 Can 1
mooring m1 dynamic a ground 120 0 -40 b buoy 2.5 0 -6 type chain L 125 nseg 20
mooring m2 dynamic a ground -60 103.92 -40 b buoy -1.25 2.165 -6 type chain L 125 nseg 20
mooring m3 dynamic a ground -60 -103.92 -40 b buoy -1.25 -2.165 -6 type chain L 125 nseg 20
"""


@register("Any structure, part by part")
@dataclass
class Parts(Model):
    """coral.txt as its items (module doc)."""

    kind: ClassVar[str] = "parts"
    lines: list[str] = field(default_factory=list)
    source: str = ""

    # ------------------------------------------------------------ reading
    @classmethod
    def from_text(cls, text: str, source: str = "") -> Parts:
        lines = text.splitlines()
        from lagoonviz.core.coral.base import MARK

        lines = [line for line in lines if not line.startswith(MARK)]
        return cls(lines, source)

    @classmethod
    def from_model(cls, model) -> Parts:
        """A template's model as parts (one way)."""
        if isinstance(model, Parts):
            return model.copy()
        from lagoonviz.core.coral.base import TITLES

        title = TITLES[model.kind].lower()
        text = f"# {title} of LAGOON's CORAL builder, edited part by part\n" + model.text()
        return cls.from_text(text, f"{title} of the builder")

    @classmethod
    def example(cls) -> Parts:
        return cls.from_text(EXAMPLE, "example")

    def items(self) -> list[Item]:
        return parse("\n".join(self.lines) + "\n") if self.lines else []

    def _with(self, items: list[Item]) -> Parts:
        return Parts(write(items).splitlines(), self.source)

    def _with_at(self, items: list[Item], index: int) -> tuple[Parts, int]:
        """The parts of the items, and where the item at ``index`` is in them once
        read again (comment and blank lines that came together are one item)."""
        nth = sum(1 for it in items[: index + 1] if it.words) - 1
        parts = self._with(items)
        for k, it in enumerate(parts.items()):
            if it.words:
                if nth == 0:
                    return parts, k
                nth -= 1
        return parts, -1

    def text(self, standalone: bool = False, extra=None, files: str = "") -> str:
        """coral.txt; standalone: CORAL alone in still water (no coupling, waves or
        wind; the files where ``files`` says), with the lines of ``extra``."""
        if not standalone and not extra and not files:
            return "\n".join(self.lines) + "\n"
        items = self.items()
        out: list[Item] = []
        replaced = {line.split()[0] for line in extra or [] if line.split()}
        for item in items:
            if standalone and item.keyword in (*FLUID, "waves", "wind", "wake"):
                continue
            if item.keyword in replaced:
                continue
            if standalone and item.keyword == "hydro" and item.find("excitation") >= 0:
                i = item.find("excitation")
                words = item.words[:i] + item.words[i + 2 :]
                item = item.with_words(words)
            if files:
                item = _files_at(item, files)
            out.append(item)
        for line in extra or []:
            out.append(Item(line.split()))
        return write(out)

    # ------------------------------------------------------------ objects
    def objects(self) -> dict[str, dict[str, int]]:
        """kind -> name -> index of the item that defines it."""
        found: dict[str, dict[str, int]] = {}
        for i, item in enumerate(self.items()):
            spec = item.spec
            if spec is None or spec.defines is None or len(item.words) < 2:
                continue
            found.setdefault(spec.defines, {})[item.name] = i
            if item.keyword == "shell":  # its nodes: bodies that lines hold on to
                for start, end in item.spans(item.opt("node")):
                    if start + 1 < end:
                        found.setdefault("body", {})[item.words[start + 1]] = i
        return found

    def names(self, kind: str) -> list[str]:
        """The names an option of this kind can take (bodies: and the ground)."""
        objects = self.objects()
        if kind in ("body", "bodies", "end", "place"):
            return ["ground", *objects.get("body", {})]
        if kind in ("member", "members"):
            return list(objects.get("member", {}))
        if kind == "shells":
            return list(objects.get("shell", {}))
        if kind == "line":
            return [item.name for item in self.items() if item.keyword == "mooring"]
        return list(objects.get(kind, {}))

    def known(self, kind: str, name: str, objects=None) -> bool:
        objects = self.objects() if objects is None else objects
        if kind == "body":
            if name == "ground" or name in objects.get("body", {}):
                return True
            m = _NODE.match(name)
            if m and m.group(1) in objects.get("member", {}):
                return True
            m = _ROTOR_BODY.match(name)
            return bool(m and m.group(1) in objects.get("rotor", {}))
        if kind == "joint":
            if name in objects.get("joint", {}):
                return True
            m = _ROTOR_JOINT.match(name)
            return bool(m and m.group(1) in objects.get("rotor", {}))
        if kind == "line":  # a mooring line's name, one of its sections, or a pattern
            lines = self.names("line")
            base = re.sub(r"\.\d+$", "", name)
            return any(fnmatchcase(line, name) or line == base for line in lines) or (
                "." in name and "*" in name
            )
        if kind == "point":
            m = _JUNCTION.match(name)
            if m and m.group(1) in objects.get("load", {}):
                return True
        return name in objects.get(kind, {})

    # ------------------------------------------------------------ the run
    def _first(self, keyword: str) -> tuple[int, Item] | None:
        for i, item in enumerate(self.items()):
            if item.keyword == keyword:
                return i, item
        return None

    def _value(self, keyword: str, key: str, default: float) -> float:
        found = self._first(keyword)
        if found is None:
            return default
        values = found[1].option(key)
        try:
            return float(values[0]) if values else default
        except ValueError:
            return default

    def _set(self, keyword: str, key: str, values: list[str], create: str = "") -> None:
        items = self.items()
        for i, item in enumerate(items):
            if item.keyword == keyword:
                items[i] = item.with_option(key, values)
                break
        else:
            if not create:
                return
            items.insert(_after_header(items), Item(create.split()).with_option(key, values))
        self.lines = write(items).splitlines()

    @property
    def end(self) -> float:
        return self._value("time", "end", 0.0)

    @end.setter
    def end(self, value: float) -> None:
        self._set("time", "end", [_g(value)], "time dt 0.01")

    @property
    def dt(self) -> float:
        return self._value("time", "dt", 0.01)

    @property
    def output_dt(self) -> float:
        found = self._first("output")
        if found is None or found[1].variant != "dt":
            return 0.0
        values = found[1].option("dt")
        return float(values[0]) if values and number(values[0]) else 0.0

    @output_dt.setter
    def output_dt(self, value: float) -> None:
        self._set("output", "dt", [_g(value)], "output")

    # ------------------------------------------------------------ the place in REEF3D
    def _origin(self) -> list[float]:
        found = self._first("fluid_coupling")
        values = found[1].option("origin") if found else None
        try:
            return [float(v) for v in values] if values and len(values) == 3 else [0.0, 0.0, 0.0]
        except ValueError:
            return [0.0, 0.0, 0.0]

    def _set_origin(self, i: int, value: float) -> None:
        if self._first("fluid_coupling") is None:
            return  # standalone: nowhere in the fluid
        origin = self._origin()
        origin[i] = value
        self._set("fluid_coupling", "origin", [_g(v) for v in origin])

    # NaN (not placed yet: the middle of the domain, ``Session.place_coral``) is
    # kept on the object, not written
    @property
    def x(self) -> float:
        return math.nan if self.__dict__.get("_nan_x") else self._origin()[0]

    @x.setter
    def x(self, value: float) -> None:
        self.__dict__["_nan_x"] = math.isnan(value)
        if not math.isnan(value):
            self._set_origin(0, value)

    @property
    def y(self) -> float:
        return math.nan if self.__dict__.get("_nan_y") else self._origin()[1]

    @y.setter
    def y(self, value: float) -> None:
        self.__dict__["_nan_y"] = math.isnan(value)
        if not math.isnan(value):
            self._set_origin(1, value)

    @property
    def swl(self) -> float | None:
        return self._origin()[2] if self._first("fluid_coupling") else None

    @swl.setter
    def swl(self, value: float | None) -> None:
        if value is not None:
            self._set_origin(2, value)

    @property
    def water_depth(self) -> float:
        found = self._first_variant("waves", "depth")
        if found is not None and len(found.words) > 2 and number(found.words[2]):
            return float(found.words[2])
        return math.nan

    def _first_variant(self, keyword: str, variant: str) -> Item | None:
        for item in self.items():
            if item.keyword == keyword and item.variant == variant:
                return item
        return None

    def fit_depth(self, depth: float) -> list[str]:
        return []

    def uses_reef3d(self) -> bool:
        """Whether it couples to REEF3D's fluid (Z 40 1)."""
        for item in self.items():
            if item.keyword in FLUID:
                return True
            if item.keyword == "hydro" and item.option("excitation") == ["fluid"]:
                return True
        return False

    # ------------------------------------------------------------ files
    def files(self) -> list[str]:
        found = []
        for item in self.items():
            for i in _file_words(item):
                if item.words[i] not in found:
                    found.append(item.words[i])
        return found

    def relocate(self, moved: dict[str, str]) -> Parts:
        items = self.items()
        for k, item in enumerate(items):
            words = list(item.words)
            change = False
            for i in _file_words(item):
                if words[i] in moved:
                    words[i] = moved[words[i]]
                    change = True
            if change:
                items[k] = item.with_words(words)
        return self._with(items)

    # ------------------------------------------------------------ changes
    def with_option(self, index: int, key: str, values: list[str] | None) -> Parts:
        items = self.items()
        items[index] = items[index].with_option(key, values)
        return self._with(items)

    def with_position(self, index: int, place: int, value: str) -> Parts:
        items = self.items()
        items[index] = items[index].with_position(place, value)
        return self._with(items)

    def with_more(self, index: int, more: list[str]) -> Parts:
        items = self.items()
        items[index] = items[index].with_more(more)
        return self._with(items)

    def with_words(self, index: int, words: list[str]) -> Parts:
        """An item written anew from its words (a line edited as text)."""
        items = self.items()
        if words:
            items[index] = items[index].with_words(words)
        else:
            del items[index]
        return self._with(items)

    def with_variant(self, index: int, variant: str) -> Parts:
        """The item as another of its keyword's variants (waves jonswap, ...): the
        options the new variant knows are kept."""
        items = self.items()
        item = items[index]
        spec = item.spec
        if spec is None or not spec.variants:
            return self
        words = list(item.words)
        at = spec.variant_at
        old = item.variant
        if old and at < len(words):
            words[at] = variant
        elif variant:
            words.insert(at, variant)
        new = item.with_words([w for w in words if w != ""])
        keep = {o.key for o in spec.options(variant)}
        for o in spec.options(old):
            if o.key not in keep and new.find(o.key) >= 0:
                new = new.with_option(o.key, None)
        items[index] = new
        return self._with(items)

    def added(self, keyword: str, after: int | None = None) -> tuple[Parts, int]:
        """A new item of the keyword from its template, after the given item (or
        after the last of its category); returns the parts and its index."""
        spec = KEYWORDS[keyword]
        objects = self.objects()
        fill = {
            "name": self.free_name(spec.defines or keyword),
            "body": next(iter(objects.get("body", {})), "ground"),
            "section": next(iter(objects.get("section", {})), "section1"),
            "member": next(iter(objects.get("member", {})), "member1"),
            "joint": next(iter(objects.get("joint", {})), "joint1"),
            "soil": next(iter(objects.get("soil", {})), "soil1"),
            "rotor": next(iter(objects.get("rotor", {})), "rotor1"),
            "line_type": next(iter(objects.get("line_type", {})), "line1"),
            "shell": next(iter(objects.get("shell", {})), "shell1"),
        }
        item = Item(spec.template.format(**fill).split())
        items = self.items()
        if after is None:
            after = -1
            for i, it in enumerate(items):
                if it.spec is not None and it.spec.category == spec.category:
                    after = i
            if after < 0:
                after = len(items) - 1
        items.insert(after + 1, item)
        return self._with_at(items, after + 1)

    def removed(self, index: int) -> Parts:
        items = self.items()
        del items[index]
        return self._with(items)

    def duplicated(self, index: int) -> tuple[Parts, int]:
        items = self.items()
        item = items[index]
        words = list(item.words)
        spec = item.spec
        if spec is not None and spec.defines is not None and len(words) > 1:
            words[1] = self.free_name(spec.defines, words[1])
        items.insert(index + 1, Item(words))
        return self._with_at(items, index + 1)

    def moved(self, index: int, by: int) -> tuple[Parts, int]:
        """The item past the next (by 1) or the previous (by -1) item, comments
        and blank lines skipped."""
        items = self.items()
        new = index + by
        while 0 <= new < len(items) and not items[new].words:
            new += by
        if not 0 <= new < len(items):
            return self, index
        items.insert(new, items.pop(index))
        return self._with_at(items, new)

    def free_name(self, kind: str, base: str = "") -> str:
        taken = set()
        for names in self.objects().values():
            taken |= set(names)
        stem = re.sub(r"\d+$", "", base) if base else {"line_type": "line"}.get(kind, kind)
        k = 1
        while f"{stem}{k}" in taken:
            k += 1
        return f"{stem}{k}"

    def renamed(self, index: int, name: str) -> Parts:
        """The object of an item under a new name, and every reference to it (a
        body's member nodes and a rotor's bodies too)."""
        items = self.items()
        item = items[index]
        spec = item.spec
        if spec is None or spec.defines is None or len(item.words) < 2 or not name:
            return self
        old, kind = item.name, spec.defines
        if old == name:
            return self
        if any(c.isspace() or c == "#" for c in name):
            raise ValueError(f"{name!r}: a name is one word without '#'")
        if name in self.names(kind) or name == "ground":
            raise ValueError(f"there is a {OBJECTS.get(kind, kind)} {name!r} already")
        for it in items:
            if it.spec is None and old in it.words[1:]:
                raise ValueError(
                    f"line {it.line} ({it.keyword}) names {old!r} too, and the editor does not "
                    "know that keyword: rename it in coral.txt itself"
                )
        clash = _key_clash(items, kind, old, name)
        if clash:
            raise ValueError(f"{name!r} is a key of {clash}: CORAL would take the name for the key")
        for k, it in enumerate(items):
            words = list(it.words)
            change = False
            if k == index:
                words[1] = name
                change = True
            for ref in references(it):
                new = _renamed_ref(ref.kind, ref.name, kind, old, name)
                if new is not None:
                    words[ref.index] = new
                    change = True
            if change:
                items[k] = it.with_words(words)
        return self._with(items)

    # ------------------------------------------------------------ checks
    def check(self) -> list[Finding]:
        found: list[Finding] = []
        items = self.items()
        objects = self.objects()
        seen_single: set[str] = set()
        defined: dict[tuple[str, str], int] = {}
        others = {w for item in items if item.words and item.spec is None for w in item.words[1:]}
        for i, item in enumerate(items):
            if not item.words:
                continue
            where_ = f"line {item.line}" if item.line else f"item {i + 1}"
            spec = item.spec
            if spec is None:
                found.append(
                    Finding(
                        "note",
                        where_,
                        f"'{item.keyword}' is not in the editor's catalog: kept as it is",
                    )
                )
                continue
            if spec.single:
                if item.keyword in seen_single:
                    found.append(Finding("warning", where_, f"a second '{item.keyword}' line"))
                seen_single.add(item.keyword)
            if spec.defines is not None:
                if len(item.words) < 2:
                    found.append(Finding("error", where_, f"{item.keyword} without a name"))
                    continue
                key = (spec.defines, item.name)
                if key in defined:
                    found.append(
                        Finding(
                            "error",
                            where_,
                            f"{OBJECTS.get(spec.defines, spec.defines)} '{item.name}' "
                            f"is defined twice",
                        )
                    )
                defined[key] = i
            variant = item.variant
            if spec.variants and not variant and "" not in spec.variants:
                found.append(
                    Finding(
                        "error",
                        where_,
                        f"{item.keyword}: one of {', '.join(v for v in spec.variants if v)}",
                    )
                )
            for p in spec.places(variant):
                value = item.position(p.index)
                if not value:
                    if p.required:
                        found.append(Finding("error", where_, f"{item.keyword}: {p.label} missing"))
                    continue
                if p.kind in ("num", "int") and not number(value):
                    found.append(
                        Finding(
                            "error", where_, f"{item.keyword}: {p.label} {value!r} is no number"
                        )
                    )
                if p.kind == "choice" and p.choices and value not in p.choices:
                    found.append(
                        Finding(
                            "error",
                            where_,
                            f"{item.keyword}: {p.label} {value!r}, one of {', '.join(p.choices)}",
                        )
                    )
            for o in item.options():
                values = item.option(o.key)
                if values is None:
                    if o.required and not any(item.find(key) >= 0 for key in o.instead):
                        found.append(
                            Finding(
                                "error", where_, f"{item.keyword} {item.name}: '{o.key}' missing"
                            )
                        )
                    continue
                problem = _value_problem(o, values)
                if problem:
                    found.append(
                        Finding("error", where_, f"{item.keyword} {item.name}: {o.key} {problem}")
                    )
            if item.keyword == "morison" and item.find("member") < 0:
                for key in ("body", "p1", "p2", "D"):
                    if item.find(key) < 0:
                        found.append(
                            Finding(
                                "error",
                                where_,
                                f"morison {item.name}: on a member, or a body with p1, p2 and D "
                                f"('{key}' missing)",
                            )
                        )
                        break
            keys = all_keys(item.keyword)
            for word in item.strange():
                found.append(
                    Finding(
                        "warning",
                        where_,
                        f"{item.keyword} {item.name}: {word!r} is not a word of it (a typo?)",
                    )
                )
            for ref in references(item):
                # a name that is a key of the line where CORAL meets it before the key
                if (
                    ref.name in keys
                    and item.find(ref.name) == ref.index
                    and not _in_a_list(item, ref.index)
                ):
                    found.append(
                        Finding(
                            "error",
                            where_,
                            f"{item.keyword} {item.name}: the name {ref.name!r} is one of its keys "
                            "(CORAL takes it for the key)",
                        )
                    )
                if not self.known(ref.kind, ref.name, objects) and not _maybe(ref.name, others):
                    found.append(
                        Finding(
                            "error",
                            where_,
                            f"{item.keyword} {item.name}: no {OBJECTS.get(ref.kind, ref.kind)} "
                            f"'{ref.name}'",
                        )
                    )
        if not any(it.keyword == "time" for it in items):
            found.append(Finding("warning", "time", "no 'time dt ... end ...' line"))
        return found

    def masses(self) -> dict[str, float]:
        """The bodies' and point masses' masses (kg)."""
        total = 0.0
        found: dict[str, float] = {}
        for item in self.items():
            if item.keyword in ("body", "point_mass"):
                values = item.option("mass")
                if values and number(values[0]):
                    m = float(values[0])
                    found[item.name] = found.get(item.name, 0.0) + m
                    total += m
        found["total"] = total
        return found


# ---------------------------------------------------------------- helpers
def _in_a_list(item: Item, index: int) -> bool:
    """Whether a word is one of several names (``bodies box hull``): CORAL reads names
    there as long as it finds bodies, whatever else the word may mean."""
    return any(
        start < index < end
        for o in item.options()
        if o.kind in ("bodies", "members", "shells")
        for start, end in item.spans(o)
    )


def _maybe(name: str, others: set[str]) -> bool:
    """Whether a name may be of an object that a line of a keyword the catalog does
    not know makes (``rail`` or ``rail_3`` of ``collar rail ...``)."""
    return any(name == w or re.match(re.escape(w) + r"[_.:]", name) for w in others)


def _g(value: float) -> str:
    return f"{value:.10g}"


def _after_header(items: list[Item]) -> int:
    k = 0
    while k < len(items) and not items[k].words:
        k += 1
    return k


def _value_problem(o, values: list[str]) -> str:
    if o.kind == "flag":
        return ""
    if o.kind in ("num", "int", "vec3", "nums") and not values:
        return "has no value"
    if o.kind == "vec3" and len(values) < 3:
        return "needs three numbers"
    if o.kind in ("num", "int", "vec3", "nums"):
        bad = [v for v in values if not number(v)]
        if bad:
            return f"{bad[0]!r} is no number"
    if o.kind == "choice" and o.choices and values and values[0] not in o.choices:
        return f"{values[0]!r}: one of {', '.join(o.choices)}"
    if o.kind not in ("words", "nums", "flag") and not values:
        return "has no value"
    return ""


def _file_words(item: Item) -> list[int]:
    """The indices of the words of an item that are files."""
    spec = item.spec
    if spec is None:
        return []
    found = []
    for p in spec.places(item.variant):
        if p.kind == "file" and p.index < len(item.words):
            found.append(p.index)
    for o in item.options():
        if o.kind == "file":
            s = item.span(o)
            if s is not None and s[1] > s[0] + 1:
                found.append(s[0] + 1)
        elif o.kind == "counted":
            s = item.span(o)
            if s is not None:
                found += list(range(s[0] + 2, s[1]))
    return found


def _files_at(item: Item, folder: str) -> Item:
    words = list(item.words)
    change = False
    known = item.covered() if item.spec is not None else {0}
    others = [  # words the catalog does not explain that are files there
        i
        for i in range(1, len(words))
        if i not in known and not number(words[i]) and Path(folder, words[i]).is_file()
    ]
    for i in {*_file_words(item), *others}:
        if not is_absolute(words[i]):
            words[i] = where(folder, words[i])
            change = True
    return item.with_words(words) if change else item


def _key_clash(items: list[Item], kind: str, old: str, name: str) -> str:
    """The keyword of a line that names the object where CORAL would meet the new
    name before the key it is (``b float 0 0 0`` of a spring: its float flag)."""
    for it in items:
        words = list(it.words)
        refs = []
        for ref in references(it):
            new = _renamed_ref(ref.kind, ref.name, kind, old, name)
            if new is not None:
                words[ref.index] = new
                refs.append((ref.index, new))
        if refs:
            changed = it.with_words(words)
            keys = all_keys(it.keyword)
            for index, new in refs:
                if new in keys and changed.find(new) == index:
                    return it.keyword
    return ""


def _renamed_ref(ref_kind: str, name: str, kind: str, old: str, new: str) -> str | None:
    if ref_kind == kind and name == old:
        return new
    if ref_kind == "body" and kind == "member":
        m = _NODE.match(name)
        if m and m.group(1) == old:
            return f"{new}:{m.group(2)}"
    if ref_kind == "line" and kind == "load":  # the line, or a section of it (line.2)
        m = re.match(re.escape(old) + r"(\.\d+)?$", name)
        return f"{new}{m.group(1) or ''}" if m else None
    if ref_kind == "point" and kind == "load":
        m = _JUNCTION.match(name)
        if m and m.group(1) == old:
            return f"{new}.p{m.group(2)}"
    if ref_kind in ("body", "joint") and kind == "rotor":
        pattern = _ROTOR_BODY if ref_kind == "body" else _ROTOR_JOINT
        m = pattern.match(name)
        if m and m.group(1) == old:
            return f"{new}_{m.group(2)}"
    return None
