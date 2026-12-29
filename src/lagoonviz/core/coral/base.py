# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""What the builder's structures share (no Qt): the description kept in coral.txt,
the kinds of structure, the files a model needs beside coral.txt.

Every kind (:data:`KINDS`: a monopile turbine, a floating turbine, a jacket
turbine, a wave energy converter, moored boats) is a dataclass with :class:`Model`
mixed in: ``text()`` writes its coral.txt with the description as JSON on the
second line (``"kind"`` names the class), :func:`load` reads any of them back::

    model = load(Path("coral.txt").read_text())    # None: not the builder's
    model.kind, model.check(), model.masses()
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import types
import typing
from dataclasses import dataclass
from pathlib import Path

#: the header line that keeps the description (its JSON follows)
MARK = "# lagoon-coral-builder:"
VERSION = 1
#: the case's folder of a model's files found elsewhere (databases, polars, blades)
FILES_FOLDER = "coral_files"
#: what ends a word of coral.txt
_PARTED = re.compile(r"[\s#]")
#: kind -> class (``register``)
KINDS: dict[str, type] = {}
#: kind -> what it is, for the user
TITLES: dict[str, str] = {}


@dataclass
class Finding:
    level: str  # "error", "warning" or "note"
    where: str  # "pile", "tower", "rna", ...
    message: str


def register(title: str):
    """A class decorator: the kind of structure under its ``kind``."""

    def put(cls):
        KINDS[cls.kind] = cls
        TITLES[cls.kind] = title
        return cls

    return put


def build(cls, data):
    """A dataclass from its dict (asdict's), nested dataclasses and lists of them
    too; keys it does not know are left out, missing ones take their defaults."""
    if dataclasses.is_dataclass(data) and isinstance(data, cls):
        return data
    hints = typing.get_type_hints(cls)
    values = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        values[f.name] = _value(hints[f.name], data[f.name])
    return cls(**values)


def _value(hint, value):
    if value is None:
        return None
    origin = typing.get_origin(hint)
    if origin is list:
        (item,) = typing.get_args(hint) or (None,)
        if item is not None and dataclasses.is_dataclass(item):
            return [build(item, v) for v in value]
        return list(value)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(hint) if a is not type(None)]
        return _value(args[0], value) if len(args) == 1 else value
    if dataclasses.is_dataclass(hint):
        return build(hint, value)
    return value


def load(text: str):
    """The model a coral.txt of the builder keeps (None: written otherwise)."""
    for line in text.splitlines()[:5]:
        if line.startswith(MARK):
            return from_dict(json.loads(line[len(MARK) :]))
    return None


def from_dict(data: dict):
    """A model from its dict (``to_dict``); without "kind": a monopile turbine."""
    data = dict(data)
    kind = data.pop("kind", "monopile")
    data.pop("version", None)
    if kind not in KINDS:
        raise ValueError(f"unknown kind of CORAL model {kind!r}")
    return build(KINDS[kind], data)


class Model:
    """Mixed into each kind's dataclass: JSON and back, the still water, files."""

    kind: typing.ClassVar[str] = ""

    def to_dict(self) -> dict:
        return {"kind": self.kind, "version": VERSION, **dataclasses.asdict(self)}

    @classmethod
    def from_dict(cls, data: dict):
        data = {k: v for k, v in data.items() if k not in ("kind", "version")}
        return build(cls, data)

    @classmethod
    def from_text(cls, text: str):
        model = load(text)
        return model if isinstance(model, cls) else None

    def copy(self):
        return type(self).from_dict(self.to_dict())

    def mark_line(self) -> str:
        return MARK + " " + json.dumps(self.to_dict(), separators=(",", ":"))

    @property
    def still_water(self) -> float:
        """The still water's height in the REEF3D case (CORAL's z = 0 there)."""
        swl = getattr(self, "swl", None)
        return self.water_depth if swl is None else swl

    # ---- files beside coral.txt
    def files(self) -> list[str]:
        """The files coral.txt names (relative to its folder, or absolute: found
        elsewhere by an import)."""
        return []

    def relocate(self, moved: dict[str, str]):
        """A copy with the files of ``moved`` (old -> new) renamed."""
        return self.copy()

    def outside(self) -> list[str]:
        """The files not yet in the case (absolute paths)."""
        return [f for f in self.files() if is_absolute(f)]

    def expand(self, name: str) -> list[str]:
        """The files on disk behind a name of ``files()`` (a WAMIT root: its .1, .3,
        .hst)."""
        return [name]

    def uses_reef3d(self) -> bool:
        """Whether the model takes REEF3D's fluid (Z 40 1 in ctrl.txt)."""
        waves = getattr(self, "waves", None)
        return waves is not None and waves.kind == "reef3d"

    def fit_depth(self, depth: float) -> list[str]:
        """Take the case's water depth; what changed with it, for the user."""
        self.water_depth = depth
        return []

    @classmethod
    def example(cls):
        return cls()


def is_absolute(path: str) -> bool:
    return path.startswith("/") or ":" in path[:3]


def reachable(files: str, folder) -> str:
    """The folder ``files`` as a CORAL run in ``folder`` can name it: coral.txt parts its
    words at spaces and ends at a ``#``, so a path that has them ("Dropbox (Personal)")
    becomes a relative one without, or a link ``case`` in ``folder``."""
    if not files or not _PARTED.search(files):
        return files
    near = os.path.relpath(files, folder)
    if not _PARTED.search(near):
        return near
    link = Path(folder) / "case"
    try:
        if not link.is_symlink():
            link.symlink_to(Path(files).absolute(), target_is_directory=True)
    except OSError:
        return files
    return link.name


def one_word(name: str) -> str:
    """A file name as one word of coral.txt."""
    return _PARTED.sub("_", name)


def where(files: str, name: str) -> str:
    """A file of coral.txt: relative to ``files`` (a folder) unless absolute."""
    return f"{files.rstrip('/')}/{name}" if files and not is_absolute(name) else name
