# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Where the set-up shows each command: the task tree of the Guided view (no Qt).

ctrl.txt (REEF3D) and control.txt (DIVEMesh) list their commands by letter, which
follows the programs' code (B: boundary conditions, waves, porous media, patches
...). The Guided view shows them by task instead: Model, Domain and grid, Bed and
terrain, Structures, Water and physics, Boundaries, Waves, Initial state, Modules,
Output, Numerics. ``catalog/gui_schema.json`` (made by ``tools/gui_schema.py`` from
a reviewed workbook) gives every command its node, a level (Basic: what a first run
needs, Standard, Expert: numerical details) and the solvers it applies to::

    schema = GuiSchema.load()
    for entry in schema.shown("waves.generation", files, solver="NHFLOW", level="Basic"):
        entry.file, entry.code         # "ctrl.txt", "B 92"

A command already in a file is always shown, whatever its level or solver, so
nothing of a file is hidden; a node with a switch (``X 10`` for floating bodies)
shows only its switch until that is on. Commands the schema does not know yet (newer
than it) are put in *Unsorted*, so every command of the catalogue has a place. The
files are not changed by any of this: they stay what REEF3D and DIVEMesh read.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from lagoonviz.core.data.controlfile import CONTROL, CTRL, Catalog, ControlFile

_SCHEMA = Path(__file__).resolve().parent / "catalog" / "gui_schema.json"

#: the levels, fewest commands first
LEVELS = ("Basic", "Standard", "Expert")
#: the solvers of A 10 and SEASTATE by their letter in the schema
SOLVER_LETTERS = {"SFLOW": "S", "FNPF": "F", "NHFLOW": "N", "CFD": "C", "SEASTATE": "W"}
UNSORTED = "unsorted"


class Given:
    """What the files give, looked up once: the commands of each file (a file's
    ``code in file`` reads all its lines; a refresh asks thousands of times)."""

    def __init__(self, files: dict[str, ControlFile | None]) -> None:
        self.files = files
        self.codes = {
            name: set(file.codes()) if file is not None else set() for name, file in files.items()
        }

    def has(self, file: str, code: str) -> bool:
        return code in self.codes.get(file, ())

    def value(self, file: str, code: str) -> float | None:
        found = self.files.get(file)
        return found.value(code) if found is not None and self.has(file, code) else None


def given_of(files) -> Given:
    """``files`` (ctrl.txt, control.txt by name) as :class:`Given`."""
    return files if isinstance(files, Given) else Given(files)


@dataclass(frozen=True)
class Entry:
    """A command's place: ``file`` ctrl.txt or control.txt, ``code`` "B 92"."""

    file: str
    code: str
    node: str
    level: str = "Standard"
    #: letters of SOLVER_LETTERS; empty: all (or not known yet)
    solvers: tuple[str, ...] = ()
    #: commands the description names in parentheses ("A 512 2"): when it applies
    conditions: tuple[str, ...] = ()

    @property
    def key(self) -> tuple[str, str]:
        return (self.file, self.code)

    def for_solver(self, solver: str) -> bool:
        """Whether it applies to ``solver`` (A 10: "NHFLOW" ...; "" or a command of
        DIVEMesh: yes)."""
        if not self.solvers or not solver:
            return True
        letter = SOLVER_LETTERS.get(solver.upper())
        return letter is None or letter in self.solvers

    def at_level(self, level: str) -> bool:
        """Whether a view at ``level`` shows it (Standard shows Basic too ...)."""
        if self.level not in LEVELS:  # "Hidden": only when in a file
            return False
        wanted = LEVELS.index(level) if level in LEVELS else len(LEVELS) - 1
        return LEVELS.index(self.level) <= wanted


@dataclass
class Node:
    """A node of the tree: ``id`` "waves.generation", its title, its parent's id."""

    id: str
    title: str
    parent: str = ""
    #: the command that switches it on ("X 10"; "control.txt:G 10"), or ""
    switch: str = ""
    children: list[str] = field(default_factory=list)

    @property
    def depth(self) -> int:
        return self.id.count(".")

    def switch_key(self) -> tuple[str, str] | None:
        """The switch as (file, code)."""
        if not self.switch:
            return None
        if ":" in self.switch:
            prefix, code = self.switch.split(":", 1)
            return (CONTROL if prefix.startswith("control") else CTRL, code.strip())
        return (CTRL, self.switch.strip())


class GuiSchema:
    """The tree and the place of every command (see the module docstring)."""

    def __init__(self, data: dict, catalogs: dict[str, Catalog] | None = None) -> None:
        self.version = data.get("version", 1)
        self.nodes: dict[str, Node] = {}
        for item in data.get("nodes", []):
            node = Node(
                item["id"],
                item.get("title", item["id"]),
                item.get("parent", ""),
                item.get("switch", ""),
            )
            self.nodes[node.id] = node
        if UNSORTED not in self.nodes:
            self.nodes[UNSORTED] = Node(UNSORTED, "Unsorted")
        for node in self.nodes.values():
            if node.parent in self.nodes:
                self.nodes[node.parent].children.append(node.id)
        self.entries: dict[tuple[str, str], Entry] = {}
        for name, item in data.get("commands", {}).items():
            file, code = name.split(":", 1)
            node = item.get("node", UNSORTED)
            self.entries[(file, code)] = Entry(
                file=file,
                code=code,
                node=node if node in self.nodes else UNSORTED,
                level=item.get("level", "Standard"),
                solvers=tuple(item.get("solvers", [])),
                conditions=tuple(item.get("conditions", [])),
            )
        # commands of the catalogues the schema does not know yet: Unsorted
        for file, catalog in (catalogs or {}).items():
            for code in catalog.commands:
                if (file, code) not in self.entries:
                    self.entries[(file, code)] = Entry(file, code, UNSORTED, "Expert")
        self._by_node: dict[str, list[Entry]] = {}
        for entry in self.entries.values():
            self._by_node.setdefault(entry.node, []).append(entry)
        for entries in self._by_node.values():
            entries.sort(key=_order)

    @classmethod
    def load(cls, path: str | Path | None = None) -> GuiSchema:
        """The schema LAGOON comes with (or the file at ``path``)."""
        if path is None:
            return _load()
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), _catalogs())

    # ------------------------------------------------------------------ tree
    def roots(self) -> list[Node]:
        return [n for n in self.nodes.values() if not n.parent]

    def node(self, node_id: str) -> Node | None:
        return self.nodes.get(node_id)

    def walk(self) -> list[Node]:
        """Every node, parents before their children, in the tree's order."""
        out: list[Node] = []

        def visit(node: Node) -> None:
            out.append(node)
            for child in node.children:
                visit(self.nodes[child])

        for root in self.roots():
            visit(root)
        return out

    def title_path(self, node_id: str) -> str:
        """ "7 Waves › Wave generation"."""
        parts = []
        node = self.nodes.get(node_id)
        while node is not None:
            parts.append(node.title)
            node = self.nodes.get(node.parent)
        return " › ".join(reversed(parts))

    # --------------------------------------------------------------- commands
    def entry(self, file: str, code: str) -> Entry | None:
        return self.entries.get((file, code))

    def node_of(self, file: str, code: str) -> str:
        found = self.entries.get((file, code))
        return found.node if found is not None else UNSORTED

    def in_node(self, node_id: str) -> list[Entry]:
        """The node's own commands (not its children's), in file and number order."""
        return list(self._by_node.get(node_id, []))

    def switched_on(self, node_id: str, files) -> bool:
        """Whether a node with a switch is on: the switch command (of the node or a
        parent) given with a value other than 0. Nodes without a switch: on.
        ``files``: ctrl.txt and control.txt by name (or :class:`Given`)."""
        given = given_of(files)
        node = self.nodes.get(node_id)
        while node is not None:
            key = node.switch_key()
            if key is not None:
                if not given.value(*key):
                    return False
            node = self.nodes.get(node.parent)
        return True

    def switch_of(self, node_id: str) -> tuple[str, str] | None:
        """The switch that rules a node: its own or its nearest parent's."""
        node = self.nodes.get(node_id)
        while node is not None:
            key = node.switch_key()
            if key is not None:
                return key
            node = self.nodes.get(node.parent)
        return None

    def shown(self, node_id: str, files, solver: str = "", level: str = "Basic") -> list[Entry]:
        """The commands a node shows: those for the solver at the level, and every
        command already in a file. A node that is switched off shows its switch only
        (and what is in the files)."""
        given_files = given_of(files)
        on = self.switched_on(node_id, given_files)
        switch = self.switch_of(node_id)
        out = []
        for entry in self._by_node.get(node_id, []):
            if given_files.has(entry.file, entry.code):
                out.append(entry)
            elif not on:
                if switch == entry.key:
                    out.append(entry)
            elif entry.for_solver(solver) and entry.at_level(level):
                out.append(entry)
        return out

    def count_shown(self, node_id: str, files, solver: str = "", level: str = "Basic") -> int:
        """How many commands a node and its children show."""
        given_files = given_of(files)
        total = len(self.shown(node_id, given_files, solver, level))
        node = self.nodes.get(node_id)
        for child in node.children if node else []:
            total += self.count_shown(child, given_files, solver, level)
        return total

    def given(self, node_id: str, files) -> list[Entry]:
        """The node's commands that are in the files (what the node writes)."""
        given_files = given_of(files)
        return [e for e in self._by_node.get(node_id, []) if given_files.has(e.file, e.code)]


def _order(entry: Entry) -> tuple:
    letter, number = entry.code.split()
    return (0 if entry.file == CONTROL else 1, letter, int(number))


def _catalogs() -> dict[str, Catalog]:
    return {CTRL: Catalog.load("reef3d"), CONTROL: Catalog.load("divemesh")}


@cache
def _load() -> GuiSchema:
    try:
        data = json.loads(_SCHEMA.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    return GuiSchema(data, _catalogs())
