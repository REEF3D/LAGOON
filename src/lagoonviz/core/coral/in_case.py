# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A case's coral.txt against the REEF3D case around it (no Qt).

:func:`check_coral_case` says before a run what a coupled run (Z 40 1) stops at or
takes otherwise than it looks: coral.txt itself (read by CORAL when the program is
there, else by the parts editor's checks), and how it fits ctrl.txt: the floating
bodies that CORAL drives (``fluid_body``), their hulls, masses and places, the still
water level, gravity and density, what REEF3D's coupling does not go together with.
The rules are REEF3D's own (coral/reef3d, coral/io/coral_coupling.cpp,
fnpf_6DOF_external.cpp)::

    for finding in check_coral_case(setup): finding.level, finding.where, finding.message

The Run mode does not start a case with an error, so an "error" is only what REEF3D or
CORAL stops at for certain; what LAGOON's own catalog of CORAL's keywords finds, which
can be older than CORAL, and what runs on with other loads than meant, is a "warning".
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from lagoonviz.core.coral.base import MARK, Finding, is_absolute
from lagoonviz.core.coral.statements import Item, number

FILE = "coral.txt"
#: how long CORAL may take to read a model here (s): a large one is then left to the run
PATIENCE = 6.0
#: the items whose loads need the water's level and motion
WATER = ("morison", "strip_member", "slam")
#: files an item writes, not reads
WRITES = ("statistics", "output", "cable_fatigue_output")
#: the DOFs a 2D run (x-z) has: surge, heave, pitch
PLANE = (0, 2, 4)
DOFS = ("surge", "sway", "heave", "roll", "pitch", "yaw")


def check_coral_case(setup, executable=None) -> list[Finding]:
    """The findings for a :class:`~lagoonviz.core.data.setup.CaseSetup` (module doc)."""
    from lagoonviz.core.coral import read
    from lagoonviz.core.coral.parts import Parts

    ctrl = _Last(setup.ctrl)
    on = bool(ctrl) and ctrl.int("Z 40", 0) > 0
    path = setup.path / FILE
    if not path.is_file():
        return [Finding("error", "Z 40", f"missing: {FILE}, REEF3D stops")] if on else []
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        model = read(text)
        if not isinstance(model, Parts):  # (the builder's own line kept as a comment: its place)
            text = "\n".join("#" if s.startswith(MARK) else s for s in text.splitlines())
        parts = Parts.from_text(text)
    except (ValueError, KeyError, TypeError) as error:
        return [Finding("error", FILE, f"LAGOON cannot read it: {error}")]
    if not on:
        if ctrl and parts.uses_reef3d():
            return [Finding("warning", FILE, "not read: Z 40 is not on in ctrl.txt (Z 40 1)")]
        return []
    found = _itself(parts, setup.path, executable)
    found += check_fit(parts, setup)
    return found


# ---------------------------------------------------------------- coral.txt itself
def _itself(parts, folder: Path, executable) -> list[Finding]:
    """What is wrong in coral.txt: CORAL's word when the program is there (it knows its
    own keywords best), else that of LAGOON's catalog of them."""
    from lagoonviz.core.coral.run import find_coral

    own = _own(parts, folder)
    program = find_coral(executable)
    if program is None:
        return own
    stamp = program.stat().st_mtime_ns
    said = _coral_reads(parts.text(), str(folder), str(program), stamp, _stamps(parts, folder))
    if said.ok:  # what LAGOON alone finds strange is then a typo CORAL passes over
        return [f for f in own if "missing:" not in f.message]
    if "took longer" in said.message or "not be started" in said.message:
        return own
    where = _at(parts.items()[said.item].line) if said.item >= 0 else FILE
    if "unknown keyword" in said.message or "unknown word" in said.message:
        text = f"CORAL stops here: {said.message} (or this CORAL is older than REEF3D's)"
        return [Finding("warning", where, text)]
    return [Finding("error", where, f"CORAL stops here: {said.message}")]


def _own(parts, folder: Path) -> list[Finding]:
    """What LAGOON's catalog of the keywords finds, and the files that are not there."""
    found = []
    for finding in parts.check():
        if finding.level == "note":
            continue
        word, _, line = finding.where.partition(" ")
        where = _at(int(line)) if word == "line" and line.isdigit() else FILE
        found.append(Finding("warning", where, finding.message))
    for item in parts.items():
        for name in _reads(item):
            if not (Path(name) if is_absolute(name) else folder / name).is_file():
                found.append(Finding("warning", _at(item.line), f"missing: the file {name}"))
    return found


@lru_cache(maxsize=64)
def _coral_reads(text: str, folder: str, program: str, _program_stamp: int, _file_stamps: tuple):
    """CORAL's word on a text (kept: the check is asked again and again)."""
    from lagoonviz.core.coral.parts import Parts
    from lagoonviz.core.coral.run import read_parts

    return read_parts(Parts.from_text(text), program, files=folder, timeout=PATIENCE)


def _stamps(parts, folder: Path) -> tuple:
    found = []
    for name in parts.files():
        path = Path(name) if is_absolute(name) else folder / name
        try:
            found.append((name, path.stat().st_mtime_ns))
        except OSError:
            found.append((name, 0))
    return tuple(found)


def _reads(item: Item) -> list[str]:
    from lagoonviz.core.coral.parts import _file_words

    if item.keyword in WRITES or item.option("wamit"):  # (a WAMIT root: several files)
        return []
    return [item.words[i] for i in _file_words(item)]


def _at(line: int) -> str:
    return f"{FILE}:{line}" if line else FILE


# ---------------------------------------------------------------- with ctrl.txt
class _Last:
    """ctrl.txt as REEF3D has it after reading: of a command given twice the last line
    (the set-up's own look at a file takes the first, the one it edits)."""

    def __init__(self, ctrl):
        self.ctrl = ctrl

    def __bool__(self) -> bool:
        return bool(self.ctrl)

    def all(self, code: str) -> list[list[float]]:
        return self.ctrl.all(code)

    def values(self, code: str) -> list[float] | None:
        lines = self.ctrl.all(code)
        return lines[-1] if lines else None

    def value(self, code: str, default: float | None = None) -> float | None:
        values = self.values(code)
        return values[0] if values else default

    def int(self, code: str, default: int = 0) -> int:
        value = self.value(code)
        return default if value is None else round(value)


class _Driven:
    """A ``fluid_body`` or ``fluid_member`` line: which 6DOF body it takes."""

    def __init__(self, item: Item, n: int):
        given = item.option("n")
        self.item = item
        self.body = item.name if item.keyword == "fluid_body" else ""
        self.n = int(float(given[0])) if given and number(given[0]) else n
        self.one_way = item.keyword == "fluid_member" or item.find("one_way") >= 0
        self.own_mass = item.find("own_mass") >= 0
        self.at = _at(item.line)


def check_fit(parts, setup) -> list[Finding]:
    """How the parts of a coral.txt fit the ctrl.txt and the hulls of a case set-up."""
    from lagoonviz.core.data.hulls import bodies

    ctrl, solver = _Last(setup.ctrl), setup.solver
    items = [item for item in parts.items() if item.words]
    of: dict[str, list[Item]] = {}
    for item in items:
        of.setdefault(item.keyword, []).append(item)
    driven: list[_Driven] = []
    for item in items:  # (numbered as they come, unless n is given)
        if item.keyword in ("fluid_body", "fluid_member"):
            driven.append(_Driven(item, len(driven)))
    found: list[Finding] = []

    def add(level: str, where: str, message: str) -> None:
        found.append(Finding(level, where, message))

    count = bodies(ctrl)
    if driven:
        _bodies(add, driven, count, ctrl, solver)
        _places(add, driven, of, parts, setup)
        _held(add, driven, items, setup)
    for item in of.get("fluid_sheet", []):
        _sheet(add, item, ctrl, solver, count, bool(driven))
    for item in of.get("skirt_loss", []):
        if solver == "FNPF" and item.find("reaction") >= 0:
            for code, what in (("G 1", "mesh refinement"), ("A 380", "ice")):
                if ctrl.int(code, 0) > 0:
                    add("error", _at(item.line), f"'reaction' not with {what} ({code}): stops")
    _water(add, of, parts, setup, bool(driven))
    _inside(add, parts, setup)
    return found


def _bodies(add, driven, count: int, ctrl, solver: str) -> None:
    """The bodies CORAL takes against those REEF3D has."""
    if count == 0:
        add(
            "warning",
            driven[0].at,
            f"{driven[0].item.keyword} takes a floating body of REEF3D, and X 10 is off: no "
            "water force on it",
        )
        return
    has = "one floating body" if count == 1 else f"{count} floating bodies"
    for one in driven:
        if not 0 <= one.n < count:
            add("warning", one.at, f"it takes body {one.n} (n), REEF3D has {has} (X 20), from 0 on")
    taken = {one.n for one in driven if 0 <= one.n < count}
    if solver == "FNPF":
        left = [n for n in range(count) if n not in taken]
        if taken and left:
            add(
                "error",
                "X 20",
                f"REEF3D stops: CORAL has to take all {count} floating bodies or none; no "
                f"fluid_body with n {', '.join(map(str, left))}",
            )
        if taken and ctrl.int("A 310", 3) == 5:
            add("error", "A 310", "5 (theta-Robin) not with bodies that CORAL drives: A 310 3 or 4")
    if any(not one.one_way for one in driven):
        for code, what, instead in (
            ("X 310", "mooring", "mooring lines"),
            ("X 500", "PTO", "pto"),
        ):
            if ctrl.all(code):
                text = f"not used: CORAL moves the body, its {what} is {instead} in coral.txt"
                add("warning", code, text)


def _places(add, driven, of, parts, setup) -> None:
    """Where CORAL's bodies start and what they weigh, against REEF3D's."""
    from lagoonviz.core.data.hulls import read_hulls

    ctrl = _Last(setup.ctrl)
    origin = np.asarray(parts._origin(), float)
    given = ctrl.values("X 23")
    mass = ctrl.value("X 22")
    hulls = {hull.n: hull for hull in read_hulls(setup.path, ctrl)}
    bodies = {item.name: item for item in of.get("body", [])}
    pose = "initial_pose" in of
    two_way = [one for one in driven if one.body and not one.one_way]
    if given and len(given) >= 3 and len(two_way) > 1:
        add(
            "warning",
            "X 23",
            f"REEF3D takes this centre of gravity for each of the {len(two_way)} bodies, and hangs "
            "every hull on it: without X 23 each hull has its own",
        )
        return
    for one in two_way:
        body = bodies.get(one.body)
        if body is None:
            continue
        own = _number(body, "mass")
        if one.own_mass and mass and own and abs(own - mass) > 1e-3 * mass:
            add(
                "warning",
                _at(body.line),
                f"{one.body}: mass {own:g} kg here (own_mass), {mass:g} kg in ctrl.txt (X 22)",
            )
        hull = hulls.get(one.n)
        if given and len(given) >= 3:
            there, source = np.asarray(given[:3], float), "X 23"
        elif hull is not None and hull.centre is not None:
            there, source = hull.centre, f"of {hull.file}"
        else:
            continue
        cog = _vector(body, "cog")
        if cog is None or pose:
            continue
        here = origin + cog + (_vector(body, "offset") if body.find("offset") >= 0 else 0.0)
        gap = np.asarray(here - there, float)
        if setup.two_d:
            gap[1] = 0.0
        apart = float(np.linalg.norm(gap))
        size = hull.size if hull is not None else 0.0
        if apart > max(2e-3, 2e-3 * size):
            add(
                "warning",
                _at(body.line),
                f"{one.body} starts at {_point(here)}, REEF3D's centre of gravity ({source}) is "
                f"{_point(there)}, {apart:.3g} m away: the hull starts moved by that (cog, and "
                "origin of fluid_coupling)",
            )


def _held(add, driven, items, setup) -> None:
    """DOFs that X 11 fixes: CORAL moves the body, so its joints have to hold them."""
    fixed = _Last(setup.ctrl).values("X 11")
    if not fixed or len(fixed) < 6 or setup.solver != "FNPF":
        return
    dofs = [d for d in (PLANE if setup.two_d else range(6)) if fixed[d] == 0]
    if not dofs:
        return
    jointed = {w for item in items if item.keyword == "joint" for w in item.words[3:5]}
    for one in driven:
        if one.body and not one.one_way and one.body not in jointed:
            add(
                "warning",
                "X 11",
                f"it does not hold {one.body}: CORAL moves the body, and no joint there fixes its "
                f"{', '.join(DOFS[d] for d in dofs)}; their added mass is left out too",
            )


def _sheet(add, item: Item, ctrl, solver: str, count: int, driven: bool) -> None:
    where = _at(item.line)
    if solver != "FNPF":
        add(
            "warning",
            where,
            "fluid_sheet is coupled with FNPF only: hydrostatic pressure and added mass here",
        )
        return
    reasons = (
        (ctrl.int("A 310", 3) not in (3, 4), "a time scheme other than A 310 3 or 4"),
        (ctrl.int("G 1", 0) > 0, "mesh refinement (G 1)"),
        (count > 0, "floating bodies (X 10)"),
        (ctrl.int("A 380", 0) > 0, "ice (A 380)"),
        (driven, "fluid_body and fluid_member"),
    )
    for wrong, what in reasons:
        if wrong:
            add("error", where, f"REEF3D stops: fluid_sheet not with {what}")


def _water(add, of, parts, setup, driven: bool) -> None:
    """The still water level, the waves, density and gravity on both sides."""
    ctrl = _Last(setup.ctrl)
    dynamic = [item for item in of.get("mooring", []) if item.position(2) == "dynamic"]
    wet = [*dynamic, *(item for k in WATER for item in of.get(k, []))]
    kinematics = "fluid_kinematics" in of
    level = ctrl.value("F 60")
    if wet and not kinematics:
        z = parts._origin()[2]
        if driven and level is not None and abs(level - z) > 1e-6 * max(1.0, abs(level)):
            add(
                "warning",
                _at(wet[0].line),
                f"the still water (F 60 {level:g}) is at z = {level - z:g} in CORAL's frame, where "
                "its lines and members take the water at z = 0: fluid_coupling origin 0 0 "
                f"{level:g}, or fluid_kinematics",
            )
        elif setup.waves:
            own = any(item.variant not in ("depth", "ramp", "") for item in of.get("waves", []))
            add(
                "warning" if own else "note",
                _at(wet[0].line),
                f"{wet[0].keyword} {wet[0].name}: in "
                + ("the waves of coral.txt" if own else "still water")
                + ", not REEF3D's waves: fluid_kinematics takes those",
            )
    if wet:
        rho = of.get("rho")
        here = 1025.0
        if rho and len(rho[-1].words) > 1 and number(rho[-1].words[1]):
            here = float(rho[-1].words[1])
        there = ctrl.value("W 1") or 998.2
        if abs(here - there) > 0.01 * there:
            add(
                "warning" if abs(here - there) > 0.05 * there else "note",
                _at(rho[-1].line) if rho else FILE,
                f"the water weighs {here:g} kg/m³ in coral.txt (rho), {there:g} in ctrl.txt (W 1)",
            )
    if driven:
        gravity = of.get("gravity")
        here = [0.0, 0.0, -9.81]
        if gravity:
            words = gravity[-1].words[1:4]
            here = [float(w) for w in words] if all(map(number, words)) else [0.0, 0.0, 0.0]
            here = here if len(here) == 3 else [0.0, 0.0, 0.0]
        there = [ctrl.value(f"W {c}") or 0.0 for c in (20, 21, 22)]
        if math.dist(here, there) > 1e-6 * max(1.0, math.hypot(*there)):
            add(
                "warning",
                _at(gravity[-1].line) if gravity else "W 22",
                f"gravity {_point(here)} m/s² in CORAL, {_point(there)} in ctrl.txt (W 20 - 22)",
            )


def _inside(add, parts, setup) -> None:
    """The structure stands in REEF3D's domain (a forgotten origin of fluid_coupling)."""
    from lagoonviz.core.coral.drawing import draw_parts

    if setup.domain is None or not parts.uses_reef3d():
        return
    text = "\n".join(line for line in parts.lines if not line.lstrip().startswith("shape"))
    try:
        segments, _label = draw_parts(text, setup.water_level, setup.path, 1.0)
    except (ValueError, KeyError, TypeError, OSError):
        return
    if not segments:
        return
    points = np.concatenate([s.reshape(-1, 3) for s in segments.values()])
    low, high = points.min(axis=0), points.max(axis=0)
    xs, xe, ys, ye, zs, _ze = setup.domain
    out = [
        f"{axis} {a:.6g} to {b:.6g}, the domain {c:.6g} to {d:.6g}"
        for axis, a, b, c, d in (("x", low[0], high[0], xs, xe), ("y", low[1], high[1], ys, ye))
        if b < c or a > d
    ]
    if high[2] < zs:
        out.append(f"z up to {high[2]:.6g}, below the bottom {zs:.6g}")
    elif setup.water_level is not None and low[2] > setup.water_level + (setup.water_level - zs):
        out.append(f"z from {low[2]:.6g}, high above the still water {setup.water_level:.6g}")
    if out:
        add(
            "warning",
            "fluid_coupling",
            f"the structure is outside of REEF3D's domain ({'; '.join(out)}): origin of "
            "fluid_coupling says where CORAL's (0, 0, 0) is in it",
        )


# ---------------------------------------------------------------- helpers
def _number(item: Item, key: str) -> float | None:
    values = item.option(key)
    return float(values[0]) if values and number(values[0]) else None


def _vector(item: Item, key: str) -> np.ndarray | None:
    values = item.option(key)
    if values and len(values) >= 3 and all(number(v) for v in values[:3]):
        return np.asarray([float(v) for v in values[:3]])
    return None


def _point(x) -> str:
    return "(" + ", ".join(f"{float(v):.6g}" for v in x) + ")"
