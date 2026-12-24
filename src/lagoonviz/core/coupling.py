# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Coupled runs: FNPF makes the waves of a CFD (or NHFLOW, or finer FNPF) model that
runs beside it in one MPI job (REEF3D's B 92 62), no Qt.

A coupled case is a folder with one case folder per model::

    pile_in_waves/
        fnpf/   control.txt, ctrl.txt    the waves over the whole length
        cfd/    control.txt, ctrl.txt    the part that needs the detail (B 92 62)
        run.sh                           the same start from a terminal

:func:`read_coupled` finds the models, their order in the mpirun command (REEF3D's app
numbers) and which one each takes its waves from; :func:`check_coupled` says whether
they fit together; :class:`CouplingSpec` makes such a case from an FNPF case and a box.
"""

from __future__ import annotations

import math
import re
import shlex
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from lagoonviz.core.data.controlfile import CONTROL, CTRL, ControlFile
from lagoonviz.core.input_check import Finding
from lagoonviz.core.scenarios.base import (
    COST,
    RULES,
    SOLVER_CODES,
    _line,
    _nice,
    _time,
    wavelength,
)

COUPLED = 62  # B 92: waves of an FNPF model in the same run
#: the modules that can take their waves from FNPF
RECEIVERS = ("CFD", "NHFLOW", "FNPF")


@dataclass
class Model:
    """One model of a coupled run: a case folder in the coupled case's folder."""

    name: str
    folder: Path
    solver: str
    processes: int
    ctrl: ControlFile
    #: x, y, z start and end (None: control.txt does not say)
    domain: tuple | None
    cells: tuple[int, int, int] | None
    #: the number of the model its waves come from (None: it makes its own)
    source: int | None = None

    @property
    def two_d(self) -> bool:
        return self.cells is not None and self.cells[1] == 1

    @property
    def dx(self) -> float | None:
        if self.domain is None or not self.cells:
            return None
        return (self.domain[1] - self.domain[0]) / self.cells[0]

    @property
    def end(self) -> float | None:
        """N 41 (None: not set)."""
        end = self.ctrl.value("N 41")
        return end if end is not None and 0 < end < 1e8 else None

    @property
    def zones(self) -> tuple[float, float]:
        """The lengths of the generation zone and the beach (B 96)."""
        if self.ctrl.int("B 98", 0) != 2:
            return 0.0, 0.0
        first = self.ctrl.value("B 96", 0.0) or 0.0
        last = self.ctrl.value("B 96", 0.0, 1) or 0.0
        return first, last if self.ctrl.int("B 99", 0) in (1, 2) else 0.0


@dataclass
class Coupled:
    """A coupled case: its models in the order of the mpirun command."""

    folder: Path
    models: list[Model] = field(default_factory=list)

    @property
    def main(self) -> Model:
        """The model a run is followed by: the last that takes its waves from another."""
        return [m for m in self.models if m.source is not None][-1]

    @property
    def processes(self) -> int:
        return sum(m.processes for m in self.models)

    @property
    def cell_count(self) -> int:
        return sum(math.prod(m.cells) for m in self.models if m.cells)

    @property
    def label(self) -> str:
        """The modules in words: "FNPF + CFD"."""
        return " + ".join(m.solver or "?" for m in self.models)

    def command(self, mpirun: str = "mpirun", flags="", reef3d: str = "REEF3D") -> str:
        """The mpirun command that starts all models side by side."""
        q = shlex.quote
        parts = [
            f"-np {m.processes} -wdir {q(m.folder.name)} {q(str(reef3d))}" for m in self.models
        ]
        return f"{q(str(mpirun))} {flags}" + " : ".join(parts)


def _model(folder: Path) -> Model:
    from lagoonviz.core.data.setup import read_setup

    setup = read_setup(folder)
    ctrl = setup.ctrl if setup.ctrl is not None else ControlFile(folder / CTRL)
    return Model(
        name=folder.name,
        folder=folder,
        solver=setup.solver,
        processes=max(ctrl.int("M 10", 1), 1),
        ctrl=ctrl,
        domain=tuple(setup.domain) if setup.domain is not None else None,
        cells=tuple(setup.cells) if setup.cells is not None else None,
    )


def _receives(ctrl: ControlFile) -> bool:
    return ctrl.int("B 92", 0) == COUPLED and ctrl.int("B 90", 0) > 0


def model_folders(folder: str | Path) -> list[Path]:
    """The case folders of a coupled case's folder; empty when it is none (quick: it
    reads the ctrl.txt of the folders in it, nothing else)."""
    folder = Path(folder).expanduser()
    if (folder / CTRL).exists():
        return []
    try:
        inside = sorted(p for p in folder.iterdir() if (p / CTRL).is_file())
    except OSError:
        return []
    if not 2 <= len(inside) <= 12:
        return []
    receivers = 0
    for path in inside:
        try:
            ctrl = ControlFile.read(path / CTRL)
        except OSError:
            return []
        if _receives(ctrl):
            receivers += 1
        elif ctrl.int("A 10", 6) != SOLVER_CODES["FNPF"]:
            return []  # a folder of cases, not of a coupled run's models
    return inside if 0 < receivers < len(inside) else []


def coupled_above(case: str | Path) -> Path | None:
    """The coupled case's folder a case is a model of (None: it runs on its own)."""
    case = Path(case).expanduser()
    return case.parent if case in model_folders(case.parent) else None


def _order_in_script(folder: Path, names: set[str]) -> list[str]:
    """The models' order in the mpirun command of the folder's run.sh, if it has one."""
    try:
        text = (folder / "run.sh").read_text(errors="replace")
    except OSError:
        return []
    found = [name.strip("'\"") for name in re.findall(r"-wdir\s+(\S+)", text)]
    return found if len(found) == len(names) and set(found) == names else []


def read_coupled(folder: str | Path) -> Coupled | None:
    """The coupled case in ``folder``; None when it is none.

    The order (REEF3D's app numbers, I 246) is that of the folder's run.sh; without
    one, the models that make their own waves first."""
    folder = Path(folder).expanduser()
    folders = model_folders(folder)
    if not folders:
        return None
    models = [_model(path) for path in folders]
    order = _order_in_script(folder, {m.name for m in models})
    if order:
        models.sort(key=lambda m: order.index(m.name))
    else:  # (then the receivers that are FNPF themselves: they can send on)
        models.sort(key=lambda m: (_receives(m.ctrl), m.solver != "FNPF", m.name))
    default = next(
        (n for n, m in enumerate(models) if m.solver == "FNPF" and not _receives(m.ctrl)), -1
    )
    for model in models:
        if _receives(model.ctrl):
            wanted = model.ctrl.int("I 246", -1)
            model.source = wanted if wanted >= 0 else default
    return Coupled(folder, models)


# ======================================================================== the check
def check_coupled(coupled: Coupled) -> list[Finding]:
    """Whether the models of a coupled case fit together: what REEF3D stops at
    ("error"), what is likely not meant ("warning"), hints ("note")."""
    found: list[Finding] = []
    models = coupled.models

    def add(level: str, model: Model, message: str) -> None:
        found.append(Finding(level, model.name, message))

    for number, model in enumerate(models):
        if model.source is None:
            if not any(m.source == number for m in models):
                add("warning", model, "no model takes its waves from it: it runs along for nothing")
            continue
        if model.solver not in RECEIVERS:
            add("error", model, f"{model.solver} cannot take its waves from FNPF (B 92 62)")
            continue
        if not 0 <= model.source < len(models):
            add("error", model, "there is no FNPF model to take the waves from (I 246)")
            continue
        source = models[model.source]
        if model.source == number or source.solver != "FNPF":
            add(
                "error",
                model,
                f"its waves are to come from {source.name} (I 246 {model.source}): it has to be "
                "another model, and an FNPF one",
            )
            continue
        _check_pair(add, source, model)
    return found


def _check_pair(add, source: Model, model: Model) -> None:
    ctrl = model.ctrl
    # ---- the time
    start = ctrl.value("I 241", 0.0) or 0.0
    if model.end is not None and source.end is not None and source.end < start + model.end:
        add(
            "warning",
            source,
            f"it ends at {source.end:g} s (N 41), {model.name} needs its waves until "
            f"{start + model.end:g} s: from then on the last state is held",
        )
    if start > 0 and ctrl.int("I 30", 0) != 1:
        add(
            "note",
            model,
            f"it starts at {start:g} s of {source.name} (I 241) from still water: I 30 1 starts "
            "it with the waves there",
        )
    # ---- the water
    shift = ctrl.value("I 233", 0.0) or 0.0
    here, there = ctrl.value("F 60"), source.ctrl.value("F 60")
    if here is not None and there is not None and abs(here + shift - there) > 1e-6:
        add(
            "error",
            model,
            f"still water at {here:g} m (F 60), at {there:g} m in {source.name}: the same level "
            "in both, or I 233 for the difference",
        )
    waves, theirs = ctrl.values("B 93"), source.ctrl.values("B 93")
    if waves and theirs and waves[:2] != theirs[:2]:
        add(
            "warning",
            model,
            f"B 93 {waves[0]:g} {waves[1]:g} here, {theirs[0]:g} {theirs[1]:g} in {source.name}: "
            f"the waves are {source.name}'s, these values size the zones and the time step",
        )
    if ctrl.int("B 98", 0) == 0:
        add("warning", model, "no wave generation (B 98): the waves do not get into it")
    # ---- the feedback
    if model.solver == "FNPF" and (ctrl.int("I 243", 0) or ctrl.values("I 244")):
        add("error", model, "I 243 and I 244 (feedback) are not available for an FNPF model")
    elif model.solver == "NHFLOW" and ctrl.values("I 244"):
        add("error", model, "I 244 (feedback of the surface) is available for CFD only")
    bodies = ctrl.int("X 10", 0) > 0
    if ctrl.int("I 243", 0) > 0:
        if not bodies:
            add("note", model, "I 243 without a floating body (X 10): it does nothing")
        elif source.ctrl.int("X 10", 0) == 0:
            add(
                "warning",
                model,
                f"I 243 is to move the body in {source.name}, which has none (X 10)",
            )
    if model.domain is None or source.domain is None:
        return
    _check_places(add, source, model)


def _in_source(model: Model, x: float, y: float) -> tuple[float, float]:
    """A point of a model in its source's coordinates (B 105, I 231, I 232)."""
    ctrl = model.ctrl
    angle = math.radians(ctrl.value("B 105", 0.0) or 0.0)
    x -= ctrl.value("B 105", 0.0, 1) or 0.0
    y -= ctrl.value("B 105", 0.0, 2) or 0.0
    return (
        x * math.cos(angle) + y * math.sin(angle) + (ctrl.value("I 231", 0.0) or 0.0),
        -x * math.sin(angle) + y * math.cos(angle) + (ctrl.value("I 232", 0.0) or 0.0),
    )


def _check_places(add, source: Model, model: Model) -> None:
    xs, xe, ys, ye = model.domain[:4]
    corners = [_in_source(model, x, y) for x in (xs, xe) for y in (ys, ye)]
    x0, x1 = min(c[0] for c in corners), max(c[0] for c in corners)
    y0, y1 = min(c[1] for c in corners), max(c[1] for c in corners)
    sx, ex, sy, ey = source.domain[:4]
    slack = 1e-6 * max(ex - sx, 1.0)
    if x0 < sx - slack or x1 > ex + slack:
        add(
            "error",
            model,
            f"it reaches from x {x0:g} to {x1:g} m, {source.name} only from {sx:g} to {ex:g} m",
        )
        return
    if not source.two_d and (y0 < sy - slack or y1 > ey + slack):
        add(
            "error",
            model,
            f"it reaches from y {y0:g} to {y1:g} m, {source.name} only from {sy:g} to {ey:g} m",
        )
    generation, beach = source.zones
    if x0 < sx + generation - slack:
        add(
            "warning",
            model,
            f"it starts at x {x0:g} m, inside {source.name}'s generation zone (to "
            f"{sx + generation:g} m): the waves are not free there yet",
        )
    if x1 > ex - beach + slack:
        add(
            "warning",
            model,
            f"it ends at x {x1:g} m, inside {source.name}'s beach (from {ex - beach:g} m), where "
            "the waves are taken out",
        )
    zone, end = model.zones
    if ctrl_waves(model) and zone <= 0 and model.ctrl.int("B 98", 0) == 2:
        if not model.ctrl.all("B 521") and not model.ctrl.all("B 108"):
            add("warning", model, "a generation zone of no length (B 96): no waves get in")
    if zone + end >= xe - xs:
        add(
            "error",
            model,
            f"its zones (B 96, {zone:g} and {end:g} m) fill its {xe - xs:g} m: nothing is left "
            "between them",
        )
    # ---- the box in which FNPF follows the CFD
    box = model.ctrl.values("I 244")
    if box and model.solver == "CFD":
        if box[0] < xs + zone - slack or box[1] > xe - end + slack:
            add(
                "warning",
                model,
                f"the feedback box (I 244, x {box[0]:g} to {box[1]:g} m) reaches into its zones, "
                f"where {source.name} drives it: x {xs + zone:g} to {xe - end:g} m is free",
            )
        if box[1] <= box[0]:
            add("error", model, "the feedback box (I 244) has no length")
    # ---- how well the waves are resolved
    length = _length(source)
    if length and source.dx and length / source.dx < RULES["cells_per_wavelength"]["FNPF"][0]:
        add(
            "warning",
            source,
            f"{length / source.dx:.0f} cells per wavelength: the waves lose height on their way",
        )


def ctrl_waves(model: Model) -> bool:
    return model.ctrl.int("B 90", 0) > 0


def _length(model: Model) -> float | None:
    """The (peak) wavelength of a model's own waves (B 93, F 60)."""
    period, level = model.ctrl.value("B 93", None, 1), model.ctrl.value("F 60")
    if not period or not level or model.domain is None:
        return None
    depth = level - model.domain[4]
    return wavelength(period, depth) if depth > 0 and period > 0 else None


# ======================================================================== making one
#: control.txt: what describes the bed and the structures, taken over from FNPF's
_BED = ("S ", "G ", "T ")


@dataclass
class CouplingSpec:
    """A CFD (or NHFLOW) box in an FNPF case: what :meth:`write` makes a coupled case of.

    Lengths in m, times in s, places in the FNPF case's coordinates (the box keeps
    them). Zeros are worked out: see :meth:`suggested`."""

    #: the FNPF case the waves come from
    fnpf: Path
    x_start: float = 0.0
    x_end: float = 0.0
    #: width of the box; 0: 2D (one cell across), as a 2D FNPF case is
    width: float = 0.0
    #: a 3D FNPF case: where the box starts across it
    y_start: float = 0.0
    solver: str = "CFD"
    cell: float = 0.0
    #: CFD: the air above the still water
    air: float = 0.0
    #: NHFLOW: layers in z
    layers: int = 10
    #: the relaxation zones at the box's two ends
    zone_in: float = 0.0
    zone_out: float = 0.0
    #: waves driven at the sides as well (a box narrower than the FNPF domain)
    side_zones: float = 0.0
    #: FNPF follows the CFD in the middle of the box: what it reflects gets out (CFD)
    two_way: bool = False
    #: the time of FNPF at which the box starts, with the waves there; 0: both from rest
    start: float = 0.0
    #: how long the box runs; 0: to the end of the FNPF case
    duration: float = 0.0
    processes: int = 1

    def __post_init__(self) -> None:
        self.fnpf = Path(self.fnpf).expanduser()
        self._source = _model(self.fnpf)
        if self._source.solver != "FNPF":
            raise ValueError(f"{self.fnpf.name} is a case for {self._source.solver}, not for FNPF")
        if self._source.domain is None or self._source.cells is None:
            raise ValueError(f"{self.fnpf.name}: control.txt does not say the domain (B 10, B 2)")
        if not self._source.ctrl.int("B 90", 0):
            raise ValueError(f"{self.fnpf.name} makes no waves (B 90)")
        if self._source.ctrl.value("F 60") is None:
            raise ValueError(f"{self.fnpf.name}: ctrl.txt does not say the still water level")

    @property
    def source(self) -> Model:
        return self._source

    @property
    def level(self) -> float:
        return float(self._source.ctrl.value("F 60"))

    @property
    def depth(self) -> float:
        return self.level - self._source.domain[4]

    @property
    def height(self) -> float:
        return float(self._source.ctrl.value("B 93", 0.0) or self._source.ctrl.value("B 91", 0.0))

    @property
    def wavelength(self) -> float:
        length = _length(self._source)
        if not length:  # a solitary wave (B 91: height, length)
            length = self._source.ctrl.value("B 91", 0.0, 1) or 4.0 * self.depth
        return length

    @property
    def period(self) -> float:
        return float(
            self._source.ctrl.value("B 93", 0.0, 1)
            or self.wavelength / math.sqrt(9.81 * self.depth)
        )

    def free(self) -> tuple[float, float]:
        """Where the FNPF waves are free: between its generation zone and its beach."""
        domain = self._source.domain
        generation, beach = self._source.zones
        return domain[0] + generation, domain[1] - beach

    # --------------------------------------------------------------- worked out
    def suggested(self) -> CouplingSpec:
        """The same with every value that is 0 worked out."""
        from dataclasses import replace

        length = self.wavelength
        low, high = self.free()
        across = self._source.domain[3] - self._source.domain[2]
        zone_in = self.zone_in or _nice(0.8 * length)
        zone_out = self.zone_out or _nice(1.0 * length)
        if self.x_end <= self.x_start:
            want = zone_in + zone_out + 1.5 * length
            middle = 0.5 * (low + high)
            half = 0.5 * min(want, high - low)
            x_start, x_end = _nice(middle - half, 3), _nice(middle + half, 3)
            if x_start < low or x_end > high:  # (the rounding took it over the edge)
                x_start, x_end = middle - half, middle + half
        else:
            x_start, x_end = self.x_start, self.x_end
        cell = self.cell
        if cell <= 0:
            flat = self.width <= 0 and self._source.two_d
            if self.solver == "CFD":
                low_h, high_h = RULES["cells_per_height"]
                low_l, high_l = RULES["cells_per_wavelength"]["CFD"]
                cell = min(
                    self.height / (high_h if flat else low_h), length / (high_l if flat else low_l)
                )
            else:
                cell = length / RULES["cells_per_wavelength"]["NHFLOW"][1]
            cell = _nice(cell)
        width = self.width
        if width <= 0 and not self._source.two_d:
            width = across
        return replace(
            self,
            x_start=x_start,
            x_end=x_end,
            width=width,
            cell=cell,
            air=self.air or _nice(max(3.0 * self.height, 0.4 * self.depth)),
            zone_in=zone_in,
            zone_out=zone_out,
            duration=self.duration or self._rest(),
        )

    def _rest(self) -> float:
        end = self._source.end or 20.0 * self.period
        return max(_nice(end - self.start, 4), 0.0)

    def grid(self) -> tuple[tuple[float, ...], tuple[int, int, int]]:
        """(domain, cells) of the box, a whole number of cells each way."""
        s = self.suggested()
        dx = s.cell
        nx = max(round((s.x_end - s.x_start) / dx), 1)
        ny = max(round(s.width / dx), 1) if s.width > 0 else 1
        y0 = s.y_start if s.width > 0 else self._source.domain[2]
        z0 = self._source.domain[4]
        if s.solver == "CFD":
            nz = max(round((self.level + s.air - z0) / dx), 1)
            top = z0 + nz * dx
        else:
            nz, top = max(s.layers, 1), self.level
        domain = (s.x_start, s.x_start + nx * dx, y0, y0 + ny * dx, z0, top)
        return tuple(round(v, 9) for v in domain), (nx, ny, nz)

    def feedback_box(self) -> tuple[float, float, float, float] | None:
        """I 244: the middle of the box, clear of its zones (None: one way)."""
        if not self.two_way:
            return None
        s = self.suggested()
        domain, _ = self.grid()
        x0, x1 = domain[0] + s.zone_in, domain[1] - s.zone_out
        gap = 0.05 * (x1 - x0)
        return (_nice(x0 + gap, 4), _nice(x1 - gap, 4), domain[2] - 1.0, domain[3] + 1.0)

    # --------------------------------------------------------------- the files
    def files(self) -> dict[str, str]:
        """The texts of the box's control.txt and ctrl.txt and of FNPF's ctrl.txt
        ("cfd/ctrl.txt": text, ...), run.sh among them."""
        s = self.suggested()
        name = self.model_name
        return {
            f"{name}/{CONTROL}": "\n".join(self._control(s)) + "\n",
            f"{name}/{CTRL}": "\n".join(self._ctrl(s)) + "\n",
            f"fnpf/{CTRL}": self._fnpf_ctrl(s),
            "run.sh": self._run_sh(s),
        }

    @property
    def model_name(self) -> str:
        return "cfd" if self.solver == "CFD" else "nhflow"

    def _taken_over(self) -> list[str]:
        """control.txt's lines of the bed and the structures of the FNPF case."""
        control = ControlFile.read(self.fnpf / CONTROL)
        return [line.text for line in control.entries() if (line.code or "").startswith(_BED)]

    def _control(self, s: CouplingSpec) -> list[str]:
        domain, cells = self.grid()
        lines = [
            f"// DIVEMesh input: the {s.solver} part of a coupled run, made by LAGOON",
            "// the same coordinates as in ../fnpf",
            _line("B 10", domain, "the domain [m]: x, y, z start and end"),
        ]
        if s.solver == "CFD":
            lines.append(_line("B 1", [s.cell], "cell size [m]: cubes"))
        else:
            lines.append(_line("B 2", cells, "cells along x and y, layers in z"))
        lines += [
            "// the sides of the domain",
            _line("C 11", [6], "x start: the waves of FNPF"),
            _line("C 12", [3], "y end: symmetry plane"),
            _line("C 13", [3], "y start: symmetry plane"),
            _line("C 14", [7], "x end: beach or the waves of FNPF"),
            _line("C 15", [21], "z start: the bed, a wall"),
            _line("C 16", [3], "z end: the top, open (symmetry plane)"),
        ]
        taken = self._taken_over()
        if taken:
            lines += ["// the bed and structures of the FNPF case", *taken]
        return [
            *lines,
            "// the run",
            _line("M 10", [s.processes], "processes"),
            _line("M 20", [2], "decomposition: improved rectangular"),
        ]

    def _ctrl(self, s: CouplingSpec) -> list[str]:
        domain, _ = self.grid()
        waves = self._source.ctrl
        lines = [
            f"// REEF3D input: the {s.solver} part of a coupled run, made by LAGOON",
            _line("A 10", [SOLVER_CODES[s.solver]], f"REEF3D::{s.solver}"),
            "// the waves: those of the FNPF model beside it (../fnpf)",
            _line("B 90", [1], "waves on"),
            _line("B 92", [COUPLED], "from the FNPF model in the same run"),
        ]
        if waves.values("B 93"):
            lines.append(_line("B 93", waves.values("B 93")[:2], "wave height [m], period [s]"))
        lines += [
            _line("B 98", [2], "generation: relaxation zone"),
        ]
        sides = s.side_zones if s.width > 0 else 0.0
        if sides > 0 or s.two_way:
            # the waves of FNPF at the far end too: what passes the box goes on outside
            lines += [
                _line("B 99", [0], "no beach: the far end is driven by FNPF as well"),
                _line("B 96", [s.zone_in, 0.0], "length of the generation zone [m]"),
                _line("B 520", [1, 1, 1], "zone 1: relaxation to FNPF"),
                _line("B 521", [1, 2, 0.0, 0.0, s.zone_out], "along x end, its length [m]"),
            ]
            if sides > 0:
                lines += [
                    _line("B 520", [2, 1, 1], "zone 2: relaxation to FNPF"),
                    _line("B 521", [2, 3, 0.0, 0.0, sides], "along y start, its width [m]"),
                    _line("B 520", [3, 1, 1], "zone 3: relaxation to FNPF"),
                    _line("B 521", [3, 4, 0.0, 0.0, sides], "along y end, its width [m]"),
                ]
        else:
            lines += [
                _line("B 99", [2 if s.solver == "CFD" else 1], "numerical beach"),
                _line("B 96", [s.zone_in, s.zone_out], "generation zone and beach [m]"),
            ]
        if s.start > 0:
            lines += [
                _line("I 241", [s.start], "it starts at this time of FNPF [s]"),
                _line("I 30", [1], "with the waves that are there then"),
            ]
        box = self.feedback_box()
        if box is not None:
            lines += [
                "// the way back: FNPF follows the CFD in this box",
                _line("I 242", [1], "linear in time: the shorter lag"),
                _line("I 244", [_nice(v, 6) for v in box], "x start, end, y start, end [m]"),
                _line("I 245", [_nice(0.15 * (box[1] - box[0]))], "the width of its edge [m]"),
            ]
        lines += [
            "// the water",
            _line("F 60", [self.level], "still water level [m]"),
            _line("W 22", [-9.81], "gravity [m/s²]"),
        ]
        if s.solver == "CFD":
            lines += [
                _line("I 12", [1], "start with the hydrostatic pressure"),
                _line("B 50", [0.0001], "wall roughness ks [m]"),
            ]
        volume, surface = _nice(self.period / 4.0), _nice(self.period / 20.0)
        lines += [
            "// time",
            _line("N 41", [s.duration], "simulated time [s]"),
            _line("N 47", [RULES["courant"][s.solver]], "Courant number of the time step"),
            "// output",
            _line("P 10", [1], "3D output (VTU)"),
            _line("P 30", [volume], "3D output every … s"),
            _line("P 180", [1], "free surface output"),
            _line("P 182", [surface], "free surface output every … s"),
        ]
        free = (domain[0] + s.zone_in, domain[1] - s.zone_out)
        y = 0.5 * (domain[2] + domain[3])
        lines += [
            _line("P 51", [_nice(x, 5), _nice(y, 5)], "wave gauge at x, y [m]")
            for x in self.gauges(free)
        ]
        return [*lines, "// the run", _line("M 10", [s.processes], "processes")]

    @staticmethod
    def gauges(free: tuple[float, float]) -> list[float]:
        """The same places in both models: to see that the waves are the same."""
        return [free[0] + f * (free[1] - free[0]) for f in (0.15, 0.5, 0.85)]

    def _fnpf_ctrl(self, s: CouplingSpec) -> str:
        """FNPF's ctrl.txt: long enough for the box, with gauges where the box has its."""
        ctrl = self._source.ctrl.copy()
        needed = s.start + s.duration + 1.25 * self.period
        if (ctrl.value("N 41", 0.0) or 0.0) < needed:
            ctrl.set("N 41", [_nice(needed, 4)])
        domain, _ = self.grid()
        free = (domain[0] + s.zone_in, domain[1] - s.zone_out)
        source = self._source.domain
        y = 0.5 * (source[2] + source[3]) if self._source.two_d else 0.5 * (domain[2] + domain[3])
        there = {tuple(v[:2]) for v in ctrl.all("P 51") if len(v) >= 2}
        for x in self.gauges(free):
            place = (_nice(x, 5), _nice(y, 5))
            if place not in there:
                ctrl.add("P 51", place)
        return ctrl.text()

    def _run_sh(self, s: CouplingSpec) -> str:
        name = self.model_name
        return "\n".join(
            [
                "#!/bin/sh",
                "# a coupled run (B 92 62): the models run side by side in one MPI job",
                "set -e",
                'cd "$(dirname "$0")"',
                "(cd fnpf && DiveMESH > divemesh.log)",
                f"(cd {name} && DiveMESH > divemesh.log)",
                f"mpirun -np {self._source.processes} -wdir fnpf REEF3D : "
                f"-np {s.processes} -wdir {name} REEF3D > run.log 2>&1",
                "",
            ]
        )

    def write(self, folder: str | Path) -> Path:
        """Make the coupled case in ``folder`` (new or empty of its files): the FNPF
        case's input files copied into fnpf/, the box beside it. The FNPF case itself
        stays as it is."""
        folder = Path(folder).expanduser()
        name = self.model_name
        taken = [n for n in ("fnpf", name, CTRL, CONTROL) if (folder / n).exists()]
        if taken:
            raise FileExistsError(f"{folder} has {' and '.join(taken)} already")
        errors = [f for f in self.findings() if f.level == "error"]
        if errors:
            raise ValueError("; ".join(f"{f.where}: {f.message}" for f in errors))
        texts = self.files()
        for sub in ("fnpf", name):
            (folder / sub).mkdir(parents=True)
        for path in _input_files(self.fnpf):
            shutil.copy2(path, folder / "fnpf" / path.name)
            if path.name not in (CTRL, CONTROL) and path.suffix.lower() in (".dat", ".stl"):
                shutil.copy2(path, folder / name / path.name)  # geo.dat, solid.stl
        for where, text in texts.items():
            (folder / where).write_text(text)
        (folder / "run.sh").chmod(0o755)
        return folder

    # --------------------------------------------------------------- the check
    def models(self) -> Coupled:
        """The two models as they will be, for the check."""
        s = self.suggested()
        texts = self.files()

        def ctrl(where: str) -> ControlFile:
            return ControlFile(self.fnpf / CTRL, texts[f"{where}/{CTRL}"])

        fnpf = Model(
            "fnpf",
            self.fnpf,
            "FNPF",
            self._source.processes,
            ctrl("fnpf"),
            self._source.domain,
            self._source.cells,
        )
        domain, cells = self.grid()
        box = Model(
            self.model_name,
            self.fnpf,
            s.solver,
            s.processes,
            ctrl(self.model_name),
            domain,
            cells,
            source=0,
        )
        return Coupled(self.fnpf, [fnpf, box])

    def facts(self) -> list[tuple[str, str]]:
        """What it works out, as (name, text) for a table."""
        s = self.suggested()
        domain, cells = self.grid()
        count = math.prod(cells)
        speed = self.wavelength / self.period
        if s.solver == "CFD":
            speed = math.pi * self.height / self.period + math.sqrt(9.81 * s.cell)
        steps = math.ceil(s.duration * speed / (RULES["courant"][s.solver] * s.cell))
        seconds = count * steps * COST[s.solver] / max(s.processes, 1)
        source = self._source
        waves = source.ctrl.values("B 93")
        low, high = self.free()
        facts = [
            (
                "Waves",
                (f"H {self.height:g} m, T {self.period:g} s, " if waves else "")
                + f"L {self.wavelength:.3g} m in {self.depth:g} m of water",
            ),
            ("Free in FNPF", f"x {low:.4g} to {high:.4g} m"),
            (
                f"{s.solver} box",
                f"x {domain[0]:.4g} to {domain[1]:.4g} m, "
                + (f"{domain[3] - domain[2]:.3g} m wide" if cells[1] > 1 else "2D")
                + (f", up to z {domain[5]:.3g} m" if s.solver == "CFD" else ""),
            ),
            (
                "Its zones",
                f"{s.zone_in:.3g} m where the waves come in, {s.zone_out:.3g} m at the end",
            ),
            ("Grid", f"{cells[0]} × {cells[1]} × {cells[2]} = {count:,} cells of {s.cell:.3g} m"),
        ]
        if self.height > 0:
            facts.append(("Cells over the wave height", f"{self.height / s.cell:.1f}"))
        needed = s.start + s.duration + 1.25 * self.period
        longer = (source.end or 0.0) < needed
        facts += [
            ("Time", f"{s.duration:.4g} s in about {steps:,} time steps"),
            (
                "FNPF",
                f"{math.prod(source.cells):,} cells"
                + (
                    f"; runs to {_nice(needed, 4):g} s instead of {source.end or 0:g} s"
                    if longer
                    else ""
                ),
            ),
            ("Processes", f"{source.processes} for FNPF and {s.processes} for {s.solver}"),
            ("Run time", f"roughly {_time(seconds)}"),
        ]
        return facts

    def findings(self) -> list[Finding]:
        """What does not fit, before anything is written."""
        s = self.suggested()
        found = check_coupled(self.models())
        name = self.model_name
        free = s.x_end - s.x_start - s.zone_in - s.zone_out
        if 0 < free < 0.5 * self.wavelength:
            found.append(
                Finding(
                    "warning",
                    name,
                    f"{free:.3g} m between its zones, less than half a wavelength "
                    f"({self.wavelength:.3g} m)",
                )
            )
        if s.zone_in < 0.5 * self.wavelength:
            found.append(
                Finding(
                    "warning",
                    name,
                    f"a generation zone of {s.zone_in:.3g} m: 0.8 wavelengths "
                    f"({0.8 * self.wavelength:.3g} m) or more let the waves in well",
                )
            )
        if s.solver == "CFD" and self.height > 0:
            low = RULES["cells_per_height"][0]
            if self.height / s.cell < low - 0.01:
                found.append(
                    Finding(
                        "warning",
                        name,
                        f"{self.height / s.cell:.1f} cells over the wave height: at least {low}",
                    )
                )
        if s.two_way and s.solver != "CFD":
            found.append(Finding("error", name, "the way back to FNPF is available for CFD only"))
        if not self._source.two_d and s.width > 0:
            across = self._source.domain[3] - self._source.domain[2]
            if s.width < across - s.cell and s.side_zones <= 0:
                found.append(
                    Finding(
                        "note",
                        name,
                        "its sides are symmetry planes inside the FNPF domain: right for waves "
                        "along x; for others, drive the sides as well",
                    )
                )
        return found


def _input_files(folder: Path) -> list[Path]:
    """A case's input files: the files beside control.txt, without logs and scripts."""
    skip = {".log", ".sh", ".out", ".vtu", ".vtp", ".pvtu", ".pvtp"}
    return sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() not in skip and not p.name.startswith(".")
    )


__all__ = [
    "COUPLED",
    "Coupled",
    "CouplingSpec",
    "Model",
    "check_coupled",
    "coupled_above",
    "model_folders",
    "read_coupled",
]
