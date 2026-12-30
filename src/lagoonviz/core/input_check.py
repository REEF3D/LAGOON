# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Check a case's input before a run: ctrl.txt and control.txt together, the grid
DIVEMesh made for them, and what the run will cost (no Qt).

    report = check_case(case_dir)
    for problem in report.problems: problem.level, problem.where, problem.message
    report.facts   # [(name, text)]: cells, cells per process, time per iteration ...

What REEF3D or DIVEMesh would stop at comes first ("error"), then what is likely
not meant ("warning"), then hints ("note"). Each file's commands are checked with
the command catalog (unknown commands, missing values); across the files: the
number of processes (M 10) in both and the grid files DIVEMesh wrote for them, a
grid older than control.txt, no 3D output, no end. The cost comes from the grid
and, when the last run in the folder had the same grid, from that run's log.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from lagoonviz.core.data.controlfile import CONTROL, CTRL, Catalog
from lagoonviz.core.run_monitor import duration, read_tail

GRID_FOLDER = "DIVEMesh_Grid"
#: cells per process below which communication dominates, above which a step is slow
FEW_CELLS, MANY_CELLS = 5_000, 3_000_000
LEVELS = ("error", "warning", "note")


@dataclass
class Finding:
    level: str  # "error", "warning" or "note"
    where: str  # "ctrl.txt:12", "control.txt", "DIVEMesh_Grid", ...
    message: str


@dataclass
class InputReport:
    case_dir: Path
    solver: str = ""
    problems: list[Finding] = field(default_factory=list)
    facts: list[tuple[str, str]] = field(default_factory=list)

    @property
    def errors(self) -> list[Finding]:
        return [p for p in self.problems if p.level == "error"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        counts = {level: sum(p.level == level for p in self.problems) for level in LEVELS}
        if not self.problems:
            return "No problems found"
        parts = [f"{n} {level}{'s' if n != 1 else ''}" for level, n in counts.items() if n]
        return ", ".join(parts)

    def text(self) -> str:
        lines = [f"Input check of {self.case_dir}: {self.summary()}"]
        for problem in self.problems:
            lines.append(f"  {problem.level:7s} {problem.where}: {problem.message}")
        if self.facts:
            lines.append("")
            lines += [f"  {name}: {value}" for name, value in self.facts]
        return "\n".join(lines)


def _grid_files(case_dir: Path) -> dict[int, Path]:
    """DIVEMesh's grid file of each process (grid-000001.dat: process 1)."""
    folder = case_dir / GRID_FOLDER
    if not folder.is_dir():
        return {}
    found = {}
    for path in folder.glob("grid-*.dat"):
        number = path.stem[5:]
        if number.isdigit():
            found[int(number)] = path
    return found


def check_case(case_dir: str | Path) -> InputReport:
    """Check the input files of a case folder (see the module docstring)."""
    from lagoonviz.core.data.setup import read_setup

    case_dir = Path(case_dir).expanduser()
    report = InputReport(case_dir)
    add = report.problems.append
    has_ctrl, has_control = (case_dir / CTRL).is_file(), (case_dir / CONTROL).is_file()
    if not has_ctrl:
        add(Finding("error", CTRL, "missing: REEF3D needs it"))
    if not has_control:
        add(Finding("error", CONTROL, "missing: DIVEMesh needs it to make the grid"))
    if not (has_ctrl or has_control):
        return report
    setup = read_setup(case_dir)
    report.solver = setup.solver
    ctrl, control = setup.ctrl, setup.control

    # each file on its own: what the catalog knows
    for name, file, catalog in (
        (CTRL, ctrl, Catalog.load("reef3d")),
        (CONTROL, control, Catalog.load("divemesh")),
    ):
        if not file:
            continue
        for problem in catalog.check(file, report.solver if name == CTRL else ""):
            where = f"{name}:{problem.line}" if problem.line else name
            add(Finding(problem.level, where, problem.message))

    # the processes: the same in both files, and DIVEMesh's grid for each
    ranks_reef3d = ctrl.int("M 10", 1) if has_ctrl else None
    ranks_divemesh = control.int("M 10", 1) if has_control else None
    if ranks_reef3d is not None and ranks_divemesh is not None and ranks_reef3d != ranks_divemesh:
        add(
            Finding(
                "error",
                "M 10",
                f"ctrl.txt has M 10 {ranks_reef3d}, control.txt M 10 {ranks_divemesh}: REEF3D "
                "stops (the same number of processes in both, and for mpirun -np)",
            )
        )
    ranks = ranks_reef3d or ranks_divemesh or 1
    grids = _grid_files(case_dir)
    if has_control and not grids:
        add(Finding("error", GRID_FOLDER, "no grid: run DIVEMesh first"))
    elif grids:
        missing = [rank for rank in range(1, ranks + 1) if rank not in grids]
        if missing:
            add(
                Finding(
                    "error",
                    GRID_FOLDER,
                    f"no grid-{missing[0]:06d}.dat"
                    + (f" (and {len(missing) - 1} more)" if len(missing) > 1 else "")
                    + f": the grid was made for fewer processes than M 10 {ranks}; run "
                    "DIVEMesh again",
                )
            )
        extra = [rank for rank in grids if rank > ranks]
        if extra and not missing:
            add(
                Finding(
                    "warning",
                    GRID_FOLDER,
                    f"{len(extra)} grid file(s) beyond M 10 {ranks} (from an earlier "
                    "decomposition): unused",
                )
            )
        used = [grids[rank] for rank in range(1, ranks + 1) if rank in grids]
        oldest = min(g.stat().st_mtime for g in used) if used and not missing else 0.0
        for name in (CONTROL, "geo.dat", "solid.stl"):
            path = case_dir / name
            if name == "solid.stl" and not _divemesh_stl(control):
                continue  # (only REEF3D reads it: A 590, B 230; no new grid needed)
            if oldest and path.is_file() and path.stat().st_mtime > oldest + 1.0:
                add(
                    Finding(
                        "error" if name == CONTROL else "warning",
                        name,
                        "changed after DIVEMesh made the grid: run DIVEMesh again",
                    )
                )

    _surfaces(report, setup, case_dir)
    if has_ctrl:
        _stl(report, ctrl, case_dir)
        _output_and_end(report, ctrl)
        _coral(report, setup)
        try:
            _waves(report, setup)
            _open_channel(report, setup)
            _refinement(report, setup)
            _coupling(report, ctrl, case_dir)
            _block_files(report, setup)
        except (ValueError, ZeroDivisionError, OverflowError):  # numbers that make no sense
            pass
    _cost(report, setup, ranks)
    order = {level: k for k, level in enumerate(LEVELS)}
    report.problems.sort(key=lambda p: order.get(p.level, 9))
    return report


def _coupling(report: InputReport, ctrl, case_dir: Path) -> None:
    """A model of a coupled run (B 92 62): whether it fits the models beside it."""
    from lagoonviz.core.coupling import COUPLED, check_coupled, coupled_above, read_coupled

    above = coupled_above(case_dir)
    if above is not None:
        coupled = read_coupled(above)
        report.problems += [
            Finding(f.level, "coupled run", f.message)
            for f in check_coupled(coupled)
            if f.where == case_dir.name
        ]
        others = " and ".join(m.name for m in coupled.models if m.name != case_dir.name)
        report.facts.append(("Coupled run", f"runs together with {others}, in one mpirun"))
    elif ctrl.int("B 92", 0) == COUPLED and ctrl.int("B 90", 0) > 0:
        report.problems.append(
            Finding(
                "error",
                "B 92",
                "62 takes the waves from an FNPF model in the same run: its case folder has to "
                "stand beside this one (File › New coupled case makes both)",
            )
        )


def _coral(report: InputReport, setup) -> None:
    """The floating bodies' STL files (X 180), and REEF3D::CORAL's model: coral.txt and
    how it fits the case (:mod:`lagoonviz.core.coral.in_case`)."""
    from lagoonviz.core.coral.in_case import check_coral_case
    from lagoonviz.core.data.hulls import hull_problems

    for file, message in hull_problems(setup.path, setup.ctrl):
        report.problems.append(Finding("error", file, message))
    for f in check_coral_case(setup):
        report.problems.append(Finding(f.level, f.where, f.message))


def _divemesh_stl(control) -> bool:
    """Whether DIVEMesh reads solid.stl (S 1 1)."""
    return bool(control) and (control.values("S 1") or [0])[0] == 1


def _stl(report: InputReport, ctrl, case_dir: Path) -> None:
    """NHFLOW's solid.stl (A 590 direct forcing, B 230 porous): there, and ASCII."""
    from lagoonviz.core.data.forcing import STL_FILE, stl_binary

    readers = [code for code in ("A 590", "B 230") if (ctrl.values(code) or [0])[0] == 1]
    if not readers or report.solver != "NHFLOW":
        return
    add = report.problems.append
    path = case_dir / STL_FILE
    which = " and ".join(readers)
    if not path.is_file():
        add(Finding("error", STL_FILE, f"missing: {which} 1 reads it"))
        return
    if stl_binary(path):
        add(
            Finding(
                "error",
                STL_FILE,
                f"binary: REEF3D reads only ASCII STL ({which}); convert it, e.g. in "
                "ParaView (Save Data, File type STL, ASCII)",
            )
        )
    turn = ctrl.values("A 593") or []
    if len(readers) == 2 and len(turn) >= 6 and any(turn[3:6]):
        add(
            Finding(
                "warning",
                "A 593",
                "A 590 and B 230 both read solid.stl, and REEF3D turns the angles of "
                "A 593 into radians each time it reads it: the second is turned wrongly",
            )
        )


#: what was found in STL files before, by file, time, size, scale and cell size
_examined: dict[tuple, object] = {}


def _surfaces(report: InputReport, setup, case_dir: Path) -> None:
    """The STL surfaces a run reads: closed, without parts that overlap, no plates the
    grid does not see. DIVEMesh and REEF3D count how often a ray meets the surface; a gap
    or a surface within another turns their inside round."""
    from lagoonviz.core import solid_builder as sb
    from lagoonviz.core.data.hulls import hull_names

    ctrl, control = setup.ctrl, setup.control
    add = report.problems.append
    read: dict[str, float] = {}  # file -> its scale
    nhflow = report.solver == "NHFLOW"
    if _divemesh_stl(control):
        read[sb.SOLID] = float(control.value("S 4", 1.0))
        if not (case_dir / sb.SOLID).is_file():
            add(Finding("error", sb.SOLID, "missing: S 1 1 reads it"))
    elif nhflow and any((ctrl.values(c) or [0])[0] == 1 for c in ("A 590", "B 230")):
        read[sb.SOLID] = min(abs(v) for v in (ctrl.values("A 591") or [1.0]))
    for name in hull_names(ctrl):
        read[name] = min(abs(v) for v in (ctrl.values("X 181") or [1.0]))
    cell = _finest_cell(setup)
    placing = ("S 7", "S 8"), ("A 592", "A 593", "X 182", "X 183")
    placed = any(c in f for f, codes in zip((control, ctrl), placing, strict=True) for c in codes)
    for name, scale in read.items():
        found = _examine(case_dir / name, scale or 1.0, cell, bool(setup.two_d))
        if found is None:
            continue
        at = ("at ({:.4g}, {:.4g}, {:.4g})" + (" of the file" if placed else "")).format
        if found.open:
            add(
                Finding(
                    "warning",
                    name,
                    f"its surface is not closed: {found.open} open edges, the first "
                    f"{at(*found.open_at)}; cells behind a gap may turn from solid to water "
                    "or back",
                )
            )
        if found.overlap > 0:
            add(
                Finding(
                    "warning",
                    name,
                    f"parts of it overlap, {found.overlap:.3g} m³, the first "
                    f"{at(*found.overlap_at)}: that is water in the run; join them "
                    "(Structures › Solid builder)",
                )
            )
        if found.thinnest is not None and found.thin_share >= 0.01:
            lost = found.thinnest < (1 - 1e-6) * cell
            add(
                Finding(
                    "warning" if lost else "note",
                    name,
                    f"a wall is {found.thinnest:.3g} m thick {at(*found.thin_at)}, the cells "
                    f"are {cell:.3g} m: "
                    + ("the grid may not see it" if lost else "fewer than two cells across it"),
                )
            )


def _finest_cell(setup) -> float:
    """The smallest cell in plan [m] (0: not known), refined levels too."""
    if setup.domain is None or setup.cells is None:
        return 0.0
    sizes = [
        (setup.domain[2 * k + 1] - setup.domain[2 * k]) / setup.cells[k]
        for k in range(2)
        if setup.cells[k] > 1
    ]
    size = min((s for s in sizes if s > 0), default=0.0)
    try:
        plan = setup.refinement()
    except (ValueError, ZeroDivisionError, OverflowError):
        plan = None
    if plan is not None and plan.levels:
        size = min(size, min(level.size for level in plan.levels))
    return float(size)


def _examine(path: Path, scale: float, cell: float, two_d: bool):
    from lagoonviz.core import solid_builder as sb
    from lagoonviz.core.data.divemesh import read_stl

    try:
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size, scale, cell, two_d)
        if key not in _examined:
            while len(_examined) > 32:
                _examined.pop(next(iter(_examined)))
            _examined[key] = sb.examine(read_stl(path) * scale, 2.0 * cell, two_d)
        return _examined[key]
    except (OSError, ValueError, OverflowError):
        return None


def _output_and_end(report: InputReport, ctrl) -> None:
    add = report.problems.append
    every = ctrl.value("P 20")
    interval = ctrl.value("P 30")
    store = ctrl.int("P 18", 1)  # (REEF3D's own default since 2026: the store alone)
    surface = (
        report.solver in ("FNPF", "NHFLOW")
        and ctrl.int("P 180", 0) == 1
        and any((ctrl.value(code) or 0) > 0 for code in ("P 181", "P 182"))
    )
    if report.solver == "SFLOW":  # its output is the free surface's
        if not any((ctrl.value(code) or 0) > 0 for code in ("P 20", "P 181", "P 182")):
            add(Finding("warning", CTRL, "no output: P 182 writes one every t seconds"))
    elif surface:  # (the free surface alone: small files, what most wave cases need)
        pass
    elif not (every and every > 0) and not (interval and interval > 0):
        add(
            Finding(
                "warning",
                CTRL,
                "no 3D output: neither P 20 (every n iterations) nor P 30 (every t seconds)",
            )
        )
    if store == 0 and ctrl.int("P 10", 1) == 0 and not surface:
        add(Finding("warning", CTRL, "P 10 0 and P 18 0: the run writes no 3D files"))
    end_time = ctrl.value("N 41")
    max_steps = ctrl.value("N 45")
    if not (end_time and 0 < end_time < 1e8) and not (max_steps and 0 < max_steps < 1e8):
        add(
            Finding(
                "warning",
                CTRL,
                "no end: neither N 41 (simulated time) nor N 45 (time steps) is set",
            )
        )
    if store == 0:
        add(
            Finding(
                "note",
                "P 18",
                "the LAGOON store is off: P 18 1 writes it instead of the VTK files (smaller, "
                "faster to open)",
            )
        )


def _block_files(report: InputReport, setup) -> None:
    """structures.dat, vegetation.dat, transport.dat (A 238, A 239, A 245) and the
    subgrid's raster (A 237): are they there and complete, and does the rest of the
    case allow them; REEF3D stops otherwise."""
    from lagoonviz.core import block_files as bf
    from lagoonviz.core import subgrid

    ctrl, solver = setup.ctrl, setup.solver

    def add(where: str, message: str, level: str = "error") -> None:
        report.problems.append(Finding(level, where, message))

    for file, code in bf.SWITCHES.items():
        there = (setup.path / file).is_file()
        if ctrl.int(code, 0) <= 0:
            if there:
                add(file, f"not read: {code} is not on in ctrl.txt", "warning")
            continue
        if solver not in bf.SOLVERS[file]:
            continue
        if not there:
            add(code, f"missing: {file}")
            continue
        content = bf.BlockFile.read(setup.path, file)
        found = content.problems(setup.domain, setup.path)
        for _block, level, message in found:
            add(file, message, level)
        if not [b for b in content.blocks if b.word not in (bf.GENERAL, "bed")]:
            add(file, "there is nothing in it")

    if solver != "SFLOW":
        return
    grids = ctrl.int("G 50", 0) > 0
    refined = ctrl.int("G 1", 0) > 0
    for code, name in (("A 237", "the subgrid"), ("A 238", "hydraulic structures")):
        if ctrl.int(code, 0) <= 0:
            continue
        if ctrl.int("A 210", 3) not in (11, 12, 13):
            add(code, f"{name} need the semi-implicit step: A 210 11")
        if ctrl.int("A 220", 2) != 0:
            add(code, f"{name} need the hydrostatic pressure: A 220 0")
        if refined or grids:
            add(code, f"not with mesh refinement (G 1), multi-block or curvilinear grids: {name}")
        if ctrl.int("S 10", 0) > 0 or ctrl.int("N 60", 0) > 0:
            add(code, f"not with sediment (S 10) or a device (N 60): {name}")
    if ctrl.int("A 237", 0) > 0:
        if not (setup.path / subgrid.FILE).is_file():
            add("A 237", f"missing: {subgrid.FILE}")
        if ctrl.int("B 90", 0) > 0 or ctrl.int("A 750", 0) > 0:
            add("A 237", "the subgrid is for flow without waves (B 90, A 750)")
        for name, text, bad in subgrid.facts(setup):
            if bad and name == subgrid.FILE:
                add(name, f"{text}: finer cells are needed", "warning")
    if ctrl.int("A 245", 0) > 0 and (refined or ctrl.int("G 50", 0) == 1):
        add("A 245", "not with mesh refinement (G 1) and multi-block grids")
    if ctrl.int("A 245", 0) > 0 and ctrl.int("N 60", 0) > 0:
        add("A 245", "not on a device (N 60)")


def _refinement(report: InputReport, setup) -> None:
    """The mesh refinement: boxes REEF3D does not read or that refine nothing."""
    from lagoonviz.core.data.refinement import check_refinement

    for where, message in check_refinement(setup):
        report.problems.append(Finding("warning", where, message))


def _depth(setup) -> float | None:
    """The still water depth: F 60 above the bottom of the domain (the bed of a
    flume); None without them."""
    level = setup.ctrl.value("F 60")
    if level is None or setup.domain is None:
        return None
    depth = level - setup.domain[4]
    return depth if depth > 0 else None


#: the regular wave theories of B 92 (not the solitary waves 9 and 10)
REGULAR = (1, 2, 3, 4, 5, 6, 7, 8, 11)
#: a zone or a time this much short of a rule still meets it (rounded numbers)
SLACK = 0.97


def _waves(report: InputReport, setup) -> None:
    """Regular waves (B 92 1 - 8, 11): the wavelength and the theory, the cells per
    wavelength and (CFD) over the wave height, the zones in wavelengths, breaking,
    the simulated time against the waves' travel (the rules of
    :mod:`lagoonviz.core.scenarios`)."""
    from lagoonviz.core.scenarios import (
        FNPF_SOLITARY,
        RULES,
        breaking_height,
        group_velocity,
        wavelength,
        wavenumber,
    )

    ctrl = setup.ctrl
    theory = ctrl.int("B 92", 0)
    if setup.waves and theory in (9, 10) and report.solver == "FNPF":
        report.problems.append(Finding("note", "B 92", f"a solitary wave {FNPF_SOLITARY}"))
        if ctrl.int("B 99", 0) in (1, 2):
            report.problems.append(
                Finding(
                    "warning",
                    "B 99",
                    "this beach draws the water down behind a solitary wave, by a quarter of its "
                    "height: B 99 4 (active beach) leaves it at rest",
                )
            )
        given = ctrl.values("B 91")
        depth = ctrl.value("B 94") or _depth(setup)
        if depth and given and len(given) > 1 and min(given[:2]) > 0:
            own = 6.0 / math.sqrt(0.75 * given[0] / depth**3)
            if not 0.67 < given[1] / own < 1.5:
                report.problems.append(
                    Finding(
                        "warning",
                        "B 91",
                        f"the length of the solitary wave, {given[1]:g} m, is not that of its "
                        f"height, about {own:.3g} m: the strength of FNPF's generation zone "
                        "follows it, and the wave can come out too low",
                    )
                )
    if not setup.waves or theory not in REGULAR:  # (solitary waves have no period)
        return
    depth = ctrl.value("B 94") or _depth(setup)
    given = ctrl.values("B 93")
    if depth is None or not given or len(given) < 2 or min(given[:2]) <= 0:
        given_l = ctrl.values("B 91")
        if depth is None or not given_l or len(given_l) < 2 or min(given_l[:2]) <= 0:
            return
        height, length = given_l[:2]
        k = 2 * math.pi / length
        period = 2 * math.pi / math.sqrt(9.81 * k * math.tanh(k * depth))
    else:
        height, period = given[:2]
        length = wavelength(period, depth)
    add = report.problems.append
    facts = report.facts
    kd = wavenumber(period, depth) * depth
    facts.append(
        (
            "Waves",
            f"H {height:g} m, T {period:.3g} s, L {length:.3g} m in {depth:.3g} m of water "
            f"(kd {kd:.2f}, H/L {height / length:.3f})",
        )
    )
    limit = breaking_height(period, depth)
    if height >= limit:
        add(
            Finding(
                "note" if report.solver == "CFD" else "warning",
                "B 93",
                f"the wave breaks: {height:g} m is above the highest wave of this period in "
                f"{depth:.3g} m of water ({limit:.3g} m)"
                + ("" if report.solver == "CFD" else "; only CFD shows the breaking"),
            )
        )
    spacing = setup.spacing
    solver = report.solver if report.solver in ("FNPF", "NHFLOW", "CFD") else ""
    if spacing is not None and solver and not _stretched_x(setup):
        per_length = length / spacing[0]
        low, good = RULES["cells_per_wavelength"][solver]
        facts.append(("Cells per wavelength", f"{per_length:.0f} (LAGOON's rule: {good})"))
        if per_length < low:
            add(
                Finding(
                    "warning",
                    "control.txt",
                    f"{per_length:.0f} cells per wavelength: the wave loses height on its way "
                    f"(at least {low}, better {good})",
                )
            )
        if solver == "CFD" and not setup.stretched:
            per_height = height / spacing[2]
            low, good = RULES["cells_per_height"]
            facts.append(("Cells over the wave height", f"{per_height:.1f}"))
            if per_height < low:
                add(
                    Finding(
                        "warning",
                        "control.txt",
                        f"{per_height:.1f} cells over the wave height: the free surface is two "
                        f"or three cells thick, the wave is smeared (at least {low})",
                    )
                )
    zones = ctrl.values("B 96")
    if zones and len(zones) >= 2:
        if ctrl.int("B 98", 0) == 2 and 0 < zones[0] < SLACK * RULES["generation_zone"] * length:
            add(
                Finding(
                    "warning",
                    "B 96",
                    f"the generation zone is {zones[0]:g} m, {zones[0] / length:.2f} "
                    "wavelengths: about one wavelength makes the waves cleanly and takes out "
                    "those that come back",
                )
            )
        low, good = RULES["beach"]
        if ctrl.int("B 99", 0) in (1, 2) and zones[1] > 0:
            if zones[1] < SLACK * low * length:
                level = "warning"
            elif zones[1] < SLACK * good * length:
                level = "note"
            else:
                level = ""
            if level:
                add(
                    Finding(
                        level,
                        "B 96",
                        f"the beach is {zones[1]:g} m, {zones[1] / length:.2f} wavelengths: "
                        f"waves come back from it; {good:g} wavelengths ({good * length:.3g} m) "
                        "take them out",
                    )
                )
    end_time = ctrl.value("N 41")
    if setup.domain is not None and end_time and 0 < end_time < 1e8:
        travel = (setup.domain[1] - setup.domain[0]) / group_velocity(period, depth)
        if end_time < travel:
            add(
                Finding(
                    "note",
                    "N 41",
                    f"the waves need about {travel:.3g} s to cross the domain, N 41 is "
                    f"{end_time:g} s: they do not reach its end",
                )
            )
    interval = ctrl.value("P 30")
    if interval and interval > period / 2:
        add(
            Finding(
                "note",
                "P 30",
                f"3D output every {interval:g} s, more than half a wave period: a film of it jumps",
            )
        )


def _stretched_x(setup) -> bool:
    return any(setup.control.int(f"B {c}", 0) > 0 for c in (101,))


def _open_channel(report: InputReport, setup) -> None:
    """An open channel (B 60 with W 10): the mean velocity and the Froude number from
    the outflow level, the cells over the depth, the simulated time against the
    time the water needs to pass through."""
    from lagoonviz.core.scenarios import RULES

    ctrl = setup.ctrl
    discharge = ctrl.value("W 10")
    if ctrl.int("B 60", 0) < 1 or not discharge or setup.domain is None:
        return
    if setup.control.int("G 10", 0) > 0:  # a river's bed: no one depth and width
        return
    xs, xe, ys, ye, zs, _ze = setup.domain
    level = ctrl.value("F 62") or ctrl.value("F 60")
    if level is None or level <= zs or ye <= ys:
        return
    depth = level - zs
    velocity = discharge / ((ye - ys) * depth)
    froude = velocity / math.sqrt(9.81 * depth)
    passes = (xe - xs) / max(velocity, 1e-9)
    regime = "subcritical" if froude < 1 else "supercritical"
    report.facts.append(
        (
            "Open channel",
            f"{velocity:.3g} m/s at {depth:.3g} m deep, Froude {froude:.2f} ({regime}); the "
            f"water passes through in {passes:.3g} s",
        )
    )
    add = report.problems.append
    if froude >= 1:
        add(
            Finding(
                "warning",
                "W 10",
                f"supercritical flow (Froude {froude:.2f}): a water level at the outflow does "
                "not hold it",
            )
        )
    spacing = setup.spacing
    solver = report.solver
    if spacing is not None and solver in RULES["cells_per_depth"]:
        cells = depth / spacing[2] if solver == "CFD" else (setup.cells or (0, 0, 0))[2]
        low, good = RULES["cells_per_depth"][solver]
        report.facts.append(("Cells over the depth", f"{cells:.0f} (LAGOON's rule: {good})"))
        if cells < low:
            add(
                Finding(
                    "warning",
                    "control.txt",
                    f"{cells:.0f} cells over the depth: at least {low} for the velocity profile",
                )
            )
    end_time = ctrl.value("N 41")
    times = RULES["flow_throughs"]
    if end_time and 0 < end_time < 1e8 and end_time < SLACK * times * passes:
        add(
            Finding(
                "warning" if end_time < passes else "note",
                "N 41",
                f"N 41 {end_time:g} s: the water passes through {end_time / passes:.1f} times; "
                f"about {times:g} times ({times * passes:.3g} s) make the flow steady",
            )
        )


def _levels(count: int) -> str:
    return f"{count} level{'s' if count != 1 else ''}"


def _cost(report: InputReport, setup, ranks: int) -> None:
    """The grid's size, per process, and the time per iteration from the last run
    in the folder (when it had the same grid)."""
    facts = report.facts
    if setup.cells is None:
        return
    nx, ny, nz = setup.cells
    if report.solver == "SFLOW":
        nz = 1
    cells = nx * ny * nz
    facts.append(("Grid", f"{nx} x {ny} x {nz} = {cells:,} cells"))
    refined = 0
    plan = setup.refinement()
    if plan is not None and plan.refined:
        layers = 1 if plan.solver in ("CFD", "SFLOW", "SEASTATE") else nz
        grows = 2 if layers > 1 and setup.ctrl.int("G 6", 0) == 1 else 1
        refined = sum(level.cells * layers * grows**level.level for level in plan.levels[1:])
        facts.append(
            (
                "Refined",
                f"{refined:,} more cells on {_levels(len(plan.levels) - 1)} (G 1), the finest "
                f"{plan.levels[-1].size:.3g} m",
            )
        )
    per_rank = (cells + refined) / max(ranks, 1)
    facts.append(("Per process", f"{per_rank:,.0f} cells on each of {ranks}"))
    if ranks > 1 and per_rank < FEW_CELLS:
        report.problems.append(
            Finding(
                "note",
                "M 10",
                f"only {per_rank:,.0f} cells per process: fewer processes may be as fast",
            )
        )
    if per_rank > MANY_CELLS:
        report.problems.append(
            Finding(
                "note",
                "M 10",
                f"{per_rank:,.0f} cells per process: more processes would make it faster",
            )
        )
    last = _last_run(report.case_dir)
    if last is None:
        return
    seconds, dt, last_cells, last_ranks = last
    if not last_cells:
        return
    scaled = seconds * (cells / last_cells) * (last_ranks / max(ranks, 1))
    facts.append(
        (
            "Time per iteration",
            f"about {scaled:.3g} s (the last run here: {seconds:.3g} s with "
            f"{last_cells:,} cells on {last_ranks})",
        )
    )
    end_time = setup.ctrl.value("N 41")
    if last_cells == cells and dt and end_time and 0 < end_time < 1e8:
        facts.append(
            (
                "Run time",
                f"about {duration(end_time / dt * scaled)} for N 41 {end_time:g} s (at the "
                f"last run's time step {dt:.3g} s)",
            )
        )


def _last_run(case_dir: Path) -> tuple[float, float, int, int] | None:
    """(wall seconds per iteration, time step, cells, processes) of the last run
    in the folder, from REEF3D_Log and its run log; None if not known."""
    import numpy as np

    for folder, name in (("REEF3D_Log", "REEF3D_mainlog.dat"),):
        path = case_dir / folder / name
        tail = read_tail(path)
        if tail is None or tail.columns.shape[1] < 3:
            continue
        cells = 0
        try:
            with path.open(errors="replace") as stream:
                for _ in range(12):
                    line = stream.readline()
                    if line.startswith("number of cells:"):
                        cells = int(float(line.split(":")[1]))
                        break
        except (OSError, ValueError):
            pass
        ranks = _last_ranks(case_dir) or 1
        seconds = float(np.median(tail.columns[-200:, 2]))
        dt = float(np.median(tail.columns[-200:, 0]))
        return seconds, dt, cells, ranks
    return None


def _last_ranks(case_dir: Path) -> int | None:
    runs = sorted((case_dir / "REEF3D_Case").glob("REEF3D_*_run.jsonl"))
    latest = None
    for path in runs:
        try:
            for line in path.read_text(errors="replace").splitlines():
                if '"type":"run"' not in line.replace(" ", ""):
                    continue
                record = json.loads(line)
                if latest is None or record.get("started", "") > latest.get("started", ""):
                    latest = record
        except (OSError, ValueError):
            continue
    if latest is None:
        return None
    try:
        return int(latest.get("ranks"))
    except (TypeError, ValueError):
        return None
