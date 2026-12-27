# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A first draft of the set-up GUI's hierarchy: every command of ctrl.txt (REEF3D) and
control.txt (DIVEMesh) gets a place in a task tree (Model, Domain and grid, ...,
Numerics), a detail level (Basic, Standard, Expert) and the solvers it applies to.

    python tools/gui_schema.py draft --reef3d ~/Codelite/REEF3D --out <folder>

reads the command catalogue (``catalog/reef3d.json``, ``catalog/divemesh.json``) and
REEF3D's sources, and writes into ``<folder>``:

- ``gui_schema_review.xlsx``: one row per command, to review and change (columns
  *Node*, *Level*, *Solvers*, *Reviewed*, *Note*); the *Tree* sheet lists the nodes
  and counts what each level shows, the *Summary* sheet what a newcomer sees per
  solver;
- ``gui_schema_draft.json``: the same as data, what the GUI will read.

The rules are drafts: the place comes from the command's section and number and
words of its title, the level from a short list of Basic commands and words that
mark a numerical detail (coefficient, tolerance, ...). Solvers come from the
catalogue (``modules``); where it has none, from the title (``SFLOW``, ...) or from
the REEF3D source files that use the command (``nhflow_*.cpp`` ... only).
Commands mentioned in parentheses in a command's description (``(A 512 2)``) are
listed as its conditions.

After the review, the reviewed workbook becomes the schema LAGOON reads,
``catalog/gui_schema.json`` (``lagoonviz.core.data.gui_schema``):

    python tools/gui_schema.py build gui_schema_review.xlsx

ctrl.txt and control.txt stay the files REEF3D and DIVEMesh read: the schema only
says where the set-up's Guided view shows each command.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "src" / "lagoonviz" / "core" / "data" / "catalog"

LEVELS = ("Basic", "Standard", "Expert")
SOLVERS = {"S": "SFLOW", "F": "FNPF", "N": "NHFLOW", "C": "CFD"}

# ============================================================================ tree
#: (node id, title, the command that switches the node on or "")
TREE = [
    ("model", "1 Model", ""),
    ("model.solver", "Solver", ""),
    ("model.time", "Simulated time and time step", ""),
    ("model.parallel", "Parallel run", ""),
    ("grid", "2 Domain and grid", ""),
    ("grid.domain", "Domain and cell size", ""),
    ("grid.stretching", "Grid stretching", ""),
    ("grid.refinement", "Mesh refinement", ""),
    ("grid.multiblock", "Multi-block and curvilinear grids", ""),
    ("bed", "3 Bed and terrain", ""),
    ("bed.bathymetry", "Map and bathymetry", "control:G 10"),
    ("bed.data_interpolation", "Data interpolation", "control:D 10"),
    ("bed.topo_objects", "Terrain from shapes and STL", ""),
    ("bed.river", "River corridor", "control:R 1"),
    ("bed.subgrid", "Subgrid bathymetry", "A 237"),
    ("structures", "4 Structures", ""),
    ("structures.solids", "Solids", ""),
    ("structures.direct_forcing", "Direct-forcing objects", ""),
    ("structures.porous", "Porous structures", ""),
    ("structures.hydraulic", "Weirs, gates, culverts and pumps", "A 238"),
    ("structures.vegetation", "Vegetation", ""),
    ("physics", "5 Water and physics", ""),
    ("physics.fluid", "Fluid properties", ""),
    ("physics.gravity", "Gravity and Coriolis", ""),
    ("physics.atmosphere", "Wind and atmosphere", ""),
    ("physics.turbulence", "Turbulence", ""),
    ("physics.wetdry", "Wetting, drying and coastline", ""),
    ("physics.compressibility", "Air compressibility", "W 30"),
    ("physics.rheology", "Non-Newtonian rheology", "W 90"),
    ("physics.three_phase", "Three-phase flow", ""),
    ("physics.tracers", "Salinity, temperature and density", ""),
    ("physics.two_layer", "Two-layer internal waves", ""),
    ("boundaries", "6 Boundaries", ""),
    ("boundaries.sides", "Domain sides", ""),
    ("boundaries.walls", "Walls and roughness", ""),
    ("boundaries.inflow_outflow", "Inflow, outflow and discharge", ""),
    ("boundaries.patches", "Patch boundaries", ""),
    ("boundaries.pressure_ref", "Pressure reference", ""),
    ("boundaries.tank_motion", "Moving tank", ""),
    ("boundaries.coupling", "Coupling to another model", ""),
    ("waves", "7 Waves", ""),
    ("waves.generation", "Wave generation", "B 90"),
    ("waves.irregular", "Irregular, focused and directional waves", ""),
    ("waves.wavemaker", "Wavemakers", ""),
    ("waves.absorption", "Wave absorption", ""),
    ("waves.sources", "Wave sources and relaxation edges", ""),
    ("waves.breaking", "Wave breaking", ""),
    ("waves.seastate", "Spectral waves (SEASTATE)", ""),
    ("waves.seastate.model", "Spectra, directions and time", ""),
    ("waves.seastate.physics", "Wind, breaking, friction, triads", ""),
    ("waves.seastate.obstacles", "Diffraction, obstacles and coasts", ""),
    ("waves.seastate.surfbeat", "Surfbeat", "A 770"),
    ("waves.seastate.coupling", "Coupling and handover", ""),
    ("waves.seastate.grid", "Grid and refinement", ""),
    ("initial", "8 Initial state", ""),
    ("initial.free_surface", "Water level and phases", ""),
    ("initial.flow", "Initial flow field", ""),
    ("initial.restart", "Restart from a state file", "I 40"),
    ("initial.benchmarks", "Benchmark cases", "F 150"),
    ("modules", "9 Modules", ""),
    ("modules.floating", "Floating bodies", "X 10"),
    ("modules.floating.body", "Body and forces", "X 10"),
    ("modules.floating.geometry", "Body geometry", "X 10"),
    ("modules.floating.motion", "Initial and prescribed motion", "X 10"),
    ("modules.moorings", "Moorings", "X 310"),
    ("modules.nets", "Nets and membranes", "X 320"),
    ("modules.pto", "Power take-off", "X 500"),
    ("modules.ships", "Ships and moving pressure fields", ""),
    ("modules.deforming", "Deforming bodies and fish", ""),
    ("modules.ice", "Ice floes", "A 380"),
    ("modules.sediment", "Sediment transport", "S 10"),
    ("modules.sediment.properties", "Sediment properties", "S 10"),
    ("modules.sediment.transport", "Transport formulas", "S 10"),
    ("modules.sediment.time", "Sediment time stepping", "S 10"),
    ("modules.sediment.zones", "Erodible and fixed zones", "S 10"),
    ("modules.sediment.slope", "Bed slope and sandslide", "S 10"),
    ("modules.sediment.filter", "Bed filter", "S 10"),
    ("modules.sediment.waves", "Waves and suspended load", "S 10"),
    ("modules.soil", "Soil stress", ""),
    ("modules.landslide", "Landslides", ""),
    ("modules.cpm", "Sediment particles (CPM)", "Q 10"),
    ("modules.dem", "Discrete elements (DEM)", "E 10"),
    ("modules.particles", "Lagrangian particles", "L 10"),
    ("modules.concentration", "Concentration", ""),
    ("modules.heat", "Heat transfer", ""),
    ("modules.transport", "Water quality and mud", "A 245"),
    ("modules.fsi", "Flexible structures (FSI)", "Z 10"),
    ("modules.hydro", "Rain, catchment and runoff (HYDRO)", ""),
    ("output", "10 Output", ""),
    ("output.fields", "3D fields", ""),
    ("output.surfaces", "Free surface and bed files", ""),
    ("output.waves", "Wave gauges and run-up", ""),
    ("output.probes", "Probes and profiles", ""),
    ("output.forces", "Forces", ""),
    ("output.sediment", "Sediment and bed", ""),
    ("output.statistics", "Statistics and maxima", ""),
    ("output.restart", "State and restart files", ""),
    ("output.logs", "Logs and terminal", ""),
    ("output.coupling", "Files for coupling", ""),
    ("numerics", "11 Numerics (expert)", ""),
    ("numerics.time", "Time stepping", ""),
    ("numerics.discretization", "Convection and diffusion", ""),
    ("numerics.pressure", "Pressure", ""),
    ("numerics.linear_solvers", "Linear solvers", ""),
    ("numerics.free_surface", "Free surface method", ""),
    ("numerics.sflow", "SFLOW numerics", ""),
    ("numerics.fnpf", "FNPF numerics", ""),
    ("numerics.nhflow", "NHFLOW numerics", ""),
    ("numerics.geometry", "Geometry level sets", ""),
    ("numerics.experimental", "Experimental switches", ""),
    ("unsorted", "Unsorted", ""),
]
NODES = {node: title for node, title, _ in TREE}

# ============================================================ where commands go
#: (section, first number, last number, node); first match wins
REEF3D_RANGES = [
    ("A", 10, 10, "model.solver"),
    # newer keys (hans_dev, December 2026) before the wider ranges
    ("A", 301, 308, "numerics.fnpf"),
    ("A", 333, 333, "numerics.fnpf"),
    ("A", 369, 369, "waves.breaking"),
    ("A", 379, 379, "physics.atmosphere"),
    ("A", 404, 405, "waves.breaking"),
    ("A", 406, 406, "numerics.fnpf"),
    ("A", 407, 412, "waves.breaking"),
    ("A", 430, 430, "numerics.fnpf"),
    ("A", 450, 470, "physics.two_layer"),
    ("A", 501, 504, "waves.breaking"),
    ("A", 505, 508, "numerics.nhflow"),
    ("A", 549, 549, "numerics.nhflow"),
    ("A", 558, 558, "numerics.nhflow"),
    ("A", 577, 577, "waves.breaking"),
    ("A", 579, 579, "waves.breaking"),
    ("A", 582, 582, "waves.breaking"),
    ("A", 595, 596, "waves.breaking"),
    ("A", 600, 627, "physics.tracers"),
    ("A", 727, 727, "waves.seastate.obstacles"),
    ("A", 763, 769, "waves.seastate.physics"),
    ("A", 776, 779, "waves.seastate.model"),
    ("A", 782, 784, "waves.seastate.model"),
    ("A", 785, 789, "waves.seastate.coupling"),
    ("B", 58, 58, "boundaries.walls"),
    ("B", 140, 146, "waves.irregular"),
    ("F", 48, 49, "numerics.free_surface"),
    ("F", 66, 67, "numerics.free_surface"),
    ("F", 75, 79, "numerics.free_surface"),
    ("G", 60, 60, "grid.refinement"),
    ("P", 83, 90, "output.sediment"),
    ("P", 187, 189, "output.sediment"),
    ("P", 193, 193, "output.sediment"),
    ("P", 196, 199, "output.sediment"),
    ("R", 0, 999, "modules.hydro"),
    ("S", 67, 67, "modules.sediment.transport"),
    ("S", 68, 68, "modules.sediment.properties"),
    ("S", 105, 105, "modules.sediment.time"),
    ("S", 110, 159, "modules.sediment.waves"),
    ("S", 200, 299, "modules.soil"),
    ("W", 113, 136, "physics.rheology"),
    ("W", 60, 60, "modules.deforming"),
    ("W", 140, 171, "modules.landslide"),
    ("X", 111, 111, "modules.floating.body"),
    ("X", 197, 198, "modules.floating.body"),
    ("X", 191, 213, "modules.deforming"),
    ("X", 340, 340, "modules.deforming"),
    ("A", 209, 209, "bed.bathymetry"),
    ("A", 217, 218, "boundaries.walls"),
    ("A", 237, 237, "bed.subgrid"),
    ("A", 238, 238, "structures.hydraulic"),
    ("A", 239, 239, "structures.vegetation"),
    ("A", 245, 245, "modules.transport"),
    ("A", 210, 242, "numerics.sflow"),
    ("A", 243, 244, "physics.wetdry"),
    ("A", 246, 250, "waves.breaking"),
    ("A", 251, 251, "initial.free_surface"),
    ("A", 260, 264, "physics.turbulence"),
    ("A", 270, 281, "grid.refinement"),
    ("A", 309, 309, "bed.bathymetry"),
    ("A", 310, 329, "numerics.fnpf"),
    ("A", 330, 349, "physics.wetdry"),
    ("A", 350, 368, "waves.breaking"),
    ("A", 370, 378, "physics.atmosphere"),
    ("A", 380, 403, "modules.ice"),
    ("A", 509, 509, "bed.bathymetry"),
    ("A", 515, 515, "waves.generation"),
    ("A", 516, 517, "structures.direct_forcing"),
    ("A", 518, 519, "boundaries.walls"),
    ("A", 521, 521, "structures.direct_forcing"),
    ("A", 526, 526, "structures.direct_forcing"),
    ("A", 534, 534, "model.solver"),
    ("A", 510, 539, "numerics.nhflow"),
    ("A", 540, 545, "physics.wetdry"),
    ("A", 546, 548, "numerics.nhflow"),
    ("A", 550, 557, "waves.breaking"),
    ("A", 559, 569, "physics.turbulence"),
    ("A", 570, 578, "physics.atmosphere"),
    ("A", 597, 598, "waves.breaking"),
    ("A", 580, 599, "structures.direct_forcing"),
    ("A", 630, 630, "numerics.nhflow"),
    ("A", 700, 717, "waves.seastate.model"),
    ("A", 718, 728, "waves.seastate.obstacles"),
    ("A", 729, 749, "waves.seastate.physics"),
    ("A", 750, 753, "waves.seastate.coupling"),
    ("A", 754, 758, "waves.seastate.physics"),
    ("A", 760, 761, "waves.seastate.coupling"),
    ("A", 762, 762, "waves.seastate.grid"),
    ("A", 770, 775, "waves.seastate.surfbeat"),
    ("A", 780, 780, "physics.atmosphere"),
    ("A", 781, 781, "model.parallel"),
    ("A", 790, 797, "waves.seastate.grid"),
    ("A", 798, 798, "model.parallel"),
    ("A", 799, 799, "waves.seastate.model"),
    ("B", 10, 29, "boundaries.walls"),
    ("B", 30, 33, "boundaries.pressure_ref"),
    ("B", 50, 57, "boundaries.walls"),
    ("B", 60, 79, "boundaries.inflow_outflow"),
    ("B", 81, 89, "waves.irregular"),
    ("B", 90, 98, "waves.generation"),
    ("B", 99, 99, "waves.absorption"),
    ("B", 100, 106, "waves.generation"),
    ("B", 107, 107, "waves.absorption"),
    ("B", 108, 108, "waves.generation"),
    ("B", 120, 120, "waves.generation"),
    ("B", 110, 127, "waves.wavemaker"),
    ("B", 130, 139, "waves.irregular"),
    ("B", 160, 170, "waves.generation"),
    ("B", 180, 199, "boundaries.tank_motion"),
    ("B", 200, 299, "structures.porous"),
    ("B", 300, 399, "structures.vegetation"),
    ("B", 400, 499, "boundaries.patches"),
    ("B", 510, 510, "boundaries.inflow_outflow"),
    ("B", 513, 513, "boundaries.inflow_outflow"),
    ("B", 522, 522, "grid.multiblock"),
    ("B", 525, 525, "boundaries.inflow_outflow"),
    ("B", 500, 599, "waves.sources"),
    ("C", 0, 999, "modules.concentration"),
    ("D", 30, 39, "numerics.pressure"),
    ("D", 0, 999, "numerics.discretization"),
    ("E", 0, 999, "modules.dem"),
    ("F", 30, 47, "numerics.free_surface"),
    ("F", 50, 50, "boundaries.inflow_outflow"),
    ("F", 61, 62, "boundaries.inflow_outflow"),
    ("F", 64, 64, "boundaries.inflow_outflow"),
    ("F", 51, 79, "initial.free_surface"),
    ("F", 100, 101, "initial.free_surface"),
    ("F", 80, 99, "numerics.free_surface"),
    ("F", 112, 115, "initial.free_surface"),
    ("F", 150, 151, "initial.benchmarks"),
    ("F", 300, 399, "physics.three_phase"),
    ("G", 5, 5, "structures.solids"),
    ("G", 40, 41, "numerics.geometry"),
    ("G", 50, 58, "grid.multiblock"),
    ("G", 500, 599, "numerics.geometry"),
    ("G", 0, 49, "grid.refinement"),
    ("H", 0, 999, "modules.heat"),
    ("I", 40, 45, "initial.restart"),
    ("I", 230, 249, "boundaries.coupling"),
    ("I", 0, 999, "initial.flow"),
    ("L", 0, 999, "modules.particles"),
    ("M", 0, 999, "model.parallel"),
    ("N", 41, 41, "model.time"),
    ("N", 45, 45, "model.time"),
    ("N", 47, 47, "model.time"),
    ("N", 49, 49, "model.time"),
    ("N", 10, 28, "numerics.linear_solvers"),
    ("N", 60, 69, "model.parallel"),
    ("N", 0, 999, "numerics.time"),
    ("P", 12, 12, "output.logs"),
    ("P", 37, 49, "output.restart"),
    ("P", 50, 58, "output.waves"),
    ("P", 59, 59, "output.logs"),
    ("P", 61, 69, "output.probes"),
    ("P", 76, 79, "output.sediment"),
    ("P", 80, 101, "output.forces"),
    ("P", 82, 82, "output.fields"),
    ("P", 110, 115, "output.statistics"),
    ("P", 120, 126, "output.sediment"),
    ("P", 131, 131, "output.statistics"),
    ("P", 133, 141, "output.waves"),
    ("P", 144, 148, "output.probes"),
    ("P", 151, 152, "output.coupling"),
    ("P", 160, 162, "output.statistics"),
    ("P", 166, 168, "output.probes"),
    ("P", 180, 199, "output.surfaces"),
    ("P", 230, 240, "output.coupling"),
    ("P", 250, 250, "output.sediment"),
    ("P", 351, 352, "output.waves"),
    ("P", 0, 999, "output.fields"),
    ("Q", 0, 999, "modules.cpm"),
    ("S", 10, 10, "modules.sediment"),
    ("S", 20, 26, "modules.sediment.properties"),
    ("S", 28, 28, "modules.sediment.properties"),
    ("S", 30, 30, "modules.sediment.properties"),
    ("S", 36, 36, "modules.sediment.properties"),
    ("S", 51, 57, "modules.sediment.properties"),
    ("S", 11, 12, "modules.sediment.transport"),
    ("S", 16, 16, "modules.sediment.transport"),
    ("S", 31, 40, "modules.sediment.transport"),
    ("S", 58, 66, "modules.sediment.transport"),
    ("S", 69, 70, "modules.sediment.transport"),
    ("S", 13, 29, "modules.sediment.time"),
    ("S", 41, 49, "modules.sediment.time"),
    ("S", 50, 50, "modules.sediment.zones"),
    ("S", 70, 79, "modules.sediment.zones"),
    ("S", 80, 99, "modules.sediment.slope"),
    ("S", 100, 199, "modules.sediment.filter"),
    ("T", 0, 999, "physics.turbulence"),
    ("W", 1, 7, "physics.fluid"),
    ("W", 10, 16, "boundaries.inflow_outflow"),
    ("W", 20, 29, "physics.gravity"),
    ("W", 30, 36, "physics.compressibility"),
    ("W", 41, 50, "boundaries.inflow_outflow"),
    ("W", 90, 112, "physics.rheology"),
    ("W", 211, 212, "physics.gravity"),
    ("W", 200, 299, "physics.atmosphere"),
    ("X", 10, 60, "modules.floating.body"),
    ("X", 100, 103, "modules.floating.motion"),
    ("X", 170, 172, "waves.wavemaker"),
    ("X", 110, 199, "modules.floating.geometry"),
    ("X", 200, 299, "modules.floating.motion"),
    ("X", 310, 319, "modules.moorings"),
    ("X", 320, 339, "modules.nets"),
    ("X", 350, 499, "modules.ships"),
    ("X", 500, 599, "modules.pto"),
    ("Y", 0, 999, "numerics.experimental"),
    ("Z", 0, 999, "modules.fsi"),
]

DIVEMESH_RANGES = [
    ("B", 1, 10, "grid.domain"),
    ("B", 100, 199, "grid.stretching"),
    ("C", 0, 999, "boundaries.sides"),
    ("D", 100, 100, "output.coupling"),
    ("D", 0, 999, "bed.data_interpolation"),
    ("G", 20, 22, "grid.domain"),
    ("G", 0, 999, "bed.bathymetry"),
    ("H", 0, 999, "boundaries.coupling"),
    ("M", 50, 50, "grid.domain"),
    ("M", 0, 999, "model.parallel"),
    ("R", 20, 29, "grid.multiblock"),
    ("R", 0, 999, "bed.river"),
    ("S", 0, 999, "structures.solids"),
    ("T", 0, 999, "bed.topo_objects"),
    ("V", 0, 999, "structures.porous"),
    ("W", 0, 999, "modules.hydro"),
]

#: commands a newcomer sets for a first run
BASIC = {
    "reef3d": {
        "A 10",
        "N 41",
        "N 47",
        "M 10",
        "B 90",
        "B 92",
        "B 93",
        "B 94",
        "B 96",
        "B 98",
        "B 99",
        "B 105",
        "B 60",
        "W 10",
        "F 60",
        "F 61",
        "F 62",
        "T 10",
        "X 10",
        "S 10",
        "S 20",
        "Q 10",
        "P 10",
        "P 30",
        "P 51",
        "P 61",
        "P 180",
        "P 182",
        "B 50",
    },
    "divemesh": {
        "B 1",
        "B 2",
        "B 10",
        "M 10",
        "C 11",
        "C 12",
        "C 13",
        "C 14",
        "C 15",
        "C 16",
        "G 10",
        "S 1",
        "S 10",
        "S 32",
        "S 33",
    },
}

#: words of a title that mark a numerical detail
EXPERT_WORDS = re.compile(
    r"coefficient|factor|tolerance|iteration|threshold|parameter|limiter|filter|"
    r"weights|cutoff|smoothing|sweep|scheme|criterion|exponent|epsi|correction|"
    r"hysteresis|stabili|blend|precondition|discreti[sz]ation|extrapolation|"
    r"ghost|relaxation time|sub-iteration|picard|reiniti|metrics|weno|teno|"
    r"seed|tile size|sampling",
    re.IGNORECASE,
)

#: source files that tell which solver uses a command
SOLVER_FILES = (("nhflow", "N"), ("sflow", "S"), ("fnpf", "F"))
#: files that read, send or initialise every command: they tell nothing
INFRASTRUCTURE = re.compile(r"^(control|controlfill|read_control|ini\.cpp|lexer)")


def _key_number(code: str) -> tuple[str, int]:
    section, number = code.split()
    return section, int(number)


def place(program: str, code: str) -> tuple[str, str]:
    """The node of a command and the rule that put it there."""
    section, number = _key_number(code)
    ranges = REEF3D_RANGES if program == "reef3d" else DIVEMESH_RANGES
    for sec, first, last, node in ranges:
        if sec == section and first <= number <= last:
            span = f"{sec} {first}" if first == last else f"{sec} {first}-{last}"
            return node, f"range {span}"
    return "unsorted", "no rule"


def level(program: str, code: str, entry: dict, node: str) -> tuple[str, str]:
    """The detail level of a command and why."""
    title = entry.get("title", "").strip()
    if code in BASIC[program]:
        return "Basic", "Basic list"
    if node.startswith("numerics") or node == "unsorted":
        return "Expert", "numerics node"
    if not title:
        return "Expert", "no title"
    if EXPERT_WORDS.search(title):
        return "Expert", f"title word '{EXPERT_WORDS.search(title).group(0)}'"
    return "Standard", "default"


# ======================================================================= solvers
def code_usage(reef3d: Path | None, tagged: dict[str, str] | None = None) -> dict[str, Counter]:
    """For every command, the solvers of the REEF3D source files that use it.

    A file's solver comes from its name (``nhflow_*.cpp`` ...) or, for the others,
    from the commands it uses that the catalogue tags with a single solver (a file
    that reads only CFD commands such as T 10 is a CFD file); a file with neither
    counts as ``other``."""
    usage: dict[str, Counter] = defaultdict(Counter)
    if reef3d is None:
        return usage
    tagged = tagged or {}
    pattern = re.compile(r"\bp->([A-Z])(\d+)(?![0-9])")
    for path in sorted((reef3d / "src").glob("*.[ch]*")):
        if INFRASTRUCTURE.match(path.name):
            continue
        name = path.name.lower()
        try:
            text = path.read_text(errors="ignore")
        except OSError:
            continue
        used = {f"{s} {int(n)}" for s, n in pattern.findall(text)}
        tags = {t for word, t in SOLVER_FILES if word in name}
        if not tags:
            tags = {tagged[k] for k in used if len(tagged.get(k, "")) == 1}
        for key in used:
            for tag in tags or {"other"}:
                usage[key][tag] += 1
    return usage


def solvers(code: str, entry: dict, node: str, usage: dict[str, Counter]) -> tuple[str, str]:
    """The solvers a REEF3D command applies to ("S F N C" letters) and where that
    came from: the catalogue, the title, the node, the source files, or unknown."""
    modules = entry.get("modules", "")
    if modules:
        return " ".join(m for m in "SFNC" if m in modules), "catalogue"
    if node.startswith("waves.seastate"):
        return "W", "node (SEASTATE)"
    words = f"{entry.get('title', '')}"
    named = [m for m, name in SOLVERS.items() if re.search(rf"\b{name}\b", words)]
    if named:
        return " ".join(m for m in "SFNC" if m in named), "title"
    node_solver = {"numerics.sflow": "S", "numerics.fnpf": "F", "numerics.nhflow": "N"}
    if node in node_solver:
        return node_solver[node], "node"
    used = usage.get(code)
    if used:
        tags = [t for t in "SFNC" if used.get(t)]
        if tags and not used.get("other"):
            return " ".join(tags), "source files"
        if used.get("other"):
            return "", "source: shared files (" + ", ".join(sorted(used)) + ")"
    return "", "unknown"


# ================================================================== conditions
CONDITION = re.compile(r"\(([A-Z]) ?(\d+)(?: (\d+))?\)")
MENTION = re.compile(r"\b([A-Z]) (\d+)\b")


def conditions(code: str, entry: dict, known: set[str]) -> tuple[str, str]:
    """Commands named in parentheses in the title or description ("(A 512 2)":
    the condition the command applies under) and all other commands it mentions."""
    text = f"{entry.get('title', '')} {entry.get('text', '')}"
    conds, mentions = [], []
    for sec, num, value in CONDITION.findall(text):
        other = f"{sec} {int(num)}"
        if other != code and other in known:
            item = f"{other} {value}".strip()
            if item not in conds:
                conds.append(item)
    for sec, num in MENTION.findall(text):
        other = f"{sec} {int(num)}"
        if other != code and other in known and other not in mentions:
            if not any(c.startswith(other + " ") or c == other for c in conds):
                mentions.append(other)
    return ", ".join(conds), ", ".join(mentions)


# ======================================================================== draft
def draft(reef3d: Path | None, catalog_dir: Path = CATALOG) -> list[dict]:
    reef3d_commands = json.loads((catalog_dir / "reef3d.json").read_text())["commands"]
    tagged = {k: v.get("modules", "") for k, v in reef3d_commands.items()}
    usage = code_usage(reef3d, tagged)
    rows = []
    for program, file in (("reef3d", "ctrl.txt"), ("divemesh", "control.txt")):
        catalog = json.loads((catalog_dir / f"{program}.json").read_text())
        commands = catalog["commands"]
        known = set(commands)
        sections = catalog.get("sections", {})
        for code in sorted(commands, key=_key_number):
            entry = commands[code]
            node, why_node = place(program, code)
            lvl, why_level = level(program, code, entry, node)
            if program == "reef3d":
                solver, solver_from = solvers(code, entry, node, usage)
            else:
                solver, solver_from = "", "DIVEMesh"
            cond, mentions = conditions(code, entry, known)
            options = entry.get("options") or {}
            rows.append(
                {
                    "program": "REEF3D" if program == "reef3d" else "DIVEMesh",
                    "file": file,
                    "key": code,
                    "section": f"{code.split()[0]} {sections.get(code.split()[0], '')}".strip(),
                    "title": entry.get("title", ""),
                    "node": node,
                    "node_title": NODES.get(node, ""),
                    "level": lvl,
                    "solvers": solver,
                    "solvers_from": solver_from,
                    "conditions": cond,
                    "mentions": mentions,
                    "values": entry.get("values", ""),
                    "repeat": "yes" if entry.get("repeat") else "",
                    "options": "; ".join(f"{k}: {v}" for k, v in options.items())[:300],
                    "default": " ".join(entry.get("default") or []),
                    "in_guide": "" if entry.get("documented", True) else "no",
                    "read_by_program": "" if entry.get("in_program", True) else "no",
                    "why_node": why_node,
                    "why_level": why_level,
                }
            )
    return rows


def schema(rows: list[dict]) -> dict:
    """The schema as the GUI reads it."""
    return {
        "version": 1,
        "levels": list(LEVELS),
        "solvers": SOLVERS | {"W": "SEASTATE"},
        "nodes": [
            {"id": node, "title": title, "switch": switch, "parent": node.rpartition(".")[0]}
            for node, title, switch in TREE
        ],
        "commands": {
            f"{r['file']}:{r['key']}": {
                "node": r["node"],
                "level": r["level"],
                "solvers": r["solvers"].split(),
                "conditions": [c for c in r["conditions"].split(", ") if c],
            }
            for r in rows
        },
    }


# ====================================================================== workbook
COLUMNS = [
    # (row field, header, width, editable)
    ("program", "Program", 10, False),
    ("key", "Key", 8, False),
    ("title", "Title", 46, False),
    ("node", "Node", 30, True),
    ("node_title", "Node title", 30, False),
    ("level", "Level", 10, True),
    ("solvers", "Solvers", 9, True),
    ("reviewed", "Reviewed", 9, True),
    ("note", "Note", 30, True),
    ("conditions", "Conditions (from text)", 22, False),
    ("mentions", "Mentions", 22, False),
    ("solvers_from", "Solvers from", 22, False),
    ("why_node", "Why node", 16, False),
    ("why_level", "Why level", 20, False),
    ("values", "Values", 7, False),
    ("repeat", "Repeat", 7, False),
    ("default", "Default", 10, False),
    ("options", "Options", 40, False),
    ("in_guide", "In guide", 8, False),
    ("read_by_program", "Read by program", 9, False),
    ("section", "Section", 24, False),
    ("file", "File", 10, False),
]


def write_workbook(rows: list[dict], path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.formatting.rule import FormulaRule
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    head_font = Font(name="Arial", bold=True, color="FFFFFF")
    head_fill = PatternFill("solid", fgColor="1F4E79")
    edit_fill = PatternFill("solid", fgColor="FFF2CC")
    body_font = Font(name="Arial", size=10)
    bold = Font(name="Arial", size=10, bold=True)

    wb = Workbook()

    # ---- read me
    info = wb.active
    info.title = "Read me"
    lines = [
        ("LAGOON set-up GUI: draft hierarchy of all input keys", bold),
        ("", None),
        ("Keys sheet: one row per command of ctrl.txt (REEF3D) and control.txt (DIVEMesh).", None),
        (
            "Yellow columns are yours: Node, Level, Solvers, Reviewed, Note. "
            "The rest is the draft's evidence.",
            None,
        ),
        (
            "Node: pick from the list (Tree sheet). "
            "Level: Basic (a first run), Standard, Expert (numerics), Hidden.",
            None,
        ),
        (
            "Solvers: letters S F N C (SFLOW, FNPF, NHFLOW, CFD), W for SEASTATE; "
            "empty = not known yet.",
            None,
        ),
        (
            "Reviewed: type x when a row is checked. Rows the draft is unsure about are shaded.",
            None,
        ),
        (
            "Tree sheet: the nodes in order, the key that switches a node on, "
            "and live counts per level.",
            None,
        ),
        (
            "Summary sheet: how many keys a user of each solver sees at each level "
            "(updates as you edit).",
            None,
        ),
        ("", None),
        ("Back to the schema: python tools/gui_schema.py build gui_schema_review.xlsx", None),
        (
            "ctrl.txt and control.txt stay the file format; "
            "the schema only decides where each key is shown.",
            None,
        ),
    ]
    for i, (text, font) in enumerate(lines, start=1):
        cell = info.cell(row=i, column=1, value=text)
        cell.font = font or body_font
    info.column_dimensions["A"].width = 110

    # ---- tree
    tree = wb.create_sheet("Tree")
    tree_head = [
        "Node",
        "Title",
        "Parent",
        "Switched on by",
        "REEF3D keys",
        "DIVEMesh keys",
        "Basic",
        "Standard",
        "Expert",
        "Hidden",
        "Not reviewed",
    ]
    for col, text in enumerate(tree_head, start=1):
        c = tree.cell(row=1, column=col, value=text)
        c.font, c.fill = head_font, head_fill
    n_rows = len(rows) + 1
    rng = lambda col: f"Keys!${col}$2:${col}${n_rows}"  # noqa: E731
    node_col = get_column_letter(4)
    level_col = get_column_letter(6)
    prog_col = get_column_letter(1)
    rev_col = get_column_letter(8)
    for r, (node, title, switch) in enumerate(TREE, start=2):
        depth = node.count(".")
        tree.cell(row=r, column=1, value=node).font = bold if depth == 0 else body_font
        tree.cell(row=r, column=2, value=("    " * depth) + title).font = (
            bold if depth == 0 else body_font
        )
        tree.cell(row=r, column=3, value=node.rpartition(".")[0]).font = body_font
        tree.cell(row=r, column=4, value=switch).font = body_font
        tree.cell(
            row=r, column=5, value=f'=COUNTIFS({rng(node_col)},A{r},{rng(prog_col)},"REEF3D")'
        )
        tree.cell(
            row=r, column=6, value=f'=COUNTIFS({rng(node_col)},A{r},{rng(prog_col)},"DIVEMesh")'
        )
        for col, lvl in zip(range(7, 11), ("Basic", "Standard", "Expert", "Hidden"), strict=True):
            tree.cell(
                row=r, column=col, value=f'=COUNTIFS({rng(node_col)},A{r},{rng(level_col)},"{lvl}")'
            )
        tree.cell(row=r, column=11, value=f'=COUNTIFS({rng(node_col)},A{r},{rng(rev_col)},"")')
        for col in range(5, 12):
            tree.cell(row=r, column=col).font = body_font
    last = len(TREE) + 1
    tree.cell(row=last + 1, column=2, value="Total").font = bold
    for col in range(5, 12):
        letter = get_column_letter(col)
        tree.cell(row=last + 1, column=col, value=f"=SUM({letter}2:{letter}{last})").font = bold
    for col, width in zip("ABCDEFGHIJK", (30, 44, 22, 16, 11, 13, 8, 10, 8, 8, 13), strict=True):
        tree.column_dimensions[col].width = width
    tree.freeze_panes = "A2"

    # ---- keys
    keys = wb.create_sheet("Keys")
    for col, (_, header, width, _editable) in enumerate(COLUMNS, start=1):
        c = keys.cell(row=1, column=col, value=header)
        c.font, c.fill = head_font, head_fill
        c.alignment = Alignment(wrap_text=True, vertical="top")
        keys.column_dimensions[get_column_letter(col)].width = width
    for r, row in enumerate(rows, start=2):
        for col, (field, _, _, editable) in enumerate(COLUMNS, start=1):
            value = row.get(field, "")
            c = keys.cell(row=r, column=col, value=value if value != "" else None)
            c.font = body_font
            if editable:
                c.fill = edit_fill
    keys.freeze_panes = "D2"
    keys.auto_filter.ref = f"A1:{get_column_letter(len(COLUMNS))}{n_rows}"

    node_list = DataValidation(type="list", formula1=f"=Tree!$A$2:$A${last}", allow_blank=False)
    node_list.error, node_list.errorTitle = "Pick a node of the Tree sheet", "Node"
    level_list = DataValidation(type="list", formula1='"Basic,Standard,Expert,Hidden"')
    keys.add_data_validation(node_list)
    keys.add_data_validation(level_list)
    node_list.add(f"D2:D{n_rows}")
    level_list.add(f"F2:F{n_rows}")

    unsure = PatternFill("solid", fgColor="F8CBAD")
    why_node_col = get_column_letter([c[0] for c in COLUMNS].index("why_node") + 1)
    from_col = get_column_letter([c[0] for c in COLUMNS].index("solvers_from") + 1)
    keys.conditional_formatting.add(
        f"A2:C{n_rows}",
        FormulaRule(
            formula=[f'AND($H2="",OR(${why_node_col}2="no rule",AND($A2="REEF3D",$G2="")))'],
            fill=unsure,
        ),
    )
    _ = from_col

    # ---- summary
    summary = wb.create_sheet("Summary")
    summary.cell(
        row=1,
        column=1,
        value=(
            "What a user of each solver sees (REEF3D keys whose Solvers contain the letter, "
            "plus keys with no solver yet)"
        ),
    ).font = bold
    heads = [
        "Solver",
        "Letter",
        "Basic",
        "Basic + Standard",
        "All but Hidden",
        "Of these with no solver yet",
    ]
    for col, text in enumerate(heads, start=1):
        c = summary.cell(row=3, column=col, value=text)
        c.font, c.fill = head_font, head_fill
    sol_col = get_column_letter(7)
    for r, (letter, name) in enumerate(list(SOLVERS.items()) + [("W", "SEASTATE")], start=4):
        summary.cell(row=r, column=1, value=name).font = body_font
        summary.cell(row=r, column=2, value=letter).font = body_font
        base = f'{rng(prog_col)},"REEF3D"'
        tagged = f'{rng(sol_col)},"*{letter}*"'
        untagged = f'{rng(sol_col)},""'
        summary.cell(
            row=r,
            column=3,
            value=(
                f'=COUNTIFS({base},{tagged},{rng(level_col)},"Basic")'
                f'+COUNTIFS({base},{untagged},{rng(level_col)},"Basic")'
            ),
        )
        summary.cell(
            row=r,
            column=4,
            value=(
                f'=C{r}+COUNTIFS({base},{tagged},{rng(level_col)},"Standard")'
                f'+COUNTIFS({base},{untagged},{rng(level_col)},"Standard")'
            ),
        )
        summary.cell(
            row=r,
            column=5,
            value=(
                f'=D{r}+COUNTIFS({base},{tagged},{rng(level_col)},"Expert")'
                f'+COUNTIFS({base},{untagged},{rng(level_col)},"Expert")'
            ),
        )
        summary.cell(
            row=r, column=6, value=f'=COUNTIFS({base},{untagged},{rng(level_col)},"<>Hidden")'
        )
        for col in range(3, 7):
            summary.cell(row=r, column=col).font = body_font
    r = 10
    summary.cell(row=r, column=1, value="All keys").font = bold
    summary.cell(row=r + 1, column=1, value="REEF3D").font = body_font
    summary.cell(row=r + 1, column=2, value=f'=COUNTIF({rng(prog_col)},"REEF3D")')
    summary.cell(row=r + 2, column=1, value="DIVEMesh").font = body_font
    summary.cell(row=r + 2, column=2, value=f'=COUNTIF({rng(prog_col)},"DIVEMesh")')
    summary.cell(row=r + 3, column=1, value="Reviewed").font = body_font
    summary.cell(row=r + 3, column=2, value=f'=COUNTIF({rng(rev_col)},"?*")')
    summary.cell(row=r + 4, column=1, value="In Unsorted").font = body_font
    summary.cell(row=r + 4, column=2, value=f'=COUNTIF({rng(node_col)},"unsorted")')
    summary.cell(row=r + 5, column=1, value="REEF3D, no solver yet").font = body_font
    summary.cell(
        row=r + 5, column=2, value=f'=COUNTIFS({rng(prog_col)},"REEF3D",{rng(sol_col)},"")'
    )
    for col, width in zip("ABCDEF", (24, 8, 10, 17, 15, 26), strict=True):
        summary.column_dimensions[col].width = width

    wb.move_sheet("Summary", offset=-2)
    wb.save(path)


def read_workbook(path: Path) -> list[dict]:
    """The rows of a reviewed workbook (the Keys sheet), with the reviewer's
    Node, Level and Solvers."""
    from openpyxl import load_workbook

    sheet = load_workbook(path, data_only=True)["Keys"]
    headers = [c.value for c in next(sheet.iter_rows(max_row=1))]
    fields = {header: field for field, header, _, _ in COLUMNS}
    rows = []
    for values in sheet.iter_rows(min_row=2, values_only=True):
        row = {
            fields[h]: ("" if v is None else str(v))
            for h, v in zip(headers, values, strict=False)
            if h in fields
        }
        if row.get("key"):
            if row["node"] not in NODES:
                raise SystemExit(f"{row['program']} {row['key']}: unknown node {row['node']!r}")
            rows.append(row)
    return rows


def report(rows: list[dict]) -> str:
    lines = []
    by_program = Counter(r["program"] for r in rows)
    lines.append("keys: " + ", ".join(f"{p} {n}" for p, n in by_program.items()))
    lines.append(
        "levels: " + ", ".join(f"{k} {v}" for k, v in Counter(r["level"] for r in rows).items())
    )
    lines.append(
        "unsorted: "
        + ", ".join(r["program"] + " " + r["key"] for r in rows if r["node"] == "unsorted")
    )
    src = Counter(r["solvers_from"].split(" (")[0] for r in rows if r["program"] == "REEF3D")
    lines.append("solvers from: " + ", ".join(f"{k} {v}" for k, v in src.most_common()))
    for letter, name in list(SOLVERS.items()) + [("W", "SEASTATE")]:
        mine = [
            r
            for r in rows
            if r["program"] == "REEF3D" and (letter in r["solvers"].split() or not r["solvers"])
        ]
        basic = sum(r["level"] == "Basic" for r in mine)
        std = basic + sum(r["level"] == "Standard" for r in mine)
        lines.append(f"{name}: Basic {basic}, +Standard {std}, all {len(mine)}")
    parents = {n.rpartition(".")[0] for n, _, _ in TREE}
    empty = [
        n
        for n, _, _ in TREE
        if "." in n and n not in parents and not any(r["node"] == n for r in rows)
    ]
    lines.append("empty nodes: " + ", ".join(empty))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("draft", help="draft the hierarchy from the catalogue and the sources")
    d.add_argument(
        "--reef3d", type=Path, help="REEF3D source tree (for the solvers of untagged keys)"
    )
    d.add_argument(
        "--catalog", type=Path, default=CATALOG, help="folder of reef3d.json, divemesh.json"
    )
    d.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("build", help="the schema from a reviewed workbook")
    b.add_argument("workbook", type=Path)
    b.add_argument("--out", type=Path, default=CATALOG, help="default: LAGOON's catalogue")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "draft":
        rows = draft(args.reef3d, args.catalog)
        write_workbook(rows, args.out / "gui_schema_review.xlsx")
        (args.out / "gui_schema_draft.json").write_text(json.dumps(schema(rows), indent=1) + "\n")
    else:
        rows = read_workbook(args.workbook)
        (args.out / "gui_schema.json").write_text(json.dumps(schema(rows), indent=1) + "\n")
    print(report(rows))


if __name__ == "__main__":
    main()
