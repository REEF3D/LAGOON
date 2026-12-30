# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The set-up of a case from its input files, before (or beside) any results.

DIVEMesh's ``control.txt`` gives the domain (B 10), the grid (B 1, B 2), the kinds of
the domain's sides (C 11 - C 16), the solids (S) and the bed (T, ``geo.dat``).
REEF3D's ``ctrl.txt`` gives the still water level (F 60), the waves (B 90 - B 108),
the gauges and probes (P), floating bodies and their moorings (X), and the
direct forcing and porous structures (A 581 - A 589, B 210 - B 291).

:func:`read_setup` reads both into a :class:`CaseSetup`; :meth:`CaseSetup.marks`
turns them into :class:`Mark` s, lines, points and labels in groups (domain, sides,
zones, waves, gauges, ...) that the "Case set-up" item draws in the 3D view and the
set-up sketch (``lagoon-setup``) draws in plan and side view::

    setup = read_setup("~/runs/flume")
    print(setup.describe())
    for mark in setup.marks():
        print(mark.group, mark.legend, len(mark.segments))
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lagoonviz.core.data.controlfile import (
    CONTROL,
    CTRL,
    ControlFile,
    read_commands,
)
from lagoonviz.core.data.divemesh_grid import PREVIEW
from lagoonviz.core.data.refinement import (
    Refinement,
    level_color,
    outline,
    plan_refinement,
)
from lagoonviz.core.kinds import SETUP_GROUPS

log = logging.getLogger(__name__)

__all__ = [
    "CONTROL",
    "CTRL",
    "GEO",
    "GROUPS",
    "CaseSetup",
    "Commands",
    "Mark",
    "Refinement",
    "has_inputs",
    "read_commands",
    "read_setup",
]

#: the control files, as the set-up reads them (a ControlFile)
Commands = ControlFile

GEO = "geo.dat"
#: REEF3D::CORAL's model (Z 40 1)
CORAL = "coral.txt"
#: the code of a part of coral.txt in the set-up's marks (its occurrence: the item)
CORAL_PART = "part"
#: geo.dat points drawn at most (a random sample of larger sets)
GEO_POINTS = 200_000

#: groups of marks: name -> label (each is a property "show_<name>" of the item)
GROUPS = SETUP_GROUPS

#: the sides of the domain (C 11 - C 16): number -> (axis, at the end, name)
SIDES = {
    1: (0, False, "x min"),
    4: (0, True, "x max"),
    3: (1, False, "y min"),
    2: (1, True, "y max"),
    5: (2, False, "bottom"),
    6: (2, True, "top"),
}
#: kinds of sides: C 1x value -> (name, colour)
SIDE_KINDS = {
    1: ("inflow", "#22b5c9"),
    2: ("outflow", "#e0892b"),
    3: ("symmetry", "#b18be0"),
    6: ("wave generation", "#2f7fd8"),
    7: ("numerical beach", "#2aa876"),
    21: ("wall", "#7d8796"),
}

COLORS = {
    "domain": "#8a94a6",
    "water": "#3b8fd9",
    "generation": "#2f7fd8",
    "beach": "#2aa876",
    "waves": "#2f7fd8",
    "gauges": "#f2b134",
    "probes": "#e8706a",
    "sections": "#c58af0",
    "forces": "#ff8c42",
    "bodies": "#ff5d5d",
    "moorings": "#d9a066",
    "structures": "#9aa3ad",
    "regions": "#4fb3a9",
    "solids": "#a0a8b4",
    "bed": "#b08d57",
    "corridor": "#ffd84a",  # the banks and their points: yellow, as when dragged
    "river": "#ffd84a",  # the river drawn on the map: yellow, as when drawn
    "curvgrid": "#7f9cc0",
    "refinement": "#e07b39",
    "multiblock": "#ffd84a",  # the blocks' outlines, corners and points: yellow, as when dragged
    "issues": "#ff3b30",
    "coral": "#e07b39",
    "hydraulic": "#ff5da2",  # weirs, gates, bridges, culverts, pumps (structures.dat)
    "vegetation": "#4caf50",
    "loads": "#b86bff",  # loads and the mud bed's areas (transport.dat)
}
#: the colours of the cells' quality classes (multiblock.CLASSES; good cells are not marked)
QUALITY_COLORS = {"fair": "#ffb020", "poor": "#ff5a36", "folded": "#a0001b"}

SOLVERS = {2: "SFLOW", 3: "FNPF", 5: "NHFLOW", 6: "CFD", 7: "SEASTATE"}
#: solvers whose grid REEF3D scales to σ (0 - 1) and stretches from the bed to the water
SIGMA_SOLVERS = ("FNPF", "NHFLOW")


# ======================================================================== files
def reads_geo_dat(folder: str | Path, control: ControlFile | None = None) -> bool:
    """Whether DIVEMesh reads the case's geo.dat: G 10 1 in its control.txt (``control``:
    as it is being edited). A folder without control.txt: taken as yes. A geo.dat
    DIVEMesh leaves out is another case's, left in the folder: not shown with this
    one, nor its place's map."""
    folder = Path(folder)
    if folder.is_file() or folder.suffix == ".lagoon":
        folder = folder.parent
    path = folder / "control.txt"
    if not path.is_file():
        return True
    if control is None:
        try:
            control = ControlFile.read(path)
        except Exception:  # noqa: BLE001 (a control.txt that does not read: as before)
            return True
    return control.int("G 10", 0) > 0 or made_for_case(folder, control)


def made_for_case(folder: Path, control: ControlFile) -> bool:
    """Whether LAGOON made the folder's geo.dat for this case: its LAGOON_geo.dat.json
    fits geo.dat as it is, the case's georeference and its domain (B 10), the domain
    much of the area geo.dat was made for. (Made, but G 10 1 not saved yet.)"""
    from lagoonviz.core.geo import recipe as recipes

    made = recipes.read(folder)
    if not made:
        return False
    georef = None
    try:
        from lagoon_format.geo import FILE, Georef

        if (folder / FILE).is_file():
            georef = Georef.from_json((folder / FILE).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 (no georeference that reads)
        georef = None
    box = control.values("B 10")
    domain = [float(v) for v in box[:4]] if box and len(box) >= 4 else None
    if recipes.stale(made, georef, domain):
        return False
    area = made.get("domain")
    if domain is None or not area or len(area) < 4:
        return True
    ix = max(0.0, min(domain[1], area[1]) - max(domain[0], area[0]))
    iy = max(0.0, min(domain[3], area[3]) - max(domain[2], area[2]))
    a = (domain[1] - domain[0]) * (domain[3] - domain[2])
    b = (area[1] - area[0]) * (area[3] - area[2])
    union = a + b - ix * iy
    return union > 0 and ix * iy / union > 0.1


def has_inputs(case_dir: str | Path) -> bool:
    """True if a folder holds REEF3D or DIVEMesh input (ctrl.txt or control.txt, or
    the copies of ctrl.txt REEF3D keeps in REEF3D_Case)."""
    case_dir = Path(case_dir)
    return (case_dir / CONTROL).is_file() or ctrl_file(case_dir) is not None


def ctrl_file(case_dir: str | Path) -> Path | None:
    """The case's ctrl.txt; without one, the newest copy REEF3D kept of it in
    REEF3D_Case (``ctrl-<run>.txt``, one per run)."""
    case_dir = Path(case_dir)
    if (case_dir / CTRL).is_file():
        return case_dir / CTRL
    copies = sorted((case_dir / "REEF3D_Case").glob("ctrl-*.txt"))
    return copies[-1] if copies else None


# ======================================================================== marks
@dataclass
class Mark:
    """One sign of the set-up: lines, points and labels of one command (or of the
    domain), in one colour."""

    group: str
    #: what it is, for the legend of the sketch: "wave gauge (P 51)"
    legend: str
    color: str
    #: (n, 2, 3): start and end of each line
    segments: np.ndarray = field(default_factory=lambda: np.zeros((0, 2, 3)))
    #: (m, 3): dots
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    #: (text, (x, y, z))
    labels: list[tuple[str, tuple[float, float, float]]] = field(default_factory=list)
    #: the command it shows ("P 51"; "" for the domain and the sides) and which line
    code: str = ""
    occurrence: int = 0
    #: filled areas (relaxation zones, the still water): (k, 3, 3) triangles
    faces: np.ndarray | None = None
    #: the file of the command: "control.txt" (DIVEMesh) or "ctrl.txt" (REEF3D)
    file: str = "ctrl.txt"
    #: drawn only while it is the one chosen in the set-up (a part of a built solid)
    quiet: bool = False
    #: the surface of a solid, (k, 3, 3) triangles turned outwards: drawn as a body
    body: np.ndarray | None = None


def _segments(points: list) -> np.ndarray:
    return np.asarray(points, float).reshape(-1, 2, 3)


def _box_edges(xs, xe, ys, ye, zs, ze) -> np.ndarray:
    c = [(x, y, z) for z in (zs, ze) for y in (ys, ye) for x in (xs, xe)]
    pairs = [
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7),
        (0, 2),
        (1, 3),
        (4, 6),
        (5, 7),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ]
    return _segments([(c[a], c[b]) for a, b in pairs])


def _rect(xs, xe, ys, ye, z) -> np.ndarray:
    c = [(xs, ys, z), (xe, ys, z), (xe, ye, z), (xs, ye, z)]
    return _segments([(c[i], c[(i + 1) % 4]) for i in range(4)])


def _rect_faces(xs, xe, ys, ye, z) -> np.ndarray:
    a, b, c, d = (xs, ys, z), (xe, ys, z), (xe, ye, z), (xs, ye, z)
    return np.asarray([(a, b, c), (a, c, d)], float)


def _circle(centre, radius: float, axis: int, n: int = 48) -> np.ndarray:
    others = [i for i in range(3) if i != axis]
    phi = np.linspace(0.0, 2 * math.pi, n + 1)
    ring = np.zeros((n + 1, 3))
    ring[:, axis] = centre[axis]
    ring[:, others[0]] = centre[others[0]] + radius * np.cos(phi)
    ring[:, others[1]] = centre[others[1]] + radius * np.sin(phi)
    return np.stack([ring[:-1], ring[1:]], axis=1)


def _cylinder(axis: int, centre2, start: float, end: float, r1: float, r2: float | None = None):
    """Edges of a cylinder (cone) along an axis: the two rings and four lines."""
    r2 = r1 if r2 is None else r2
    others = [i for i in range(3) if i != axis]

    def point(t, a, b):
        p = [0.0, 0.0, 0.0]
        p[axis], p[others[0]], p[others[1]] = t, a, b
        return p

    rings = [
        _circle(point(start, *centre2), r1, axis),
        _circle(point(end, *centre2), r2, axis),
    ]
    lines = []
    for angle in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
        ca, sa = math.cos(angle), math.sin(angle)
        lines.append(
            (
                point(start, centre2[0] + r1 * ca, centre2[1] + r1 * sa),
                point(end, centre2[0] + r2 * ca, centre2[1] + r2 * sa),
            )
        )
    return np.concatenate([*rings, _segments(lines)])


def _prism(axis: int, profile, across) -> np.ndarray:
    """Edges of a prism: a profile of (a, z) points in the plane of a horizontal
    axis (0: x, 1: y) and z, drawn at both ends of ``across`` (the other horizontal
    axis) and joined there. Corners that fall together (a wedge's) are drawn once."""
    corners = []
    for a, z in profile:
        if not corners or abs(a - corners[-1][0]) + abs(z - corners[-1][1]) > 1e-12:
            corners.append((a, z))
    if (
        len(corners) > 1
        and abs(corners[0][0] - corners[-1][0]) + abs(corners[0][1] - corners[-1][1]) <= 1e-12
    ):
        corners.pop()

    def point(a, z, b):
        return (a, b, z) if axis == 0 else (b, a, z)

    lines = []
    for b in across:
        for i, (a, z) in enumerate(corners):
            a2, z2 = corners[(i + 1) % len(corners)]
            lines.append((point(a, z, b), point(a2, z2, b)))
    for a, z in corners:
        lines.append((point(a, z, across[0]), point(a, z, across[1])))
    return _segments(lines)


def _sphere(centre, radius: float) -> np.ndarray:
    return np.concatenate([_circle(centre, radius, axis) for axis in range(3)])


def _tilted_cylinder(start, end, r1: float, r2: float) -> np.ndarray:
    """A cylinder (cone) between two points: rings at both ends and four lines."""
    a, b = np.asarray(start, float), np.asarray(end, float)
    axis = b - a
    length = np.linalg.norm(axis)
    if length < 1e-12:
        return _sphere(a, max(r1, r2))
    axis /= length
    helper = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    phi = np.linspace(0.0, 2 * math.pi, 49)
    rings = []
    for centre, r in ((a, r1), (b, r2)):
        ring = centre + r * (np.outer(np.cos(phi), u) + np.outer(np.sin(phi), v))
        rings.append(np.stack([ring[:-1], ring[1:]], axis=1))
    lines = [(a + r1 * d, b + r2 * d) for d in (u, v, -u, -v)]
    return np.concatenate([*rings, _segments(lines)])


def _hull_edges(corners) -> np.ndarray:
    """Edges of a convex solid from its corners (the edges of its hull's faces)."""
    from lagoonviz.core.data.divemesh import _convex

    triangles = np.asarray(_convex(np.asarray(corners, float)), float)
    return _feature_edges(triangles)


def _feature_edges(triangles: np.ndarray, angle: float = 20.0) -> np.ndarray:
    """The edges of a triangle soup where the faces meet at a crease (or at a border):
    the outline of a solid without the lines across its flat faces."""
    from lagoonviz.core.data.mesh import crease_edges

    return crease_edges(triangles, angle)


# ======================================================================== the set-up
@dataclass
class CaseSetup:
    """What the input files of a case say (see the module docstring)."""

    path: Path
    control: ControlFile
    ctrl: ControlFile
    #: the domain: xs, xe, ys, ye, zs, ze (None: not known)
    domain: tuple[float, float, float, float, float, float] | None = None
    #: cells in x, y and z (None: not known)
    cells: tuple[int, int, int] | None = None
    #: the kinds of the sides: side number (1 - 6) -> C 1x value
    sides: dict[int, int] = field(default_factory=dict)
    #: still water level (F 60), None if not given
    water_level: float | None = None
    #: what could not be shown, for the user
    notes: list[str] = field(default_factory=list)
    #: where the domain came from when control.txt does not give it ("the results")
    domain_from: str = ""
    #: the river corridor (corridor.json; a lagoonviz.core.corridor.Corridor) or None
    corridor: object | None = None
    #: the river drawn on the map (river.json): its line (n, 2), upstream first, or None
    river_line: object | None = None
    #: the curvilinear grid REEF3D reads with G 50 2: (x, y, zb) of curvgrid.dat
    curvgrid: tuple | None = None
    #: the multi-block grid (blocks.json; a lagoonviz.core.multiblock.Topology) or None
    multiblock: object | None = None
    #: the blocks REEF3D reads with G 50 1: [(x, y, zb), ...] of blocks.dat
    blocksgrid: list | None = None
    #: counts the writes of corridor.json and curvgrid.dat (files_changed)
    files_revision: int = 0
    _bed: tuple | None = None
    _marks: list[Mark] | None = None
    _refinement: tuple | None = None
    _meshes: dict = field(default_factory=dict)
    _revisions: tuple[int, int, int] | None = (-1, -1, -1)

    # ------------------------------------------------------------- facts
    @property
    def solver(self) -> str:
        """The REEF3D module of ctrl.txt (A 10): "CFD", "NHFLOW", ... ("" without ctrl.txt)."""
        if not self.ctrl:
            return ""
        return SOLVERS.get(self.ctrl.int("A 10", 6), "REEF3D")

    @property
    def files(self) -> list[str]:
        """The input files found in the case folder."""
        from lagoonviz.core.data.hulls import HULL, hull_names

        names = [CONTROL, CTRL, GEO, "solid.stl", *(hull_names(self.ctrl) or [HULL]), CORAL]
        found = [name for name in names if (self.path / name).is_file()]
        if CTRL not in found and self.ctrl.path is not None and self.ctrl.path.is_file():
            found.insert(1, f"{self.ctrl.path.parent.name}/{self.ctrl.path.name}")
        if self.domain_from:
            found.append(f"domain from {self.domain_from}")
        return found

    @property
    def two_d(self) -> bool:
        return self.cells is not None and self.cells[1] == 1

    @property
    def waves(self) -> bool:
        """REEF3D makes waves (B 90 1, or a wave generation method B 98)."""
        return self.ctrl.int("B 90", 0) > 0 or self.ctrl.int("B 98", 0) > 0

    @property
    def spacing(self) -> tuple[float, float, float] | None:
        """The cell size in x, y and z of a uniform grid (None: not known)."""
        if self.domain is None or self.cells is None:
            return None
        xs, xe, ys, ye, zs, ze = self.domain
        nx, ny, nz = self.cells
        return ((xe - xs) / max(nx, 1), (ye - ys) / max(ny, 1), (ze - zs) / max(nz, 1))

    @property
    def stretched(self) -> bool:
        """The grid is stretched (B 101 - B 103): only DIVEMesh knows its lines."""
        return any(self.control.int(f"B {c}", 0) > 0 for c in (101, 102, 103))

    def refresh(self) -> bool:
        """Read the facts again after the files were edited (True if they changed)."""
        revisions = (self.control.revision, self.ctrl.revision, self.files_revision)
        if revisions == self._revisions:
            return False
        _read_curvilinear(self)
        if not self.domain_from or "B 10" in self.control:  # the results' extent stays
            self.domain = _domain(self)
            if self.domain is not None:
                self.domain_from = ""
        self.cells = _cells(self)
        self.sides = _sides(self)
        self.water_level = _water_level(self)
        self._marks = None
        self._refinement = None
        self._meshes.clear()
        self._revisions = revisions
        return True

    # ------------------------------------------------------------- the bed
    def geo_points(self, limit: int = GEO_POINTS) -> np.ndarray:
        """The points of geo.dat (a random sample of ``limit`` at most), (n, 3)."""
        if self._bed is None:
            self._bed = (read_geo(self.path / GEO, self.control),)
        points = self._bed[0]
        if len(points) > limit:
            pick = np.random.default_rng(0).choice(len(points), limit, replace=False)
            points = points[np.sort(pick)]
        return points

    def files_changed(self) -> None:
        """corridor.json or curvgrid.dat was written: read them when next asked."""
        self.files_revision += 1

    def geo_changed(self) -> None:
        """geo.dat was written again: read it when next asked."""
        self._bed = None
        self._marks = None
        self._refinement = None
        self._meshes.clear()
        self._revisions = None  # the domain of a σ-grid follows the bed

    def use_domain(self, low, high, source: str) -> None:
        """Take the domain from elsewhere (the extent of a run's results) when the
        input files do not give it: no control.txt, or no B 10 in it."""
        if self.domain is not None:
            return
        self.domain = (
            float(low[0]),
            float(high[0]),
            float(low[1]),
            float(high[1]),
            float(low[2]),
            float(high[2]),
        )
        self.domain_from = source
        self.cells = _cells(self)
        self.sides = _sides(self)
        self._marks = None
        self._refinement = None
        self._meshes.clear()

    # ------------------------------------------------------------- the sketch
    def refinement(self) -> Refinement | None:
        """The mesh refinement (G 1 levels; boxes G 10 or, in CFD, G 15 and G 16) as
        REEF3D lays it out, see :mod:`.refinement`; None without refinement."""
        self.refresh()
        # (a stretched grid is DIVEMesh's: laid out again when it has run)
        made = self.path / PREVIEW
        stamp = made.stat().st_mtime if self.stretched and made.is_file() else 0.0
        if self._refinement is None or self._refinement[1] != stamp:
            self._refinement = (plan_refinement(self), stamp)
        return self._refinement[0]

    def facts(self) -> list[tuple[str, str]]:
        """The main facts of the input as (label, value) rows, for the sketch's table."""
        self.refresh()
        return _facts(self)

    def bed_raster(self, points: np.ndarray | None = None, size: int | None = None):
        """The bed as a regular raster over the domain: (x, y, z), z (ny, nx), filled
        between the points as DIVEMesh does. From ``points`` (the bed of the results)
        or geo.dat; None without either."""
        self.refresh()
        if points is None:
            if not (self.path / GEO).is_file():
                return None
            self.geo_points()
            points = self._bed[0]
        return _raster(np.asarray(points, float), self.domain, size)

    def solid_mesh(self) -> tuple[np.ndarray, np.ndarray] | None:
        """DIVEMesh's solids as (points, triangles): REEF3D_Solid.vtp, or built from
        control.txt; None without solids."""
        from lagoonviz.core.data.divemesh import find_solids
        from lagoonviz.core.data.reef3d import SolidDataset

        source = find_solids(self.path)
        if source is None:
            return None
        try:
            mesh = SolidDataset(source, self.path).read(0)
        except (OSError, ValueError, KeyError, IndexError):
            return None
        if not len(mesh.triangles):
            return None
        return mesh.points, mesh.triangles

    # ------------------------------------------------------------- signs
    def marks(self) -> list[Mark]:
        """The signs of the set-up: domain, sides, zones, waves, gauges and probes."""
        self.refresh()
        if self._marks is None:
            self._marks = _marks(self)
        return self._marks

    def bounds(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The box all marks fill (the domain, or what the commands place)."""
        if self.domain is not None:
            xs, xe, ys, ye, zs, ze = self.domain
            return np.array([xs, ys, zs]), np.array([xe, ye, ze])
        points = [m.segments.reshape(-1, 3) for m in self.marks() if len(m.segments)]
        points += [m.points for m in self.marks() if len(m.points)]
        if not points:
            return None
        every = np.concatenate(points)
        return every.min(axis=0), every.max(axis=0)

    def describe(self) -> str:
        """The main facts of the input, as text."""
        self.refresh()
        lines = [f"Case set-up of {self.path}"]
        lines.append("  files: " + (", ".join(self.files) or "none"))
        if self.ctrl:
            lines.append(f"  REEF3D module: {self.solver} (A 10)")
        if self.domain is not None:
            xs, xe, ys, ye, zs, ze = self.domain
            lines.append(
                f"  domain: x {xs:g} .. {xe:g}, y {ys:g} .. {ye:g}, z {zs:g} .. {ze:g} m"
                + (f" (from {self.domain_from})" if self.domain_from else "")
            )
        if self.cells is not None:
            nx, ny, nz = self.cells
            spacing = self.spacing
            total = nx * ny * nz
            text = f"  grid: {nx} x {ny} x {nz} = {total:,} cells"
            if spacing is not None and not self.stretched:
                sizes = spacing if ny > 1 else (spacing[0], spacing[2])
                text += " of " + " x ".join(f"{d:.4g}" for d in sizes) + " m"
                text += " (2D)" if ny == 1 else ""
            if self.stretched:
                text += ", stretched (B 101 - B 103)"
            lines.append(text)
        from lagoonviz.core.data.divemesh_grid import read_preview

        grid = read_preview(self.path)
        if grid is not None:
            nx, ny, nz = grid.cells
            sizes = ", ".join(
                f"d{axis} {low:.4g}" + (f" - {high:.4g}" if high > low * 1.0001 else "")
                for axis, (low, high) in zip("xyz", grid.spacing(), strict=True)
            )
            lines.append(
                f"  DIVEMesh's grid: {nx} x {ny} x {nz} = {nx * ny * nz:,} cells, {sizes} m"
            )
        if self.sides:
            parts = []
            for side in (1, 4, 3, 2, 5, 6):
                kind = SIDE_KINDS.get(self.sides.get(side, 21), (str(self.sides.get(side)), ""))[0]
                parts.append(f"{SIDES[side][2]} {kind}")
            lines.append("  sides: " + ", ".join(parts))
        if self.water_level is not None:
            lines.append(f"  still water level: {self.water_level:g} m (F 60)")
        if self.waves:
            from lagoonviz.core.data.controlfile import catalog_for

            kind = self.ctrl.int("B 92", 0)
            info = catalog_for(CTRL).get("B 92")
            name = info.options.get(str(kind), "").rstrip(" *") if info else ""
            text = f"  waves: {name or 'type'} (B 92 {kind})"
            wave = self.ctrl.values("B 93") or self.ctrl.values("B 91")
            if wave and len(wave) >= 2:
                text += f", H {wave[0]:g} m, " + (
                    f"T {wave[1]:g} s" if "B 93" in self.ctrl else f"L {wave[1]:g} m"
                )
            lines.append(text)
        counts = {}
        for mark in self.marks():
            if mark.code and not mark.quiet:
                counts[mark.legend] = counts.get(mark.legend, 0) + 1
        for legend, n in counts.items():
            lines.append(f"  {legend}: {n}")
        processes = (self.control.int("M 10", 0), self.ctrl.int("M 10", 0))
        if all(processes) and processes[0] != processes[1]:
            lines.append(
                f"  M 10 differs: {processes[0]} in control.txt, {processes[1]} in ctrl.txt "
                "(REEF3D stops)"
            )
        for note in self.notes:
            lines.append(f"  note: {note}")
        return "\n".join(lines)


def _option(code: str, value: int) -> str:
    from lagoonviz.core.data.controlfile import catalog_for

    info = catalog_for(CTRL).get(code)
    name = info.options.get(str(value), "") if info else ""
    return name.rstrip(" *").replace('\\"', "")


def _number(value: float) -> str:
    """A number for the table: thin spaces between thousands, 4 significant digits."""
    if abs(value) >= 1e4 and float(value).is_integer():
        return f"{int(value):,}".replace(",", "\u2009")
    return f"{value:.4g}"


def _facts(setup: CaseSetup) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    ctrl, control = setup.ctrl, setup.control
    if ctrl:
        rows.append(("Module", f"REEF3D::{setup.solver} (A 10)"))
    if setup.domain is not None:
        xs, xe, ys, ye, zs, ze = setup.domain
        plan = (
            f"{_number(xe - xs)} × {_number(ye - ys)} m"
            if not setup.two_d
            else f"{_number(xe - xs)} m (2D)"
        )
        if setup.solver in ("FNPF", "NHFLOW", "SFLOW"):
            rows.append(("Domain", f"{plan}, bed to free surface (σ grid)"))
        else:
            rows.append(("Domain", f"{plan}, z {zs:g} – {ze:g} m"))
    if setup.cells is not None:
        nx, ny, nz = setup.cells
        text = f"{nx} × {ny} × {nz} = {_number(nx * ny * nz)}"
        spacing = setup.spacing
        if setup.stretched:
            text += ", stretched"
        elif spacing is not None:
            text += f", dx = {spacing[0]:.4g} m"
        rows.append(("Cells", text))
    if setup.water_level is not None:
        rows.append(("Still water", f"z = {setup.water_level:g} m"))
    if setup.waves:
        kind = ctrl.int("B 92", 0)
        name = _option("B 92", kind) or f"type {kind}"
        text = name[0].upper() + name[1:] if name else name
        wave = ctrl.values("B 93") or ctrl.values("B 91")
        if wave and len(wave) >= 2:
            second = f"T = {wave[1]:g} s" if "B 93" in ctrl else f"L = {wave[1]:g} m"
            text += f", H = {wave[0]:g} m, {second}"
        rows.append(("Waves", text))
        generation = ctrl.int("B 98", 0)
        if generation:
            rows.append(("Generation", f"{_option('B 98', generation) or generation} (B 98)"))
        absorption = ctrl.int("B 99", 0)
        if absorption:
            rows.append(("Absorption", f"{_option('B 99', absorption) or absorption} (B 99)"))
    if 1 in setup.sides.values() or ctrl.int("B 60", 0) > 0:
        discharge = ctrl.value("W 10")
        if discharge:
            rows.append(("Inflow", f"{discharge:g} m³/s (W 10)"))
    end = ctrl.value("N 41")
    if end and end < 1e18:
        rows.append(("Simulated time", f"{end:g} s (N 41)"))
    every = ctrl.value("P 30")
    if every and every > 0:
        rows.append(("Output every", f"{every:g} s (P 30)"))
    elif (ctrl.value("P 20") or 0) > 0:
        rows.append(("Output every", f"{ctrl.int('P 20', 0)} iterations (P 20)"))
    refinement = setup.refinement()
    if refinement is not None:
        count = len(refinement.levels) - 1
        text = f"{count} level{'s' if count > 1 else ''} (G 1), finest "
        text += f"{refinement.levels[-1].size:.3g} m"
        for code in dict.fromkeys(box[0] for box in refinement.boxes):
            boxes = sum(box[0] == code for box in refinement.boxes)
            text += f", {boxes} box{'es' if boxes > 1 else ''} ({code})"
        rows.append(("Refinement", text))
    processes = ctrl.int("M 10", 0) or control.int("M 10", 0)
    if processes:
        rows.append(("Processes", f"{processes} (M 10)"))
    return rows


def _raster(points: np.ndarray, domain, size: int | None = None):
    """Bed points averaged into a regular raster over the domain (or the points'
    box); cells without points are filled from their neighbours, as DIVEMesh
    extends the bed over the whole domain."""
    points = points[np.isfinite(points).all(axis=1)] if len(points) else points
    if len(points) < 3:
        return None
    if domain is not None:
        x0, x1, y0, y1 = domain[:4]
    else:
        (x0, y0), (x1, y1) = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
    lx, ly = max(x1 - x0, 1e-9), max(y1 - y0, 1e-9)
    if size is None:  # about as many cells as points, 400 at most along the longer side
        size = int(np.clip(math.sqrt(len(points)) * 1.2, 40, 400))
    nx = max(2, round(size if lx >= ly else size * lx / ly))
    ny = max(2, round(size if ly > lx else size * ly / lx))
    i = np.clip(((points[:, 0] - x0) / lx * nx).astype(int), 0, nx - 1)
    j = np.clip(((points[:, 1] - y0) / ly * ny).astype(int), 0, ny - 1)
    inside = (
        (points[:, 0] >= x0) & (points[:, 0] <= x1) & (points[:, 1] >= y0) & (points[:, 1] <= y1)
    )
    cell = (j * nx + i)[inside]
    sums = np.bincount(cell, points[inside, 2], nx * ny)
    counts = np.bincount(cell, None, nx * ny)
    z = np.full(nx * ny, np.nan)
    z[counts > 0] = sums[counts > 0] / counts[counts > 0]
    z = z.reshape(ny, nx)
    for _ in range(nx + ny):  # fill the gaps from the neighbours, as DIVEMesh extends the bed
        missing = np.isnan(z)
        if not missing.any():
            break
        padded = np.pad(z, 1, constant_values=np.nan)
        near = np.stack(
            [padded[1 + a : 1 + a + ny, 1 + b : 1 + b + nx] for a in (-1, 0, 1) for b in (-1, 0, 1)]
        )
        valid = np.isfinite(near)
        total = np.where(valid, near, 0.0).sum(axis=0)
        number = valid.sum(axis=0)
        fill = missing & (number >= 1)
        if not fill.any():
            break
        z[fill] = total[fill] / number[fill]
    x = x0 + (np.arange(nx) + 0.5) * lx / nx
    y = y0 + (np.arange(ny) + 0.5) * ly / ny
    return x, y, z


def read_setup(case_dir: str | Path) -> CaseSetup:
    """The set-up of a case folder (or of the folder of a file in it)."""
    case_dir = Path(case_dir).expanduser()
    if case_dir.is_file():
        case_dir = case_dir.parent
    control = read_commands(case_dir / CONTROL)
    ctrl_path = ctrl_file(case_dir)
    ctrl = read_commands(ctrl_path) if ctrl_path is not None else Commands(case_dir / CTRL)
    setup = CaseSetup(case_dir, control, ctrl)
    _read_curvilinear(setup)
    setup.domain = _domain(setup)
    setup.cells = _cells(setup)
    setup.sides = _sides(setup)
    setup.water_level = _water_level(setup)
    setup._revisions = (control.revision, ctrl.revision, setup.files_revision)
    return setup


def _read_curvilinear(setup: CaseSetup) -> None:
    """The river corridor (corridor.json) and, with G 50 2 in ctrl.txt, the
    curvilinear grid (curvgrid.dat); the multi-block grid (blocks.json) and, with G 50
    1, its blocks (blocks.dat): block 0 stands for the curvilinear grid (its sides are
    DIVEMesh's C 11 - C 14)."""
    from lagoonviz.core import corridor, multiblock

    setup.corridor = corridor.read(setup.path)
    setup.river_line = corridor.read_river(setup.path)
    setup.multiblock = multiblock.read(setup.path)
    setup.curvgrid = None
    setup.blocksgrid = None
    if setup.ctrl.int("G 50", 0) == 2:
        setup.curvgrid = corridor.read_grid(setup.path / corridor.GRID_FILE)
    if setup.ctrl.int("G 50", 0) == 1:
        setup.blocksgrid = multiblock.read_blocks(setup.path / multiblock.GRID_FILE)
        if setup.blocksgrid:
            setup.curvgrid = setup.blocksgrid[0]


# ------------------------------------------------------------------ facts
def _domain(setup: CaseSetup) -> tuple | None:
    """B 10 (several boxes: the box around them); else from geo.dat (G 20 with its
    margins G 21, G 22) or the STL (S 2 with S 3).

    FNPF, NHFLOW and SFLOW have σ-grids from the bed to the free surface: REEF3D
    scales DIVEMesh's heights to 0 - 1 (σ) and stretches them from the bed to the
    water, so the domain reaches from the bed's lowest point (geo.dat, else B 10's
    bottom) to the still water (F 60), whatever B 10's heights (e.g. 0 - 1 m for a
    bed of geo.dat from 50 to 300 m, or 0 - 0.8 m for water 0.5 m deep), as
    ParaView shows the results."""
    boxes = [v[:6] for v in setup.control.all("B 10") if len(v) >= 6]
    if boxes:
        b = np.asarray(boxes, float)
        box = [
            float(b[:, 0].min()),
            float(b[:, 1].max()),
            float(b[:, 2].min()),
            float(b[:, 3].max()),
            float(b[:, 4].min()),
            float(b[:, 5].max()),
        ]
        water = setup.ctrl.value("F 60")
        sigma = setup.ctrl.int("A 10", 6) in (2, 3, 5)
        if sigma and water is not None and abs(water) < 1e18:
            if (setup.path / GEO).is_file() and setup.control.int("G 10", 0) > 0:
                points = setup.geo_points()
                if len(points):
                    box[4] = float(points[:, 2].min())
            box[4] = min(box[4], water)
            box[5] = max(water, box[4] + 1e-6)
        if setup.curvgrid is not None:  # B 10 is the logical box: the nodes are where
            grids = setup.blocksgrid or [setup.curvgrid]
            x = np.concatenate([g[0].ravel() for g in grids])
            y = np.concatenate([g[1].ravel() for g in grids])
            box[:4] = [float(x.min()), float(x.max()), float(y.min()), float(y.max())]
        return tuple(box)
    control = setup.control
    if control.int("G 20", 0) > 0 and (setup.path / GEO).is_file():
        points = setup.geo_points()
        if len(points):
            low, high = points.min(axis=0), points.max(axis=0)
            start = control.values("G 21") or [0.0, 0.0, 0.0]
            end = control.values("G 22") or [0.0, 0.0, 0.0]
            start, end = (start + [0.0] * 3)[:3], (end + [0.0] * 3)[:3]
            return (
                float(low[0] - start[0]),
                float(high[0] + end[0]),
                float(low[1] - start[1]),
                float(high[1] + end[1]),
                float(low[2] - start[2]),
                float(high[2] + end[2]),
            )
    return None


def _cells(setup: CaseSetup) -> tuple[int, int, int] | None:
    """B 2 (counts), else from B 1 (the cell size) and the domain."""
    counts = setup.control.values("B 2")
    if counts and len(counts) >= 3 and min(counts[:3]) > 0:
        return int(counts[0]), int(counts[1]), int(counts[2])
    dx = setup.control.value("B 1")
    if dx and dx > 0 and setup.domain is not None:
        xs, xe, ys, ye, zs, ze = setup.domain
        boxes = [v[:6] for v in setup.control.all("B 10") if len(v) >= 6]
        if boxes:  # DIVEMesh counts the levels in B 10's heights (σ-grids: stretched)
            zs, ze = min(b[4] for b in boxes), max(b[5] for b in boxes)
        return (
            max(1, round((xe - xs) / dx)),
            max(1, round((ye - ys) / dx)),
            max(1, round((ze - zs) / dx)),
        )
    return None


def _sides(setup: CaseSetup) -> dict[int, int]:
    sides = {side: setup.control.int(f"C 1{side}", 21) for side in range(1, 7)}
    if setup.cells is not None and setup.cells[1] == 1:  # 2D: the y sides are symmetry planes
        sides[2] = sides[3] = 3
    return sides


def _water_level(setup: CaseSetup) -> float | None:
    level = setup.ctrl.value("F 60")
    if level is None or abs(level) > 1e18:
        return None
    return level


def read_geo(path: Path, control: ControlFile) -> np.ndarray:
    """geo.dat: x y z per line (a letter before them with G 19 1), scaled (G 12) and
    with the sign of z reversed with G 23 1."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return np.zeros((0, 3))
    if control.int("G 19", 0) > 0:
        text = "\n".join(
            line.split(None, 1)[1] if len(line.split()) > 3 else line for line in text.splitlines()
        )
    values = np.array(text.split(), dtype=object)
    try:
        numbers = values.astype(float)
    except ValueError:
        numbers = np.array([v for v in values if _is_number(v)], float)
    numbers = numbers[: len(numbers) // 3 * 3].reshape(-1, 3)
    factors = control.values("G 12")
    if factors and len(factors) >= 3:
        numbers = numbers * np.asarray(factors[:3], float)
    if control.int("G 23", 0) > 0:
        numbers[:, 2] *= -1
    return numbers


def geo_spacing(points: np.ndarray) -> tuple[float, float] | float | None:
    """The spacing of geo.dat's points: (dx, dy) when they lie on a regular grid
    (along the model's axes), else the median distance to the nearest point (in a
    window round the middle of at most some 50 000 points); None for fewer than 2."""
    xy = np.asarray(points, float)[:, :2]
    xy = xy[np.isfinite(xy).all(axis=1)]
    if len(xy) < 2:
        return None
    span = float(np.ptp(xy, axis=0).max()) or 1.0
    xs = np.unique(np.round(xy[:, 0] / span, 7))
    ys = np.unique(np.round(xy[:, 1] / span, 7))
    if len(xs) > 1 and len(ys) > 1 and len(xs) * len(ys) <= 1.05 * len(xy):
        return float(np.median(np.diff(xs))) * span, float(np.median(np.diff(ys))) * span
    most = 50_000
    if len(xy) > most:
        low, high = xy.min(axis=0), xy.max(axis=0)
        middle = np.median(xy, axis=0)
        half = 0.5 * np.sqrt(most / len(xy)) * (high - low)
        inside = (np.abs(xy - middle) <= half).all(axis=1)
        window = xy[inside]
        if len(window) < 100:
            pick = np.random.default_rng(0).choice(len(xy), most, replace=False)
            window = xy[pick]
        xy = window
    from scipy.spatial import cKDTree

    distance, _ = cKDTree(xy).query(xy, k=2)
    nearest = distance[:, 1]
    nearest = nearest[nearest > 0]
    return float(np.median(nearest)) if len(nearest) else None


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


# ------------------------------------------------------------------ the marks
#: ctrl.txt commands drawn as marks: code -> (group, shape, legend, colour)
#:
#: shapes (the values they read):
#:   "staff" x, y: a vertical line over the water column
#:   "line_x" y: a line along x;  "line_y" x: a line along y
#:   "plane_x" x: a section across the domain;  "window_x" x, zs, ze
#:   "point" x, y, z;  "point_xy" x, y: at the water
#:   "segment" xs, xe, ys, ye, zs, ze;  "segment_xy" xs, xe, ys, ye: at the water
#:   "box" xs, xe, ys, ye, zs, ze;  "box_after1", "box_after2": one or
#:   two values, then a box
#:   "box7", "box8": a box with hinge heights (flap wavemakers)
#:   "rect" xs, xe, ys, ye: at the water;  "rect_h": at the level given after them
#:   "zone" xs, xe, ys, ye, d: a line and its band of +- d
#:   "ycyl" xc, zc, ys, ye, r;  "zcyl" xc, yc, zs, ze, r;  "zcyl_full" xc, yc, r
#:   "cyl_tilted" xs, ys, zs, rs, xe, ye, ze, re;  "sphere" xc, yc, zc, r
#:   "wedge_x", "wedge_y" xs, xe, ys, ye, zs, ze: the top from zs at the start to ze
#:   at the end (along x or y), the base at the lower;  "plate_x": then d, a band
#:   of thickness d above that line
#:   "body_cyl_x/y/z" r, h, xc, yc, zc;  "corners6", "corners8": x, y, z of each
#:   "net" D, L, x0, y0, z0: a cylinder hanging down from z0
MARKS = {
    # gauges
    "P 50": ("gauges", "staff", "theoretical wave gauge", COLORS["gauges"]),
    "P 51": ("gauges", "staff", "wave gauge", COLORS["gauges"]),
    "P 58": ("gauges", "staff", "theoretical wave time series", COLORS["gauges"]),
    "P 121": ("gauges", "staff", "bed level gauge", COLORS["bed"]),
    "P 125": ("gauges", "staff", "bed shear stress gauge", COLORS["bed"]),
    "P 140": ("gauges", "staff", "run-up on a cylinder", COLORS["gauges"]),
    "P 52": ("gauges", "line_x", "free surface line in x", COLORS["gauges"]),
    "P 56": ("gauges", "line_y", "free surface line in y", COLORS["gauges"]),
    "P 123": ("gauges", "line_x", "bed profile in x", COLORS["bed"]),
    "P 124": ("gauges", "line_y", "bed profile in y", COLORS["bed"]),
    "P 133": ("gauges", "line_x", "run-up gauge in x", COLORS["gauges"]),
    "P 134": ("gauges", "line_x", "maximum run-up gauge in x", COLORS["gauges"]),
    "P 146": ("gauges", "line_x", "time-averaged free surface line in x", COLORS["gauges"]),
    "P 147": ("gauges", "line_y", "time-averaged free surface line in y", COLORS["gauges"]),
    # probes
    "P 61": ("probes", "point", "point probe", COLORS["probes"]),
    "P 64": ("probes", "point", "pressure probe", COLORS["probes"]),
    "P 65": ("probes", "point", "velocity probe", COLORS["probes"]),
    "P 66": ("probes", "point", "velocity probe of the theoretical wave", COLORS["probes"]),
    "B 32": ("probes", "point", "pressure reference point", COLORS["probes"]),
    "X 324": ("probes", "point", "net knot probe", COLORS["probes"]),
    "P 62": ("probes", "segment", "line probe", COLORS["probes"]),
    "P 63": ("probes", "staff", "depth-averaged point probe", COLORS["probes"]),
    "P 67": ("probes", "staff", "vertical velocity profile", COLORS["probes"]),
    "P 88": ("probes", "staff", "wave kinematics", COLORS["probes"]),
    "P 148": ("probes", "staff", "time-averaged velocity profile", COLORS["probes"]),
    "P 144": ("probes", "segment_xy", "depth-averaged velocity line probe", COLORS["probes"]),
    "P 145": ("probes", "segment_xy", "time-averaged velocity line probe", COLORS["probes"]),
    # sections
    "P 167": ("sections", "plane_x", "discharge gauge", COLORS["sections"]),
    "P 168": ("sections", "window_x", "discharge window", COLORS["sections"]),
    "P 230": ("sections", "plane_x", "FlowFile section", COLORS["sections"]),
    "P 240": ("sections", "plane_x", "PotentialFile section", COLORS["sections"]),
    # forces
    "P 81": ("forces", "box", "force box", COLORS["forces"]),
    "P 85": ("forces", "zcyl_full", "Morison cylinder", COLORS["forces"]),
    # waves
    "B 81": ("waves", "point_xy", "focus point", COLORS["waves"]),
    "X 170": ("waves", "box", "piston wavemaker", COLORS["waves"]),
    "X 171": ("waves", "box7", "flap wavemaker", COLORS["waves"]),
    "X 172": ("waves", "box8", "double-hinged flap wavemaker", COLORS["waves"]),
    # relaxation zones
    "B 107": ("zones", "zone", "numerical beach zone", COLORS["beach"]),
    "B 108": ("zones", "zone", "wave generation zone", COLORS["generation"]),
    # floating bodies
    "X 110": ("bodies", "box", "floating body", COLORS["bodies"]),
    "X 131": ("bodies", "body_cyl_x", "floating cylinder", COLORS["bodies"]),
    "X 132": ("bodies", "body_cyl_y", "floating cylinder", COLORS["bodies"]),
    "X 133": ("bodies", "body_cyl_z", "floating cylinder", COLORS["bodies"]),
    "X 153": ("bodies", "box", "floating wedge", COLORS["bodies"]),
    "X 163": ("bodies", "corners6", "floating wedge", COLORS["bodies"]),
    "X 164": ("bodies", "corners8", "floating hexahedron", COLORS["bodies"]),
    "X 23": ("bodies", "point", "centre of gravity", COLORS["bodies"]),
    "X 311": ("bodies", "segment", "mooring line", COLORS["moorings"]),
    "X 312": ("bodies", "segment", "mooring spring", COLORS["moorings"]),
    "X 322": ("bodies", "net", "net", COLORS["moorings"]),
    # structures: direct forcing (NHFLOW) and porous media (VRANS)
    "A 581": ("structures", "box", "direct forcing box", COLORS["structures"]),
    "A 583": ("structures", "ycyl", "direct forcing cylinder", COLORS["structures"]),
    "A 584": ("structures", "zcyl", "direct forcing cylinder", COLORS["structures"]),
    "A 585": ("structures", "cyl_tilted", "direct forcing cylinder", COLORS["structures"]),
    "A 586": ("structures", "sphere", "direct forcing sphere", COLORS["structures"]),
    "A 587": ("structures", "wedge_x", "direct forcing wedge", COLORS["structures"]),
    "A 588": ("structures", "wedge_y", "direct forcing wedge", COLORS["structures"]),
    "A 589": ("structures", "box", "direct forcing wedge", COLORS["structures"]),
    "B 210": ("structures", "box", "porous box (VRANS)", COLORS["structures"]),
    "B 212": ("structures", "ycyl", "porous cylinder (VRANS)", COLORS["structures"]),
    "B 213": ("structures", "zcyl", "porous cylinder (VRANS)", COLORS["structures"]),
    "B 215": ("structures", "sphere", "porous sphere (VRANS)", COLORS["structures"]),
    "B 217": ("structures", "wedge_x", "porous wedge (VRANS)", COLORS["structures"]),
    "B 218": ("structures", "wedge_y", "porous wedge (VRANS)", COLORS["structures"]),
    "B 219": ("structures", "box", "porous wedge (VRANS)", COLORS["structures"]),
    "B 240": ("structures", "box_after2", "Darcy porous box", COLORS["structures"]),
    "B 270": ("structures", "box", "porous box (VRANS)", COLORS["structures"]),
    "B 274": ("structures", "zcyl", "porous cylinder (VRANS)", COLORS["structures"]),
    "B 281": ("structures", "wedge_x", "porous wedge (VRANS)", COLORS["structures"]),
    "B 282": ("structures", "wedge_y", "porous wedge (VRANS)", COLORS["structures"]),
    "B 291": ("structures", "plate_x", "porous plate (VRANS)", COLORS["structures"]),
    # regions
    "A 276": ("regions", "rect", "mesh refinement box", COLORS["regions"]),
    "A 277": ("regions", "rect", "box without mesh refinement", COLORS["regions"]),
    "A 372": ("regions", "rect", "wind forcing area", COLORS["regions"]),
    "A 572": ("regions", "rect", "wind forcing area", COLORS["regions"]),
    "F 72": ("regions", "rect_h", "prescribed water level region", COLORS["water"]),
    "S 74": ("regions", "rect", "non-erodible zone", COLORS["bed"]),
    "P 43": ("regions", "rect", "state file area", COLORS["regions"]),
    # mesh refinement (G 1 levels) of SFLOW, FNPF, NHFLOW and SEASTATE, and of CFD
    "G 10": ("refinement", "rect", "refinement box", COLORS["refinement"]),
    "G 11": ("refinement", "rect", "box without refinement", COLORS["domain"]),
    "G 15": ("refinement", "box", "refinement box", COLORS["refinement"]),
    "G 16": ("refinement", "box_after1", "refinement box of a level", COLORS["refinement"]),
}

#: control.txt topo objects (T) drawn as outlines of the bed: the S builders
TOPO = (10, 32, 33, 41, 42, 43, 51, 61, 62, 63, 81, 82, 83, 84)


def _marks(setup: CaseSetup) -> list[Mark]:
    marks: list[Mark] = []
    setup.notes = [n for n in setup.notes if not n.startswith("not drawn:")]
    domain = setup.domain
    low_z, high_z = (domain[4], domain[5]) if domain is not None else (None, None)
    water = setup.water_level
    if water is None and domain is not None:
        water_z = high_z
    else:
        water_z = water if water is not None else 0.0

    # ---- the domain
    boxes = [v[:6] for v in setup.control.all("B 10") if len(v) >= 6]
    if not boxes and domain is not None:
        boxes = [list(domain)]
    if boxes and domain is not None:
        raw = (min(b[4] for b in boxes), max(b[5] for b in boxes))
        if raw != (domain[4], domain[5]):  # a σ-grid from the bed to the still water
            boxes = [list(b[:4]) + [domain[4], domain[5]] for b in boxes]
    if setup.curvgrid is not None and domain is not None:
        boxes = []  # the curvilinear grid's outline instead of the logical box
        for grid in setup.blocksgrid or [setup.curvgrid]:
            marks.append(
                Mark(
                    "domain",
                    "domain (blocks.dat)"
                    if setup.blocksgrid
                    else "domain (curvilinear, curvgrid.dat)",
                    COLORS["domain"],
                    segments=_curvilinear_outline(grid, domain[4], domain[5]),
                    code="B 10",
                    file=CONTROL,
                )
            )
    for index, box in enumerate(boxes):
        marks.append(
            Mark(
                "domain",
                f"domain (from {setup.domain_from})" if setup.domain_from else "domain (B 10)",
                COLORS["domain"],
                segments=_box_edges(*box),
                code="" if setup.domain_from else "B 10",
                file=CONTROL,
                occurrence=index,
            )
        )
    if domain is not None:
        xs, xe, ys, ye, zs, ze = domain
        # ---- the sides: the kind of each vertical side, as a label and a coloured
        # outline just inside the domain's edges
        for side in (1, 4, 3, 2):
            kind = setup.sides.get(side, 21)
            if kind == 21:
                continue  # walls: the domain's own lines
            name, color = SIDE_KINDS.get(kind, (f"C 1{side} {kind}", COLORS["domain"]))
            axis, at_end, _ = SIDES[side]
            if axis == 1 and setup.two_d:
                continue
            if setup.curvgrid is not None:  # along the curvilinear grid's boundary
                line = _boundary(setup.curvgrid, axis, at_end)
                segments = np.concatenate(
                    [
                        _polyline(line, zs),
                        _polyline(line, ze),
                        _segments(
                            [((*line[0], zs), (*line[0], ze)), ((*line[-1], zs), (*line[-1], ze))]
                        ),
                    ]
                )
                middle = line[len(line) // 2]
                where = (float(middle[0]), float(middle[1]), ze)
            elif axis == 0:
                x = xe if at_end else xs
                segments = _segments(
                    [
                        ((x, ys, zs), (x, ye, zs)),
                        ((x, ys, ze), (x, ye, ze)),
                        ((x, ys, zs), (x, ys, ze)),
                        ((x, ye, zs), (x, ye, ze)),
                    ]
                )
                where = (x, 0.5 * (ys + ye), ze)
            else:
                y = ye if at_end else ys
                segments = _segments(
                    [
                        ((xs, y, zs), (xe, y, zs)),
                        ((xs, y, ze), (xe, y, ze)),
                        ((xs, y, zs), (xs, y, ze)),
                        ((xe, y, zs), (xe, y, ze)),
                    ]
                )
                where = (0.5 * (xs + xe), y, ze)
            marks.append(
                Mark(
                    "sides",
                    f"{name} side (C 1{side})",
                    color,
                    segments=segments,
                    labels=[(name, where)],
                    code=f"C 1{side}",
                    file=CONTROL,
                )
            )
        # ---- the still water
        if water is not None and zs <= water <= ze:
            marks.append(
                Mark(
                    "water",
                    "still water level (F 60)",
                    COLORS["water"],
                    segments=_rect(xs, xe, ys, ye, water),
                    faces=_rect_faces(xs, xe, ys, ye, water),
                    code="F 60",
                )
            )
        # ---- relaxation zones of B 96 (when B 107, B 108 do not replace them)
        zones = setup.ctrl.values("B 96")
        if zones and len(zones) >= 2:
            relaxation = setup.ctrl.int("B 98", 0) == 2, setup.ctrl.int("B 99", 0) in (1, 2)
            for length, active, at_end, legend, color, replaced in (
                (
                    zones[0],
                    relaxation[0],
                    False,
                    "wave generation zone (B 96)",
                    COLORS["generation"],
                    "B 108",
                ),
                (
                    zones[1],
                    relaxation[1],
                    True,
                    "numerical beach zone (B 96)",
                    COLORS["beach"],
                    "B 107",
                ),
            ):
                if length <= 0 or not active or replaced in setup.ctrl:
                    continue
                a, b = (xe - length, xe) if at_end else (xs, xs + length)
                marks.append(
                    Mark(
                        "zones",
                        legend,
                        color,
                        segments=_rect(a, b, ys, ye, water_z),
                        faces=_rect_faces(a, b, ys, ye, water_z),
                        labels=[
                            (
                                legend.split(" (")[0].replace(" zone", ""),
                                (0.5 * (a + b), 0.5 * (ys + ye), water_z),
                            )
                        ],
                        code="B 96",
                    )
                )
        # ---- wave direction (B 105) and the generated wave's origin
        if setup.waves:
            values = setup.ctrl.values("B 105") or [0.0, xs, ys]
            angle = values[0] if values else 0.0
            x0 = values[1] if len(values) > 1 else xs
            y0 = values[2] if len(values) > 2 else ys
            if "B 105" not in setup.ctrl:
                y0 = 0.5 * (ys + ye)  # the arrow along the middle of the domain
            length = 0.15 * max(xe - xs, ye - ys)
            marks.append(
                Mark(
                    "waves",
                    "wave direction (B 105)",
                    COLORS["waves"],
                    segments=_arrow((x0, y0, water_z), angle, length),
                    labels=[("waves", (x0, y0, water_z))],
                    code="B 105" if "B 105" in setup.ctrl else "",
                )
            )

    # ---- the river corridor and the curvilinear grid
    marks.extend(_corridor_marks(setup, water_z))

    # ---- the floating bodies' hulls, REEF3D::CORAL's structure (coral.txt)
    marks.extend(_hull_marks(setup))
    marks.extend(_coral_marks(setup))

    # ---- hydraulic structures, vegetation, loads (structures.dat ...)
    marks.extend(_block_file_marks(setup, water_z))
    marks.extend(_built_solid_marks(setup))

    # ---- ctrl.txt commands
    span_z = (low_z, high_z) if low_z is not None else (water_z - 1.0, water_z + 0.5)
    span_x = (domain[0], domain[1]) if domain is not None else None
    span_y = (domain[2], domain[3]) if domain is not None else None
    skipped = []
    for code in setup.ctrl.codes():
        entry = MARKS.get(code)
        if entry is None:
            continue
        group, shape, legend, color = entry
        for occurrence, line in enumerate(setup.ctrl.entries(code)):
            values = line.numbers()
            try:
                mark = _shaped(shape, values or [], span_x, span_y, span_z, water_z)
            except (IndexError, ValueError, TypeError, ZeroDivisionError):
                mark = None
            if mark is None:
                skipped.append(code)
                continue
            segments, points, where = mark
            label = (
                str(occurrence + 1) if group in ("gauges", "probes", "forces", "sections") else ""
            )
            if code == "B 502" and values:
                label = f"{int(values[0])}"
            faces = None
            if shape == "zone" and len(segments) > 3:  # the band, filled
                faces = _fan(segments[1:, 0, :])
            marks.append(
                Mark(
                    group,
                    f"{legend} ({code})",
                    color,
                    segments=segments,
                    points=points,
                    labels=[(label, where)] if label else [],
                    code=code,
                    occurrence=occurrence,
                    faces=faces,
                )
            )
    marks.extend(_level_marks(setup, water_z))
    # ---- NHFLOW's solid.stl: direct forcing (A 590) and porous (B 230), its creases
    if setup.solver == "NHFLOW":
        marks.extend(_stl_marks(setup, skipped))
    # ---- control.txt: solids and the bed's topo objects
    from lagoonviz.core.data.divemesh import BUILDERS

    for letter, group, legend, color in (
        ("S", "solids", "solid", COLORS["solids"]),
        ("T", "bed", "topo object", COLORS["bed"]),
    ):
        for code in setup.control.codes():
            if not code.startswith(letter + " "):
                continue
            number = int(code.split()[1])
            builder = BUILDERS.get(number) if number in TOPO else None
            if builder is None:
                continue
            for occurrence, values in enumerate(setup.control.all(code)):
                try:
                    triangles = builder(values, domain)
                except (IndexError, ValueError, ZeroDivisionError):
                    triangles = None
                if not triangles:
                    skipped.append(code)
                    continue
                marks.append(
                    Mark(
                        group,
                        f"{legend} ({code})",
                        color,
                        segments=_feature_edges(np.asarray(triangles, float)),
                        code=code,
                        occurrence=occurrence,
                        file=CONTROL,
                    )
                )
    # geo.dat's points are an item of their own ("geo.dat points", GeoDatDataset)
    if skipped:
        setup.notes.append("not drawn: " + ", ".join(sorted(set(skipped))))
    return marks


def _level_marks(setup: CaseSetup, water_z: float) -> list[Mark]:
    """The outline of each refined level, as REEF3D lays out its tiles: at the still
    water for the modules in columns, the blocks' edges in CFD."""
    plan = setup.refinement()
    if plan is None:
        return []
    marks = []
    for level in plan.levels[1:]:
        segments = outline(plan, level.level, "3d" if plan.solver == "CFD" else "plan")
        if not len(segments):
            continue
        if plan.solver != "CFD":
            segments[:, :, 2] = water_z
        size = f"{level.size:.3g} m"
        marks.append(
            Mark(
                "refinement",
                f"refined to level {level.level} ({size})",
                level_color(level.level),
                segments=segments,
                code="G 1",
            )
        )
    return marks


def _stl_marks(setup: CaseSetup, skipped: list[str]) -> list[Mark]:
    """solid.stl as NHFLOW places it (A 591 - A 593), once for each command that reads
    it (A 590 direct forcing, B 230 porous): its creases and borders."""
    from lagoonviz.core.data.divemesh import read_stl
    from lagoonviz.core.data.forcing import STL_FILE, place_stl

    wanted = [
        (code, legend)
        for code, legend in (("A 590", "direct forcing STL"), ("B 230", "porous STL (VRANS)"))
        if (setup.ctrl.values(code) or [0])[0] == 1
    ]
    if not wanted:
        return []
    try:
        corners = read_stl(setup.path / STL_FILE)
    except (OSError, ValueError):
        corners = np.zeros((0, 3, 3))
    if not len(corners):
        skipped.extend(code for code, _ in wanted)  # (no solid.stl, or nothing in it)
        return []
    commands = {code: list(setup.ctrl.values(code) or []) for code in ("A 591", "A 592", "A 593")}
    edges = _feature_edges(place_stl(corners, {k: v for k, v in commands.items() if v}))
    return [
        Mark(
            "structures",
            f"{legend} ({code})",
            COLORS["structures"],
            segments=edges,
            code=code,
        )
        for code, legend in wanted
    ]


#: the groups of marks the "River corridor" item draws (not the "Case set-up" item)
CORRIDOR_GROUPS = ("corridor", "corridor_grid")
#: the groups of marks the "Multi-block grid" item draws
MULTIBLOCK_GROUPS = ("multiblock", "multiblock_grid", "multiblock_quality", "multiblock_issues")
#: groups of the set-up's marks that belong to an item of their own
ITEM_GROUPS = CORRIDOR_GROUPS + MULTIBLOCK_GROUPS
#: the most nodes of a corridor's grid that the set-up makes to draw it (a grid of
#: 2320 x 200 cells: about 1.4 s, once; only every n-th line is drawn)
CORRIDOR_NODES = 5_000_000
#: the most grid lines drawn each way (every n-th line of a finer grid)
GRID_LINES = 120


def _polyline(line, z: float | np.ndarray) -> np.ndarray:
    """Segments (n - 1, 2, 3) of a polyline (n, 2) at height(s) z."""
    line = np.asarray(line, float)
    zs = np.broadcast_to(np.asarray(z, float), (len(line),))
    points = np.column_stack([line, zs])
    return np.stack([points[:-1], points[1:]], axis=1)


def _boundary(curvgrid, axis: int, at_end: bool) -> np.ndarray:
    """A side of the curvilinear grid (n, 2): side 1 is i = 0 (upstream), 4 i = ni,
    3 j = 0, 2 j = nj."""
    x, y, _ = curvgrid
    if axis == 0:
        k = -1 if at_end else 0
        return np.column_stack([x[:, k], y[:, k]])
    k = -1 if at_end else 0
    return np.column_stack([x[k], y[k]])


def _curvilinear_outline(curvgrid, zs: float, ze: float) -> np.ndarray:
    parts = []
    for axis, at_end in ((0, False), (0, True), (1, False), (1, True)):
        line = _boundary(curvgrid, axis, at_end)
        parts += [_polyline(line, zs), _polyline(line, ze)]
    x, y, _ = curvgrid
    for j, i in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
        parts.append(_segments([((x[j, i], y[j, i], zs), (x[j, i], y[j, i], ze))]))
    return np.concatenate(parts)


def _grid_lines(x, y, z) -> np.ndarray:
    """The lines of a curvilinear grid (every n-th, its boundary always)."""
    nj, ni = x.shape[0] - 1, x.shape[1] - 1
    z = np.broadcast_to(np.asarray(z, float), x.shape)
    parts = []
    for count, take in (
        (ni, lambda k: (x[:, k], y[:, k], z[:, k])),
        (nj, lambda k: (x[k], y[k], z[k])),
    ):
        step = max(1, math.ceil(count / GRID_LINES))
        for k in sorted(set(range(0, count + 1, step)) | {count}):
            a, b, c = take(k)
            parts.append(_polyline(np.column_stack([a, b]), c))
    return np.concatenate(parts) if parts else np.zeros((0, 2, 3))


def _corridor_marks(setup: CaseSetup, water_z: float) -> list[Mark]:
    """The river corridor: its banks, the points that shape them and the grid it
    makes; the curvilinear grid of curvgrid.dat (G 50 2) on the bed."""
    marks = []
    # one grid only: the corridor's or the blocks' (their items draw them) while
    # there is a corridor or a blocks.json, else curvgrid.dat's or blocks.dat's
    if setup.curvgrid is not None and setup.corridor is None and setup.multiblock is None:
        for x, y, z in setup.blocksgrid or [setup.curvgrid]:
            marks.append(
                Mark(
                    "curvgrid",
                    "multi-block grid (blocks.dat)"
                    if setup.blocksgrid
                    else "curvilinear grid (curvgrid.dat)",
                    COLORS["curvgrid"],
                    segments=_grid_lines(x, y, z),
                )
            )
    marks.extend(_multiblock_marks(setup, water_z))
    line = setup.river_line
    if line is not None:  # the river drawn on the map, before its corridor
        start = line[0]
        marks.append(
            Mark(
                "river",
                "river drawn (river.json)",
                COLORS["river"],
                segments=_polyline(line, water_z),
                points=np.column_stack([line, np.full(len(line), water_z)]),
                labels=[("upstream", (float(start[0]), float(start[1]), water_z))],
                file="river.json",
            )
        )
    corridor = setup.corridor
    if corridor is None:
        return marks
    color = COLORS["corridor"]
    left, right = corridor.bank_line("left"), corridor.bank_line("right")
    ends = _segments(
        [
            ((*right[0], water_z), (*left[0], water_z)),
            ((*right[-1], water_z), (*left[-1], water_z)),
        ]
    )
    handles = np.vstack([corridor.left, corridor.right])
    start = 0.5 * (left[0] + right[0])
    marks.append(
        Mark(
            "corridor",
            "river corridor (corridor.json)",
            color,
            segments=np.concatenate([_polyline(left, water_z), _polyline(right, water_z), ends]),
            points=np.column_stack([handles, np.full(len(handles), water_z)]),
            labels=[("upstream", (float(start[0]), float(start[1]), water_z))],
            file="corridor.json",
        )
    )
    ni, nj = corridor.cells_along, corridor.cells_across
    if (ni + 1) * (nj + 1) <= CORRIDOR_NODES:
        try:
            gx, gy = corridor.grid()
        except (ValueError, FloatingPointError):
            return marks
        marks.append(
            Mark(
                "corridor_grid",
                "grid of the corridor",
                COLORS["curvgrid"],
                segments=_grid_lines(gx, gy, water_z),
                file="corridor.json",
            )
        )
    return marks


def _hull_marks(setup: CaseSetup) -> list[Mark]:
    """The hulls of the floating bodies (X 180 1: floating.stl, floating-1.stl ...) where
    REEF3D starts them: their creases and borders."""
    from lagoonviz.core.data.hulls import hull_names, read_hulls

    names = hull_names(setup.ctrl)
    hulls = read_hulls(setup.path, setup.ctrl) if names else []
    read = {hull.file for hull in hulls}
    missing = [name for name in names if name not in read]
    if missing:
        setup.notes.append(f"not drawn: {', '.join(missing[:3])}" + " ..." * (len(missing) > 3))
    return [
        Mark(
            "bodies",
            "floating body (X 180)",
            COLORS["bodies"],
            segments=_feature_edges(hull.corners),
            labels=[(f"body {hull.n}", tuple(hull.corners.reshape(-1, 3).max(axis=0)))]
            if len(hulls) > 1
            else [],
            code="X 180",
        )
        for hull in hulls
    ]


def _coral_marks(setup: CaseSetup) -> list[Mark]:
    """The structure of coral.txt (lagoonviz.core.coral.drawing), placed in the case."""
    path = setup.path / CORAL
    if not path.is_file():
        return []
    from lagoonviz.core.coral import load
    from lagoonviz.core.coral.drawing import draw, draw_parts

    size = 0.0
    if setup.domain is not None:
        xs, xe, ys, ye = setup.domain[:4]
        size = max(xe - xs, ye - ys)
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        if load(text) is None:  # any coral.txt: a mark per part (the parts editor's selection)
            by_item, label_at = draw_parts(text, setup.water_level, setup.path, size)
            return [
                Mark(
                    "structures",
                    "CORAL structure (coral.txt)",
                    COLORS["coral"],
                    segments=segments,
                    labels=[("CORAL", label_at)] if k == 0 else [],
                    code=CORAL_PART,
                    occurrence=index,
                    file=CORAL,
                )
                for k, (index, segments) in enumerate(by_item.items())
            ]
        segments, label_at = draw(text, setup.water_level, setup.path, size)
    except (OSError, ValueError, KeyError, TypeError) as error:
        setup.notes.append(f"not drawn: coral.txt ({error})")
        return []
    if not len(segments):
        return []
    return [
        Mark(
            "structures",
            "CORAL structure (coral.txt)",
            COLORS["coral"],
            segments=segments,
            labels=[("CORAL", label_at)],
            file=CORAL,
        )
    ]


def _built_solid_marks(setup: CaseSetup) -> list[Mark]:
    """The solids built from parts (solids.json, ``core.solid_builder``): the edges and
    faces of each, and its parts, drawn when one is chosen."""
    from lagoonviz.core import solid_builder as sb

    try:
        solids = sb.Solids.read(setup.path)
    except (OSError, ValueError) as error:
        setup.notes.append(f"not drawn: {error}")
        return []
    marks = []
    for name, recipe in (solids.recipes if solids is not None else {}).items():
        try:
            built = sb.built(recipe, setup.path)
        except ValueError as error:
            setup.notes.append(f"not drawn: {name} ({error})")
            continue
        marks.append(
            Mark(
                "structures",
                f"built solid ({name})",
                COLORS["structures"],
                segments=_feature_edges(built.corners),
                body=built.corners,
                code=name,
                occurrence=-1,
                file=sb.FILE,
            )
        )
        marks.extend(
            Mark(
                "structures",
                part.title,
                COLORS["structures"],
                segments=_feature_edges(corners),
                code=name,
                occurrence=index,
                file=sb.FILE,
                quiet=True,
            )
            for index, (part, corners) in enumerate(zip(recipe.parts, built.parts, strict=True))
        )
    return marks


def _block_file_marks(setup: CaseSetup, water_z: float) -> list[Mark]:
    """What structures.dat, vegetation.dat and transport.dat lay in the plan
    (``core.block_files``): lines across the flow at their crest, sill or deck, culverts
    and pumps from end to end, plants, loads and the areas of the mud bed."""
    from lagoonviz.core import block_files as bf

    marks: list[Mark] = []
    two_d = setup.two_d

    def path(points, z) -> np.ndarray:
        z = [float(v) for v in (z if isinstance(z, (list, tuple)) else [z] * len(points))]
        p = [(x, y, h) for (x, y), h in zip(points, z, strict=False)]
        return np.array(list(zip(p, p[1:], strict=False)), float).reshape(-1, 2, 3)

    def add(file, block, index, legend, color, segments, label_at, group="structures"):
        labels = [(block.name or block.word, tuple(float(v) for v in label_at))]
        marks.append(
            Mark(
                group,
                f"{legend} ({file})",
                COLORS[color],
                segments=segments,
                labels=labels,
                code=block.word,
                occurrence=index,
                file=file,
            )
        )

    for file in bf.KINDS:
        try:
            found = bf.BlockFile.read(setup.path, file)
        except OSError as error:
            setup.notes.append(f"not drawn: {file} ({error})")
            continue
        for index, block in enumerate(found.blocks if found is not None else ()):
            points = block.points()
            shape = block.kind.shape
            legend = block.title.lower()
            if shape == "line" and len(points) >= 2:
                word = {"weir": "crest", "gate": "sill", "bridge": "deck"}[block.word]
                levels = bf.numbers(block.get(word) or ()) or [water_z]
                if block.word == "weir" and len(levels) == len(points):
                    top = levels
                else:
                    top = levels[0]
                segments = path(points, top)
                foot = top if isinstance(top, list) else [top] * len(points)
                posts = [
                    ((x, y, min(z, water_z)), (x, y, max(z, water_z)))
                    for (x, y), z in zip(points, foot, strict=True)
                    if z != water_z
                ]
                if posts:
                    segments = np.concatenate([segments, np.array(posts, float)])
                add(file, block, index, legend, "hydraulic", segments, (*points[0], foot[0]))
            elif shape == "ends" and len(points) == 2:
                z = [water_z, water_z]
                for n, word in enumerate(("from", "to")):
                    values = bf.numbers(block.get(word) or ())
                    if len(values) > 2:
                        z[n] = values[2]
                segments = path(points, z)
                if not two_d:
                    size = max(0.05 * math.dist(*points), 1e-6)
                    rings = [
                        _circle((x, y, level), size, 2, 12)
                        for (x, y), level in zip(points, z, strict=True)
                    ]
                    segments = np.concatenate([segments, *rings])
                add(file, block, index, legend, "hydraulic", segments, (*points[0], z[0]))
            elif shape == "area" and len(points) >= 3:
                closed = [*points, points[0]]
                middle = np.mean(points, axis=0)
                add(
                    file,
                    block,
                    index,
                    legend,
                    "vegetation",
                    path(closed, water_z),
                    (*middle, water_z),
                )
            elif file == bf.TRANSPORT:
                segments = []
                size = 1.0
                if setup.domain is not None:
                    x1, x2, y1, y2 = setup.domain[:4]
                    size = 0.01 * max(x2 - x1, y2 - y1)
                for words in block.all("load"):
                    at = bf.numbers(words)[:2]
                    if len(at) == 2:
                        x, y = at
                        segments += [
                            ((x - size, y - size, water_z), (x + size, y + size, water_z)),
                            ((x - size, y + size, water_z), (x + size, y - size, water_z)),
                        ]
                for words in block.all("area"):
                    box = bf.numbers(words)[:4]
                    if len(box) == 4:
                        a, b, c, d = box
                        segments += path([(a, c), (b, c), (b, d), (a, d), (a, c)], water_z).tolist()
                if segments:
                    segments = np.array(segments, float)
                    add(file, block, index, legend, "loads", segments, segments[0, 0])
    return marks


def _multiblock_marks(setup: CaseSetup, water_z: float) -> list[Mark]:
    """The multi-block grid (blocks.json): the outline of each block and its edges,
    the corners and the points that shape the edges (handles), the names of the
    blocks and the boundaries of their faces; its cells; the cells' quality (fair,
    poor and folded cells as dots); the rules it breaks (red, at the place)."""
    from lagoonviz.core import multiblock as mb

    t = setup.multiblock
    if t is None:
        return []
    marks = []
    color = COLORS["multiblock"]
    lines, labels = [], []
    for edge in t.edges.values():
        try:
            lines.append(_polyline(edge.line(t.vertices), water_z))
        except (KeyError, ValueError):
            continue
    handles = [np.asarray(p, float) for p in t.vertices.values()]
    for edge in t.edges.values():
        handles += [np.asarray(p, float) for p in edge.points]
    grids = t.grids()
    for b, block in enumerate(t.blocks):
        g = grids[b]
        if g is None:
            continue
        x, y = g
        for cut in t.cuts(b)[1:-1]:  # where the block is cut into pieces for the processes
            line = np.column_stack(
                [x[:, cut], y[:, cut]] if block.split == "i" else [x[cut], y[cut]]
            )
            lines.append(_polyline(line, water_z))
        nj, ni = x.shape[0] - 1, x.shape[1] - 1
        centre = (float(x[nj // 2, ni // 2]), float(y[nj // 2, ni // 2]), water_z)
        pieces = f" ({block.pieces} pieces)" if block.pieces > 1 else ""
        labels.append((f"{b}: {block.name}{pieces}", centre))
        for face in mb.FACES:
            kind = block.bc_type(face)
            if kind == "wall":
                continue
            value = block.bc_value(face)
            nodes = t.face_nodes(b, face)
            middle = nodes[len(nodes) // 2]
            text = (
                (f"inflow {value:g} m3/s" if kind == "inflow" else f"water level {value:g} m")
                if value is not None
                else kind
            )
            labels.append((text, (float(middle[0]), float(middle[1]), water_z)))
    points = np.column_stack([np.asarray(handles).reshape(-1, 2), np.full(len(handles), water_z)])
    marks.append(
        Mark(
            "multiblock",
            "multi-block grid (blocks.json)",
            color,
            segments=np.concatenate(lines) if lines else np.zeros((0, 2, 3)),
            points=points,
            labels=labels,
            file="blocks.json",
        )
    )
    cells = sum((g[0].size for g in grids if g is not None), 0)
    if cells <= 600_000:
        for g in grids:
            if g is None:
                continue
            marks.append(
                Mark(
                    "multiblock_grid",
                    "cells of the blocks",
                    COLORS["curvgrid"],
                    segments=_grid_lines(g[0], g[1], water_z),
                    file="blocks.json",
                )
            )
    for k, cls in enumerate(mb.CLASSES):
        if cls == "good":
            continue
        dots = []
        for g in grids:
            if g is None:
                continue
            x, y = g
            classes = mb.cell_classes(x, y)
            jj, ii = np.nonzero(classes == k)
            if len(jj):
                cx = 0.25 * (x[jj, ii] + x[jj + 1, ii] + x[jj, ii + 1] + x[jj + 1, ii + 1])
                cy = 0.25 * (y[jj, ii] + y[jj + 1, ii] + y[jj, ii + 1] + y[jj + 1, ii + 1])
                dots.append(np.column_stack([cx, cy, np.full(len(cx), water_z)]))
        if dots:
            marks.append(
                Mark(
                    "multiblock_quality",
                    f"{cls} cells",
                    QUALITY_COLORS[cls],
                    points=np.concatenate(dots),
                    file="blocks.json",
                )
            )
    issues = [i for i in mb.check(t) if i.where is not None]
    if issues:
        where = np.array([[*i.where, water_z] for i in issues], float)
        marks.append(
            Mark(
                "multiblock_issues",
                "rules broken (blocks.json)",
                COLORS["issues"],
                points=where,
                labels=[
                    (("! " if i.level == "error" else "? ") + i.text, tuple(p))
                    for i, p in zip(issues, where, strict=True)
                ],
                file="blocks.json",
            )
        )
    return marks


def _arrow(start, angle_deg: float, length: float) -> np.ndarray:
    a = math.radians(angle_deg)
    d = np.array([math.cos(a), math.sin(a), 0.0])
    side = np.array([-d[1], d[0], 0.0])
    p0 = np.asarray(start, float)
    p1 = p0 + length * d
    head = 0.18 * length
    return _segments(
        [(p0, p1), (p1, p1 - head * d + 0.5 * head * side), (p1, p1 - head * d - 0.5 * head * side)]
    )


def _shaped(shape: str, v: list[float], span_x, span_y, span_z, water: float):
    """Lines, points and the label position of one command line (None: not enough
    to place it, e.g. a line across a domain that is not known)."""
    zs, ze = span_z
    none = np.zeros((0, 3))
    if shape == "staff":
        x, y = v[0], v[1]
        return _segments([((x, y, zs), (x, y, ze))]), np.array([(x, y, water)]), (x, y, ze)
    if shape == "line_x":
        if span_x is None:
            return None
        y = v[0]
        return (
            _segments([((span_x[0], y, water), (span_x[1], y, water))]),
            none,
            (span_x[0], y, water),
        )
    if shape == "line_y":
        if span_y is None:
            return None
        x = v[0]
        return (
            _segments([((x, span_y[0], water), (x, span_y[1], water))]),
            none,
            (x, span_y[0], water),
        )
    if shape in ("plane_x", "window_x"):
        if span_y is None:
            return None
        x = v[0]
        z0, z1 = (v[1], v[2]) if shape == "window_x" else (zs, ze)
        return _rect_x(x, span_y[0], span_y[1], z0, z1), none, (x, span_y[0], z1)
    if shape == "point":
        p = (v[0], v[1], v[2])
        return np.zeros((0, 2, 3)), np.array([p]), p
    if shape == "point_xy":
        p = (v[0], v[1], water)
        return np.zeros((0, 2, 3)), np.array([p]), p
    if shape == "segment":
        a, b = (v[0], v[2], v[4]), (v[1], v[3], v[5])
        return _segments([(a, b)]), np.array([a, b]), b
    if shape == "segment_xy":
        a, b = (v[0], v[2], water), (v[1], v[3], water)
        return _segments([(a, b)]), none, a
    if shape == "box":
        return _box_edges(*v[:6]), none, (v[0], v[2], v[5])
    if shape == "box_after1":
        return _box_edges(*v[1:7]), none, (v[1], v[3], v[6])
    if shape == "box_after2":
        return _box_edges(*v[2:8]), none, (v[2], v[4], v[7])
    if shape == "box7":  # xs, xe, ys, ye, zs, z_hinge, ze
        return _box_edges(v[0], v[1], v[2], v[3], v[4], v[6]), none, (v[0], v[2], v[6])
    if shape == "box8":  # xs, xe, ys, ye, zs, z_hinge1, z_hinge2, ze
        return _box_edges(v[0], v[1], v[2], v[3], v[4], v[7]), none, (v[0], v[2], v[7])
    if shape in ("rect", "rect_h"):  # rect_h: at the water level given (F 72)
        z = v[4] if shape == "rect_h" else water
        return _rect(v[0], v[1], v[2], v[3], z), none, (v[0], v[2], z)
    if shape == "zone":  # the line where the zone acts fully, and its band of +- d
        xs, xe, ys, ye, d = v[:5]
        line = np.array([xe - xs, ye - ys], float)
        length = float(np.hypot(*line))
        if length < 1e-12:
            return None
        normal = np.array([-line[1], line[0]]) / length * d
        a, b = np.array([xs, ys]), np.array([xe, ye])
        ring = [a + normal, b + normal, b - normal, a - normal]
        if span_x is not None and span_y is not None:  # the zone acts inside the domain
            ring = _clip_to_box(ring, span_x, span_y)
            if len(ring) < 3:
                return None
        corners = [(p[0], p[1], water) for p in ring]
        segments = [((xs, ys, water), (xe, ye, water))]
        segments += [(corners[i], corners[(i + 1) % len(corners)]) for i in range(len(corners))]
        centre = np.mean(ring, axis=0)
        return _segments(segments), none, (float(centre[0]), float(centre[1]), water)
    if shape == "ycyl":  # xc, zc, ys, ye, r
        return _cylinder(1, (v[0], v[1]), v[2], v[3], v[4]), none, (v[0], v[3], v[1] + v[4])
    if shape == "zcyl":  # xc, yc, zs, ze, r
        return _cylinder(2, (v[0], v[1]), v[2], v[3], v[4]), none, (v[0], v[1], v[3])
    if shape == "zcyl_full":  # xc, yc, r over the water column
        return _cylinder(2, (v[0], v[1]), zs, ze, v[2]), none, (v[0], v[1], ze)
    if shape == "cyl_tilted":  # xs, ys, zs, rs, xe, ye, ze, re
        return _tilted_cylinder(v[0:3], v[4:7], v[3], v[7]), none, (v[4], v[5], v[6])
    if shape == "sphere":
        return _sphere(v[:3], v[3]), none, (v[0], v[1], v[2] + v[3])
    if shape in ("wedge_x", "wedge_y", "plate_x"):  # xs, xe, ys, ye, zs, ze (, d)
        axis = 0 if shape != "wedge_y" else 1
        a0, a1 = (v[0], v[1]) if axis == 0 else (v[2], v[3])
        across = (v[2], v[3]) if axis == 0 else (v[0], v[1])
        z0, z1 = v[4], v[5]
        if shape == "plate_x":
            profile = [(a0, z0), (a1, z1), (a1, z1 + v[6]), (a0, z0 + v[6])]
        else:
            low = min(z0, z1)
            profile = [(a0, low), (a1, low), (a1, z1), (a0, z0)]
        top = (v[1], v[3], max(z0, z1) + (v[6] if shape == "plate_x" else 0.0))
        return _prism(axis, profile, across), none, top
    if shape.startswith("body_cyl_"):  # r, h, xc, yc, zc
        axis = "xyz".index(shape[-1])
        r, h, c = v[0], v[1], (v[2], v[3], v[4])
        others = [c[i] for i in range(3) if i != axis]
        return _cylinder(axis, others, c[axis] - 0.5 * h, c[axis] + 0.5 * h, r), none, c
    if shape in ("corners6", "corners8"):
        n = 6 if shape == "corners6" else 8
        corners = np.asarray(v[: 3 * n], float).reshape(n, 3)
        return _hull_edges(corners), none, tuple(corners.max(axis=0))
    if shape == "net":  # D, L, x0, y0, z0: a cylinder of the net hanging down from z0
        diameter, length, x0, y0, z0 = v[:5]
        return _cylinder(2, (x0, y0), z0 - length, z0, 0.5 * diameter), none, (x0, y0, z0)
    raise ValueError(shape)


def _clip_to_box(ring, span_x, span_y) -> list[np.ndarray]:
    """A convex polygon (2D points) clipped to the box span_x x span_y."""
    points = [np.asarray(p, float) for p in ring]
    for axis, bound, keep_above in (
        (0, span_x[0], True),
        (0, span_x[1], False),
        (1, span_y[0], True),
        (1, span_y[1], False),
    ):
        if not points:
            break

        def inside(p, axis=axis, bound=bound, keep_above=keep_above):
            return p[axis] >= bound - 1e-9 if keep_above else p[axis] <= bound + 1e-9

        clipped = []
        for i, current in enumerate(points):
            previous = points[i - 1]
            if inside(current) != inside(previous):
                t = (bound - previous[axis]) / (current[axis] - previous[axis])
                clipped.append(previous + t * (current - previous))
            if inside(current):
                clipped.append(current)
        points = clipped
    return points


def _fan(ring: np.ndarray) -> np.ndarray:
    """Triangles (k, 3, 3) of a convex polygon (m, 3)."""
    return np.array([(ring[0], ring[i], ring[i + 1]) for i in range(1, len(ring) - 1)])


def _rect_x(x, ys, ye, zs, ze) -> np.ndarray:
    c = [(x, ys, zs), (x, ye, zs), (x, ye, ze), (x, ys, ze)]
    return _segments([(c[i], c[(i + 1) % 4]) for i in range(4)])
