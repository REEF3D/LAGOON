# SPDX-License-Identifier: GPL-3.0-or-later
"""Data manager: from scene items to meshes, with caching and background loading.

The scene only stores descriptions (which case, which dataset, which variable).
:class:`DataManager` opens the cases those descriptions point to, maps the scene
time to frames, and keeps recently used frames in memory. :class:`BackgroundLoader`
reads frames in worker threads so a GUI never waits on the disk; it has no Qt
dependency, the GUI only forwards its callbacks to the main thread.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import weakref
import zipfile
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from lagoonviz.core.calculator import add_fields, needed, parse_quietly, usable
from lagoonviz.core.colormaps import SERIES_PALETTES, plain_color
from lagoonviz.core.contours import contour_levels, contour_segments
from lagoonviz.core.data import cuts, origin
from lagoonviz.core.data.background import Backgrounds
from lagoonviz.core.data.divemesh_grid import (
    PREVIEW,
    Grid,
    grid_lines,
    read_partition,
    read_preview,
    sigma_grid,
    uniform_grid,
)
from lagoonviz.core.data.mesh import SurfaceMesh, exaggerate_normals, variable_names
from lagoonviz.core.data.profiles import Profile, ProfileLine, ProfileSet
from lagoonviz.core.data.reef3d import CASE_ROLES, ROLES, RUN_MAPS, Case, Dataset, open_case
from lagoonviz.core.data.series import SeriesFile, TimeSeries, parse_columns
from lagoonviz.core.data.setup import (
    ITEM_GROUPS,
    SIGMA_SOLVERS,
    CaseSetup,
    has_inputs,
    read_setup,
)
from lagoonviz.core.kinds import ALONG_A_LINE, AT_AN_ANGLE, FREE_CUTS, kind_spec
from lagoonviz.core.remote import case_key, is_remote
from lagoonviz.core.scene import MODE_KINDS, SETUP_KINDS, Scene, SceneItem
from lagoonviz.core.vectors import arrow_segments, split_vectors, spread_points, vector_choices

log = logging.getLogger(__name__)

#: item kinds that show a dataset, and the dataset role they use by default
DATA_KINDS = {
    kind: role
    for role, kind in ROLES.items()
    # (solids, beds, porous structures, rocks, boats, marina, maps of the run: by their key)
    if role not in ("solid", "topo", "forcing", "porous", "cpm_bed", "rocks", "boats", "marina")
    and role not in RUN_MAPS
} | {
    "slice": "volume",
    "iso_surface": "volume",
    "iso_volume": "volume",
    "streamlines": "volume",
    "statistics": "statistics",
    "difference": "difference",
}
#: 2D: heights of the flat layers (the free surface over objects over the bed)
PLAN_LAYERS = {
    "bathymetry": 0.0,
    "volume": 0.5,
    "slice": 0.5,
    "iso_surface": 0.5,
    "iso_volume": 0.5,
    "streamlines": 2.5,
    "structure": 1.0,
    "body": 1.5,
    "moving": 1.5,
    "dem": 1.5,
    "ice": 1.5,
    "rods": 1.5,
    "particles": 2.2,
    "geodat": 3.5,  # over the water, under the set-up's marks
    "seastate": 3.0,  # where the free surface would be
    "mooring": 2.0,
    "net": 2.0,
    "membrane": 1.8,
    "amr_blocks": 2.0,
    "free_surface": 3.0,
    "amr": 3.0,
    "statistics": 3.2,  # over the water: a map of it
    "difference": 3.3,
}
#: the fields whose iso-surface is CFD's free surface (the level set phi, a VOF-PLIC
#: run's volume fraction), water where they are at least its value
WATER_FIELDS = {"phi": 0.0, "VOF": 0.5}


def is_water(item: SceneItem) -> bool:
    """An item that is water: a free surface, CFD's (an iso-surface of phi at 0 or of
    VOF at 0.5) or the water itself (an iso-volume of phi from 0, of VOF from 0.5)."""
    props = item.properties
    if item.kind in WATER_KINDS:
        return True
    level = WATER_FIELDS.get(str(props.get("iso_by", "none")))
    if level is None:
        return False
    try:
        if item.kind == "iso_surface":
            return abs(float(props.get("iso_value", 0.0)) - level) < 1e-9
        if item.kind == "iso_volume":
            return abs(float(props.get("iso_min", 0.0)) - level) < 1e-9
    except (TypeError, ValueError):
        return False
    return False


def _within(mesh: SurfaceMesh, variable: str, low: float, high: float) -> SurfaceMesh:
    """A surface (a slice) where ``variable`` lies from ``low`` to ``high``, cut there."""
    from lagoonviz.core.data.mesh import clip_surface, scalar_values

    field = scalar_values(mesh.point_data, variable)
    if field is None or not mesh.n_triangles:
        return mesh
    part = clip_surface(mesh, np.nan_to_num(field, nan=low - 1.0), low, "above")
    if part.n_triangles:
        part = clip_surface(part, scalar_values(part.point_data, variable), high, "below")
    return part


#: dataset roles of solids a volume is cut by ("Without solids"; floating bodies by
#: their items)
SOLID_ROLES = ("solid", "forcing")
#: a bed's arrays: made (still water depth, height) when its output has none
BED_ARRAYS = frozenset({"depth", "elevation"})
#: what a 2D case's *2D width* does: as wide as the 3D cases open beside it, its own
#: (a strip one cell wide), or a y range given
WIDTH_2D = ("as the 3D cases", "own", "given")
#: a case's *Clock*: automatic (a run coupled to another on that one's clock), its
#: own times, or shifted by *Time shift*
CLOCKS = ("automatic", "own", "shifted")
#: datasets a 2D case does not stretch across y: its own geometry, with its own extent
UNWIDENED_ROLES = frozenset(
    {"solid", "topo", "forcing", "porous", "geodat", "rocks", "boats", "marina", "moving"}
)
#: variables that are heights (a hinged colour map meets at the still water level)
HEIGHT_VARIABLES = frozenset({"elevation", "z", "bed", "topo", "bedlevel", "zb"})
#: variables that are depths below the still water level (positive in water)
DEPTH_VARIABLES = frozenset({"depth", "water_depth", "still_depth"})
#: the colours of a slice's iso-line ("iso_line_colour")
ISO_LINE_COLOURS = {"white": "#ffffff", "black": "#000000", "red": "#e0302a", "yellow": "#ffd000"}
#: frames the window may wait for (:meth:`DataManager.quick_to_read`): the points of a surface,
#: of a volume to be cut, the size of VTK files
QUICK_POINTS, QUICK_CUT, QUICK_BYTES = 300_000, 100_000, 8_000_000
#: while the time moves, the iso-surface of a volume of more points than this is cut
#: from every 2nd (3rd, ...) grid line across, to about this many points
ISO_PREVIEW_POINTS = 1_500_000
#: kinds drawn as points, one screen-space dot each
POINT_KINDS = ("particles", "geodat")
#: kinds drawn as the free surface: the still water level, dry land
WATER_KINDS = ("free_surface", "amr")
#: what is cut from a volume, another surface each time: between two outputs it is cut
#: from the volume there (:mod:`lagoonviz.core.data.volume_between`)
CUT_ANEW = ("iso", "isovol", "stream")
#: outputs further apart than this many of the usual intervals are not joined
GAP = 2.5
#: the part of the frame cache for the pictures between outputs
BETWEEN_PART = 0.25
#: 2D: gauges and free surface lines on top of everything
PLAN_MARKS = 4.0
AXES = {"x": 0, "y": 1, "z": 2}


@dataclass
class DisplaySurface:
    """Everything a renderer needs to draw one item at one time, as plain arrays."""

    item_id: str
    positions: np.ndarray  # (n, 3) float32, exaggeration applied
    triangles: np.ndarray  # (m, 3) uint32
    normals: np.ndarray  # (n, 3) float32
    values: np.ndarray | None  # (n,) float32 to colour by, None for a plain colour
    vmin: float
    vmax: float
    colormap: str
    opacity: float
    visible: bool
    variable: str
    frame: int
    #: colour without a colour map (material or kind)
    color: str = "#cccccc"
    #: drawn in a solid colour chosen for it (not its automatic one): the looks keep
    #: it (no look colour, no dressed terrain for a bed)
    solid: bool = False
    #: coloured as its kind is by default (a bed: by depth in "seabed"): the looks of
    #: films may dress it their way (a bed as land and rock)
    default_colours: bool = False
    #: (k, 2) uint32 line segments for line items (mooring lines)
    segments: np.ndarray | None = None
    line_width: float = 3.0
    #: point items (particles): drawn as points of this size [px], not triangles
    point_size: float | None = None
    #: point items sized by their radius: each point's diameter in the model [m]
    point_sizes: np.ndarray | None = None
    #: the item's material (bodies, structures, DEM elements), for the cinematic looks
    material: str = ""
    #: casts a shadow (bodies, structures: their "shadow" setting)
    shadow: bool = True
    #: colour bands (filled contours): the edges between them as fractions of the
    #: colour range (lagoonviz.core.colormaps.band_edges); empty: smooth colours
    bands: tuple[float, ...] = ()
    #: water: a free surface, or CFD's (an iso-surface of the level set phi at 0, of
    #: VOF at 0.5; an iso-volume of the water), drawn as water by the looks
    water: bool = False
    #: water: the still water level as drawn (None: not known)
    level: float | None = None
    #: how many times its heights are drawn (the vertical exaggeration, about the still
    #: water level)
    stretched: float = 1.0
    #: water: how much white water the Sea look draws where it breaks and at hulls
    #: ("none", "light", "medium", "heavy")
    foam: str = "medium"
    #: what a floating body's ships are drawn as in the Sea and Harbour looks ("": as they are)
    ship: str = ""
    #: water: SFLOW's, whose surface under a ship lies as deep as her draft
    pressed: bool = False
    #: (n, 3) the points' own colours, 0..1 as in "#rrggbb" (painted bodies)
    paint: np.ndarray | None = None
    #: (n, 4) the points of painted bodies at rest, and what they are made of
    rest: np.ndarray | None = None
    #: water: all its triangles, those on dry land too, and which points have water (None:
    #: all): the natural looks lay it out to the land (lagoonviz.core.shoreline)
    whole: np.ndarray | None = None
    wet: np.ndarray | None = None
    #: how many times its heights are exaggerated in ``positions``
    stretch: float = 1.0


@dataclass
class ContourLines:
    """Contour lines of one item: segments in 3D and the levels they show."""

    item_id: str
    segments: np.ndarray  # (k, 2, 3) float32
    levels: list[float]
    visible: bool
    #: on their surface, moved towards the camera as they are drawn (a slice's lines,
    #: see Trails.facing), not lifted off it
    facing: bool = False


def _strip(positions: np.ndarray) -> bool:
    """A surface one cell across: its points on two rows (or one) in y or in x."""
    points = np.asarray(positions, np.float64)
    if not len(points):
        return False
    for axis in (1, 0):
        if np.unique(np.round(points[:, axis], 9)).size <= 2:
            return True
    return False


#: the colour of a surface's line in side views and on 2D strips ("side_line")
SIDE_LINE_COLOURS = {"free_surface": "#1f5fa8", "bathymetry": "#6b5536"}


@dataclass
class Trails:
    """Paths of particles (or element centres) over the outputs before: segments in 3D."""

    item_id: str
    segments: np.ndarray  # (k, 2, 3) float32
    visible: bool
    color: str = "#7f7f7f"
    #: on their surface, moved towards the camera as they are drawn (a slice's grid
    #: lines: :meth:`~lagoonviz.render.scene3d.SceneRenderer.face_camera`), not lifted off it
    facing: bool = False
    #: line width [px] for lines that carry their own (a surface's line in side views);
    #: 0: the width the renderer gives that kind of line
    width: float = 0.0


@dataclass
class VectorArrows:
    """Arrows of one item: shafts and head strokes as segments in 3D."""

    item_id: str
    segments: np.ndarray  # (k, 2, 3) float32
    visible: bool
    color: str | None = None  # None: the look's contour colour


@dataclass
class Trace:
    """One line of a time-series plot."""

    item_id: str
    name: str
    unit: str
    time: np.ndarray
    values: np.ndarray
    #: a measured line: the name of the computed line it goes with (drawn dashed in its
    #: colour); "" for computed lines
    measured_for: str = ""


@dataclass
class GaugeMarks:
    """Wave gauges of a series item in 3D: a staff per gauge and a dot at the water.

    Each gauge has the colour of its line in the plots, so 3D and plots read together.
    """

    item_id: str
    names: list[str]
    staffs: np.ndarray  # (k, 2, 3) float32: bottom and top of each staff
    dots: np.ndarray  # (k, 3) float32; z is NaN when the time is outside the record
    colors: list[str]
    visible: bool


@dataclass
class SetupMarks:
    """The signs of a "Case set-up" item in 3D, grouped by colour: lines, dots, filled
    areas and labels (text, position, colour), where the view draws them."""

    item_id: str
    lines: list[tuple[str, np.ndarray]]  # (colour, (n, 2, 3) float32)
    points: list[tuple[str, np.ndarray]]  # (colour, (m, 3) float32)
    faces: list[tuple[str, np.ndarray]]  # (colour, (k, 3, 3) float32)
    labels: list[tuple[str, tuple[float, float, float], str]]
    visible: bool
    #: the signs of the command selected in the set-up editor: (n, 2, 3) lines and
    #: (m, 3) dots, drawn over the others
    highlight: tuple[np.ndarray, np.ndarray] | None = None
    #: solids drawn as bodies: (colour, (k, 3, 3) float32), turned outwards
    bodies: list[tuple[str, np.ndarray]] = field(default_factory=list)


@dataclass(frozen=True)
class ProbePoint:
    """Where the Probe tool was clicked: the corners of the triangle hit in the
    mesh drawn then (``n_points`` points) and the weights in it, and the point in
    model coordinates. Another frame of the same grid reuses the corners; any other
    mesh (an iso-surface, a coarser frame) the point nearest to ``point``."""

    item_id: str
    nodes: tuple[int, ...]
    weights: tuple[float, ...]
    point: tuple[float, float, float]
    n_points: int


@dataclass
class Probe:
    """Everything an item has at a point (the Probe tool, like ParaView's)."""

    item_id: str
    #: the item's name and its case's
    name: str
    case: str
    #: the point in model coordinates (without the vertical scale)
    point: tuple[float, float, float]
    #: every array of the dataset there; vectors as their magnitude and components
    #: (``velocity``, ``velocity.x``, ...), like the colour-by choices
    values: dict[str, float]
    time: float | None = None
    #: REEF3D's output number of the frame
    output: int | None = None
    #: False while only the arrays drawn are there (the others are being read)
    complete: bool = True
    #: the corners were too far apart to interpolate: the nearest grid point's values
    nearest: bool = False
    #: what the coordinates in the case's files have more than the model's own
    #: (:mod:`lagoonviz.core.data.origin`)
    shift: tuple[float, float] = (0.0, 0.0)

    @property
    def place(self) -> tuple[float, float, float]:
        """The point in the coordinates of the case's files."""
        return self.point[0] + self.shift[0], self.point[1] + self.shift[1], self.point[2]

    def rows(self) -> list[tuple[str, str]]:
        """(name, value) to list: the place first, then the variables by name."""
        x, y, z = self.place
        across = [
            f"{v:.2f}" if off else _number(v) for v, off in zip((x, y), self.shift, strict=True)
        ]
        rows = [("x", across[0]), ("y", across[1]), ("z", _number(z))]
        if self.time is not None:
            rows.append(("time", _number(self.time)))
        if self.output is not None:
            rows.append(("output", str(self.output)))
        rows += [(name, _number(self.values[name])) for name in sorted(self.values, key=_by_name)]
        return rows

    def text(self) -> str:
        """Tab-separated lines (name, value) for the clipboard, headed by the item."""
        head = f"{self.case} · {self.name}" if self.case else self.name
        return "\n".join([head] + [f"{n}\t{v}" for n, v in self.rows()]) + "\n"


def _by_name(name: str) -> tuple:
    """A vector's components right after its magnitude, otherwise alphabetical."""
    base, _, component = name.partition(".")
    return (base.lower(), component)


def _number(value: float) -> str:
    if not np.isfinite(value):
        return "–"
    magnitude = abs(value)
    if magnitude != 0 and (magnitude >= 1e6 or magnitude < 1e-4):
        return f"{value:.6e}"
    return f"{value:.6g}"


def _values_at(
    point_data: dict[str, np.ndarray], nodes: np.ndarray, weights: np.ndarray
) -> dict[str, float]:
    """Every point array interpolated at the nodes with the weights."""
    values: dict[str, float] = {}
    for name, array in point_data.items():
        array = np.asarray(array)
        if array.ndim == 0 or array.shape[0] == 0 or not np.issubdtype(array.dtype, np.number):
            continue
        corner = array[nodes].astype(np.float64)
        if corner.ndim == 1:
            values[name] = float(corner @ weights)
            continue
        vector = (corner.reshape(len(nodes), -1) * weights[:, None]).sum(axis=0)
        if vector.size == 1:
            values[name] = float(vector[0])
            continue
        if vector.size <= 3:
            values[name] = float(np.linalg.norm(vector))
            labels = "xyz"
        else:
            labels = [str(i) for i in range(vector.size)]
        for label, component in zip(labels, vector, strict=False):
            values[f"{name}.{label}"] = float(component)
    return values


@dataclass(frozen=True)
class FrameKey:
    case: str
    dataset: str
    index: int
    arrays: tuple[str, ...]
    #: what is read from the frame: () the surface, ("slice", axis, position[, water])
    #: a section (water: only where phi >= 0, CFD's water)
    extra: tuple = ()
    #: every how many grid lines a surface is read (1: full detail; more while
    #: the time moves in the streaming memory mode)
    detail: int = 1
    #: the case shown with its mirror image: () no, ("y", plane) about y = plane
    mirror: tuple = ()
    #: "Without solids": the solids cut away, as ((dataset key, frame index), ...)
    clip: tuple = ()
    #: the case's calculated fields the item needs (calculator.Field), in order
    fields: tuple = ()
    #: a bed without depth or elevation of its own (SFLOW, CFD's bed from the
    #: volume, DIVEMesh's): the still water level they are made with (None: not)
    bed_level: float | None = None
    #: a 2D case shown as wide as the 3D cases beside it: () no, (low, high, to_low,
    #: to_high[, x_from, x_to]) its y range stretched to the wider one, and left out
    #: over the 3D cases' x range (x_from - x_to) when given
    widen: tuple = ()
    #: a picture between this output and the next: the share of the way (0: the output)
    share: float = 0.0


def _kind_of(key) -> tuple:
    """What frames read alike share: case, dataset, what is read, detail."""
    if isinstance(key, FrameKey):
        return (key.case, key.dataset, key.extra, key.detail)
    return (key,)


class FrameCache:
    """Least-recently-used cache of meshes with a memory budget: ``max_bytes``, or
    the memory use mode's (:mod:`lagoonviz.core.memory`) when not given. The pictures
    between outputs have a small part of it (:data:`BETWEEN_PART`): they are made again
    from the outputs at once, which are read from disk."""

    def __init__(self, max_bytes: int | None = None):
        self._max_bytes = max_bytes
        self._items: OrderedDict[FrameKey, SurfaceMesh] = OrderedDict()
        self._bytes = 0
        self._between: OrderedDict[FrameKey, int] = OrderedDict()  # those between: bytes
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        #: the size of the last frame of each dataset (and detail): what reading
        #: ahead would add (see BackgroundLoader.prefetch)
        self._sizes: dict[tuple, int] = {}

    @staticmethod
    def size_of(mesh: SurfaceMesh) -> int:
        """The bytes a frame holds. Its triangles count too: they were left out as
        shared between frames, but a surface read from a store makes its own for
        every frame (its wet cells), and a free surface of a million points held
        twice the budget (the computer ran out of memory reading a whole play range
        ahead); an array shared with the frame before is counted once more, the safe
        side."""
        total = mesh.points.nbytes + sum(a.nbytes for a in mesh.point_data.values())
        for extra in (mesh.normals, mesh.triangles, mesh.segments, mesh.outlines):
            if extra is not None:
                total += extra.nbytes
        return total

    def get(self, key: FrameKey) -> SurfaceMesh | None:
        with self._lock:
            mesh = self._items.get(key)
            if mesh is None:
                self.misses += 1
                return None
            self._items.move_to_end(key)
            self.hits += 1
            return mesh

    @property
    def max_bytes(self) -> int:
        if self._max_bytes is not None:
            return self._max_bytes
        from lagoonviz.core import memory

        return memory.current().cache_bytes

    @max_bytes.setter
    def max_bytes(self, value: int | None) -> None:
        self._max_bytes = value
        self.trim()

    def put(self, key: FrameKey, mesh: SurfaceMesh) -> None:
        with self._lock:
            if key in self._items:
                self._bytes -= self.size_of(self._items.pop(key))
            self._items[key] = mesh
            size = self.size_of(mesh)
            self._bytes += size
            self._sizes[_kind_of(key)] = size
            if getattr(key, "share", 0.0):
                self._between.pop(key, None)
                self._between[key] = size
                room = BETWEEN_PART * self.max_bytes
                while sum(self._between.values()) > room and len(self._between) > 8:
                    self._drop(next(iter(self._between)))
            self._evict(1)

    def _drop(self, key: FrameKey) -> None:
        self._between.pop(key, None)
        old = self._items.pop(key, None)
        if old is not None:
            self._bytes -= self.size_of(old)

    def size_hint(self, key: FrameKey) -> int | None:
        """The size of the last frame read like ``key`` (same dataset and kind), if
        any was."""
        with self._lock:
            return self._sizes.get(_kind_of(key))

    def trim(self) -> None:
        """Down to the budget (after the memory use mode changed)."""
        with self._lock:
            self._evict(0)

    def _evict(self, keep: int) -> None:
        budget = self.max_bytes
        while self._bytes > budget and len(self._items) > keep:
            self._drop(next(iter(self._items)))

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._items

    def __len__(self) -> int:
        return len(self._items)

    @property
    def nbytes(self) -> int:
        return self._bytes

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._between.clear()
            self._bytes = 0
            self._sizes.clear()

    def drop_case(self, case: str) -> int:
        """Forget the frames of one case (its files changed). Returns how many."""
        with self._lock:
            keys = [key for key in self._items if key.case == case]
            for key in keys:
                self._drop(key)
            return len(keys)


def _level_of(mesh: SurfaceMesh) -> float | None:
    """The still water level by a mesh: ``z - eta`` of a free surface where it has water,
    ``z + depth`` of a bed (REEF3D writes the still water depth with it); None where it does
    not say."""
    z = mesh.points[:, 2].astype(np.float64)
    eta, depth = mesh.point_data.get("eta"), mesh.point_data.get("depth")
    if eta is not None and eta.ndim == 1:
        level = z - eta
        wet = mesh.point_data.get("wetdry")
        if wet is not None and np.shape(wet) == np.shape(z):
            wet = np.nan_to_num(np.asarray(wet)) >= 0.5
            level = level[wet]  # (where it is dry a run writes the ground)
    elif depth is not None and depth.ndim == 1:
        level = z + depth
    else:
        return None
    level = level[np.isfinite(level)]
    return float(np.median(level)) if len(level) else None


class DataManager:
    """Opens the cases of a scene and loads the frames its items show."""

    def __init__(self, scene: Scene, cache: FrameCache | None = None):
        self.scene = scene
        self.cache = cache or FrameCache()
        self._cases: dict[str, Case] = {}
        #: the domain's y range of each case item (for *Mirror in y*)
        self._y_spans: dict[str, tuple[float, float]] = {}
        #: whether a case is 2D, by case item
        self._two_d: dict[str, bool] = {}
        self._errors: dict[str, str] = {}
        #: smooth films and playing: the model's time from picture to picture [s] (0:
        #: one picture per output), and whether to draw between the outputs now. Only
        #: what is drawn: plots, values and all that is read stay with the outputs
        self.smooth = 0.0
        self.between = False
        #: how it went, by (case, dataset): the steps drawn between, those where the
        #: outputs do not join, those where the way between them is a guess
        self._between_steps: dict[tuple[str, str], tuple[set, set, set]] = {}
        self._between_lock = threading.Lock()
        self._between_locks: dict[tuple[str, str], threading.Lock] = {}
        #: why an item is not shown, by item (the 3D view's; its Properties say it)
        self.problems: dict[str, str] = {}
        #: frames that could not be read, and why: playing goes past them (shows what
        #: it has) rather than waiting for them; forgotten when their case is reloaded
        self.failed: dict[FrameKey, str] = {}
        self._resolved: dict[str, str] = {}
        self._auto_ranges: dict[tuple, tuple[float, float]] = {}
        #: measured files of series items: path -> (modification time, (time, columns))
        self._measured: dict[Path, tuple] = {}
        #: lines and areas of discharges and balances: file -> (its time, segments)
        self._flow_lines: dict[Path, tuple] = {}
        #: item -> (the frame's mesh (weak), variable, mode, its range): the automatic
        #: colour range of the frame shown, found once per frame
        self._frame_ranges: dict[str, tuple] = {}
        #: (dataset key, variable) -> a variable's values sampled over the run, made
        #: in a loader thread when the first frame is read (see _sampled_values)
        self._samples: dict[tuple, list[np.ndarray]] = {}
        self._samples_lock = threading.Lock()
        #: those being sampled now: set when done
        self._sampling: dict[tuple, threading.Event] = {}
        #: particle trails: ids and their centres of each output read for them
        self._trail_centres: dict[FrameKey, tuple[np.ndarray, np.ndarray]] = {}
        self._still_water: dict[tuple, float] = {}
        self._wet: dict[str, tuple] = {}  # item -> (base, kept triangles[, depth])
        self._logged: tuple[tuple, np.ndarray | None] | None = None
        #: set-ups of case folders (their input files), by folder
        self._setups: dict[str, CaseSetup] = {}
        #: the command selected in the set-up editor: (case item, file, code, occurrence)
        self.highlight: tuple[str, str, str, int] | None = None
        self._lock = threading.Lock()
        #: background maps and the georeference of cases
        self.backgrounds = Backgrounds(self)
        #: the time is moving (playing, the timeline dragged): in the streaming memory
        #: mode, large surfaces are read coarser meanwhile, and in every mode the
        #: iso-surfaces of large volumes (FrameKey.detail)
        self.moving = False
        #: flow textures made lately (lic_texture), made in the 3D view's thread too
        self._lic_cache: dict = {}
        self._lic_lock = threading.Lock()
        #: a frame was asked for coarser while the time moved: shown at full detail
        #: once it stands still
        self.coarse = False

    # ------------------------------------------------------------- cases
    def reload(self, case_item_id: str | None = None) -> list[str]:
        """Read a case's folders again (all cases by default): new outputs of a running
        simulation, a restart, new gauges or profiles. The frames read so far are
        forgotten, since a restart may have rewritten them; colour ranges are kept, so
        colours stay comparable. Returns the reloaded case paths."""
        paths = []
        for item in self.scene:
            if item.kind != "case" or (case_item_id and item.id != case_item_id):
                continue
            raw = str(item.properties.get("path", ""))
            if not raw:
                continue
            key = self._resolved.get(raw) or case_key(raw)
            with self._lock:
                old = self._cases.pop(key, None)
                self._errors.pop(key, None)
            if old is not None and hasattr(old, "close"):
                old.close()  # on another computer: let go there too
            self.cache.drop_case(key)
            for failed in [k for k in self.failed if k.case == key]:
                self.failed.pop(failed, None)
            paths.append(key)
        if paths:  # differences with a case read again: made again
            for key, case in self._cases.items():
                made = [k for k, d in case.datasets.items() if d.role == "difference"]
                for name in made:
                    del case.datasets[name]
                if made:
                    self.cache.drop_case(key)
        self._still_water.clear()
        self._wet.clear()
        self._y_spans.clear()
        self._two_d.clear()
        self._logged = None
        self.__dict__.pop("_volume_boxes", None)  # (a new run: another domain)
        with self._samples_lock:
            self._samples.clear()  # the run may have grown: sampled again
        for key in [k for k in self._setups if not self._setups[k].control.modified]:
            if not self._setups[key].ctrl.modified:
                del self._setups[key]  # read again (edits not saved yet are kept)
        return paths

    def signature(self, case_item_id: str) -> tuple:
        """A cheap fingerprint of a case's output folders (their modification times
        and the run logs' sizes): it changes when the simulation writes something."""
        path = str(self.scene.get(case_item_id).properties.get("path", ""))
        if not is_remote(path):
            return case_signature(path)
        case = self._cases.get(self._resolved.get(path) or case_key(path))
        if case is None:
            return ()
        kept = self.__dict__.setdefault("_signatures", {})
        found = case.signature()
        if found is None:  # no answer now: as it was
            return kept.get(case_item_id, ())
        kept[case_item_id] = found
        return found

    def grow(self, case_item_id: str, before: tuple, after: tuple) -> bool:
        """New outputs of a run still writing into its LAGOON stores, picked up without
        reading the case folder again, when from ``before`` to ``after`` (two
        signatures) only the run log and the time arrays of stored outputs grew that
        read their new times themselves (free surface, bed, volume). The case and the
        frames read so far stay (a store only appends), so following a run does not
        stall the view nor read again what was shown. False when anything else changed
        (a new run, a new store, VTK output, other stored outputs): then the case has
        to be read again (:meth:`reload`)."""
        if not before or not after or [n for n, _ in before] != [n for n, _ in after]:
            return False
        case = self.case(case_item_id)
        if case is None:
            return False
        groups: dict[str, list] = {}
        for dataset in case.datasets.values():
            output = getattr(dataset, "output", None)
            if output is not None and hasattr(dataset, "refresh"):
                groups.setdefault(os.path.normcase(str(output.group.path.resolve())), []).append(
                    dataset
                )
        root = Path(case.path)
        grown = []
        for (name, old), (_name, new) in zip(before, after, strict=True):
            if old == new:
                continue
            if name.startswith("REEF3D_Case/"):
                continue  # the run log: what it says about the run is read when needed
            if ".lagoon/" not in name:
                return False  # an output folder (VTK files), a store made or replaced
            found = groups.get(os.path.normcase(str((root / name).resolve())))
            if not found:
                return False  # stored output without its own refresh (AMR, bodies, ...)
            grown += found
        for dataset in grown:
            dataset.refresh()
        return True

    def open(self, path: str | Path) -> Case:
        """Open (or return the already open) case at ``path``."""
        raw = str(path)
        key = self._resolved.get(raw)
        if key is None:
            key = self._resolved[raw] = case_key(path)
        with self._lock:
            case = self._cases.get(key)
            if case is None:
                if key in self._errors and is_remote(key):
                    # asked for at every redraw: the other computer is tried again
                    # when the case is opened or reloaded, not each time
                    raise OSError(self._errors[key])
                try:
                    case = open_case(key)
                except (OSError, ValueError) as error:
                    self._errors[key] = str(error)
                    raise
                self._cases[key] = case
                self._errors.pop(key, None)
            return case

    def forget_error(self, path: str | Path) -> None:
        """Try a case that could not be opened again when it is asked for next."""
        try:
            self._errors.pop(case_key(path), None)
        except ValueError:  # (no address: opening it says so)
            pass

    # ------------------------------------------------------------- statistics
    def statistics_recipe(self, properties: dict, case=None):
        """The recipe of a statistics item (:class:`~lagoonviz.core.statistics.Recipe`):
        its source output (default the free surface, else the bed), window, variables
        and wet depth; None when the case has no surface to make it of."""
        from lagoonviz.core.statistics import Recipe

        source = str(properties.get("source", "") or "")
        if not source and case is not None:
            found = case.by_role("free_surface") or case.by_role("bed")
            source = found.key if found is not None else ""
        if not source:
            return None
        names = [v.strip() for v in str(properties.get("of_variables", "")).split(",") if v.strip()]
        return Recipe(
            source,
            float(properties.get("start", 0.0) or 0.0),
            float(properties.get("end", 0.0) or 0.0),
            names,
            float(properties.get("wet_depth", 0.01)),
        )

    def statistics_file(self, item_id: str) -> Path | None:
        """Where a statistics item's map is (or will be) kept."""
        from lagoonviz.core.statistics import FOLDER

        item = self.scene.get(item_id)
        recipe = self.statistics_recipe(item.properties, self.case(item_id))
        folder = self.case_folder(item_id)
        if recipe is None or folder is None:
            return None
        return folder / FOLDER / recipe.name()

    def _statistics_dataset(self, case_item, case, properties: dict):
        from lagoonviz.core.statistics import FOLDER, StatisticsDataset

        recipe = self.statistics_recipe(properties, case)
        if recipe is None:
            return None
        path = Path(case.path)
        path = path.parent if path.is_file() else path
        path = path / FOLDER / recipe.name()
        key = "statistics_" + path.stem
        found = case.datasets.get(key)
        if found is not None:
            return found
        if not path.is_file():
            return None
        try:
            found = StatisticsDataset(key, path)
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):  # not a whole map
            return None
        case.datasets[key] = found
        return found

    # ------------------------------------------------------------- two runs
    def reference_case(self, case_item, properties: dict):
        """The case item a difference takes off: the one named, else the next other one."""
        named = str(properties.get("reference", "") or "")
        cases = [i for i in self.scene if i.kind == "case" and i.id != case_item.id]
        return next((i for i in cases if i.id == named), None) or (
            cases[0] if cases and not named else None
        )

    def output_times(self, case_item, dataset) -> tuple[np.ndarray, bool]:
        """(the time of every output of a dataset by its own case, whether in seconds)."""
        if dataset.times is not None:
            return np.asarray(dataset.times, np.float64), True
        case = self.case(case_item.id)
        dt = float(case_item.properties.get("print_interval", 0.0) or 0.0)
        dt = dt or (case.print_interval if case is not None else None) or self.print_interval()
        steps = np.asarray(dataset.steps, np.float64)
        return steps * (dt or 1.0) + (dataset.time_offset if dt else 0.0), bool(dt)

    def difference_pair(self, case_item, properties: dict):
        """The two surfaces a difference is of: ((case item, case, surface), the same of the
        reference); ValueError says what is missing."""
        from lagoonviz.core.difference import partner, sources, surface

        case = self.case(case_item.id)
        other_item = self.reference_case(case_item, properties)
        other = self.case(other_item.id) if other_item is not None else None
        if case is None or other is None:
            raise ValueError("a difference needs two cases open")
        source = str(properties.get("source", "") or "")
        mine = case.datasets.get(source) if source else next(iter(sources(case)), None)
        if mine is None:
            raise ValueError(f"{case_item.name} has no surface to compare")
        wanted = str(properties.get("reference_source", "") or "")
        theirs = other.datasets.get(wanted) if wanted else partner(other, mine)
        if theirs is None:
            raise ValueError(f"{other_item.name} has no output to compare {mine.label} with")
        return tuple(
            (item, one, surface(one, found, self.still_level(item.id, found)))
            for item, one, found in ((case_item, case, mine), (other_item, other, theirs))
        )

    def difference_recipes(self, pair, properties: dict) -> list[tuple]:
        """The statistics maps of a difference over the whole run: (surface, times, recipe,
        file) of the run and of the reference, over the same window."""
        from lagoonviz.core.statistics import FOLDER, Recipe

        shift = float(properties.get("reference_shift", 0.0) or 0.0)
        found = []
        for k, (item, case, dataset) in enumerate(pair):
            times, _known = self.output_times(item, dataset)
            found.append((case, dataset, times + (shift if k else 0.0)))
        start = max(float(properties.get("start", 0.0) or 0.0), *(t[0] for _c, _d, t in found))
        last = min(float(t[-1]) for _c, _d, t in found)
        end = min(float(properties.get("end", 0.0) or 0.0) or last, last)
        wet = float(properties.get("wet_depth", 0.01))
        out = []
        for case, dataset, times in found:
            recipe = Recipe(dataset.key, round(start, 6), round(end, 6), [], wet)
            path = Path(case.path)
            path = (path.parent if path.is_file() else path) / FOLDER / recipe.name()
            out.append((dataset, times, recipe, path))
        return out

    def _difference_dataset(self, case_item, case, properties: dict):
        from lagoonviz.core.difference import OVER, DifferenceDataset

        try:
            pair = self.difference_pair(case_item, properties)
        except (OSError, ValueError):
            return None
        (_mine, _case, run), (other_item, _other, reference) = pair
        wet = float(properties.get("wet_depth", 0.01))
        names = (case_item.name, other_item.name)
        if properties.get("over") == OVER[1]:
            maps = self.difference_recipes(pair, properties)
            files = [path for _d, _t, _r, path in maps]
            stamps = tuple(p.stat().st_mtime_ns if p.is_file() else 0 for p in files)
            if not all(stamps):
                return None  # (not computed yet)
            told: tuple = (*map(str, files), stamps)
        else:
            (times, known), (others, _) = (self.output_times(i, d) for i, _c, d in pair)
            others = others + float(properties.get("reference_shift", 0.0) or 0.0)
            told = (
                run.key, len(times), float(times[0]), float(times[-1]), str(reference.folder),
                reference.key, len(others), float(others[0]), float(others[-1]),
                reference.written_span(), run.written_span(),
            )  # fmt: skip
        key = f"difference_{abs(hash((told, wet, names))):x}"
        found = case.datasets.get(key)
        if found is not None:
            return found
        if properties.get("over") == OVER[1]:
            from lagoonviz.core.statistics import StatisticsDataset

            try:
                made = [StatisticsDataset(p.stem, p) for p in files]
            except (OSError, ValueError, KeyError, zipfile.BadZipFile):
                return None
            found = DifferenceDataset(key, *made, wet_depth=wet, names=names)
        else:
            found = DifferenceDataset(key, run, reference, times, others, wet, known, names)
        # (those of settings before: a few kept, for undo and for several items)
        old = [k for k, d in case.datasets.items() if d.role == "difference"]
        for gone in old[: max(len(old) - 7, 0)]:
            del case.datasets[gone]
        case.datasets[key] = found
        return found

    def _moving_dataset(self, case, properties: dict):
        """The body of a "Moving body from a file" item; None without its files."""
        from lagoonviz.core.data.moving import MovingDataset, recipe_of

        path = Path(case.path)
        recipe = recipe_of(properties, path.parent if path.is_file() else path)
        if recipe is None:
            return None
        told = self.__dict__.setdefault("_moving_told", set())
        try:
            key = recipe.key()
            if key not in case.datasets:
                case.datasets[key] = MovingDataset(key, recipe)
        except (OSError, ValueError) as error:
            if str(error) not in told:  # (once, not with every picture)
                told.add(str(error))
                log.warning("moving body: %s", error)
            return None
        return case.datasets[key]

    def dataset_times(self, dataset) -> np.ndarray:
        """The simulation time of every frame of a dataset (its own, else the output
        number times the output interval, else the output number)."""
        if dataset.times is not None:
            return np.asarray(dataset.times, np.float64)
        dt = self.print_interval() or 1.0
        steps = np.array([frame.step * dt for frame in dataset.frames], np.float64)
        return steps + dataset.time_offset

    def error(self, item_id: str) -> str | None:
        """Why the case of an item could not be opened, if it could not."""
        case_item = self.case_item(item_id)
        if case_item is None:
            return "no case loaded"
        path = case_item.properties.get("path", "")
        if not path:
            return "no path"
        return self._errors.get(self._resolved.get(path) or case_key(path))

    def case_item(self, item_id: str) -> SceneItem | None:
        """The case item an item belongs to (itself for a case)."""
        if item_id not in self.scene:
            return None
        item = self.scene.get(item_id)
        if item.kind == "case":
            return item
        return self._case_item_for(str(item.properties.get("case", "")))

    def _case_item_for(self, ref: str) -> SceneItem | None:
        if ref and ref in self.scene and self.scene.get(ref).kind == "case":
            return self.scene.get(ref)
        for other in self.scene:  # unassigned items use the first case
            if other.kind == "case":
                return other
        return None

    def case(self, item_id: str) -> Case | None:
        case_item = self.case_item(item_id)
        if case_item is None or not case_item.properties.get("path"):
            return None
        try:
            case = self.open(case_item.properties["path"])
        except (OSError, ValueError):
            return None
        self._set_clock(case_item, case)
        return case

    def _set_clock(self, case_item: SceneItem, case: Case) -> None:
        """Put a case on the session's clock (its *Clock*): automatic, a run coupled
        to another (a CFD taking its waves from FNPF) shifted by where it starts on
        that one's clock (I 241); own: its own times; shifted: by *Time shift*."""
        props = case_item.properties
        mode = str(props.get("clock", CLOCKS[0]))
        if mode == CLOCKS[1]:
            offset = 0.0
        elif mode == CLOCKS[2]:
            offset = float(props.get("time_shift", 0.0) or 0.0)
        else:
            offset = case.coupled_offset
        if offset != case.time_offset:
            case.set_time_offset(offset)
            self._logged = None  # the timeline's times move with it

    def time_offset(self, item_id: str) -> float:
        """Seconds the times of an item's case are shifted by on the session's clock."""
        case = self.case(item_id)
        return case.time_offset if case is not None else 0.0

    def dataset(self, item_id: str) -> Dataset | None:
        """The dataset an item shows: its ``dataset`` property, else the one for its role."""
        item = self.scene.get(item_id)
        return self.dataset_for(item.kind, item.properties)

    def dataset_for(self, kind: str, properties: dict) -> Dataset | None:
        """The dataset an item of this kind with these properties would show."""
        case_item = self._case_item_for(str(properties.get("case", "")))
        if case_item is None or not case_item.properties.get("path"):
            return None
        try:
            case = self.open(case_item.properties["path"])
        except (OSError, ValueError):
            return None
        self._set_clock(case_item, case)
        if kind == "statistics":
            return self._statistics_dataset(case_item, case, properties)
        if kind == "difference":
            return self._difference_dataset(case_item, case, properties)
        if kind == "moving":
            return self._moving_dataset(case, properties)
        on_surface = kind == "streamlines" and properties.get("lines_in") == "free surface"
        key = properties.get("dataset", "")
        if key and key in case.datasets:
            chosen = case.datasets[key]
            # streamlines on the free surface: the volume chosen (its only choices)
            # stands for its run's free surface (read as a surface it was no x-y grid)
            if not (on_surface and chosen.kind == "UnstructuredGrid"):
                return chosen
        role = DATA_KINDS.get(kind)
        if on_surface:
            role = "free_surface"  # streamlines on the free surface use its output
        return case.by_role(role) if role else None

    def volume_case(self, prefer: str | None = None) -> str | None:
        """The case new slices, iso-surfaces and streamlines cut: ``prefer`` (a case
        item, or any item of it) if its case has a volume, else the first case
        that has one; None if none has."""
        cases = [item.id for item in self.scene if item.kind == "case"]
        if prefer:
            owner = self.case_item(prefer)
            if owner is not None:
                cases.insert(0, owner.id)
        for case_id in dict.fromkeys(cases):
            if self.dataset_for("slice", {"case": case_id}) is not None:
                return case_id
        return None

    # ------------------------------------------------------------- choices
    def dataset_choices(self, item_id: str) -> list[str]:
        """The case's datasets an item can show: slices and streamlines a volume,
        iso-surfaces and iso-volumes a volume or a surface (free surface, bed, ...)."""
        case = self.case(item_id)
        if case is None:
            return []
        kind = self.scene.get(item_id).kind if item_id in self.scene else ""
        if kind == "statistics":
            from lagoonviz.core.statistics import SOURCE_ROLES

            return [k for k, d in case.datasets.items() if d.role in SOURCE_ROLES]
        if kind in ("slice", "streamlines", "volume", "iso_surface", "iso_volume"):
            return [k for k, d in case.datasets.items() if shows(kind, d)]
        return [k for k, d in case.datasets.items() if d.role not in ("moving", "difference")]

    def addable(self, kind: str) -> list[tuple[str, str, str]]:
        """The data a new item of this kind can show, in every open case: (case item,
        dataset key, label), e.g. an iso-surface of NHFLOW's volume, of SFLOW's free
        surface or of its bed. The label names the case when several are open."""
        cases = [i for i in self.scene if i.kind == "case"]
        found = []
        for case_item in cases:
            try:
                case = self.open(case_item.properties["path"])
            except (KeyError, OSError, ValueError):
                continue
            for key, dataset in case.datasets.items():
                if not shows(kind, dataset):
                    continue
                label = dataset.label + (f" [{key}]" if key != dataset.key else "")
                if getattr(dataset, "earlier_run", False):
                    label += " (earlier run)"
                if len(cases) > 1:
                    label = f"{case_item.name}: {label}"
                found.append((case_item.id, key, label))
        return found

    def variable_choices(self, item_id: str) -> list[str]:
        dataset = self.dataset(item_id)
        if dataset is None:
            return ["none"]
        fields = usable(self.calculated(item_id), dataset.components)
        own = list(dataset.variables())
        if self.scene.get(item_id).kind == "bathymetry":  # made where the output has none
            own += [name for name in sorted(BED_ARRAYS) if name not in own]
        if "velocity" in own and self.is_free_cut(self.scene.get(item_id)):
            own[own.index("velocity") :] = [*own[own.index("velocity") :], *cuts.PARTS]
        return ["none", *own, *variable_names(fields)]

    def choices(self, item_id: str, provider: str) -> list[str]:
        if provider == "variables":
            return self.variable_choices(item_id)
        if provider == "iso_volumes":  # of the item's case
            mine = self.case_item(item_id)
            found = [
                i.id for i in self.scene if i.kind == "iso_volume" and self.case_item(i.id) is mine
            ]
            return ["", *found]
        if provider == "datasets":
            return ["", *self.dataset_choices(item_id)]
        if provider == "cases":
            return ["", *[i.id for i in self.scene if i.kind == "case"]]
        if provider == "series":
            case = self.case(item_id)
            return ["", *case.series] if case else [""]
        if provider == "profiles":
            case = self.case(item_id)
            return ["", *case.profiles] if case else [""]
        if provider == "verticals":
            case = self.case(item_id)
            return ["", *case.verticals] if case else [""]
        if provider == "vertical_values":
            found = self.vertical_set(item_id)
            return ["", *(found.shows() if found is not None else [])]
        if provider == "other_verticals":
            mine = self.case_item(item_id)
            found = [""]
            for item in self.scene:
                case = self.case(item.id) if item.kind == "case" and item is not mine else None
                found += [f"{item.id}/{k}" for k in case.verticals] if case is not None else []
            return found
        if provider == "other_cases":
            mine = self.case_item(item_id)
            return ["", *[i.id for i in self.scene if i.kind == "case" and i is not mine]]
        if provider in ("difference_sources", "reference_sources"):
            from lagoonviz.core.difference import sources

            owner = self.case_item(item_id)
            if provider == "reference_sources" and owner is not None:
                owner = self.reference_case(owner, self.scene.get(item_id).properties)
            case = self.case(owner.id) if owner is not None else None
            return ["", *(d.key for d in sources(case))]
        if provider == "other_sections":
            mine = self.case_item(item_id)
            found = [""]
            for item in self.scene:
                case = self.case(item.id) if item.kind == "case" and item is not mine else None
                if case is not None:
                    found += [f"{item.id}/{k}" for k, p in case.profiles.items() if _is_section(p)]
            return found
        if provider == "section_values":
            found = self.profile_set(item_id)
            return ["", *(found.shows() if hasattr(found, "file") else [])]
        if provider == "vectors":
            dataset = self.dataset(item_id)
            names = [n for n, c in dataset.components.items() if c == 3] if dataset else []
            return vector_choices(names)
        if provider == "vector_fields":  # streamlines: the fields themselves, no colours
            dataset = self.dataset(item_id)
            return [
                "none",
                *([n for n, c in dataset.components.items() if c == 3] if dataset else []),
            ]
        raise ValueError(f"unknown choice provider {provider!r}")

    def labelled_choices(self, item_id: str, provider: str) -> list[tuple[str, str]]:
        """(label, value) pairs for a choice list, e.g. ("NHFLOW free surface", "nhflow_...")."""
        values = self.choices(item_id, provider)
        if provider == "datasets":
            case = self.case(item_id)
            dataset = self.dataset(item_id) if item_id in self.scene else None
            auto = f"automatic ({dataset.label})" if dataset is not None else "automatic"
            return [
                (
                    auto
                    if v == ""
                    else f"{case.datasets[v].label} [{v}]"
                    if case and v in case.datasets
                    else v,
                    v,
                )
                for v in values
            ]
        if provider == "other_cases":
            return [
                ("the other case" if v == "" else f"{self.scene.get(v).name} [{v}]", v)
                for v in values
            ]
        if provider in ("difference_sources", "reference_sources"):
            owner = self.case_item(item_id)
            if provider == "reference_sources" and owner is not None:
                owner = self.reference_case(owner, self.scene.get(item_id).properties)
            case = self.case(owner.id) if owner is not None else None
            return [("automatic" if v == "" else f"{case.datasets[v].label}", v) for v in values]
        if provider == "cases":
            return [
                ("first case" if v == "" else f"{self.scene.get(v).name} [{v}]", v) for v in values
            ]
        if provider == "iso_volumes":
            return [
                ("everywhere" if v == "" else f"{self.scene.get(v).name} [{v}]", v) for v in values
            ]
        if provider == "series":
            case = self.case(item_id)
            return [
                ("first file" if v == "" else case.series[v].label if case else v, v)
                for v in values
            ]
        if provider == "profiles":
            case = self.case(item_id)
            return [
                ("first" if v == "" else case.profiles[v].label if case else v, v) for v in values
            ]
        if provider == "verticals":
            case = self.case(item_id)
            return [
                ("first" if v == "" else case.verticals[v].label if case else v, v) for v in values
            ]
        if provider == "vertical_values":
            from lagoonviz.core.verticals import called

            return [("automatic" if v == "" else called(v)[0], v) for v in values]
        if provider == "other_verticals":
            return [("nothing" if v == "" else self.other_vertical(v)[0], v) for v in values]
        if provider == "other_sections":
            return [("nothing" if v == "" else self._other_section(v)[0], v) for v in values]
        if provider == "section_values":
            from lagoonviz.core.sampling import SHOWN

            return [("automatic" if v == "" else SHOWN.get(v, (v,))[0], v) for v in values]
        return [(v, v) for v in values]

    # ------------------------------------------------------------- time
    def print_interval(self) -> float | None:
        """Seconds between frames of the first case that knows it."""
        for item in self.scene:
            if item.kind == "case":
                dt = float(item.properties.get("print_interval", 0.0) or 0.0)
                if dt > 0:
                    return dt
                case = self.case(item.id)
                if case is not None and case.print_interval:
                    return case.print_interval
        return None

    def n_frames(self) -> int:
        counts = [
            d.last_step + 1
            for item in self.scene
            if item.kind in DATA_KINDS and (d := self.dataset(item.id)) is not None
        ]
        if not counts:
            counts = [
                c.n_frames
                for item in self.scene
                if item.kind == "case" and (c := self.case(item.id))
            ]
        return max(counts, default=0)

    def logged_times(self) -> np.ndarray | None:
        """Simulation times of the shown outputs from REEF3D's run log: all the times
        at which a shown surface or volume has a frame. None unless every one of them
        is in a run log (then the timeline goes by output numbers, as before)."""
        datasets = []
        for item_id in self.data_items():
            dataset = self.dataset(item_id)
            # beds, DIVEMesh's solids and bed and maps over a window are shown at any time:
            # not part of it (a statistics map has no times: it took those of the run away)
            if dataset is None or dataset.role in ("bed", "statistics", *CASE_ROLES):
                continue
            if getattr(dataset, "still", False) is not True:
                datasets.append(dataset)
        key = tuple((d.folder, d.key, len(d), d.time_offset) for d in datasets)
        if self._logged is not None and self._logged[0] == key:
            return self._logged[1]
        times = None
        if datasets and all(d.times is not None for d in datasets):
            times = np.unique(np.round(np.concatenate([d.times for d in datasets]), 9))
        self._logged = (key, times)
        return times

    def output_interval(self) -> float | None:
        """The time from one output to the next (the middle one), None with fewer than
        two: how fast what the looks draw themselves may move (the Sea look's ripples)."""
        times = np.asarray(self.timeline()[0], float)
        steps = np.diff(times[np.isfinite(times)])
        steps = steps[steps > 0]
        return float(np.median(steps)) if len(steps) else None

    def timeline(self) -> tuple[np.ndarray, np.ndarray, str]:
        """(times, frame numbers, unit) of the timeline's frames.

        With a run log: the logged simulation times, numbered from 0. Without: REEF3D's
        output numbers from the first with data, times = number x output interval (or
        the numbers themselves when the interval is not known)."""
        times = self.logged_times()
        if times is not None and times.size:
            return times, np.arange(times.size), "s"
        n = self.n_frames()
        if n == 0:
            return np.zeros(0), np.zeros(0, int), "s" if self.series_items() else "frame"
        steps = np.arange(min(self.first_output(), n - 1), n)
        dt = self.print_interval()
        return (steps * dt, steps, "s") if dt else (steps.astype(float), steps, "frame")

    def time_range(self) -> tuple[float, float, str]:
        """(start, end, unit) of the timeline: seconds if known, otherwise frames."""
        times = self.logged_times()
        if times is not None and times.size:
            return 0.0, float(times[-1]), "s"
        n = self.n_frames()
        dt = self.print_interval()
        if dt:
            return 0.0, max(n - 1, 0) * dt, "s"
        if n == 0 and self.series_items():
            return 0.0, self.series_end(), "s"  # only time series: plain seconds
        return 0.0, float(max(n - 1, 0)), "frame"

    def time_in_seconds(self) -> bool:
        """True if the scene time is in seconds, so plots can follow the timeline."""
        return self.time_range()[2] == "s"

    def frame_index(self, item_id: str, time: float | None = None) -> int | None:
        dataset = self.dataset(item_id)
        if dataset is None:
            return None
        if dataset.role == "statistics" or getattr(dataset, "still", False) is True:
            return 0  # a map over a window: the same at any time
        time = self.scene.time if time is None else time
        if dataset.role == "moving":  # (before it starts where it will)
            return dataset.index_at_time(time) or 0
        index = self._index_at(dataset, time)
        if index is None and dataset.time_offset:
            # a run started later on the session's clock (a coupled run's CFD, I 241):
            # before it starts, its first output, the water it starts from
            return 0
        if index is None and dataset.role in RUN_MAPS:
            return 0  # a map of all the run so far (its maxima): shown at any time
        return index

    def drawn_key(self, item_id: str, time: float | None = None) -> FrameKey | None:
        """The frame an item is drawn with at a time: :meth:`frame_key`, and with
        :attr:`between` on, between two outputs, one between them
        (:mod:`lagoonviz.core.data.between`)."""
        key = self.frame_key(item_id, time)
        if key is None or not self.between or not self.time_in_seconds():
            return key
        try:
            return self._key_between(item_id, key, time)
        except Exception:  # noqa: BLE001 (the output is there to draw)
            self._not_between(key, "nothing drawn between the outputs of %s")
            return key

    def _not_between(self, key: FrameKey, text: str) -> None:
        """What went wrong between two outputs, in the log, once for each dataset."""
        told = self.__dict__.setdefault("_between_told", set())
        if (key.case, key.dataset) not in told:
            told.add((key.case, key.dataset))
            log.warning(text, key.dataset, exc_info=True)

    def _key_between(self, item_id: str, key: FrameKey, time: float | None) -> FrameKey:
        dataset = self.dataset(item_id)
        if len(dataset.frames) < 2 or dataset.role in ("statistics", "difference", *RUN_MAPS):
            return key
        if self.scene.get(item_id).kind in WATER_KINDS and "velocity" in dataset.components:
            key = replace(key, arrays=tuple(sorted({*key.arrays, "velocity"})))
        time = self.scene.time if time is None else float(time)
        times = self._seconds(dataset)
        index = int(np.searchsorted(times, time + 1e-9, side="right")) - 1
        if not 0 <= index < len(times) - 1:
            return key
        step = times[index + 1] - times[index]
        if step > GAP * self.usual_step(dataset):
            return key  # outputs missing: what is there stays until the next
        share = round(float((time - times[index]) / step), 9)
        return replace(key, index=index, share=share) if share > 0 else key

    def _seconds(self, dataset: Dataset) -> np.ndarray:
        """The time of each output of a dataset [s] on the timeline."""
        if dataset.times is not None:
            return np.asarray(dataset.times, float)
        steps = np.asarray(dataset.steps, float)
        return steps * (self.print_interval() or 1.0) + dataset.time_offset

    def usual_step(self, dataset: Dataset) -> float:
        """The time from one output of a dataset to the next [s], 0 with fewer than two."""
        cache = self.__dict__.setdefault("_usual_steps", {})
        key = (dataset.folder, dataset.key, len(dataset.frames))
        if key not in cache:
            steps = np.diff(self._seconds(dataset))
            steps = steps[steps > 0]
            cache[key] = float(np.median(steps)) if len(steps) else 0.0
        return cache[key]

    def goes_between(self, item_id: str) -> bool:
        """Whether an item can be drawn between its outputs at all (a tank that moves
        cannot yet, nor a map of a whole run)."""
        dataset = self.dataset(item_id)
        if (
            dataset is None
            or len(dataset.frames) < 2
            or dataset.role in ("statistics", "difference", *RUN_MAPS)
        ):
            return True  # (nothing that moves)
        return not getattr(getattr(dataset, "output", None), "moving", 0)

    def picture_interval(self) -> float | None:
        """The model's time from one picture to the next: from output to output, or
        what a smooth film or player steps (:attr:`smooth`)."""
        return self.smooth or self.output_interval()

    def load_drawn(self, item_id: str, time: float | None = None) -> SurfaceMesh | None:
        """The mesh an item is drawn with (:meth:`drawn_key`). Blocking."""
        key = self.drawn_key(item_id, time)
        return self.load_key(key) if key else None

    def _index_at(self, dataset: Dataset, time: float) -> int | None:
        """The frame of a dataset shown at a time, None before it has one."""
        if dataset.times is not None and self.logged_times() is not None:
            index = dataset.index_at_time(time)
            if index is None and dataset.role == "bed":
                return 0  # a bed is shown at any time: it rarely changes between runs
            return index
        dt = self.print_interval()
        if dataset.times is not None and dt:
            # its own times (DEM, written at its own interval) on a timeline in seconds
            index = dataset.index_at_time(time)
            return 0 if index is None and dataset.role == "bed" else index
        # without times from the run: by output number, on the case's own clock
        time -= dataset.time_offset
        output = time / dt if dt else time
        # before this run's first output (e.g. outputs left from a run that was
        # restarted): nothing to show. One output of slack: mooring output starts at 1.
        if dataset.role != "bed" and round(output) < dataset.frames[0].step - 1:
            return None  # (a bed is shown at any time: it rarely changes between runs)
        return dataset.frame_index(output)

    def first_output(self, case_item_id: str | None = None) -> int:
        """First REEF3D output with data among the shown surfaces and volumes (beds
        aside), of one case or of all. 0 without data. The timeline starts here, so a
        run whose first outputs were overwritten by a restart never shows nothing."""
        firsts = []
        for item_id in self.data_items():
            if case_item_id is not None and self.case_item(item_id) is not self.scene.get(
                case_item_id
            ):
                continue
            dataset = self.dataset(item_id)
            if dataset is not None and dataset.role not in ("bed", "statistics"):
                firsts.append(dataset.frames[0].step)
        return min(firsts) if firsts else 0

    def first_time(self, case_item_id: str) -> float | None:
        """Timeline position of :meth:`first_output` for a case (None if it is 0)."""
        times = self.logged_times()
        if times is not None:
            return float(times[0]) if times.size and times[0] > 0 else None
        first = self.first_output(case_item_id)
        if not first:
            return None
        dt = self.print_interval()
        return first * dt if dt else float(first)

    # ------------------------------------------------------------- loading
    @staticmethod
    def arrays_for(item: SceneItem) -> tuple[str, ...]:
        arrays = set()
        # colours, contour lines, iso-surfaces, arrows
        for key in ("variable", "contour_by", "iso_by", "vectors_of", "streamlines_of", "lic_of"):
            variable = str(item.properties.get(key, "none"))
            if key == "vectors_of":
                variable = split_vectors(variable)[0]  # "velocity (white)": velocity
            if variable and variable != "none":
                arrays.add(variable.partition(".")[0])
        if item.kind in WATER_KINDS:
            # dry land is hidden: FNPF writes the depth, NHFLOW and SFLOW wetdry
            arrays.update(("eta", "depth", "wetdry"))
        if item.kind in ("iso_surface", "iso_volume") and is_water(item):
            # CFD's water: its velocity for the white water of a path traced film,
            # also when it is coloured by nothing - read with it, not cut a second time
            arrays.add("velocity")
        if item.kind == "slice":
            line = str(item.properties.get("iso_line_of", "none"))
            if line != "none":  # the line of an iso-surface on the slice
                arrays.add(line.partition(".")[0])
            if item.properties.get("water_only", False):
                arrays.add("phi")  # CFD: the water alone (phi >= 0)
            if arrays & set(cuts.PARTS):
                arrays.add("velocity")  # (its parts along the cut and across it)
        if item.kind == "bathymetry":
            arrays.add("depth")  # still water depth: the level for vertical exaggeration
        if int(item.properties.get("trail_outputs", 0) or 0) > 0:
            arrays.add("id")  # trails follow each particle by its id
        if item.properties.get("size_by") == "radius":
            arrays.update(("radius", "weight"))  # each particle its own size
        return tuple(sorted(arrays))

    def frame_key(self, item_id: str, time: float | None = None) -> FrameKey | None:
        dataset = self.dataset(item_id)
        index = self.frame_index(item_id, time)
        case = self.case(item_id)
        if dataset is None or index is None or case is None:
            return None
        item = self.scene.get(item_id)
        within = self.within(item_id) if item.kind == "slice" else None
        names = [*self.arrays_for(item), *([within[0]] if within else [])]
        if item.kind in WATER_KINDS and not {"wetdry", "depth"} & set(dataset.components):
            names.append("WL")  # (the water's depth says where it is dry, too)
        # the output's own arrays, and those the case's calculated fields are made of
        own, fields = needed(names, self.calculated(item_id), dataset.components)
        arrays = tuple(a for a in own if a in dataset.components)
        extra: tuple = ()
        if item.kind == "slice":
            cut = self.slice_cut(item)
            if cut is None:
                return None  # along a line that is not drawn yet
            extra = ("slice", *cut)
            if self._water_only(item, dataset):
                extra = (*extra, True)
            if within is not None:  # inside an iso-volume: (variable, from, to)
                extra = (*extra[:3], self._water_only(item, dataset), within)
        elif item.kind == "iso_surface":
            variable = str(item.properties.get("iso_by", "none"))
            if variable == "none":
                return None  # nothing chosen yet
            # its grid lines are made with it only when they are shown (a third of
            # the time of a large iso-surface, e.g. CFD's free surface)
            lines = str(item.properties.get("grid_lines", "off")) != "off"
            # CFD's free surface: the colours from the water below the interface band
            water = variable == "phi" and (
                str(item.properties.get("colours_from", "water side")) == "water side"
            )
            # a large volume searched only near the surface of the frame before
            near = str(item.properties.get("search", "near the surface")) == "near the surface"
            extra = (
                "iso",
                variable,
                float(item.properties.get("iso_value", 0.0)),
                lines,
                water,
                near,
            )
        elif item.kind == "iso_volume":
            variable = str(item.properties.get("iso_by", "none"))
            if variable == "none":
                return None
            props = item.properties
            extra = (
                "isovol",
                variable,
                float(props.get("iso_min", 0.0)),
                float(props.get("iso_max", 1.0)),
            )
        elif item.kind == "streamlines":
            props = item.properties
            vector = str(props.get("streamlines_of", "none"))
            if vector == "none":
                return None
            extra = (
                "stream",
                vector,
                AXES.get(str(props.get("seed_normal", "y")), 1),
                float(props.get("seed_position", 0.0)),
                int(props.get("seeds", 60)),
                str(props.get("lines_in", "volume")),
            )
        elif (
            item.kind == "dem"
            and str(item.properties.get("variable", "none")) == "displacement"
            and float(item.properties.get("displacement_from", 0.0) or 0.0) > 0.0
            and "id" in dataset.components
        ):
            # displacement since a later output than the first (made in _load_key)
            extra = ("moved", float(item.properties.get("displacement_from", 0.0)))
            arrays = tuple(sorted({*arrays, "id"}))
        elif (
            item.kind == "amr"
            and not item.properties.get("patches", True)
            and getattr(dataset, "role", "") == "amr"  # (another output has no levels)
        ):
            extra = ("levels", 0)  # the base grid alone, without the refined patches
        if extra and extra[0] == "iso":
            detail = self._iso_detail(dataset)
        else:
            detail = self._detail(dataset) if not extra else 1
        plane = self.mirror_plane(item_id)
        mirror = ("y", plane) if plane is not None else ()
        clip = self._solids_key(item_id, time) if item.properties.get("without_solids") else ()
        return FrameKey(
            self._case_key(item_id),
            dataset.key,
            index,
            tuple(sorted(arrays)),
            extra,
            detail,
            mirror,
            clip,
            tuple(fields),
            self._made_bed_level(item, dataset),
            self.widening(item_id, time) or (),
        )

    @staticmethod
    def slice_cut(item: SceneItem) -> tuple | None:
        """What a slice cuts: (the axis' number, the position on it), or for one at an angle
        or along a line (its :mod:`cut <lagoonviz.core.data.cuts>`, 0); None: no line."""
        props = item.properties
        normal, position = str(props.get("normal", "y")), float(props.get("position", 0.0))
        if normal == AT_AN_ANGLE:
            point = [float(props.get(f"through_{a}", 0.0)) for a in "xyz"]
            turned = float(props.get("direction", 0.0)), float(props.get("lean", 0.0))
            return cuts.plane(point, *turned, position), 0.0
        if normal == ALONG_A_LINE:
            try:
                return cuts.line(cuts.read_line(str(props.get("line", "")))), 0.0
            except ValueError:
                return None
        return AXES.get(normal, 1), position

    def calculated(self, item_id: str) -> list:
        """The calculated fields of an item's case (its *Calculated fields*,
        :mod:`lagoonviz.core.calculator`)."""
        case_item = self.case_item(item_id)
        text = str(case_item.properties.get("calculated", "") or "") if case_item else ""
        if not text.strip():
            return []
        cache = self.__dict__.setdefault("_calculated", {})
        found = cache.get(text)
        if found is None:
            found = cache[text] = parse_quietly(text)
        return found

    def _made_bed_level(self, item: SceneItem, dataset) -> float | None:
        """For a bed item whose output has no depth or elevation of its own (SFLOW's
        bed, CFD's bed from the volume, DIVEMesh's): the still water level its depth
        is made with; None for the others."""
        if item.kind != "bathymetry" or not BED_ARRAYS - set(dataset.components):
            return None
        return self.bed_water_level(item.id)

    def bed_water_level(self, item_id: str) -> float:
        """The still water level a bed's depth is measured from: the run's (z - eta,
        z + depth of its outputs), else ctrl.txt's (F 60) - a CFD run's outputs have
        neither eta nor depth."""
        case = self.case(item_id)
        known = case is not None and any(
            d.role in ("free_surface", "amr", "bed") and {"eta", "depth"} & set(d.components)
            for d in case.datasets.values()
        )
        if known:
            return self.case_water_level(item_id)
        try:
            setup = self.case_setup(item_id)
        except (OSError, ValueError, KeyError):
            setup = None
        if setup is not None and setup.water_level is not None:
            return float(setup.water_level)
        return self.case_water_level(item_id)

    def _constants(self, key: FrameKey) -> dict:
        """The constants of a frame key's case for its calculated fields (ctrl.txt's)."""
        from lagoonviz.core.calculator import constants_of

        cache = self.__dict__.setdefault("_case_constants", {})
        if key.case not in cache:
            case = self._cases.get(key.case) or self.open(key.case)
            cache[key.case] = constants_of(case.path)
        return cache[key.case]

    def _solids_key(self, item_id: str, time: float | None = None) -> tuple:
        """The solids an item's volume is cut by (its "Without solids"): DIVEMesh's
        and NHFLOW's direct forcing solids of its case, and its floating bodies at
        the time (each body item of the case, shown or not)."""
        case = self.case(item_id)
        if case is None:
            return ()
        found = [(d.key, 0) for d in case.datasets.values() if d.role in SOLID_ROLES]
        mine = self.case_item(item_id)
        for other in self.data_items():
            body = self.scene.get(other)
            if body.kind != "body" or self.case_item(other) is not mine:
                continue
            dataset = self.dataset(other)
            index = self.frame_index(other, time)
            if dataset is not None and index is not None:
                found.append((dataset.key, int(index)))
        return tuple(sorted(set(found)))

    def _solids(self, key: FrameKey):
        """The solids of a frame key's clip (:class:`~lagoonviz.core.data.solidclip.Solids`),
        kept for the last few."""
        from lagoonviz.core.data.solidclip import Solids

        cache = self.__dict__.setdefault("_solids_cache", {})
        found = cache.get((key.case, key.clip))
        if found is not None:
            return found
        case = self._cases.get(key.case) or self.open(key.case)
        parts = []
        for name, index in key.clip:
            dataset = case.datasets.get(name)
            if dataset is None:
                continue
            try:
                if hasattr(dataset, "triangles") and dataset.role == "solid":
                    points, triangles = dataset.triangles()  # (its faces in the bed too)
                else:
                    mesh = dataset.read(index, [])
                    points, triangles = mesh.points, mesh.triangles
            except (OSError, ValueError, KeyError, IndexError) as error:
                log.warning("solids of %s not read: %s", name, error)
                continue
            points = np.asarray(points, np.float64)
            parts.append(points[np.asarray(triangles, np.int64)])
        found = Solids(np.concatenate(parts) if parts else np.zeros((0, 3, 3)))
        if len(cache) > 8:
            cache.clear()
        cache[(key.case, key.clip)] = found
        return found

    def _film_band(self, key: FrameKey) -> float | None:
        """For CFD's free surface without the solids (an iso-surface of the level set
        phi at 0, of VOF at 0.5): how thin a sheet on a solid's top is the level set
        in the solid (:func:`~lagoonviz.core.data.solidclip.without_films`), the
        interface band (F 45) at the frame's smallest cells. None: another surface."""
        extra = key.extra
        if not extra or extra[0] != "iso" or len(extra) < 3:
            return None
        if (extra[1], float(extra[2])) not in (("phi", 0.0), ("VOF", 0.5)):
            return None
        case = self._cases.get(key.case) or self.open(key.case)
        dataset = case.datasets.get(key.dataset)
        if dataset is None:
            return None
        height = dataset.smallest_cell_height(key.index)
        if not height:
            return None
        from lagoonviz.core.data.reef3d import _interface_cells

        return _interface_cells(dataset.folder) * height

    def widening(self, item_id: str, time: float | None = None) -> tuple[float, ...] | None:
        """How an item of a 2D case is stretched across y (its case's *2D width*) at
        a time (default the scene's): (its y range, the wider one[, the x range left
        out]), or None. Not the case's own geometry (solids,
        geo.dat, porous structures, rocks), which has its own extent."""
        case_item = self.case_item(item_id)
        if case_item is None:
            return None
        dataset = self.dataset(item_id)
        if dataset is None or getattr(dataset, "role", "") in UNWIDENED_ROLES:
            return None
        return self.case_widening(case_item.id, time)

    def case_widening(self, case_id: str, time: float | None = None) -> tuple[float, ...] | None:
        """A 2D case's y range and the one it is shown across (*2D width*: as wide as
        the 3D cases open beside it, as a coupled FNPF-CFD run's CFD; or a range
        given), and with *Not under 3D cases* the x range left out (where the 3D
        cases are: the FNPF of a coupled run under its CFD); None: not 2D, own width,
        nothing wider."""
        if case_id not in self.scene:
            return None
        props = self.scene.get(case_id).properties
        mode = str(props.get("width_2d", WIDTH_2D[0]))
        if mode == WIDTH_2D[1] or not self.two_d_case(case_id):
            return None
        own = self._y_span(case_id)
        if own is None:
            return None
        if mode == WIDTH_2D[2]:
            target = (float(props.get("width_2d_from", 0.0)), float(props.get("width_2d_to", 0.0)))
        else:
            others = [
                other.id
                for other in self.scene
                if other.kind == "case" and other.id != case_id and not self.two_d_case(other.id)
            ]
            spans = [span for span in (self._y_span(o) for o in others) if span is not None]
            if not spans:
                return None
            target = (min(a for a, _ in spans), max(b for _, b in spans))
        if target[1] - target[0] <= own[1] - own[0]:
            return None
        found = (float(own[0]), float(own[1]), float(target[0]), float(target[1]))
        if mode == WIDTH_2D[0] and props.get("width_2d_gap", True):
            # where the 3D cases are, while they show something (a coupled run's CFD
            # starts later than its FNPF)
            time = self.scene.time if time is None else time
            showing = [o for o in others if self._shows_at(o, time)]
            lengths = [x for x in (self._x_span(o) for o in showing) if x is not None]
            if lengths:
                found += (min(a for a, _ in lengths), max(b for _, b in lengths))
        return found

    def _shows_at(self, case_id: str, time: float) -> bool:
        """Whether a case's run has output at a time on the session's clock (its
        first output at or before it; True when its times are not known)."""
        case = self.case(case_id)
        if case is None:
            return False
        run = [
            d for d in case.main_datasets().values() if d.role not in CASE_ROLES and d.role != "bed"
        ]
        if not run:
            return True
        for dataset in run:
            # (a run on a shifted clock shows its first output before it starts)
            if dataset.time_offset or self._index_at(dataset, time) is not None:
                return True
        return False

    def _x_span(self, case_id: str) -> tuple[float, float] | None:
        """A case's x range: control.txt's B 10, else its results'."""
        case = self._cases.get(self._case_key(case_id)) if case_id in self.scene else None
        if case is None:
            return None
        from lagoonviz.core.data.divemesh import read_commands

        control = Path(case.path) / "control.txt"
        domain = read_commands(control)[0] if control.is_file() else None
        if domain is not None and domain[1] > domain[0]:
            x = origin.of(case.path).x
            return float(domain[0]) - x, float(domain[1]) - x
        return _results_span(case, 0)

    def two_d_case(self, case_id: str) -> bool:
        """Whether a case is 2D (one cell across y: control.txt's B 2 ... 1 ...; without
        it, results a strip far narrower than long)."""
        found = self._two_d.get(case_id)
        if found is not None:
            return found
        found = False
        try:
            setup = self.case_setup(case_id)
        except (OSError, ValueError, KeyError):
            setup = None
        if setup is not None and setup.cells is not None:
            found = bool(setup.two_d)
        else:
            case = self._cases.get(self._case_key(case_id)) if case_id in self.scene else None
            if case is not None:
                x, y = _results_span(case, 0), _results_span(case, 1)
                found = bool(x and y and (y[1] - y[0]) < 0.02 * (x[1] - x[0]))
        self._two_d[case_id] = found
        return found

    def in_case_frame(self, item_id: str, mesh: SurfaceMesh) -> SurfaceMesh:
        """A frame read straight from the dataset placed as the item shows it: a 2D
        case widened (*2D width*), with its mirror image (*Mirror in y*)."""
        widen = self.widening(item_id)
        if widen is not None:
            from lagoonviz.core.data.mesh import widened_y, without_x_range

            mesh = widened_y(mesh, *widen[:4])
            if len(widen) > 4:
                mesh = without_x_range(mesh, *widen[4:6])
        plane = self.mirror_plane(item_id)
        if plane is not None:
            from lagoonviz.core.data.mesh import mirrored_y

            mesh = mirrored_y(mesh, plane)
        return mesh

    def mirror_plane(self, item_id: str) -> float | None:
        """The plane y = value its case is mirrored about (the case's *Mirror in y*:
        its domain's lower or upper side; control.txt's B 10 when the results lie in
        it, else the results' box), or None."""
        case_item = self.case_item(item_id)
        if case_item is None:
            return None
        side = str(case_item.properties.get("mirror_y", "off"))
        if side not in ("lower side", "upper side"):
            return None
        span = self._y_span(case_item.id)
        if span is None:
            return None
        return float(span[0] if side == "lower side" else span[1])

    def _y_span(self, case_id: str) -> tuple[float, float] | None:
        """The domain's y range of a case, kept once found."""
        found = self._y_spans.get(case_id)
        if found is not None:
            return found
        case = self._cases.get(self._case_key(case_id)) if case_id in self.scene else None
        if case is None:
            return None
        from lagoonviz.core.data.divemesh import read_commands

        control = Path(case.path) / "control.txt"
        domain = read_commands(control)[0] if control.is_file() else None
        results = _results_y_span(case)
        span = results
        if domain is not None and domain[3] > domain[2]:
            y = origin.of(case.path).y
            planned = (float(domain[2]) - y, float(domain[3]) - y)
            near = 0.05 * (planned[1] - planned[0])
            # B 10's sides, when the results are of this domain (not another case's
            # control.txt in a shared folder): the wall may lie half a cell beyond the
            # results' last points
            if results is None or (
                abs(results[0] - planned[0]) <= near and abs(results[1] - planned[1]) <= near
            ):
                span = planned
        if span is not None:
            self._y_spans[case_id] = span
        return span

    def _detail(self, dataset) -> int:
        """Every how many grid lines a surface is read: coarser only while the time
        moves in the streaming memory mode, and only surfaces that change with time
        (a bed stays as it is)."""
        if not self.moving or len(dataset) < 2:
            return 1
        from lagoonviz.core import memory

        points = memory.current().detail_points
        return dataset.detail_stride(points) if points else 1

    def within(self, item_id: str) -> tuple[str, float, float] | None:
        """The range a slice is shown in (its "Within": an iso-volume of its case):
        (variable, from, to), or None (everywhere; the iso-volume gone or empty)."""
        item = self.scene.get(item_id)
        other = str(item.properties.get("within", "") or "")
        if not other or other not in self.scene:
            return None
        volume = self.scene.get(other)
        variable = str(volume.properties.get("iso_by", "none"))
        if volume.kind != "iso_volume" or variable == "none":
            return None
        if self.case_item(other) is not self.case_item(item_id):
            return None
        low = float(volume.properties.get("iso_min", 0.0))
        high = float(volume.properties.get("iso_max", 1.0))
        return (variable, min(low, high), max(low, high))

    @staticmethod
    def is_free_cut(item: SceneItem) -> bool:
        """A slice at an angle or along a line: it has the velocity along it and across."""
        return item.kind == "slice" and item.properties.get("normal") in FREE_CUTS

    def slices_within(self, item_id: str) -> list[str]:
        """The slices shown within an iso-volume (they follow its changes)."""
        return [
            i.id
            for i in self.scene
            if i.kind == "slice" and str(i.properties.get("within", "") or "") == item_id
        ]

    @staticmethod
    def _water_only(item, dataset) -> bool:
        """A slice shown only in the water: its "water_only" setting, and a level set
        (phi, CFD) to tell the water by."""
        return bool(item.properties.get("water_only", False)) and "phi" in dataset.components

    def _iso_detail(self, dataset) -> int:
        """An iso-surface of a large volume (a LAGOON store's: CFD's free surface)
        while the time moves: cut from every so many grid lines across (all levels),
        about :data:`ISO_PREVIEW_POINTS` points of the volume; at full detail once the
        time stands still (:attr:`coarse` tells the timeline to show it again)."""
        if not self.moving or len(dataset) < 2 or not getattr(dataset, "coarse_iso", False):
            return 1
        points = dataset.points_per_frame() or 0
        stride = max(1, round(math.sqrt(points / ISO_PREVIEW_POINTS)))
        if stride > 1:
            self.coarse = True
        return stride

    def _case_key(self, item_id: str) -> str:
        """The key of an item's case among the open cases: the path it was opened
        with, resolved (a LAGOON store opened on its own is that store, not the
        folder around it, which may hold other runs)."""
        case_item = self.case_item(item_id)
        assert case_item is not None
        raw = str(case_item.properties.get("path", ""))
        return self._resolved.get(raw) or case_key(raw)

    def cached(self, item_id: str, time: float | None = None) -> SurfaceMesh | None:
        key = self.frame_key(item_id, time)
        return self.cache.get(key) if key else None

    def load_key(self, key: FrameKey) -> SurfaceMesh:
        mesh = self.cache.get(key)
        if mesh is not None:
            return mesh
        try:
            mesh = self._load_key(key)
        except Exception as error:
            # noted, so that playing goes on past this frame instead of waiting for it
            self.failed[key] = str(error) or type(error).__name__
            raise
        self.failed.pop(key, None)
        return mesh

    def frame_failed(self, key: FrameKey | None) -> bool:
        """This frame could not be read (playing shows what it has without it)."""
        return key is not None and key in self.failed

    def _load_key(self, key: FrameKey) -> SurfaceMesh:
        # read as it is (not kept: what is made of it is), without the solids in it
        # (in the model's place, before a mirror image), then with its image
        plain = replace(key, mirror=(), clip=(), widen=(), bed_level=None)
        if key.widen and key.extra and key.extra[0] == "slice" and cuts.is_cut(key.extra[1]):
            at = cuts.stretched(key.extra[1], *key.widen[:4])
            plain = replace(plain, extra=("slice", at, *key.extra[2:]))
        elif key.widen and key.extra and key.extra[0] == "slice" and int(key.extra[1]) == 1:
            # a cut across y of a widened 2D case: where it lies in the case's own y
            low, high, to_low, to_high = key.widen
            at = low + (float(key.extra[2]) - to_low) * (high - low) / (to_high - to_low)
            at = min(max(at, low + 0.25 * (high - low)), high - 0.25 * (high - low))
            plain = replace(plain, extra=(*key.extra[:2], at, *key.extra[3:]))
        mesh = self.cache.get(plain) if plain != key else None
        if mesh is None:
            mesh = self._make_between(plain) if key.share else self._read_key(plain)
        if key.bed_level is not None:  # a bed's depth and elevation made
            mesh = _with_bed_arrays(mesh, key.bed_level)
        if key.widen:
            from lagoonviz.core.data.mesh import widened_y, without_x_range

            mesh = widened_y(mesh, *key.widen[:4])
            if len(key.widen) > 4:  # the 3D cases' part: theirs shows there
                mesh = without_x_range(mesh, *key.widen[4:6])
        if key.fields:  # the case's calculated fields the item shows
            mesh = replace(
                mesh, point_data=add_fields(mesh.point_data, list(key.fields), self._constants(key))
            )
        if key.extra and key.extra[0] == "slice" and len(key.extra) > 4:
            mesh = _within(mesh, *key.extra[4])  # inside an iso-volume's range
        if key.extra and key.extra[0] == "moved":
            mesh = self._moved_since(key, mesh)
        if key.clip:
            from lagoonviz.core.data.solidclip import without_films, without_solids

            mesh = without_solids(mesh, self._solids(key))
            band = self._film_band(key)
            if band:  # CFD's free surface: not the level set kept in a solid's cells
                mesh = without_films(mesh, self._solids(key), band)
        if key.mirror:
            from lagoonviz.core.data.mesh import mirrored_y

            mesh = mirrored_y(mesh, float(key.mirror[1]))
        self.cache.put(key, mesh)
        return mesh

    def _make_between(self, key: FrameKey) -> SurfaceMesh:
        """A frame between two outputs, from these and, where needed, the ones beside
        them (all kept: the next pictures are between the same)."""
        from lagoonviz.core.data.between import moved_between, water_between

        case = self._cases.get(key.case) or self.open(key.case)
        dataset = case.datasets[key.dataset]
        times = self._seconds(dataset)
        with self._between_lock:
            lock = self._between_locks.setdefault((key.case, key.dataset), threading.Lock())

        def output(n: int):
            k = key.index + n
            if not 0 <= k < len(times):
                return None
            if n not in (0, 1):  # beside the two: only where nothing is missing
                near = times[key.index if n < 0 else key.index + 1]
                if abs(times[k] - near) > GAP * self.usual_step(dataset):
                    return None
            return self.load_key(replace(key, index=k, share=0.0, fields=()))

        def others():
            made = []
            for n in (-1, 2):
                mesh = output(n)
                made.append(mesh and (mesh, float(times[key.index + n] - times[key.index])))
            return made

        if key.extra and self._cut_between(key, dataset):
            return self._cut_there(key, dataset, float(times[key.index + 1] - times[key.index]))
        with lock:  # (one thread reads them, the others find them read)
            a = output(0)
            try:
                b = output(1)
            except Exception:  # noqa: BLE001 (the next one cannot be read: this one stays)
                self._not_between(key, "an output of %s could not be read")
                return a
            step = float(times[key.index + 1] - times[key.index])
            steps, apart, guessed = self._between_steps.setdefault(
                (key.case, key.dataset), (set(), set(), set())
            )
            steps.add(key.index)
            try:
                if dataset.role in ("free_surface", "amr"):
                    made = water_between(
                        a, b, key.share, step, others, lambda: guessed.add(key.index)
                    )
                else:
                    made = moved_between(a, b, key.share, step, others)
            except Exception:  # noqa: BLE001 (the output before it is there to draw)
                self._not_between(key, "%s stays at its outputs")
                made = None
            if made is None:
                apart.add(key.index)
        return a if made is None else made

    @staticmethod
    def _cut_between(key: FrameKey, dataset: Dataset) -> bool:
        """Cut from the volume between the outputs: iso-surfaces, streamlines, and CFD's
        slices (the water in them moves; other slices keep their points)."""
        if dataset.role == "water_surface":  # (P 180: written as triangles)
            return key.extra[0] == "iso"
        if dataset.kind != "UnstructuredGrid":
            return False
        return key.extra[0] in CUT_ANEW or (
            key.extra[0] == "slice" and {"phi", "velocity"} <= set(dataset.components)
        )

    def _cut_there(self, key: FrameKey, dataset: Dataset, step: float) -> SurfaceMesh:
        """An item cut from its volume between two outputs; where that cannot be, as at the
        output before."""
        from lagoonviz.core.data.volume_between import explained

        steps, apart, guessed = self._between_steps.setdefault(
            (key.case, key.dataset), (set(), set(), set())
        )
        steps.add(key.index)
        try:
            mesh = self._read_key(key, step)
        except Exception:  # noqa: BLE001 (the output before it is there to draw)
            self._not_between(key, "%s stays at its outputs")
            mesh = None
        if mesh is None:
            apart.add(key.index)
            return self.load_key(replace(key, share=0.0, fields=()))
        if not explained(dataset, key.index):
            guessed.add(key.index)
        return mesh

    def start_between(self, step: float) -> None:
        """Draw between the outputs from now on, ``step`` seconds from picture to picture."""
        self.smooth, self.between = float(step), True
        self._between_steps.clear()

    def between_note(self) -> str:
        """What was not drawn well between the outputs since :meth:`start_between`, for a
        status line; empty when all was."""
        jumps, guessed = [], []
        for item_id in self.data_items():
            dataset, item = self.dataset(item_id), self.scene.get(item_id)
            if dataset is None or not self.shown(item_id):
                continue
            found = self._between_steps.get((self._case_key(item_id), dataset.key))
            if found is None:
                continue
            steps, apart, unsure = (len(part) for part in found)
            if 3 * apart > steps:
                jumps.append(item.name)
            elif 3 * unsure > steps:
                guessed.append(item.name)
        notes = []
        if jumps:
            notes.append(f"{', '.join(jumps)}: from output to output, as before")
        if guessed:
            notes.append(
                f"{', '.join(guessed)}: a guess between the outputs, too far apart for its waves"
            )
        return "; ".join(notes)

    def _read_key(self, key: FrameKey, step: float = 0.0) -> SurfaceMesh | None:
        """Read a frame (no cache). With ``step``, the seconds to the next output: cut from
        the volume at the key's share of the way there, None when that cannot be."""
        case = self._cases.get(key.case) or self.open(key.case)
        dataset = case.datasets[key.dataset]

        def cut(method: str, *args, apart: bool = True, **options) -> SurfaceMesh | None:
            if step:  # (here: its pictures share what is read of the two outputs)
                return dataset.read_between(key.index, key.share, step, method, *args, **options)
            mesh = None
            if apart:
                mesh = self._cut_apart(key, dataset, method, key.index, *args, **options)
            return mesh or getattr(dataset, method)(key.index, *args, **options)

        if key.extra and key.extra[0] == "slice":
            arrays = list(key.arrays)
            if cuts.is_cut(key.extra[1]):
                mesh = cut("read_cut", key.extra[1], arrays, apart=False)
            else:
                mesh = cut("read_slice", key.extra[1], key.extra[2], arrays, apart=False)
            if mesh and len(key.extra) > 3 and key.extra[3] and "phi" in mesh.point_data:
                # CFD: the water alone, cut at the level set's zero (phi >= 0)
                from lagoonviz.core.data.mesh import clip_surface

                mesh = clip_surface(mesh, mesh.point_data["phi"], 0.0, "above")
        elif key.extra and key.extra[0] == "iso":
            lines = bool(key.extra[3]) if len(key.extra) > 3 else True
            water = bool(key.extra[4]) if len(key.extra) > 4 else False
            near = bool(key.extra[5]) if len(key.extra) > 5 else False
            options = {"grid_lines": lines, "water_side": water, "near_surface": near}
            if any(f.name == key.extra[1] for f in key.fields):  # of a calculated field
                options["calculated"] = (list(key.fields), self._constants(key))
            if key.detail > 1:  # while the time moves (_iso_detail)
                options["stride"] = key.detail
            mesh = cut("read_iso", key.extra[1], key.extra[2], list(key.arrays), **options)
        elif key.extra and key.extra[0] == "isovol":
            _, variable, low, high = key.extra
            more = {}
            if any(f.name == variable for f in key.fields):  # of a calculated field
                more["calculated"] = (list(key.fields), self._constants(key))
            mesh = cut("read_iso_volume", variable, low, high, list(key.arrays), **more)
        elif key.extra and key.extra[0] == "stream":
            _, vector, axis, position, count, lines_in = key.extra
            mesh = cut(
                "read_streamlines", vector, axis, position, count, list(key.arrays), lines_in,
                apart=False,
            )  # fmt: skip
        elif key.extra and key.extra[0] == "levels":
            mesh = dataset.read(key.index, list(key.arrays), max_level=key.extra[1])
        elif key.detail > 1:
            mesh = dataset.read(key.index, list(key.arrays), detail=key.detail)
        else:
            mesh = dataset.read(key.index, list(key.arrays))
            if dataset.surface_like and len(dataset) > 2:
                # the samples over the run (for arrows and contour lines), in a thread
                # of their own: the frame is shown first (it waited for them: five
                # more outputs read before the first frame of a VTK surface)
                names = [n for n in key.arrays if dataset.components.get(n) in (1, 3)]
                self._sample_later(dataset, names)
        return mesh

    def _sample_later(self, dataset, names: list[str]) -> None:
        """Sample variables over the run (:meth:`_sampled_values`) in the background,
        those not sampled or being sampled already."""
        with self._samples_lock:
            wanted = [
                name
                for name in names
                if (dataset.folder, dataset.key, name) not in self._samples
                and (dataset.folder, dataset.key, name) not in self._sampling
            ]
        if not wanted:
            return

        def work() -> None:
            for name in wanted:
                try:
                    self._sampled_values(dataset, name)
                except Exception:  # noqa: BLE001 (asked for again when needed)
                    log.debug("no samples of %s", name, exc_info=True)

        threading.Thread(target=work, name="lagoon-range", daemon=True).start()

    @staticmethod
    def _cut_apart(key: FrameKey, dataset, method: str, *args, **options) -> SurfaceMesh | None:
        """An iso-surface of a large volume cut in a process of its own (the frames
        being read ahead are cut side by side, :mod:`~lagoonviz.core.data.cutters`);
        None: cut it here."""
        from lagoonviz.core.data import cutters

        return cutters.cut_apart(key.case, dataset, method, *args, **options)

    def load(self, item_id: str, time: float | None = None) -> SurfaceMesh | None:
        """Read (or fetch from the cache) the mesh an item shows at a time. Blocking."""
        key = self.frame_key(item_id, time)
        return self.load_key(key) if key else None

    # ------------------------------------------------------------- display
    def value_range(self, item_id: str, mesh: SurfaceMesh) -> tuple[float, float]:
        """Colour range: fixed from the item, or automatic: fitted to the frame shown
        (as *Fit range to this frame*, every frame), its "range_from" and
        "range_percent" applied."""
        item = self.scene.get(item_id)
        props = item.properties
        if not props.get("auto_range", True):
            return float(props.get("vmin", 0.0)), float(props.get("vmax", 1.0))
        low, high = self._frame_range(item_id, str(props.get("variable", "none")), mesh)
        return scaled_range(low, high, props)

    def _frame_range(self, item_id: str, variable: str, mesh: SurfaceMesh) -> tuple[float, float]:
        """The automatic range of a variable in one frame (found once per frame)."""
        mode = self.range_mode(item_id)
        kept = self._frame_ranges.get(item_id)
        if kept is not None and kept[0]() is mesh and kept[1:3] == (variable, mode):
            return kept[3]
        values = mesh.scalar(variable)
        found = self._about_zero(item_id, variable, auto_range(values, mode), values)
        try:
            ref = weakref.ref(mesh)
        except TypeError:  # pragma: no cover (meshes take weak references)
            return found
        self._frame_ranges[item_id] = (ref, variable, mode, found)
        return found

    def _about_zero(self, item_id: str, variable: str, found, values) -> tuple[float, float]:
        """The range of a difference of two runs: as far below zero as above, so that no
        difference has the colour map's middle also where one run is higher everywhere."""
        name = variable.partition(".")[0]
        if item_id not in self.scene or self.scene.get(item_id).kind != "difference":
            return found
        if name == "flooded":
            return -1.0, 1.0
        if not name.endswith("_diff"):
            return found
        fine = np.abs(values[np.isfinite(values)])
        if not fine.size:
            return -1e-3, 1e-3
        every = self.range_mode(item_id) != RANGE_FROM[0]
        most = float(fine.max() if every else np.percentile(fine, 99))
        most = most or float(fine.max())
        return (-most, most) if most > 0 else (-1e-3, 1e-3)

    def range_mode(self, item_id: str) -> str:
        """How an item's automatic range is found (RANGE_FROM)."""
        if item_id not in self.scene:
            return RANGE_FROM[0]
        props = self.scene.get(item_id).properties
        mode = str(props.get("range_from", RANGE_FROM[0]))
        from lagoonviz.core.colormaps import HINGED, split_hinge

        if mode == RANGE_FROM[0] and split_hinge(str(props.get("colormap", "")))[0] in HINGED:
            return PERCENTILES  # its halves meet at the water level: not symmetric
        return mode

    def _range_of(self, item_id: str, variable: str, mesh: SurfaceMesh) -> tuple[float, float]:
        """The automatic range of a variable of an item, found once and kept.

        Values all alike (a flat bed at the start of a scour run) set no range: it is
        found again in the next frame. Items cut from a volume (slices, iso-surfaces:
        too costly to sample over the run) widen their range to the values of each
        frame shown, so a bed that scours later does not run out of colours."""
        dataset = self.dataset(item_id)
        mode = self.range_mode(item_id)
        key = (item_id, dataset.key if dataset else "", variable, mode)
        kept = self._auto_ranges.get(key)
        if kept is None:
            values = [mesh.scalar(variable)]
            if dataset is not None and dataset.surface_like and len(dataset) > 2:
                values += self._sampled_values(dataset, variable)
            joined = np.concatenate([v.ravel() for v in values])
            found = self._about_zero(item_id, variable, auto_range(joined, mode), joined)
            if _spread(joined):
                self._auto_ranges[key] = found
            return found
        if dataset is not None and not dataset.surface_like:
            values = mesh.scalar(variable).ravel()
            if _spread(values):
                low, high = auto_range(values, mode)
                low, high = min(kept[0], low), max(kept[1], high)
                if mode == RANGE_FROM[0] and low < 0.0 < high:  # symmetric, as auto_range
                    low, high = -max(-low, high), max(-low, high)
                self._auto_ranges[key] = (low, high)
        return self._auto_ranges[key]

    def vector_arrows(
        self, item_id: str, mesh: SurfaceMesh, shown: DisplaySurface
    ) -> VectorArrows | None:
        """Arrows of an item's "vectors_of" variable at about "vector_count" points
        spread evenly over its surface as shown (over the area it covers: on a river
        in a wide domain they all go onto the water). The longest arrows (the variable's
        automatic range, kept from frame to frame) reach about the next arrow, times
        "vector_scale". Vertical parts are exaggerated like the surface; in 2D the
        arrows lie flat on top and show the horizontal part."""
        item = self.scene.get(item_id)
        props = item.properties
        name, colour = split_vectors(str(props.get("vectors_of", "none")))
        vectors = mesh.point_data.get(name) if name != "none" else None
        if vectors is None or vectors.ndim != 2 or vectors.shape[1] != 3:
            return None
        if vectors.shape[0] != shown.positions.shape[0] or shown.triangles.size == 0:
            return None
        triangles = shown.triangles
        shown_triangles = triangles[
            ~((triangles[:, 0] == triangles[:, 1]) & (triangles[:, 1] == triangles[:, 2]))
        ]
        used = np.unique(shown_triangles)  # not on hidden dry land
        count = int(props.get("vector_count", 1000))
        # spaced for the area shown (the water, not the whole domain's box)
        picked, spacing = spread_points(mesh.points, used, shown_triangles, count)
        if not picked.size:
            return None
        _, high = self._range_of(item_id, name, mesh)  # the speed of the longest arrows
        length = 0.9 * spacing * float(props.get("vector_scale", 1.0)) / max(high, 1e-12)
        direction = np.array(vectors[picked], dtype=np.float64)
        base = np.array(shown.positions[picked], dtype=np.float64)
        if self.scene.flat:
            direction[:, 2] = 0.0
            base[:, 2] = PLAN_MARKS - 0.5
        else:
            direction[:, 2] *= self.exaggeration(item_id)
            base[:, 2] += 2e-3 * float(max(np.ptp(shown.positions, axis=0).max(), 1e-9))
        segments = arrow_segments(base, direction, length)
        return VectorArrows(item_id, segments, shown.visible, colour)

    def wants_lic(self, item_id: str) -> bool:
        """Whether an item draws a flow texture (its "lic_of")."""
        item = self.scene.get(item_id) if item_id in self.scene else None
        return item is not None and str(item.properties.get("lic_of", "none")) != "none"

    def lic_texture(
        self, item_id: str, mesh: SurfaceMesh, shown: DisplaySurface, compute: bool = True
    ):
        """The flow of an item's "lic_of" variable as a texture of streaks laid over it
        (core.lic): a surface over the bed in the x-y plane (the horizontal flow), a
        slice in its plane (the flow in it, its vertical part exaggerated as shown).
        Flowing streaks move a sixteenth of a ripple a print interval; while the time
        moves (playing, the slider held) the texture is coarser (400 pixels). None
        without one (a vertical slice seen from the top in 2D: none), and with
        ``compute`` off when it is not made yet (the 3D view makes it in a thread)."""
        from lagoonviz.core import lic

        item = self.scene.get(item_id)
        props = item.properties
        name = str(props.get("lic_of", "none"))
        flow = mesh.point_data.get(name) if name != "none" else None
        if flow is None or np.ndim(flow) != 2 or np.shape(flow)[1] != 3:
            return None
        if np.shape(flow)[0] != shown.positions.shape[0] or not shown.triangles.size:
            return None
        axes = lic.plane_axes(item.kind, props.get("normal"))
        free = self.slice_cut(item)[0] if self.is_free_cut(item) and mesh.n_points else None
        if free is not None:
            axes = (0, 2)  # (as it is seen from its front, below)
        if axes is None or (free is not None and self.mirror_plane(item_id) is not None):
            return None
        flat = self.scene.flat
        if flat and 2 in axes:
            return None  # a vertical slice from the top: a line
        exaggeration = 1.0 if flat else self.exaggeration(item_id)
        phase = None
        if props.get("lic_flowing", True):
            period = 16.0 * (self.print_interval() or 1.0)
            phase = round(2.0 * math.pi * ((self.scene.time / period) % 1.0), 4)
        key = (
            item_id,
            id(mesh),
            name,
            float(props.get("lic_strength", 0.7)),
            int(props.get("lic_length", lic.LENGTH)),
            self._lic_size(props),
            phase,
            exaggeration,
            flat,
            shown.positions.shape,
            float(shown.positions[:, 2].sum()) if len(shown.positions) else 0.0,
        )
        cache = self._lic_cache
        found = cache.get(key)
        if found is not None:
            found.visible = shown.visible
            return found
        if not compute:
            return None
        vectors = np.array(flow, dtype=np.float64)
        vectors[:, 2] *= exaggeration
        positions = np.asarray(shown.positions, np.float64)
        extent = float(max(np.ptp(positions, axis=0).max(), 1e-9)) if len(positions) else 1.0
        places = positions
        if free is not None:
            plain = np.array(flow, dtype=np.float64)
            places, vectors = (
                np.stack([v[:, 0], 0.0 * v[:, 0], exaggeration * v[:, 1]], axis=1)
                for v in cuts.seen(free, mesh.points, plain)
            )
        made = lic.make(
            item_id,
            places,
            shown.triangles,
            vectors,
            axes,
            length=int(props.get("lic_length", lic.LENGTH)),
            strength=float(props.get("lic_strength", 0.7)),
            phase=phase,
            resolution=self._lic_size(props),
            visible=shown.visible,
        )
        if made is None:
            return None
        normal = 3 - axes[0] - axes[1]
        lift = np.zeros(3, np.float32)
        lift[normal] = (2e-3 if normal == 2 else 1e-3) * extent
        if free is not None:
            made.positions = np.asarray(shown.positions, np.float32)
            lift = 1e-3 * extent * np.asarray(shown.normals, np.float32)
        if normal == 2:  # over the surface (lifted as arrows are)
            made.positions = made.positions + lift
        else:  # a slice: on both sides of its plane, seen from either
            n = len(made.positions)
            made.positions = np.concatenate([made.positions + lift, made.positions - lift])
            made.triangles = np.concatenate([made.triangles, made.triangles + n]).astype(np.uint32)
            made.texcoords = np.concatenate([made.texcoords, made.texcoords])
        with self._lic_lock:
            cache[key] = made
            while len(cache) > 6:
                cache.pop(next(iter(cache)), None)
        return made

    def _lic_size(self, props: dict) -> int:
        size = int(props.get("lic_size", 600))
        return min(size, 400) if getattr(self, "moving", False) else size

    def patch_outlines(
        self, item_id: str, mesh: SurfaceMesh, shown: DisplaySurface
    ) -> Trails | None:
        """The borders of an AMR surface's refined patches, or a slice's grid lines (the
        edges of the cells it cuts), on the surface as shown, lifted like contour lines
        (a slice's: off its plane to both sides); None when the item draws none."""
        item = self.scene.get(item_id)
        if item.kind == "amr":
            colour = str(item.properties.get("outlines", "dark"))
        elif "grid_lines" in item.properties:  # slices, surfaces, volumes
            colour = str(item.properties.get("grid_lines", "off"))
        else:
            return None
        if colour == "off" or shown.positions.shape[0] != mesh.n_points:
            return None
        outlines = mesh.outlines
        if outlines is None and item.kind not in ("amr", "slice"):
            outlines = self._grid_lines(item_id, mesh)  # made when first asked for
        return self._lines_on(item_id, outlines, shown, colour)

    def side_line(self, item_id: str, mesh: SurfaceMesh, shown: DisplaySurface) -> Trails | None:
        """A free surface's or a bed's outline as a line (its "side_line" width): the
        edges of the surface as shown that belong to one triangle (its rim, and the
        borders of dry gaps). Drawn in the 2D views from the front, back or a side,
        and for a 2D strip (one cell across: two rows of points in y or in x) in the
        3D view as well, where it is a thin band seen from most angles; never from the
        top. None for other items, from the top or with width 0."""
        item = self.scene.get(item_id)
        if item.kind not in SIDE_LINE_COLOURS:
            return None
        width = float(item.properties.get("side_line", 0.0) or 0.0)
        if width <= 0.0 or self.scene.flat:
            return None
        triangles = np.asarray(shown.triangles, np.int64).reshape(-1, 3)
        if not len(triangles):
            return None
        if not self.scene.plan_view and not _strip(shown.positions):
            return None  # a 3D surface in the 3D view: it is seen as it is
        edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
        edges.sort(axis=1)
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        rim = unique[counts == 1]
        if not len(rim):
            return None
        segments = np.array(shown.positions[rim], np.float32)
        return Trails(
            item_id, segments, shown.visible, SIDE_LINE_COLOURS[item.kind], width=min(width, 20.0)
        )

    def volume_outline(
        self, item_id: str, mesh: SurfaceMesh, shown: DisplaySurface
    ) -> Trails | None:
        """A volume's outline (its "outline" setting): the twelve edges of the box of
        the volume as shown (with the vertical scale; in 2D its rectangle), a little
        outside it so its own faces do not hide them; None for other items or off."""
        item = self.scene.get(item_id)
        if item.kind != "volume" or str(item.properties.get("outline", "off")) == "off":
            return None
        positions = np.asarray(shown.positions, np.float64)
        finite = positions[np.isfinite(positions).all(axis=1)] if len(positions) else positions
        if not len(finite):
            return None
        return self._box_lines(item_id, finite.min(axis=0), finite.max(axis=0), shown.visible)

    def outline_alone(self, item_id: str) -> Trails | None:
        """A volume's outline while the volume itself is switched off (its outline
        set, its case shown): the box of its first output (read once, kept), with the
        vertical scale; None otherwise. Its frames are not read meanwhile."""
        item = self.scene.get(item_id)
        if item.kind != "volume" or item.visible or not self.drawn(item_id):
            return None
        if str(item.properties.get("outline", "off")) == "off":
            return None
        case_item = self.case_item(item_id)
        if case_item is not None and not case_item.visible:
            return None
        dataset = self.dataset(item_id)
        if dataset is None:
            return None
        boxes = self.__dict__.setdefault("_volume_boxes", {})
        key = (str(dataset.folder), dataset.key)
        box = boxes.get(key)
        if box is None:
            try:
                points = np.asarray(dataset.read(0, []).points, np.float64)
            except (OSError, ValueError, KeyError, IndexError) as error:
                log.warning("%s: no outline: %s", dataset.label, error)
                return None
            points = points[np.isfinite(points).all(axis=1)]
            if not len(points):
                return None
            box = boxes[key] = (points.min(axis=0), points.max(axis=0))
        low, high = np.array(box[0]), np.array(box[1])
        exaggeration = self.exaggeration(item_id)
        if exaggeration != 1.0:
            level = self.case_water_level(item_id)
            low[2], high[2] = (level + exaggeration * (z - level) for z in (low[2], high[2]))
        widen = self.widening(item_id)
        if widen is not None:  # a 2D case as wide as the 3D cases
            low[1], high[1] = (
                widen[2] + (y - widen[0]) * (widen[3] - widen[2]) / (widen[1] - widen[0])
                for y in (low[1], high[1])
            )
        plane = self.mirror_plane(item_id)
        if plane is not None:  # with the mirror image: the box of both
            images = (2.0 * plane - low[1], 2.0 * plane - high[1])
            low[1], high[1] = min(low[1], *images), max(high[1], *images)
        return self._box_lines(item_id, low, high, True)

    def _box_lines(self, item_id: str, low, high, visible: bool) -> Trails:
        """The twelve edges of a box (as shown), a little outside it, in the colour of
        the item's "outline"."""
        colour = str(self.scene.get(item_id).properties.get("outline", "off"))
        low, high = np.asarray(low, np.float64).copy(), np.asarray(high, np.float64).copy()
        margin = 1e-3 * float(max((high - low).max(), 1e-9))
        low, high = low - margin, high + margin
        if self.scene.flat:
            low[2] = high[2] = float(PLAN_LAYERS.get("volume", 0.5)) + 0.06
        corners = np.array(
            [[(low, high)[i][0], (low, high)[j][1], (low, high)[k][2]]
             for k in (0, 1) for j in (0, 1) for i in (0, 1)]
        )  # fmt: skip
        edges = np.array(
            [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7],
             [0, 4], [1, 5], [2, 6], [3, 7]]
        )  # fmt: skip
        return Trails(
            item_id,
            corners[edges].astype(np.float32),
            visible,
            "#ffffff" if colour == "white" else "#1e2833",
        )

    def amr_grid_lines(
        self, item_id: str, mesh: SurfaceMesh, shown: DisplaySurface
    ) -> Trails | None:
        """An AMR surface's grid lines: the edges of the cells shown, of every level
        (drawn beside its patch outlines, so both can be shown in their own colours);
        None for other items or when off."""
        item = self.scene.get(item_id)
        if item.kind != "amr":
            return None
        colour = str(item.properties.get("grid_lines", "off"))
        if colour == "off" or shown.positions.shape[0] != mesh.n_points:
            return None
        return self._lines_on(item_id, self._grid_lines(item_id, mesh), shown, colour)

    def _lines_on(
        self, item_id: str, edges: np.ndarray | None, shown: DisplaySurface, colour: str
    ) -> Trails | None:
        """Edges (node pairs) drawn on a surface as shown, lifted off it."""
        if edges is None or not len(edges):
            return None
        item = self.scene.get(item_id)
        edges = edges.astype(np.int64)
        facing = item.kind == "structure"  # edges of solids: their own points, drawn to the eye
        if item.kind != "slice" and not facing and shown.triangles.size:  # not over dry land
            used = np.zeros(shown.positions.shape[0], bool)
            used[shown.triangles.ravel()] = True
            if item.kind == "amr":
                used = _shown_places(shown.positions, shown.triangles)
            edges = edges[used[edges].all(axis=1)]
            if not len(edges):
                return None
        segments = np.array(shown.positions[edges], np.float32)
        color = "#ffffff" if colour == "white" else "#1e2833"
        if (item.kind == "slice" or facing) and not self.scene.flat:
            # on the slice, drawn a little towards the camera (lifted off it to both
            # sides by a share of its length they floated well clear of a long flume's
            # slice, two grids side by side)
            return Trails(item_id, segments, shown.visible, color, facing=True)
        span = np.ptp(shown.positions, axis=0)
        # just off the surface (the lines are its cells' edges): far enough not to
        # flicker into it, near enough not to float over it in a shallow case
        lift = 0.06 if self.scene.flat else 3e-4 * float(max(span.max(), 1e-9))
        if self.scene.flat or item.kind in ("slice", "amr"):
            segments[..., 2] += lift
        elif shown.normals is not None and len(shown.normals) == len(shown.positions):
            # off the surface along its normals (a volume's sides face sideways)
            offset = lift * np.asarray(shown.normals, np.float32)[edges]
            if item.kind == "iso_surface":
                # an iso-surface faces the rising field (CFD's free surface: phi rises
                # into the water, so down): on both of its sides, seen from anywhere
                segments = np.concatenate([segments + offset, segments - offset])
            else:
                segments += offset
        else:
            segments[..., 2] += lift
        return Trails(item_id, segments, shown.visible, color)

    def _grid_lines(self, item_id: str, mesh: SurfaceMesh) -> np.ndarray | None:
        """The grid lines of a surface or a volume's outside: the edges of its
        triangles without the cells' diagonals (mesh.grid_edges), made once for the
        triangles of a dataset (they are shared by its frames) and only when shown."""
        from lagoonviz.core.data.mesh import grid_edges

        triangles = mesh.triangles
        if not triangles.size:
            return None
        dataset = self.dataset(item_id)
        across = dataset is None or dataset.surface_like
        key = (id(triangles), triangles.shape[0], mesh.n_points, across)
        cache = self.__dict__.setdefault("_grid_line_cache", {})
        edges = cache.get(key)
        if edges is None:
            edges = grid_edges(triangles, mesh.points, across=across)
            if len(cache) > 8:
                cache.clear()
            cache[key] = edges
        return edges

    def contour_lines(
        self, item_id: str, mesh: SurfaceMesh, shown: DisplaySurface
    ) -> ContourLines | None:
        """Contour lines of an item's "contour_by" variable on its surface as shown
        (exaggerated, or flat in 2D), lifted a little so the surface does not hide
        them. Levels are round numbers over the variable's automatic range, kept from
        frame to frame. None when the item draws none."""
        item = self.scene.get(item_id)
        if shown.triangles.size == 0:
            return None
        parts, levels = [], []
        variable = str(item.properties.get("contour_by", "none"))
        values = self._scalar_on(mesh, variable, shown)
        if values is not None:
            levels = self.contour_values(item_id, variable, mesh)
            parts.append(contour_segments(shown.positions, shown.triangles, values, levels))
        if not parts:
            return None
        segments = np.concatenate(parts) if len(parts) > 1 else parts[0]
        slice_ = item.kind == "slice" and not self.scene.flat
        if segments.size and not slice_:
            span = np.ptp(shown.positions, axis=0)
            lift = 0.05 if self.scene.flat else 2e-3 * float(max(span.max(), 1e-9))
            segments[..., 2] += lift
        # a slice's lines lie on it and are drawn towards the camera (lifted in z,
        # they slid up a vertical slice)
        return ContourLines(item_id, segments, levels, shown.visible, facing=slice_)

    def iso_line(self, item_id: str, mesh: SurfaceMesh, shown: DisplaySurface) -> Trails | None:
        """A slice's "iso_line_of": the line where an iso-surface of that variable (at
        "iso_line_value") crosses the slice, in its own colour ("iso_line_colour"),
        lying on the slice (drawn towards the camera); None when it draws none."""
        item = self.scene.get(item_id)
        if item.kind != "slice" or shown.triangles.size == 0:
            return None
        variable = str(item.properties.get("iso_line_of", "none"))
        values = self._scalar_on(mesh, variable, shown)
        if values is None:
            return None
        at = float(item.properties.get("iso_line_value", 0.0))
        segments = contour_segments(shown.positions, shown.triangles, values, [at])
        if not len(segments):
            return None
        colour = ISO_LINE_COLOURS.get(str(item.properties.get("iso_line_colour", "white")))
        flat = self.scene.flat
        if flat:
            segments[..., 2] += 0.06
        return Trails(item_id, segments, shown.visible, colour or "#ffffff", facing=not flat)

    @staticmethod
    def _scalar_on(mesh: SurfaceMesh, variable: str, shown: DisplaySurface):
        """A variable's values at the points of a mesh as shown; None for none."""
        if variable == "none":
            return None
        try:
            values = mesh.scalar(variable)
        except KeyError:
            return None
        if values is None or values.shape[0] != shown.positions.shape[0]:
            return None
        return values

    def contour_values(self, item_id: str, variable: str, mesh: SurfaceMesh) -> list[float]:
        """The levels of an item's contour lines of a variable: about "contour_levels"
        round values over the variable's automatic range (kept from frame to frame)."""
        item = self.scene.get(item_id)
        low, high = self._range_of(item_id, variable, mesh)
        return contour_levels(low, high, int(item.properties.get("contour_levels", 10)))

    def colour_levels(self, item_id: str, mesh: SurfaceMesh) -> list[float]:
        """The levels an item's colour bar marks inside its colour range: with *Colour
        bands* the edges of the bands, else, with contour lines of the variable it is
        coloured by, those lines' levels; [] for none."""
        item = self.scene.get(item_id)
        props = item.properties
        variable = str(props.get("variable", "none"))
        if variable == "none" or variable.partition(".")[0] not in mesh.point_data:
            return []
        if not props.get("colour_bands", False) and props.get("contour_by", "none") != variable:
            return []
        try:
            levels = self.contour_values(item_id, variable, mesh)
            vmin, vmax = self.value_range(item_id, mesh)
        except KeyError:
            return []
        return [v for v in levels if vmin < v < vmax]

    def _sampled_values(self, dataset, variable: str, samples: int = 5) -> list[np.ndarray]:
        """A variable's values in a few frames spread over a run (surfaces: cheap),
        kept: each frame's values thinned to at most 200 000, with its lowest and
        highest. Usually made in a thread of their own once the first frame is read
        (_sample_later), not while the window waits; asked for meanwhile, they are
        waited for."""
        key = (dataset.folder, dataset.key, variable)
        while True:
            with self._samples_lock:
                found = self._samples.get(key)
                if found is not None:
                    return found
                busy = self._sampling.get(key)
                if busy is None:  # this thread samples; others wait for it
                    busy = self._sampling[key] = threading.Event()
                    break
            busy.wait()  # being sampled in another thread: its samples, not twice
        found = []
        try:
            array = variable.partition(".")[0]
            if array in dataset.components:
                picked = np.unique(np.linspace(0, len(dataset) - 1, samples).round().astype(int))
                for index in picked:
                    try:
                        values = dataset.sample_values(int(index), variable)
                    except (OSError, ValueError, KeyError):
                        continue
                    if values is None:
                        continue
                    values = np.asarray(values).ravel()
                    finite = values[np.isfinite(values)]
                    if not finite.size:
                        continue
                    step = finite.size // 200_000 + 1
                    found.append(np.concatenate([finite[::step], [finite.min(), finite.max()]]))
        finally:
            with self._samples_lock:
                if len(self._samples) > 64:
                    self._samples.clear()
                self._samples[key] = found
                del self._sampling[key]
            busy.set()
        return found

    def quick_to_read(self, item_id: str) -> bool:
        """Whether the frame an item shows is at hand or small, so that the window may wait
        for it; not a large grid, a cut through a volume, or a structure that is worked out
        from many shapes."""
        if item_id not in self.scene:
            return False
        key = self.frame_key(item_id)
        if key is None or self.cache.get(key) is not None:
            return True
        dataset = self.dataset(item_id)
        if dataset is None:
            return True
        if dataset.role == "porous":
            return False
        cut = dataset.role == "volume" or bool(key.extra)
        points = dataset.points_per_frame()
        if points is not None:
            return points <= (QUICK_CUT if cut else QUICK_POINTS)
        try:  # (VTK files: by their size)
            size = sum(p.stat().st_size for p in dataset.frames[key.index].pieces)
            return size <= (QUICK_BYTES // 2 if cut else QUICK_BYTES)
        except (OSError, AttributeError, IndexError):
            return True

    def automatic_range(self, item_id: str, read: bool = True) -> tuple[float, float] | None:
        """The automatic colour range of an item: that of its current frame (the one
        shown, or read now; ``read=False``: None while it is not read yet). None
        without data."""
        item = self.scene.get(item_id)
        variable = str(item.properties.get("variable", "none"))
        if variable == "none":
            return None
        mode = self.range_mode(item_id)
        kept = self._frame_ranges.get(item_id)
        key = self.frame_key(item_id)
        current = self.cache.get(key) if key is not None else None
        if current is not None and kept is not None and kept[1:3] == (variable, mode):
            if kept[0]() is current:
                return scaled_range(*kept[3], item.properties)
        if current is None and not read:
            return None
        mesh = current if current is not None else self.load(item_id)
        if mesh is None:
            return None
        try:
            found = self._frame_range(item_id, variable, mesh)
        except KeyError:
            return None
        return scaled_range(*found, item.properties)

    def forget_range(self, item_id: str) -> None:
        for key in [k for k in self._auto_ranges if k[0] == item_id]:
            del self._auto_ranges[key]
        self._frame_ranges.pop(item_id, None)

    def still_water_level(self, item_id: str, mesh: SurfaceMesh) -> float:
        """Reference height for vertical exaggeration: the still water level.

        A free surface gives it as ``z - eta``, a bed as ``z + depth`` (REEF3D writes
        the still water depth with the bed); otherwise the case's free surface is asked.
        """
        dataset = self.dataset(item_id)
        key = (dataset.folder, dataset.key) if dataset else (item_id,)
        if key in self._still_water:
            return self._still_water[key]
        level = _level_of(mesh)
        if level is None:
            item = self.scene.get(item_id)
            if item.kind not in WATER_KINDS and self._has_free_surface(item_id):
                return self._water_reference(item_id)[0]  # not cached: may not be known yet
            z = mesh.points[:, 2].astype(np.float64)
            z = z[np.isfinite(z)]
            if not len(z) or "eta" in mesh.point_data:
                # an output without water: another one says it, not this
                return self.case_water_level(item_id)
            level = float(np.median(z))
        self._still_water[key] = level
        return level

    def _has_free_surface(self, item_id: str) -> bool:
        case_item = self.case_item(item_id)
        return any(
            other.kind in WATER_KINDS and self.case_item(other.id) is case_item
            for other in self.scene
        )

    def placed(self, item_id: str, points: np.ndarray) -> np.ndarray:
        """Points of an object item where the view draws them: exaggerated about the
        case's water level, or flat on the item's layer in 2D."""
        item = self.scene.get(item_id)
        points = np.array(points, dtype=np.float32, copy=True)
        exaggeration = self.exaggeration(item_id)
        if exaggeration != 1.0 and len(points):
            level = self.case_water_level(item_id)
            points[:, 2] = level + exaggeration * (points[:, 2] - level)
        if self.scene.flat:
            points[:, 2] = PLAN_LAYERS.get(item.kind, 1.0)
        return points

    def particle_trails(self, item_id: str, mesh: SurfaceMesh | None = None) -> Trails | None:
        """Paths of an item's particles (DEM elements: their centres) over its
        "trail_outputs" outputs before the one shown, joined by their ``id``; None
        when the item draws none or the output has no ids."""
        item = self.scene.get(item_id)
        count = int(item.properties.get("trail_outputs", 0) or 0)
        key = self.drawn_key(item_id)
        if count <= 0 or key is None:
            return None
        mesh = mesh if mesh is not None else self.load_key(key)
        if mesh is None or "id" not in mesh.point_data:
            return None
        parts = []
        newer = self._centres(key, mesh)
        # (between two outputs: the one before is the first of them)
        last = key.index if key.share else key.index - 1
        for index in range(last, max(key.index - count, 0) - 1, -1):
            older_key = replace(key, index=index, detail=1, share=0.0)
            older = self._centres(older_key)
            if older is None:
                break
            _, a, b = np.intersect1d(older[0], newer[0], assume_unique=True, return_indices=True)
            if a.size:
                parts.append(np.stack([older[1][a], newer[1][b]], axis=1))
            newer = older
        case_item = self.case_item(item_id)
        visible = item.visible and (case_item is None or case_item.visible)
        if not parts:
            return Trails(item_id, np.zeros((0, 2, 3), np.float32), visible)
        segments = np.concatenate(parts).reshape(-1, 3)
        segments = self.placed(item_id, segments).reshape(-1, 2, 3)
        return Trails(item_id, segments, visible, self._plain_color(item))

    def _moved_since(self, key: FrameKey, mesh: SurfaceMesh) -> SurfaceMesh:
        """The mesh with "displacement" from the output at (or before) the time in
        ``key.extra`` (DEM elements, by the centre of each id's points)."""
        case = self._cases.get(key.case) or self.open(key.case)
        dataset = case.datasets[key.dataset]
        ref = dataset.index_at_time(float(key.extra[1]))
        ref = 0 if ref is None else int(ref)
        if key.index <= ref:  # before the time it is counted from: nothing has moved yet
            values = np.zeros(len(mesh.points), np.float32)
            return replace(mesh, point_data={**mesh.point_data, "displacement": values})
        ref_key = replace(key, index=ref, arrays=("id",), extra=(), mirror=(), clip=(), fields=())
        older = self._centres(ref_key)
        newer = self._centres(key, mesh)
        ids = mesh.point_data.get("id")
        if older is None or newer is None or ids is None or not len(newer[0]):
            return mesh
        moved = np.zeros(len(newer[0]), np.float64)
        _, a, b = np.intersect1d(older[0], newer[0], assume_unique=True, return_indices=True)
        moved[b] = np.linalg.norm(newer[1][b] - older[1][a], axis=1)
        where = np.searchsorted(newer[0], np.asarray(ids).astype(np.int64).ravel())
        values = moved[np.clip(where, 0, len(moved) - 1)].astype(np.float32)
        return replace(mesh, point_data={**mesh.point_data, "displacement": values})

    def _centres(self, key: FrameKey, mesh: SurfaceMesh | None = None):
        """(ids, centre of each id's points) of an output, kept for the next frames."""
        found = self._trail_centres.get(key)
        if found is not None:
            return found
        if mesh is None:
            try:
                mesh = self.load_key(key)
            except (OSError, ValueError, KeyError, IndexError):
                return None
        ids = mesh.point_data.get("id")
        if ids is None or not len(ids):
            found = (np.zeros(0, np.int64), np.zeros((0, 3), np.float64))
        else:
            unique, inverse = np.unique(np.asarray(ids).astype(np.int64), return_inverse=True)
            counts = np.bincount(inverse, minlength=len(unique)).astype(np.float64)
            points = np.asarray(mesh.points, np.float64)
            centres = (
                np.stack(
                    [
                        np.bincount(inverse, weights=points[:, c], minlength=len(unique))
                        for c in range(3)
                    ],
                    axis=1,
                )
                / counts[:, None]
            )
            found = (unique, centres)
        if len(self._trail_centres) > 2048:
            self._trail_centres.clear()
        self._trail_centres[key] = found
        return found

    def display(self, item_id: str, mesh: SurfaceMesh) -> DisplaySurface:
        """Turn a loaded mesh into arrays for a renderer, following the item's settings."""
        item = self.scene.get(item_id)
        props = item.properties
        positions = mesh.points
        normals = mesh.with_normals().normals
        exaggeration = self.exaggeration(item_id)
        if item.kind in WATER_KINDS:
            self.still_water_level(item_id, mesh)  # once per dataset; gauges use it
        if exaggeration != 1.0:
            if item.kind in (*WATER_KINDS, "bathymetry"):
                level = self.still_water_level(item_id, mesh)
            else:  # bodies, mooring lines, volumes, slices: about the case's water level
                level = self.case_water_level(item_id)
            positions = positions.copy()
            positions[:, 2] = level + exaggeration * (positions[:, 2] - level)
            normals = exaggerate_normals(normals, exaggeration)
        if self.scene.flat:
            # 2D: flat, stacked by kind so the free surface lies over the bed; the
            # normals stay those of the shapes, so the light falls as in the 3D view
            # (waves and the bed's relief shaded, the water's glint)
            positions = np.array(positions, dtype=np.float32, copy=True)
            positions[:, 2] = self._plan_layer(item_id)
        variable = str(props.get("variable", "none"))
        try:
            values = mesh.scalar(variable)
        except KeyError:
            values = None
        vmin, vmax = self.value_range(item_id, mesh) if values is not None else (0.0, 1.0)
        index = self.frame_index(item_id)
        case_item = self.case_item(item_id)
        triangles = mesh.triangles
        if item.kind in WATER_KINDS and props.get("hide_dry", True):
            triangles = self._wet_triangles(item_id, mesh)
        elif item.kind == "seastate" and props.get("hide_dry", True) and "wet" in mesh.point_data:
            from lagoonviz.core.data.seastate import wet_triangles

            triangles = wet_triangles(triangles, mesh.point_data["wet"])
        elif (
            item.kind == "statistics"
            and props.get("hide_dry", True)
            and ("ever_wet" in mesh.point_data)
        ):
            from lagoonviz.core.data.seastate import wet_triangles

            triangles = self._kept(
                item_id, mesh, wet_triangles(triangles, mesh.point_data["ever_wet"])
            )
        elif item.kind == "difference":
            # nothing where there is nothing to compare: it had the lowest value's colour
            if values is not None:
                there = np.isfinite(values)
            else:
                there = np.asarray(mesh.point_data.get("either_wet", np.ones(mesh.n_points))) > 0.5
            if not there.all():
                gone = ~there[triangles].all(axis=1)
                triangles = np.array(triangles)
                triangles[gone] = triangles[gone][:, :1]
                triangles = self._kept(item_id, mesh, triangles)
        elif item.kind == "bathymetry" and props.get("hide_wet", False):
            level = self.still_water_level(item_id, mesh)
            triangles = self._kept(item_id, mesh, _dry_triangles(mesh, level))
        elif item.kind == "volume" and not props.get("surface", True):
            # the outline alone: one degenerate triangle (nothing drawn, nor its lines)
            triangles = _NO_TRIANGLES
        bands: tuple[float, ...] = ()
        if values is not None and props.get("colour_bands", False):
            from lagoonviz.core.colormaps import band_edges

            bands = band_edges(self.colour_levels(item_id, mesh), vmin, vmax)
        point_kind = item.kind in POINT_KINDS
        if item.kind == "particles" and props.get("shape") == "spheres":
            # round balls in the model, not dots on the screen: a mesh like any
            # surface (lit, shadows), the spheres not stretched by the vertical scale
            from lagoonviz.core.data.spheres import sphere_mesh

            sizes = _point_sizes(mesh, props)
            radii = 0.5 * sizes if sizes is not None else float(props.get("sphere_radius", 0.005))
            positions, triangles, normals, values = sphere_mesh(positions, radii, values)
            point_kind = False
        ends = item.kind == "free_surface" and props.get("hide_dry", True)
        return DisplaySurface(
            item_id=item_id,
            positions=np.ascontiguousarray(positions, dtype=np.float32),
            triangles=triangles,
            normals=normals,
            values=values,
            vmin=vmin,
            vmax=vmax,
            colormap=self.shown_colormap(item_id, mesh, variable, vmin, vmax),
            opacity=float(props.get("opacity", 1.0)),
            visible=item.visible and (case_item is None or case_item.visible),
            variable=variable if values is not None else "none",
            frame=index if index is not None else 0,
            color=self._plain_color(item),
            solid=values is None and bool(props.get("solid_color", "")),
            default_colours=_default_colours(item),
            segments=mesh.segments,
            line_width=float(props.get("line_width", 3.0)),
            point_size=float(props.get("point_size", 4.0)) if point_kind else None,
            point_sizes=_point_sizes(mesh, props) if point_kind else None,
            material=str(props.get("material", "") or ""),
            shadow=bool(props.get("shadow", True)),
            bands=bands,
            water=is_water(item),
            level=self._drawn_level(item, mesh),
            stretched=1.0 if self.scene.flat else self.exaggeration(item_id),
            foam=str(props.get("foam", "medium")),
            pressed=item.kind == "free_surface" and self._solver_of(item_id) == "SFLOW",
            ship=_drawn_as(props),
            paint=self._paint(item, mesh) if values is None else None,
            rest=mesh.rest if values is None else None,
            whole=mesh.triangles if ends else None,
            wet=self._wet_points(mesh) if ends else None,
            stretch=exaggeration,
        )

    def _drawn_level(self, item: SceneItem, mesh: SurfaceMesh) -> float | None:
        """The still water level of a water item as drawn; None: not known. CFD's outputs do
        not say it, its ctrl.txt does (F 60)."""
        if item.kind in WATER_KINDS:
            return self.still_water_level(item.id, mesh)
        if not is_water(item):
            return None
        try:
            level = self.still_level(item.id)
        except (OSError, ValueError, KeyError):
            return None
        exaggeration = self.exaggeration(item.id)
        if level is None or exaggeration == 1.0:
            return level
        about = self.case_water_level(item.id)
        return about + exaggeration * (level - about)

    @staticmethod
    def _wet_points(mesh: SurfaceMesh) -> np.ndarray | None:
        """Which points of a free surface have water; None where all have."""
        from lagoonviz.core.shoreline import wet_points

        data = mesh.point_data
        wet = wet_points(data.get("wetdry"), data.get("depth", data.get("WL")), mesh.n_points)
        return None if wet is None or wet.all() else wet

    def _solver_of(self, item_id: str) -> str:
        dataset = self.dataset(item_id)
        return str(getattr(dataset, "solver", "") or "").upper()

    @staticmethod
    def _paint(item: SceneItem, mesh: SurfaceMesh) -> np.ndarray | None:
        """A body's own colours, while it is neither given a solid colour nor another
        material than bodies have by default."""
        props = item.properties
        own = item.kind == "body" and props.get("material", "steel") == "steel"
        if mesh.paint is None or not own or props.get("solid_color", ""):
            return None
        return mesh.paint if len(mesh.paint) == len(mesh.points) else None

    def rotors(self) -> list:
        """The rotors of CORAL's helicopters to draw with the bodies shown
        (:class:`~lagoonviz.core.coral.rotors.HeliRotor`): of each case whose bodies are
        shown as high as they are."""
        from lagoonviz.core.coral.rotors import heli_rotors

        found, seen = [], set()
        cache = self.__dict__.setdefault("_rotors", {})
        for item_id in self.data_items():
            if self.scene.get(item_id).kind != "body" or not self.shown(item_id):
                continue
            case = self.case(item_id)
            if case is None or case.path in seen or self.exaggeration(item_id) != 1.0:
                continue
            seen.add(case.path)
            file = case.path / "coral.txt"
            try:
                written = file.stat().st_mtime
            except OSError:  # no CORAL (or a case on another machine)
                continue
            known = cache.get(case.path)
            if known is None or known[0] != written or not known[1]:
                known = cache[case.path] = (written, heli_rotors(case.path))
            for rotor in known[1]:
                rotor.file.time_offset = case.time_offset
            found += known[1]
        return found

    def sea_waves(self):
        """The waves of the sea around the free surface shown, as its run's wave theory has
        them (:mod:`lagoonviz.core.data.sea_waves`); None: not known."""
        from lagoonviz.core.data.sea_waves import sea_waves

        cache = self.__dict__.setdefault("_sea_waves", {})
        for item_id in self.data_items():
            item = self.scene.get(item_id)
            cut = item.kind == "iso_surface" and is_water(item)  # CFD's
            if not (item.kind == "free_surface" or cut) or not self.shown(item_id):
                continue
            case = self.case(item_id)
            if case is None or case.time_offset or self.exaggeration(item_id) != 1.0:
                return None
            if case.path not in cache:
                cache[case.path] = sea_waves(case.path)
            return cache[case.path]
        return None

    def makes_waves(self) -> bool:
        """Whether waves come in at the low x of the run shown (its first free surface)."""
        from lagoonviz.core.data.sea_waves import makes_waves

        cache = self.__dict__.setdefault("_makes_waves", {})
        for item_id in self.data_items():
            item = self.scene.get(item_id)
            if not (item.kind == "free_surface" or is_water(item)) or not self.shown(item_id):
                continue
            case = self.case(item_id)
            if case is None:
                return False
            if case.path not in cache:
                cache[case.path] = makes_waves(case.path)
            return cache[case.path]
        return False

    def has_default_colours(self, item_id: str) -> bool:
        """Whether an item is coloured as its kind is by default (a free surface by eta)."""
        return _default_colours(self.scene.get(item_id))

    def _plan_layer(self, item_id: str) -> float:
        """The height of an item's flat layer in 2D: its kind's, and for an iso-line
        or iso-patch on a surface just over that surface (the free surface's over the
        water, the bed's over the bed)."""
        item = self.scene.get(item_id)
        if item.kind in ("iso_surface", "iso_volume"):
            dataset = self.dataset(item_id)
            if dataset is not None and dataset.kind != "UnstructuredGrid":
                kind = ROLES.get(dataset.role, "")
                return PLAN_LAYERS.get(kind, 1.0) + 0.1
        return PLAN_LAYERS.get(item.kind, 1.0)

    # ------------------------------------------------------------- time series
    def series_items(self) -> list[str]:
        return [item.id for item in self.scene if item.kind == "series"]

    def series_file(self, item_id: str) -> SeriesFile | None:
        case = self.case(item_id)
        if case is None or not case.series:
            return None
        source = str(self.scene.get(item_id).properties.get("source", ""))
        if source in case.series:
            return case.series[source]
        return None if source else next(iter(case.series.values()))

    def series(self, item_id: str) -> TimeSeries | None:
        found = self.series_file(item_id)
        if found is None:
            return None
        try:
            return found.read()
        except (OSError, ValueError):
            return None

    def traces(self, item_id: str) -> list[Trace]:
        """The lines an item plots (its columns of its file)."""
        table = self.series(item_id)
        if table is None:
            return []
        names = parse_columns(str(self.scene.get(item_id).properties.get("columns", "")), table)
        return [
            Trace(item_id, name, table.units.get(name, ""), table.time, table.columns[name])
            for name in names
        ]

    def measured_path(self, item_id: str) -> Path | None:
        """The measured file of a series item ("measured"; relative to its case folder)."""
        item = self.scene.get(item_id)
        text = str(item.properties.get("measured", "") or "").strip()
        if not text:
            return None
        path = Path(text).expanduser()
        if not path.is_absolute():
            folder = self.case_folder(item_id)
            path = (Path(folder) / path) if folder is not None else path
        return path

    def measured_table(self, item_id: str) -> tuple[np.ndarray, dict[str, np.ndarray]] | None:
        """The measured file of a series item (read again when it changes); None
        without one; ValueError when it cannot be read."""
        from lagoonviz.core.analysis import read_measurements
        from lagoonviz.core.data.series import has_places, read_series

        path = self.measured_path(item_id)
        if path is None:
            return None
        try:
            stamp = path.stat().st_mtime
        except OSError as error:
            raise ValueError(f"{path.name}: not found") from error
        cached = self._measured.get(path)
        if cached is None or cached[0] != stamp:
            if has_places(path):  # another run's gauges
                table = read_series(path)
                cached = (stamp, (table.time, table.columns))
            else:
                cached = (stamp, read_measurements(path))
            self._measured[path] = cached
        return cached[1]

    def measured_traces(self, item_id: str) -> list[Trace]:
        """The measured lines of a series item, each with the computed line it goes
        with ("measured", "measured_columns", "measured_shift"); none if unreadable."""
        from lagoonviz.core.analysis import match_columns

        try:
            table = self.measured_table(item_id)
        except ValueError:
            return []
        if table is None:
            return []
        time, columns = table
        props = self.scene.get(item_id).properties
        shift = float(props.get("measured_shift", 0.0) or 0.0)
        model = self.traces(item_id)
        units = {t.name: t.unit for t in model}
        pairs = match_columns(
            [t.name for t in model], list(columns), str(props.get("measured_columns", ""))
        )
        found = []
        for name, column in pairs:
            values = columns[column]
            unit = units.get(name, "")
            found.append(Trace(item_id, f"{name} measured", unit, time + shift, values, name))
        return found

    def comparisons(
        self, item_id: str, start: float | None = None, end: float | None = None
    ) -> dict[str, object]:
        """Each computed line against its measured one (lagoonviz.core.analysis.compare)
        between ``start`` and ``end``: {line name: Comparison}."""
        from lagoonviz.core.analysis import compare

        model = {t.name: t for t in self.traces(item_id)}
        found = {}
        for measured in self.measured_traces(item_id):
            computed = model.get(measured.measured_for)
            if computed is None:
                continue
            try:
                found[computed.name] = compare(
                    computed.time, computed.values, measured.time, measured.values, start, end
                )
            except ValueError:
                continue
        return found

    def gauge_marks(self, item_id: str, palette: list[str] | None = None) -> GaugeMarks | None:
        """Wave gauges of a series item for the 3D view (flat on top in 2D)."""
        return self._planned(self._gauge_marks(item_id, palette))

    def profile_marks(self, item_id: str, palette: list[str] | None = None) -> GaugeMarks | None:
        """Free surface line lines for the 3D view (flat on top in 2D)."""
        return self._planned(self._profile_marks(item_id, palette))

    def _planned(self, marks: GaugeMarks | None) -> GaugeMarks | None:
        if marks is None or not self.scene.flat:
            return marks
        staffs = np.array(marks.staffs, dtype=np.float32, copy=True)
        dots = np.array(marks.dots, dtype=np.float32, copy=True)
        staffs[..., 2] = PLAN_MARKS
        if dots.size:
            dots[:, 2] = np.where(np.isfinite(dots[:, 2]), PLAN_MARKS, np.nan)
        return GaugeMarks(marks.item_id, marks.names, staffs, dots, marks.colors, marks.visible)

    def _gauge_marks(self, item_id: str, palette: list[str] | None = None) -> GaugeMarks | None:
        """Positions of the gauges a series item plots, at the scene time (None if the
        file has no gauge positions)."""
        if item_id not in self.scene or self.scene.get(item_id).kind != "series":
            return None
        item = self.scene.get(item_id)
        table = self.series(item_id)
        if table is not None and not table.locations:
            return self._flow_marks(item_id, table.path, palette)
        if table is None:
            return None
        palette = list(palette or SERIES_PALETTES["light"])
        level, exaggeration = self._water_reference(item_id)
        time = self.scene.time if self.time_in_seconds() else None
        names, staffs, dots, colors = [], [], [], []
        for index, trace in enumerate(self.traces(item_id)):
            where, gauge = table.locations.get(trace.name), trace.name
            if where is None:  # "P1 speed": what else a gauge placed after the run has
                gauge = trace.name.partition(" ")[0]
                where = table.locations.get(gauge)
            if where is None:
                continue
            x, y = where[0], where[1]
            if len(where) > 2 and gauge not in table.columns:  # in the water: a dot there
                z = level + exaggeration * (where[2] - level)
                staffs.append(((x, y, z), (x, y, z)))
                dots.append((x, y, z))
                names.append(trace.name)
                colors.append(palette[index % len(palette)])
                continue
            if gauge not in table.columns:
                continue
            finite = table.columns[gauge]
            finite = finite[np.isfinite(finite)]
            amplitude = float(np.abs(finite).max()) if finite.size else 0.0
            # gauges give the elevation above still water; a few solvers write heights
            offset = level
            if finite.size and level and abs(float(np.median(finite)) - level) < 0.5 * abs(level):
                offset = 0.0
                amplitude = float(np.abs(finite - level).max())
            half = 2.0 * (amplitude if amplitude > 0 else 1.0) * exaggeration
            if not finite.size:
                half = 0.0  # (never in the water: no staff)
            staffs.append(((x, y, level - half), (x, y, level + half)))
            eta = table.value_at(gauge, time) if time is not None else float("nan")
            dots.append((x, y, level + exaggeration * (eta + offset - level)))
            names.append(trace.name)
            colors.append(palette[index % len(palette)])
        if not names:
            return None
        case_item = self.case_item(item_id)
        visible = bool(
            item.visible
            and item.properties.get("gauges_3d", True)
            and (case_item is None or case_item.visible)
        )
        return GaugeMarks(
            item_id,
            names,
            np.array(staffs, np.float32).reshape(-1, 2, 3),
            np.array(dots, np.float32).reshape(-1, 3),
            colors,
            visible,
        )

    def _flow_marks(self, item_id: str, path: Path, palette: list[str] | None):
        """The line a discharge was read through, with an arrow to its positive side, or
        the area of a water balance, at the still water level; None for another series."""
        from lagoonviz.core.data.series import PLACED_FOLDER
        from lagoonviz.core.discharge import drawn, line_of

        traces = self.traces(item_id)
        if path.parent.name != PLACED_FOLDER or not traces:
            return None
        try:
            stamp = path.stat().st_mtime
        except OSError:
            return None
        known = self._flow_lines.get(path)
        if known is None or known[0] != stamp:
            found = line_of(path)
            segments = None if found is None else drawn(*found)
            known = self._flow_lines[path] = (stamp, segments)
        if known[1] is None:
            return None
        level, _exaggeration = self._water_reference(item_id)
        flat = self.origin(item_id).points(known[1])
        staffs = np.full((len(flat), 2, 3), level, np.float32)
        staffs[..., :2] = flat
        item, case_item = self.scene.get(item_id), self.case_item(item_id)
        visible = bool(
            item.visible
            and item.properties.get("gauges_3d", True)
            and (case_item is None or case_item.visible)
        )
        color = list(palette or SERIES_PALETTES["light"])[0]
        return GaugeMarks(
            item_id,
            [traces[0].name],
            staffs,
            np.zeros((0, 3), np.float32),
            [color] * len(staffs),
            visible,
        )

    def shown_colormap(
        self, item_id: str, mesh: SurfaceMesh, variable: str, vmin: float, vmax: float
    ) -> str:
        """The item's colour map as drawn: a hinged one ("seabed") with its halves
        meeting at the still water level for heights (a bed's elevation, z), at 0 m
        for a depth (water the positive side) and at 0 for anything else (a bed's
        change: erosion blue, deposition sand)."""
        from lagoonviz.core.colormaps import HINGED, hinged, split_hinge

        name = str(self.scene.get(item_id).properties.get("colormap", "viridis"))
        if split_hinge(name)[0] not in HINGED or variable in ("", "none"):
            return name
        base = variable.partition(".")[0]
        if base in HEIGHT_VARIABLES:
            return hinged(name, self._hinge_level(item_id, mesh), vmin, vmax)
        return hinged(name, 0.0, vmin, vmax, water_above=base in DEPTH_VARIABLES)

    def _hinge_level(self, item_id: str, mesh: SurfaceMesh) -> float:
        """The still water level for a hinged colour map: the frame's own (z - eta,
        z + depth), else the run's, else ctrl.txt's (F 60) before a run."""
        if "eta" in mesh.point_data or "depth" in mesh.point_data:
            return self.still_water_level(item_id, mesh)
        try:
            setup = self.case_setup(item_id)
        except (OSError, ValueError, KeyError):
            setup = None
        if setup is not None:
            return self._setup_water_level(item_id, setup)
        return self.case_water_level(item_id)

    @staticmethod
    def _plain_color(item: SceneItem) -> str:
        props = item.properties
        default = kind_spec(item.kind).properties.get("colormap")
        return plain_color(
            item.kind,
            props.get("material"),
            props.get("colormap"),
            default.default if default is not None else None,
            str(props.get("solid_color", "") or ""),
        )

    def automatic_color(self, item_id: str) -> str:
        """The colour an item takes without a solid colour of its own (its material's
        or its kind's)."""
        item = self.scene.get(item_id)
        props = {**item.properties, "solid_color": ""}
        return self._plain_color(replace(item, properties=props))

    def _wet_triangles(self, item_id: str, mesh: SurfaceMesh) -> np.ndarray:
        """:func:`_wet_triangles`, reusing the last array while the shoreline stays put
        (the renderer then skips re-uploading the triangle list): at once when the
        depth is the very array of before (a store's still water depth, read once)."""
        depth = mesh.point_data.get("depth")
        if depth is None:
            depth = mesh.point_data.get("wetdry")
        previous = self._wet.get(item_id)
        if (
            depth is not None
            and previous is not None
            and previous[0] is mesh.triangles
            and len(previous) > 2
            and previous[2] is depth
        ):
            return previous[1]
        triangles = self._kept(item_id, mesh, _wet_triangles(mesh))
        if depth is not None and triangles is not mesh.triangles:
            self._wet[item_id] = (mesh.triangles, triangles, depth)
        return triangles

    def _kept(self, item_id: str, mesh: SurfaceMesh, triangles: np.ndarray) -> np.ndarray:
        """A filtered triangle list, or the last one if it has not changed."""
        if triangles is mesh.triangles:
            return triangles
        previous = self._wet.get(item_id)
        if (
            previous is not None
            and previous[0] is mesh.triangles
            and np.array_equal(previous[1], triangles)
        ):
            return previous[1]
        self._wet[item_id] = (mesh.triangles, triangles)
        return triangles

    def exaggeration(self, item_id: str) -> float:
        """The vertical exaggeration an item is drawn with: its case's, when the case
        has "Same for all items" on (the default), otherwise the item's own."""
        item = self.scene.get(item_id)
        case_item = self.case_item(item_id)
        if case_item is not None and case_item.properties.get("sync_exaggeration", True):
            return float(case_item.properties.get("exaggeration", 1.0))
        return float(item.properties.get("exaggeration", 1.0))

    def case_water_level(self, item_id: str) -> float:
        """The still water level of an item's case, from its free surface (z - eta) or
        its bed (z + depth); read from the first frame once if not known yet."""
        case = self.case(item_id)
        if case is None:
            return 0.0
        for role in ("free_surface", "amr", "bed"):
            dataset = case.by_role(role)
            if dataset is None:
                continue
            level = self._level_read(dataset)
            if level is not None:
                return level
        return 0.0

    def _level_read(self, dataset) -> float | None:
        """The still water level that a surface's first output with water says (kept)."""
        key = (dataset.folder, dataset.key)
        if key in self._still_water:
            return self._still_water[key]
        if not {"eta", "depth"} & set(dataset.components):
            return None
        arrays = [a for a in ("eta", "depth", "wetdry") if a in dataset.components]
        # (some runs start with outputs without water)
        n = len(dataset.frames)
        for index in dict.fromkeys((0, 1, n // 4, n // 2, (3 * n) // 4, n - 1)):
            if not 0 <= index < n:
                continue
            try:
                # (a large store block by block: the first with water tells)
                parts = getattr(dataset, "parts", None)
                meshes = parts(index, arrays) if parts else (dataset.read(index, arrays),)
                level = next((v for m in meshes if (v := _level_of(m)) is not None), None)
            except (OSError, ValueError):
                continue
            if level is not None:
                self._still_water[key] = level
                return level
        return None

    def _water_reference(self, item_id: str) -> tuple[float, float]:
        """Still water level and vertical exaggeration for gauges and profiles."""
        return self.case_water_level(item_id), self.exaggeration(item_id)

    # ------------------------------------------------------------- free surface lines
    def profile_items(self) -> list[str]:
        return [item.id for item in self.scene if item.kind == "profile"]

    def profile_set(self, item_id: str) -> ProfileSet | None:
        case = self.case(item_id)
        if case is None or not case.profiles:
            return None
        source = str(self.scene.get(item_id).properties.get("source", ""))
        if source in case.profiles:
            return case.profiles[source]
        return None if source else next(iter(case.profiles.values()))

    def profile(self, item_id: str, time: float | None = None) -> Profile | None:
        """The profile file shown at a time (the scene time in seconds by default)."""
        found = self.profile_set(item_id)
        if found is None or not found.paths:
            return None
        time = self.scene.time if time is None else time
        try:
            if hasattr(found, "file"):  # a section: what is chosen of it
                props = self.scene.get(item_id).properties
                shown = str(props["shows"]) or found.usual()
                made = found.at(float(time), shown)
                other = self._other_section(str(props.get("against", "")))[1]
                if other is not None and shown in other.values:  # at the same places
                    line, there = made.lines[1], other.line(other.index_at(float(time)), shown)
                    line.theory = np.interp(found.s, other.s, there.eta, np.nan, np.nan)
                return made
            return found.at(float(time))
        except (OSError, ValueError):
            return None

    def still_level(self, item_id: str, source=None) -> float | None:
        """The still water level elevations count from: F 60 of the case's ctrl.txt, unless
        its outputs (``source`` first) say another (z - eta); None: not known (a dam break
        without F 60)."""
        setup = self.case_setup(item_id)
        given = setup.ctrl.value("F 60") if setup is not None else None
        given = given if given is not None and given > -1e10 else None
        case = self.case(item_id)
        others = [case.by_role(r) for r in ("free_surface", "amr")] if case is not None else []
        for dataset in (source, *others):
            if dataset is None or "eta" not in dataset.components:
                continue
            level = self._level_read(dataset)
            if level is not None:
                near = given is not None and abs(given - level) < 0.02 * max(abs(level), 1.0)
                return given if near else level
        return given

    #: what REEF3D's free surface lines show
    ELEVATION = (r"$\eta$", "m")

    def profile_value(self, item_id: str) -> tuple[str, str]:
        """(name, unit) of what the lines of an item show."""
        found = self.profile_set(item_id)
        if not _is_section(found):
            return self.ELEVATION
        from lagoonviz.core.sampling import SHOWN

        shown = str(self.scene.get(item_id).properties.get("shows", "")) or found.usual()
        return SHOWN.get(shown, (shown, ""))

    def _other_section(self, chosen: str) -> tuple[str, object | None]:
        """(name, section) of another run ("case item/key"); ("", None): not there."""
        case_id, _, key = chosen.partition("/")
        if not key or case_id not in self.scene:
            return "", None
        case = self.case(case_id)
        found = case.profiles.get(key) if case is not None else None
        if found is None or not _is_section(found):
            return "", None
        return f"{self.scene.get(case_id).name}: {found.name}", found

    def compared_with(self, item_id: str) -> str:
        """What the dashed lines of a row are: "measured", or for a second run its case's
        name."""
        if item_id not in self.scene:
            return "measured"
        item = self.scene.get(item_id)
        if item.kind == "profile":
            return self._other_section(str(item.properties.get("against", "")))[0]
        if item.kind == "vertical":
            return self.other_vertical(str(item.properties.get("against", "")))[0]
        owner = self.placed_in(self.measured_path(item_id))
        return self.scene.get(owner).name if owner else "measured"

    def placed_in(self, path: Path | None) -> str:
        """The open case whose placed gauges a file is, "" for any other file."""
        if path is None or path.parent.name != "LAGOON_Gauges":
            return ""
        for item in self.scene:
            if item.kind == "case":
                folder = self.case_folder(item.id)
                if folder is not None and path.parent.parent == Path(folder):
                    return item.id
        return ""

    def profile_lines(self, item_id: str, time: float | None = None) -> list[ProfileLine]:
        """The lines an item shows, in the order of its ``lines`` property."""
        profile = self.profile(item_id, time)
        if profile is None:
            return []
        text = str(self.scene.get(item_id).properties.get("lines", ""))
        wanted = [int(t) for t in text.replace(";", ",").split(",") if t.strip().isdigit()]
        numbers = [n for n in wanted if n in profile.lines] or sorted(profile.lines)
        return [profile.lines[n] for n in numbers]

    def _profile_marks(self, item_id: str, palette: list[str] | None = None) -> GaugeMarks | None:
        """A shown profile as lines in 3D, at the still water level of the case's free
        surface (exaggerated like it), in the colours of its plot lines. The lines
        travel as segments in ``staffs``; ``dots`` stays empty."""
        if item_id not in self.scene:
            return None
        item = self.scene.get(item_id)
        if item.kind == "vertical":
            return self._vertical_marks(item_id, palette)
        lines = self.profile_lines(item_id)
        if not lines:
            return None
        section = hasattr(self.profile_set(item_id), "file")
        if section:  # on the water, whatever is shown of it
            found = self.profile_set(item_id)
            lines = [found.line(found.index_at(self.scene.time), "z")]
        palette = list(palette or SERIES_PALETTES["light"])
        level, exaggeration = self._water_reference(item_id)
        segments, colors, names = [], [], []
        for index, line in enumerate(lines):
            ok = np.isfinite(line.x) & np.isfinite(line.eta)
            x, eta = line.x[ok], line.eta[ok]
            if x.size < 2:
                continue
            # elevation above still water, or (some solvers) the surface height
            absolute = level and abs(float(np.median(eta)) - level) < 0.5 * abs(level)
            absolute = absolute or section
            z = level + exaggeration * ((eta - level) if absolute else eta)
            across = np.full_like(x, line.y)
            points = np.stack([x, across, z] if line.axis == "x" else [across, x, z], axis=1)
            if line.path is not None:
                points = np.column_stack([line.path[ok], z])
            joined = np.diff(np.flatnonzero(ok)) == 1  # (not across dry land)
            if not joined.any():
                continue
            segments.append(np.stack([points[:-1], points[1:]], axis=1)[joined])
            colors += [palette[index % len(palette)]] * int(joined.sum())
            names.append(f"line {line.number}")
        if not segments:
            return None
        case_item = self.case_item(item_id)
        visible = bool(
            item.visible
            and item.properties.get("profile_3d", True)
            and (case_item is None or case_item.visible)
        )
        return GaugeMarks(
            item_id,
            names,
            np.concatenate(segments).astype(np.float32),
            np.zeros((0, 3), np.float32),
            colors,
            visible,
        )

    # ------------------------------------------------------------- vertical profiles
    def line_items(self) -> list[str]:
        """What is drawn as lines in the 3D view (:meth:`profile_marks`)."""
        return self.profile_items() + self.vertical_items()

    def vertical_items(self) -> list[str]:
        return [item.id for item in self.scene if item.kind == "vertical"]

    def vertical_set(self, item_id: str):
        """The :class:`~lagoonviz.core.verticals.VerticalSet` an item shows; None: none."""
        case = self.case(item_id)
        if case is None or not case.verticals:
            return None
        source = str(self.scene.get(item_id).properties.get("source", ""))
        if source in case.verticals:
            return case.verticals[source]
        return None if source else next(iter(case.verticals.values()))

    def other_vertical(self, chosen: str) -> tuple[str, object | None]:
        """(name, profiles) of another run ("case item/key"); ("", None): not there."""
        case_id, _, key = chosen.partition("/")
        case = self.case(case_id) if key and case_id in self.scene else None
        found = case.verticals.get(key) if case is not None else None
        if found is None:
            return "", None
        return f"{self.scene.get(case_id).name}: {found.name}", found

    def vertical_curves(self, item_id: str, time: float | None = None) -> list:
        """What an item shows (:class:`~lagoonviz.core.verticals.Curve`), a curve for each
        place with water; ``time`` default the scene's."""
        from lagoonviz.core.verticals import HEIGHTS, MEAN

        found = self.vertical_set(item_id)
        if found is None:
            return []
        props = self.scene.get(item_id).properties
        shown = found.chosen(str(props.get("shows", "")))
        time = self.scene.time if time is None else time
        start, end = float(props.get("start", 0.0)), float(props.get("end", 0.0))
        window = (start, end) if end > start else (start, float(found.times[-1]))
        options = {
            "time": None if props.get("when") == MEAN else float(time),
            "window": window,
            "counted": str(props.get("counted", HEIGHTS[0])),
        }
        fit = float(props.get("fit_to", 0.3)) if props.get("log_law", False) else 0.0
        other = self.other_vertical(str(props.get("against", "")))[1]
        if other is not None and shown not in other.shows():
            other = None
        try:
            measured = self._measured_profiles(item_id)
        except ValueError:
            measured = []
        curves = []
        for place in range(len(found.points)):
            one = found.curve(place, shown, band=bool(props.get("band")), fit=fit, **options)
            if one is None:
                continue
            if other is not None and place < len(other.points):
                theirs = other.curve(place, shown, **options)
                one.other = None if theirs is None else (theirs.heights, theirs.values)
            if place < len(measured):
                one.measured = measured[place]
            curves.append(one)
        return curves

    def vertical_frame(self, item_id: str, curves: list) -> tuple[float, float, float, float]:
        """(lowest value, highest, lowest height, highest) of an item's plots: the same for its
        places, and steady while a run is played."""
        from lagoonviz.core.verticals import HEIGHTS, MEAN

        found = self.vertical_set(item_id)
        props = self.scene.get(item_id).properties
        shown = found.chosen(str(props.get("shows", "")))
        values, heights = [], []
        pairs = [(c.heights, c.values) for c in curves]
        pairs += [p for c in curves for p in (c.other, c.measured) if p is not None]
        for h, v in pairs:
            heights.append(h)
            values.append(v)
        values += [b for c in curves for b in (c.low, c.high) if b is not None]
        if props.get("when") != MEAN:
            values.append(np.array(found.extremes(shown)))
            counted = str(props.get("counted", HEIGHTS[0]))
            heights.append(np.array(found.range_of_heights(counted)))
        if shown in ("along", "across", "speed", "u", "v", "w"):
            values.append(np.zeros(1))
        out = []
        for every in (values, heights):
            every = np.concatenate([np.ravel(v) for v in every] or [np.array([0.0, 1.0])])
            every = every[np.isfinite(every)]
            low, high = (float(every.min()), float(every.max())) if len(every) else (0.0, 1.0)
            if high <= low:
                low, high = low - 0.5, high + 0.5
            out += [low, high]
        pad = 0.05 * (out[1] - out[0])
        return (out[0] - (pad if out[0] < 0 else 0), out[1] + pad, out[2], out[3])

    def _measured_profiles(self, item_id: str) -> list[tuple[np.ndarray, np.ndarray]]:
        """(heights, values) of each column of an item's measured file."""
        table = self.measured_table(item_id)
        return [] if table is None else [(table[0], v) for v in table[1].values()]

    def vertical_value(self, item_id: str) -> tuple[str, str]:
        """(name, unit) of what an item's profiles show."""
        from lagoonviz.core.verticals import called

        found = self.vertical_set(item_id)
        shown = str(self.scene.get(item_id).properties.get("shows", ""))
        return ("", "") if found is None else called(found.chosen(shown))

    def vertical_table(self, item_id: str) -> tuple[list[str], np.ndarray]:
        """(headings, rows) of what an item's profiles show now: a row per place and height."""
        props = self.scene.get(item_id).properties
        title, unit = self.vertical_value(item_id)
        name = f"{title} [{unit}]" if unit else title
        heads = ["place", "x [m]", "y [m]", "height above the bed [m]"]
        counted = str(props.get("counted", "z"))
        if counted != "above the bed":
            heads.append("z [m]" if counted == "z" else counted)
        heads.append(name)
        band = bool(props.get("band", False))
        heads += ["lowest", "highest"] if band else []
        shift, rows = self.origin(item_id).shift, []
        for curve in self.vertical_curves(item_id):
            n = len(curve.heights)
            x, y = np.asarray(curve.place) + shift
            columns = [np.full(n, v) for v in (curve.number, x, y)] + [curve.above]
            if counted != "above the bed":
                columns.append(curve.heights)
            columns.append(curve.values)
            columns += [curve.low, curve.high] if band else []
            rows.append(np.column_stack(columns))
        return heads, np.concatenate(rows) if rows else np.zeros((0, len(heads)))

    def _vertical_marks(self, item_id: str, palette: list[str] | None = None):
        """Vertical profiles at their places in 3D: a staff from the bed to the surface and the
        profile standing out from it, in the way of the flow."""
        found = self.vertical_set(item_id)
        if found is None:
            return None
        item, case_item = self.scene.get(item_id), self.case_item(item_id)
        props = item.properties
        shown = found.chosen(str(props.get("shows", "")))
        ways = found.ways() if "velocity" in found.values else None
        low, high = found.extremes(shown)
        most = max(abs(low), abs(high)) or 1.0
        depth = found.depth()
        spread = float(np.hypot(*np.ptp(found.points, axis=0)))
        level, exaggeration = self._water_reference(item_id)
        reach = max(0.5 * float(depth) * exaggeration, 0.06 * spread)
        reach *= float(props.get("size", 1.0)) / most
        palette = list(palette or SERIES_PALETTES["light"])
        segments, colors, names = [], [], []
        for curve in self.vertical_curves(item_id):
            fine = np.isfinite(curve.values)
            z = curve.above + curve.bed
            z = level + exaggeration * (z - level)
            way = ways[curve.number - 1] if ways is not None else np.array([1.0, 0.0])
            if shown == "across":
                way = np.array([-way[1], way[0]])
            elif shown in ("u", "v"):
                way = np.array([1.0, 0.0] if shown == "u" else [0.0, 1.0])
            foot = np.column_stack([np.tile(curve.place, (len(z), 1)), z])
            tip = foot.copy()
            tip[:, :2] += (curve.values * reach)[:, None] * way
            every = max(len(z) // 20, 1)  # (the teeth of the comb: twenty at most)
            teeth = np.flatnonzero(fine)[::every]
            joined = np.flatnonzero(fine[:-1] & fine[1:])
            made = [
                np.stack([foot[:1], foot[-1:]], axis=1),
                np.stack([tip[joined], tip[joined + 1]], axis=1),
                np.stack([foot[teeth], tip[teeth]], axis=1),
            ]
            made = np.concatenate(made)
            segments.append(made)
            colors += [palette[(curve.number - 1) % len(palette)]] * len(made)
            names.append(f"P{curve.number}")
        if not segments:
            return None
        visible = bool(
            item.visible
            and props.get("profile_3d", True)
            and (case_item is None or case_item.visible)
        )
        return GaugeMarks(
            item_id,
            names,
            np.concatenate(segments).astype(np.float32),
            np.zeros((0, 3), np.float32),
            colors,
            visible,
        )

    def series_end(self) -> float:
        """Last time of the shown time series (0 without any)."""
        ends = [
            float(table.time[-1])
            for item_id in self.series_items()
            if (table := self.series(item_id)) is not None and len(table)
        ]
        return max(ends, default=0.0)

    def iso_default(self, properties: dict) -> tuple[str, float] | None:
        """A first iso-surface for a volume: REEF3D's level set ``phi`` at 0 (the free
        surface of CFD runs), else the middle of the velocity (or the first variable).
        On a surface (free surface, bed) an iso-line: of the variable it is coloured
        by, at 0 when that changes sign (eta: the still water line), else its middle."""
        dataset = self.dataset_for("iso_surface", properties)
        if dataset is None:
            return None
        if dataset.role == "water_surface":
            return "phi", 0.0
        if dataset.kind != "UnstructuredGrid":
            found = self._surface_range(dataset)
            if found is None:
                return None
            variable, low, high = found
            middle = 0.0 if low < 0.0 < high else 0.5 * (low + high)
            return variable, float(f"{middle:.3g}")
        names = dataset.variables()
        if "phi" in names:
            return "phi", 0.0
        variable = "velocity" if "velocity" in names else (names[0] if names else None)
        if variable is None:
            return None
        mesh = dataset.read(0, [variable])  # the volume's outer surface: a fair sample
        low, high = auto_range(mesh.scalar(variable))
        middle = 0.5 * (low + high) if not (low < 0.0 < high) else 0.5 * high
        return variable, float(f"{middle:.3g}")

    def iso_volume_default(self, properties: dict) -> tuple[str, float, float] | None:
        """A first iso-volume: where REEF3D's level set phi >= 0 (the water of CFD
        runs), else the upper half of the velocity (or the first variable)."""
        dataset = self.dataset_for("iso_volume", properties)
        if dataset is None:
            return None
        if dataset.kind != "UnstructuredGrid":  # a surface: its upper part
            found = self._surface_range(dataset)
            if found is None:
                return None
            variable, low, high = found
            start = 0.0 if low < 0.0 < high else 0.5 * (low + high)
            return variable, float(f"{start:.3g}"), float(f"{high:.3g}")
        names = dataset.variables()
        variable = ("phi" if "phi" in names else "velocity" if "velocity" in names else None) or (
            names[0] if names else None
        )
        if variable is None:
            return None
        mesh = dataset.read(0, [variable])  # the volume's outer surface: a fair sample
        low, high = auto_range(mesh.scalar(variable))
        top = float(f"{high:.3g}") if high > 0 else high
        if variable == "phi":
            return variable, 0.0, max(top, 1.0)
        return variable, float(f"{0.5 * (low + high):.3g}"), top

    def _surface_range(self, dataset) -> tuple[str, float, float] | None:
        """A surface's first variable for iso-lines and its range in the first frame
        (its own default, eta on a free surface)."""
        names = dataset.variables()
        variable = dataset.default_variable()
        if variable not in names:
            variable = names[0] if names else None
        if variable is None or variable == "none":
            return None
        mesh = dataset.read(0, [variable])
        low, high = auto_range(mesh.scalar(variable))
        return variable, float(low), float(high)

    def domain_center(self, kind: str, properties: dict) -> tuple[float, float, float] | None:
        """Centre of the first frame of the dataset an item would show (to place slices)."""
        dataset = self.dataset_for(kind, properties)
        if dataset is None:
            return None
        low, high = dataset.bounds(0)
        return tuple(float(v) for v in (low + high) / 2)  # type: ignore[return-value]

    # ------------------------------------------------------------- probe
    def probe_point(
        self,
        item_id: str,
        triangle: int,
        weights: tuple[float, ...],
        mesh: SurfaceMesh | None = None,
    ) -> ProbePoint | None:
        """Where a click hit an item: ``triangle`` is the index among the triangles
        drawn (dry land left out), ``weights`` the barycentric weights in it. ``mesh``
        the mesh drawn (default: the current frame from the cache)."""
        if mesh is None:
            key = self.frame_key(item_id)
            mesh = self.cache.get(key) if key else None
        if mesh is None or item_id not in self.scene:
            return None
        drawn = self._drawn_triangles(item_id, mesh)
        if drawn is None or not 0 <= int(triangle) < len(drawn):
            return None
        nodes = np.asarray(drawn[int(triangle)], dtype=np.int64)
        w = np.asarray(weights, dtype=np.float64)[: len(nodes)]
        w = w / w.sum() if w.size == len(nodes) and w.sum() > 0 else np.full(len(nodes), 1 / 3)
        point = (mesh.points[nodes].astype(np.float64) * w[:, None]).sum(axis=0)
        return ProbePoint(
            item_id,
            tuple(int(n) for n in nodes),
            tuple(float(v) for v in w),
            tuple(float(v) for v in point),  # type: ignore[arg-type]
            mesh.n_points,
        )

    def _drawn_triangles(self, item_id: str, mesh: SurfaceMesh) -> np.ndarray | None:
        """The triangles as the 3D view draws them (picks count among these)."""
        if mesh.n_triangles == 0:
            return None
        return self.display(item_id, mesh).triangles

    def probe_key(self, item_id: str, time: float | None = None) -> FrameKey | None:
        """The frame an probe reads: the one drawn, with every array, at full
        detail."""
        key = self.frame_key(item_id, time)
        dataset = self.dataset(item_id)
        if key is None or dataset is None:
            return None
        arrays = tuple(sorted(set(key.arrays) | set(dataset.components)))
        return replace(key, arrays=arrays, detail=1)

    def probe_values(
        self, at: ProbePoint, mesh: SurfaceMesh, key: FrameKey | None = None
    ) -> Probe | None:
        """Everything ``mesh`` (a frame of ``at``'s item) has at the probed point.
        ``key`` the frame's (its output number, whether it has every array)."""
        if at.item_id not in self.scene or mesh.n_points == 0:
            return None
        nodes = np.asarray(at.nodes, dtype=np.int64)
        weights = np.asarray(at.weights, dtype=np.float64)
        nearest = False
        if mesh.n_points != at.n_points or nodes.max() >= mesh.n_points:
            # another grid (an iso-surface moves, a coarser frame while playing)
            gap = mesh.points.astype(np.float64) - np.asarray(at.point)
            nodes = np.array([int(np.argmin(np.einsum("ij,ij->i", gap, gap)))])
            weights = np.ones(1)
            nearest = True
        point = (mesh.points[nodes].astype(np.float64) * weights[:, None]).sum(axis=0)
        item = self.scene.get(at.item_id)
        case_item = self.case_item(at.item_id)
        output = None
        dataset = self.dataset(at.item_id)
        complete = True
        if key is not None and dataset is not None:
            if 0 <= key.index < len(dataset.frames):
                output = int(dataset.frames[key.index].step)
            complete = set(dataset.components) <= set(key.arrays)
        return Probe(
            at.item_id,
            item.name,
            case_item.name if case_item is not None else "",
            tuple(float(v) for v in point),  # type: ignore[arg-type]
            _values_at(mesh.point_data, nodes, weights),
            time=float(self.scene.time) if self.time_in_seconds() else None,
            output=output,
            complete=complete,
            nearest=nearest,
            shift=self.origin(at.item_id).shift,
        )

    def probe(self, item_id: str, triangle: int, weights: tuple[float, ...]) -> Probe | None:
        """Everything at a clicked point of an item, read now (blocking; scripts and
        tests: the 3D view reads the frame in the background)."""
        at = self.probe_point(item_id, triangle, weights)
        key = self.probe_key(item_id)
        if at is None or key is None:
            return None
        return self.probe_values(at, self.load_key(key), key)

    def _shown_key(self, item_id: str) -> FrameKey | None:
        return self.frame_key(item_id)

    def data_items(self) -> list[str]:
        """Ids of the scene items that show data."""
        return [item.id for item in self.scene if item.kind in DATA_KINDS]

    def shown(self, item_id: str) -> bool:
        """Whether an item is to be drawn: ticked, its case ticked, and drawn in the
        current mode. Frames of other items are not read (a large volume switched
        off costs nothing while playing)."""
        item = self.scene.get(item_id)
        if not item.visible or not self.drawn(item_id):
            return False
        case_item = self.case_item(item_id)
        return case_item is None or case_item.visible

    def shown_items(self) -> list[str]:
        """The data items to be drawn (:meth:`shown`)."""
        return [i for i in self.data_items() if self.shown(i)]

    # ------------------------------------------------------------- modes
    def item_mode(self, item_id: str) -> str:
        """Where an item belongs: "setup" (Case set-up, the DIVEMesh grid), "both"
        (cases, DIVEMesh's solids and bed: the geometry of the set-up and of the
        results) or "results" (what a run wrote)."""
        item = self.scene.get(item_id)
        if item.kind in MODE_KINDS:  # the set-up items and geo.dat's points
            return "setup"
        if item.kind in ("case", "basemap"):
            return "both"
        if item.kind in DATA_KINDS:
            dataset = self.dataset(item_id)
            if dataset is not None and dataset.solver == "DIVEMesh":
                return "both"
        return "results"

    def drawn(self, item_id: str) -> bool:
        """Whether the current mode draws an item at all (its check box still decides):
        the set-up leaves the results out; the results draw set-up items when ticked."""
        if self.scene.mode != "setup":
            return True
        return self.item_mode(item_id) != "results"

    # ------------------------------------------------------------- the Earth
    def georef(self, item_id: str):
        """The georeference of an item's case (a ``lagoon_format.geo.Georef``): its
        georef.json, else its store's or run log's; None without one."""
        return self.backgrounds.georef(item_id)

    def origin(self, item_id: str) -> origin.Origin:
        """What is taken off the coordinates in the files of an item's case, for one far from
        (0, 0) (:mod:`lagoonviz.core.data.origin`). Its set-up and its georeference are in
        the coordinates of the files, what is shown in the model's own."""
        if item_id not in self.scene:
            return origin.NONE
        case = self.case(item_id)  # (one on another computer: found there)
        return origin.of(self.case_folder(item_id)) or getattr(case, "origin", origin.NONE)

    def common_origin(self) -> origin.Origin:
        """:meth:`origin` of the cases shown (all count from one)."""
        found = (self.origin(i.id) for i in self.scene if i.kind == "case")
        return next((o for o in found if o), origin.NONE)

    def place(self, item_id: str):
        """The georeference of what is shown of an item's case (:meth:`georef` is that of the
        coordinates in its files)."""
        return self.origin(item_id).georef(self.georef(item_id))

    # ------------------------------------------------------------- the set-up
    def case_folder(self, item_id: str) -> Path | None:
        """The case folder of an item's case (also of a case with no outputs)."""
        case = self.case(item_id)
        if case is not None:
            return Path(case.path)
        case_item = self.case_item(item_id)
        if case_item is None or not case_item.properties.get("path"):
            return None
        if is_remote(case_item.properties["path"]):
            return None  # it could not be reached
        folder = Path(str(case_item.properties["path"])).expanduser()
        return folder.parent if folder.is_file() else folder

    def case_setup(self, item_id: str, create: bool = False) -> CaseSetup | None:
        """The set-up of the case an item belongs to: what its input files say (None
        if it has none, unless ``create``: then empty files, to be written)."""
        folder = self.case_folder(item_id)
        if folder is None:
            return None
        key = str(folder.resolve())
        setup = self._setups.get(key)
        if setup is None:
            if not has_inputs(folder) and not create:
                return None
            setup = read_setup(folder)
            case = self.case(item_id)
            if setup.domain is None and case is not None:
                extent = _results_extent(case)
                if extent is not None:
                    low, high = (np.array(end, float) for end in extent)
                    where = origin.of(folder)
                    low[:2] += where.shift
                    high[:2] += where.shift
                    setup.use_domain(low, high, "the results")
            self._setups[key] = setup
        setup.refresh()  # after edits: the facts of the files as they are now
        return setup

    def wet_depth(self, item_id: str) -> float:
        """The water depth [m] above which land of a case counts as wet
        (:func:`lagoonviz.core.statistics.wet_from`)."""
        from lagoonviz.core.statistics import wet_from

        try:
            setup = self.case_setup(item_id)
        except (OSError, ValueError):
            setup = None
        return wet_from(None if setup is None else setup.ctrl)

    def setup_items(self) -> list[str]:
        """Ids of the set-up items: "Case set-up" and "DIVEMesh grid"."""
        return [item.id for item in self.scene if item.kind in SETUP_KINDS]

    def grid(self, item_id: str) -> Grid | None:
        """DIVEMesh's grid of an item's case: the one DIVEMesh wrote, else the uniform
        grid control.txt sets up (None: neither)."""
        folder = self.case_folder(item_id)
        if folder is None:
            return None
        setup = self.case_setup(item_id)
        if setup is not None and setup.curvgrid is not None:
            return None  # DIVEMesh's is the logical box: the set-up draws the curvilinear grid
        grid = read_preview(folder)
        if grid is None:
            if setup is None or setup.stretched:
                return None
            setup.refresh()
            grid = uniform_grid(setup.domain, setup.cells)
        if grid is not None and setup is not None:
            # FNPF and NHFLOW: REEF3D scales the heights to σ and stretches them from the
            # bed to the still water: drawn there, as ParaView shows the results
            setup.refresh()
            if setup.solver in SIGMA_SOLVERS and setup.domain is not None:
                grid = sigma_grid(grid, setup.domain[4], setup.domain[5])
        return grid

    def _grid_marks(self, item_id: str) -> SetupMarks | None:
        item = self.scene.get(item_id)
        grid = self.grid(item_id)
        if grid is None:
            return None
        props = item.properties
        lines = [("#6f7d8f", grid_lines(grid, str(props.get("faces")), int(props.get("every", 0))))]
        folder = self.case_folder(item_id)
        if props.get("partition", True) and folder is not None and grid.source == "DIVEMesh":
            planes = read_partition(folder)
            if len(planes) and grid.heights is not None:  # a σ-grid: its heights as drawn
                z0, z1, bottom, top = grid.heights
                planes = np.array(planes, np.float64, copy=True)
                planes[..., 2] = bottom + (planes[..., 2] - z0) * (top - bottom) / (z1 - z0)
            if len(planes):
                lines.append(("#d9822b", planes))
        setup = self.case_setup(item_id)
        level = self._setup_water_level(item_id, setup) if setup is not None else 0.0
        placed = [(c, self._placed_marks(item_id, s, level)) for c, s in lines if len(s)]
        return SetupMarks(item_id, placed, [], [], [], item.visible)

    def _placed_marks(self, item_id: str, array: np.ndarray, level: float) -> np.ndarray:
        """Set-up signs where the view draws them: exaggerated about the water level,
        flat in 2D."""
        array = np.asarray(array, np.float64)
        if array.size:  # (in the coordinates of the files)
            array = self.origin(item_id).points(array)
        out = np.array(array, np.float32, copy=True)
        if not out.size:
            return out
        flat_view = out.reshape(-1, 3)
        exaggeration = self.exaggeration(item_id)
        if exaggeration != 1.0:
            flat_view[:, 2] = level + exaggeration * (flat_view[:, 2] - level)
        if self.scene.flat:
            flat_view[:, 2] = PLAN_MARKS
        return out

    def setup_signature(self, item_id: str) -> tuple | None:
        """What a "Case set-up" item's drawing depends on: when it changes, draw again."""
        item = self.scene.get(item_id)
        setup = self.case_setup(item_id)
        grid_file = None
        if item.kind == "grid":
            folder = self.case_folder(item_id)
            preview = folder / PREVIEW if folder is not None else None
            if preview is not None and preview.is_file():
                grid_file = (preview.stat().st_mtime_ns, preview.stat().st_size)
            if setup is None and grid_file is None:
                return None
        elif setup is None:
            return None
        if setup is not None:
            setup.refresh()
        return (
            tuple(sorted(item.properties.items())),
            item.visible,
            grid_file,
            id(setup),
            setup.control.revision if setup else None,
            setup.ctrl.revision if setup else None,
            setup.files_revision if setup else None,
            setup.domain if setup else None,
            self.exaggeration(item_id),
            self._setup_water_level(item_id, setup) if setup else 0.0,
            self.scene.flat,
            self.highlight,
        )

    def setup_marks(self, item_id: str) -> SetupMarks | None:
        """The signs a "Case set-up" item draws: the groups it has switched on, placed
        as the case's other items are (exaggerated, flat in 2D)."""
        item = self.scene.get(item_id)
        if item.kind == "grid":
            return self._grid_marks(item_id)
        setup = self.case_setup(item_id)
        if setup is None:
            return None
        props = item.properties
        if item.kind == "corridor":  # the river corridor: its banks, points and grid
            shown = []
            for mark in setup.marks():
                if mark.group == "corridor":
                    if not props.get("show_points", True):
                        mark = replace(mark, points=np.zeros((0, 3)))
                    shown.append(mark)
                elif mark.group == "corridor_grid" and props.get("show_grid", True):
                    shown.append(mark)
        elif item.kind == "multiblock":  # the blocks: outlines, points, cells, quality, rules
            shown = []
            for mark in setup.marks():
                if mark.group == "multiblock":
                    if not props.get("show_points", True):
                        mark = replace(mark, points=np.zeros((0, 3)))
                    shown.append(mark)
                elif mark.group == "multiblock_grid" and props.get("show_grid", True):
                    shown.append(mark)
                elif mark.group == "multiblock_quality" and props.get("show_quality", True):
                    shown.append(mark)
                elif mark.group == "multiblock_issues" and props.get("show_issues", True):
                    shown.append(mark)
        else:
            shown = [
                m
                for m in setup.marks()
                if m.group not in ITEM_GROUPS and props.get(f"show_{m.group}", True)
            ]
        lines: dict[str, list[np.ndarray]] = {}
        points: dict[str, list[np.ndarray]] = {}
        faces: dict[str, list[np.ndarray]] = {}
        bodies: list[tuple[str, np.ndarray]] = []
        labels = []
        level = self._setup_water_level(item_id, setup)
        flat = self.scene.flat

        def place(array: np.ndarray) -> np.ndarray:
            return self._placed_marks(item_id, array, level)

        chosen = self._highlighted(item_id, setup)
        for mark in shown:
            if chosen is not None and mark is chosen:
                continue  # drawn over the others, below
            if mark.quiet:
                continue  # (only when chosen)
            if len(mark.segments):
                lines.setdefault(mark.color, []).append(place(mark.segments))
            if len(mark.points):
                points.setdefault(mark.color, []).append(place(mark.points))
            if mark.faces is not None and len(mark.faces) and not flat:
                faces.setdefault(mark.color, []).append(place(mark.faces))
            if mark.body is not None and len(mark.body) and not flat:
                bodies.append((mark.color, place(_lifted(mark.body))))
            if props.get("labels", True):
                for text, where in mark.labels:
                    if text:
                        p = place(np.asarray([where], float))[0]
                        labels.append((text, (float(p[0]), float(p[1]), float(p[2])), mark.color))
        highlight = None
        if chosen is not None:
            highlight = (place(chosen.segments), place(chosen.points))
        return SetupMarks(
            item_id,
            [(c, np.concatenate(v)) for c, v in lines.items()],
            [(c, np.concatenate(v)) for c, v in points.items()],
            [(c, np.concatenate(v)) for c, v in faces.items()],
            labels,
            item.visible,
            highlight,
            bodies,
        )

    def _highlighted(self, item_id: str, setup: CaseSetup):
        """The mark of the command selected in the set-up editor, if this item shows it."""
        if self.highlight is None:
            return None
        case_id, file, code, occurrence = self.highlight
        case_item = self.case_item(item_id)
        if case_item is None or case_item.id != case_id:
            return None
        for mark in setup.marks():
            if (mark.file, mark.code, mark.occurrence) == (file, code, occurrence):
                return mark
        return None

    def set_highlight(self, case_id: str, file: str, code: str, occurrence: int = 0) -> None:
        """Show which signs a command of an input file makes (the set-up editor's
        selection); ``code`` "" for none. View state, not an undo step."""
        chosen = (case_id, file, code, occurrence) if code else None
        if chosen != self.highlight:
            self.highlight = chosen
            self.scene.highlight_changed(case_id)

    def _setup_water_level(self, item_id: str, setup: CaseSetup) -> float:
        """The level the set-up is exaggerated about: the results' (as the other items),
        else the still water level of ctrl.txt (F 60)."""
        case = self.case(item_id)
        if case is not None and not case.setup_only:
            return self.case_water_level(item_id)
        return setup.water_level if setup.water_level is not None else 0.0


def _lifted(corners: np.ndarray) -> np.ndarray:
    """Triangles moved out by a five-thousandth of their body's size: DIVEMesh's solids,
    an item of their own, may lie in the same place."""
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    size = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.where(size > 0, size, 1.0)
    out = 2e-4 * float(np.ptp(corners.reshape(-1, 3), axis=0).max())
    return corners + out * normals[:, None, :]


def case_signature(path: str | Path) -> tuple:
    """A cheap fingerprint of the output folders of a case (:meth:`DataManager.signature`)."""
    root = Path(path).expanduser()
    if root.is_file():
        root = root.parent
    if root.name.startswith("REEF3D_"):
        root = root.parent
    stamps = []
    try:
        for folder in sorted(root.iterdir()):
            if folder.is_dir() and folder.name.startswith("REEF3D_"):
                stamps.append((folder.name, folder.stat().st_mtime))
                if folder.name == "REEF3D_Case":
                    stamps += [
                        (f"{folder.name}/{f.name}", f.stat().st_size)
                        for f in sorted(folder.glob("*.jsonl"))
                    ]
                if folder.suffix == ".lagoon":  # a store grows its outputs' time arrays
                    stamps += [
                        (f.parent.parent.relative_to(root).as_posix(), f.stat().st_mtime)
                        for f in sorted(folder.glob("*/time/zarr.json"))
                        + sorted(folder.glob("*/*/time/zarr.json"))  # bodies, profiles
                    ]
    except OSError:
        return ()
    return tuple(stamps)


def _results_extent(case: Case) -> tuple[np.ndarray, np.ndarray] | None:
    """The box the shown results fill (free surface, bed, volume: first output)."""
    lows, highs = [], []
    for role, dataset in case.main_datasets().items():
        if role not in ("free_surface", "bed", "volume", "amr"):
            continue
        try:
            low, high = dataset.bounds(0)
        except (OSError, ValueError, KeyError, IndexError):
            continue
        lows.append(np.asarray(low, float))
        highs.append(np.asarray(high, float))
    if not lows:
        return None
    low, high = np.min(lows, axis=0), np.max(highs, axis=0)
    if not (high[:2] > low[:2]).all():
        return None
    if high[2] <= low[2]:
        high = high.copy()
        high[2] = low[2] + 1e-3 * max(high[0] - low[0], high[1] - low[1])
    return low, high


def _default_colours(item: SceneItem) -> bool:
    """Whether an item is coloured as its kind is by default (variable and colour
    map, no solid colour of its own)."""
    specs = kind_spec(item.kind).properties
    props = item.properties
    if "variable" not in specs or props.get("solid_color"):
        return False
    variable = specs["variable"].default
    if item.kind == "iso_surface" and is_water(item):  # CFD's free surface, as a case opens
        variable = "velocity"
    return props.get("variable") == variable and props.get("colormap") == getattr(
        specs.get("colormap"), "default", None
    )


def _with_bed_arrays(mesh: SurfaceMesh, level: float) -> SurfaceMesh:
    """A bed with its still water depth (level - z) and elevation (z) where its output
    has none."""
    z = np.asarray(mesh.points[:, 2], np.float32)
    data = dict(mesh.point_data)
    data.setdefault("elevation", z.copy())
    data.setdefault("depth", (np.float32(level) - z).astype(np.float32))
    return replace(mesh, point_data=data)


def _results_y_span(case: Case) -> tuple[float, float] | None:
    """The y range of the shown results (free surface, bed, volume, AMR): of their
    first output, else their last (a store's first output may be gone)."""
    return _results_span(case, 1)


def _results_span(case: Case, axis: int) -> tuple[float, float] | None:
    """The range along an axis of the shown results (see :func:`_results_y_span`)."""
    lows, highs = [], []
    for role, dataset in case.main_datasets().items():
        if role not in ("free_surface", "bed", "volume", "amr"):
            continue
        for index in dict.fromkeys((0, len(dataset) - 1)):
            try:
                low, high = dataset.plan_bounds(index) if axis < 2 else dataset.bounds(index)
            except (OSError, ValueError, KeyError, IndexError, AttributeError):
                try:  # an AMR surface: read (once, when the mirror is switched on)
                    low, high = dataset.read(index, []).bounds()
                except (OSError, ValueError, KeyError, IndexError, AttributeError):
                    continue
            if np.isfinite(low[axis]) and np.isfinite(high[axis]) and high[axis] > low[axis]:
                lows.append(float(low[axis]))
                highs.append(float(high[axis]))
                break
    return (min(lows), max(highs)) if lows else None


def _is_section(profiles) -> bool:
    """A section drawn after the run, not REEF3D's lines."""
    return hasattr(profiles, "file")


def _drawn_as(properties: dict) -> str:
    """What bodies are drawn as in the Harbour and Sea looks, empty: as they are."""
    kind = str(properties.get("ship", "as computed"))
    if kind == "with its paddler":  # LAGOON's kayak, not another shape
        return "kayak" if properties.get("shape", "kayak") == "kayak" else ""
    return "" if kind == "as computed" else kind


def shows(kind: str, dataset) -> bool:
    """Whether a new item of this kind can show this dataset: slices, streamlines and
    volumes a volume; iso-surfaces and iso-volumes a volume or a surface (free
    surface, bed, AMR: iso-lines, iso-patches); a free surface, bed or AMR surface
    the outputs of its role (a bed: DIVEMesh's too)."""
    volume = dataset.kind == "UnstructuredGrid"
    if kind in ("slice", "streamlines", "volume"):
        return volume
    if kind in ("iso_surface", "iso_volume"):
        cut = dataset.role == "water_surface" and kind == "iso_surface"  # (P 180: already cut)
        return volume or cut or getattr(dataset, "surface_like", False) or dataset.role == "amr"
    roles = {
        "free_surface": ("free_surface",),
        "bathymetry": ("bed", "topo"),
        "amr": ("amr",),
        "statistics": ("free_surface", "bed", "seastate"),
    }
    return dataset.role in roles.get(kind, ())


#: no triangle drawn: one degenerate one, so a renderer always has a list
_NO_TRIANGLES = np.zeros((1, 3), np.uint32)
_NO_TRIANGLES.setflags(write=False)


def _wet_triangles(mesh: SurfaceMesh) -> np.ndarray:
    """The free surface without dry land, so the bed shows there.

    FNPF writes the water ``depth``: a triangle goes when all its corners have none.
    NHFLOW and SFLOW write ``wetdry``, at a point the share of its four cells that are
    wet (0, 0.25, ... 1): a triangle goes when its corners are wet by half or less on
    average, so the surface ends at the wet cells' edge (a wet cell keeps both its
    triangles, a dry one next to it loses them). A triangle that goes stays in the
    index list as a degenerate triangle, so the list keeps its length as the
    shoreline moves and the renderer only updates its buffer.
    """
    depth = mesh.point_data.get("depth")
    wetdry = mesh.point_data.get("wetdry")
    if depth is None and wetdry is None:
        depth = mesh.point_data.get("WL")
    if depth is not None and depth.ndim == 1:
        dry = depth <= 0.0
        if not dry.any():
            return mesh.triangles
        gone = dry[mesh.triangles].all(axis=1)
    elif wetdry is not None and wetdry.ndim == 1:
        wet = np.asarray(wetdry, np.float32)
        if bool((wet >= 1.0).all()):
            return mesh.triangles
        corners = wet[mesh.triangles]
        gone = ~(corners.sum(axis=1) > 1.5)  # mean > 0.5 (NaN: gone)
    else:
        return mesh.triangles
    if not gone.any():
        return mesh.triangles
    triangles = mesh.triangles.copy()
    triangles[gone] = 0
    return triangles


def _shown_places(positions: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Which points of an AMR surface lie where the surface is shown (wet): where a
    drawn triangle of any grid has a point. Every grid has its own points, and a grid
    draws no triangles where a finer patch covers it, so a patch's outline there has
    no triangles of its own although the finer patch shows the water over it (the
    outlines broke off wherever a finer patch touched them, Thacker bowl). The patches
    are nested on the coarser lattice, so a covered point has a point of the finer
    grid at its place. Degenerate triangles (the gone ones) show nothing."""
    tri = np.asarray(triangles, np.int64).reshape(-1, 3)
    tri = tri[~((tri[:, 0] == tri[:, 1]) & (tri[:, 1] == tri[:, 2]))]
    used = np.zeros(positions.shape[0], bool)
    used[tri.ravel()] = True
    if not used.any() or used.all():
        return used
    xy = np.asarray(positions[:, :2], np.float64)
    finite = np.isfinite(xy).all(axis=1)
    span = float(np.ptp(xy[finite], axis=0).max()) if finite.any() else 1.0
    key = np.round(np.where(finite[:, None], xy, 0.0) / (1e-7 * (span or 1.0))).astype(np.int64)
    key -= key.min(axis=0)
    _, place = np.unique(key[:, 0] * (int(key[:, 1].max()) + 1) + key[:, 1], return_inverse=True)
    wet = np.zeros(place.max() + 1, bool)
    wet[place[used]] = True
    return wet[place] & finite


def _dry_triangles(mesh: SurfaceMesh, level: float) -> np.ndarray:
    """The bed without what lies under still water, so only dry land shows.

    Under water means a still water ``depth`` above zero, as REEF3D writes it with the
    bed; without it, below the still water level. A triangle goes when all its corners
    are under water, so the shoreline stays closed. Gone triangles stay degenerate in
    the list (see :func:`_wet_triangles`).
    """
    depth = mesh.point_data.get("depth")
    if depth is not None and depth.ndim == 1:
        wet = depth > 0.0
    else:
        wet = mesh.points[:, 2] < level
    gone = wet[mesh.triangles].all(axis=1)
    if not gone.any():
        return mesh.triangles
    triangles = mesh.triangles.copy()
    triangles[gone] = 0
    return triangles


def _spread(values: np.ndarray | None) -> bool:
    """Whether the values differ (an automatic range can be found from them)."""
    if values is None or values.size == 0:
        return False
    finite = values[np.isfinite(values)]
    return bool(finite.size) and float(finite.max() - finite.min()) >= 1e-12


def scaled_range(low: float, high: float, props: dict) -> tuple[float, float]:
    """A range's min and max times an item's "range_percent" (100 %: as found;
    95 %: 0.95 x min to 0.95 x max)."""
    factor = float(props.get("range_percent", 100.0)) / 100.0
    if factor == 1.0:
        return low, high
    return low * factor, high * factor


#: how the automatic colour range is found: the 1st to the 99th percentile (symmetric
#: around zero when the values change sign: still water white in the diverging maps,
#: the colours strong), or the lowest to the highest value (as ParaView)
RANGE_FROM = ("1st - 99th percentile", "lowest to highest")
#: the 1st to the 99th percentile as they are (a hinged colour map: "seabed")
PERCENTILES = "1st - 99th percentile, as they are"


def auto_range(values: np.ndarray | None, mode: str = RANGE_FROM[1]) -> tuple[float, float]:
    """The automatic range of values (see RANGE_FROM): by default the lowest to the
    highest finite value, as ParaView scales its colours."""
    if values is None or values.size == 0:
        return 0.0, 1.0
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0
    if mode in (RANGE_FROM[0], PERCENTILES):
        sample = finite if finite.size <= 200_000 else finite[:: finite.size // 200_000 + 1]
        low, high = (float(v) for v in np.percentile(sample, [1.0, 99.0]))
        if mode == RANGE_FROM[0] and low < 0.0 < high:
            bound = max(-low, high)
            low, high = -bound, bound
    else:
        low, high = float(finite.min()), float(finite.max())
    if high - low < 1e-12:
        low, high = low - 0.5, high + 0.5
    return low, high


# ----------------------------------------------------------------- background
#: ``callback(key, mesh, error)``; called in a worker thread
LoadCallback = Callable[[FrameKey, SurfaceMesh | None, BaseException | None], None]


class BackgroundLoader:
    """Read frames in worker threads. Requests for the same frame are shared.

    A request can name its ``owner`` (a view's item): when the owner asks for another
    frame, the frame it asked for before is dropped if no other owner needs it and
    reading has not started. Dragging the timeline over hundreds of frames thus reads
    only the frame where the slider is, not every frame it passed (they used to queue
    up, and playing or the view waited for all of them).
    """

    def __init__(self, manager: DataManager, workers: int = 2):
        self.manager = manager
        self.workers = workers
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="lagoon-io")
        self._pending: dict[FrameKey, Future] = {}
        self._wants: dict[object, FrameKey] = {}  # owner -> the frame it waits for
        self._holders: dict[FrameKey, set] = {}  # frame -> owners waiting for it
        #: frames asked for by reading ahead (no owner), in the order asked
        self._ahead: dict[FrameKey, Future] = {}
        self._lock = threading.Lock()

    def set_workers(self, workers: int) -> None:
        """Read with this many threads from now on (frames being read finish)."""
        if workers == self.workers:
            return
        old = self._pool
        with self._lock:
            self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="lagoon-io")
            self.workers = workers
        old.shutdown(wait=False)

    def want(self, owner: object, key: FrameKey | None) -> None:
        """``owner`` now needs ``key`` (None: nothing). Its earlier frame is dropped
        if nobody else needs it and it has not started loading."""
        drop = None
        with self._lock:
            old = self._wants.pop(owner, None)
            if key is not None:
                self._wants[owner] = key
                self._holders.setdefault(key, set()).add(owner)
            if old is not None and old != key:
                holders = self._holders.get(old)
                if holders is not None:
                    holders.discard(owner)
                    if not holders:
                        del self._holders[old]
                        drop = self._pending.get(old)
        if drop is not None:
            drop.cancel()  # outside the lock: cancelling runs _done, which takes it

    def request(
        self, key: FrameKey, callback: LoadCallback | None = None, owner: object = None
    ) -> Future:
        if owner is not None:
            self.want(owner, key)
        with self._lock:
            future = self._pending.get(key)
            new = future is None
            if new:
                future = self._pool.submit(self.manager.load_key, key)
                self._pending[key] = future
        if new:
            # outside the lock: a future that is already done runs the callback at
            # once, in this thread, and _done takes the lock (this deadlocked)
            future.add_done_callback(lambda f, k=key: self._done(k, f))
        if callback is not None:

            def deliver(f: Future, k: FrameKey = key) -> None:
                if f.cancelled():
                    return  # nobody wants it any more
                error = f.exception()
                callback(k, None if error else f.result(), error)

            future.add_done_callback(deliver)
        return future

    def _done(self, key: FrameKey, future: Future) -> None:
        with self._lock:
            if self._pending.get(key) is future:
                del self._pending[key]
            if not self._holders.get(key, True):
                self._holders.pop(key, None)

    def prefetch(
        self,
        item_ids: list[str],
        time: float,
        frames_ahead: int = 4,
        times: np.ndarray | None = None,
    ) -> int:
        """Queue the next frames of the given items (used while playing): at the next
        ``times`` of the timeline if given, otherwise every output interval. Never
        more than the frame cache holds besides the frame shown (frames read further
        ahead would push out each other before being shown). Returns how many
        time steps were asked for."""
        manager = self.manager
        if times is not None and len(times):
            start = int(np.searchsorted(times, time + 1e-9, side="right"))
            upcoming = [float(t) for t in times[start : start + frames_ahead]]
        else:
            dt = manager.print_interval() or 1.0
            upcoming = [time + ahead * dt for ahead in range(1, frames_ahead + 1)]
        if not upcoming:
            return 0
        keys = [manager.drawn_key(item_id, upcoming[0]) for item_id in item_ids]
        step = sum(manager.cache.size_hint(k) or 0 for k in keys if k is not None)
        if step:
            room = manager.cache.max_bytes * (BETWEEN_PART if manager.between else 1.0)
            fits = int(room // step) - 2  # the shown frame, one spare
            upcoming = upcoming[: max(1, fits)]
        wanted = []
        for when in upcoming:
            for item_id in item_ids:
                key = manager.drawn_key(item_id, when)
                if key is not None and key not in manager.cache and key not in manager.failed:
                    wanted.append(key)  # (not those that could not be read: again)
        # only a few frames queued at a time (playing asks again at every frame and
        # the window moves on): the whole play range queued at once kept the frame
        # the slider or the next frame asked for waiting behind hundreds of others
        # (frames cut from a volume take a second each: minutes)
        keep = set(wanted)
        with self._lock:
            # not those a view waits for too (the future is shared)
            stale = [
                f
                for k, f in self._ahead.items()
                if k not in keep and not f.done() and not self._holders.get(k)
            ]
            self._ahead = {k: f for k, f in self._ahead.items() if k in keep and not f.done()}
            room = self.queue - len(self._ahead)
        for future in stale:
            future.cancel()  # outside the lock: cancelling runs callbacks that take it
        for key in wanted:
            if room <= 0:
                break
            with self._lock:
                queued = key in self._ahead
            if queued:
                continue
            future = self.request(key)
            with self._lock:
                self._ahead[key] = future
            room -= 1
        return len(upcoming)

    #: frames read ahead queued at a time, per worker
    AHEAD_PER_WORKER = 2

    @property
    def queue(self) -> int:
        """Frames read ahead queued at a time."""
        return max(self.AHEAD_PER_WORKER * self.workers, 4)

    def cancel_ahead(self) -> None:
        """Drop the frames queued by reading ahead that have not started (playing
        stopped, the slider taken): what is asked for next is read at once."""
        with self._lock:
            pending = [
                f for k, f in self._ahead.items() if not f.done() and not self._holders.get(k)
            ]
            self._ahead.clear()
        for future in pending:
            future.cancel()

    @property
    def busy(self) -> int:
        with self._lock:
            return len(self._pending)

    def coming(self, key: FrameKey) -> bool:
        """This frame is being read, or waits for its turn."""
        with self._lock:
            return key in self._pending

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


def _point_sizes(mesh, props: dict) -> np.ndarray | None:
    """The diameters [m] of particles drawn by their radius (Size: radius): twice the
    radius times the scale, a parcel that carries ``weight`` seeds (CPM, Q 78) by the
    cube root of it. None: every point of the same size on screen."""
    if props.get("size_by") != "radius" or "radius" not in mesh.point_data:
        return None
    radius = np.asarray(mesh.point_data["radius"], np.float32).reshape(-1)
    sizes = 2.0 * radius * np.float32(props.get("radius_scale", 1.0))
    weight = mesh.point_data.get("weight")
    if weight is not None and len(weight) == len(sizes):
        sizes = sizes * np.cbrt(np.maximum(np.asarray(weight, np.float32).reshape(-1), 0.0))
    return np.ascontiguousarray(sizes, dtype=np.float32)
