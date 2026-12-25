# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A body from a file of its motion: a kayak, a drifting object, a model followed by cameras.

The file is a table with the time and where the body is: CSV or any columns of numbers with a
line of names, of which these are read, whatever their order and case:

* ``t`` or ``time`` [s], on the case's clock;
* ``x``, ``y``, ``z`` (or ``surge``, ``sway``, ``heave``) [m]: the body's origin, in the case's
  coordinates;
* ``roll``, ``pitch``, ``yaw`` (or ``phi``, ``theta``, ``psi``; ``heading`` for the yaw):
  right-handed turns about the body's x (ahead), y (to port) and z (up): a positive pitch puts
  the bow down. Roll first, then pitch, then yaw. In degrees or radians, by the header's unit
  (``pitch [rad]``) or as said.

What is not in the file is 0. The body is not part of the simulation: it does not act on the
water, and what is in the file is taken as it is.
"""

from __future__ import annotations

import hashlib
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lagoonviz.core.data import origin
from lagoonviz.core.data.mesh import SurfaceMesh
from lagoonviz.core.data.reef3d_dataset import Dataset, Frame

NAMES = {
    "t": ("t", "time"),
    "x": ("x", "surge", "xg", "x_g"),
    "y": ("y", "sway", "yg", "y_g"),
    "z": ("z", "heave", "zg", "z_g"),
    "roll": ("roll", "phi"),
    "pitch": ("pitch", "theta"),
    "yaw": ("yaw", "psi", "heading"),
}
#: the shapes LAGOON has by itself; others from an STL file
SHAPES = ("kayak", "STL file")
_WORD = re.compile(r"^\s*(?P<name>.*?)\s*(?:[\[(](?P<unit>[^\])]*)[\])])?\s*$")


@dataclass
class Motion:
    """Where a body is: times (n,) [s], places (n, 3) [m], roll, pitch, yaw (n, 3) [rad]."""

    times: np.ndarray
    places: np.ndarray
    angles: np.ndarray

    def at(self, time: float) -> np.ndarray:
        """(4, 4) from the body's frame to the case at a time, in a straight line between the
        rows; the first and the last one before and after."""
        place = [np.interp(time, self.times, self.places[:, k]) for k in range(3)]
        turns = [np.interp(time, self.times, self.angles[:, k]) for k in range(3)]
        out = np.eye(4)
        out[:3, :3], out[:3, 3] = turned(*turns), place
        return out


def turned(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """The rotation (3, 3) of a body by its roll, then pitch, then yaw [rad]."""
    (cr, cp, cy), (sr, sp, sy) = np.cos((roll, pitch, yaw)), np.sin((roll, pitch, yaw))
    about_x = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    about_y = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    about_z = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return about_z @ about_y @ about_x


def _cells(line: str) -> list[str]:
    for mark in (";", ",", "\t"):
        if mark in line:
            return [cell.strip().strip('"') for cell in line.split(mark)]
    return re.sub(r"\s+([\[(])", r"\1", line).split()  # ("x [m]" is one name)


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def read_motion(path: str | Path, angles: str = "as the file says") -> Motion:
    """The motion in a table (see above). ``angles``: "degrees" or "radians"; else by the
    header's units, degrees without."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    known = {name: key for key, names in NAMES.items() for name in names}
    head, columns, units, width = None, {}, {}, 0
    for number, line in enumerate(lines):
        cells = _cells(line.lstrip("#% \t"))
        words = [_WORD.match(cell) for cell in cells]
        found = [known.get(w["name"].lower()) if w else None for w in words]
        if "t" in found and ({"x", "y", "z"} & set(found)):
            head, width = number, len(cells)
            for k, key in enumerate(found):
                if key is not None and key not in columns:
                    columns[key], units[key] = k, (words[k]["unit"] or "").lower()
            break
    if head is None:
        raise ValueError(
            f"{path.name}: no line that names the columns: t, x, y, z, roll, pitch, yaw"
        )
    rows = []
    for line in lines[head + 1 :]:
        values = [_number(cell) for cell in _cells(line.strip())] if line.strip() else []
        if len(values) >= width and None not in (values[k] for k in columns.values()):
            rows.append([values[columns[key]] if key in columns else 0.0 for key in NAMES])
    table = np.array(rows, np.float64).reshape(-1, len(NAMES))
    table = table[np.isfinite(table).all(axis=1)]
    if not len(table):
        raise ValueError(f"{path.name}: no rows of numbers under {lines[head].strip()!r}")
    table = table[np.argsort(table[:, 0], kind="stable")]
    table = table[np.append(np.diff(table[:, 0]) > 0, True)]  # (a time written twice)
    turns = table[:, 4:7].copy()
    for k, key in enumerate(("roll", "pitch", "yaw")):
        radians = angles == "radians" or (angles != "degrees" and units.get(key, "")[:3] == "rad")
        turns[:, k] = np.unwrap(turns[:, k] if radians else np.radians(turns[:, k]))
    return Motion(table[:, 0], table[:, 1:4], turns)


def stl_shape(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """The points and triangles of an STL file, corners at one place as one point."""
    from lagoonviz.core.data.divemesh import read_stl

    corners = read_stl(path)
    if not len(corners):
        raise ValueError(f"{Path(path).name}: no triangles")
    points, index = np.unique(corners.reshape(-1, 3), axis=0, return_inverse=True)
    return points, index.reshape(-1, 3)


@dataclass(frozen=True)
class Recipe:
    """What a moving body is made from: its files and how they are to be taken."""

    motion: Path
    shape: str = SHAPES[0]
    shape_file: Path | None = None
    angles: str = "as the file says"
    scale: float = 1.0
    shift: float = 0.0
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def key(self) -> str:
        """Another one when a file changed: read again then."""
        stamps = []
        for path in (self.motion, self.shape_file):
            info = path.stat() if path is not None else None
            stamps.append((info.st_mtime_ns, info.st_size) if info else None)
        text = repr((self, stamps))
        return "moving_" + hashlib.sha1(text.encode()).hexdigest()[:16]


def recipe_of(properties: dict, folder: Path) -> Recipe | None:
    """The recipe in an item's properties; None while a file is not given. Paths without a
    folder are in the case's."""

    def path(name: str) -> Path | None:
        text = str(properties.get(name, "") or "").strip()
        return folder / Path(text).expanduser() if text else None

    motion, shape = path("motion"), str(properties.get("shape", SHAPES[0]))
    shape_file = path("shape_file") if shape == "STL file" else None
    if motion is None or (shape == "STL file" and shape_file is None):
        return None
    return Recipe(
        motion,
        shape,
        shape_file,
        str(properties.get("angles", "as the file says")),
        float(properties.get("scale", 1.0) or 1.0),
        float(properties.get("time_shift", 0.0)),
        tuple(float(properties.get(f"move_{k}", 0.0)) for k in "xyz"),
    )


class MovingDataset(Dataset):
    """A body moved by a file: a frame for each of its rows. No output of the run: its times
    are not on the timeline (all its frames count as output 0)."""

    def __init__(self, key: str, recipe: Recipe) -> None:
        self.recipe = recipe
        self.motion = read_motion(recipe.motion, recipe.angles)
        places = self.motion.places + np.asarray(recipe.offset)
        # (a file in the case's own large coordinates, or one from near 0)
        far = origin.taken_off(places.min(axis=0), places.max(axis=0))
        self.motion.places = origin.local(places, recipe.motion) if any(far) else places
        if recipe.shape == "STL file":
            points, triangles = stl_shape(recipe.shape_file)
        else:
            from lagoonviz.core.craft import kayak_shape

            points, triangles = kayak_shape()
        self.points = points * recipe.scale
        self.triangles = np.ascontiguousarray(triangles, np.uint32)
        frames = [Frame(0, recipe.motion, [recipe.motion])] * len(self.motion.times)
        super().__init__(key, "LAGOON", "moving", frames, recipe.motion.parent)
        self.times = self.motion.times + recipe.shift
        self._kept: OrderedDict = OrderedDict()
        self._keeping = threading.Lock()

    def _describe(self, first: Frame) -> tuple[str, dict[str, int]]:
        return "PolyData", {}

    @property
    def label(self) -> str:
        return f"moving body ({self.recipe.motion.name})"

    @property
    def last_step(self) -> int:
        return 0

    def frame_index(self, frame: float) -> int:
        return 0

    def pose(self, time: float) -> np.ndarray:
        """(4, 4) from the body's frame to the case at a time on the session's clock."""
        return self.motion.at(time - self.recipe.shift - self.time_offset)

    def read(self, index: int = 0, variables: list[str] | None = None) -> SurfaceMesh:
        with self._keeping:
            if index in self._kept:
                return self._kept[index]
        frame = self.motion.at(self.motion.times[index])
        points = self.points @ frame[:3, :3].T + frame[:3, 3]
        mesh = SurfaceMesh(
            points=np.ascontiguousarray(points, np.float32),
            triangles=self.triangles,
            point_data={},
        ).with_normals()
        with self._keeping:
            self._kept[index] = mesh
            while len(self._kept) > 4:
                self._kept.popitem(last=False)
        return mesh
