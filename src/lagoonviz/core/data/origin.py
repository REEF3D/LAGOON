# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Cases far from (0, 0), as in full UTM coordinates (6,640,000 m north).

REEF3D writes coordinates in single precision: seven digits, so that a northing comes in steps
of half a metre, and a grid of 2 m or 1.25 m cells is no longer even. The graphics card computes
in single precision too. LAGOON therefore

- takes a round number off all coordinates of such a case when its files are read
  (:func:`local`): its model coordinates start near 0, the results stay what they are, and
  the georeference counts from there (:meth:`Origin.georef`);
- puts the points back on the lines of the grid, where these are evenly spaced
  (:class:`Lines`): the rounding is undone.

Which cases these are and what is taken off is found once, when a case is opened
(:func:`find`), and known by its folder (:func:`of`). NumPy only.
"""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

#: a case whose nearest corner is farther from 0 than this is moved [m]
FAR = 30_000.0
#: what is taken off is a multiple of this [m]
ROUND = 1000.0


@dataclass(frozen=True)
class Lines:
    """Evenly spaced grid lines: the first one's place, how far they are apart, and how far
    single precision puts a point off its line."""

    first: float
    step: float
    off: float

    def straightened(self, x: np.ndarray) -> np.ndarray:
        """Coordinates put on the line they were rounded from; others as they are."""
        on = self.first + np.round((x - self.first) / self.step) * self.step
        return np.where(np.abs(on - x) <= self.off, on, x)

    def begun(self, at: float) -> Lines:
        """The same lines, one of them at ``at`` where that is what was rounded."""
        away = at - (self.first + round((at - self.first) / self.step) * self.step)
        return replace(self, first=self.first + away) if abs(away) <= self.off else self


def even(values: np.ndarray) -> Lines | None:
    """The lines that rounded coordinates are of; None where these are not evenly spaced (a
    stretched or curvilinear grid), or single precision keeps them well enough."""
    x = np.unique(np.asarray(values, np.float64))
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return None
    rounds = float(np.spacing(np.float32(np.abs(x).max())))
    gaps = np.diff(x)
    # (blocks of a finer grid lie between coarser ones: the finest counts)
    step = float(np.mean(gaps[gaps <= gaps.min() + 1.01 * rounds]))
    if step < 1.5 * rounds or rounds < 1e-4 * step:
        return None
    most = 0.8 * rounds  # what single precision does, and the fit's own small error

    def left(first: float, step: float) -> np.ndarray:
        return x - (first + np.round((x - first) / step) * step)

    # a grid of one spacing has a point on every line
    slope, start = np.polyfit(np.arange(len(x)), x - x[0], 1)
    if slope > 0 and (np.abs(x - x[0] - start - slope * np.arange(len(x))) < most).all():
        first, step = float(start) + x[0], float(slope)
    else:  # from the first line on, over more and more of them, the step ever better known
        first, n, reach = x[0], 0, 16
        while n < len(x):
            n = min(max(reach, n + 1), len(x))
            k = np.round((x[:n] - first) / step)
            if k[-1] < 1:
                return None
            slope, start = np.polyfit(k, x[:n] - x[0], 1)
            if not slope > 0:
                return None
            step, first = float(slope), float(start) + x[0]
            reach *= 2
    off = left(first, step)
    fits = np.abs(off) < most
    if fits.mean() < 0.98:
        return None
    first += 0.5 * float(off[fits].max() + off[fits].min())
    return Lines(first, step, 0.7 * rounds)


@dataclass(frozen=True)
class Origin:
    """What is taken off a case's coordinates, and the lines of its grid."""

    x: float = 0.0
    y: float = 0.0
    lines: tuple[Lines | None, Lines | None] = (None, None)
    #: the cells are smaller than what single precision keeps apart there [m] (0: they are not)
    lost: float = 0.0

    def __bool__(self) -> bool:
        return bool(self.x or self.y)

    @property
    def shift(self) -> tuple[float, float]:
        return self.x, self.y

    def axis(self, values, axis: int, rounded: bool = True) -> np.ndarray:
        """Coordinates along x (0) or y (1) in the model's own, in double precision.
        ``rounded``: they were in single precision."""
        values = np.asarray(values, np.float64)
        lines = self.lines[axis] if rounded else None
        if lines is not None:
            values = lines.straightened(values)
        return values - self.shift[axis]

    def points(self, points: np.ndarray) -> np.ndarray:
        """Points (..., 2 or more) in the model's own coordinates, of the kind they are."""
        points = np.asarray(points)
        rounded = points.dtype == np.float32
        out = np.array(points, np.float32 if rounded else np.float64)
        for axis in (0, 1):
            out[..., axis] = self.axis(points[..., axis], axis, rounded)
        return out

    def axis_name(self, axis: str = "x") -> str:
        """What to write at an axis along x or y that shows the model's own coordinates."""
        off = self.shift["xy".index(axis)]
        return f"{axis} − {off:,.0f} [m]" if off else f"{axis} [m]"

    def written(self, x, y) -> tuple:
        """Places of the model in the coordinates of the files."""
        return x + self.x, y + self.y

    def written_box(self, box) -> tuple:
        """(x0, x1, y0, y1, ...) of the model in the coordinates of the files."""
        return box[0] + self.x, box[1] + self.x, box[2] + self.y, box[3] + self.y, *box[4:]

    def box(self, box) -> tuple:
        """(x0, x1, y0, y1, ...) in a case's files in the model's own coordinates."""
        return box[0] - self.x, box[1] - self.x, box[2] - self.y, box[3] - self.y, *box[4:]

    def georef(self, found):
        """A georeference of the coordinates in the files, for the model's own."""
        if found is None or not self:
            return found
        world = found.to_world(self.x, self.y)
        return found.replace(origin=(float(world[0]), float(world[1])))

    def said(self) -> str:
        """What to say of it in the log."""
        parts = [f"{n} {v:,.0f}" for n, v in (("x", self.x), ("y", self.y)) if v]
        return " and ".join(parts) + " m"


NONE = Origin()


@dataclass
class _Known:
    by_folder: dict[Path, Origin] = field(default_factory=dict)
    far: bool = False  # any of them is
    lock: threading.Lock = field(default_factory=threading.Lock)


_known = _Known()


def _folder(path) -> Path:
    return Path(path).expanduser().absolute()


def _as_asked_for(found: dict, path) -> dict:
    """Wave gauges as ctrl.txt asks for them (P 51 x y): REEF3D writes their places with six
    digits, 6.64e+06 for a northing."""
    from lagoonviz.core.data.setup import ctrl_file

    folder = next((f for f in _folder(path).parents if f in _known.by_folder), None)
    ctrl = ctrl_file(folder) if folder is not None else None
    if ctrl is None:
        return found
    asked = []
    for line in ctrl.read_text(encoding="utf-8", errors="replace").splitlines():
        words = line.split("//")[0].split()
        if words[:2] == ["P", "51"] and len(words) >= 4:
            try:
                asked.append((float(words[2]), float(words[3])))
            except ValueError:
                continue
    if len(asked) != len(found):
        return found
    out = {}
    for (name, at), given in zip(found.items(), asked, strict=True):
        same = all(abs(a - b) <= 2e-5 * max(abs(b), 1.0) for a, b in zip(at, given, strict=False))
        out[name] = (*given, *at[2:]) if same else at
    return out


def places(found: dict, path) -> dict:
    """Named places (x, y, ...) of a case's file in the model's own coordinates."""
    where = of(path)
    if not where:
        return found
    if Path(path).parent.name != "LAGOON_Gauges":  # (those have all digits)
        found = _as_asked_for(found, path)
    return {
        name: (*where.points(np.asarray(at[:2], np.float64)).tolist(), *at[2:])
        for name, at in found.items()
    }


def keep(case_dir, origin: Origin) -> None:
    """The origin of a case, for all that is read from its folder."""
    # (one near 0 too: a case may lie in the folder of another that is far)
    with _known.lock:
        _known.by_folder[_folder(case_dir)] = origin
        _known.far = any(_known.by_folder.values())


_reading = threading.local()


@contextmanager
def as_written():
    """What this thread reads within it stays in the coordinates of the files (the
    converter's stores hold what REEF3D wrote)."""
    before = getattr(_reading, "plain", False)
    _reading.plain = True
    try:
        yield
    finally:
        _reading.plain = before


def read_as_written() -> None:
    """All that this thread reads from now on (a worker of the converter's)."""
    _reading.plain = True


def of(path) -> Origin:
    """The origin of the case a file or folder belongs to (:data:`NONE`: as it is)."""
    if not _known.far or path is None or getattr(_reading, "plain", False):
        return NONE
    path = _folder(path)
    with _known.lock:
        for folder in (path, *path.parents):
            found = _known.by_folder.get(folder)
            if found is not None:
                return found
    return NONE


def local(points: np.ndarray, path) -> np.ndarray:
    """Points of a case's file in the model's own coordinates (the array itself where these
    are the file's)."""
    origin = of(path)
    return origin.points(points) if origin and len(points) else points


def store(path):
    """A LAGOON store with the grids of its outputs in the model's own coordinates."""
    from lagoon_format.store import Store

    opened = Store(path)
    where = of(path)
    if where:
        for output in opened.outputs.values():
            if output.xc is not None:
                output.xc, output.yc = where.axis(output.xc, 0), where.axis(output.yc, 1)
            else:
                output.x, output.y = where.axis(output.x, 0), where.axis(output.y, 1)
    return opened


def taken_off(low, high) -> tuple[float, float]:
    """What to take off for a domain from ``low`` to ``high`` (x, y): 0 along an axis near 0."""
    out = []
    for a, b in zip(low[:2], high[:2], strict=True):
        near = 0.0 if a <= 0.0 <= b else min(abs(a), abs(b))
        far = np.isfinite(near) and near > max(FAR, 0.5 * (b - a))
        out.append(float(np.floor(a / ROUND) * ROUND) if far else 0.0)
    return out[0], out[1]


def made(x: np.ndarray, y: np.ndarray) -> Origin:
    """The origin of a case from the coordinates of its grid."""
    x, y = (v[np.isfinite(v)] for v in (np.asarray(x, np.float64), np.asarray(y, np.float64)))
    # (REEF3D's 1e20 of what is not there)
    x, y = x[np.abs(x) < 1e9], y[np.abs(y) < 1e9]
    if not len(x) or not len(y):
        return NONE
    shift = taken_off((x.min(), y.min()), (x.max(), y.max()))
    if not any(shift):
        return NONE
    lines = tuple(even(v) if s else None for v, s in zip((x, y), shift, strict=True))
    lost = 0.0
    for v, s in zip((x, y), shift, strict=True):
        if s and np.array_equal(v, v.astype(np.float32)):  # (in single precision)
            rounds = float(np.spacing(np.float32(np.abs(v).max())))
            gaps = np.diff(np.unique(v))
            if len(gaps) > 8 and np.median(gaps) < 1.01 * rounds:
                lost = max(lost, rounds)
    return Origin(*shift, lines, lost)


# ======================================================================== finding it
def case_folder(path) -> Path:
    """The case's folder of what is opened: a case, one of its outputs, a file of these."""
    path = _folder(path)
    if path.is_file():
        path = path.parent
        return path.parent if path.name.startswith("REEF3D_") else path
    if path.name.startswith("REEF3D_") or ".lagoon" in path.suffix:
        return path.parent
    return path


def _grid_files(folder: Path) -> list[Path]:
    """The files of one output that hold the grid: a surface's, else the volume's."""
    from lagoonviz.core.data.reef3d_outputs import _frames_in

    def rank(name: str) -> int:
        for k, word in enumerate(("_VTP_BED", "_VTP_FSF", "_VTP", "_VTU")):
            if name.endswith(word):
                return k
        return 9

    outputs = [
        f
        for f in folder.iterdir()
        if f.is_dir() and f.name.startswith("REEF3D_") and rank(f.name) < 9
    ]
    for output in sorted(outputs, key=lambda f: (rank(f.name), f.name)):
        try:
            series = _frames_in(output)
        except (OSError, ValueError):
            continue
        for frames in series.values():
            if frames and frames[0].pieces:
                return list(frames[0].pieces)
    return []


def _of_files(files: list[Path]) -> Origin:
    from lagoonviz.core.data.vtkxml import read_piece

    x, y = [], []
    for k, path in enumerate(files):
        points = read_piece(path, point_arrays=[], with_cells=False).points
        if len(points):
            x.append(np.unique(points[:, 0]))
            y.append(np.unique(points[:, 1]))
        if k == 0 and len(points) and not made(x[0], y[0]):
            return NONE  # (near 0: the others are not read for it)
    return made(np.concatenate(x), np.concatenate(y)) if x else NONE


def _of_grids(folder: Path) -> Origin:
    """From an AMR folder's surfaces."""
    from lagoonviz.core.data.amr import AMR_FOLDER, AMR_INDEX, _grid_header, index_files
    from lagoonviz.core.data.vtkxml import read_array

    for output in sorted(f for f in folder.iterdir() if f.is_dir() and AMR_FOLDER.match(f.name)):
        index = next((p for p in sorted(output.iterdir()) if AMR_INDEX.match(p.name)), None)
        x, y = [], []
        for path in index_files(index) if index is not None else ():
            grid = _grid_header(path, volume=True) if _is_volume(path) else _grid_header(path)
            e, where = grid.extent, grid.coordinates
            if "points" in where:
                n = grid.header.n_points
                nodes = read_array(grid.header, where["points"], n).reshape(n, -1)
                x.append(nodes[:, 0])
                y.append(nodes[:, 1])
            else:
                x.append(read_array(grid.header, where["x"], e[1] - e[0] + 1))
                y.append(read_array(grid.header, where["y"], e[3] - e[2] + 1))
        if x:
            return made(np.concatenate(x), np.concatenate(y))
    return NONE


def _is_volume(path: Path) -> bool:
    from lagoonviz.core.data.amr3d import is_volume_amr

    return is_volume_amr(path.parent)


def _of_stores(folder: Path) -> Origin:
    from lagoon_format.store import Store, is_store

    for path in sorted(folder.glob("*.lagoon*")):
        if not path.is_dir() or not is_store(path):
            continue
        for output in Store(path).outputs.values():
            curved = output.xc is not None
            return made(
                np.ravel(output.xc if curved else output.x),
                np.ravel(output.yc if curved else output.y),
            )
    return NONE


def _of_setup(folder: Path) -> Origin:
    from lagoonviz.core.data.divemesh import read_commands

    control = folder / "control.txt"
    domain = read_commands(control)[0] if control.is_file() else None
    if domain is None:
        return NONE
    return Origin(*taken_off((domain[0], domain[2]), (domain[1], domain[3])))


def _begun(found: Origin, folder: Path) -> Origin:
    from lagoonviz.core.data.divemesh import read_commands

    try:
        domain = read_commands(folder / "control.txt")[0]
    except (OSError, ValueError):
        domain = None
    if domain is None:
        return found
    lines = (
        None if line is None else line.begun(at)
        for line, at in zip(found.lines, (domain[0], domain[2]), strict=True)
    )
    return replace(found, lines=tuple(lines))


def find(path) -> Origin:
    """Find and keep the origin of the case that ``path`` belongs to: from its results,
    else its set-up. A case that is near 0, as nearly all are, has none."""
    folder = case_folder(path)
    keep(folder, NONE)
    found = NONE
    if folder.is_dir():
        with as_written():
            for look in (lambda f: _of_files(_grid_files(f)), _of_stores, _of_grids, _of_setup):
                try:
                    found = look(folder)
                except (OSError, ValueError, KeyError, IndexError) as error:
                    log.debug("%s: no origin found: %s", folder, error)
                    continue
                if found or look is _of_setup:
                    break
    if found and any(found.lines):  # the set-up has where the grid begins, with all digits
        found = _begun(found, folder)
    if found:  # cases beside each other count from one place
        for other in [o for o in _known.by_folder.values() if o]:
            if max(abs(other.x - found.x), abs(other.y - found.y)) <= FAR and (
                bool(other.x) == bool(found.x) and bool(other.y) == bool(found.y)
            ):
                found = Origin(other.x, other.y, found.lines, found.lost)
                break
    keep(folder, found)
    if found:
        log.info("%s: coordinates count from %s", folder.name, found.said())
    return found
