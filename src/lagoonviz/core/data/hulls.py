# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The hulls of REEF3D's floating bodies from STL files (X 180 1; no Qt).

With X 10 on, body 0 is ``floating.stl``, body n ``floating-<n>.stl`` (X 20 bodies), each
scaled by X 181, moved by X 182 and turned by X 183, the same for all of them. REEF3D
reads ASCII files only, and does not end when a file is missing: :func:`hull_problems`
says so before the run. The centre of gravity is that of the closed surface with one
density unless X 23 gives it (then for every body)::

    for hull in read_hulls(folder, ctrl): hull.n, hull.corners, hull.centre
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

HULL = "floating.stl"


@dataclass
class Hull:
    """A body's surface where the run starts: its triangles (n, 3, 3)."""

    n: int
    file: str
    corners: np.ndarray

    @property
    def size(self) -> float:
        """The diagonal of its box."""
        points = self.corners.reshape(-1, 3)
        return float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))

    @property
    def centre(self) -> np.ndarray | None:
        """The centroid of the volume inside (None: the surface holds none)."""
        middle = self.corners.reshape(-1, 3).mean(axis=0)
        a, b, c = (self.corners[:, k] - middle for k in range(3))
        volumes = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
        total = float(volumes.sum())
        if abs(total) < 1e-9 * max(self.size, 1e-30) ** 3:
            return None
        return middle + ((a + b + c) * volumes[:, None]).sum(axis=0) / (4.0 * total)


def bodies(ctrl) -> int:
    """How many floating bodies REEF3D has (X 10, X 20)."""
    return max(ctrl.int("X 20", 1), 1) if ctrl and ctrl.int("X 10", 0) > 0 else 0


def hull_names(ctrl) -> list[str]:
    """The STL files REEF3D reads its floating bodies from ([]: not X 180 1)."""
    if not ctrl or ctrl.int("X 180", 0) != 1:
        return []
    return [HULL if n == 0 else f"floating-{n}.stl" for n in range(bodies(ctrl))]


def read_hulls(folder: str | Path, ctrl) -> list[Hull]:
    """The hulls that can be read, placed as REEF3D places them."""
    from lagoonviz.core.data.divemesh import read_stl
    from lagoonviz.core.data.forcing import place_stl

    # X 181 - X 183 are to floating.stl what A 591 - A 593 are to NHFLOW's solid.stl
    placing = {
        to: list(ctrl.values(code) or [])
        for to, code in (("A 591", "X 181"), ("A 592", "X 182"), ("A 593", "X 183"))
    }
    found = []
    for n, name in enumerate(hull_names(ctrl)):
        try:
            corners = read_stl(Path(folder) / name)
        except (OSError, ValueError):
            continue
        if len(corners):
            found.append(Hull(n, name, place_stl(corners, placing)))
    return found


def hull_problems(folder: str | Path, ctrl) -> list[tuple[str, str]]:
    """(file, what is wrong) of the hulls REEF3D would not get through."""
    from lagoonviz.core.data.forcing import stl_binary

    found = []
    for n, name in enumerate(hull_names(ctrl)):
        path = Path(folder) / name
        if not path.is_file():
            body = f" (body {n} of X 20)" if n else ""
            found.append(
                (name, f"missing{body}: X 180 1 reads it, and REEF3D hangs at its start without it")
            )
        elif stl_binary(path):
            found.append(
                (
                    name,
                    "binary: REEF3D reads only ASCII STL (X 180 1); convert it, e.g. in ParaView "
                    "(Save Data, File type STL, ASCII)",
                )
            )
    return found
