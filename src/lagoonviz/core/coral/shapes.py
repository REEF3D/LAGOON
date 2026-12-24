# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The surfaces CORAL's bodies are given (``shape <body> stl <file>`` in coral.txt) as they
are drawn: in the colours of their parts, and in place of the fluid's own bodies.

REEF3D writes them into the LAGOON store behind the fluid solver's 6DOF bodies, as bare
triangles. The STL file next to the case knows more: an ASCII STL is a list of solids, and
one whose name holds a colour (``solid windows #16222a``) is painted with it. The hull that
moves in the water is in the store twice when its CORAL body has a shape: as the closed
surface the solver computes with, and as the ship to look at. Then the latter is drawn.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lagoonviz.core.coral.statements import parse

log = logging.getLogger(__name__)

#: triangles that meet at less than this [deg] are one round surface, others an edge
CREASE = 38.0

_SOLID = re.compile(rb"^\s*solid\b([^\r\n]*)", re.MULTILINE)
_COLOUR = re.compile(rb"#([0-9a-fA-F]{6})\b")
#: what a part is made of, by its name: painted plates (0) unless it says otherwise
FINISHES = (
    (1, re.compile(rb"glass|window|windscreen|canopy", re.IGNORECASE)),
    (2, re.compile(rb"deck|floor|roof|grip", re.IGNORECASE)),
    (3, re.compile(rb"tyre|tire|rubber|fender|net|rope", re.IGNORECASE)),
    (4, re.compile(rb"marking|line|circle|spot", re.IGNORECASE)),
)


def stl_colours(path: str | Path) -> tuple[int, np.ndarray | None]:
    """The number of triangles of an STL file, and the colour of each (n, 3), 0..1 as in
    ``#rrggbb``, from its solids' names; None where no name holds one (a binary STL)."""
    data = Path(path).read_bytes()
    if len(data) >= 84 and len(data) == 84 + 50 * int(np.frombuffer(data, "<u4", 1, 80)[0]):
        return (len(data) - 84) // 50, None
    solids = list(_SOLID.finditer(data))
    parts, any_colour = [], False
    for solid, after in zip(solids, [*solids[1:], None], strict=True):
        count = data.count(b"endfacet", solid.end(), after.start() if after else len(data))
        named = _COLOUR.search(solid.group(1))
        any_colour |= named is not None
        rgb = bytes.fromhex(named.group(1).decode()) if named else (211, 215, 213)
        parts.append(np.tile(np.array(list(rgb), np.float32) / 255.0, (count, 1)))
    colours = np.concatenate(parts) if parts else np.zeros((0, 3), np.float32)
    return len(colours), colours if any_colour else None


def stl_rest(path: str | Path) -> np.ndarray | None:
    """The corners of an ASCII STL's triangles in the body's own frame, (3 m, 4) float32: x
    along its longer side, y across, z up [m] from the middle of its box; and what the part is
    made of (:data:`FINISHES`) plus the body's length over 1000. None: a binary file."""
    data = Path(path).read_bytes()
    solids = list(_SOLID.finditer(data))
    if not solids or data.count(b"endfacet") == 0:
        return None
    corners, made_of = [], []
    for solid, after in zip(solids, [*solids[1:], None], strict=True):
        part = data[solid.end() : after.start() if after else len(data)]
        lines = [w.split()[1:4] for w in part.split(b"\n") if w.lstrip().startswith(b"vertex")]
        corners.append(np.array(lines, np.float64).reshape(-1, 3))
        kind = next((k for k, name in FINISHES if name.search(solid.group(1))), 0)
        made_of.append(np.full(len(corners[-1]), kind, np.float64))
    p = np.concatenate(corners)
    if not len(p) or len(p) % 3:
        return None
    middle = 0.5 * (p.min(axis=0) + p.max(axis=0))
    flat = (p - middle)[:, :2]
    along = np.linalg.eigh(flat.T @ flat)[1][:, 1]
    along = along if along[0] >= 0 else -along
    out = np.empty((len(p), 4))
    out[:, 0] = flat @ along
    out[:, 1] = flat @ np.array([-along[1], along[0]])
    out[:, 2] = p[:, 2] - middle[2]
    out[:, 3] = np.concatenate(made_of) + min(float(np.ptp(out[:, 0])) / 1000.0, 0.99)
    return out.astype(np.float32)


def round_groups(points: np.ndarray, triangles: np.ndarray, crease: float = CREASE) -> np.ndarray:
    """For every corner of every triangle (3 m) the group it shares its normal with: the
    corners at one place of triangles that meet there at a small angle."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    corners = np.asarray(points, np.float64)[triangles.reshape(-1)]
    n = len(corners)
    if not n:
        return np.zeros(0, np.int64)
    size = max(float(np.ptp(corners, axis=0).max()), 1e-12)
    steps = np.round((corners - corners.min(axis=0)) / (2e-6 * size)).astype(np.int64)
    _, place = np.unique(steps, axis=0, return_inverse=True)
    place = place.reshape(-1, 3)
    a, b, c = corners[0::3], corners[1::3], corners[2::3]
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-30)[:, None]
    # every edge of every triangle, the same edges side by side
    first = np.arange(n).reshape(-1, 3)
    start, end = first, np.roll(first, -1, axis=1)
    p, q = place, np.roll(place, -1, axis=1)
    turned = p > q
    low, high = np.where(turned, q, p).ravel(), np.where(turned, p, q).ravel()
    at_low, at_high = np.where(turned, end, start).ravel(), np.where(turned, start, end).ravel()
    order = np.lexsort((high, low))
    i, j = order[:-1], order[1:]
    same = (low[i] == low[j]) & (high[i] == high[j])
    bend = np.einsum("ij,ij->i", normal[i // 3], normal[j // 3])
    same &= bend > np.cos(np.radians(crease))
    i, j = i[same], j[same]
    rows = np.concatenate([at_low[i], at_high[i]])
    columns = np.concatenate([at_low[j], at_high[j]])
    joined = coo_matrix((np.ones(len(rows), np.int8), (rows, columns)), shape=(n, n))
    return connected_components(joined, directed=False)[1].astype(np.int64)


@dataclass
class Dress:
    """How a body set of a store is drawn (:func:`dress`)."""

    #: per body of the set, in the order of their numbers: drawn at all
    shown: list[bool]
    #: per body, the colours of its triangles (m, 3); None: none of its own
    colours: list[np.ndarray | None]
    #: per body, its corners at rest and what they are made of (:func:`stl_rest`)
    rest: list[np.ndarray | None] | None = None

    @property
    def plain(self) -> bool:
        """Nothing to do: all drawn, none painted."""
        return all(self.shown) and all(c is None for c in self.colours)


def dress(case_dir: str | Path, counts: list[int]) -> Dress | None:
    """How the bodies of a store are drawn: ``counts`` are their numbers of triangles, in
    the order of the bodies' numbers (the solver's 6DOF bodies, then those of coral.txt
    with a shape). None: no coral.txt with shapes, or not the one the run had."""
    path = Path(case_dir) / "coral.txt"
    try:
        items = parse(path.read_text(errors="replace"))
    except OSError:
        return None
    shapes = [i.words for i in items if i.keyword == "shape" and "stl" in i.words[2:-1]]
    own = len(counts) - len(shapes)
    if not shapes or own < 0:
        return None
    colours: list[np.ndarray | None] = [None] * own
    rest: list[np.ndarray | None] = [None] * own
    for words, count in zip(shapes, counts[own:], strict=True):
        file = Path(words[words.index("stl", 2) + 1])
        try:
            file = file if file.is_absolute() else path.parent / file
            triangles, painted = stl_colours(file)
            rest.append(stl_rest(file) if painted is not None else None)
        except OSError as error:
            log.info("no colours for body %s: %s", words[1], error)
            triangles, painted = count, None
            rest.append(None)
        if triangles != count:  # another file by now
            return None
        colours.append(painted)
    # the solver's bodies that move with a CORAL body that has a shape
    shown = [True] * len(counts)
    dressed = {words[1] for words in shapes}
    lines = [i.words for i in items if i.keyword == "fluid_body" and len(i.words) > 1]
    for order, words in enumerate(lines):
        number = order
        if "n" in words[2:-1]:
            number = int(float(words[words.index("n", 2) + 1]))
        if 0 <= number < own and words[1] in dressed:
            shown[number] = False
    return Dress(shown, colours, rest)
