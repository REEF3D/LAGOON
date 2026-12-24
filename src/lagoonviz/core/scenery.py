# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""What stands around the results in the Harbour look: drawn, not computed.

Ships' decks and cargo, quays with cranes and container stacks, trees and houses on land,
and the land beyond the domain. All of it is made up here as triangles with colours; none
of it is in REEF3D's run, and none of it changes a value or a plot. The same run gives the
same scenery every time.

NumPy and SciPy only; colours are linear light (0 to 1), as materials have them. The look
of the surfaces (:data:`DETAILS`: weathered concrete, corrugated containers, rows of
windows) is the renderer's.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

#: what a surface is made of, by its number: the renderer draws its fine detail
DETAILS = {
    "paint": 0,
    "container": 1,
    "hull": 2,
    "concrete": 3,
    "paving": 4,
    "leaves": 5,
    "windows": 6,
    "glass": 7,
    "shed": 8,
    "lamp": 9,
    "pane": 10,
    "boards": 11,
    "roof": 12,
    "stone": 13,
    "gelcoat": 14,
    "teak": 15,
    "canvas": 16,
    "metal": 17,
    "timber": 18,
    "boulder": 19,
}
#: the light of lamps (linear): sodium on masts and in streets, floodlights, red ones on
#: what stands high, a ship's side lights
SODIUM, FLOOD, RED, GREEN = (1.0, 0.60, 0.24), (1.0, 0.88, 0.68), (1.0, 0.05, 0.03), (0.05, 1, 0.25)
#: a container of 40 feet [m]
LONG, WIDE, HIGH = 12.19, 2.44, 2.75
#: the containers' colours and how often each is met: weathered, no lettering
_CONTAINERS = np.array(
    [
        (0.27, 0.085, 0.060),
        (0.23, 0.105, 0.070),
        (0.050, 0.095, 0.185),
        (0.075, 0.150, 0.255),
        (0.36, 0.375, 0.385),
        (0.50, 0.50, 0.485),
        (0.40, 0.165, 0.055),
        (0.075, 0.150, 0.115),
        (0.20, 0.22, 0.24),
        (0.37, 0.30, 0.13),
        (0.285, 0.055, 0.062),
        (0.13, 0.245, 0.30),
    ]
)
_OFTEN = np.array([16, 14, 14, 9, 11, 8, 5, 5, 9, 2, 5, 3.0])
_OFTEN = _OFTEN / _OFTEN.sum()
WHITE, DARK = (0.68, 0.69, 0.68), (0.06, 0.06, 0.065)
STEEL, YELLOW, CRANE = (0.24, 0.25, 0.26), (0.46, 0.35, 0.07), (0.115, 0.20, 0.245)
CONCRETE, ASPHALT = (0.42, 0.41, 0.385), (0.135, 0.135, 0.137)
#: hulls' paint, ship after ship
HULLS = ((0.045, 0.075, 0.115), (0.05, 0.20, 0.30), (0.25, 0.050, 0.042), (0.06, 0.13, 0.09))
#: smaller than this [m] a domain gets no trees, houses or land around it: a flume
SMALLEST = 250.0


@dataclass
class Solid:
    """Triangles of one detail: corners (n, 3, 3), normals (n, 3, 3), colours (n, 3)."""

    points: np.ndarray
    normals: np.ndarray
    colors: np.ndarray


class Solids(dict):
    """The solids of a thing by their detail, and its lamps: (n, 8) place, colour, how wide
    their shine is and how far they light the ground [m] (0: not worth it)."""

    lamps: np.ndarray = np.zeros((0, 8), np.float32)


@dataclass
class Builder:
    """Collects triangles by what they are made of (:data:`DETAILS`)."""

    seed: int = 7
    parts: dict[str, list] = field(default_factory=dict)
    lit: list = field(default_factory=list)

    def __post_init__(self) -> None:
        self.random = np.random.default_rng(self.seed)
        self._frame = None  # where what is added goes, and which way it is turned

    @contextmanager
    def turned(self, x: float, y: float, angle: float):
        """What is added goes to (``x``, ``y``), turned about the vertical."""
        self._frame = (np.array([x, y, 0.0]), float(np.cos(angle)), float(np.sin(angle)))
        try:
            yield self
        finally:
            self._frame = None

    def _placed(self, p: np.ndarray, moved: bool = True) -> np.ndarray:
        if self._frame is None:
            return p
        at, c, s = self._frame
        out = np.array(p, float)
        out[..., 0] = c * p[..., 0] - s * p[..., 1]
        out[..., 1] = s * p[..., 0] + c * p[..., 1]
        return out + at if moved else out

    def add(self, points, color, detail: str = "paint", normals=None) -> None:
        p = self._placed(np.asarray(points, float).reshape(-1, 3, 3))
        if normals is None:
            n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            size = np.linalg.norm(n, axis=1)
            if (size < 1e-9).any():  # without area, at a stem for one
                some = size >= 1e-9
                p, n, size = p[some], n[some], size[some]
                color = np.asarray(color)[some] if np.ndim(color) == 2 else color
            n /= size[:, None]
            normals = np.repeat(n[:, None], 3, 1)
        else:  # corners turned so that they run as the normals say
            normals = self._placed(np.array(normals, float).reshape(-1, 3, 3), moved=False)
            turned = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            turned = np.einsum("ij,ij->i", turned, normals.sum(1)) < 0
            p = p.copy()
            p[turned] = p[turned][:, ::-1]
            normals[turned] = normals[turned][:, ::-1]
        colors = np.broadcast_to(np.asarray(color, float), (len(p), 3))
        self.parts.setdefault(detail, []).append((p, normals, colors))

    def lamp(self, at, color=SODIUM, shine: float = 6.0, reach: float = 0.0) -> None:
        """A lamp, lit in the evening and at night."""
        at = self._placed(np.array(at, float))
        self.lit.append((*map(float, at), *color, shine, reach))

    def solids(self) -> Solids:
        out = Solids(
            (
                detail,
                Solid(*(np.concatenate(v).astype(np.float32) for v in zip(*made, strict=True))),
            )
            for detail, made in self.parts.items()
        )
        if self.lit:
            out.lamps = np.array(self.lit, np.float32)
        return out

    # ------------------------------------------------------------- shapes
    def boxes(self, low, high, colors, detail: str = "paint", bottom: bool = False) -> None:
        """Many boxes at once: corners (n, 3) and (n, 3), a colour each."""
        low, high = np.atleast_2d(np.asarray(low, float)), np.atleast_2d(np.asarray(high, float))
        pick = np.array([(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)])
        v = np.where(pick[None], high[:, None], low[:, None])  # (n, 8, 3)
        faces = [(4, 5, 7, 6), (0, 1, 5, 4), (3, 2, 6, 7), (2, 0, 4, 6), (1, 3, 7, 5)]
        faces += [(0, 2, 3, 1)] if bottom else []
        tri = np.array([t for a, b, c, d in faces for t in ((a, b, c), (a, c, d))])
        points = v[:, tri].reshape(-1, 3, 3)
        colors = np.broadcast_to(np.asarray(colors, float), (len(low), 3))
        self.add(points, np.repeat(colors, len(tri), 0), detail)

    def box(self, x0, x1, y0, y1, z0, z1, color, detail: str = "paint", bottom=False) -> None:
        self.boxes([(x0, y0, z0)], [(x1, y1, z1)], color, detail, bottom)

    def quad(self, a, b, c, d, color, detail: str = "paint") -> None:
        self.add([a, b, c, a, c, d], color, detail)

    def beam(self, a, b, w: float, h: float, color) -> None:
        """A box girder from a to b, w wide and h high."""
        a, b = np.array(a, float), np.array(b, float)
        d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        u = np.cross(d, (0, 0, 1) if abs(d[2]) < 0.95 else (1, 0, 0))
        u /= np.linalg.norm(u)
        v = np.cross(u, d)
        c = [(-u * w - v * h) / 2, (u * w - v * h) / 2, (u * w + v * h) / 2, (-u * w + v * h) / 2]
        for k in range(4):
            e = (k + 1) % 4
            self.quad(a + c[k], a + c[e], b + c[e], b + c[k], color)
        self.quad(*[a + c[k] for k in (3, 2, 1, 0)], color)
        self.quad(*[b + c[k] for k in range(4)], color)

    def tube(
        self, a, b, r: float, color, sides: int = 8, end: float | None = None, detail="paint"
    ) -> None:
        """A round bar from a to b of radius r, ``end`` at b."""
        a, b, end = np.array(a, float), np.array(b, float), r if end is None else end
        d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        u = np.cross(d, (0, 0, 1) if abs(d[2]) < 0.9 else (1, 0, 0))
        u /= np.linalg.norm(u)
        t = np.linspace(0, 2 * np.pi, sides + 1)
        n = np.cos(t)[:, None] * u + np.sin(t)[:, None] * np.cross(d, u)
        p, q = a + n * r, b + n * end
        i, j = np.arange(sides), np.arange(1, sides + 1)
        self.add(
            np.concatenate([np.stack([p[i], p[j], q[j]], 1), np.stack([p[i], q[j], q[i]], 1)]),
            color,
            detail,
            normals=np.concatenate(
                [np.stack([n[i], n[j], n[j]], 1), np.stack([n[i], n[j], n[i]], 1)]
            ),
        )
        k = np.arange(1, sides - 1)
        self.add(np.stack([np.broadcast_to(q[0], (len(k), 3)), q[k], q[k + 1]], 1), color, detail)

    def paint(self, n: int) -> np.ndarray:
        """Colours of ``n`` containers."""
        r = self.random
        c = _CONTAINERS[r.choice(len(_CONTAINERS), size=n, p=_OFTEN)]
        return np.clip(c * r.uniform(0.8, 1.15, (n, 1)) + r.normal(0, 0.012, (n, 3)), 0.02, 0.8)

    def containers(self, corners) -> None:
        """Containers lying along x, by their lower corners (n, 3)."""
        low = np.atleast_2d(np.asarray(corners, float))
        if low.size:
            self.boxes(low, low + (LONG, WIDE, HIGH), self.paint(len(low)), "container", True)


# ======================================================================== ships
@dataclass
class Hull:
    """A ship found among the bodies: which triangles are hers, her own frame (amidships
    on the waterline, x to the bow, z up) and her lines."""

    triangles: np.ndarray  # of the body mesh: the hull
    cargo: np.ndarray  # of the body mesh: what stands on her deck in the run's geometry
    frame: np.ndarray  # (4, 4) from her frame to the world, at the output she was found
    length: float
    beam: float
    deck: float  # over the water
    draft: float
    x: np.ndarray  # stations from the stern to the bow, and
    half: np.ndarray  # half her breadth at the deck there
    points: np.ndarray  # corners of the mesh that follow her motion, and
    at: np.ndarray  # where these are in her frame

    def moved(self, points: np.ndarray) -> np.ndarray:
        """Her frame (4, 4) when the body mesh's points are these: the rigid motion."""
        return rigid(self.at, np.asarray(points, float)[self.points])


def rigid(at: np.ndarray, now: np.ndarray) -> np.ndarray:
    """The motion (4, 4) that takes points ``at`` to where they are ``now``, as near as a
    turn and a shift can."""
    a, b = at.mean(0), now.mean(0)
    u, _, vt = np.linalg.svd((at - a).T @ (now - b))
    turn = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T)) or 1.0])
    r = vt.T @ turn @ u.T
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = r, b - r @ a
    return out


#: a hull is at least so long [m] to get a deck and cargo, and so many times her beam
SHIP_LENGTH, SHIP_SLENDER = 45.0, (3.2, 13.0)


def pieces_of(p: np.ndarray, t: np.ndarray) -> list[np.ndarray]:
    """The connected pieces of a mesh: the triangles of each."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if not len(t):
        return []
    size = max(float(np.ptp(p, axis=0).max()), 1e-9)
    _, same = np.unique(np.round(p / (1e-6 * size)).astype(np.int64), axis=0, return_inverse=True)
    corner = same.ravel()[t]
    n = int(corner.max()) + 1
    links = np.concatenate([corner[:, :2], corner[:, 1:]])
    _, piece = connected_components(
        coo_matrix((np.ones(len(links), bool), links.T), shape=(n, n)), directed=False
    )
    piece = piece[corner[:, 0]]
    order = np.argsort(piece, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(piece[order]) > 0])
    return np.split(order, starts[1:])


def find_ships(
    points: np.ndarray,
    triangles: np.ndarray,
    level: float,
    shortest: float = SHIP_LENGTH,
    slender: tuple[float, float] = SHIP_SLENDER,
) -> list[Hull]:
    """The ships among floating bodies: slender pieces (length over beam in ``slender``),
    ``shortest`` [m] at least, that float in the water at ``level``, with what stands on
    their decks."""
    p, t = np.asarray(points, float), np.asarray(triangles)
    pieces = pieces_of(p, t)
    boxes = []
    for own in pieces:
        q = p[np.unique(t[own])]
        boxes.append((q.min(0), q.max(0)))
    ships, taken = [], set()
    for k, own in enumerate(pieces):
        low, high = boxes[k]
        if np.hypot(*(high - low)[:2]) < shortest or not low[2] < level < high[2]:
            continue
        ship = _hull(p, t, own, level, shortest, slender)
        if ship is None:
            continue
        taken.add(k)
        on_deck = [
            pieces[j]
            for j, (a, b) in enumerate(boxes)
            if j != k and (a[:2] >= low[:2] - 1).all() and (b[:2] <= high[:2] + 1).all()
        ]
        if on_deck:
            ship.cargo = np.concatenate(on_deck)
        ships.append(ship)
    # the longest first, so that each keeps her paint wherever she is
    return sorted(ships, key=lambda ship: -round(ship.length, 1))


def _hull(p, t, own, level, shortest=SHIP_LENGTH, slender=SHIP_SLENDER) -> Hull | None:
    index = np.unique(t[own])
    q = p[index]
    middle = 0.5 * (q[:, :2].min(0) + q[:, :2].max(0))
    _, _, axes = np.linalg.svd(q[:, :2] - q[:, :2].mean(0), full_matrices=False)
    ahead = axes[0]
    along = (q[:, :2] - middle) @ ahead
    side = (q[:, :2] - middle) @ np.array([-ahead[1], ahead[0]])
    middle = middle + ahead * 0.5 * (along.min() + along.max())
    middle = middle + np.array([-ahead[1], ahead[0]]) * 0.5 * (side.min() + side.max())
    length, beam = float(np.ptp(along)), float(np.ptp(side))
    if length < shortest or not slender[0] < length / max(beam, 1e-9) < slender[1]:
        return None
    along -= 0.5 * (along.min() + along.max())
    side -= 0.5 * (side.min() + side.max())
    # the deck: the highest level that is as good as as long as she is
    z = q[:, 2] - level
    steps = np.unique(np.round(z[z > 0], 1))[::-1]
    deck = next((s for s in steps if np.ptp(along[np.abs(z - s) < 0.3]) > 0.75 * length), None)
    if deck is None or deck < 0.5:
        return None
    edges = np.linspace(-0.5, 0.5, 33) * length
    # her breadth at the deck: between stations from the corners there
    upper = np.abs(z - deck) < 0.3
    at = np.digitize(along[upper], edges[1:-1])
    half = np.full(32, np.nan)
    for k in range(32):
        if (at == k).any():
            half[k] = np.abs(side[upper][at == k]).max()
    x = 0.5 * (edges[1:] + edges[:-1])
    good = np.isfinite(half)
    half = np.interp(x, x[good], half[good])
    if half[:3].mean() < half[-3:].mean():  # the sharp end is the bow
        ahead, along, side, half = -ahead, -along, -side, half[::-1]
    x, half = _deck_line(along[upper], np.abs(side[upper]), x, half, length)
    frame = np.eye(4)
    frame[:3, 0] = (*ahead, 0)
    frame[:3, 1] = (-ahead[1], ahead[0], 0)
    frame[:3, 3] = (*middle, level)
    some = np.unique(np.linspace(0, len(index) - 1, 600).astype(int))
    return Hull(
        triangles=own,
        cargo=np.zeros(0, int),
        frame=frame,
        length=length,
        beam=beam,
        deck=float(deck),
        draft=float(-z.min()),
        x=x,
        half=half,
        points=index[some],
        at=np.stack([along, side, z], 1)[some],
    )


def _deck_line(along, out, x, half, length):
    """Her breadth at the deck where the mesh has its corners, stem and stern included,
    if there are enough of them; else as given."""
    at, which = np.unique(np.round(along, 1), return_inverse=True)
    widest = np.zeros(len(at))
    np.maximum.at(widest, which.ravel(), out)
    # (corners inside the deck lie within her lines)
    kept = widest > 0.9 * np.interp(at, x, half)
    # towards the stem she only gets narrower: what is wider than all ahead of it
    ahead = np.maximum.accumulate(widest[::-1])[::-1]
    kept |= (at > 0.42 * length) & (widest >= ahead)
    kept &= (at < 0.42 * length) | (widest >= ahead)
    kept[-1] = True
    return (at[kept], widest[kept]) if kept.sum() >= 12 else (x, half)


def dress_ship(hull: Hull, points, triangles, normals, kind: str, number: int = 0) -> dict:
    """What a ship is drawn as, in her own frame, by detail: her hull painted, a deck with
    bulwark, deckhouse, funnel, and the cargo of her ``kind`` ("container ship", "tanker",
    "bulk carrier")."""
    b = Builder(seed=11 + number)
    back = np.linalg.inv(hull.frame)
    t = np.asarray(triangles)[hull.triangles]
    p = np.asarray(points, float)[t] @ back[:3, :3].T + back[:3, 3]
    n = np.asarray(normals, float)[t] @ back[:3, :3].T
    paint = np.array(HULLS[number % len(HULLS)])
    level = (np.abs(p[..., 2] - hull.deck) < 0.35).all(1)  # her deck, not her sides
    b.add(p[~level], paint, "hull", n[~level])
    b.add(p[level], (0.30, 0.13, 0.10))
    size = hull.length / 230.0
    _flare(b, hull, paint)
    big = float(np.clip(hull.beam / 32.0, 0.35, 1.6))
    if kind == "container ship":
        _container_ship(b, hull, size, big, paint)
    else:
        _tanker(b, hull, size, big, paint, bulk=kind == "bulk carrier")
    b.lamp((0.44 * hull.length, 0, hull.deck + 15 * big**0.5), FLOOD, 4.5)
    b.lamp((-0.495 * hull.length, 0, hull.deck + 1.5), FLOOD, 3.5)
    # mooring gear on the forecastle and at the stern, inside the bulwark
    for x, y in ((0.455, 0.35), (0.455, -0.35), (-0.475, 0.45), (-0.475, -0.45)):
        x0, z0 = x * hull.length, hull.deck + (_FORE * big if x > 0 else 0.0)
        room = float(np.interp(x0 + 1.4, hull.x, hull.half)) - 0.4
        wide = min(1.1, 0.45 * room)
        if wide < 0.3:
            continue
        w = np.sign(y) * min(abs(y) * (room + 0.4), room - wide)
        b.box(x0 - 1.4, x0 + 1.4, w - wide, w + wide, z0, z0 + 1.5, (0.25, 0.32, 0.27))
    return b.solids()


_FORE = 2.4  # the forecastle over the deck, for a beam of 32 m


def _flare(b: Builder, hull: Hull, paint) -> None:
    """Bulwark all round and a raised forecastle: the lines of the deck carried up."""
    big = float(np.clip(hull.beam / 32.0, 0.35, 1.6))
    x = np.r_[-0.5 * hull.length, hull.x, 0.5 * hull.length]
    fine = hull.x[-1] > 0.49 * hull.length  # her stem is among the stations
    half = np.r_[hull.half[0], hull.half, hull.half[-1] if fine else 0.15]
    s = np.unique(np.r_[np.linspace(x[0], x[-1], 90), np.linspace(0.42, 0.5, 14) * hull.length])
    s = np.unique(np.round(np.r_[s, hull.x], 2)) if fine else s
    y = np.interp(s, x, half)
    ahead = np.clip((s / hull.length - 0.40) / 0.04, 0, 1)
    fore = ahead * ahead * (3 - 2 * ahead)
    top = hull.deck + 1.1 * big**0.5 + fore * _FORE * big
    lean = fore * np.clip((s / hull.length - 0.42) / 0.08, 0, 1)  # she flares at the bow
    low = np.stack([s, y, np.full(s.size, hull.deck - 0.35)], 1)
    high = np.stack([s + 2.6 * big * lean**2, y + 1.6 * big * lean * (1 - lean), top], 1)
    for side in (1, -1):
        m = np.array([1, side, 1])
        p, q = low * m, high * m
        n = np.cross(np.gradient(p, axis=0), q - p)
        n *= np.sign(n[:, 1:2] * side + 1e-12) / np.linalg.norm(n, axis=1, keepdims=True)
        b.add(
            np.stack([p[:-1], p[1:], q[1:]], 1), paint, "hull", np.stack([n[:-1], n[1:], n[1:]], 1)
        )
        b.add(
            np.stack([p[:-1], q[1:], q[:-1]], 1),
            paint,
            "hull",
            np.stack([n[:-1], n[1:], n[:-1]], 1),
        )
    m = np.array([1, -1, 1])
    b.quad(low[0] * m, low[0], high[0], high[0] * m, paint, "hull")
    if low[-1, 1] > 0.02:  # a blunt stem
        b.quad(low[-1], low[-1] * m, high[-1] * m, high[-1], paint, "hull")
    # the forecastle's deck
    k = np.flatnonzero(fore > 0.98)
    # (its edge on the bulwark's inside, 0.9 m or so below the top)
    part = 1 - 0.9 * big**0.5 / (high[:, 2] - low[:, 2])
    edge = low + part[:, None] * (high - low)
    edge[:, 1] = np.maximum(edge[:, 1] - 0.12, 0.0)
    for i, j in zip(k[:-1], k[1:], strict=True):
        ends = edge[i] * m, edge[i], edge[j], edge[j] * m
        b.quad(ends[0], ends[3], ends[2], ends[1], (0.30, 0.13, 0.10))
    if len(k):
        a, w = edge[k[0]], min(low[k[0], 1], edge[k[0], 1]) - 0.15
        z = hull.deck
        b.quad((a[0], -w, z), (a[0], w, z), (a[0], w, a[2]), (a[0], -w, a[2]), WHITE)
    x0, z0 = 0.47 * hull.length, hull.deck + _FORE * big
    b.tube((x0, 0, z0), (x0, 0, z0 + 11 * big**0.5), 0.35 * big**0.5, WHITE, end=0.12)


def _deckhouse(b: Builder, x: float, deep: float, w: float, h: float, hull: Hull, big: float):
    z = hull.deck
    b.box(x - deep / 2, x + deep / 2, -w / 2, w / 2, z, z + h - 3.2, WHITE, "windows")
    b.box(
        x - deep / 2 + 1, x + deep / 2 + 0.6, -w / 2 + 0.5, w / 2 - 0.5, z + h - 3.2, z + h, WHITE
    )
    # the bridge's windows, all the way round
    b.box(
        x - deep / 2 + 0.96, x + deep / 2 + 0.64, -w / 2 + 0.46, w / 2 - 0.46,
        z + h - 2.1, z + h - 0.9,
        (0.03, 0.04, 0.05), "glass",
    )  # fmt: skip
    wing = 0.5 * hull.beam
    b.box(
        x + deep / 2 - 4,
        x + deep / 2 - 0.5,
        -wing,
        wing,
        z + h - 3.3,
        z + h - 2.1,
        WHITE,
        bottom=True,
    )
    b.box(
        x - deep / 2 + 0.6,
        x + deep / 2 + 0.9,
        -w / 2 + 0.2,
        w / 2 - 0.2,
        z + h,
        z + h + 0.35,
        WHITE,
    )
    b.tube((x, 0, z + h), (x, 0, z + h + 9 * big**0.5), 0.35, WHITE, end=0.18)
    b.box(x - 0.2, x + 0.2, -2.2, 2.2, z + h + 4, z + h + 4.35, WHITE, bottom=True)
    b.box(x + 0.5, x + 0.9, -1.6, 1.6, z + h + 5.6, z + h + 5.9, (0.5, 0.5, 0.5), bottom=True)
    b.lamp((x, 0, z + h + 9 * big**0.5), FLOOD, 4.5)
    for side, color in ((1, RED), (-1, GREEN)):  # (port is to the left of the bow)
        b.lamp((x + deep / 2 - 0.3, side * (wing + 0.1), z + h - 1.6), color, 3.5)
    for s in (-1, 1):  # the deck around the house
        b.lamp((x - s * (deep / 2 + 0.6), 0.32 * w * s, z + h - 3.6), FLOOD, 4.0)
    for s in (-1, 1):
        y = s * (w / 2 + 1.3)
        b.beam((x + deep / 2 - 2.2, s * wing * 0.93, z + h - 3.3),
               (x + deep / 2 - 2.2, s * w / 2, z + h - 8), 0.3, 0.3, WHITE)  # fmt: skip
        z0 = z + 0.36 * h
        b.tube((x - 3.6, y, z0), (x + 3.6, y, z0), 1.15, (0.80, 0.25, 0.04), 10)  # the boats


def _funnel(b: Builder, x: float, deep: float, w: float, h: float, z: float, paint) -> None:
    b.box(x - deep / 2, x + deep / 2, -w / 2, w / 2, z, z + 0.72 * h, WHITE)
    top = paint * 1.1 + 0.02
    b.box(x - deep / 2 + 0.8, x + deep / 2 - 1.2, -w / 3, w / 3, z + 0.72 * h, z + h, top)
    b.box(x - deep / 2 + 1, x + deep / 2 - 1.4, -w / 3 + 0.2, w / 3 - 0.2, z + h, z + h + 0.5, DARK)
    for y in (-1.6, 0, 1.6):
        b.tube((x - 1, y * w / 12, z + h), (x - 1.4, y * w / 12, z + h + 2), 0.45, (0.1, 0.1, 0.1))


def _container_ship(b: Builder, hull: Hull, size: float, big: float, paint) -> None:
    r = b.random
    z, twin = hull.deck, hull.length > 330
    # deckhouse and funnel: together aft, or on the largest ships the house forward
    house = 0.17 * hull.length if twin else -0.27 * hull.length
    stack = -0.25 * hull.length if twin else house - 0.06 * hull.length
    deep, w = 6.0 + 7.0 * min(size, 1.0), min(0.84 * hull.beam, 42.0)
    h, tall = 12.0 + 15.0 * min(size, 1.6), 11.0 + 14.0 * min(size, 1.6)
    _deckhouse(b, house, deep, w, h, hull, big)
    lf, wf = 5.0 + 5.0 * min(size, 1.4), 0.45 * hull.beam
    _funnel(b, stack, lf, wf, tall, z, paint)
    ends = [(house - deep / 2 - 2, house + deep / 2 + 2), (stack - lf / 2 - 2, stack + lf / 2 + 2)]
    most = float(np.clip(round(2 + 3.4 * big), 2, 7))
    corners = []
    for x in np.arange(-0.47 * hull.length, 0.40 * hull.length - LONG, LONG + 2.0):
        if any(x + LONG > e0 and x < e1 for e0, e1 in ends):
            continue
        half = float(min(np.interp([x, x + LONG], hull.x, hull.half)))
        rows = int((2 * half - 0.9) // (WIDE + 0.06))
        if rows < 2:
            continue
        b.box(
            x - 0.3,
            x + LONG + 0.3,
            -rows * WIDE / 2,
            rows * WIDE / 2,
            z,
            z + 1.9,
            (0.2, 0.22, 0.22),
        )
        # fewer tiers ahead of the bridge: she has to see
        full = most if x < house else 0.62 * most
        tier = max(1, round(full) + r.integers(-1, 1))
        y0 = -rows * (WIDE + 0.06) / 2
        for k in range(rows):
            high = tier + (r.choice([-1, 0, 0, 0, 0, -2]) if r.random() < 0.3 else 0)
            for q in range(int(np.clip(high, 1, tier + 1))):
                corners.append((x, y0 + k * (WIDE + 0.06), z + 1.9 + q * (HIGH + 0.03)))
        if hull.beam > 28:  # lashing bridges between the bays
            xl = x + LONG + 0.95
            top = z + 1.9 + 2 * HIGH * (1.5 if hull.beam > 45 else 1)
            rust = (0.30, 0.20, 0.16)
            for y in np.linspace(-half + 0.6, half - 0.6, 7):
                b.beam((xl, y, z), (xl, y, top), 0.35, 0.35, rust)
            for zz in np.arange(z + 1.9 + HIGH, top + 0.1, HIGH):
                b.beam((xl, -half + 0.5, zz), (xl, half - 0.5, zz), 0.8, 0.25, rust)
    b.containers(corners)


def _tanker(b: Builder, hull: Hull, size: float, big: float, paint, bulk: bool) -> None:
    z = hull.deck
    house = -0.40 * hull.length
    deep, w = 8.0 + 6.0 * min(size, 1.0), 0.75 * hull.beam
    h = 10.0 + 12.0 * min(size, 1.4)
    _deckhouse(b, house, deep, w, h, hull, big)
    _funnel(b, house - deep / 2 - 5 * big - 2, 5 + 3 * big, 0.28 * hull.beam, 0.95 * h, z, paint)
    first, last = house + deep / 2 + 6, 0.38 * hull.length
    if bulk:  # hatches with their cranes between them
        n = max(3, int((last - first) / (26 * max(big, 0.5))))
        step = (last - first) / n
        for k in range(n):
            x = first + k * step
            y = 0.30 * hull.beam
            b.box(x + 2, x + step - 3, -y, y, z, z + 2.2 * big**0.5, (0.33, 0.12, 0.09))
            if k % 2:
                top = z + 13 * big**0.5
                b.tube((x, 0, z), (x, 0, top), 1.1 * big, (0.62, 0.52, 0.22), 10)
                b.box(
                    x - 1.6, x + 1.6, -1.8, 1.8, top, top + 3 * big, (0.62, 0.52, 0.22), bottom=True
                )
                b.beam(
                    (x, 0, top + 1),
                    (x + 0.75 * step, 0, top + 5 * big),
                    0.8,
                    1.2,
                    (0.62, 0.52, 0.22),
                )
        return
    grey = (0.30, 0.33, 0.33)
    for y in np.linspace(-0.12, 0.12, 5) * hull.beam:  # pipes along the deck, manifold, crane
        b.tube((first, y, z + 1.6), (last, y, z + 1.6), 0.3 * big**0.5, grey, 6)
    for x in np.arange(first, last, 9.0):
        b.box(x, x + 0.5, -0.15 * hull.beam, 0.15 * hull.beam, z, z + 1.3, STEEL)
    for x in np.linspace(-6, 6, 5) * big:
        b.tube(
            (x, -0.46 * hull.beam, z + 1.9),
            (x, 0.46 * hull.beam, z + 1.9),
            0.35 * big**0.5,
            grey,
            6,
        )
    b.box(first, last, -1.0, 1.0, z + 3.0, z + 3.25, (0.45, 0.46, 0.45), bottom=True)  # the catwalk
    b.tube((8 * big, 0, z), (8 * big, 0, z + 14 * big**0.5), 0.8, WHITE, 10)
    b.beam((8 * big, 0, z + 13 * big**0.5), (-10 * big, 0, z + 17 * big**0.5), 0.6, 0.9, WHITE)


# ======================================================================== quays
def dress_quay(start, end, top: float, water: float, deep: float = 150.0, seed: int = 3) -> dict:
    """A container terminal on a quay whose edge runs from ``start`` to ``end`` (x, y; the
    water on the right-hand side), ``top`` [m] high over a still water level ``water``:
    apron, bollards, fenders, cranes, stacks ``deep`` metres back, lamps. In the frame of
    the quay (x along it, y to the water, z from ``water``): place it with
    :func:`quay_frame`."""
    b = Builder(seed)
    r = b.random
    long = float(np.hypot(*(np.asarray(end, float) - np.asarray(start, float))))
    q = float(top - water)
    apron = min(46.0, 0.6 * deep)
    b.box(0, long, -apron, 0.0, q - 0.1, q + 0.06, CONCRETE, "concrete")
    b.box(0, long, -0.0, 0.35, -3.5, q + 0.06, CONCRETE, "concrete", True)
    b.box(0, long, -deep, -apron, q - 0.1, q + 0.04, ASPHALT, "paving")
    b.box(0, long, -0.55, 0.37, q + 0.06, q + 0.33, (0.40, 0.325, 0.085))
    rails = (-4.2, -34.2) if deep >= 60 else ()
    z = q + 0.06
    for y in rails:
        b.box(0, long, y - 0.07, y + 0.07, z, z + 0.05, (0.30, 0.27, 0.25))
        for e in (-0.675, 0.675):
            b.box(0, long, y + e - 0.075, y + e + 0.075, z, z + 0.02, YELLOW)
    for x in np.arange(12.0, long - 5, 24.0):
        b.tube((x, -1.15, z), (x, -1.15, z + 0.45), 0.24, (0.1, 0.1, 0.1), 12)
        b.tube((x, -1.15, z + 0.45), (x, -1.15, z + 0.72), 0.42, (0.1, 0.1, 0.1), 12, 0.36)
    for x in np.arange(12.0, long - 5, 25.0):
        low, high = max(-0.3, -q), 0.7 * q
        b.tube((x, 0.3, 0.3 * q), (x, 1.0, 0.3 * q), 0.6, DARK, 14, 0.4)
        b.box(x - 1.25, x + 1.25, 1.0, 1.35, low, high, DARK, bottom=True)
    for x in np.arange(30.0, long, 50.0):  # ladders
        for e in (-0.25, 0.25):
            b.tube((x + e, 0.45, -1), (x + e, 0.45, q), 0.05, YELLOW, 6)
        for h in np.arange(0, q, 0.35):
            b.tube((x - 0.25, 0.45, h), (x + 0.25, 0.45, h), 0.03, YELLOW, 5)
    if rails and long > 60:
        n = max(1, round(long / 130.0))
        for k in range(n):
            x = (k + 0.5 + r.uniform(-0.2, 0.2)) * long / n
            _gantry(b, x, z, down=k % 3 != 2, trolley=float(r.uniform(-16, 24)))
    corners = []
    for y in np.arange(-apron - 20.0, -deep + 24.0, -34.0):  # the yard: stacks in lanes
        for i, x in enumerate(np.arange(8.0, long - LONG - 4, 13.2)):
            if i % 9 == 8:
                continue
            for row in range(5):
                if r.random() < 0.82:
                    for k in range(r.integers(1, 4)):
                        corners.append((x, y - row * 4.6 - WIDE, z + k * (HIGH + 0.02)))
    b.containers(corners)
    for x in np.arange(40.0, long, 118.0):
        for y in np.arange(-apron - 6, -deep, -160.0):
            b.tube((x, y, z), (x, y, z + 38), 0.42, (0.5, 0.51, 0.51), 8, 0.2)
            at = (x - 1.8, x + 1.8, y - 1.8, y + 1.8, z + 37.4, z + 38.2)
            b.box(*at, (0.42, 0.42, 0.42), bottom=True)
            for u, w in ((-1.2, -1.2), (1.2, -1.2), (1.2, 1.2), (-1.2, 1.2)):
                low, high = (x + u - 0.45, y + w - 0.45), (x + u + 0.45, y + w + 0.45)
                b.box(low[0], high[0], low[1], high[1], z + 37.1, z + 37.45, FLOOD, "lamp", True)
            b.lamp((x, y, z + 36.6), SODIUM, 15.0, 62.0)
    if rails:
        for x in np.arange(35.0, long - 10, 90.0):
            _carrier(b, x + r.uniform(-20, 20), r.uniform(-28, -14), z, bool(r.random() < 0.6))
    return b.solids()


def water_on_the_left(start, end, bed) -> bool:
    """Whether the bed (its points) is deeper on the left-hand side of a quay's edge."""
    a, b = np.asarray(start, float)[:2], np.asarray(end, float)[:2]
    d = b - a
    long = max(float(np.hypot(*d)), 1e-9)
    p = np.asarray(bed, float)
    along = (p[:, :2] - a) @ d / long**2
    left = (p[:, :2] - a) @ np.array([-d[1], d[0]]) / long
    for reach in (0.15 * long, 0.5 * long, 2.0 * long):
        near = (along > 0) & (along < 1) & (np.abs(left) < reach) & np.isfinite(p[:, 2])
        one, other = p[near & (left > 0), 2], p[near & (left < 0), 2]
        if len(one) > 2 and len(other) > 2:
            return bool(np.median(one) < np.median(other))
    return False


def quay_top(quay: dict, bed, level: float) -> float:
    """How high a quay is: what it says, else the land's height behind its edge."""
    if quay.get("top") is not None:
        return float(quay["top"])
    a, b = np.asarray(quay["start"], float), np.asarray(quay["end"], float)
    d = b - a
    left = np.array([-d[1], d[0]]) / max(float(np.hypot(*d)), 1e-9)
    if bed is not None and len(bed):
        p = np.asarray(bed, float)
        along = (p[:, :2] - a) @ d / max(float(d @ d), 1e-9)
        back = (p[:, :2] - a) @ left
        behind = (along > 0) & (along < 1) & (back > 0) & (back < quay["deep"])
        high = p[behind, 2]
        high = high[high > level + 0.5]
        if len(high):
            return float(np.quantile(high, 0.9)) + 0.05
    return level + 3.0


def quay_frame(start, end, water: float) -> np.ndarray:
    """(4, 4) from a quay's own frame to the world."""
    a, e = np.asarray(start, float)[:2], np.asarray(end, float)[:2]
    d = (e - a) / max(float(np.linalg.norm(e - a)), 1e-9)
    out = np.eye(4)
    # x along the quay, y to the water: on the right-hand side from start to end, so the
    # frame begins at the end
    out[:3, 0], out[:3, 1] = (-d[0], -d[1], 0), (d[1], -d[0], 0)
    out[:3, 3] = (*e, water)
    return out


def _gantry(b: Builder, x: float, z: float, down: bool, trolley: float) -> None:
    """A ship-to-shore crane, its boom over the water or raised."""
    y0, y1, w, portal, boom = -4.2, -34.2, 9.0, z + 15, z + 46
    for s in (-1, 1):
        at = x + s * w
        for y in (y0, y1):
            b.beam((at, y, z + 1.8), (at - s * 1.2, y, boom + 4), 1.35, 1.6, CRANE)
            b.box(at - 4.4, at + 4.4, y - 0.55, y + 0.55, z + 0.35, z + 1.9, CRANE)
        b.beam((at, y0, portal), (at, y1, portal), 1.2, 1.9, CRANE)
        b.beam((at, y1, portal + 1), (at - s * 0.9, y0, boom - 6), 0.8, 0.8, CRANE)
        b.beam((at - s * 1.1, y0, boom + 2), (at - s * 1.1, y1, boom + 2), 1.0, 1.4, CRANE)
    for y in (y0, y1):
        b.beam((x - w, y, portal), (x + w, y, portal), 1.4, 2.0, CRANE)
        b.beam((x - w, y, boom + 2), (x + w, y, boom + 2), 1.2, 1.6, CRANE)
    top = (y0 - 3, boom + 27)
    for s in (-1, 1):
        b.beam((x + s * (w - 1.3), y0, boom + 3), (x + s * 1.5, *top), 0.9, 0.9, CRANE)
        b.beam((x + s * 1.5, *top), (x + s * 3, y1 - 2, boom + 2), 0.55, 0.55, CRANE)
    b.beam((x - 2, *top), (x + 2, *top), 0.9, 0.9, CRANE)
    reach, angle, hinge = 58.0, 0.0 if down else np.radians(78), y0 + 3.5

    def tip(r: float, dz: float = 0.0, dx: float = 0.0):
        y = hinge + r * np.cos(angle) - dz * np.sin(angle)
        return np.array([x + dx, y, boom + r * np.sin(angle) + dz * np.cos(angle)])

    for s in (-1, 1):
        b.beam((x + 3 * s, y1 - 18, boom), (x + 3 * s, hinge, boom), 0.9, 1.9, CRANE)
        b.beam(tip(0, dx=3 * s), tip(reach, dx=3 * s), 0.8, 1.7, CRANE)
        for r in (27.0, 52.0):
            b.beam((x + 1.5 * s, *top), tip(r, 0.8, 3 * s), 0.28, 0.28, CRANE)
    for r in np.arange(4, reach + 1, 9.0):
        b.beam(tip(r, dx=-3), tip(r, dx=3), 0.4, 0.5, CRANE)
    pale = (0.55, 0.54, 0.50)
    b.box(x - 4.2, x + 4.2, y1 - 14, y1 - 2, boom + 1.2, boom + 7, pale, bottom=True)
    y = trolley if down else -18.0
    b.box(x - 2.6, x + 2.6, y - 3, y + 3, boom - 1.9, boom - 1.0, pale, bottom=True)
    b.box(x + 0.6, x + 2.8, y + 3, y + 5.5, boom - 4.6, boom - 1.9, WHITE, "glass", True)
    grab = boom - (13 if down else 9)
    b.box(x - 6.1, x + 6.1, y - 1.1, y + 1.1, grab, grab + 0.7, YELLOW, bottom=True)
    for u in (-2.5, 2.5):
        for v in (-0.9, 0.9):
            b.tube((x + u, y + v, grab + 0.7), (x + 0.8 * u, y + v, boom - 1.9), 0.05, DARK, 5)
    if down:
        b.containers([(x - LONG / 2, y - WIDE / 2, grab - HIGH)])
    for y in (y0 - 2.0, y1 + 2.0):  # floodlights under the portal, red lights on top
        for u in (-5.5, 5.5):
            b.box(x + u - 0.5, x + u + 0.5, y - 0.4, y + 0.4, portal - 1.5, portal - 1.1, FLOOD,
                  "lamp", True)  # fmt: skip
        b.lamp((x, y, portal - 1.6), FLOOD, 8.0, 34.0)
    if down:
        for r in (12.0, 34.0):
            at = tip(r, -1.4)
            b.box(*(v for c in at for v in (c - 0.4, c + 0.4)), FLOOD, "lamp", True)
            b.lamp(at, FLOOD, 8.0, 46.0)
    b.lamp((x, *top), RED, 5.0)
    b.lamp(tip(reach), RED, 4.0)


def _carrier(b: Builder, x: float, y: float, z: float, loaded: bool) -> None:
    """A straddle carrier."""
    c = (0.62, 0.60, 0.56)
    for s in (-1, 1):
        for h, t in ((1, 0.8), (13, 0.8)):
            b.beam((x - 4.5, y + s * 2.1, z + h), (x + 4.5, y + s * 2.1, z + h), 0.65, t, c)
        for u in (-4, 4):
            b.beam((x + u, y + s * 2.1, z + 1), (x + u, y + s * 2.1, z + 13), 0.5, 0.5, c)
        for u in (-3.8, -1.3, 1.3, 3.8):
            b.tube((x + u, y + s * 2.45, z + 0.6), (x + u, y + s * 1.8, z + 0.6), 0.6, DARK, 12)
    for u in (-4, 4):
        b.beam((x + u, y - 2.1, z + 13), (x + u, y + 2.1, z + 13), 0.5, 0.7, c)
    b.box(x - 2, x + 2, y - 2.1, y + 2.1, z + 13.2, z + 14.8, c)
    for u in (-4.6, 4.6):
        b.lamp((x + u, y, z + 12.4), FLOOD, 3.5, 13.0)
    if loaded:
        b.containers([(x - LONG / 2, y - WIDE / 2, z + 4)])


# ======================================================================== land
@dataclass
class Land:
    """The land of a run and beyond it, on a grid of squares seen from above."""

    low: np.ndarray  # x, y of its first point
    cell: float
    height: np.ndarray  # (ny, nx) over the still water level; under it: water
    inside: np.ndarray  # (ny, nx) in the domain
    shore: np.ndarray  # distance to the water [m], below 0 in it
    far: Land | None = None  # what lies past it, with mountains only
    tops: float = 0.0  # how high the mountains are [m]; 0: none

    def at(self, xy: np.ndarray, what: np.ndarray) -> np.ndarray:
        from scipy.ndimage import map_coordinates

        i = (np.asarray(xy, float) - self.low) / self.cell
        return map_coordinates(what, [i[:, 1], i[:, 0]], order=1, mode="nearest")


def _noise(shape, size: float, seed: int) -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    made = gaussian_filter(np.random.default_rng(seed).normal(size=shape), size, mode="reflect")
    return made / max(float(made.std()), 1e-12)


#: the land goes on beyond the domain by this many domain sizes, at most so far [m]
BEYOND, BEYOND_MOST = 3.0, 7000.0
_LAND_CELLS = 1100


def survey(
    bed: np.ndarray, level: float, beyond: bool = True, quays=(), mountains: float = 0.0
) -> Land | None:
    """The land of the ``bed`` (its points), going on beyond the domain as it is at its
    edge, and as land behind the ``quays``; with ``mountains`` so high [m] behind the shore
    (:mod:`lagoonviz.core.mountains`), without them flat with low hills; None for a flume."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    from scipy.spatial import cKDTree

    from lagoonviz.core import mountains as rocky

    p = np.asarray(bed, float)
    p = p[np.isfinite(p).all(1)]
    if not len(p):
        return None
    a, e = p[:, :2].min(0), p[:, :2].max(0)
    extent = float((e - a).max())
    if extent < SMALLEST:
        return None
    around = min(BEYOND * extent, BEYOND_MOST) if beyond else 0.0
    cell = max((extent + 2 * around) / _LAND_CELLS, 2.0)
    low = a - around
    nx, ny = (np.ceil((e - a + 2 * around) / cell).astype(int) + 1).tolist()
    x, y = low[0] + cell * np.arange(nx), low[1] + cell * np.arange(ny)
    gx, gy = np.meshgrid(x, y)
    tree = cKDTree(p[:, :2])
    spacing = float(np.sqrt(np.prod(np.maximum(e - a, 1e-9)) / len(p)))
    off, _ = tree.query(np.column_stack([gx.ravel(), gy.ravel()]), workers=-1)
    off = off.reshape(gx.shape)
    inside = off < max(1.6 * spacing, 0.8 * cell)
    # outside: as at the nearest edge, seen from a place moved about, so the shore winds
    sway = np.minimum(0.45 * off, 420.0)
    size = 260.0 / cell
    if mountains > 0:
        sx, sy = rocky.winding(gx, gy, off)
    else:
        sx = gx + sway * _noise(gx.shape, size, 1) * 0.7
        sy = gy + sway * _noise(gx.shape, size, 2) * 0.7
    _, near = tree.query(np.column_stack([sx.ravel(), sy.ravel()]), workers=-1)
    height = p[near, 2].reshape(gx.shape) - level
    ground = height > 0.3
    smooth = gaussian_filter(np.where(ground, 1.0, 0.0), 2.0)
    ground = np.where(inside, ground, smooth > 0.5)
    level_ground = np.zeros(gx.shape, bool)
    terminal = np.full(gx.shape, np.inf)  # as high as a terminal may let the ground be
    for quay in quays:
        a, b = np.asarray(quay["start"], float), np.asarray(quay["end"], float)
        long = max(float(np.hypot(*(b - a))), 1e-9)
        d = (b - a) / long
        along = (gx - a[0]) * d[0] + (gy - a[1]) * d[1]
        back = (gy - a[1]) * d[0] - (gx - a[0]) * d[1]
        ground |= ~inside & (back > 0) & (along > -0.8 * back) & (along < long + 0.8 * back)
        on = (back > -cell) & (back < quay["deep"] + cell) & (along > -cell) & (along < long + cell)
        terminal[on] = quay_top(quay, bed, level) - level - 0.4
        level_ground |= on
    shore = (distance_transform_edt(ground) - distance_transform_edt(~ground)) * cell
    if mountains > 0:  # without the steps of the squares: its water is seen from above
        shore = np.where(inside, shore, gaussian_filter(shore, 1.4))
        ground = np.where(inside, ground, shore > 0)
    if not ground.any():
        shore[:] = -1e6
    # a slope up from the shore, hills behind it
    hills = np.clip(_noise(gx.shape, 700.0 / cell, 3), -0.6, 2.5) + 0.6
    rise = np.clip((off - 60.0) / 900.0, 0.0, 1.0) * np.clip((shore - 80.0) / 500.0, 0.0, 1.0)
    natural = np.interp(shore, [-60, -8, 4, 16, 60], [-9, -3, 0.6, 3.0, 5.0])
    edge = np.clip(off / 90.0, 0.0, 1.0)  # at the domain: its own height
    hills *= 0.0 if mountains > 0 else 14.0
    outer = np.where(ground, height * (1 - edge) + natural * edge + hills * rise, natural)
    height = np.where(inside, height, np.where(ground, np.maximum(outer, 0.4), outer))
    height = np.where(inside, height, np.minimum(height, terminal))
    land = Land(low, cell, height.astype(np.float32), inside, shore.astype(np.float32))
    if not (beyond and mountains > 0):
        return land
    flat = np.full(gx.shape, np.inf)
    if level_ground.any():
        flat = distance_transform_edt(~level_ground) * cell
    return rocky.raised(land, tree, p[:, 2], level, mountains, off, flat)


#: the land goes on so deep under the water [m], where its end does not show any more
UNDER_WATER = -8.5


def land_beyond(land: Land, level: float, step: int = 2, under: float = 0.25):
    """(points, triangles, normals) of the land outside the domain, going on ``under`` it."""
    h, inside = land.height[::step, ::step], land.inside[::step, ::step]
    ny, nx = h.shape
    cell = land.cell * step
    x, y = land.low[0] + cell * np.arange(nx), land.low[1] + cell * np.arange(ny)
    gx, gy = np.meshgrid(x, y)
    # under the domain's own edge, so there is no gap and none shows
    z = level + np.where(inside, h - under, h)
    top = np.maximum.reduce([h[:-1, :-1], h[1:, :-1], h[:-1, 1:], h[1:, 1:]])
    whole = inside[:-1, :-1] & inside[1:, :-1] & inside[:-1, 1:] & inside[1:, 1:]
    j, i = np.nonzero((top > UNDER_WATER) & ~whole)
    q = np.arange(nx * ny).reshape(ny, nx)
    a, b, c, d = q[j, i], q[j, i + 1], q[j + 1, i + 1], q[j + 1, i]
    triangles = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    if not len(triangles):
        return None
    dy, dx = np.gradient(h, cell)
    n = np.stack([-dx, -dy, np.ones_like(dx)], 2)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    used, triangles = np.unique(triangles, return_inverse=True)
    points = np.stack([gx, gy, z], 2).reshape(-1, 3)[used]
    return (
        points.astype(np.float32),
        triangles.reshape(-1, 3).astype(np.uint32),
        n.reshape(-1, 3)[used].astype(np.float32),
    )


#: at most so many trees and houses
MOST_TREES, MOST_HOUSES = 16000, 900


def _clear_of(xy, keep_off, distance: float) -> np.ndarray:
    from scipy.spatial import cKDTree

    if keep_off is None or not len(keep_off):
        return np.ones(len(xy), bool)
    return cKDTree(keep_off[:, :2]).query(xy, distance_upper_bound=distance)[0] > distance


def _tree_line(tops: float) -> float:
    from lagoonviz.core.mountains import lines

    return max(lines(tops)[0], 60.0)


def _slope(land: Land) -> np.ndarray:
    return np.hypot(*np.gradient(land.height, land.cell))


def trees(land: Land, level: float, keep_off=None, seed: int = 4) -> np.ndarray:
    """(n, 5) trees on the land: x, y, z, height, turn; in woods, rows along the shore
    and single ones, away from ``keep_off`` (points of quays, bodies, structures)."""
    r = np.random.default_rng(seed)
    ny, nx = land.height.shape
    size = np.array([nx - 1, ny - 1]) * land.cell
    middle = land.low + 0.5 * size
    j, i = np.nonzero(land.inside)
    half = 0.5 * land.cell * max(np.ptp(i), np.ptp(j), 1)
    # near the domain more than far from it, where the haze takes them
    n = 90000 if not land.tops else 260000
    reach = half + (0.5 * float(size.max()) - half) * r.random(n) ** 2.2
    reach = np.where(r.random(n) < 0.35, half * np.sqrt(r.random(n)), reach)
    # (on a square, as the domain is)
    side, along = r.integers(0, 4, n), r.uniform(-1, 1, n)
    x = np.where(side < 2, along * reach, np.where(side == 2, reach, -reach))
    y = np.where(side < 2, np.where(side == 0, reach, -reach), along * reach)
    xy = middle + np.column_stack([x, y])
    shore, height = land.at(xy, land.shore), land.at(xy, land.height)
    wood = land.at(xy, _noise(land.height.shape, 95.0 / land.cell, 8))
    likely = np.where(shore < 60, 0.35 + 0.6 * (wood > -0.4), 0.0)  # along the shore
    likely = np.maximum(likely, np.clip((wood - 0.25) * 1.6, 0.0, 0.95))
    likely = np.maximum(likely, 0.03)
    most = MOST_TREES
    if land.tops:  # woods up the slopes to the tree line, none on the cliffs
        most, line = 2 * MOST_TREES, _tree_line(land.tops)
        likely = np.maximum(likely, 0.75 * (wood > -0.9) * np.clip((height - 4) / 20, 0, 1))
        likely *= np.clip((line * (1 + 0.18 * wood) - height) / (0.2 * line), 0, 1)
        likely *= np.clip((1.05 - land.at(xy, _slope(land))) / 0.3, 0, 1)
    keep = (shore > 14) & (height > 1.2) & (r.random(n) < likely)
    keep[keep] &= _clear_of(xy[keep], keep_off, 26.0)
    xy, height = xy[keep][:most], height[keep][:most]
    m = len(xy)
    return np.column_stack(
        [xy, level + height - 0.3, r.triangular(5, 10, 20, m), r.uniform(0, 2 * np.pi, m)]
    ).astype(np.float32)


#: the trees nearest to the results get full crowns, at most so many
NEAR_TREES = 2200


def near_ones(planted: np.ndarray, land: Land) -> np.ndarray:
    """Which trees are near the domain's water: those are seen from close by."""
    j, i = np.nonzero(land.inside & (land.height < 0))
    if not len(i):
        j, i = np.nonzero(land.inside)
    if not len(planted) or not len(i):
        return np.zeros(len(planted), bool)
    from scipy.spatial import cKDTree

    some = slice(None, None, max(len(i) // 20000, 1))
    water = land.low + land.cell * np.column_stack([i[some], j[some]])
    away = cKDTree(water).query(planted[:, :2])[0]
    near = np.zeros(len(planted), bool)
    near[np.argsort(away, kind="stable")[:NEAR_TREES]] = True
    return near


def spruce_places(xy, z, height, r) -> np.ndarray:
    """(n, 5) trees at places: x, y, z, height, turn."""
    turn = r.uniform(0, 2 * np.pi, len(xy))
    return np.column_stack([xy, z, height, turn]).astype(np.float32)


def standing(planted: np.ndarray) -> np.ndarray:
    """(n, 4, 4) frames of trees (n, 5: x, y, z, height, turn), some wider than others."""
    m = np.zeros((len(planted), 4, 4), np.float32)
    turn, high = planted[:, 4], planted[:, 3]
    wide = (0.8 + 0.7 * np.modf(turn * 7.7)[0]) * high
    m[:, 0, 0] = m[:, 1, 1] = np.cos(turn) * wide
    m[:, 1, 0] = np.sin(turn) * wide
    m[:, 0, 1] = -m[:, 1, 0]
    m[:, 2, 2], m[:, 3, 3] = high, 1.0
    m[:, :3, 3] = planted[:, :3]
    return m


def spruce(kind: int = 0, near: bool = False) -> Solids:
    """A spruce of height 1 on the origin: whorls of hanging branches round a trunk."""
    r = np.random.default_rng(60 + kind)
    b = Builder()
    green = np.array(
        [(0.030, 0.062, 0.030), (0.036, 0.070, 0.030), (0.027, 0.055, 0.032)][kind % 3]
    )
    rows, sides = (11, 11) if near else (4, 6)
    for k in range(rows):
        low, high = 0.10 + 0.86 * k / rows, 0.10 + 0.86 * (k + 1.75) / rows
        wide = 0.215 * (1 - k / rows) ** 0.85 + 0.012
        a = np.linspace(0, 2 * np.pi, 2 * sides + 1) + r.uniform(0, 6)
        # the ends of the branches stand out and hang
        out = np.where(np.arange(2 * sides + 1) % 2, 0.62, 1.0) * wide
        lumps = r.uniform(0.82, 1.15, 2 * sides + 1)
        lumps[-1] = lumps[0]
        out *= lumps
        z = low - np.where(np.arange(2 * sides + 1) % 2, 0.0, 0.022)
        rim = np.stack([out * np.cos(a), out * np.sin(a), z], 1)
        top = np.array([0, 0, min(high, 1.0)])
        n = np.stack([np.cos(a), np.sin(a), np.full(len(a), 0.55)], 1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        up = np.broadcast_to((0, 0, 1.0), (2 * sides, 3))
        faces = np.stack([rim[:-1], rim[1:], np.broadcast_to(top, (2 * sides, 3))], 1)
        b.add(faces, green * r.uniform(0.85, 1.15), "leaves", np.stack([n[:-1], n[1:], up], 1))
    b.tube((0, 0, -0.1), (0, 0, 0.3), 0.014, (0.10, 0.075, 0.055), 5)
    return b.solids()


def pine(kind: int = 0, near: bool = True) -> Solids:
    """A pine by the sea, of height 1 on the origin: a bent trunk, and flat tufts of needles
    that the wind has pushed to one side."""
    r = np.random.default_rng(80 + kind)
    b = Builder()
    lean = r.uniform(0.10, 0.26)
    height = np.linspace(-0.08, 0.92, 6)
    bend = lean * np.maximum(height, 0) ** 1.6
    bark = (0.150, 0.085, 0.050)
    for k in range(5):
        p, q = (bend[k], 0, height[k]), (bend[k + 1], 0, height[k + 1])
        b.tube(p, q, 0.028 * (1 - 0.15 * k), bark, 7, 0.028 * (0.85 - 0.15 * k))
    green = np.array(
        [(0.036, 0.062, 0.028), (0.042, 0.068, 0.026), (0.034, 0.056, 0.032)][kind % 3]
    )
    tufts = 9 if near else 5
    for k in range(tufts):
        up = 0.42 + 0.54 * (k + 0.5) / tufts
        turn, out = 2.4 * k + r.uniform(-0.4, 0.4), 0.27 * (1.12 - up) + 0.05
        x = lean * up**1.6 + out * np.cos(turn) + 0.07
        y = out * np.sin(turn)
        size = r.uniform(0.12, 0.19) * (1.25 - 0.5 * up)
        b.tube((lean * up**1.6, 0, up - 0.06), (x, y, up), 0.010, bark, 4, 0.005)
        _tuft(b, r, (x, y, up), size, 0.42 * size, green * r.uniform(0.85, 1.15), (x, y, up - 0.12))
    return b.solids()


def bush(kind: int = 0) -> Solids:
    """A juniper or a willow, 1 high and as wide: some tufts on the ground."""
    r = np.random.default_rng(95 + kind)
    b = Builder()
    green = np.array([(0.050, 0.075, 0.032), (0.085, 0.110, 0.040)][kind % 2])
    for _ in range(5):
        x, y = r.uniform(-0.35, 0.35, 2)
        size = r.uniform(0.30, 0.45)
        _tuft(b, r, (x, y, 0.35), size, 1.2 * size, green * r.uniform(0.85, 1.15), (0, 0, 0))
    return b.solids()


def _tuft(b: Builder, r, at, wide: float, high: float, colour, middle) -> None:
    """A lump of leaves or needles, lit as the crown round ``middle`` is."""
    from scipy.ndimage import zoom

    u, v = np.meshgrid(np.linspace(0, np.pi, 6), np.linspace(0, 2 * np.pi, 9), indexing="ij")
    lumps = zoom(r.normal(size=(4, 5)), (6 / 4, 9 / 5), order=1)
    lumps[:, -1] = lumps[:, 0]
    q = 1 + 0.22 * lumps
    q[0], q[-1] = q[0].mean(), q[-1].mean()
    way = np.stack([np.sin(u) * np.cos(v), np.sin(u) * np.sin(v), np.cos(u)], 2)
    s = np.asarray(at) + q[..., None] * way * (wide, wide, high)
    n = 0.10 * way + (s - np.asarray(middle))
    n /= np.linalg.norm(n, axis=2, keepdims=True)

    def two(f):
        a, c, d, e = (m.reshape(-1, 3) for m in (f[:-1, :-1], f[1:, :-1], f[1:, 1:], f[:-1, 1:]))
        return np.concatenate([np.stack([a, c, d], 1), np.stack([a, d, e], 1)])

    b.add(two(s), colour, "leaves", two(n))


def crown(kind: int = 0, near: bool = False) -> dict[str, Solid]:
    """A tree of height 1 on the origin: a lumpy crown on a trunk; ``near``: one to be
    seen from close by, of many tufts."""
    from scipy.ndimage import zoom

    r = np.random.default_rng(kind)
    b = Builder()
    green = [(0.075, 0.13, 0.035), (0.095, 0.15, 0.045), (0.06, 0.11, 0.04), (0.11, 0.15, 0.04)]
    middle = np.array([0, 0, 0.52])

    def tuft(at, wide: float, high: float, rows: int, sides: int, lumpy: float) -> None:
        u, v = np.linspace(0, np.pi, rows), np.linspace(0, 2 * np.pi, sides)
        u, v = np.meshgrid(u, v, indexing="ij")
        lumps = zoom(r.normal(size=(4, 6)), (rows / 4, sides / 6), order=1)
        lumps[:, -1] = lumps[:, 0]
        q = 1 + lumpy * lumps
        q[0], q[-1] = q[0].mean(), q[-1].mean()
        way = np.stack([np.sin(u) * np.cos(v), np.sin(u) * np.sin(v), np.cos(u)], 2)
        s = np.asarray(at) + q[..., None] * way * (wide, wide, high)
        n = 0.45 * way + (s - middle)  # lit as the crown is, not as each tuft alone
        n /= np.linalg.norm(n, axis=2, keepdims=True)

        def two(w):
            a, c = w[:-1, :-1], w[1:, :-1]
            d, e = w[1:, 1:], w[:-1, 1:]
            a, c, d, e = (m.reshape(-1, 3) for m in (a, c, d, e))
            return np.concatenate([np.stack([a, c, d], 1), np.stack([a, d, e], 1)])

        b.add(two(s), np.array(green[kind % 4]) * r.uniform(0.85, 1.15), "leaves", two(n))

    if near:
        tuft((0, 0, 0.55), 0.29, 0.33, 7, 10, 0.12)
        for k in range(13):
            turn, up = 2.4 * k + r.uniform(-0.3, 0.3), 0.30 + 0.58 * (k + 0.5) / 13
            out = 0.33 * np.sqrt(max(1 - ((up - 0.55) / 0.42) ** 2, 0.02))
            size = r.uniform(0.13, 0.19)
            tuft((out * np.cos(turn), out * np.sin(turn), up), size, 0.85 * size, 5, 7, 0.22)
    else:
        tuft((0, 0, 0.57), 0.42, 0.43, 7, 9, 0.24)
    b.tube((0, 0, -0.1), (0, 0, 0.35), 0.022, (0.10, 0.08, 0.06), 5)
    return b.solids()


_PAINTS = ((0.60, 0.59, 0.56), (0.60, 0.59, 0.56), (0.26, 0.045, 0.030), (0.26, 0.045, 0.030),
           (0.52, 0.36, 0.11), (0.20, 0.24, 0.26), (0.15, 0.10, 0.065))  # fmt: skip


def _windows(b: Builder, a, c, low: float, floors: int, door: bool = False) -> None:
    """Windows in white frames, and a ``door``, in the wall from ``a`` to ``c`` (x, y; its
    outside on the right), the floors 2.6 m high from ``low``."""
    a, c = np.array(a, float), np.array(c, float)
    long = float(np.hypot(*(c - a)))
    along = (c - a) / long
    out = np.array([along[1], -along[0]])
    n = max(int((long - 1.0) / 2.5), 1)

    def pane(middle: float, wide: float, z0: float, z1: float, off: float, colour, detail: str):
        p, q = (a + along * (middle + s * wide / 2) + out * off for s in (-1, 1))
        b.quad((*p, z0), (*q, z0), (*q, z1), (*p, z1), colour, detail)

    white = (0.62, 0.61, 0.57)
    for floor in range(floors):
        z = low + 2.6 * floor
        for k in range(n):
            at = long * (k + 0.5) / n
            if door and floor == 0 and k == n // 2:
                pane(at, 1.25, z + 0.05, z + 2.25, 0.04, white, "paint")
                pane(at, 0.95, z + 0.10, z + 2.10, 0.07, (0.10, 0.13, 0.10), "paint")
                continue
            pane(at, 1.30, z + 0.75, z + 2.15, 0.04, white, "paint")
            for side in (-0.29, 0.29):
                pane(at + side, 0.48, z + 0.86, z + 2.04, 0.07, (0.02, 0.03, 0.035), "pane")


def _house(b: Builder, x: float, y: float, z: float, deeper: float, wide: float, w: float,
           floors: int, wall, roof, steep: float = 0.62) -> None:  # fmt: skip
    """A house ``wide`` by ``w`` metres on a stone cellar ``deeper`` in the slope: boards, or
    plaster, white corners, windows, a door, a roof that stands over, a chimney. It faces
    where the builder's frame turns it to."""
    a = z + deeper + 0.9
    high = 2.6 * floors + 0.15
    b.box(x, x + wide, y, y + w, z - 1.0, a, (0.22, 0.215, 0.205), "stone")
    b.box(x, x + wide, y, y + w, a, a + high, wall, "boards")
    corners = [(x, y), (x + wide, y), (x + wide, y + w), (x, y + w)]
    for u, v in corners:
        b.box(u - 0.09, u + 0.09, v - 0.09, v + 0.09, a, a + high, (0.60, 0.59, 0.55))
    for k in range(4):
        _windows(b, corners[k], corners[(k + 1) % 4], a, floors, door=k == 0)
    e = a + high
    t = e + steep * w
    # the roof stands over the walls, a hand thick
    o, down = 0.45, 0.45 * 2 * steep
    for side in (-1, 1):
        m, edge = y + w / 2, y + w / 2 + side * (w / 2 + o)
        p = [(x - o, edge, e - down), (x + wide + o, edge, e - down)]
        q = [(x + wide + o, m, t), (x - o, m, t)]
        ring = [*p, *q] if side < 0 else [p[1], p[0], q[1], q[0]]
        b.quad(*[(u, v, h + 0.16) for u, v, h in ring], roof, "roof")
        b.quad(*[(u, v, h) for u, v, h in ring[::-1]], np.array(wall) * 0.6)
        b.quad(ring[0], ring[1], (*ring[1][:2], ring[1][2] + 0.16),
               (*ring[0][:2], ring[0][2] + 0.16), (0.55, 0.54, 0.50))  # fmt: skip
        for u in (x - o, x + wide + o):
            b.quad((u, edge, e - down), (u, m, t), (u, m, t + 0.17), (u, edge, e - down + 0.17),
                   (0.55, 0.54, 0.50))  # fmt: skip
    for u in (x, x + wide):
        b.add([(u, y, e), (u, y + w, e), (u, y + w / 2, t)], wall, "boards")
    r = b.random
    u, v = x + wide * r.uniform(0.25, 0.75), y + w * 0.62
    b.box(u - 0.35, u + 0.35, v - 0.35, v + 0.35, e, t + 0.75, (0.23, 0.12, 0.085), "stone")


def _wooden_house(b: Builder, x: float, y: float, z: float, deeper: float) -> None:
    """A painted wooden house with a steep roof, turned any way."""
    r = b.random
    w, wide = r.uniform(6.5, 8.5), r.uniform(8.5, 13.0)
    floors = 2 if r.random() < 0.6 else 1
    if r.random() < 0.12:  # a boathouse, a barn
        wide, floors = 1.5 * wide, 1
    wall = np.array(_PAINTS[r.integers(len(_PAINTS))]) * r.uniform(0.85, 1.05)
    roof = np.array((0.045, 0.045, 0.05) if r.random() < 0.7 else (0.24, 0.09, 0.06))
    with b.turned(x, y, r.uniform(0, 2 * np.pi)):
        _house(b, -wide / 2, -w / 2, z, deeper, wide, w, floors, wall, roof)
        if r.random() < 0.5:
            b.lamp((0.0, -w / 2 - 0.4, z + deeper + 3.4), SODIUM, 3.5)


def cabin(b: Builder, x: float, y: float, z: float, deeper: float) -> None:
    """A small wooden cabin by the sea: one floor, red, white, ochre or tarred, with a turf or
    slate roof."""
    r = b.random
    w, wide = r.uniform(4.2, 5.4), r.uniform(5.5, 8.5)
    wall = np.array(_PAINTS[r.integers(len(_PAINTS))]) * r.uniform(0.85, 1.05)
    roof = [(0.060, 0.062, 0.066), (0.070, 0.085, 0.030), (0.20, 0.080, 0.055)][r.integers(3)]
    with b.turned(x, y, r.uniform(0, 2 * np.pi)):
        _house(b, -wide / 2, -w / 2, z, deeper, wide, w, 1, wall, np.array(roof), 0.42)


def houses(land: Land, level: float, keep_off=None, seed: int = 5) -> dict[str, Solid]:
    """Villages and sheds on the land, a town far behind it."""
    r = np.random.default_rng(seed)
    b = Builder(seed)
    ny, nx = land.height.shape
    size = np.array([nx - 1, ny - 1]) * land.cell
    n = 9000
    xy = land.low + r.random((n, 2)) * size
    shore, height = land.at(xy, land.shore), land.at(xy, land.height)
    town = land.at(xy, _noise(land.height.shape, 260.0 / land.cell, 21))
    keep = (shore > 48) & (height > 1.5) & (r.random(n) < np.clip(0.9 * (town - 0.2), 0.02, 0.9))
    keep[keep] &= _clear_of(xy[keep], keep_off, 60.0)
    if land.tops:  # wooden houses where it is not steep, low down
        n = 40000
        xy = land.low + r.random((n, 2)) * size
        shore, height, slope = (land.at(xy, w) for w in (land.shore, land.height, _slope(land)))
        town = land.at(xy, _noise(land.height.shape, 260.0 / land.cell, 21))
        keep = (shore > 24) & (height > 2.0) & (height < 110) & (slope < 0.34)
        keep &= r.random(n) < np.clip(0.55 * (town + 0.1), 0.03, 0.6)
        keep[keep] &= _clear_of(xy[keep], keep_off, 60.0)
        xy, height, slope = xy[keep], height[keep], slope[keep]
        some = np.sort(r.permutation(len(xy))[:MOST_HOUSES])
        for (x, y), h, s in zip(xy[some], height[some], slope[some], strict=True):
            _wooden_house(b, x, y, level + h - 0.6 - 6.0 * s, 6.0 * s)
        return b.solids()
    xy, height, shore = xy[keep][:MOST_HOUSES], height[keep], shore[keep]
    for (x, y), h, s in zip(xy, height, shore, strict=False):
        z = level + h - 1.0
        if s > 500 and r.random() < 0.55:  # sheds, blocks
            wide, w = r.uniform(25, 110), r.uniform(18, 55)
            high = r.choice([7, 9, 12, 15, 22, 34], p=[0.25, 0.3, 0.22, 0.13, 0.07, 0.03])
            c = np.array((0.42, 0.41, 0.39)) * r.uniform(0.55, 1.15)
            c = c if r.random() < 0.75 else np.array((0.27, 0.14, 0.10))
            b.box(x, x + wide, y, y + w, z, z + high, c, "shed" if high < 14 else "windows")
            b.lamp((x - 1.0, y + 0.5 * w, z + high), SODIUM if high < 14 else FLOOD, 6.0)
            continue
        w, wide, floors = r.uniform(8, 11), r.uniform(10, 20), int(r.integers(1, 3))
        wall = np.array((0.62, 0.60, 0.55)) * r.uniform(0.75, 1.05)
        wall = wall if r.random() < 0.55 else np.array((0.30, 0.115, 0.075)) * r.uniform(0.7, 1.1)
        roof = np.array((0.30, 0.11, 0.07)) * r.uniform(0.6, 1.1)
        roof = roof if r.random() < 0.6 else np.array((0.10, 0.10, 0.11))
        with b.turned(x, y, r.choice((0.0, np.pi / 2)) + r.normal(0, 0.25)):
            _house(b, -wide / 2, -w / 2, z, 0.2, wide, w, floors, wall, roof, 0.50)
        if r.random() < 0.45:  # a street lamp
            b.lamp((x - 5.0, y - 5.0, z + 7.5), SODIUM, 5.0)
    return b.solids()
