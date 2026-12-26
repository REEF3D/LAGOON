# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Shots that suit the open case, found from its results: the one-click film.

:func:`scout` looks through some outputs of the run: how large the water is, which way the
open sea lies, what stands in it, where and when the highest wave is, whether the water
rises. :func:`moves` turns that into shots (:mod:`lagoonviz.core.shots`): an overview, a
flight along the structure or the shore, a view from low at the water, a close-up of the
largest wave, one beside a body that moves, and back out. The camera stays over the ground,
the structures and the crests. A flood on land, far above the still water, is filmed where it
runs through the town, over the drawn roofs, from the side where the land is low. They are
ordinary shots: each can be changed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lagoonviz.core.follow import looking

#: at most so many outputs are read
OUTPUTS = 48
#: a shot is so long in the film [s]
LONG = 6.0
#: the angle of view up and down [degrees]
FOV = 40.0
#: a run in which so much more of the ground is wet at its end is a flood
FLOODS = 1.15


@dataclass
class Facts:
    """What there is to film. Places in the model's coordinates [m]."""

    low: np.ndarray  # of the water: x, y
    high: np.ndarray
    level: float  # of the still water
    crest: float  # the highest water over the level
    times: tuple[float, float]  # the run's
    sea: np.ndarray  # (2,) towards the open sea
    line: np.ndarray  # (2, 2) the ends of what the camera flies along
    top: float  # how high that stands
    stands: bool = False  # a structure (else the shore, or nothing)
    wave: np.ndarray | None = None  # (3,) where the largest wave is
    wave_time: float = 0.0
    body: str = ""  # an item that moves
    floods: bool = False
    speed: float = 1.0  # times the real speed, of a smooth film
    ground: list = field(default_factory=list)  # (points (n, 3)) the camera stays over
    #: the water of a flood on land (points (n, 3)), whose level goes with the ground
    water: np.ndarray | None = None

    @property
    def extent(self) -> float:
        return float(np.max(self.high - self.low))

    @property
    def middle(self) -> np.ndarray:
        return 0.5 * (self.low + self.high)


def _items(session, kinds) -> list[str]:
    scene, data = session.scene, session.data
    out = []
    for item_id in data.data_items():
        item, case = scene.get(item_id), data.case_item(item_id)
        if item.kind in kinds and item.visible and (case is None or case.visible):
            out.append(item_id)
    return out


def _points(session, item_id: str, time: float):
    """(points as drawn, mesh) of an item at a time; (None, None) without any."""
    try:
        mesh = session.data.load(item_id, time)
    except (OSError, ValueError, KeyError):
        return None, None
    if mesh is None or not mesh.n_points:
        return None, None
    points = np.asarray(session.data.placed(item_id, mesh.points), float)
    ok = np.isfinite(points).all(axis=1)
    return (points, mesh) if ok.any() else (None, None)


def _roofed(session, bed: np.ndarray, level: float) -> np.ndarray:
    """The bed with the roofs that are drawn on its buildings, where they are."""
    from lagoonviz.core import buildings

    return buildings.roofed(bed, level) if _houses_drawn(session) else bed


def _houses_drawn(session) -> bool:
    from lagoonviz.core.looks import sea_options

    return any(sea_options(session.scene.sea_look, k)["buildings"] for k in ("sea", "harbour"))


def _without_houses(session, item_id: str, points, mesh, bed, level: float):
    """(the points of an item of solids that are no houses, points on the roofs of the houses
    drawn for the others)."""
    from lagoonviz.core import buildings, solid_buildings

    item = session.scene.get(item_id)
    none = points, np.zeros((0, 3))
    if bed is None or item.kind != "structure" or not _houses_drawn(session):
        return none
    if session.data.exaggeration(item_id) != 1.0 or not len(mesh.triangles):
        return none
    land = buildings.level_ground(bed, level)
    found, blocks = solid_buildings.find(points, mesh.triangles, land, level)
    if not found:
        return none
    roofs = []
    for house in found:
        at = solid_buildings.places([house], 1.5)
        roofs.append(np.column_stack([at, np.full(len(at), house.top + buildings.rise(house))]))
    return solid_buildings.bare(points, mesh.triangles, blocks), np.concatenate(roofs)


def _thinned(points: np.ndarray, most: int = 60000) -> np.ndarray:
    points = points[np.isfinite(points).all(axis=1)]
    return points[:: max(len(points) // most, 1)]


def _along(points: np.ndarray) -> np.ndarray:
    """The ends (2, 2) of a group of points, along its longest way."""
    xy = points[:, :2]
    middle = np.median(xy, axis=0)
    _, _, ways = np.linalg.svd(xy[:: max(len(xy) // 4000, 1)] - middle, full_matrices=False)
    share = (xy - middle) @ ways[0]
    low, high = np.quantile(share, (0.03, 0.97))
    return np.stack([middle + low * ways[0], middle + high * ways[0]])


def _alone(session, item_id: str, points) -> bool:
    """Whether a bodies item is one body, or a few: beside one of a marina full of boats the
    others stand before the camera."""
    from lagoonviz.core.follow import Follower

    try:
        long = Follower(session, item_id).length
    except (OSError, ValueError, KeyError):
        return False
    return points is not None and float(np.ptp(points[:, :2], axis=0).max()) < 4.0 * long


def scout(session) -> Facts | None:
    """What there is to film in the open case; None without water."""
    from scipy.ndimage import gaussian_filter

    from lagoonviz.core.playback import fitting_speed

    data = session.data
    seas = _items(session, ("free_surface", "amr"))
    all_times = np.asarray(data.timeline()[0], float)
    if not seas or not len(all_times):
        return None
    item = seas[0]
    first, last = float(all_times[0]), float(all_times[-1])
    chosen = all_times[np.unique(np.linspace(0, len(all_times) - 1, OUTPUTS).astype(int))]
    found, wets, spread, crest, level, box = [], [], [], 0.0, None, None
    for time in chosen:
        points, mesh = _points(session, item, float(time))
        if points is None:
            continue
        ok = np.isfinite(points).all(axis=1)
        wet = mesh.point_data.get("wetdry")
        if wet is not None and np.ndim(wet) == 1 and len(wet) == len(points):
            ok &= np.nan_to_num(np.asarray(wet)) >= 0.5
        if not ok.any():
            continue
        if level is None:
            # (where it is dry a run writes what it likes)
            eta = mesh.point_data.get("eta")
            still = points[:, 2]
            if eta is not None and np.ndim(eta) == 1 and data.exaggeration(item) == 1.0:
                still = still - np.asarray(eta, float)
            level = float(np.nanmedian(still[ok]))
        p = points[ok]
        low, high = p[:, :2].min(axis=0), p[:, :2].max(axis=0)
        box = (low, high) if box is None else (np.minimum(box[0], low), np.maximum(box[1], high))
        if not wets or ok.sum() >= max(wets):
            most_water = p
        wets.append(int(ok.sum()))
        crest = max(crest, float(np.quantile(p[:, 2], 0.999)) - level)
        spread.append(float(np.std(p[:, 2])))
        # where a wave stands out over the water around it
        cell = max(float((high - low).max()) / 140.0, 1e-9)
        ij = np.floor((p[:, :2] - low) / cell).astype(int)
        shape = tuple(ij.max(axis=0) + 1)
        z, n = np.zeros(shape), np.zeros(shape)
        np.add.at(z, (ij[:, 0], ij[:, 1]), p[:, 2] - level)
        np.add.at(n, (ij[:, 0], ij[:, 1]), 1.0)
        there = gaussian_filter((n > 0) * 1.0, 6.0)
        z = np.where(n > 0, z / np.maximum(n, 1), 0.0)
        out = np.where(n > 0, z - gaussian_filter(z, 6.0) / np.maximum(there, 0.2), 0.0)
        edge = np.minimum.reduce(np.meshgrid(*(np.minimum(np.arange(k), k - 1 - np.arange(k))
                                               for k in shape), indexing="ij"))  # fmt: skip
        out = out * np.clip((edge - 2) / 12.0, 0.0, 1.0)  # (not at the domain's edge)
        k = np.unravel_index(int(np.argmax(out)), shape)
        found.append((float(out[k]), float(time), low + cell * (np.array(k) + 0.5), float(z[k])))
    if box is None or not found:
        return None
    # (outputs without water, at the start of some runs, are not filmed)
    first, last = found[0][1], found[-1][1]
    low, high = box
    middle = 0.5 * (low + high)
    facts = Facts(low, high, level, max(crest, 0.0), (first, last), np.array([-1.0, 0.0]),
                  np.stack([middle, middle]), level)  # fmt: skip
    facts.speed = fitting_speed(data.output_interval(), last - first) if last > first else 1.0
    # (after the start, and with room for a shot around it)
    before, after = first + 0.15 * (last - first), last - 0.5 * LONG * facts.speed
    most = max([f for f in found if before <= f[1] <= after] or found, key=lambda f: f[0])
    waves = 4.0 * float(np.median(spread))
    if most[0] > 0.15 * max(waves, 1e-9) and most[0] > 1e-4 * facts.extent:
        facts.wave = np.array([*most[2], level + most[3]])
        facts.wave_time = most[1]
    facts.floods = len(wets) > 2 and wets[-1] > FLOODS * wets[0]
    # what stands in the water, and the bed
    beds = [_points(session, i, last)[0] for i in _items(session, ("bathymetry",))]
    whole = max((b for b in beds if b is not None), key=len, default=None)
    beds = [_thinned(_roofed(session, b, level)) for b in beds if b is not None]
    solid, roofs = [], []
    for i in _items(session, ("structure", "body", "moving", "dem")):
        p, mesh = _points(session, i, first)
        if p is not None:
            p, over = _without_houses(session, i, p, mesh, whole, level)
            solid += [(i, _thinned(p))] if len(p) else []
            roofs += [over] if len(over) else []
    facts.ground = beds + [p for _, p in solid] + roofs
    land = None
    if beds:
        bed = beds[0]
        deep = np.maximum(level - bed[:, 2], 0.0)
        if deep.sum() > 0 and np.ptp(deep) > 0.1 * deep.max():
            weight = (deep / deep.max()) ** 3
            deepest = (bed[:, :2] * weight[:, None]).sum(axis=0) / weight.sum()
            way = deepest - middle
            if np.hypot(*way) > 0.03 * facts.extent:
                facts.sea = way / np.hypot(*way)
        up = bed[:, 2] - level
        shore = bed[(up > 0) & (up < max(0.6 * crest, 0.02 * deep.max()))]
        land = shore if len(shore) > 30 else None
    reach = [(float(np.max(np.ptp(p[:, :2], axis=0))), i, p) for i, p in solid]
    if reach:
        long, _, p = max(reach, key=lambda r: r[0])
        facts.line, facts.top, facts.stands = _along(p), float(np.quantile(p[:, 2], 0.98)), True
    elif land is not None:
        facts.line, facts.top = _along(land), float(level)
    else:
        side = 0.3 * facts.extent * np.array([-facts.sea[1], facts.sea[0]])
        facts.line = np.stack([middle - side, middle + side])
    if facts.floods and whole is not None:
        _on_land(facts, most_water, whole, np.concatenate(roofs) if roofs else None)
    moving = session.bodies_to_follow()
    facts.body = next((i for i in moving if _alone(session, i, dict(solid).get(i))), "")
    return facts


def _on_land(facts: Facts, water, bed, roofs) -> None:
    """A flood far above the still water (a river's, a dam break's): the film keeps to where it
    is highest up, by the town if there is one, and looks from where the land is low."""
    z = bed[np.isfinite(bed).all(axis=1)]
    if not np.quantile(z[:, 2], 0.03) > facts.level or len(water) < 30:
        return
    facts.water = _thinned(water)
    near = facts.water
    if roofs is not None:
        low, high = np.quantile(roofs[:, :2], (0.02, 0.98), axis=0)
        there = ((near[:, :2] > low - 15.0) & (near[:, :2] < high + 15.0)).all(axis=1)
        near = near[there] if there.sum() > 30 else near
    facts.line = _along(near)
    facts.level = float(np.median(near[:, 2]))
    facts.crest = float(np.clip(np.quantile(near[:, 2], 0.9) - facts.level, 0.3, 1.5))
    facts.top, facts.wave = facts.level, None
    if roofs is not None:
        facts.top = max(float(np.quantile(roofs[:, 2], 0.9)), facts.level)
    middle = facts.line.mean(axis=0)
    best = None
    for turn in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        way = np.array([np.cos(turn), np.sin(turn)])
        d = z[:, :2] - middle
        out = d @ way
        beside = z[(out > 0.1 * facts.extent) & (np.abs(d @ (-way[1], way[0])) < 0.4 * out)]
        high = float(np.quantile(beside[:, 2], 0.95)) if len(beside) > 10 else np.inf
        if best is None or high < best[0]:
            best = high, way
    facts.sea = best[1]


class _Camera:
    """Camera states that stay over what there is."""

    def __init__(self, facts: Facts) -> None:
        from lagoonviz.core.shoreline import Heights

        self.facts = facts
        self.heights = [(Heights(), p) for p in facts.ground if len(p) > 3]
        self.margin = max(0.35 * facts.crest, 0.004 * facts.extent)
        if facts.water is not None:
            from scipy.spatial import cKDTree

            self.water = cKDTree(facts.water[:, :2])

    def solid(self, xy) -> np.ndarray:
        """How high the ground or what stands on it is at places, -inf where nothing is."""
        xy = np.atleast_2d(np.asarray(xy, float))
        out = np.full(len(xy), -np.inf)
        for look, points in self.heights:
            box = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
            near = ((xy > box[0]) & (xy < box[1])).all(axis=1)
            if near.any():
                out[near] = np.maximum(out[near], look(points, xy[near]))
        return out

    def over(self, xy) -> np.ndarray:
        """The height the camera stays over at places."""
        facts = self.facts
        water = facts.level + facts.crest
        if facts.water is not None:  # (as high as it is there)
            away, near = self.water.query(np.atleast_2d(np.asarray(xy, float)))
            there = away < 0.05 * facts.extent
            water = np.where(there, facts.water[near, 2] + 0.3, -np.inf)
        return np.maximum(self.solid(xy), water) + self.margin

    def wet(self, xy) -> np.ndarray:
        """Whether there is water at places."""
        if self.facts.water is None:
            return self.solid(xy) < self.facts.level
        return self.water.query(xy)[0] < 0.012 * self.facts.extent

    def side(self, target, away: float, wanted) -> np.ndarray:
        """The way (2,) from ``target`` to a camera ``away`` from it with water before it, as
        near to ``wanted`` as there is."""
        wanted = np.asarray(wanted, float) / max(np.hypot(*wanted), 1e-9)
        facts = self.facts
        best, most = wanted, -np.inf
        for turn in np.linspace(0, 2 * np.pi, 24, endpoint=False):
            c, s = np.cos(turn), np.sin(turn)
            way = np.array([c * wanted[0] - s * wanted[1], s * wanted[0] + c * wanted[1]])
            places = np.asarray(target)[:2] + way * (away * np.linspace(0.35, 1.0, 9))[:, None]
            inside = ((places > facts.low) & (places < facts.high)).all(axis=1)
            wet = self.wet(places)
            score = float(np.mean(wet * np.where(inside, 1.0, 0.75))) + 0.30 * c
            if score > most + 1e-9:
                best, most = way, score
        return best

    def state(self, eye, at) -> dict:
        away = float(np.linalg.norm(np.asarray(at, float) - eye))
        return {
            "position": [float(v) for v in eye],
            "rotation": looking(eye, at),
            "reference_up": [0.0, 0.0, 1.0],
            "fov": FOV,
            "zoom": 1.0,
            "width": away,
            "height": away,
            "depth": away,
            "maintain_aspect": True,
        }

    def way(self, eye0, at0, eye1, at1) -> tuple[dict, dict]:
        """The camera's two ends, lifted where the way would go through something or the
        ground hides what it looks at."""
        eye0, eye1, at0, at1 = (np.array(v, float) for v in (eye0, eye1, at0, at1))
        s = np.linspace(0, 1, 61)[:, None]
        path = eye0 + s * (eye1 - eye0)
        lift = float(np.max(self.over(path[:, :2]) - path[:, 2]))
        if lift > 0:
            eye0[2], eye1[2] = eye0[2] + lift, eye1[2] + lift
        for eye, at in ((eye0, at0), (eye1, at1)):
            part = np.linspace(0.05, 0.7, 40)[:, None]
            ray = eye + part * (at - eye)
            need = (self.over(ray[:, :2]) - self.margin - ray[:, 2]) / (1.0 - part[:, 0])
            if need.max() > 0:
                eye[2] += float(need.max())
        return self.state(eye0, at0), self.state(eye1, at1)


def moves(facts: Facts, long: float = LONG) -> list[dict]:
    """The shots of a film of the case, in the order they are shown."""
    first, last = facts.times
    run = last - first
    if run <= 0:
        return []
    camera = _Camera(facts)
    extent, level, sea = facts.extent, facts.level, facts.sea
    side = np.array([-sea[1], sea[0]])
    speed = min(facts.speed, run / long)
    out: list[dict] = []

    def shot(name: str, share: float, ends, fast: float = 1.0, centre=None, **more) -> None:
        part = min(long * speed * fast, run)
        start = first + share * (run - part) if centre is None else centre - 0.55 * part
        start = min(max(start, first), last - part)
        out.append(
            {"name": name, "start": start, "end": start + part, "speed": part / long,
             "view": ends[0], "to": ends[1], "fade": 0.0} | more
        )  # fmt: skip

    def at(xy, z: float) -> np.ndarray:
        return np.array([*xy, z])

    middle = facts.middle
    # from the open sea and to one side, slowly nearer
    way = sea + 0.75 * side
    way /= np.hypot(*way)
    other = sea + 0.35 * side
    other /= np.hypot(*other)
    centre_ = at(middle, level)
    far = at(middle + 1.25 * extent * way, level + 0.37 * extent)
    nearer = at(middle + 0.95 * extent * other, level + 0.25 * extent)
    whole = run / (long * speed) if facts.floods else 1.0  # (all of a flood)
    shot("Overview", 0.25, camera.way(far, centre_, nearer, centre_), fast=whole)
    # low over the water, towards what stands there
    a, b = facts.line
    middle_of_it = 0.5 * (a + b)
    target = at(middle_of_it, level)
    away = np.clip(0.30 * extent, 6.0 * max(facts.crest, 1e-3 * extent), 0.45 * extent)
    low = level + facts.crest + 1.2 * camera.margin
    from_ = camera.side(middle_of_it, away, sea + 0.25 * side)
    across = np.array([-from_[1], from_[0]])
    begin = at(middle_of_it + away * (from_ + 0.12 * across), low)
    end = at(middle_of_it + 0.62 * away * (from_ - 0.08 * across), low)
    shot("Low at the water", 0.45, camera.way(begin, target, end, target))
    # along the structure or the shore, on its sea side
    length = float(np.hypot(*(b - a)))
    if length > 0.05 * extent:
        d = (b - a) / length
        off_ = np.array([-d[1], d[0]])
        off_ = off_ if off_ @ sea >= 0 else -off_
        off = np.clip(0.42 * length, 0.05 * extent, 0.20 * extent)
        up = max(facts.top - level, 0.0) + 0.45 * off
        eyes = [
            at(p + off * off_, level + up) for p in (a - 0.10 * length * d, b - 0.45 * length * d)
        ]
        ahead = 0.45 * length * d - 1.0 * off * off_
        ats = [at(eye[:2] + ahead, level) for eye in eyes]
        name = "Along the structure" if facts.stands else "Along the shore"
        name = name if facts.water is None else "Along the flood"
        shot(name, 0.65, camera.way(eyes[0], ats[0], eyes[1], ats[1]))
    # the largest wave from near
    focus = target
    if facts.wave is not None:
        near = np.clip(9.0 * max(facts.crest, 1e-3 * extent), 0.05 * extent, 0.22 * extent)
        here = facts.wave[:2]
        focus = at(here, level)
        spot = at(here, level + 0.4 * facts.crest)
        from_ = camera.side(here, near, 0.35 * sea + 0.95 * side)
        across = np.array([-from_[1], from_[0]])
        begin = at(here + near * (from_ - 0.10 * across), low + 0.20 * near)
        end = at(here + 0.62 * near * (from_ + 0.12 * across), low + 0.10 * near)
        ends = camera.way(begin, spot, end, spot)
        shot("The largest wave", 0.5, ends, centre=facts.wave_time)
    if facts.body:
        eye = at(middle_of_it + 0.2 * extent * from_, low)
        beside = camera.way(eye, target, eye, target)[0]
        follow = {"item": facts.body, "mount": "side"}
        shot("With the body", 0.7, (beside, None), follow=follow)
    # and out
    begin = at(focus[:2] + 0.40 * extent * other, level + 0.16 * extent)
    end = at(middle + 1.35 * extent * other, level + 0.42 * extent)
    shot("Back out", 1.0, camera.way(begin, focus, end, centre_))
    out[0]["fade"] = out[-1]["fade"] = 0.6
    return out


def suggest(session, long: float = LONG) -> list[dict]:
    """The shots of a film of the open case (:meth:`Session.suggest_shots`)."""
    facts = scout(session)
    return [] if facts is None else moves(facts, long)
