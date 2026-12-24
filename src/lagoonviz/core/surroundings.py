# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The real surroundings of a case for the Harbour and Sea looks, from map data.

For a case with a georeference: water, woods, roads and buildings from OpenStreetMap (asked
through its Overpass service) and the land's heights from the Copernicus model GLO-30. They
stand where :mod:`lagoonviz.core.scenery` otherwise makes land, trees and houses up; the
domain keeps the bed of the run. What a service does not send is made up as before, and
:attr:`Map.report` says what came from where.

Each answer is downloaded once and kept in LAGOON's cache, so a film needs no network later.
The terms of both ask for their names on a picture (:attr:`Map.credits`): films and the
exported picture carry them.

A map picture, not a survey: buildings are blocks as high as OpenStreetMap says (or as is
usual for their kind), heights are those of a 30 m grid.
"""

from __future__ import annotations

import json
import logging
import math
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger("lagoon.surroundings")

OVERPASS = "https://overpass-api.de/api/interpreter"
OSM_CREDIT = "© OpenStreetMap contributors (ODbL)"
#: buildings and roads are asked for so far beyond the domain [m], water and woods this far
NEAR, FAR = 2500.0, 7000.0
#: at most so many buildings, the nearest ones
MOST_BUILDINGS = 7000

_ROADS = {
    "motorway": 22.0,
    "trunk": 16.0,
    "primary": 12.0,
    "secondary": 10.0,
    "tertiary": 8.0,
    "unclassified": 6.5,
    "residential": 6.0,
}
_WOODS = ("forest", "wood", "orchard", "cemetery", "allotments", "park", "scrub")
#: how much of such a place trees stand on
_SHADE = {"forest": 0.95, "wood": 0.95, "scrub": 0.5, "orchard": 0.5, "park": 0.35}
#: usual heights [m] by kind of building
_HEIGHTS = {
    "house": 7.0,
    "detached": 7.0,
    "semidetached_house": 7.0,
    "terrace": 8.0,
    "residential": 10.0,
    "apartments": 14.0,
    "office": 16.0,
    "commercial": 12.0,
    "industrial": 10.0,
    "warehouse": 11.0,
    "hangar": 14.0,
    "retail": 7.0,
    "church": 16.0,
    "school": 10.0,
    "garage": 3.0,
    "garages": 3.0,
    "shed": 3.0,
    "roof": 5.0,
}
_SHEDS = ("industrial", "warehouse", "hangar", "retail", "roof", "farm_auxiliary", "barn")
_SMALL = ("house", "detached", "semidetached_house", "terrace", "bungalow", "farm", "yes")


@dataclass
class Building:
    """A building's outline in model coordinates (n, 2), not closed; how high; its kind."""

    outline: np.ndarray
    height: float
    kind: str


@dataclass
class Map:
    """What is known of the land around a case, in model coordinates."""

    water: list = field(default_factory=list)  # (outer rings, inner rings)
    woods: list = field(default_factory=list)  # (outer rings, inner rings, share of trees)
    buildings: list[Building] = field(default_factory=list)
    roads: list = field(default_factory=list)  # (points, width)
    trees: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    #: gives the land's heights (model z) at x and y of a grid (len(y), len(x)); NaN: none
    heights: object = None
    credits: list[str] = field(default_factory=list)
    report: str = ""

    def __bool__(self) -> bool:
        return bool(self.water or self.buildings or self.woods or self.heights is not None)


# ======================================================================== OpenStreetMap
def overpass_query(near, far) -> str:
    """What to ask: buildings, roads and trees in ``near``, water and woods in ``far`` (each
    south, west, north, east)."""
    n, f = (",".join(f"{v:.5f}" for v in box) for box in (near, far))
    roads = "|".join(_ROADS)
    woods = "|".join(_WOODS)
    return (
        "[out:json][timeout:90];("
        f'way["building"]({n});relation["building"]({n});'
        f'way["highway"~"^({roads})(_link)?$"]({n});node["natural"="tree"]({n});'
        f'way["natural"~"^(water|wood|scrub)$"]({f});relation["natural"~"^(water|wood)$"]({f});'
        f'way["waterway"="riverbank"]({f});relation["waterway"="riverbank"]({f});'
        f'way["landuse"~"^({woods}|basin)$"]({f});relation["landuse"~"^({woods})$"]({f});'
        f'way["leisure"="park"]({f});'
        ");out geom;"
    )


def _fetch(url: str) -> bytes:
    from lagoonviz.core.geo.tiles import http_fetch

    return http_fetch(url, timeout=120.0)


def _is_answer(data: bytes) -> None:
    try:
        ok = "elements" in json.loads(data)
    except ValueError:
        ok = False
    if not ok:
        raise OSError(f"OpenStreetMap sent no map: {data[:200].decode('utf-8', 'replace')}")


def _rings(parts: list[np.ndarray]) -> list[np.ndarray]:
    """Closed rings of ways that run end to end, in any order and direction."""
    left = [np.asarray(p, float) for p in parts if len(p) > 1]
    rings = []
    while left:
        ring = left.pop(0)
        while not np.allclose(ring[0], ring[-1], atol=1e-7):
            for k, other in enumerate(left):
                if np.allclose(other[0], ring[-1], atol=1e-7):
                    ring = np.concatenate([ring, other[1:]])
                elif np.allclose(other[-1], ring[-1], atol=1e-7):
                    ring = np.concatenate([ring, other[::-1][1:]])
                else:
                    continue
                del left[k]
                break
            else:
                break  # (cut off at the edge of the area: closed by a straight line)
        if len(ring) > 3:
            rings.append(ring[:-1] if np.allclose(ring[0], ring[-1], atol=1e-7) else ring)
        elif len(ring) == 3:
            rings.append(ring)
    return rings


def _number(text) -> float | None:
    found = re.match(r"\s*(\d+(?:[.,]\d+)?)", str(text or ""))
    return float(found[1].replace(",", ".")) if found else None


def building_height(tags: dict) -> float:
    """How high a building is: as it says, by its storeys, or as is usual for its kind."""
    height = _number(tags.get("height") or tags.get("building:height"))
    if height is None:
        levels = _number(tags.get("building:levels"))
        height = 3.1 * levels + 1.5 if levels else _HEIGHTS.get(tags.get("building"), 8.0)
    return float(np.clip(height, 2.5, 400.0))


def read_osm(elements: list[dict], to_model) -> Map:
    """The map of what Overpass sent (``out geom``); ``to_model``: longitudes and latitudes to
    x and y."""

    def points(geometry) -> np.ndarray:
        geometry = [g for g in geometry or () if g]
        if not geometry:
            return np.zeros((0, 2))
        x, y = to_model(
            np.array([g["lon"] for g in geometry]), np.array([g["lat"] for g in geometry])
        )
        return np.column_stack([x, y])

    out, trees = Map(), []
    for e in elements:
        tags = e.get("tags") or {}
        if e["type"] == "node":
            if tags.get("natural") == "tree":
                trees.append((e["lon"], e["lat"]))
            continue
        if e["type"] == "way":
            line = points(e.get("geometry"))
            outer, inner = ([line[:-1]] if _closed(line) else []), []
        else:
            line = np.zeros((0, 2))
            members = [m for m in e.get("members") or () if m.get("type", "way") == "way"]
            outer = _rings([points(m.get("geometry")) for m in members if m["role"] != "inner"])
            inner = _rings([points(m.get("geometry")) for m in members if m["role"] == "inner"])
        kind = tags.get("natural") or tags.get("landuse") or tags.get("leisure") or ""
        road = str(tags.get("highway", "")).removesuffix("_link")
        if tags.get("building") and tags["building"] not in ("no", "ship"):
            if tags.get("location") == "underground":
                continue
            for ring in outer:
                out.buildings.append(Building(ring, building_height(tags), tags["building"]))
        elif road in _ROADS and len(line) > 1:
            if tags.get("tunnel") in (None, "no"):
                out.roads.append((line, _number(tags.get("width")) or _ROADS[road]))
        elif outer and (kind in ("water", "basin") or tags.get("waterway") == "riverbank"):
            if tags.get("intermittent") != "yes":
                out.water.append((outer, inner))
        elif outer and kind in _WOODS:
            out.woods.append((outer, inner, _SHADE.get(kind, 0.25)))
    if trees:
        out.trees = np.column_stack(to_model(*np.array(trees, float).T))
    return out


def _closed(line: np.ndarray) -> bool:
    return len(line) > 3 and np.allclose(line[0], line[-1], atol=1e-6)


# ======================================================================== getting it
def load(georef, box, fetch=None, heights: bool = True) -> Map:
    """The map around a model rectangle ``box`` (x0, x1, y0, y1), from the cache or else the
    services. An empty map, with the reason in its ``report``, where neither has it."""
    from lagoonviz.core.geo import download
    from lagoonviz.core.geo.basemap import warp
    from lagoonviz.core.geo.crs import transformer

    fetch = fetch or _fetch
    x0, x1, y0, y1 = box
    said, out = [], Map()

    def around(by: float) -> tuple:
        lon0, lat0, lon1, lat1 = download._world_box(
            georef, (x0 - by, x1 + by, y0 - by, y1 + by), "EPSG:4326", pad=0.0
        )
        return lat0, lon0, lat1, lon1

    try:
        url = OVERPASS + "?data=" + urllib.parse.quote(overpass_query(around(NEAR), around(FAR)))
        path = download._cached(url, ".json", fetch, "OpenStreetMap", _is_answer)
        inverse = transformer("EPSG:4326", georef.crs)

        def to_model(lon, lat):
            return georef.to_model(*inverse(lon, lat))

        if path is not None:
            out = read_osm(json.loads(path.read_bytes())["elements"], to_model)
        n = len(out.buildings)
        if out:
            out.credits.append(OSM_CREDIT)
            said.append(f"OpenStreetMap: {n} building{'' if n == 1 else 's'}, water, woods, roads")
    except (OSError, ValueError, KeyError) as error:
        said.append(f"OpenStreetMap not reached ({error})")
    if heights:
        far = (x0 - FAR, x1 + FAR, y0 - FAR, y1 + FAR)
        try:
            images = download.download_all("copernicus", georef, far, 30.0, fetch, land_only=False)
            if images:

                def at(xs, ys):
                    z = np.full((len(ys), len(xs)), np.nan)
                    for image in images:
                        found = warp(image, georef, xs, ys)
                        z = np.where(np.isfinite(z), z, found)
                    return z

                out.heights = at
                out.credits.append(download.SOURCES["copernicus"].attribution)
                said.append("Copernicus: heights of the land")
        except (OSError, ValueError) as error:
            said.append(f"Copernicus heights not reached ({error})")
    out.report = "; ".join(said)
    if not out:
        log.warning("no map data for the surroundings: %s", out.report)
    return out


# ======================================================================== onto the land
def mask(shape, low, cell: float, areas) -> np.ndarray:
    """(ny, nx) the share of each cell of a grid (its first point ``low``) inside areas, each
    with its outer and inner rings and, if it has one, a share of its own."""
    from PIL import Image, ImageDraw

    ny, nx = shape
    out = np.zeros(shape, np.float32)
    for area in areas:
        outer, inner = area[0], area[1]
        share = area[2] if len(area) > 2 else 1.0
        picture = None
        for rings, value in ((outer, 1), (inner, 0)):
            for ring in rings:
                at = (np.asarray(ring) - low) / cell
                if at[:, 0].max() < 0 or at[:, 1].max() < 0 or len(at) < 3:
                    continue
                if at[:, 0].min() > nx or at[:, 1].min() > ny:
                    continue
                if picture is None:
                    picture = Image.new("L", (nx, ny))
                    draw = ImageDraw.Draw(picture)
                draw.polygon([tuple(map(float, p)) for p in at], fill=value)
        if picture is not None:
            out = np.maximum(out, share * np.asarray(picture, np.float32))
    return out


def on_land(found: Map, land, level: float, quays=()):
    """The land as the map has it: ``land`` (:class:`lagoonviz.core.scenery.Land`) with the
    map's water and heights outside the domain."""
    from dataclasses import replace

    from scipy.ndimage import distance_transform_edt, gaussian_filter, minimum_filter

    ny, nx = land.height.shape
    water = mask(land.height.shape, land.low, land.cell, found.water) > 0.5
    heights = None
    if found.heights is not None:
        xs = land.low[0] + land.cell * np.arange(nx)
        ys = land.low[1] + land.cell * np.arange(ny)
        raw = found.heights(xs, ys)
        # (a surface model: roofs and tree tops taken off, the ground under them kept)
        wide = max(int(round(60.0 / land.cell)), 1)
        known = np.isfinite(raw)
        sea = ~known | (raw <= 0.01)
        ground = np.where(known, raw, 0.0)
        ground = gaussian_filter(minimum_filter(ground, 2 * wide + 1), 1.3 * wide)
        heights = ground - level
        water |= sea
    if not water.any() and heights is None:
        return land
    if water.any():
        ground = np.where(land.inside, land.height > 0.3, ~water)
    else:
        ground = np.where(land.inside, land.height > 0.3, land.shore > 0)
    for quay in quays:  # (what stands on a quay stands on land)
        a, b = np.asarray(quay["start"], float), np.asarray(quay["end"], float)
        long = max(float(np.hypot(*(b - a))), 1e-9)
        d = (b - a) / long
        gx, gy = np.meshgrid(
            land.low[0] + land.cell * np.arange(nx), land.low[1] + land.cell * np.arange(ny)
        )
        along = (gx - a[0]) * d[0] + (gy - a[1]) * d[1]
        back = (gy - a[1]) * d[0] - (gx - a[0]) * d[1]
        ground |= ~land.inside & (back > 0) & (back < quay["deep"]) & (along > 0) & (along < long)
    shore = (distance_transform_edt(ground) - distance_transform_edt(~ground)) * land.cell
    # (without the steps of the squares; the domain keeps its own water's edge)
    shore = np.where(land.inside, shore, gaussian_filter(shore, 1.1))
    ground = np.where(land.inside, ground, shore > 0)
    off = distance_transform_edt(~land.inside) * land.cell
    bank = np.interp(shore, [-60, -8, 4, 16, 60], [-9, -3, 0.6, 2.2, 3.0])
    if heights is None:
        high = np.where(land.shore > 0, np.maximum(land.height, bank), bank)
    else:
        high = np.maximum(heights, 0.5)
        up = np.clip(shore / 40.0, 0.0, 1.0)  # (from the water's edge up to it)
        high = bank * (1 - up) + high * up
    edge = np.clip((off - 1.5 * land.cell) / 60.0, 0.0, 1.0)  # at the domain: its own height
    nearest = distance_transform_edt(~land.inside, return_distances=False, return_indices=True)
    rim = land.height[tuple(nearest)]
    joined = np.where(rim > 0.3, rim * (1 - edge) + high * edge, high)
    outer = np.where(ground, np.maximum(joined, 0.4), np.minimum(bank, -0.5))
    height = np.where(land.inside, land.height, outer)
    tops = float(np.quantile(height, 0.999)) if heights is not None else 0.0
    return replace(
        land,
        height=height.astype(np.float32),
        shore=shore.astype(np.float32),
        tops=tops if tops > 300.0 else 0.0,  # (then with rock and spruce, as mountains are)
    )


def planted(found: Map, land, level: float, keep_off=None, seed: int = 4) -> np.ndarray:
    """(n, 5) trees (as :func:`lagoonviz.core.scenery.trees`) where the map has woods, parks and
    single trees, and a few elsewhere; none on roads, in buildings or water."""
    from lagoonviz.core.scenery import MOST_TREES, _clear_of

    r = np.random.default_rng(seed)
    ny, nx = land.height.shape
    woods = mask(land.height.shape, land.low, land.cell, found.woods)
    built = mask(
        land.height.shape, land.low, land.cell, [([b.outline], []) for b in found.buildings]
    )
    size = np.array([nx - 1, ny - 1]) * land.cell
    j, i = np.nonzero(land.inside)
    middle = land.low + land.cell * np.array([i.mean(), j.mean()])
    half = 0.5 * land.cell * max(np.ptp(i), np.ptp(j), 1)
    n = 160000
    reach = half + (0.5 * float(size.max()) - half) * r.random(n) ** 1.9
    reach = np.where(r.random(n) < 0.3, half * np.sqrt(r.random(n)), reach)
    side, along = r.integers(0, 4, n), r.uniform(-1, 1, n)
    x = np.where(side < 2, along * reach, np.where(side == 2, reach, -reach))
    y = np.where(side < 2, np.where(side == 0, reach, -reach), along * reach)
    xy = middle + np.column_stack([x, y])
    likely = np.maximum(land.at(xy, woods), 0.022)
    keep = (land.at(xy, land.shore) > 6) & (land.at(xy, land.height) > 0.6)
    keep &= (r.random(n) < likely) & (land.at(xy, built) < 0.2)
    xy = np.concatenate([found.trees, xy[keep]])[:MOST_TREES]
    xy = xy[(land.at(xy, land.height) > 0.3)]
    if found.roads:
        way = np.concatenate([_along(line, 6.0) for line, _ in found.roads])
        xy = xy[_clear_of(xy, way, 7.0)]
    xy = xy[_clear_of(xy, keep_off, 26.0)]
    m = len(xy)
    return np.column_stack(
        [xy, level + land.at(xy, land.height) - 0.3, r.triangular(5, 10, 20, m),
         r.uniform(0, 2 * np.pi, m)]
    ).astype(np.float32)  # fmt: skip


def _along(line: np.ndarray, step: float) -> np.ndarray:
    """Points ``step`` apart on a line, its own among them."""
    out = []
    for a, b in zip(line[:-1], line[1:], strict=True):
        n = max(int(math.ceil(float(np.hypot(*(b - a))) / step)), 1)
        out.append(a + (b - a) * (np.arange(n) / n)[:, None])
    return np.concatenate([*out, line[-1:]])


# ======================================================================== built things
def triangulated(ring: np.ndarray) -> np.ndarray:
    """(m, 3) corners of a simple outline as triangles (ears cut off one by one)."""
    p = np.asarray(ring, float)
    left = list(range(len(p)))
    x, y = p[:, 0], p[:, 1]
    if np.dot(x, np.roll(y, -1)) < np.dot(y, np.roll(x, -1)):
        left.reverse()
    out = []

    def cross(a, b, c) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    guard = 0
    while len(left) > 3 and guard < 4 * len(p):
        guard += 1
        for k in range(len(left)):
            i, j, m = left[k - 1], left[k], left[(k + 1) % len(left)]
            a, b, c = p[i], p[j], p[m]
            if cross(a, b, c) <= 1e-12:
                continue
            others = p[[q for q in left if q not in (i, j, m)]]
            if len(others):
                inside = (
                    (_side(a, b, others) >= 0) & (_side(b, c, others) >= 0)
                    & (_side(c, a, others) >= 0)
                )  # fmt: skip
                if inside.any():
                    continue
            out.append((i, j, m))
            del left[k]
            break
        else:
            break  # (it crosses itself: what is left as a fan)
    out += [(left[0], left[k], left[k + 1]) for k in range(1, len(left) - 1)]
    return np.array(out)


def _side(a, b, q):
    return (b[0] - a[0]) * (q[:, 1] - a[1]) - (b[1] - a[1]) * (q[:, 0] - a[0])


def built(found: Map, land, level: float, keep_off=None, seed: int = 5):
    """The map's buildings and roads (:class:`lagoonviz.core.scenery.Solids`), on the land."""
    from lagoonviz.core.scenery import FLOOD, SODIUM, Builder, _clear_of

    b = Builder(seed)
    r = b.random
    inside = np.argwhere(land.inside)
    middle = land.low + land.cell * inside.mean(0)[::-1]
    at = np.array([h.outline.mean(0) for h in found.buildings]).reshape(-1, 2)
    keep = land.at(at, land.height) > 0.2 if len(at) else np.zeros(0, bool)
    if len(at):
        keep &= _clear_of(at, keep_off, 14.0)
    order = np.flatnonzero(keep)
    order = order[np.argsort(np.hypot(*(at[order] - middle).T), kind="stable")][:MOST_BUILDINGS]
    for k in order:
        _building(b, found.buildings[k], float(level + land.at(at[k : k + 1], land.height)[0]))
        house = found.buildings[k]
        if house.kind in _SHEDS or r.random() < 0.3:
            edge = house.outline[0] + 0.2 * (house.outline[0] - at[k])
            b.lamp((*edge, level + float(land.at(edge[None], land.height)[0]) + 6.5),
                   FLOOD if house.kind in _SHEDS else SODIUM, 5.0)  # fmt: skip
    for line, wide in found.roads:
        p = _along(np.asarray(line, float), 14.0)
        h = land.at(p, land.height)
        dry = h > 0.2
        d = np.gradient(p, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        out = np.column_stack([-d[:, 1], d[:, 0]]) * 0.5 * wide
        z = level + np.maximum(h, 0.8) + 0.45
        left, right = np.column_stack([p + out, z]), np.column_stack([p - out, z])
        ok = np.flatnonzero(dry[:-1] | dry[1:])
        if len(ok):
            quads = np.concatenate([
                np.stack([right[ok], right[ok + 1], left[ok + 1]], 1),
                np.stack([right[ok], left[ok + 1], left[ok]], 1),
            ])  # fmt: skip
            b.add(quads, (0.16, 0.16, 0.16), "plain")
        for k in ok[:: max(int(round(45.0 / 14.0)), 1)]:
            if wide >= 6.0 and k % 3 == 0:
                b.lamp((*(p[k] + 1.1 * out[k]), z[k] + 7.0), SODIUM, 4.5)
    return b.solids()


def _building(b, house: Building, ground: float) -> None:
    ring = np.asarray(house.outline, float)
    if len(ring) < 3:
        return
    x, y = ring.T
    area = 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    if abs(area) < 6.0:
        return
    if area < 0:
        ring = ring[::-1]
    r = b.random
    low, small = ground - 1.5, abs(area) < 260 and len(ring) == 4 and house.kind in _SMALL
    shed = house.kind in _SHEDS or (house.kind == "yes" and abs(area) > 1500)
    high = ground + house.height * (0.66 if small else 1.0)
    if shed:
        wall = np.array((0.42, 0.41, 0.39)) * r.uniform(0.6, 1.15)
    elif r.random() < 0.45:  # brick
        wall = np.array((0.36, 0.17, 0.12)) * r.uniform(0.75, 1.15)
    else:
        wall = np.array((0.60, 0.58, 0.53)) * r.uniform(0.75, 1.05)
    a, e = ring, np.roll(ring, -1, 0)
    n = len(ring)
    la, le = np.column_stack([a, np.full(n, low)]), np.column_stack([e, np.full(n, low)])
    ha, he = np.column_stack([a, np.full(n, high)]), np.column_stack([e, np.full(n, high)])
    b.add(np.concatenate([np.stack([la, le, he], 1), np.stack([la, he, ha], 1)]), wall,
          "shed" if shed else "windows")  # fmt: skip
    if small:  # a gable roof along the longer side
        if np.hypot(*(ring[1] - ring[0])) < np.hypot(*(ring[2] - ring[1])):
            ring = np.roll(ring, -1, 0)
        c = np.column_stack([ring, np.full(4, high)])
        wide = float(np.hypot(*(ring[2] - ring[1])))
        top = min(0.42 * wide, 5.0)
        s, t = 0.5 * (c[1] + c[2]) + (0, 0, top), 0.5 * (c[3] + c[0]) + (0, 0, top)
        roof = np.array((0.30, 0.11, 0.07) if r.random() < 0.6 else (0.10, 0.10, 0.11))
        roof = roof * r.uniform(0.7, 1.1)
        b.quad(c[0], c[1], s, t, roof)
        b.quad(c[2], c[3], t, s, roof)
        b.add([[c[1], c[2], s], [c[3], c[0], t]], wall)
        return
    roof = np.array((0.30, 0.30, 0.29) if shed else (0.22, 0.21, 0.20)) * r.uniform(0.7, 1.2)
    b.add(np.column_stack([ring, np.full(n, high)])[triangulated(ring)], roof)
