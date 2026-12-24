# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The surroundings of a case from map data (lagoonviz.core.surroundings)."""

import json

import numpy as np
import pytest
from lagoon_format.geo import Georef

from lagoonviz.core import scenery
from lagoonviz.core import surroundings as sr
from lagoonviz.core.geo.crs import transformer

GEOREF = Georef("EPSG:25832", (560000.0, 5930000.0), 10.0)
BOX = (0.0, 600.0, 0.0, 400.0)


def _way(points, tags, close=True, kind="way", role=None):
    lon, lat = transformer("EPSG:25832", "EPSG:4326")(*GEOREF.to_world(*np.array(points, float).T))
    geometry = [{"lat": float(a), "lon": float(b)} for a, b in zip(lat, lon, strict=True)]
    way = {"type": kind, "geometry": geometry + (geometry[:1] if close else [])}
    return way | ({"role": role} if role else {"id": 1, "tags": tags})


def _elements():
    square = [(700, 100), (712, 100), (712, 109), (700, 109)]
    river = [(-6000, 450), (6000, 450), (6000, 700), (-6000, 700)]
    halves = [river[:3], [river[2], river[3], river[0]]]
    island = [(1000, 520), (1200, 520), (1200, 620), (1000, 620)]
    return [
        _way(square, {"building": "house"}),
        _way(np.add(square, (60, 0)), {"building": "yes", "building:levels": "5"}),
        _way(np.add(square, (90, 0)), {"building": "church", "height": "30.5 m"}),
        _way(np.add(square, (120, 0)), {"building": "ship"}),
        _way([(650, -300), (650, 420)], {"highway": "secondary"}, close=False),
        _way([(650, -300), (900, -300)], {"highway": "footway"}, close=False),
        _way([(800, -900), (1500, -900), (1500, -300), (800, -300)], {"landuse": "forest"}),
        {
            "type": "relation",
            "id": 2,
            "tags": {"natural": "water"},
            "members": [_way(h, {}, close=False, role="outer") for h in halves]
            + [_way(island, {}, role="inner")],
        },
        {"type": "node", "id": 3, "tags": {"natural": "tree"}, "lon": 9.92, "lat": 53.52},
    ]


@pytest.fixture
def answers(monkeypatch, tmp_path):
    monkeypatch.setenv("LAGOON_CACHE", str(tmp_path / "cache"))
    asked = []

    def fetch(url):
        asked.append(url)
        if "overpass" in url:
            return json.dumps({"elements": _elements()}).encode()
        raise OSError("not reached")

    return fetch, asked


def test_the_map_is_read_and_kept(answers):
    fetch, asked = answers
    found = sr.load(GEOREF, BOX, fetch)
    assert [b.kind for b in found.buildings] == ["house", "yes", "church"]
    assert [b.height for b in found.buildings] == pytest.approx([7.0, 17.0, 30.5])
    np.testing.assert_allclose(found.buildings[0].outline[2], (712, 109), atol=0.05)
    assert len(found.roads) == 1 and found.roads[0][1] == 10.0
    ((outer, inner),) = found.water
    assert len(outer) == 1 and len(outer[0]) == 4 and len(inner) == 1  # the ways joined
    assert found.credits == [sr.OSM_CREDIT] and len(found.trees) == 1
    assert "3 buildings" in found.report and "Copernicus heights not reached" in found.report
    # asked once; the heights again, as they did not come
    n = sum("overpass" in url for url in asked)
    sr.load(GEOREF, BOX, fetch)
    assert n == 1 and sum("overpass" in url for url in asked) == 1


def test_no_network_no_map(monkeypatch, tmp_path):
    monkeypatch.setenv("LAGOON_CACHE", str(tmp_path / "cache"))

    def fetch(_url):
        raise OSError("offline")

    found = sr.load(GEOREF, BOX, fetch)
    assert not found and not found.credits and "offline" in found.report

    def nonsense(_url):
        return b"<html>too many requests</html>"

    assert "no map" in sr.load(GEOREF, BOX, nonsense, heights=False).report


def _bed():
    x, y = np.meshgrid(np.arange(0, 601, 20.0), np.arange(0, 401, 20.0))
    return np.column_stack([x.ravel(), y.ravel(), np.where(y < 300, 3.0, -6.0).ravel()])


def test_the_land_is_the_maps(answers):
    found = sr.load(GEOREF, BOX, answers[0])
    made = scenery.survey(_bed(), 0.0)
    land = sr.on_land(found, made, 0.0)
    at = np.array([(-2000, 570), (1100, 570), (3000, 200), (3000, 900), (300, 100)], float)
    height = land.at(at, land.height)
    assert height[0] < -0.4 and (height[1:] > 0.3).all()  # river, island, land, land, domain
    np.testing.assert_array_equal(land.height[land.inside], made.height[land.inside])
    # heights from a raster of the ground, with the sea at 0
    found.heights = lambda xs, ys: np.where(xs[None] > 1600, 0.0, 25.0) * np.ones((len(ys), 1))
    land = sr.on_land(found, made, 5.0)
    height = land.at(np.array([(1200.0, -800.0), (2100.0, -800.0)]), land.height)
    assert height[0] == pytest.approx(20.0, abs=0.5) and height[1] < 0


def test_trees_and_houses_stand_where_the_map_says(answers):
    found = sr.load(GEOREF, BOX, answers[0])
    land = sr.on_land(found, scenery.survey(_bed(), 0.0), 0.0)
    trees = sr.planted(found, land, 0.0)
    xy = trees[:, :2]
    wood = (np.abs(xy - (1150, -600)) < (340, 290)).all(1)
    clear = (np.abs(xy - (1150, -1600)) < (340, 290)).all(1)
    assert wood.sum() > 15 * max(clear.sum(), 1)
    assert not ((xy[:, 1] > 470) & (xy[:, 1] < 680) & (xy[:, 0] < 900)).any()  # none in the river
    road = (xy[:, 1] > -300) & (xy[:, 1] < 420)
    assert np.abs(xy[road, 0] - 650).min() > 6.5
    solids = sr.built(found, land, 0.0)
    assert {"windows", "paint", "plain"} <= set(solids)
    walls = solids["windows"].points.reshape(-1, 3)
    ground = float(land.at(np.array([(796.0, 104.0)]), land.height)[0])
    assert walls[:, 2].max() == pytest.approx(ground + 30.5, abs=0.1)
    assert len(solids.lamps)


def test_outlines_as_triangles():
    ell = np.array([(0, 0), (4, 0), (4, 1), (1, 1), (1, 3), (0, 3)], float)
    for ring in (ell, ell[::-1]):
        t = sr.triangulated(ring)
        a, b, c = (ring[t[:, k]] for k in range(3))
        area = 0.5 * ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
        assert len(t) == 4 and (area > 0).all() and area.sum() == pytest.approx(6.0)
