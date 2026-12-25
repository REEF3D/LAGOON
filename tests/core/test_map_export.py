# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Results as files for Google Earth and GIS: where they lie, what they say."""

import datetime as dt
import io
import json
import re
import zipfile

import numpy as np
import pytest
from PIL import Image
from reef3d_fixtures import make_run

from lagoonviz.core import Session
from lagoonviz.core.geo.crs import transformer
from lagoonviz.core.geo.plan import Finder, areas, grid_over, polygons, ring_area
from lagoonviz.core.geo.raster import read_raster
from lagoonviz.core.geo.write import MapFileError, geotiff, spans
from lagoonviz.core.map_export import is_height, unit_of


def sheet(nx=41, ny=31, dx=1.0, turn=0.0):
    """A triangulated rectangle, turned [rad]."""
    x, y = np.meshgrid(np.arange(nx) * dx, np.arange(ny) * dx)
    c, s = np.cos(turn), np.sin(turn)
    points = np.column_stack([(c * x - s * y).ravel(), (s * x + c * y).ravel(), 0 * x.ravel()])
    i = np.arange(nx * ny).reshape(ny, nx)
    a, b, c, d = (p.ravel() for p in (i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]))
    return points, np.concatenate([np.c_[a, b, c], np.c_[a, c, d]])


# ------------------------------------------------------------------ from above
@pytest.mark.parametrize("turn", (0.0, 0.5, 2.0))
def test_a_raster_of_a_turned_surface_has_its_values(turn):
    points, triangles = sheet(turn=turn)
    grid = grid_over(points[:, 0], points[:, 1], "EPSG:25832", 0.3)
    assert grid.west / 0.3 == pytest.approx(round(grid.west / 0.3))
    finder = Finder(grid)
    finder.look(grid.pixels(points[:, 0], points[:, 1]), triangles)
    raster = finder.raster(3 * points[:, 0] - 2 * points[:, 1] + 7)
    row, col = np.nonzero(np.isfinite(raster))
    x, y = grid.west + (col + 0.5) * 0.3, grid.north - (row + 0.5) * 0.3
    assert np.allclose(raster[row, col], 3 * x - 2 * y + 7, atol=1e-4)
    assert len(row) * 0.09 == pytest.approx(40 * 30, rel=0.01)  # no gaps, nothing twice


def test_a_raster_is_made_coarser_to_have_no_more_pixels():
    grid = grid_over([0, 1000], [0, 500], "EPSG:25832", 0.1, most=20_000)
    assert grid.cols * grid.rows <= 20_500 and grid.dx == grid.dy > 4


def test_what_lies_on_top_is_seen():
    points, triangles = sheet(5, 5)
    both = np.concatenate([points + [0, 0, 1.0], points])
    all_of = np.concatenate([triangles, triangles + len(points)])
    grid = grid_over(points[:, 0], points[:, 1], "EPSG:25832", 0.5)
    finder = Finder(grid)
    finder.look(grid.pixels(both[:, 0], both[:, 1]), all_of, both[:, 2])
    assert np.allclose(finder.raster(both[:, 2]), 1.0)


def test_areas_have_their_size_and_their_holes():
    points, triangles = sheet(201, 201, 0.5, 0.3)
    middle = points[:, :2].mean(axis=0)
    away = np.hypot(*(points[:, :2] - middle).T)
    rings = areas(points, triangles, away, 10.0, 20.0)
    assert sum(map(ring_area, rings)) == pytest.approx(np.pi * 300, rel=1e-3)
    ((outline, hole),) = polygons(rings)
    assert ring_area(outline) > 0 > ring_area(hole)
    # the whole surface: its rim alone, the points between its corners left out
    (rim,) = areas(points, triangles, away, -np.inf, np.inf)
    assert len(rim) == 4 and ring_area(rim) == pytest.approx(100.0**2)


def test_classes_share_the_surface_out():
    points, triangles = sheet()
    noise = np.random.default_rng(3).normal(size=len(points))
    limits = [-np.inf, -0.5, 0.0, 1.0, np.inf]
    parts = [
        sum(map(ring_area, areas(points, triangles, noise, a, b)))
        for a, b in zip(limits[:-1], limits[1:], strict=True)
    ]
    assert sum(parts) == pytest.approx(40 * 30) and min(parts) > 0
    noise[0] = np.nan  # (one corner's triangles are gone)
    left = sum(map(ring_area, areas(points, triangles, noise, -np.inf, np.inf)))
    assert left == pytest.approx(40 * 30 - 1.0)


# ------------------------------------------------------------------ files
def test_a_geotiff_comes_back(tmp_path):
    values = np.random.default_rng(0).normal(size=(130, 77)).astype(np.float32)
    values[5, 7] = np.nan
    grid = grid_over([500_000, 500_077 * 1.0], [7_000_000, 7_000_130], "EPSG:25833", 1.0)
    path = geotiff(tmp_path / "a.tif", values, grid, "depth", "m", {"TIME": "t = 3 s & more"})
    back = read_raster(path)
    assert back.crs == "EPSG:25833" and back.transform == pytest.approx(grid.transform)
    found = back.values()
    assert np.isnan(found[5, 7]) and np.nanmax(np.abs(found - values)) == 0
    with Image.open(path) as image:  # (another reader; the time is in its metadata)
        assert image.size == (77, 130)
        assert "t = 3 s &amp; more" in image.tag_v2[42112]
    with pytest.raises(MapFileError, match="EPSG"):
        geotiff(path, values, grid_over([0, 1], [0, 1], "LOCAL_CS[]", 1.0))


def test_the_time_slider_knows_whole_seconds():
    start = dt.datetime(2026, 12, 25, 18)
    whens, slower = spans([0.0, 60.0, 180.0], start)
    assert slower == 1.0 and whens[1] == ("2026-12-25T18:01:00Z", "2026-12-25T18:03:00Z")
    whens, slower = spans([2.0, 2.25, 2.5], start)
    assert slower == pytest.approx(4.0)
    assert [w[0][-3:] for w in whens] == ["00Z", "01Z", "02Z"]


def test_units_and_heights_by_name():
    assert unit_of("velocity_max") == "m/s" and unit_of("level_diff") == "m"
    assert unit_of("eta_time_of_max") == "s" and unit_of("nu_rel") == ""
    assert is_height("max_level") and is_height("elevation_max") and is_height("level_ref")
    assert not is_height("elevation_change") and not is_height("max_depth")
    assert not is_height("level_diff")


# ------------------------------------------------------------------ of a run
@pytest.fixture
def placed(tmp_path):
    session = Session()
    session.open_case(str(make_run(tmp_path / "run", frames=5, print_interval=0.5, volume=False)))
    session.set_georef("EPSG:25832", (570_000.0, 7_034_000.0), 25.0, "NN2000", 2.0)
    return session


def item_of(session, kind):
    return next(i.id for i in session.scene if i.kind == kind)


def test_a_run_without_a_place_says_what_to_do(tmp_path):
    session = Session()
    session.open_case(str(make_run(tmp_path / "run", frames=2, volume=False)))
    with pytest.raises(ValueError, match="Set-up → Map"):
        session.export_map(tmp_path / "a.kmz")


def test_the_values_of_a_run_as_geotiff(placed, tmp_path):
    water, bed = item_of(placed, "free_surface"), item_of(placed, "bathymetry")
    placed.set_time(1.0)
    (path,) = placed.export_map(tmp_path / "eta.tif", water, variable="eta", spacing=0.02)
    image = read_raster(path)
    mesh = placed.data.dataset(water).read(2, ["eta"])
    x, y = placed.georef().to_world(mesh.points[:, 0], mesh.points[:, 1])
    found = image.sample(x, y)
    inside = np.isfinite(found)
    assert inside.mean() > 0.5
    spread = np.ptp(mesh.point_data["eta"])
    assert np.abs(found - mesh.point_data["eta"])[inside].max() < 0.05 * spread
    assert (tmp_path / "eta.qml").read_text().count("<item") > 20
    # a bed is above the vertical datum; its depth is not
    (path,) = placed.export_map(tmp_path / "bed.tif", bed, variable="elevation")
    z = placed.data.dataset(bed).read(0, []).points[:, 2]
    values = read_raster(path).values()
    assert np.nanmin(values) >= z.min() + 2.0 - 1e-3 and np.nanmax(values) <= z.max() + 2.0 + 1e-3
    # what the window shows is not touched
    assert placed.scene.get(bed).properties["variable"] == "depth" and placed.scene.time == 1.0


def test_several_times(placed, tmp_path):
    water = item_of(placed, "free_surface")
    files = placed.export_map(tmp_path / "eta.tif", water, times=[0.4, 0.6, 2.0])
    assert [f.name for f in files] == ["eta_t0.500.tif", "eta_t2.000.tif"]  # the nearest, once
    (path,) = placed.export_map(tmp_path / "eta.kmz", water, times="all", start="2026-12-25T18:00")
    with zipfile.ZipFile(path) as archive:
        text = archive.read("doc.kml").decode()
        assert len([n for n in archive.namelist() if re.match(r"files/\d+\.png", n)]) == 5
    assert text.count("<TimeSpan>") == 5 and "2026-12-25T18:00:00Z" in text
    assert "1 s of the run is 2 s on the slider" in text


def test_a_picture_lies_where_the_run_does(placed, tmp_path):
    from xml.etree import ElementTree

    (path,) = placed.export_map(tmp_path / "a.kmz", item_of(placed, "free_surface"))
    with zipfile.ZipFile(path) as archive:
        root = ElementTree.fromstring(archive.read("doc.kml"))
        image = np.asarray(Image.open(io.BytesIO(archive.read("files/0000.png"))))
        assert Image.open(io.BytesIO(archive.read("files/legend.png"))).size[0] > 400
    space = "{http://www.opengis.net/kml/2.2}"
    box = root.find(f".//{space}LatLonBox")
    north, south, east, west = (float(box.find(space + n).text) for n in
                                ("north", "south", "east", "west"))  # fmt: skip
    mesh = placed.data.dataset(item_of(placed, "free_surface")).read(0, [])
    low, high = mesh.points.min(axis=0), mesh.points.max(axis=0)
    middle = placed.georef().to_world(*(0.5 * (low + high))[:2])
    lon, lat = transformer("EPSG:25832", "EPSG:4326")(*middle)
    assert 0.5 * (west + east) == pytest.approx(float(lon), abs=3e-7)
    assert 0.5 * (south + north) == pytest.approx(float(lat), abs=2e-7)
    row, col = image.shape[0] // 2, image.shape[1] // 2
    assert image[row, col, 3] == 255 and image[0, 0, 3] == 0  # the run is turned: corners empty


def test_areas_of_a_run(placed, tmp_path):
    water = item_of(placed, "free_surface")
    mesh = placed.data.dataset(water).read(0, ["eta"])
    size = float(np.prod((mesh.points.max(axis=0) - mesh.points.min(axis=0))[:2]))
    middle = float(np.median(mesh.point_data["eta"]))
    (path,) = placed.export_map(tmp_path / "eta.geojson", water, variable="eta", levels=[middle])
    found = json.loads(path.read_text())["features"]
    assert [(f["properties"]["from"], f["properties"]["to"]) for f in found] == [
        (None, round(middle, 9)),
        (round(middle, 9), None),
    ]
    assert sum(f["properties"]["area_m2"] for f in found) == pytest.approx(size, rel=1e-3)
    lon, lat = np.array(found[0]["geometry"]["coordinates"][0][0]).T
    assert 9 < lon.min() < lon.max() < 11 and 63 < lat.min() < lat.max() < 64
    (path,) = placed.export_map(tmp_path / "w.geojson", water, areas="water", times="all")
    found = json.loads(path.read_text())["features"]
    assert [f["properties"]["time"] for f in found] == [0.0, 0.5, 1.0, 1.5, 2.0]


def test_what_cannot_be_exported_is_said(placed, tmp_path):
    water = item_of(placed, "free_surface")
    for path, options, words in (
        ("a.shp", {}, "kmz"),
        ("a.tif", {"variable": "salt"}, "has no salt"),
        ("a.tif", {"crs": "EPSG:99999"}, "CRS|pyproj"),
        ("a.tif", {"times": []}, "no times"),
        ("a.kmz", {"start": "Christmas"}, "no date"),
        ("a.geojson", {"areas": "dots"}, "areas"),
    ):
        with pytest.raises(ValueError, match=words):
            placed.export_map(tmp_path / path, water, **options)
    with pytest.raises(ValueError, match="no surface"):
        placed.export_map(tmp_path / "a.tif", item_of(placed, "case"))


def test_no_difference_is_a_class_of_its_own(placed, tmp_path):
    case = item_of(placed, "case")
    other = placed.open_case(str(make_run(tmp_path / "b", frames=5, print_interval=0.5)))
    made = placed.add_difference(run=case, reference=other)
    (path,) = placed.export_map(tmp_path / "d.geojson", made, variable="level_diff")
    (one,) = json.loads(path.read_text())["features"]  # (the same run twice)
    assert one["properties"]["from"] < 0 < one["properties"]["to"]
