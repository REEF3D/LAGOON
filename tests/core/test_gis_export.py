# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Maps for GIS: the outlines of areas, the files, and a run whose depth and velocity are
known at every place of the map."""

import sqlite3
import struct

import numpy as np
import pytest
from reef3d_fixtures import make_amr, make_run
from test_difference import slope_run
from test_discharge import basin

from lagoonviz.core import Session
from lagoonviz.core import gis_export as gis
from lagoonviz.core.geo.crs import transformer, wkt
from lagoonviz.core.geo.layers import Layer, signed_area, write_shapefile
from lagoonviz.core.geo.plan import grid_over
from lagoonviz.core.geo.raster import read_raster
from lagoonviz.core.geo.write import geotiff
from lagoonviz.core.outlines import Field

ORIGIN, TURN = (569000.0, 7034000.0), 30.0


def opened(folder, georef=True):
    session = Session()
    case = session.open_case(str(folder))
    if georef:
        session.set_georef("EPSG:25832", origin=list(ORIGIN), rotation_deg=TURN,
                           vertical_datum="NN2000", z_offset=2.5)  # fmt: skip
    return session, case


def in_model(image, x0=ORIGIN):
    """The model's (x, y) of every pixel's middle of a raster in EPSG:25832."""
    rows, columns = np.indices(image.shape)
    east, north = image.world(columns + 0.5, rows + 0.5)
    c, s = np.cos(np.radians(TURN)), np.sin(np.radians(TURN))
    dx, dy = east - x0[0], north - x0[1]
    return c * dx + s * dy, -s * dx + c * dy


def layers(path):
    """The layers of a GeoPackage: name -> (rows as dicts)."""
    base = sqlite3.connect(path)
    base.row_factory = sqlite3.Row
    names = [r[0] for r in base.execute("SELECT table_name FROM gpkg_contents")]
    found = {n: [dict(r) for r in base.execute(f'SELECT * FROM "{n}"')] for n in names}
    base.close()
    return found


# ------------------------------------------------------------------ outlines
def whole(parts) -> float:
    return sum(abs(signed_area(r)) * (1 if k == 0 else -1) for p in parts for k, r in enumerate(p))


def test_bands_fill_a_map_without_gaps():
    y, x = np.mgrid[0:60, 0:80]
    v = np.sin(x / 7) * np.cos(y / 5) + 0.3 * np.sin(x * y / 90)
    turned = np.where(np.abs(x - 40 + 0.6 * (y - 30)) < 25, v, np.nan)
    for values, area in ((v, 4800.0), (turned, None)):
        field = Field(values)
        everything = whole(field.between(-9))
        if area is not None:
            assert everything == pytest.approx(area)  # to the outer edge of the pixels
        else:
            assert everything == pytest.approx(np.isfinite(values).sum(), rel=0.02)
        bands = [field.between(a, b) for a, b in ((-9, -0.5), (-0.5, 0.2), (0.2, np.inf))]
        assert sum(whole(b) for b in bands) == pytest.approx(everything)


def test_an_island_is_a_hole_and_a_lake_on_it_a_part_of_its_own():
    y, x = np.mgrid[0:81, 0:81]
    r = np.hypot(x - 40, y - 40)
    depth = np.where(r < 14, 8 - r, r - 20)  # a lake in an island in the sea
    parts = Field(depth).between(0.0)
    assert sorted(len(p) for p in parts) == [1, 2]
    lake, sea = sorted(parts, key=len)
    assert whole([lake]) == pytest.approx(np.pi * 8**2, rel=0.02)
    assert whole([sea]) == pytest.approx(81**2 - np.pi * 20**2, rel=0.01)
    (shore,) = Field(np.where(r < 14, -6.0, r - 20)).lines(0.0)
    assert np.hypot(*(shore - 40.5).T) == pytest.approx(20, abs=0.05)
    assert shore[0] == pytest.approx(shore[-1])


def test_nothing_and_everything_in_a_band():
    flat = np.full((5, 6), 1.0)
    assert Field(flat).between(2.0) == [] and Field(flat).lines(3.0) == []
    ((ring,),) = Field(flat).between(1.0)  # (a value exactly there is in)
    assert len(ring) == 4 and abs(signed_area(ring)) == 30
    assert Field(np.full((4, 4), np.nan)).between(0.0) == []


# ------------------------------------------------------------------ files
def test_a_geotiff_of_two_bands_and_one_without_a_place(tmp_path):
    values = np.arange(2 * 70 * 30, dtype=float).reshape(2, 70, 30)
    values[1, 3, 4] = np.nan
    grid = grid_over([500000, 500060], [7000000, 7000140], "EPSG:25832", 2.0)
    raw = geotiff(tmp_path / "a.tif", values, grid, ["u", "v"], "m/s").read_bytes()
    assert b'sample="1" role="description">v<' in raw
    assert b'sample="1" role="unittype">m/s<' in raw
    grid = grid_over([0, 60], [0, 140], "", 2.0)
    image = read_raster(geotiff(tmp_path / "b.tif", values[1], grid))
    assert image.crs is None and np.isnan(image.values()[3, 4])
    assert image.bounds() == (0, 0, 60, 140)


def test_a_shapefile_as_its_makers_say(tmp_path):
    square = np.array([[0, 0], [4, 0], [4, 4], [0, 4]], float)
    layer = Layer("a", "polygon", [[[square, square / 4 + 1]]],
                  {"highest_level_m": [1.5], "highest_level_x": ["ø"]})  # fmt: skip
    path = write_shapefile(tmp_path / "a.shp", layer, "EPSG:25832")
    raw = path.read_bytes()
    assert struct.unpack(">i", raw[:4]) == (9994,) and struct.unpack(">i", raw[24:28])[
        0
    ] * 2 == len(raw)
    kind, *box, parts, points = struct.unpack("<i4d2i", raw[108:152])
    assert (kind, box, parts, points) == (5, [0, 0, 4, 4], 2, 10)
    rings = np.frombuffer(raw[160:320], "<f8").reshape(-1, 2)
    assert signed_area(rings[:5]) == -16 and signed_area(rings[5:]) == 1  # outer clockwise
    table = path.with_suffix(".dbf").read_bytes()
    assert table[32:43] == b"highest_le\0" and table[64:75] == b"highest__2\0"
    assert "ETRS_1989_UTM_Zone_32N" in path.with_suffix(".prj").read_text()
    assert path.with_suffix(".cpg").read_text() == "UTF-8"


def test_a_crs_as_text():
    assert 'AUTHORITY["EPSG","5110"]' in wkt("EPSG:5110") and "58.0" in wkt("EPSG:5110")
    assert wkt("EPSG:4326").startswith('GEOGCS["WGS 84"') and wkt("no such thing") == ""


# ------------------------------------------------------------------ a run
def test_maps_lie_where_the_model_does(tmp_path):
    """A model turned by 30 degrees: the bed rises along its x by 0.2 m per metre."""
    session, _case = opened(slope_run(tmp_path / "run", lambda t: 1.0 + 0.1 * t))
    session.set_time(4.0)
    files = session.export_gis(tmp_path / "out", maps=["depth", "level", "velocity", "bed"],
                               cell=0.1)  # fmt: skip
    assert [f.name for f in files] == [
        "run_bed.tif", "run_depth.tif", "run_level.tif", "run_velocity.tif", "run.gpkg",
    ]  # fmt: skip
    bed, depth, level = (read_raster(tmp_path / "out" / f"run_{n}.tif")
                         for n in ("bed", "depth", "level"))  # fmt: skip
    x, y = in_model(bed)
    inside = (x > 0.05) & (x < 9.95) & (y > 0.05) & (y < 1.95)
    outside = (x < -0.05) | (x > 10.05) | (y < -0.05) | (y > 2.05)
    assert np.isfinite(bed.values()[inside]).all() and np.isnan(bed.values()[outside]).all()
    assert bed.values()[inside] == pytest.approx(0.2 * x[inside] + 2.54, abs=1e-4)  # (it rises)
    assert bed.crs == "EPSG:25832"
    wet = inside & (x < 6.7)  # (the water ends at 7 m)
    assert depth.values()[wet] == pytest.approx(1.4 - 0.2 * x[wet], abs=1e-3)
    assert np.isnan(depth.values()[inside & (x > 7.05)]).all()
    assert level.values()[wet] == pytest.approx(1.4 + 2.5, abs=1e-4)
    raw = (tmp_path / "out" / "run_level.tif").read_bytes()
    assert b"NN2000" in raw and b'<Item name="TIME">4 s</Item>' in raw


def test_the_velocity_points_east_and_north(tmp_path):
    session, case = opened(slope_run(tmp_path / "run", lambda t: 1.5, current=2.0))
    job = session.gis_job(tmp_path / "out", maps=["velocity"], cell=0.1)
    job.run()
    water = gis.Water(job.dataset, job.r, None, 0.01).read(0, {"velocity"})
    at = job.r.inside
    middles = job.r.world(at % job.r.columns + 0.5, at // job.r.columns + 0.5)
    x, _y = job.r.to_model(*middles.T)
    deep = x < 7
    u = 2.0 * (1.5 - 0.2 * x[deep])
    turn = np.radians(TURN)
    assert water["velocity"][deep, 0] == pytest.approx(u * np.cos(turn), abs=2e-3)
    assert water["velocity"][deep, 1] == pytest.approx(u * np.sin(turn), abs=2e-3)
    assert water["speed"][deep] == pytest.approx(u, abs=2e-3)


def test_the_whole_run_and_the_land_it_floods(tmp_path):
    """The water rises from 1.0 to 1.4 m and falls again: from x = 5 to 7 m."""
    levels = (1.0, 1.2, 1.4, 1.2, 1.0)
    session, _case = opened(slope_run(tmp_path / "run", lambda t: levels[round(t)]))
    every = ["max_depth", "max_level", "max_speed", "max_depth_speed", "first_wet",
             "wet_duration", "wave_height"]  # fmt: skip
    session.export_gis(tmp_path / "out", when="the whole run", maps=every, cell=0.05,
                       depths=[0.5, 1.0], shapefiles=True)  # fmt: skip
    read = {n: read_raster(tmp_path / "out" / f"run_{n}.tif") for n in every}
    x, y = in_model(read["max_depth"])
    maps = {n: image.values() for n, image in read.items()}
    inside = (x > 0.05) & (x < 9.95) & (y > 0.05) & (y < 1.95)
    wet = inside & (x < 6.6)
    assert maps["max_depth"][wet] == pytest.approx(1.4 - 0.2 * x[wet], abs=5e-3)
    assert maps["max_level"][wet] == pytest.approx(3.9, abs=1e-3)
    d = 1.4 - 0.2 * x[wet]
    assert maps["max_speed"][wet] == pytest.approx(d, abs=6e-3)
    assert maps["max_depth_speed"][wet] == pytest.approx(d * d, abs=2e-2)
    for a, b, first, lasted in ((0.1, 4.7, 0, 4), (5.2, 5.7, 1, 3), (6.2, 6.6, 2, 1)):
        there = inside & (x > a) & (x < b)
        assert (maps["first_wet"][there] == first).all()
        assert (maps["wet_duration"][there] == lasted).all()
    spread = 4 * np.std(levels)
    assert maps["wave_height"][inside & (x < 4.6)] == pytest.approx(spread, abs=1e-3)
    found = layers(tmp_path / "out" / "run.gpkg")
    areas = {row["depth_from"]: row["area_m2"] for row in found["water_area"]}
    assert areas == pytest.approx({0.01: 5.0 - 0.1, 0.5: 5.0, 1.0: 4.0}, abs=0.12)
    assert found["flooded_land"][0]["area_m2"] == pytest.approx(4.0, abs=0.2)
    assert (tmp_path / "out" / "run_flooded_land.shp").exists()


def test_every_output_named_by_its_time(tmp_path):
    session, _case = opened(slope_run(tmp_path / "run", lambda t: 1.0, frames=12, step=0.5))
    made = session.gis_job(tmp_path / "out", when="every output", every=5, maps=["depth"],
                           areas=False, span=(0.5, 6.0)).run()  # fmt: skip
    names = ["run_depth_t0.5s", "run_depth_t3.0s", "run_depth_t5.5s"]
    assert [f.name for f in made.files] == [f"{n}.tif" for n in names]
    styles = {(tmp_path / "out" / f"{n}.qml").read_text() for n in names}
    assert len(styles) == 1  # (QGIS shows them all in the same colours)


def test_another_coordinate_system(tmp_path):
    session, _case = opened(slope_run(tmp_path / "run", lambda t: 1.0))
    session.export_gis(tmp_path / "a", maps=["bed"], crs="EPSG:25833", cell=0.1)
    session.export_gis(tmp_path / "b", maps=["bed"], crs="EPSG:4326", cell=0.1)
    for folder in "ab":
        image = read_raster(tmp_path / folder / "run_bed.tif")
        rows, columns = np.indices(image.shape)
        x, y = image.world(columns + 0.5, rows + 0.5)
        east, north = transformer(image.crs, "EPSG:25832")(x, y)
        c, s = np.cos(np.radians(TURN)), np.sin(np.radians(TURN))
        along = c * (east - ORIGIN[0]) + s * (north - ORIGIN[1])
        ok = np.isfinite(image.values())
        assert ok.sum() == pytest.approx(2000, rel=0.05)
        assert image.values()[ok] == pytest.approx(0.2 * along[ok] + 2.5, abs=1e-3)


def test_files_far_from_the_origin_without_a_georeference(tmp_path):
    run = basin(tmp_path / "run", "SFLOW", shift=(570000.0, 7030000.0))
    session, _case = opened(run, georef=False)
    session.add_gauges([(570004.0, 7030002.0)])
    session.add_discharge([(570004.0, 7030004.0), (570004.0, 7030000.0)])
    made = session.gis_job(tmp_path / "out", maps=["speed"], contours=0).run()
    assert "no coordinate system" in made.notes[0]
    image = read_raster(tmp_path / "out" / "run_speed.tif")
    assert image.crs is None
    assert image.bounds() == pytest.approx((570000, 7030000, 570010, 7030004), abs=0.02)
    found = layers(tmp_path / "out" / "run.gpkg")
    east, north = struct.unpack("<2d", found["gauges"][0]["geom"][-16:])
    assert (east, north) == pytest.approx((570004, 7030002), abs=0.01)
    assert found["lines"][0]["kind"] == "discharge"
    assert found["lines"][0]["highest_m3s"] == pytest.approx(2.4, rel=0.02)
    session.export_gis(tmp_path / "known", maps=["speed"], crs="EPSG:25832")
    assert read_raster(tmp_path / "known" / "run_speed.tif").crs == "EPSG:25832"


def test_cfds_water_laid_over_its_bed(tmp_path):
    session, _case = opened(make_run(tmp_path / "run", "CFD", frames=2, print_interval=0.5))
    session.export_gis(tmp_path / "out", maps=["depth", "level", "bed"], cell=0.25)
    depth, level, bed = (
        read_raster(tmp_path / "out" / f"run_{n}.tif").values() for n in ("depth", "level", "bed")
    )
    wet = np.isfinite(depth)
    assert wet.any() and depth[wet] == pytest.approx((level - bed)[wet], abs=0.02)


def test_refined_grids(tmp_path):
    run = make_run(tmp_path / "run", frames=3, print_interval=0.5)
    make_amr(run)
    session, case = opened(run)
    dataset = gis.sources(session.data.case(case))[0]
    assert dataset.role == "amr"
    made = session.gis_job(tmp_path / "out", when="the whole run").run()
    assert made.rows > 1 and any(f.name == "run_max_level.tif" for f in made.files)


def test_a_film_of_water_on_dry_land_is_no_flood(tmp_path):
    """NHFLOW leaves its threshold, A 544, on dry cells."""
    run = slope_run(tmp_path / "run", lambda t: 1.0, bed=lambda x: 0.2 * x)
    (run / "ctrl.txt").write_text("P 30 1.0\nA 544 0.05\n")
    session, _case = opened(run)
    assert session.gis_job(tmp_path / "out").order.wet_depth == pytest.approx(0.0525)


def test_what_cannot_be_written(tmp_path):
    session, _case = opened(slope_run(tmp_path / "run", lambda t: 1.0))
    for wrong, said in (
        ({"maps": ["salt"]}, "there are depth"),
        ({"crs": "somewhere"}, "EPSG:25832"),
        ({"when": "never"}, "none of"),
        ({"source": "none"}, "no output"),
        ({"when": "the whole run", "span": (50, 60)}, "no output between"),
    ):
        with pytest.raises((ValueError, KeyError), match=said):
            session.gis_job(tmp_path / "out", **wrong)
    with pytest.raises(ValueError, match="million"):
        session.export_gis(tmp_path / "out", cell=0.001)
    with pytest.raises(ValueError, match="larger step"):
        session.export_gis(tmp_path / "out", contours=0.001)
    flume = opened(basin(tmp_path / "flume", "SFLOW", cells=(20, 1, 5)))[0]
    with pytest.raises(ValueError, match="flume"):
        flume.export_gis(tmp_path / "out", maps=["level"])
    assert not list((tmp_path / "out").glob("*.part"))
