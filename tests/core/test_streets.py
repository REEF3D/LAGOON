# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Streets drawn between the buildings of a run."""

import numpy as np
import pytest
from test_buildings import _bed, _block, _points

from lagoonviz.core import buildings, crowd, scenery, streets


def _town(cell=1.0, land=lambda x, y: 5.0 + 0.0 * x, small=False, apart=34.0):
    """Three by three blocks, ``apart`` from middle to middle."""
    x, y, z = _bed(cell, (260.0, 160.0), land)
    wide = 12.0 if small else 20.0
    for a in range(3):
        for b in range(3):
            middle = (50 + apart * a, 40 + apart * b)
            z = _block(x, y, z, middle, (wide, 0.8 * wide), 0.0, 6.0 if small else 11.0, None)
    bed = _points(x, y, z)
    return bed, buildings.find(bed, 0.0)


@pytest.mark.parametrize("cell", [1.0, 2.0])
def test_streets_lie_half_way_between_the_blocks(cell):
    bed, found = _town(cell)
    made = streets.plan(bed, 0.0, found)
    # in the middle between two columns and two rows of blocks, all along
    for at in ((67, 57), (67, 40), (101, 90), (50, 57), (84, 91)):
        assert made.at([at], made.road)[0] < -1.2, at
        assert made.at([at], made.paved)[0] < 0
    # not in a building, nor by its walls: there it is paved
    for house in found:
        middle = house.outline.mean(0)
        assert made.at([middle], made.road)[0] > 3
        beside = house.outline[:2].mean(0) - (0, 0.8)
        assert made.at([beside], made.road)[0] > 0 > made.at([beside], made.paved)[0]
    # far from all of them there is none
    assert made.at([(8, 150)], made.road)[0] > 3 and made.off(np.array([(8.0, 150.0)]), 1.0)[0]
    assert made.off(np.array([(-500.0, 9.0)]), 1.0)[0]
    # its middle goes along x or y
    assert np.mean(np.abs(made.along).max(1) > 0.97) > 0.6
    assert made.half.max() <= streets.HALF[1] + 1e-6


def test_small_houses_have_gardens_and_stand_in_rows():
    bed, found = _town(small=True, apart=22.0)
    assert streets.plan(bed, 0.0, found) is None  # (all of them one block: gardens)
    x, y, z = _bed(1.0, (180.0, 160.0))
    for a in range(5):
        for b in (50, 85):
            z = _block(x, y, z, (40 + 24 * a, b), (11, 9), 0.0, 6.0, None)
    bed = _points(x, y, z)
    made = streets.plan(bed, 0.0, buildings.find(bed, 0.0))
    assert made.at([(88, 67.5)], made.road)[0] < -1  # a street between the rows,
    assert made.at([(52, 50)], made.road)[0] > 3  # none from house to house,
    assert made.at([(40, 57.5)], made.paved)[0] > 0  # and gardens in front of them


def test_a_courtyard_is_paved():
    x, y, z = _bed()
    z = _block(x, y, _block(x, y, z, (100, 80), (50, 44)), (100, 80), (22, 18), 0.0, 0.0)
    bed = _points(x, y, z)
    made = streets.plan(bed, 0.0, buildings.find(bed, 0.0))
    assert made.at([(100, 80)], made.paved)[0] < 0 < made.at([(100, 80)], made.road)[0]
    assert not len(made.middle) and not len(streets.parking(made)[0])
    assert not streets.lamps(made, lambda xy: np.zeros(len(xy)), 0.0)


def test_none_under_water_on_steep_land_or_without_buildings():
    bed, found = _town()
    assert streets.plan(bed, 0.0, []) is None
    assert streets.plan(bed, 7.0, found) is None  # (the still water stands over the land)
    bed, found = _town(land=lambda x, y: 5.0 + 0.3 * x)
    assert len(found) == 9
    made = streets.plan(bed, 0.0, found)
    assert made is None or not len(made.middle)


def test_lamps_stand_at_the_kerb_and_cars_beside_them():
    bed, found = _town()
    made = streets.plan(bed, 0.0, found)
    posts, ways = streets._posts(made)
    assert len(posts) > 5
    road = made.at(posts, made.road)
    assert np.all((road > 0) & (road < 1.3))
    # the arm reaches over the road
    assert np.all(made.at(posts + 1.2 * ways, made.road) < 0)
    away = np.hypot(*(posts[:, None] - posts[None]).T) + 1e9 * np.eye(len(posts))
    assert away.min() > 0.5 * streets.LAMPS
    solids = streets.lamps(made, lambda xy: np.full(len(xy), 5.0), 0.0, 2.0)
    assert len(solids.lamps) == len(posts)
    assert solids.lamps[:, 3:6].max() <= 1.0  # (brighter, its glow turns green)
    assert solids.lamps[:, 2] == pytest.approx(10 + 5.38, abs=0.01)
    at, _ = streets.parking(made)
    assert len(at) > 20 and np.all(made.at(at, made.road) < -0.5)


def test_parked_cars_do_not_touch_and_stay_dry():
    bed, found = _town()
    made = streets.plan(bed, 0.0, found)
    high = np.where(bed[:, 0] < 90, 6.0, -np.inf)  # (the west is flooded)
    ground = crowd.ground_of(bed, high, 0.0)
    places, turns, kinds, paints = crowd.cars(ground, 3.0, streets=made)
    assert len(places) == len(turns) == len(kinds) == len(paints) > 3
    assert places[:, 0].min() > 88 and np.all(made.at(places, made.road) < -0.5)
    away = np.hypot(*(places[:, None, :2] - places[None, :, :2]).T) + 1e9 * np.eye(len(places))
    assert away.min() > 5.8


def test_no_tree_stands_in_a_street():
    bed, found = _town()
    bare, places, _ = buildings.without(bed, 0.0)
    land = scenery.survey(bare, 0.0)
    land.built = places
    land.streets = streets.plan(bed, 0.0, found)
    trees = scenery.trees(land, 0.0)
    assert len(trees)
    assert np.all(land.streets.off(trees[:, :2], 1.5))


def test_the_same_every_time_and_quick_in_a_large_town():
    import time

    x, y, z = _bed(2.0, (2600.0, 2000.0))
    blocks = (x % 60 > 20) & (y % 50 > 18)
    bed = _points(x, y, np.where(blocks, z + 12.0, z))
    found = buildings.find(bed, 0.0)
    began = time.perf_counter()
    made = streets.plan(bed, 0.0, found)
    assert time.perf_counter() - began < 40
    assert max(made.road.shape) <= streets.MOST + 1
    again = streets.plan(bed, 0.0, found)
    assert np.array_equal(made.road, again.road) and np.array_equal(made.middle, again.middle)
    assert len(streets._posts(made)[0]) <= streets.MOST_LAMPS


def test_nothing_to_go_by():
    assert streets.plan(np.zeros((0, 3)), 0.0, []) is None
    bed, found = _town()
    bed[::7] = np.nan
    assert np.isfinite(streets.plan(bed, 0.0, found).road).all()
