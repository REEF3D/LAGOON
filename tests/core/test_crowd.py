# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""People, cars and flotsam (lagoonviz.core.figures, crowd and debris)."""

import numpy as np
import pytest

from lagoonviz.core import crowd, debris, figures


@pytest.mark.parametrize("way", range(figures.STANDS + figures.STRIDES))
def test_a_person_is_as_tall_as_one_and_stands_on_the_ground(way):
    points = np.concatenate([s.points.reshape(-1, 3) for s in figures.person(0, way).values()])
    assert 1.6 < points[:, 2].max() < 1.85
    assert abs(points[:, 2].min()) < 0.05


@pytest.mark.parametrize("shape", figures.CARS)
def test_a_car_has_its_wheels_on_the_ground(shape):
    points = np.concatenate([s.points.reshape(-1, 3) for s in figures.car(shape, 0).values()])
    size = np.ptp(points, axis=0)
    assert 3.8 < size[0] < 5.3 and 1.7 < size[1] < 2.1 and 1.4 < size[2] < 2.1
    assert abs(points[:, 2].min()) < 0.02


@pytest.mark.parametrize("what", figures.FLOTSAM)
def test_flotsam_lies_in_the_water(what):
    points = np.concatenate([s.points.reshape(-1, 3) for s in figures.flotsam(what).values()])
    assert points[:, 2].min() < 0 < points[:, 2].max()


def _bed(houses=False):
    x, y = np.meshgrid(np.arange(0, 200.0, 2), np.arange(0, 160.0, 2), indexing="ij")
    z = np.clip((x - 60) * 0.05, -3, 4)
    if houses:
        z = np.where((abs(x - 140) < 10) & (abs(y - 80) < 9), z + 8.0, z)
        z = np.where((abs(x - 176) < 8) & (abs(y - 40) < 9), z + 7.0, z)
    return np.column_stack([x.ravel(), y.ravel(), z.ravel()])


def _high(bed, water=1.0):
    return np.where(bed[:, 2] < water, water, -np.inf)


def test_nobody_stands_where_the_water_comes_to_and_all_on_the_ground():
    bed = _bed()
    people = crowd.people(crowd.ground_of(bed, _high(bed), 0.0))
    assert len(people) > 5
    for time in (0.0, 13.0, 400.0):
        places, _, ways = people.now(time)
        assert places[:, 0].min() > 80  # (where the ground is over the water)
        ground = np.clip((places[:, 0] - 60) * 0.05, -3, 4)
        assert abs(places[:, 2] - ground).max() < 0.2
        assert ways.max() < figures.STANDS + figures.STRIDES
    again = crowd.people(crowd.ground_of(bed, _high(bed), 0.0))
    assert np.array_equal(people.at, again.at)


def test_those_who_walk_do_not_slide():
    """A stride's pictures go with the way walked."""
    bed = _bed()
    people = crowd.people(crowd.ground_of(bed, _high(bed), 0.0))
    walks = np.linalg.norm(people.to - people.at, axis=1) > 0.1
    assert walks.any()
    a, b = people.now(5.0)[0], people.now(5.5)[0]
    moved = np.linalg.norm(b - a, axis=1)
    assert np.allclose(moved[~walks], 0)
    assert np.median(moved[walks]) == pytest.approx(0.5 * figures.WALKS, rel=0.02)


def test_nobody_on_the_roofs_and_the_cars_along_the_walls():
    bed = _bed(houses=True)
    ground = crowd.ground_of(bed, _high(bed), 0.0)
    roof = bed[:, 2] > 8
    assert roof.any() and not ground.dry[roof].any()
    people = crowd.people(ground, 3.0)
    assert people.at[:, 2].max() < 5
    places, turns, kinds, paints = crowd.cars(ground)
    assert len(places) and len(places) == len(turns) == len(kinds) == len(paints)
    off = np.maximum(abs(places[:, 0] - 140) - 10, abs(places[:, 1] - 80) - 9)
    other = np.maximum(abs(places[:, 0] - 176) - 8, abs(places[:, 1] - 40) - 9)
    assert (np.minimum(off, other) > 0).all() and (np.minimum(off, other) < 9).all()


def test_a_quay_has_people_behind_its_edge():
    people = crowd.on_quay((0, 0), (200, 0), 3.0)
    assert len(people) > 3
    assert (people.at[:, 1] > 5).all() and np.allclose(people.at[:, 2], 3.06)


def _river(speed=1.0, front=40.0):
    """Water that comes along x behind a front."""

    def water(time):
        def at(xy):
            wet = xy[:, 0] < front + speed * time
            return np.column_stack([np.full(len(xy), speed), np.zeros(len(xy))]), wet

        return at

    return water


def test_flotsam_waits_for_the_water_and_goes_with_it():
    starts = np.array([[10.0, 5.0], [80.0, 5.0]])
    made = debris.Debris(np.arange(0, 101.0), _river(), starts, 2.0)
    early = made.at(20.0)[0]
    assert np.allclose(early[1], starts[1])  # still dry there
    assert 14 < early[0, 0] - 10 < 21
    late = made.at(90.0)[0]
    assert late[1, 0] > 100


def test_a_time_has_one_place_for_each_however_it_is_reached():
    starts = np.random.default_rng(1).uniform(0, 100, (30, 2))
    one = debris.Debris(np.arange(0, 101.0), _river(), starts, 2.0)
    for time in (3.0, 77.0, 12.5, 50.25):
        there = one.at(time)
    other = debris.Debris(np.arange(0, 101.0), _river(), starts, 2.0).at(50.25)
    assert np.allclose(there[0], other[0]) and np.allclose(there[1], other[1])


def test_flotsam_starts_where_the_flood_will_be():
    first = np.zeros((50, 80), bool)
    first[:, :10] = True
    ever = np.zeros((50, 80), bool)
    ever[:, :60] = True
    xy = debris.starts((0.0, 0.0), 2.0, first, ever, 1.0)
    assert len(xy) > 50 and xy[:, 0].max() < 120
    assert (xy[:, 0] > 20).mean() > 0.7
    assert len(debris.starts((0.0, 0.0), 2.0, first & False, ever & False, 1.0)) == 0


def test_cars_beside_houses_stand_in_no_building():
    from lagoonviz.core import scenery

    n = 200
    land = scenery.Land(
        np.zeros(2),
        5.0,
        np.full((n, n), 4.0, np.float32),
        np.zeros((n, n), bool),
        np.full((n, n), 900.0, np.float32),
    )
    built = scenery.houses(land, 0.0)
    places = built.places
    assert len(places) > 20
    walls = np.concatenate([built[k].points.reshape(-1, 3) for k in ("boards", "shed")])
    away = np.hypot(*(walls[:, None, :2] - places[None, :, :2]).T)
    assert away.min() > 2.7  # (half the longest car)


def test_heights_drawn_exaggerated_change_nothing_but_where_they_stand():
    """The same people and cars at the same places, each on the ground as it is drawn."""
    from types import SimpleNamespace

    from lagoonviz.render import figures_view

    bed, level = _bed(houses=True), 0.0
    ny, nx = 80, 100
    x, y = np.meshgrid(np.arange(nx) * 2.0 + 1.0, np.arange(ny) * 2.0 + 1.0)
    ground = np.clip((x - 60) * 0.05, -3, 4)

    def of(stretched):
        drawn = bed * (1.0, 1.0, stretched)
        picture = SimpleNamespace(
            highest=np.where(ground < 1.0, 1.0 * stretched, -1.0e9),
            low=(0.0, 0.0),
            cell=2.0,
            waves=1.0 * stretched,
        )
        return figures_view.crowds(
            drawn, picture, np.zeros((0, 3)), None, level, [], None, 1.0, 1.0, stretched
        )

    (people, parked), (tall, far) = of(1.0), of(5.0)
    assert len(people) > 3 and len(parked[0]) > 0
    np.testing.assert_allclose(tall.at[:, :2], people.at[:, :2])
    np.testing.assert_allclose(tall.at[:, 2], 5.0 * people.at[:, 2], atol=1e-9)
    np.testing.assert_allclose(tall.to[:, 2], 5.0 * people.to[:, 2], atol=1e-9)
    np.testing.assert_allclose(far[0][:, 2], 5.0 * parked[0][:, 2], atol=1e-9)
    np.testing.assert_allclose(tall.size, people.size)
