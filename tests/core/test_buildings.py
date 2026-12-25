# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The buildings of a run: found in its bed, and drawn with walls and roofs."""

import numpy as np
import pytest

from lagoonviz.core import buildings, scenery


def _bed(cell=1.0, size=(200.0, 160.0), land=lambda x, y: 5.0 + 0.0 * x):
    x, y = np.meshgrid(np.arange(0, size[0], cell), np.arange(0, size[1], cell), indexing="ij")
    return x, y, np.asarray(land(x, y), float)


def _block(x, y, z, middle, size, turn=0.0, high=8.0, over=5.0):
    """``z`` with a block on it: its top level, or as high over the land everywhere."""
    dx, dy = x - middle[0], y - middle[1]
    u, v = dx * np.cos(turn) + dy * np.sin(turn), dy * np.cos(turn) - dx * np.sin(turn)
    there = (abs(u) < size[0] / 2) & (abs(v) < size[1] / 2)
    return np.where(there, z + high if over is None else over + high, z)


def _points(x, y, z):
    return np.column_stack([x.ravel(), y.ravel(), z.ravel()])


def _middles(found):
    return np.array(sorted(tuple(b.outline.mean(0)) for b in found))


@pytest.mark.parametrize("cell", [0.5, 1.0, 2.0, 3.0])
@pytest.mark.parametrize("turn", [0.0, 0.4])
def test_a_block_is_a_building_with_its_walls_where_the_beds_are(cell, turn):
    x, y, z = _bed(cell)
    points = _points(x, y, _block(x, y, z, (100, 80), (30, 14), turn))
    (house,) = buildings.find(points, 0.0)
    assert len(house.outline) == 4 and house.height == pytest.approx(8.0, abs=0.1)
    assert np.allclose(house.outline.mean(0), (100, 80), atol=1.0 * cell)
    sides = np.sort(np.linalg.norm(np.roll(house.outline, -1, 0) - house.outline, axis=1))
    # as long as the block, and a cell at each end: where the bed has come down
    assert 14 - cell < sides[0] < 14 + 3.9 * max(cell, 1.0)
    assert 30 - cell < sides[-1] < 30 + 3.9 * max(cell, 1.0)
    assert buildings._area(house.outline) > 0
    # nothing of the block stands outside its walls
    way = house.outline[1] - house.outline[0]
    way = way / np.hypot(*way)
    side = np.array([-way[1], way[0]])
    high = points[points[:, 2] > 8.0][:, :2]
    for axis in (way, side):
        reach = house.outline @ axis
        assert (high @ axis).min() > reach.min() - 0.01
        assert (high @ axis).max() < reach.max() + 0.01


def test_a_row_of_houses_is_one_house_each_and_they_share_their_walls():
    x, y, z = _bed()
    for k in range(5):
        z = _block(x, y, z, (50.5 + 9 * k, 80), (9.01, 12), 0.0, 6.0 + 2.0 * (k % 2))
    found = sorted(buildings.find(_points(x, y, z), 0.0), key=lambda b: b.outline[:, 0].min())
    assert len(found) == 5 and len({b.part for b in found}) == 1
    for one, two in zip(found[:-1], found[1:], strict=True):
        gap = two.outline[:, 0].min() - one.outline[:, 0].max()
        assert 0 < gap < 0.3


@pytest.mark.parametrize("turn", [0.12, 0.3, 0.6])
def test_the_bed_stays_within_the_walls_of_a_corner_house_however_it_is_turned(turn):
    from matplotlib.path import Path

    x, y, z = _bed()
    c, s = np.cos(turn), np.sin(turn)
    z = _block(x, y, z, (90, 80), (44, 13), turn)
    end = (90 + 15.5 * c - 15.5 * s, 80 + 15.5 * s + 15.5 * c)
    points = _points(x, y, _block(x, y, z, end, (13, 44), turn))
    (house,) = buildings.find(points, 0.0)
    assert len(house.outline) >= 6
    high = points[points[:, 2] > 8.0][:, :2]
    assert Path(house.outline).contains_points(high, radius=0.01).all()
    d = np.roll(house.outline, -1, 0) - house.outline
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    assert np.abs(np.sum(d * np.roll(d, 1, 0), axis=1)).max() < 1e-6  # (square corners)


def test_corners_and_courtyards():
    x, y, z = _bed()
    corner = _block(x, y, _block(x, y, z, (60, 60), (50, 12)), (79, 80), (12, 50))
    (house,) = buildings.find(_points(x, y, corner), 0.0)
    assert len(house.outline) in (6, 8) and not house.holes
    yard = _block(x, y, _block(x, y, z, (100, 80), (50, 44)), (100, 80), (22, 18), 0.0, 0.0)
    (house,) = buildings.find(_points(x, y, yard), 0.0)
    assert len(house.holes) == 1 and buildings._area(house.holes[0]) < 0
    assert house.area == pytest.approx(50 * 44 - 22 * 18, rel=0.15)


@pytest.mark.parametrize("over", [None, 40.0])
def test_a_town_on_a_hillside(over):
    """Blocks with a level top and such as were put onto the land, on slopes of 1 in 5."""
    x, y, z = _bed(land=lambda x, y: 5.0 + 0.2 * x + 3 * np.sin(y / 30))
    if over is None:
        for a in (40, 90, 140):
            for b in (40, 110):
                z = _block(x, y, z, (a, b), (16, 11), 0.3 * a, 7.0, None)
        assert len(buildings.find(_points(x, y, z), 0.0)) == 6
    else:
        z = _block(x, y, z, (150, 80), (16, 11), 0.3, 6.0, over)
        (house,) = buildings.find(_points(x, y, z), 0.0)
        assert np.ptp(house.ground) > 1.5  # (its foot follows the land)


def test_what_is_no_building():
    x, y, land = _bed(land=lambda x, y: np.clip(0.05 * (x - 60), -6, 9))
    bed = {
        "the land": land,
        "a hill": land + 14 * np.exp(-((x - 140) ** 2 + (y - 80) ** 2) / 600),
        "a rock": land + 7 * np.sqrt(np.clip(1 - ((x - 140) ** 2 + (y - 80) ** 2) / 90, 0, 1)),
        "a quay": np.where((x > 70) & (y > 100), 6.0, land),
        "a cliff": np.where(x > 120, land + 20, land),
        "a wall": np.where((abs(x - 140) < 1.1) & (y > 20) & (y < 140), land + 4, land),
        "a pier": np.where((abs(y - 80) < 6) & (x < 40) & (x > 10), 4.0, land),
        "a pit": _block(x, y, land, (150, 80), (30, 20), 0.0, -6.0, None),
        "a kerb": _block(x, y, land, (150, 80), (30, 20), 0.0, 0.5, None),
    }
    for name, z in bed.items():
        assert not buildings.find(_points(x, y, z), 0.0), name


def test_beds_with_nothing_to_find():
    assert buildings.find(np.zeros((0, 3))) == []
    assert buildings.find(np.full((50, 3), np.nan)) == []
    line = np.column_stack([np.arange(100.0), np.zeros(100), np.zeros(100)])
    assert buildings.find(line) == []  # (a flume in 2D)
    x, y, z = _bed(0.02, (4.0, 1.0), lambda x, y: 0.1 * x)  # a flume
    assert buildings.find(_points(x, y, _block(x, y, z, (2, 0.5), (0.4, 0.3), 0, 0.3, 0))) == []
    assert not buildings.dressed([])


def test_scattered_points_and_holes_in_the_bed():
    x, y, z = _bed()
    points = _points(x, y, _block(x, y, z, (100, 80), (30, 14)))
    r = np.random.default_rng(1)
    points[r.random(len(points)) < 0.02] = np.nan
    points = points[r.permutation(len(points))]
    (house,) = buildings.find(points, 0.0)
    assert np.allclose(house.outline.mean(0), (100, 80), atol=1.0)


def test_the_land_without_its_buildings():
    x, y, z = _bed(land=lambda x, y: 5 + 0.02 * x)
    bed = _points(x, y, _block(x, y, z, (100, 80), (30, 14)))
    bare, places, found = buildings.without(bed, 0.0)
    assert np.abs(bare[:, 2] - _points(x, y, z)[:, 2]).max() < 0.6
    assert len(found) == 1 and len(places) > 300 and np.abs(places.mean(0) - (100, 80)).max() < 1
    same, none, _ = buildings.without(_points(x, y, z), 0.0)
    assert not len(none) and np.array_equal(same, _points(x, y, z))


def _made(**options):
    x, y, z = _bed()
    z = _block(x, y, z, (60, 50), (12, 9), 0.2)
    z = _block(x, y, z, (120, 50), (40, 40), 0.0, 14.0)
    z = _block(x, y, _block(x, y, z, (100, 120), (50, 44)), (100, 120), (22, 18), 0.0, 0.0)
    found = buildings.find(_points(x, y, z), 0.0)
    return found, buildings.dressed(found, 0.0, **options)


def test_walls_know_where_their_windows_are():
    found, made = _made()
    walls = made["facade"]
    assert len(walls.points) == 2 * sum(
        len(b.outline) + sum(len(h) for h in b.holes) for b in found
    )
    assert walls.rest.shape == (len(walls.points), 3, 4)
    along, over, kind, size = walls.rest.reshape(-1, 4).T
    long, floors, high = kind % 1000, (-size - 1) // 256, (-size - 1) % 256
    assert along.min() == 0 and np.all(along <= long + 0.1) and over.min() < 0
    # floors are as high as floors are
    assert np.all((high / floors > 2.0) & (high / floors < 9.5))
    # one door each
    doors = np.unique(np.round(walls.points[(kind // 1000 > 3).reshape(-1, 3).all(1)].min(1), 2))
    assert len(doors)
    assert np.isfinite(walls.points).all()
    # outwards: away from the middle of the smallest one
    house = min(found, key=lambda b: b.area)
    middle = house.outline.mean(0)
    p = walls.points
    near = np.linalg.norm(p.mean(1)[:, :2] - middle, axis=1) < 12
    n = np.cross(p[near, 1] - p[near, 0], p[near, 2] - p[near, 0])
    assert np.all(np.sum(n[:, :2] * (p[near].mean(1)[:, :2] - middle), axis=1) > 0)


def test_walls_are_as_high_as_the_beds_and_the_courtyard_is_open():
    found, made = _made()
    assert {"facade", "gravel", "roof"} <= set(made)
    top = made["facade"].points[..., 2].max()
    assert 5 + 14 < top < 5 + 14 + 1.2  # (a parapet)
    middles = made["gravel"].points.mean(1)
    assert not np.any(np.abs(middles[:, :2] - (100, 120)).max(1) < 7)
    corners = made["gravel"].points[..., :2]
    one, two = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    covered = 0.5 * np.sum(one[:, 0] * two[:, 1] - one[:, 1] * two[:, 0])
    flat = [b for b in found if b.holes or b.area > 1000]
    assert covered == pytest.approx(sum(b.area for b in flat), rel=0.02)


def test_the_same_town_every_time_and_each_house_by_itself():
    found, made = _made()
    _, again = _made()
    for name, solid in made.items():
        assert np.array_equal(solid.points, again[name].points)
        assert np.array_equal(solid.colors, again[name].colors)
    alone = buildings.dressed(found[:1], 0.0)["facade"]
    assert np.array_equal(alone.colors, made["facade"].colors[: len(alone.colors)])


def test_heights_drawn_exaggerated():
    _, plain = _made()
    _, twice = _made(stretched=2.0)
    walls, high = plain["facade"].points[..., 2].max(), twice["facade"].points[..., 2].max()
    assert high == pytest.approx(2 * walls, abs=1.5)
    kind = [np.unique((-m["facade"].rest[..., 3] - 1) // 256) for m in (plain, twice)]
    assert np.array_equal(*kind)  # (as many floors)


def test_no_tree_stands_on_a_building_and_the_shore_goes_on_without_them():
    x, y, z = _bed(2.0, (400.0, 300.0), lambda x, y: np.clip(0.1 * (x - 40), -4, 6))
    z = _block(x, y, z, (398, 150), (60, 60), 0.0, 20.0, 6.0)  # (at the edge)
    bed = _points(x, y, z)
    bare, places, _ = buildings.without(bed, 0.0)
    assert len(places)
    land = scenery.survey(bare, 0.0)
    land.built = places
    trees = scenery.trees(land, 0.0)
    on = (abs(trees[:, 0] - 385) < 18) & (abs(trees[:, 1] - 150) < 30)
    assert not on.any()
    beyond = (trees[:, 0] > 402) & (trees[:, 0] < 440) & (abs(trees[:, 1] - 150) < 30)
    assert not beyond.any() or trees[beyond, 2].max() < 12


def test_a_large_town_is_quick():
    import time

    x, y, z = _bed(2.0, (3000.0, 2000.0))
    k = np.zeros_like(z)
    k[(x % 40 > 14) & (y % 34 > 14)] = 1
    z = z + k * (6 + 3 * ((x // 40 + y // 34) % 4))
    began = time.perf_counter()
    found = buildings.find(_points(x, y, z), 0.0)
    made = buildings.dressed(found, 0.0)
    assert len(found) > 4000 - 1 or len(found) > 0.9 * 75 * 58
    assert time.perf_counter() - began < 60
    assert sum(len(s.points) for s in made.values()) < 600_000


def test_on_a_slope_floors_are_level_and_the_door_is_uphill():
    x, y, z = _bed(land=lambda x, y: 5.0 + 0.2 * x)
    points = _points(x, y, _block(x, y, z, (100, 80), (30, 14), 0.0, 9.0, 25.0))
    (house,) = buildings.find(points, 0.0)
    walls = buildings.dressed([house], 0.0)["facade"]
    rest, p = walls.rest.reshape(-1, 4), walls.points.reshape(-1, 3)
    floors, high = (-rest[:, 3] - 1) // 256, (-rest[:, 3] - 1) % 256
    each = high / floors
    assert np.ptp(each) < 0.05
    level = (p[:, 2] - rest[:, 1]) / each[0]  # the lowest floor of each wall
    assert np.abs(level - level[0] - np.round(level - level[0])).max() < 0.05
    assert floors[p[:, 0] < 86].max() > floors[p[:, 0] > 114].min()
    door = p[rest[:, 2] // 1000 > 3]
    assert len(door) and door[:, 0].min() > 114


def test_a_camera_stays_over_the_roofs():
    found, made = _made()
    x, y, z = _bed()
    z = _block(x, y, z, (60, 50), (12, 9), 0.2)
    z = _block(x, y, z, (120, 50), (40, 40), 0.0, 14.0)
    bed = _points(x, y, z)
    over = buildings.roofed(bed, 0.0)
    drawn = np.concatenate([s.points.reshape(-1, 3) for s in made.values()])
    for middle in ((60, 50), (120, 50)):
        near = np.abs(drawn[:, :2] - middle).max(1) < 25
        here = np.abs(bed[:, :2] - middle).max(1) < 25
        assert over[here, 2].max() >= drawn[near, 2].max()
    away = np.abs(bed[:, :2] - (120, 120)).max(1) < 20
    assert np.array_equal(over[away], bed[away])


def _as_reef3d_writes_it(z):
    """The bed at the corners of the cells: the mean of the (up to four) cells round each."""
    padded = np.pad(z, 1, mode="edge")
    return 0.25 * (padded[:-1, :-1] + padded[1:, :-1] + padded[:-1, 1:] + padded[1:, 1:])


def _suburb(cell):
    """Low houses, turned, 3 m over sloping land and few metres apart, as a flood model has
    them; and their middles."""
    x, y, land = _bed(cell, land=lambda x, y: 17.0 + 0.03 * x + 0.02 * y)
    z, middles = land, []
    for a in range(5):
        for b in range(3):
            turn = 0.25
            u, v = 24.0 * a, 42.0 * b
            at = (
                45 + np.cos(turn) * u - np.sin(turn) * v,
                25 + np.sin(turn) * u + np.cos(turn) * v,
            )
            middles.append(at)
            z = np.where(_block(x, y, np.zeros_like(x), at, (17, 14), turn, 1.0, 0.0) > 0,
                         land + 3.0, z)  # fmt: skip
    points = np.arange(z.shape[0] + 1) * cell, np.arange(z.shape[1] + 1) * cell
    gx, gy = np.meshgrid(*(p - 0.5 * cell for p in points), indexing="ij")
    return _points(gx, gy, _as_reef3d_writes_it(z)), np.array(middles)


@pytest.mark.parametrize("cell", [1.0, 2.0])
def test_houses_in_a_bed_as_reef3d_writes_it(cell):
    """Each wall is drawn out over two or three points there, and does not fall at once."""
    bed, middles = _suburb(cell)
    found = buildings.find(bed, 0.0)
    assert len(found) == len(middles)
    for house in found:
        away = np.hypot(*(middles - house.outline.mean(0)).T)
        assert away.min() < 1.6
        assert house.height == pytest.approx(3.0, abs=0.6)
        # its walls stand where they are in the run, not at the foot of the slope
        assert 0.8 * 17 * 14 < house.area < (1.4 if cell < 2 else 1.7) * 17 * 14


def test_an_outflow_trench_along_the_edge_is_not_the_land():
    x, y, z = _bed(2.0, land=lambda x, y: 17.0 - 0.01 * x)
    z = np.where((x > 184) | (y > 146), 5.0, z)
    z = _block(x, y, z, (150, 110), (24, 14), 0.3, 4.0, None)
    z = _block(x, y, z, (100, 60), (24, 14), 0.3, 4.0, None)
    bed = _points(x, y, z)
    assert len(buildings.find(bed, 0.0)) == 2
    land = buildings.level_ground(bed)
    assert land[:, 2].min() > 14.5
    kept = (bed[:, 0] < 178) & (bed[:, 1] < 140)
    assert np.array_equal(land[kept], bed[kept])
    # a canal through the domain and a shore are land and water of their own
    canal = _points(x, y, np.where(abs(x - 100) < 9, 5.0, 17.0))
    assert np.array_equal(buildings.level_ground(canal), canal)
    shore = _points(x, y, np.clip(0.2 * (x - 60), -6, 8))
    assert np.array_equal(buildings.level_ground(shore), shore)
