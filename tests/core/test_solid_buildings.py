# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Houses among solids: footprints, heights of columns, what is no house."""

import numpy as np
import pytest

from lagoonviz.core import buildings, solid_buildings


def prism(ring, low: float, high: float):
    """(points, triangles) of an upright block over an outline."""
    from lagoonviz.core.surroundings import triangulated

    ring = np.asarray(ring, float)
    n = len(ring)
    points = np.vstack([np.c_[ring, np.full(n, low)], np.c_[ring, np.full(n, high)]])
    k = np.arange(n)
    after = (k + 1) % n
    cap = np.asarray(triangulated(ring)).reshape(-1, 3)
    sides = [np.c_[k, after, after + n], np.c_[k, after + n, k + n]]
    return points, np.vstack([*sides, cap[:, ::-1], cap + n])


def cells(mask, step: float, low: float, high: float):
    """The triangles of a solid cut out of squares, as unconnected points."""
    out = []
    for i, j in np.argwhere(mask):
        box = step * np.array([(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)], float)
        points, triangles = prism(box, low, high)
        out.append(points[triangles].reshape(-1, 3))
    points = np.concatenate(out)
    return points, np.arange(len(points)).reshape(-1, 3)


def together(*solids):
    points, triangles, n = [], [], 0
    for p, t in solids:
        points.append(p)
        triangles.append(np.asarray(t) + n)
        n += len(p)
    return np.concatenate(points), np.concatenate(triangles)


def box(x, y, long, wide, turn=0.0):
    c, s = np.cos(turn), np.sin(turn)
    at = np.array([(-long, -wide), (long, -wide), (long, wide), (-long, wide)]) / 2.0
    return at @ np.array([[c, s], [-s, c]]) + (x, y)


def bed(size: float = 200.0, height=lambda x, y: 5.0 + 0.0 * x):
    x, y = (v.ravel() for v in np.meshgrid(*2 * [np.arange(0.0, size + 1.0, 4.0)]))
    return np.column_stack([x, y, height(x, y)])


def area(ring) -> float:
    return abs(buildings._area(np.asarray(ring)))


def test_a_turned_house_and_its_height() -> None:
    points, triangles = prism(box(60, 60, 14, 9, 0.5), 0.0, 11.0)
    (house,), (block,) = solid_buildings.find(points, triangles, bed(), 0.0)
    assert area(house.outline) == pytest.approx(126, rel=0.06)
    assert np.allclose(house.outline.mean(0), (60, 60), atol=0.3)
    assert house.height == pytest.approx(6.0, abs=0.01)
    assert len(block.triangles) == len(triangles)


@pytest.mark.parametrize("turn", [0.0, 0.35, 1.1])
def test_an_l_keeps_its_wing(turn) -> None:
    ring = np.array([(0, 0), (16, 0), (16, 7), (7, 7), (7, 18), (0, 18)], float)
    c, s = np.cos(turn), np.sin(turn)
    ring = ring @ np.array([[c, s], [-s, c]]) + (90, 90)
    (house,), _ = solid_buildings.find(*prism(ring, 5.0, 12.0), bed(), 0.0)
    assert len(house.outline) == 6
    assert area(house.outline) == pytest.approx(area(ring), rel=0.05)
    parts = buildings._wings(house.outline)
    assert [main for _, main in parts] == [True, False]


def test_a_house_cut_out_of_coarse_cells_is_drawn_straight() -> None:
    x, y = np.meshgrid(2.0 * np.arange(60) + 1, 2.0 * np.arange(60) + 1, indexing="ij")
    ring = box(60, 60, 26, 12, 0.6)
    mask = solid_buildings._within(ring, np.c_[x.ravel(), y.ravel()]).reshape(x.shape)
    points, triangles = cells(mask, 2.0, 0.0, 70.0)
    (house,), _ = solid_buildings.find(points, triangles, bed(), 0.0)
    assert len(house.outline) == 4
    assert area(house.outline) == pytest.approx(mask.sum() * 4.0, rel=0.02)
    way = house.outline[1] - house.outline[0]
    assert abs(np.sin(2 * (np.arctan2(way[1], way[0]) - 0.6))) < 0.35


def town(top: float = 70.0):
    solids = [
        prism(box(30 + 30 * i, 30 + 35 * j, 12 + i, 9 + j, 0.2 * i), 0.0, top)
        for i in range(4)
        for j in range(4)
    ]
    return together(*solids)


def test_columns_through_the_domain_get_floors_by_their_size() -> None:
    land = bed(height=lambda x, y: 5.0 + 0.05 * x)
    found, _ = solid_buildings.find(*town(), land, 0.0)
    assert len(found) == 16
    assert all(2.4 < h.top - h.ground.max() < 7.0 for h in found)
    again, _ = solid_buildings.find(*town(), land, 0.0)
    assert [h.top for h in again] == [h.top for h in found]
    # heights that say something stay
    kept, _ = solid_buildings.find(*town(14.0), land, 0.0)
    assert all(h.top == pytest.approx(14.0) for h in kept)


def test_what_is_no_house() -> None:
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    disc = np.c_[np.cos(a), np.sin(a)]
    land = bed(height=lambda x, y: np.where(x < 100, 5.0, -6.0))
    none = {
        "a tank": prism(60 + 9.0 * disc, 5.0, 14.0),
        "a pile": prism(60 + 0.6 * disc, 0.0, 30.0),
        "a wall": prism(box(60, 60, 40, 1.0), 5.0, 9.0),
        "a pier in the water": prism(box(160, 60, 12, 9), -6.0, 4.0),
        "a deck over the land": prism(box(60, 60, 30, 12), 11.0, 12.0),
        "a slab": prism(box(60, 60, 12, 9), 4.0, 6.0),
        "a post": prism(box(60, 60, 2.2, 2.2), 0.0, 20.0),
    }
    for name, solid in none.items():
        assert solid_buildings.find(*solid, land, 0.0)[0] == [], name
    # a pyramid
    points, _ = prism(box(60, 60, 12, 12), 5.0, 5.0)
    points = np.vstack([points[:4], (60, 60, 15.0)])
    sides = np.array([(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4), (0, 2, 1), (0, 3, 2)])
    assert solid_buildings.find(points, sides, land, 0.0)[0] == []
    # in a town a small one is a shed, and what is no house is left over
    mixed = together(town(12.0), prism(box(14, 14, 3, 3), 0.0, 9.0), prism(170 + 9.0 * disc, 5, 14))
    found, blocks = solid_buildings.find(*mixed, bed(), 0.0)
    assert min(area(h.outline) for h in found) == pytest.approx(9, rel=0.15)
    left = solid_buildings.bare(*mixed, blocks)
    assert np.hypot(*(left[:, :2] - 170).T).max() < 9.1


def test_nothing_to_find() -> None:
    empty = np.zeros((0, 3)), np.zeros((0, 3), int)
    assert solid_buildings.find(*empty, bed(), 0.0) == ([], [])
    points, triangles = prism(box(60, 60, 12, 9), 5.0, 11.0)
    points[0] = np.nan
    assert solid_buildings.find(points, triangles, bed(), 0.0) == ([], [])
    assert solid_buildings.find(*prism(box(60, 60, 12, 9), 5, 11), bed()[:3], 0.0) == ([], [])


def test_places_and_others() -> None:
    found, _ = solid_buildings.find(*town(12.0), bed(), 0.0)
    at = solid_buildings.places(found)
    assert solid_buildings.within(found, at, 0.1).all()
    assert not solid_buildings.within(found, np.array([(45.0, 47.0)])).any()
    assert solid_buildings.others(found, found[3:]) == found[:3]
    assert solid_buildings.others(found, []) == found


def test_wings_cover_the_outline() -> None:
    t = np.array([(0, 0), (20, 0), (20, 8), (13, 8), (13, 15), (7, 15), (7, 8), (0, 8)], float)
    parts = buildings._wings(t)
    assert [main for _, main in parts] == [True, False]
    main, wing = (ring for ring, _ in parts)
    assert area(main) == pytest.approx(160)
    # the wing's ridge runs out of the main roof, from its middle
    way = wing[1] - wing[0]
    assert abs(way[0]) < 1e-9 and abs(way[1]) == pytest.approx(11.0)
    skew = t.copy()
    skew[2] += (3.0, 1.0)
    assert buildings._wings(skew) == []
    house = buildings.Building(t, np.full(8, 5.0), 9.0, [])
    solids = buildings.dressed([house])
    top = max(float(s.points[..., 2].max()) for s in solids.values())
    assert 10.5 < top <= 9.0 + buildings.rise(house) + 0.3


def test_a_long_dam_at_the_edge_is_no_building_and_no_land() -> None:
    x, y = (v.ravel() for v in np.meshgrid(*2 * [np.arange(0.0, 301.0, 3.0)]))
    dam = (x < 13) & (y > 30)
    points = np.column_stack([x, y, np.where(dam, 60.0, 5.0 + 0.02 * y)])
    assert buildings.find(points, 0.0) == []
    assert buildings.level_ground(points)[:, 2].max() < 12.0
    # nor is what is not high, or a quay in the water, a dam
    for low, top, level in ((5.0, 9.0, 0.0), (-9.0, 3.0, 0.0)):
        quay = np.column_stack([x, y, np.where(dam, top, low)])
        assert np.array_equal(buildings.level_ground(quay, level), quay)
