# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""What the Harbour look draws round the results (lagoonviz.core.scenery): the ships found
among the bodies and what they are drawn as, quays, the land beyond the domain, trees."""

import numpy as np
import pytest
from harbour_case import LEVEL, bed, buoy, hull, make

from lagoonviz.core import Session, scenery
from lagoonviz.core.looks import SEA_OPTIONS, sea_options


def _turn(degrees, axis=2):
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    r = np.eye(3)
    r[i, i], r[j, j], r[i, j], r[j, i] = c, c, -s, s
    return r


def _mesh(*shapes):
    points = np.concatenate([s.reshape(-1, 3) for s in shapes])
    triangles = np.arange(len(points)).reshape(-1, 3)
    p = points.reshape(-1, 3, 3)
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return points, triangles, np.repeat(n, 3, 0)


def _bed():
    x, y = np.meshgrid(np.arange(-300, 301, 10.0), np.arange(-200, 201, 10.0))
    return np.stack([x, y, bed(x, y)], -1).reshape(-1, 3)


# ======================================================================== ships
def test_a_ship_is_found_and_a_buoy_is_not():
    r = _turn(35.0)
    place = np.array([40.0, -25.0, LEVEL])
    points, triangles, _ = _mesh(buoy((200, 0, LEVEL)), hull() @ r.T + place)
    (ship,) = scenery.find_ships(points, triangles, LEVEL)
    assert ship.length == pytest.approx(120, abs=0.5) and ship.beam == pytest.approx(18, abs=0.5)
    assert ship.deck == pytest.approx(6, abs=0.1) and ship.draft == pytest.approx(7, abs=0.1)
    assert ship.triangles.min() == 8  # (the buoy's eight come first)
    assert ship.frame[:3, 0] == pytest.approx(r[:, 0], abs=0.02)  # x to her bow
    assert ship.frame[:3, 3] == pytest.approx(place, abs=0.5)


def test_a_ship_is_carried_along_by_the_results():
    points, triangles, _ = _mesh(hull() + (0, 0, LEVEL))
    (ship,) = scenery.find_ships(points, triangles, LEVEL)
    r = _turn(20.0) @ _turn(4.0, 0) @ _turn(-1.5, 1)
    middle = np.array([0, 0, LEVEL])
    after = (points - middle) @ r.T + middle + (55.0, -8.0, 0.7)
    moved = ship.moved(after) @ np.linalg.inv(ship.frame)
    assert moved[:3, :3] == pytest.approx(r, abs=1e-6)
    assert points @ moved[:3, :3].T + moved[:3, 3] == pytest.approx(after, abs=1e-6)


@pytest.mark.parametrize("kind", ["container ship", "tanker", "bulk carrier"])
def test_a_ship_is_dressed_within_her_lines(kind):
    points, triangles, normals = _mesh(hull() + (0, 0, LEVEL))
    (ship,) = scenery.find_ships(points, triangles, LEVEL)
    solids = scenery.dress_ship(ship, points, triangles, normals, kind)
    assert set(solids) <= set(scenery.DETAILS) and ("container" in solids) == (
        kind == "container ship"
    )
    every = np.concatenate([s.points.reshape(-1, 3) for s in solids.values()])
    assert np.isfinite(every).all() and np.abs(every[:, 0]).max() < 66
    assert np.abs(every[:, 1]).max() < 12 and every[:, 2].max() < 60  # (bridge wings, a mast)
    again = scenery.dress_ship(ship, points, triangles, normals, kind)
    assert all(np.array_equal(solids[k].points, again[k].points) for k in solids)
    for solid in solids.values():
        assert np.linalg.norm(solid.normals, axis=2) == pytest.approx(1.0, abs=1e-3)
        assert (solid.colors >= 0).all() and (solid.colors <= 1).all()


def test_ships_come_the_longest_first_wherever_they_are():
    small = hull(80.0, 13.0)
    for a, b in ((-200, 200), (200, -200)):
        points, triangles, _ = _mesh(small + (a, 0, LEVEL), hull() + (b, 0, LEVEL))
        assert [round(s.length) for s in scenery.find_ships(points, triangles, LEVEL)] == [120, 80]


def test_the_deck_line_is_the_hulls_own():
    points, triangles, _ = _mesh(hull() + (0, 0, LEVEL))
    (ship,) = scenery.find_ships(points, triangles, LEVEL)
    assert len(ship.x) == 25 and ship.x[-1] == pytest.approx(60) and ship.half[-1] < 0.1
    assert ship.half[:18] == pytest.approx(9.0) and (np.diff(ship.half[18:]) < 0).all()


def test_what_is_no_ship_stays_as_it_is():
    short, wide = hull(30.0, 6.0), hull(120.0, 90.0)
    for shape in (short, wide, hull() + (0, 0, 30.0)):  # (and one that flies)
        points, triangles, _ = _mesh(shape + (0, 0, LEVEL))
        assert scenery.find_ships(points, triangles, LEVEL) == []


# ======================================================================== quays and land
def test_a_quay_stands_on_its_land_with_the_water_before_it():
    quay = {"start": (-150, 150), "end": (150, 150), "deep": 120.0, "top": None}
    top = scenery.quay_top(quay, _bed(), LEVEL)
    assert top == pytest.approx(LEVEL + 4.05, abs=0.01)
    frame = scenery.quay_frame(quay["start"], quay["end"], LEVEL)
    solids = scenery.dress_quay(quay["start"], quay["end"], top, LEVEL, 120.0)
    p = np.concatenate([s.points.reshape(-1, 3) for s in solids.values()])
    paved = solids["paving"].points.reshape(-1, 3) @ frame[:3, :3].T + frame[:3, 3]
    assert paved[:, 1].min() > 150 and paved[:, 1].max() == pytest.approx(270)
    assert np.linalg.det(frame[:3, :3]) == pytest.approx(1.0)
    assert 60 < p[:, 2].max() < 130  # cranes


def test_the_water_side_of_a_quay_comes_from_the_bed():
    assert scenery.water_on_the_left((-150, 150), (150, 150), _bed()) is False
    assert scenery.water_on_the_left((150, 150), (-150, 150), _bed()) is True
    assert scenery.water_on_the_left((0, 0), (1, 0), _bed()[:3]) is False  # it cannot say


def test_land_goes_on_beyond_the_domain_and_a_flume_has_none():
    ground = _bed()
    assert scenery.survey(ground / 10.0, LEVEL / 10) is None
    land = scenery.survey(ground, LEVEL)
    behind, sea = land.at(np.array([[0, 900.0], [0, 160]]), land.height), None
    assert (behind > 0).all()
    sea = land.at(np.array([[0.0, 0.0]]), land.height)
    assert sea[0] == pytest.approx(-12, abs=0.1)  # inside: the bed as it is
    points, triangles, _ = scenery.land_beyond(land, LEVEL)
    middle = points[triangles].mean(1)
    deep_inside = (np.abs(middle[:, 0]) < 280) & (np.abs(middle[:, 1]) < 180)
    assert len(triangles) and not deep_inside.any()
    keep = np.array([[0.0, 180.0, 0.0]])
    planted = scenery.trees(land, LEVEL, keep)
    assert 500 < len(planted) <= scenery.MOST_TREES
    assert np.hypot(*(planted[:, :2] - keep[0, :2]).T).min() >= 26
    assert (land.at(planted[:, :2], land.shore) > 0).all()  # none in the water
    assert np.array_equal(planted, scenery.trees(land, LEVEL, keep))
    # as dense as a wood where there is one, in no grid
    from scipy.spatial import cKDTree

    away = cKDTree(planted[:, :2]).query(planted[:, :2], k=2)[0][:, 1]
    assert 0.5 * scenery.IN_WOODS < np.median(away) < 1.2 * scenery.IN_WOODS


def test_behind_a_quay_is_land_also_where_the_domain_ends_in_water():
    ground = _bed()
    ground = ground[ground[:, 1] < 145]  # no land there in the run
    quay = {"start": (-150, 140), "end": (150, 140), "deep": 60.0, "top": LEVEL + 3}
    at = np.array([[0.0, 700.0]])
    without, with_it = (scenery.survey(ground, LEVEL, True, q) for q in ((), (quay,)))
    assert without.at(at, without.height)[0] < 0 < with_it.at(at, with_it.height)[0]


# ======================================================================== the session
def test_the_looks_have_their_own_options():
    sea, harbour = sea_options(), sea_options(None, "harbour")
    assert not any(sea[k] for k in ("grass", "land", "trees", "houses", "film"))
    assert all(harbour[k] for k in ("grass", "land", "trees", "houses", "film"))
    assert set(sea) == set(harbour) == set(SEA_OPTIONS)
    assert not sea_options({"trees": False}, "harbour")["trees"]  # chosen: in both
    # land in the Sea look too: with grass and trees, unless these were switched off
    coast = sea_options({"land": True}, "sea")
    assert coast["land"] and coast["grass"] and coast["trees"] and not coast["film"]
    assert not sea_options({"land": True, "trees": False})["trees"]
    for off, stays in (("trees", "houses"), ("houses", "trees")):  # each by itself
        options = sea_options({off: False}, "harbour")
        assert options[stays] and not options[off]
        options = sea_options({"land": True, off: False})
        assert options[stays] and not options[off]
    assert not sea_options({"land": False})["grass"]
    one = {"looks": {"sea": {"land": True}, "harbour": {"trees": False}}}  # each its own
    assert sea_options(one, "sea")["trees"] and not sea_options(one, "harbour")["trees"]
    assert not sea_options({"looks": {"harbour": {"land": True}}})["land"]


def test_each_look_keeps_its_own_land(tmp_path):
    session = Session()
    assert session.set_sea_look(land=True, ripples=0.5, look="sea")["trees"]
    assert session.set_sea_look(land=False, look="harbour")["land"] is False
    looks = {"sea": {"land": True}, "harbour": {"land": False}}
    assert session.scene.sea_look == {"ripples": 0.5, "looks": looks}
    session.save(tmp_path / "s.lagoon-session")
    assert Session.open(tmp_path / "s.lagoon-session").scene.sea_look == session.scene.sea_look
    assert Session.from_script(session.to_script()).scene.sea_look == session.scene.sea_look
    session.set_sea_look(land=True)  # without a look: for both
    assert session.scene.sea_look == {"ripples": 0.5, "land": True}
    with pytest.raises(ValueError, match="unknown look"):
        session.set_sea_look(land=True, look="studio")


def test_the_session_keeps_quays_and_ships(tmp_path):
    session, events = Session(), []
    session.open_case(make(tmp_path / "harbour"))
    session.scene.subscribe(lambda event, _id: events.append(event))
    quay = session.add_quay((150, 150), (-150, 150), deep=120)
    # the ends swapped: the water is on the right-hand side
    assert quay == {"start": (-150.0, 150.0), "end": (150.0, 150.0), "top": None, "deep": 120.0}
    assert events == ["sea_look"]
    session.set_property("body-1", "ship", "tanker")
    session.set_sea_look(trees=False)
    session.save(tmp_path / "s.lagoon-session")
    for back in (
        Session.open(tmp_path / "s.lagoon-session"),
        Session.from_script(session.to_script()),
    ):
        assert back.scene.quays == [quay] and back.scene.sea_look == {"trees": False}
        assert back.scene.get("body-1").properties["ship"] == "tanker"
    session.remove_quay()
    assert session.scene.quays == [] and "set_quays" not in session.to_script()
    with pytest.raises(ValueError, match="different ends"):
        session.add_quay((0, 0), (0, 0))
