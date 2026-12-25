# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The one-click film (lagoonviz.core.auto_film)."""

import beach_case
import numpy as np
import pytest

from lagoonviz.core import Session, auto_film
from lagoonviz.core.shots import plan, shot


def _facts(**more):
    x, y = np.meshgrid(np.linspace(0, 200, 60), np.linspace(0, 200, 60))
    wall = np.where(abs(x - 120) < 6, 6.0, -10.0)
    ground = [np.column_stack([x.ravel(), y.ravel(), wall.ravel()])]
    given = {
        "low": np.zeros(2),
        "high": np.full(2, 200.0),
        "level": 0.0,
        "crest": 2.0,
        "times": (0.0, 100.0),
        "sea": np.array([-1.0, 0.0]),
        "line": np.array([[120.0, 20.0], [120.0, 180.0]]),
        "top": 6.0,
        "stands": True,
        "wave": np.array([110.0, 90.0, 2.0]),
        "wave_time": 62.0,
        "ground": ground,
    }
    return auto_film.Facts(**(given | more))


def test_the_shots_are_shots_and_lie_in_the_run():
    found = [shot(s) for s in auto_film.moves(_facts())]
    names = [s["name"] for s in found]
    assert names[0] == "Overview" and names[-1] == "Back out"
    assert "Along the structure" in names and "The largest wave" in names
    for s in found:
        assert 0 <= s["start"] < s["end"] <= 100
        assert (s["end"] - s["start"]) / s["speed"] == pytest.approx(auto_film.LONG)
    big = found[names.index("The largest wave")]
    assert big["start"] < 62 < big["end"]


def test_the_camera_stays_over_the_water_and_what_stands_in_it():
    facts = _facts()
    for picture in plan([shot(s) for s in auto_film.moves(facts)], 5):
        x, y, z = picture.camera["position"]
        assert z > 2.0  # the crests
        if abs(x - 120) < 6 and 0 < y < 200:
            assert z > 6.0
        assert np.isclose(np.linalg.norm(picture.camera["rotation"]), 1.0)


def test_the_flight_is_on_the_sea_side():
    flight = next(s for s in auto_film.moves(_facts()) if s["name"].startswith("Along"))
    assert flight["view"]["position"][0] < 115 and flight["to"]["position"][0] < 115
    assert abs(flight["to"]["position"][1] - flight["view"]["position"][1]) > 50


def test_a_flood_is_seen_whole_in_the_overview():
    found = auto_film.moves(_facts(floods=True))
    assert (found[0]["start"], found[0]["end"]) == (0.0, 100.0)


def test_a_run_shorter_than_a_shot_is_slowed_down():
    found = [shot(s) for s in auto_film.moves(_facts(times=(0.0, 1.0), wave_time=0.5))]
    assert all(0 <= s["start"] < s["end"] <= 1.0 for s in found)
    assert found[0]["speed"] == pytest.approx(1 / auto_film.LONG)
    assert auto_film.moves(_facts(times=(2.0, 2.0))) == []


def test_the_shots_of_a_case_are_found_from_its_results(tmp_path):
    session = Session()
    session.open_case(beach_case.make(tmp_path / "beach"))
    facts = auto_film.scout(session)
    assert facts.level == pytest.approx(beach_case.LEVEL, abs=0.05)
    assert facts.sea[0] < -0.8  # the deep water is at low x
    assert not facts.stands and facts.body == ""
    count = session.suggest_shots()
    assert count == len(session.scene.shots) >= 4
    assert session.suggest_shots(add=True) == count and len(session.scene.shots) == 2 * count
    assert Session().suggest_shots() == 0


def test_the_low_view_has_water_before_it():
    """Land lies where the open sea was thought to be: the camera goes elsewhere."""
    x, y = np.meshgrid(np.linspace(0, 200, 60), np.linspace(0, 200, 60))
    land = np.where(x < 95, 5.0, -10.0)
    ground = [np.column_stack([x.ravel(), y.ravel(), land.ravel()])]
    found = auto_film.moves(_facts(ground=ground, line=np.array([[118.0, 40], [122.0, 160]])))
    low = next(s for s in found if s["name"].startswith("Low"))
    for state in (low["view"], low["to"]):
        assert state["position"][0] > 95 and state["position"][2] < 12
