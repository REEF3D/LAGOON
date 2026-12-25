# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The weather and season of the Sea and Harbour looks (lagoonviz.core.weather)."""

import numpy as np
import pytest

from lagoonviz.core.looks import SKIES, sea_options
from lagoonviz.core.weather import Weather, fall, weather


def test_a_storm_brings_rain_and_mist_by_itself():
    now = weather(sea_options(), "storm")
    assert now.storm == 1 and now.rain > 0.5 and now.mist > 0.3
    assert "storm" in SKIES
    fair = weather(sea_options(), "fair")
    assert (fair.rain, fair.mist, fair.storm, fair.sight) == (0, 0, 0, None)


def test_one_sees_less_far_the_thicker_the_mist():
    sights = [Weather(mist=m).sight for m in (0.1, 0.5, 1.0)]
    assert sights[0] > sights[1] > sights[2] > 100
    assert sights[0] > 5000 and sights[2] < 300


def test_a_time_has_one_rain_and_a_drop_falls():
    rain = Weather(rain=1.0)
    ways, seen = fall((10, 20, 5), 3.0, rain)
    again, _ = fall((10, 20, 5), 3.0, rain)
    assert np.array_equal(ways, again) and len(ways) > 1000
    assert (ways[:, 1, 2] < ways[:, 0, 2]).all()
    assert (seen >= 0).all() and (seen <= 1).all()
    # all of them round the camera
    assert np.linalg.norm(ways.mean(axis=1) - (10, 20, 5), axis=1).max() < 110


def test_drops_stay_in_the_air_while_the_camera_moves():
    """Seen from a step aside most are at the same places."""
    a, _ = fall((0, 0, 0), 1.0, Weather(rain=1.0))
    b, _ = fall((0.5, 0, 0), 1.0, Weather(rain=1.0))
    there = {tuple(p) for p in np.round(a[:, 0], 2)}
    same = sum(tuple(p) in there for p in np.round(b[:, 0], 2))
    assert same > 0.8 * len(b)


def test_snow_in_winter():
    snow, rain = Weather(rain=1.0, season="winter"), Weather(rain=1.0)
    assert snow.snows and not rain.snows
    drop, flake = (np.ptp(fall((0, 0, 0), 0.0, w)[0][..., 2], axis=1).max() for w in (rain, snow))
    assert flake < 0.3 * drop
    assert len(fall((0, 0, 0), 0.0, Weather())[0]) == 0


def test_a_season_is_one_of_three():
    assert sea_options({"season": "autumn"})["season"] == "autumn"
    with pytest.raises(ValueError, match="summer, autumn, winter"):
        sea_options({"season": "spring"})
