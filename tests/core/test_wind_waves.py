# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The wind's short waves of the Sea look (lagoonviz.core.wind_waves)."""

import numpy as np
import pytest

from lagoonviz.core import Session
from lagoonviz.core.wind_waves import LEAST, WindWaves, exposure, own_time, peak_length


@pytest.mark.parametrize("height", [0.3, 1.2])
def test_they_have_the_height_asked_for(height):
    sea = WindWaves(height, 256)
    made = [sea.at(t) for t in np.linspace(0.0, 60.0, 9)]
    z = np.stack([m[..., 0] for m in made])
    assert 4.0 * z.std() == pytest.approx(height, rel=0.06)
    assert z.max() > -z.min()  # sharp crests, flat troughs
    slope = np.sqrt(np.mean([m[..., 3].mean() for m in made]))
    assert slope == pytest.approx(sea.slope, rel=0.12) and 0.05 < slope < 0.25
    assert np.array_equal(made[2], sea.at(15.0))  # a time has one picture


def test_they_tile_and_go_with_the_wind():
    sea = WindWaves(1.0, 256)
    z = sea.at(4.0)[..., 0]
    inside = np.abs(np.diff(z, axis=1)).max()
    assert np.abs(z[:, 0] - z[:, -1]).max() < 1.05 * inside
    later = sea.at(4.4)[..., 0]
    cell = sea.size / sea.texels
    ahead = [np.mean(np.roll(z, k, axis=1) * later) for k in range(-40, 41)]
    speed = (int(np.argmax(ahead)) - 40) * cell / 0.4
    assert speed == pytest.approx(np.sqrt(9.81 * peak_length(1.0) / (2 * np.pi)), rel=0.35)


def test_fast_films_have_slower_waves():
    assert own_time(12.0, None, 1.0) == own_time(12.0, 0.04, 1.0) == 12.0
    slow = own_time(12.0, 5.0, 1.0)
    assert 0 < slow < 2.0 and own_time(24.0, 5.0, 1.0) == pytest.approx(2 * slow)


def test_less_of_them_behind_a_breakwater():
    rng = np.random.default_rng(1)
    levels = rng.normal(0.0, 1.0, (24, 60, 100)).astype(np.float32)
    levels[:, :, 60:] *= 0.05  # sheltered
    levels[:, 20:30, 55:60] = np.nan  # the breakwater
    much = exposure(levels, 2.0, 1.0)
    assert much[:, 5:45].min() > 0.95 and much[:, 75:].max() == pytest.approx(LEAST)
    assert (exposure(0.001 * levels, 2.0, 1.0) == 1.0).all()  # a calm says nothing
    assert (exposure(levels[:2], 2.0, 1.0) == 1.0).all()


def test_none_by_themselves_and_kept_with_the_session():
    session = Session()
    assert session.set_sea_look()["wind_waves"] == 0.0
    assert session.set_sea_look(wind_waves=0.8)["wind_waves"] == 0.8
    assert "session.set_sea_look(wind_waves=0.8)" in session.to_script()
    assert session.set_sea_look(wind_waves=9.0)["wind_waves"] == 3.0
