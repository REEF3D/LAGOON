# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The waves behind ships under way (lagoonviz.core.ship_waves)."""

import math

import numpy as np
import pytest
from harbour_case import make

from lagoonviz.core import Session
from lagoonviz.core import ship_waves as sw


def _ship(speed=6.0, depth=math.inf, length=120.0, **more):
    x = np.linspace(-0.5, 0.5, 40) * length
    half = 0.08 * length * np.clip(np.minimum((0.5 * length - x) / 30, 1), 0, 1) ** 0.6
    given = dict(name="a", at=(0, 0), ahead=(1, 0), speed=speed, gone=1e6, length=length)
    return sw.Moving(**given | dict(draft=6.0, depth=depth, x=x, half=half) | more)


def test_waves_that_keep_up_with_a_ship():
    # U^2 = g / k tanh(k h): 2 pi U^2 / g in deep water, longer in shallow, none past sqrt(g h)
    assert sw.wave_length(4.0) == pytest.approx(2 * math.pi * 16 / 9.81)
    shallow = sw.wave_length(4.0, 2.0)
    k = 2 * math.pi / shallow
    assert 16 == pytest.approx(9.81 / k * math.tanh(2 * k), rel=1e-3) and shallow > 10.3
    assert sw.wave_length(6.0, 2.0) == math.inf


def test_the_pattern_is_kelvins():
    ship = _ship(6.0)
    (x0, y0, long, wide), s = sw.pattern(ship)
    ny, nx = s.shape[:2]
    x, y = x0 + long / nx * np.arange(nx), y0 + wide / ny * np.arange(ny)
    size = np.hypot(s[..., 0], s[..., 1])
    # on the centre line behind her the waves are as long as those that keep up with her
    behind = (x > -350) & (x < -150)
    line = s[ny // 2, behind, 0]
    line = np.fft.rfft((line - line.mean()) * np.hanning(len(line)), 16 * len(line))
    found = 16 * behind.sum() * long / nx / np.argmax(np.abs(line))
    assert found == pytest.approx(sw.wave_length(6.0), rel=0.06)
    # inside the wedge of 19.5 degrees from her bow, nothing ahead of her
    gx, gy = np.meshgrid(x, y)
    wedge = np.abs(gy) < math.tan(math.radians(19.5)) * (62 - gx) + 14
    far = (gx < -120) & (gx > -400)
    assert (size**2)[far & wedge].sum() > 0.9 * (size**2)[far].sum()
    assert size[gx > 65].max() < 0.25 * size.max()
    # the same on both sides
    np.testing.assert_allclose(size[1:][::-1][ny // 4 : ny // 2], size[1:][ny // 4 : ny // 2],
                               atol=0.05 * size.max())  # fmt: skip
    assert np.quantile(size, 0.99) <= 1.01 * sw.STEEPEST


def test_what_the_grid_has_is_left_out():
    ship = _ship(6.0)  # waves of 23 m
    assert sw.pattern(ship, 1.0) is None
    fine, coarse = sw.pattern(ship, 2.2)[1], sw.pattern(ship, 10.0)[1]
    assert np.abs(fine).std() < np.abs(coarse).std()


def test_the_ships_under_way_in_a_run(tmp_path):
    session = Session()
    session.open_case(make(tmp_path / "harbour"))
    ships = sw.Ships(session)
    (ship,) = ships.at(0.5, 0.0)  # she moves by 10 m in a second; the buoy is no ship
    assert ship.speed == pytest.approx(10.0, abs=0.01) and ship.gone == pytest.approx(5.0, abs=0.01)
    assert np.hypot(*ship.ahead) == pytest.approx(1.0) and abs(ship.ahead[0]) > 0.99
    assert ship.depth > ship.draft > 0
    (later,) = ships.at(1.0, 0.0)
    assert later.at[0] - ship.at[0] == pytest.approx(5.0, abs=0.01) and later.key() == ship.key()


def test_a_second_case_with_other_times(tmp_path):
    from reef3d_fixtures import make_run

    session = Session()
    session.open_case(make(tmp_path / "harbour"))
    session.open_case(make_run(tmp_path / "run", frames=5, print_interval=0.25))
    assert len(session.data.timeline()[0]) > 2
    for time in (0.0, 0.5, 1.0):
        (ship,) = sw.Ships(session).at(time, 0.0)
        assert ship.speed == pytest.approx(10.0, abs=0.01)
        assert ship.gone == pytest.approx(10.0 * time, abs=0.01)
