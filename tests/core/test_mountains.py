# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Mountains behind the coast (lagoonviz.core.mountains) and skerries in front of it
(lagoonviz.core.skerries)."""

import numpy as np
import pytest

from lagoonviz.core import Session, mountains, scenery, skerries
from lagoonviz.core.looks import sea_options


def _bed():
    """A domain of 1 km whose southern half is land."""
    x, y = np.meshgrid(np.arange(0, 1001, 20.0), np.arange(0, 1001, 20.0))
    return np.column_stack([x.ravel(), y.ravel(), np.where(y < 500, 3.0, -8.0).ravel()])


def test_noise_is_the_same_on_any_grid():
    x = np.linspace(-4000, 9000, 700)
    whole = mountains.noise(x, 0.3 * x, 640.0, 3)
    np.testing.assert_array_equal(mountains.noise(x[::7], 0.3 * x[::7], 640.0, 3), whole[::7])
    assert 0.6 < np.abs(whole).max() < 1.6 and abs(whole.mean()) < 0.25


def test_mountains_rise_behind_the_shore():
    flat = scenery.survey(_bed(), 0.0)
    land = scenery.survey(_bed(), 0.0, mountains=1000.0)
    assert flat.far is None and flat.tops == 0 and flat.height.max() < 80
    # the run's bed is as it is, the shore low, the tops as high as asked for
    at = np.array([(x, y) for x in (30, 500, 970) for y in (30, 470, 530, 970)], float)
    np.testing.assert_array_equal(land.at(at, land.height), flat.at(at, flat.height))
    shore = ~land.inside & (land.shore > 0) & (land.shore < 40)
    assert np.quantile(land.height[shore], 0.95) < 12
    far = land.far
    top = np.quantile(far.height[far.shore > 0], 0.9995)
    assert top == pytest.approx(1000, rel=0.03)
    assert (land.height[land.shore < -2 * land.cell] < 0).all()  # water stays water
    # out to 15 km, and the two meet
    assert np.ptp(far.low + far.cell * np.array(far.height.shape[::-1]) - far.low) == 0
    assert far.cell * far.height.shape[0] == pytest.approx(30000, rel=0.01)
    ny, nx = land.height.shape
    edge = land.low + land.cell * np.column_stack([np.arange(nx), np.full(nx, 3)])
    dry = land.at(edge, land.shore) > 150
    apart = land.at(edge, land.height)[dry] - far.at(edge, far.height)[dry]
    assert dry.any() and np.median(np.abs(apart)) < 8


def test_a_terminal_stays_level_and_an_open_sea_open():
    quay = {"start": (1000, 500), "end": (0, 500), "deep": 700.0, "top": 5.0}
    land = scenery.survey(_bed(), 0.0, True, (quay,), 1200.0)
    behind = land.at(np.array([(500, -150), (300, -180.0)]), land.height)
    assert (behind < 6).all()
    sea = _bed()
    sea[:, 2] = -8.0
    assert scenery.survey(sea, 0.0, mountains=1000.0).far is None


def test_spruces_and_wooden_houses():
    land = scenery.survey(_bed(), 0.0, mountains=1000.0)
    trees = scenery.trees(land, 0.0)
    line, snow = mountains.lines(1000.0)
    assert line < snow and 0.6 * line < np.quantile(trees[:, 2], 0.99) < 1.2 * line
    slope = np.hypot(*np.gradient(land.height, land.cell))
    assert land.at(trees[:, :2], slope).max() < 1.06
    walls = scenery.houses(land, 0.0)["windows"].points.reshape(-1, 3)
    assert len(walls) and walls[:, 2].max() < 130
    for near in (False, True):
        p = scenery.spruce(1, near)["leaves"].points.reshape(-1, 3)
        assert p[:, 2].max() == pytest.approx(1.0, abs=0.05)
        assert np.hypot(p[:, 0], p[:, 1]).max() < 0.3


def test_the_setting_is_a_height_of_each_look():
    assert sea_options()["mountains"] == 0
    given = sea_options({"mountains": 900})
    assert given["mountains"] == 900 and given["land"] and given["trees"]
    assert sea_options({"mountains": 9000})["mountains"] == 1500
    session = Session()
    assert session.set_sea_look(mountains=800, look="harbour")["mountains"] == 800
    assert session.set_sea_look()["mountains"] == 0  # the Sea look has its own
    again = Session()
    again.scene.set_sea_look(session.scene.sea_look)
    assert sea_options(again.scene.sea_look, "harbour")["mountains"] == 800


@pytest.mark.parametrize("high", [0.0, 900.0])
def test_skerries_keep_clear_of_the_domain_and_its_waves(high):
    land = scenery.survey(_bed(), 0.0, mountains=high)
    rocks = skerries.rocks(land)
    j, i = np.nonzero(rocks.height > 0)
    xy = rocks.low + rocks.cell * np.column_stack([i, j])
    assert len(xy) > 200 and rocks.height.max() <= skerries.HIGHEST
    # in the water, off the shore, away from the domain
    assert land.at(xy, land.shore).max() < -skerries.NEAREST
    away = np.maximum(np.maximum(-xy, xy - 1000), 0)
    assert np.hypot(*away.T).min() > 150
    # nothing straight out from it: the sea is to the north
    ahead = (np.abs(xy[:, 0] - 500) < 0.5 * (xy[:, 1] - 500)) & (xy[:, 1] > 1000)
    assert not ahead.any()
    points, triangles, normals = skerries.surface(rocks, 2.0)
    assert points[:, 2].max() == pytest.approx(2.0 + rocks.height.max(), abs=1e-3)
    assert triangles.max() < len(points) and (normals[:, 2] > 0).all()
    pines = skerries.pines(rocks, 2.0)
    assert len(pines) and rocks.at(pines[:, :2], rocks.height).min() > 2
    solids = skerries.built(rocks, land, 2.0)
    assert solids.lamps[:, 2].max() > 2.0 + 15.7  # the lighthouse
    again = skerries.rocks(land)
    np.testing.assert_array_equal(again.height, rocks.height)


def test_no_skerries_without_a_shore():
    sea, dry = _bed(), _bed()
    sea[:, 2], dry[:, 2] = -8.0, 3.0
    for bed in (sea, dry):
        assert skerries.rocks(scenery.survey(bed, 0.0)) is None
    given = sea_options({"skerries": True}, "sea")
    assert given["land"] and given["mountains"] == 0
