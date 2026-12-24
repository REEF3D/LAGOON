# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A helicopter's turning rotor and the spray of its jet (lagoonviz.render.rotorwash)."""

import numpy as np
import pytest
from coral_landing import ORIGIN, landing
from test_water import _view, gpu

from lagoonviz.core.coral.rotors import heli_rotors
from lagoonviz.render.rotorwash import BLADE, OPEN, RotorView, blades, wash

MIDDLE = ORIGIN + [0, 0, 5]  # the deck's


def _rotor(folder, **given):
    return heli_rotors(landing(folder, **given))[0]


def _sea(xy):
    return np.full(len(xy), ORIGIN[2])


def test_blades_are_smeared_as_they_turn(tmp_path):
    rotor = _rotor(tmp_path)
    points, triangles, colours = blades(rotor, 2.0, 1 / 25)
    assert triangles.max() < len(points) == len(colours)
    hub = ORIGIN + [2, 0, 14]
    out = np.linalg.norm((points - hub)[:, :2], axis=1)
    assert out.max() == pytest.approx(8.0, abs=1e-4) and (points[:, 2] >= hub[2] - 1e-4).all()
    np.testing.assert_allclose(colours[0, :3], BLADE)
    tip = lambda step: blades(rotor, 2.0, step)[2][:36, 3].reshape(9, 4)[-1].max()  # noqa: E731
    # OPEN / 25 s at 4 turns a second, swept by a blade as wide as 0.0625 rad there
    assert tip(1 / 25) == pytest.approx(0.92 * 0.0625 / (8 * np.pi * OPEN / 25), rel=1e-3)
    assert tip(1 / 100) > tip(1 / 25) > 0.05
    # never wider than from one blade to the next, however far the pictures are apart
    assert tip(10.0) == pytest.approx(0.92 * 0.0625 / (np.pi / 2), rel=1e-3)


def test_a_time_has_one_picture_and_nothing_jumps(tmp_path):
    rotor = _rotor(tmp_path)
    a, again = wash(rotor, 6.0, _sea), wash(rotor, 6.0, _sea)
    assert len(a) > 300
    np.testing.assert_array_equal(a.at, again.at)
    later = wash(rotor, 6.01, _sea)
    # (the pieces by their own numbers)
    _, i, j = np.intersect1d(a.seed, later.seed, return_indices=True)
    assert len(i) > 0.9 * len(a)
    assert np.linalg.norm(a.at[i] - later.at[j], axis=1).max() < 0.35  # 30 m/s
    assert np.abs(a.opacity[i] - later.opacity[j]).max() < 0.2
    assert a.opacity.max() <= 1 and a.size.min() > 0


def test_the_jet_is_shared_between_deck_and_sea(tmp_path):
    deck = wash(_rotor(tmp_path / "deck", on_deck=1.0), 3.0, _sea)
    assert len(deck) and (deck.base > MIDDLE[2] - 0.6).all()  # all of it off the deck
    sea = wash(_rotor(tmp_path / "sea", on_deck=0.0), 3.0, _sea)
    assert len(sea) and (sea.base < ORIGIN[2] + 0.1).all()
    # none comes from under the ship: 12 m wide along x
    assert (np.abs(sea.at[sea.torn < 0.3][:, 1] - ORIGIN[1]) > 6.0).all()
    assert len(wash(_rotor(tmp_path / "land", on_deck=0.0), 3.0, None)) == 0  # no sea there


def test_it_follows_the_outwash(tmp_path):
    many = [len(wash(_rotor(tmp_path / f"{v}", outwash=v), 3.0, _sea)) for v in (24.0, 12.0, 3.0)]
    assert many[0] > 2 * many[1] > 0 and many[2] == 0  # landed, the blades flat: none


def test_the_wind_takes_it_along(tmp_path):
    rotor = _rotor(tmp_path, on_deck=0.0)
    calm = wash(rotor, 3.0, _sea).at.mean(axis=0)
    rotor.wind = np.array([0.0, 15.0])
    windy = wash(rotor, 3.0, _sea).at.mean(axis=0)
    assert windy[1] - calm[1] > 1.0 and abs(windy[0] - calm[0]) < 0.1


@gpu
def test_the_rotor_is_drawn_and_goes_with_the_look(tmp_path, reef3d_run):
    from lagoonviz.core import Session

    session = Session()
    session.open_case(reef3d_run)
    view = _view(session)
    before = view.render(1.0).astype(int)
    rotor = _rotor(tmp_path)
    low, high = view.scene.bounds()
    # the rotor over the middle of the case, in its size
    rotor.radius = 0.3 * float(high[0] - low[0])
    rotor.chord = 0.1 * rotor.radius
    over = np.append((low + high)[:2] / 2, high[2] + 0.1 * rotor.radius)
    rotor.origin = over - [1, 0, 14]
    rotor.deck = None
    view.scene.set_rotors([rotor], 1.0, 0.04)
    after = np.asarray(view.canvas.draw())[..., :4].astype(int)
    assert np.abs(after - before).max() > 25
    assert view.scene._rotors.shown and view.scene._rotors.wash.shown
    assert view.scene.bounds()[1][2] == pytest.approx(high[2])  # not part of the data
    view.scene.set_sea_look({"rotor_wash": False})
    assert view.scene._rotors.shown and not view.scene._rotors.wash.shown
    view.scene.set_rotors([rotor], 1.0, 0.04)
    assert not view.scene._rotors.wash.shown
    view.scene.set_rotors([rotor], 99.0, 0.04)  # after the run
    assert not view.scene._rotors.shown
    assert isinstance(view.scene._rotors, RotorView)
