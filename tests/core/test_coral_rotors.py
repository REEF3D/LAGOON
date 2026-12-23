# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Where CORAL's helicopter rotors are, from the run's own output."""

import numpy as np
import pytest
from coral_landing import ORIGIN, landing, store_bodies

from lagoonviz.core import Session
from lagoonviz.core.coral.rotors import heli_rotors, rotations
from lagoonviz.core.data.series import read_series


def test_corals_time_series_have_their_names(tmp_path):
    series = read_series(landing(tmp_path) / "REEF3D_CORAL" / "land.dat")
    assert series.names[:3] == ["ship_x", "ship_y", "ship_z"] and len(series) == 101
    assert series.value_at("heli_x", 2.05) == pytest.approx(2.05)


def test_a_rotor_goes_with_its_body(tmp_path):
    (rotor,) = heli_rotors(landing(tmp_path))
    assert (rotor.name, rotor.body, rotor.radius, rotor.blades) == ("mr", "heli", 8.0, 4)
    assert rotor.speed == pytest.approx(240 * np.pi / 30)
    np.testing.assert_allclose(rotor.wind, [0, 6], atol=1e-12)
    assert rotor.span() == pytest.approx((0, 10))
    now = rotor.at([2.0, 7.0])
    np.testing.assert_allclose(now.hub, ORIGIN + [[2, 0, 14], [7, 0, 14]], atol=1e-9)
    np.testing.assert_allclose(now.ahead, [[1, 0, 0], [0, 1, 0]], atol=1e-9)  # turned
    np.testing.assert_allclose(now.vi, 12)
    # the deck heaves with the ship
    np.testing.assert_allclose(
        now.middle, ORIGIN + [[0, 0, 5 + 0.5 * np.sin(t)] for t in (2, 7)], atol=1e-3
    )


def test_corals_angles():
    turn = rotations([10.0], [20.0], [30.0])[0]
    np.testing.assert_allclose(turn @ turn.T, np.eye(3), atol=1e-12)
    assert turn[2, 0] == pytest.approx(-np.sin(np.radians(20)))
    np.testing.assert_allclose(rotations(0, 0, 90)[0] @ [1, 0, 0], [0, 1, 0], atol=1e-12)


def test_no_rotor_without_its_output(tmp_path):
    assert heli_rotors(tmp_path) == []
    landing(tmp_path)
    path = tmp_path / "REEF3D_CORAL" / "land.dat"
    path.write_text(path.read_text().replace("heli_x", "other_x"))
    assert heli_rotors(tmp_path) == []
    path.unlink()
    assert heli_rotors(tmp_path) == []


def test_the_rotors_go_with_the_bodies_shown(tmp_path):
    landing(tmp_path)
    store_bodies(tmp_path)
    session = Session()
    session.open_case(tmp_path)
    item = next(i for i in session.scene if i.kind == "body")
    assert [r.name for r in session.data.rotors()] == ["mr"]
    session.set_visible(item.id, False)
    assert session.data.rotors() == []
