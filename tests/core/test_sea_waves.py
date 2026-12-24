# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The components of a run's irregular sea, added up at any place."""

import numpy as np
import pytest

from lagoonviz.core.data.sea_waves import Sea, sea_waves, wave_number

CTRL = "B 92 31\nB 93 2.0 8.0\nB 101 2\nB 102 20.0\nF 60 30.0\n"


def _case(folder, ctrl=CTRL, two_d=False):
    (folder / "REEF3D_Log-Wave").mkdir(parents=True)
    (folder / "ctrl.txt").write_text(ctrl)
    lines = ["0.5 0.7 1.0", "0.3 0.9 2.0"]
    if two_d:
        lines = ["# Amplitude Frequency Phase Direction Si"] + [f"{q} 0.4 1.0" for q in lines]
    name = "REEF3D_wave-components%s.dat" % ("-2d" if two_d else "")
    (folder / "REEF3D_Log-Wave" / name).write_text("\n".join(lines) + "\n")
    return folder


def test_added_up_as_reef3d_does(tmp_path):
    waves = sea_waves(_case(tmp_path, CTRL + "B 130 1\n", True))
    a, w, e = np.array([0.5, 0.3]), np.array([0.7, 0.9]), np.array([1.0, 2.0])
    k = wave_number(w, 30.0)
    assert np.allclose(9.81 * k * np.tanh(30 * k), w**2)
    x, y, t = 12.0, -7.0, 33.0
    turn = k * (np.cos(0.4) * x + np.sin(0.4) * y) - w * t - e
    eta, sx, sy = Sea(waves, [[x, y]]).at(t)[:, 0]
    assert eta == pytest.approx(np.sum(a * np.cos(turn)), abs=1e-5)
    assert sx == pytest.approx(-np.sum(a * k * np.cos(0.4) * np.sin(turn)), abs=1e-5)
    assert sy == pytest.approx(-np.sum(a * k * np.sin(0.4) * np.sin(turn)), abs=1e-5)
    assert waves.height == pytest.approx(4 * np.sqrt(0.17))
    assert Sea(waves, [[x, y]]).at(0.0)[0, 0] == 0.0  # they grow at the start


def test_waves_shorter_than_the_cells_are_left_out(tmp_path):
    waves = sea_waves(_case(tmp_path))
    assert np.abs(Sea(waves, [[0.0, 0.0]], [500.0]).at(40.0)).max() == 0.0


def test_none_where_they_are_not_known(tmp_path):
    assert sea_waves(tmp_path) is None
    assert sea_waves(_case(tmp_path / "a", CTRL.replace("92 31", "92 2"))) is None
    assert sea_waves(_case(tmp_path / "b", CTRL + "B 130 1\n")) is None  # another run's file
    assert sea_waves(_case(tmp_path / "c", CTRL.replace("F 60 30.0\n", ""))) is None
