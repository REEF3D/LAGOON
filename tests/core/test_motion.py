# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Decay tests (core.motion) and a floating body's numbers in a campaign's results."""

import math

import numpy as np
import pytest

from lagoonviz.core.motion import decay


def _decaying(t, period, damping, start=0.03, rest=1.0):
    w = 2 * math.pi / period
    root = math.sqrt(1 - damping**2)
    swing = np.cos(w * root * t) + damping / root * np.sin(w * root * t)
    return rest + start * np.exp(-damping * w * t) * swing


@pytest.mark.parametrize("damping", [0.002, 0.05, 0.15])
def test_period_and_damping_of_a_decay(damping):
    t = np.linspace(0.0, 12.0, 2401)
    period, found = decay(t, _decaying(t, 1.2, damping))
    assert found == pytest.approx(damping, rel=0.05)
    assert period == pytest.approx(1.2 / math.sqrt(1 - damping**2), rel=0.01)
    # small waves in the tank and a rest that wanders change little
    disturbed = _decaying(t, 1.2, damping) + 4e-4 * np.sin(t * 9) + 1e-3 * np.sin(t * 0.5)
    period, found = decay(t, disturbed)
    assert period == pytest.approx(1.2, rel=0.05) and found == pytest.approx(damping, abs=0.02)


def test_no_decay():
    t = np.linspace(0.0, 10.0, 500)
    with pytest.raises(ValueError, match="to and fro"):
        decay(t, np.exp(-t))
    with pytest.raises(ValueError, match="no motion"):
        decay(t, np.ones(500))


def _write_motion(run, t, surge, heave, pitch):
    folder = run / "REEF3D_FNPF_6DOF"
    folder.mkdir()
    zero = np.zeros_like(t)
    np.savetxt(
        folder / "REEF3D_6DOF_position_0.dat",
        np.column_stack([t, 12 + surge, zero, heave, zero, pitch, zero]),
        fmt="%.8g", delimiter=" \t ", comments="",
        header="time \t XG \t YG \t ZG \t Phi \t Theta \t Psi",
    )  # fmt: skip
    (run / "LAGOON_Run").mkdir()
    (run / "LAGOON_Run" / "run.sh").write_text("")
    (run / "LAGOON_Run" / "exit").write_text("0 reef3d\n")
