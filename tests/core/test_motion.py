# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Decay tests (core.motion) and a floating body's numbers in a campaign's results."""

import math

import numpy as np
import pytest

from lagoonviz.core.campaign_results import Number, Results
from lagoonviz.core.campaigns import Campaign
from lagoonviz.core.motion import decay
from lagoonviz.core.scenarios import DecayTest, FloatingBox, PierScour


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


def _campaign(tmp_path, scenario):
    campaign = Campaign(scenario.write(tmp_path / "case"))
    ((_, values),) = scenario.suggested()
    for name in values:
        campaign.add_column(name)
    campaign.combine(values)
    return campaign, campaign.create()


def test_a_response_curve(tmp_path):
    campaign, runs = _campaign(tmp_path, FloatingBox())
    assert len(runs) == 9
    t = np.arange(0.0, 40.0, 0.02)
    for run, row in zip(runs, campaign.rows, strict=True):
        w = 2 * math.pi / float(row[0])
        _write_motion(run, t, 0.01 * np.sin(w * t), 1 + 0.02 / w * np.sin(w * t), 3 * np.cos(w * t))
    results = Results(campaign.folder)
    results.numbers = results.defaults()
    results.formulas = results.default_formulas()
    assert [n.symbol for n in results.numbers] == ["surge", "heave", "pitch"]
    results.compute()
    columns = {c.symbol: c for c in results.columns()}
    assert columns["heave"].unit == "m" and columns["pitch"].unit == "°"
    periods = np.array(columns["T"].values)
    assert columns["RAO_heave"].values == pytest.approx(periods / 2 / math.pi, rel=0.01)
    slope = [math.pi * 0.04 / FloatingBox(period=p).wavelength for p in periods]
    assert columns["RAO_pitch"].values == pytest.approx(np.radians(3) / np.array(slope), rel=0.01)


def test_a_decay_campaign(tmp_path):
    campaign, runs = _campaign(tmp_path, DecayTest(solver="FNPF"))
    t = np.arange(0.0, 12.0, 0.01)
    for run in runs:
        _write_motion(run, t, 0 * t, _decaying(t, 1.18, 0.1), 0 * t)
    results = Results(campaign.folder)
    results.numbers = results.defaults()
    assert results.numbers == [
        Number("Body 0 motion", "ZG", "decay_period"),
        Number("Body 0 motion", "ZG", "decay_damping"),
    ]
    results.compute()
    _z0, period, damping = results.columns()
    assert (period.title, damping.title) == ("heave_Tn [s]", "heave_zeta")
    assert damping.values == pytest.approx([0.1] * 3, rel=0.05)


def test_the_depth_of_a_scour_hole(tmp_path):
    campaign, runs = _campaign(tmp_path, PierScour(solver="NHFLOW"))
    for run, depth in zip(runs, (0.02, 0.05, 0.07), strict=True):
        folder = run / "REEF3D_NHFLOW_Sediment"
        folder.mkdir()
        t = np.arange(5.0, 3600.0, 5.0)
        lines = [f"{a:g} \t {-depth * (1 - math.exp(-a / 600)):g}" for a in t]
        (folder / "REEF3D-NHFLOW-Sediment-Max.dat").write_text(
            "time  maximum erosion\n\n\n" + "\n".join(lines) + "\n"
        )
        (run / "LAGOON_Run").mkdir()
        (run / "LAGOON_Run" / "exit").write_text("0 reef3d\n")
    results = Results(campaign.folder)
    results.numbers = results.defaults()
    results.compute()
    _discharge, scour = results.columns()
    assert (scour.title, scour.label) == ("scour [m]", "Deepest scour")
    assert scour.values == pytest.approx([-0.02, -0.05, -0.07], rel=0.01)
