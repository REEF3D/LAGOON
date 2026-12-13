"""The fatigue of a jacket's joints from a CORAL run: rainflow counting against
ASTM E1049's example, DNVGL-RP-C203's S-N curves and thickness correction, the
eight hot-spot stresses, and the damage of a joint under a known stress history."""

import math

import numpy as np
import pytest

from lagoonviz.core.coral import KINDS
from lagoonviz.core.coral import fatigue as ft


def test_rainflow_counts_astm_example():
    r, m, c = ft.rainflow([-2, 1, -3, 5, -1, 3, -4, 4, -2])
    found = {}
    for a, n in zip(r, c, strict=True):
        found[a] = found.get(a, 0) + n
    assert found == {3: 0.5, 4: 1.5, 6: 0.5, 8: 1.0, 9: 0.5}  # ASTM E1049-85, Fig. 6
    # a sine: one full cycle of twice its amplitude per period
    t = np.linspace(0, 10, 2001)
    r, m, c = ft.rainflow(3.0 * np.sin(2 * np.pi * t))
    assert np.isclose(r[c == 1.0], 6.0).all() and c.sum() == pytest.approx(10, abs=0.5)


def test_sn_curves_of_dnv():
    # T in seawater with cathodic protection: m 3 to 1.8e6 cycles, then m 5; the two meet there
    n = ft.cycles_to_failure([100e6], "T-seawater-CP")[0]
    assert n == pytest.approx(10 ** (12.18 - 3 * 2.0))
    low = ft.cycles_to_failure([40e6], "T-seawater-CP")[0]
    assert low == pytest.approx(10 ** (16.13 - 5 * math.log10(40.0)))
    # the T curve in air: 67.09 MPa at 1e7 cycles
    assert ft.cycles_to_failure([67.09e6], "T-air")[0] == pytest.approx(1e7, rel=1e-2)  # the knee
    # thicker than 16 mm: (t/16)^0.25 on the stress
    thick = ft.cycles_to_failure([100e6], "T-seawater-CP", t=0.064)[0]
    assert thick == pytest.approx(10 ** (12.18 - 3 * math.log10(100 * 4**0.25)))
    assert ft.equivalent_range([10.0], [1e7]) == pytest.approx(10.0)


def test_eight_hot_spots():
    scf = ft.Scf(AC=2.0, AS=5.0, MIP=1.5, MOP=3.0)
    axial = ft.hot_spots([1.0], [0.0], [0.0], scf)[:, 0]
    assert list(axial) == pytest.approx([2.0, 3.5, 5.0, 3.5, 2.0, 3.5, 5.0, 3.5])
    # DNV-RP-C203 eq. 3.3.1: sigma_1 = SCF_AC sigma_x - SCF_MIP sigma_my, sigma_3 = SCF_AS
    # sigma_x + SCF_MOP sigma_mz, the 45 deg points with 1/2 sqrt(2) of the bending
    ipb = ft.hot_spots([0.0], [1.0], [0.0], scf)[:, 0]
    s = math.sqrt(0.5)
    assert list(ipb) == pytest.approx([-1.5, -1.5 * s, 0, 1.5 * s, 1.5, 1.5 * s, 0, -1.5 * s])
    opb = ft.hot_spots([0.0], [0.0], [1.0], scf)[:, 0]
    assert list(opb) == pytest.approx([0, 3 * s, 3.0, 3 * s, 0, -3 * s, -3.0, -3 * s])


def test_a_joint_under_a_known_axial_load():
    model = KINDS["jacket"].example()
    model.fatigue.scf = "given"
    sensors = list(model.sensors())
    assert (
        len(sensors) == 2 * 2 * 4 * 4
    )  # both ends of the two diagonals of four bays on four faces
    text = model.text()
    assert text.count("member_sensor ") == len(sensors)
    name = sensors[0][0]
    assert f"member_sensor {name} member {sensors[0][1][0]} end a" in text
    # 100 s of an axial load swinging +-1 MN at 0.1 Hz in one brace, nothing in the others
    t = np.arange(0, 200.0, 0.05)
    out = {"t": t}
    for s, *_ in sensors:
        for c in ("N", "Vy", "Vz", "T", "My", "Mz"):
            out[f"{s}_{c}"] = np.zeros_like(t)
    out[f"{name}_N"] = 1.0e6 * np.sin(2 * np.pi * 0.1 * t)
    found = ft.jacket_fatigue(model, out, from_time=100.0)
    A, _W = ft.tube_properties(model.brace_D, model.brace_t)
    worst = found.worst(1)[0]
    assert (
        worst.joint == f"{sensors[0][1][0]}.a" and worst.side == "chord" and worst.point in (3, 7)
    )
    rng = 2.0e6 / A * model.fatigue.chord.AS  # the saddle
    expected = 10 * ft.damage([rng], [1.0], model.fatigue.curve, model.leg_t)
    assert worst.damage == pytest.approx(expected, rel=0.06)  # the counted window's ends
    assert worst.largest == pytest.approx(rng, rel=1e-3)
    assert found.by_joint()[worst.joint] is worst
    assert sum(h.damage for h in found.spots if h.joint != worst.joint) == 0


def test_the_output_file_is_read(tmp_path):
    path = tmp_path / "jkt.dat"
    path.write_text("# CORAL\n# t a_N a_My\n0 1 2\n0.1 3 4\n")
    names, data = ft.read_output(path)
    assert names == ["t", "a_N", "a_My"] and data.shape == (2, 3)


def test_a_superelement_has_the_sensors_too():
    model = KINDS["jacket"].example()
    assert model.superelement == 0 and not [f for f in model.check() if f.where == "fatigue"]
    model.superelement = 10
    text = model.text()
    assert "superelement jkt_se" in text and text.count("member_sensor") == 64
    assert not [f for f in model.check() if f.where == "fatigue"]
    model.fatigue.sensors = False
    assert "member_sensor" not in model.text()
