# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Efthymiou's SCFs of simple tubular joints (DNV-RP-C203 2005, App. B) and the
joints' classification, alone and in the jacket's fatigue."""

import math

import numpy as np
import pytest

from lagoonviz.core.coral import KINDS
from lagoonviz.core.coral import efthymiou as ef
from lagoonviz.core.coral import fatigue as ft


def _t_joint():
    # beta 0.5, tau 0.5, gamma 20, alpha 20, at 90 deg, C 0.7
    return ef.Geometry(0.5, 0.5, 20.0, 20.0, math.pi / 2, 0.0, 0.7)


def test_the_equations_by_hand():
    # the RP's equations evaluated by hand for the T joint (sin 90 = 1, sin 180 = 0)
    g = _t_joint()
    chord, brace = ef.ty(g)
    assert chord.AS == pytest.approx(10.34547, rel=1e-5)  # eq. 5 = eq. 1 at 90 deg
    assert chord.AC == pytest.approx(3.514654, rel=1e-5)  # eq. 6
    assert chord.MIP == pytest.approx(2.904974, rel=1e-5)  # eq. 8
    assert chord.MOP == pytest.approx(7.84375, rel=1e-5)  # eq. 10
    assert brace.AS == pytest.approx(9.867310, rel=1e-5)  # eq. 3
    x_chord, _ = ef.x(g)
    assert x_chord.AS == pytest.approx(15.72817, rel=1e-5)  # eq. 12
    # a K gap joint, both braces at 45 deg, zeta 0.1
    a = ef.Geometry(0.5, 0.5, 20.0, 20.0, math.pi / 4, 0.1, 0.7)
    k_chord, k_brace = ef.k(a, a)
    assert k_chord.AS == k_chord.AC == pytest.approx(3.210700, rel=1e-5)  # eq. 20
    assert k_brace.AS == pytest.approx(2.803674, rel=1e-5)  # eq. 21, C = 0


def test_x_above_y_above_k():
    # App. B.1: SCF_X > SCF_Y > SCF_K (the chord saddle under axial load)
    for beta in (0.3, 0.5, 0.7):
        for theta in (40.0, 60.0, 90.0):
            g = ef.Geometry(beta, 0.5, 16.0, 16.0, math.radians(theta), 0.2, 0.7)
            assert ef.x(g)[0].AS > ef.ty(g)[0].AS > ef.k(g, g)[0].AS


def test_short_chords_only():
    g = _t_joint()
    assert ef.F1(g) == ef.F2(g) == ef.F3(g) == ef.F4(g) == 1.0
    g.alpha = 8.0
    assert 0 < ef.F2(g) < 1 and 0 < ef.F3(g) < 1
    assert ef.ty(g)[0].AS == pytest.approx(ef.eq5(g) * ef.F2(g))


def test_validity():
    assert ef.outside(_t_joint()) == []
    g = ef.Geometry(0.5, 0.5, 20.0, 50.0, math.radians(15.0), 2.0, 0.7)
    found = " ".join(ef.outside(g, k_joint=True))
    assert "alpha" in found and "theta" in found and "zeta" in found


def test_the_classification_of_figure_b1():
    s45 = math.sin(math.radians(45.0))
    # (a): a diagonal pulled with 1400 at 45 deg, a horizontal pushed with 1000: K
    fk, fx, fy = ef.classify(1400 * s45, [-1000.0], [])
    assert fk == pytest.approx(1.0) and fy == pytest.approx(0.0)
    # (b): the diagonal alone (the chord carries it): Y
    assert ef.classify(1400 * s45, [], [])[2] == pytest.approx(1.0)
    # (c): the horizontal pushed with 500: 50 % K, 50 % Y
    fk, fx, fy = ef.classify(1400 * s45, [-500.0], [])
    assert fk == pytest.approx(0.5, abs=0.01) and fy == pytest.approx(0.5, abs=0.01)
    # (f): a diagonal pulled through the chord by one on the other side: X
    fk, fx, fy = ef.classify(1400 * s45, [], [-1400 * s45])
    assert fx == pytest.approx(1.0)
    # (h): 500 on the same side, 500 pulling on the other side: 50 % K, 50 % X
    fk, fx, fy = ef.classify(1400 * s45, [-500.0], [-500.0])
    assert fk == pytest.approx(0.5, abs=0.01) and fx == pytest.approx(0.5, abs=0.01)
    # pulling the same way does not balance; series work
    fk, fx, fy = ef.classify(np.array([1.0, -1.0]), [np.array([1.0, 1.0])], [])
    assert list(fk) == [0.0, 1.0] and list(fy) == [1.0, 0.0]


def test_the_jackets_joints():
    model = KINDS["jacket"].example()
    joints = model.joints()
    assert len(joints) == 64
    seabed = [s for s, j in joints.items() if j["level"] == 0]
    inner = [s for s, j in joints.items() if j["neighbours"]]
    assert seabed and all(not joints[s]["neighbours"] for s in seabed)
    # three inner levels, two legs per face, four faces, two braces at each: 48 of 64
    assert len(inner) == 48 and all(len(joints[s]["neighbours"]) == 1 for s in inner)
    s = inner[0]
    o = joints[s]["neighbours"][0]
    assert joints[o]["neighbours"] == [s] and joints[o]["leg"] == joints[s]["leg"]
    assert 0 < joints[s]["gaps"][0] < model.leg_D  # a gap joint
    assert 20 < math.degrees(joints[s]["theta"]) < 60


def _series(model, loads):
    t = np.arange(0, 200.0, 0.05)
    out = {"t": t}
    for s, *_ in model.sensors():
        for c in ("N", "Vy", "Vz", "T", "My", "Mz"):
            out[f"{s}_{c}"] = np.zeros_like(t)
    wave = np.sin(2 * np.pi * 0.1 * t)
    for name, amplitude in loads.items():
        out[f"{name}_N"] = amplitude * wave
    return out


def test_a_balanced_k_joint_takes_k_scfs():
    model = KINDS["jacket"].example()
    joints = model.joints()
    s = next(s for s, j in joints.items() if j["neighbours"])
    o = joints[s]["neighbours"][0]
    # the other brace pushes as hard across the leg as this one pulls
    ratio = math.sin(joints[s]["theta"]) / math.sin(joints[o]["theta"])
    found = ft.jacket_fatigue(model, _series(model, {s: 1.0e6, o: -1.0e6 * ratio}), 100.0)
    member, end = next(me for n, me, *_ in model.sensors() if n == s)
    info = found.joints[f"{member}.{end}"]
    assert info.K == pytest.approx(1.0) and info.Y == pytest.approx(0.0, abs=1e-9)
    g = ef.Geometry.of(
        model.leg_D,
        model.leg_t,
        model.brace_D,
        model.brace_t,
        joints[s]["L"],
        joints[s]["theta"],
        joints[s]["gaps"][0],
        model.fatigue.fixity,
    )
    go = ef.Geometry.of(
        model.leg_D,
        model.leg_t,
        model.brace_D,
        model.brace_t,
        joints[o]["L"],
        joints[o]["theta"],
        joints[s]["gaps"][0],
        model.fatigue.fixity,
    )
    assert info.chord.AS == pytest.approx(ef.k(g, go)[0].AS)
    # alone, the same brace is a Y joint: a larger chord SCF, more damage
    alone = ft.jacket_fatigue(model, _series(model, {s: 1.0e6}), 100.0)
    a = alone.joints[f"{member}.{end}"]
    assert a.Y == pytest.approx(1.0) and a.chord.AS == pytest.approx(ef.ty(g)[0].AS)
    assert alone.by_joint()[info.joint].damage > found.by_joint()[info.joint].damage
    assert any("alpha" in n for n in found.notes)  # 2 L / D = 50 for 15 m bays
