# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A jacket from OpenFAST's SubDyn and HydroDyn files, member by member (no Qt)."""

import math
import os
import shutil
import subprocess

import numpy as np
import pytest
from coral_fixtures import openfast_files, openfast_jacket_files

from lagoonviz.core.coral import forms, importers, load
from lagoonviz.core.coral.fatigue import jacket_fatigue
from lagoonviz.core.coral.jacket import Jacket, Member, member_section


@pytest.fixture
def jacket(tmp_path):
    model, notes = importers.import_turbine(openfast_jacket_files(tmp_path))
    return model, notes


def test_subdyn_with_several_reaction_joints_is_a_jacket(jacket, tmp_path):
    model, notes = jacket
    assert isinstance(model, Jacket)
    # 16 members, cut at the marine growth's ends (-20, -5 m)
    assert len(model.frame) == 32
    assert model.frame_n == 2 and model.superelement == 6
    assert model.water_depth == 50.0  # WtrDpth of the .fst
    # ElastoDyn's platform and SubDyn's mass on an interface joint
    assert model.tp_mass == pytest.approx(510000.0) and model.tp_z == 11.0
    assert model.tp_Izz == 7e6
    ends = [e for m in model.frame for e in (m.end1, m.end2)]
    # the legs' and the lower diagonals' feet on the seabed, the legs' tops on the TP
    assert ends.count("ground") == 12 and ends.count("tp") == 4
    filled = {m.name for m in model.frame if m.filled}
    assert filled == {f"m{k}_{j}" for k in range(1, 5) for j in (1, 2)}
    grown = [m for m in model.frame if m.growth > 0]
    assert all(-20 <= 0.5 * (m.p1[2] + m.p2[2]) <= -5 for m in grown)
    assert {(m.Cd, m.Ca) for m in grown} == {(1.0, 0.9)}
    assert {(m.Cd, m.Ca) for m in model.frame if m.growth == 0} == {(0.8, 1.0)}
    assert any("32 members" in n for n in notes)
    assert not [f for f in model.check() if f.level == "error"]
    # a single pile stays a monopile
    (tmp_path / "pile").mkdir()
    pile, _ = importers.import_turbine(openfast_files(tmp_path / "pile"))
    assert pile.kind == "monopile"


def test_brace_ends_on_a_chord_get_the_joints(jacket):
    model, _ = jacket
    joints = model.joints()
    # the legs' middle nodes: two diagonals each (from the two faces), the ends at the
    # seabed are clamped and the transition piece's are on its body: no joints there
    assert len(joints) == 8
    for j in joints.values():
        assert j["dims"] == (1.2, 0.05, 0.8, 0.02)
        # the chord from the seabed to the transition piece, through the cut nodes
        assert j["L"] == pytest.approx(40.0)
        assert j["node"][2] == pytest.approx(-10.0)
        # diagonal from the next leg's foot: 12 m across, 20 m up
        assert math.degrees(j["theta"]) == pytest.approx(math.degrees(math.atan2(12, 20)), abs=0.1)
        assert j["neighbours"] == []  # the two braces at a node are in different faces
    names = [s for s, *_ in model.sensors()]
    assert sorted(names) == sorted(joints)


def test_the_jacket_writes_coral_txt_and_reads_it_back(jacket):
    model, _ = jacket
    text = model.text()
    again = load(text)
    assert isinstance(again, Jacket) and again.frame == model.frame
    lines = text.splitlines()
    sections = [line for line in lines if line.startswith("section jkt_p")]
    members = [line for line in lines if line.startswith("member jkt_m")]
    morison = [line for line in lines if line.startswith("morison")]
    assert len(members) == 32
    # the legs plain, with marine growth, filled and both; the braces plain and grown
    assert len(sections) == 6
    # the legs near vertical take x as their orientation, the braces z
    assert all(" orient 1 0 0" in line for line in members if "_m1_" in line or "_m5_" in line)
    assert all(" orient 0 0 1" in line for line in members if "_m9_" in line)
    # Morison on every member that reaches below the still water (all here); the
    # growth's diameter
    assert len(morison) == 32
    grown = [line for line in morison if " D 1.3 " in line or " D 0.9 " in line]
    assert len(grown) == 16
    assert sum(line.startswith("member_sensor") for line in lines) == 8
    assert any(
        line.startswith("superelement jkt_se members") and " modes 6 " in line for line in lines
    )


def test_hydrodyns_conventions_come_with_the_jacket(tmp_path):
    """HydroDyn's AxCp and SeaState's WaveStMod 0 into CORAL's end_pressure and
    wet_to_swl; members reaching into the seabed without buoyancy."""
    fst = openfast_jacket_files(tmp_path)
    model, notes = importers.import_turbine(fst)
    L = model.loads
    assert (L.end_pressure, L.wet_to_swl, L.soil_buoyancy) == (False, False, False)
    morison = [ln for ln in model.text().splitlines() if ln.startswith("morison")]
    assert not any(w in ln for ln in morison for w in ("end_pressure", "wet_to_swl", "no_buoyancy"))
    hydro = tmp_path / "t_HydroDyn.dat"
    hydro.write_text(
        hydro.read_text() + "---- AXIAL COEFFICIENTS\n1   NAxCoef   - axial\n"
        "AxCoefID AxCd AxCa AxCp\n(-) (-) (-) (-)\n1 0.0 1.0 1.0\n"
        "0   WaveStMod   - stretching\n"
    )
    # the seabed 1 cm above the legs' feet: the lowest leg members reach into it
    fst.write_text(fst.read_text().replace("50   WtrDpth", "29.99   WtrDpth"))
    model, notes = importers.import_turbine(fst)
    L = model.loads
    assert (L.end_pressure, L.wet_to_swl, L.soil_buoyancy) == (True, True, False)
    assert any("pressure on the end faces (AxCp)" in n and "WaveStMod 0" in n for n in notes)
    morison = [ln for ln in model.text().splitlines() if ln.startswith("morison")]
    assert all(ln.endswith(" end_pressure wet_to_swl") for ln in morison)
    in_soil = [ln for ln in morison if " no_buoyancy" in ln]
    assert len(in_soil) == 12  # the legs and the diagonals from their feet
    L.end_pressure = L.wet_to_swl = False
    L.soil_buoyancy = True
    morison = [ln for ln in model.text().splitlines() if ln.startswith("morison")]
    assert not any(w in ln for ln in morison for w in ("end_pressure", "wet_to_swl", "no_buoyancy"))


def test_the_section_holds_the_growth_and_the_water():
    m = Member(D=1.2, t=0.05, growth=0.1, growth_rho=1100.0, filled=True)
    line = member_section("s", m, 1025.0).split()
    mass = float(line[line.index("m") + 1])
    steel = 7850 * math.pi / 4 * (1.2**2 - 1.1**2)
    growth = 1100 * math.pi / 4 * (1.4**2 - 1.2**2)
    water = 1025 * math.pi / 4 * 1.1**2
    assert mass == pytest.approx(steel + growth + water)
    EA = float(line[line.index("EA") + 1])
    assert EA == pytest.approx(2.1e11 * math.pi / 4 * (1.2**2 - 1.1**2))


def test_the_joints_fatigue_takes_each_joints_tubes(jacket):
    model, _ = jacket
    t = np.arange(0.0, 200.0, 0.05)
    out = {"t": t}
    for k, (sensor, *_rest) in enumerate(model.sensors()):
        out[f"{sensor}_N"] = 1e5 * (1 + 0.1 * k) * np.sin(2 * math.pi * t / 8)
        out[f"{sensor}_My"] = 2e4 * np.sin(2 * math.pi * t / 8)
        out[f"{sensor}_Mz"] = 1e4 * np.cos(2 * math.pi * t / 8)
    result = jacket_fatigue(model, out, from_time=20.0)
    assert len(result.spots) == 8 * 2 * 8  # brace ends, chord and brace side, 8 points
    assert all(s.damage > 0 for s in result.spots)
    worst = max(result.spots, key=lambda s: s.damage)
    assert worst.joint.startswith("jkt_m")
    model.fatigue.scf = "given"
    given = jacket_fatigue(model, out, from_time=20.0)
    assert len(given.spots) == len(result.spots)


def test_the_form_shows_the_imported_members(jacket):
    model, _ = jacket
    shown = [g.title for g in forms.FORMS["jacket"] if g.visible is None or g.visible(model)]
    parametric = Jacket.example()
    shown_p = [g.title for g in forms.FORMS["jacket"] if g.visible is None or g.visible(parametric)]
    assert shown.count("Jacket") == 1 and shown_p.count("Jacket") == 1
    group = [g for g in forms.FORMS["jacket"] if g.title == "Jacket" and g.visible(model)][0]
    note = group.items[0].text(model)
    assert "32 members" in note and "8 brace ends" in note
    assert "Legs" not in [getattr(i, "label", "") for i in group.items]


def test_the_blade_mass_by_the_columns_names(tmp_path):
    fst = openfast_files(tmp_path)
    blade = tmp_path / "t_blade.dat"
    # OpenFAST 3.5 on: no PitchAxis column
    blade.write_text(
        "------- BLADE\n1.0   AdjBlMs   - mass\n"
        "---------------------- DISTRIBUTED BLADE PROPERTIES ----\n"
        "BlFract StrcTwst BMassDen FlpStff EdgStff\n(-) (deg) (kg/m) (Nm^2) (Nm^2)\n"
        "0.0 0 400 1e9 1e9\n1.0 0 400 1e9 1e9\n"
    )
    model, notes = importers.import_turbine(fst)
    assert any("3 blades of 19.2 t" in n for n in notes)


@pytest.mark.skipif(
    not shutil.which(os.environ.get("LAGOON_CORAL", "CORAL")), reason="CORAL is not installed"
)
def test_coral_reads_the_imported_jacket(jacket, tmp_path):
    model, _ = jacket
    run = tmp_path / "run"
    run.mkdir()
    (run / "coral.txt").write_text(model.text(standalone=True))
    out = subprocess.run(
        [shutil.which(os.environ.get("LAGOON_CORAL", "CORAL")), "coral.txt", "check"],
        cwd=run,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert "read:" in out.stdout
