"""The CORAL builder's monopile turbine: its coral.txt and back, the estimate of
its first frequencies, the imports of reference turbines, CORAL's check, and the
session's commands that put it in a case (coral.txt, Z 40 1, undo)."""

import json
import os

import numpy as np
import pytest
from coral_fixtures import fake_coral, openfast_files

from lagoonviz.core import Session
from lagoonviz.core.coral import drawing, importers, run
from lagoonviz.core.coral.estimate import estimate
from lagoonviz.core.coral.monopile import MARK, Monopile, Station

CONTROL = "C 11 6\nC 14 2\nB 1 1.0\nB 10 0.0 400.0 0.0 1.0 0.0 50.0\nM 10 1\n"
CTRL = "A 10 3\nF 60 40.0\nN 41 300.0\n"


@pytest.fixture
def flume(tmp_path):
    case = tmp_path / "flume"
    case.mkdir()
    (case / "control.txt").write_text(CONTROL)
    (case / "ctrl.txt").write_text(CTRL)
    return case


def lines(text, word):
    return [line for line in text.splitlines() if line.split()[:1] == [word]]


def test_the_example_writes_a_coral_txt_and_reads_it_back():
    model = Monopile.example()
    assert not [f for f in model.check() if f.level == "error"]
    text = model.text(f1=0.28)
    assert text.splitlines()[1].startswith(MARK)
    json.loads(text.splitlines()[1][len(MARK) :])  # one line of JSON
    back = Monopile.from_text(text)
    assert back == model
    assert Monopile.from_text("rho 1025\n") is None  # not the builder's
    members = lines(text, "member")
    # clamped: the first member on the ground, the last carries the RNA
    assert "end1 ground" in members[0] and "end2 owt_rna" in members[-1]
    # the members meet: each starts where the one before ended
    ends = [
        (m.split()[m.split().index("p1") + 3], m.split()[m.split().index("p2") + 3])
        for m in members
    ]
    assert all(a[1] == b[0] for a, b in zip(ends, ends[1:], strict=False))
    # the tapered tower has a section at each element (CORAL interpolates EI linearly)
    assert len(lines(text, "section")) > 30
    # damping: zeta = pi f beta
    beta = float(members[0].split()[-1])
    assert np.pi * 0.28 * beta == pytest.approx(0.01, rel=1e-4)
    # the waves from REEF3D, the pile's water inside below z = 0
    assert "fluid_coupling origin 0 0 23.5" in text
    assert "flooded 5.88" in lines(text, "morison")[0]
    standalone = model.text(f1=0.28, standalone=True)
    assert "fluid_coupling" not in standalone and lines(standalone, "morison")


def test_the_pile_takes_the_buoyancy_on_its_wall():
    """The pile stands in the soil: the water's pressure on its wall, not rho g A
    upwards; CORAL gets the seabed on the line (REEF3D's waves and still water have
    no depth in coral.txt)."""
    model = Monopile.example()
    for standalone in (False, True):
        morison = lines(model.text(f1=0.28, standalone=standalone), "morison")
        assert morison and all(
            f"wall_pressure seabed {model.seabed:g}" in m.split(" model ")[0] for m in morison
        )
    model.loads.wall_pressure = False
    text = model.text(f1=0.28)
    assert "wall_pressure" not in " ".join(lines(text, "morison"))
    assert Monopile.from_text(text).loads.wall_pressure is False


def test_the_checks_say_what_is_wrong():
    model = Monopile.example()
    model.tower[0].z = 12.0
    model.rna.mass = 0
    model.pile[1].t = 4.0
    found = {(f.level, f.where) for f in model.check()}
    assert (
        ("error", "tower") in found and ("warning", "rna") in found and ("error", "pile") in found
    )
    model = Monopile.example()
    model.foundation.kind = "sand"  # on soil it must reach into it
    assert any(f.where == "foundation" and f.level == "error" for f in model.check())


def test_steps_of_the_wall_make_members_that_meet():
    model = Monopile.example()
    model.pile = [
        Station(-23.5, 6, 0.07),
        Station(-10, 6, 0.07),
        Station(-9.999, 6, 0.06),
        Station(10, 6, 0.06),
    ]
    text = model.text(f1=0.28)
    members = [m for m in lines(text, "member") if "_pile" in m.split()[1]]
    assert len(members) == 2
    assert members[0].split()[members[0].split().index("p2") + 3] == "-10"
    assert members[1].split()[members[1].split().index("p1") + 3] == "-10"


def test_soil_springs_and_the_estimate():
    model = Monopile.example()
    clamped = estimate(model).frequencies
    assert 0.27 < clamped[0] < 0.29  # CORAL: 0.279 Hz
    model.pile[0].z = -53.5
    for kind in ("linear", "sand", "clay"):
        model.foundation.kind = kind
        assert model.embedded == pytest.approx(30.0)
        text = model.text(f1=0.25)
        assert lines(text, "soil") and lines(text, "soil_layer") and lines(text, "pile")
        assert "end1 ground" not in text
        assert estimate(model).frequencies[0] < clamped[0]  # softer than clamped
    masses = estimate(model).masses
    assert masses["pile below the seabed"] > 0 and masses["total"] == pytest.approx(
        sum(v for k, v in masses.items() if k != "total")
    )


def test_a_coral_txt_is_drawn_in_the_case():
    model = Monopile.example()
    model.x, model.y = 100.0, 0.5
    segments, at = drawing.draw(model.text(f1=0.28), water_level=40.0)
    assert segments.shape[1:] == (2, 3)
    z = segments[:, :, 2]
    assert z.min() == pytest.approx(40.0 - 23.5) and z.max() > 40.0 + 88
    assert at[0] == pytest.approx(100.0)
    # a coral.txt not of the builder: its members and bodies, at fluid_coupling's origin
    text = (
        "section s tube D 2 t 0.1 E 2e11 G 8e10 rho 7850\n"
        "body top mass 1000 cog 0 0 10\n"
        "member m p1 0 0 -5 p2 0 0 10 n 4 section s\n"
        "fluid_coupling origin 50 1 20\n"
    )
    segments, _ = drawing.draw(text)
    points = segments.reshape(-1, 3)
    assert points[:, 2].min() == pytest.approx(15.0) and abs(points[:, 0] - 50).max() <= 1.0 + 1e-9


def test_a_turbine_from_openfast(tmp_path):
    model, notes = importers.import_turbine(openfast_files(tmp_path))
    assert model.water_depth == 20.0 and model.tp_mass == 50000.0
    assert [(s.z, s.t) for s in model.pile] == [(-20, 0.05), (0, 0.05), (0, 0.04), (10, 0.04)]
    assert [s.z for s in model.tower] == [10.0, 80.0] and model.tower[1].m == 2000
    blades = 3 * 400 * 48.0
    assert model.rna.mass == pytest.approx(100000 + 5000 + 40000 + blades)
    # the hub and the blades 5 m upwind, the nacelle 1 m: the centre of mass upwind
    cx = (100000 * -1 + (40000 + blades) * -5) / model.rna.mass
    assert model.rna.dx == pytest.approx(cx)
    assert not [f for f in model.check() if f.level == "error"]
    assert any(n.startswith("RNA ") for n in notes)
    assert "section owt_ts0 EA" in model.text(f1=0.3)  # the tower as its table


def test_the_rotor_from_openfast_idling_and_operating(tmp_path):
    model, notes = importers.import_turbine(openfast_files(tmp_path))
    r = model.rotor
    assert r.modelled and r.mode == "parked" and len(r.airfoils) == 2
    assert all(f.startswith("/") for f in r.files())
    assert r.rpm_rated == pytest.approx(1.2 * 60 / (2 * np.pi), abs=1e-4)
    assert (r.P_rated, r.efficiency, r.K) == (5e6, 0.95, 2e5)
    assert (r.KP, r.KI, r.theta_K) == (0.9, 0.1, 1000.0)
    assert model.tower[0].D == 5.0 and model.tower[-1].D == 3.0  # AeroDyn's tower
    # the parts and the lumped RNA agree
    lumped = model.rna_lumped()
    assert lumped.mass == pytest.approx(100000 + 5000 + 40000 + 3 * 400 * 48.0)
    parked = model.text(f1=0.3)
    assert "body owt_rna" in parked and "rotor " not in parked
    r.mode, r.wind = "idling", 30.0
    idling = model.text(f1=0.3)
    assert "body owt_nac" in idling and "end2 owt_nac" in idling
    assert "rpm 0.5 pitch 90 generator none" in idling and "controller" not in idling
    assert "wind steady U 30" in idling
    # the wind's drag on the tower, AeroDyn's TwrCd (0.5) on the tower's stations
    assert r.tower_cd == 0.5 and "tower drag Cd 0.5" in " ".join(notes)
    drag = next(line for line in idling.splitlines() if line.startswith("wind_drag "))
    towers = [ln.split()[1] for ln in idling.splitlines() if ln.startswith("member owt_tower")]
    assert drag.split()[1] == "owt_twrdrag" and all(f"member {t}" in drag for t in towers)
    stations = sorted(model.tower, key=lambda s: s.z)
    assert f" table {len(stations)} {stations[0].z:.6g} {stations[0].D:.6g} 0.5 " in drag
    assert "wind_drag" not in parked
    r.tower_cd = 0.0
    assert "wind_drag" not in model.text(f1=0.3)
    r.tower_cd = 0.5
    r.mode, r.wind = "operating", 12.0
    text = model.text(f1=0.3, files="/case")
    rotor = next(line for line in text.splitlines() if line.startswith("rotor "))
    assert "hub -5 0 82.5" in rotor and f"blade {r.blade} " in rotor  # absolute: kept
    assert f"airfoils 2 {r.airfoils[0]}" in text and "efficiency 0.95" in text
    r.blade = "coral_files/b.dat"
    assert "blade /case/coral_files/b.dat" in model.text(f1=0.3, files="/case")
    control = next(line for line in text.splitlines() if line.startswith("controller"))
    assert "P_electrical 5e+06" in control and "K 200000" in control and "theta_K 1000" in control
    # the check and the estimate: the RNA as one body
    standalone = model.text(f1=0.3, standalone=True)
    assert "rotor " not in standalone and "body owt_rna" in standalone
    assert not [f for f in model.check() if f.level == "error"]
    r.airfoils = []
    assert any(f.where == "rotor" and f.level == "error" for f in model.check())


def test_the_rotor_takes_aerodyns_bem_options(tmp_path):
    """AeroDyn's BEM_Mod, Skew_Mod (SkewMod of AeroDyn 15), AIDrag, TIDrag, TipLoss into
    CORAL's rotor flags."""
    folder = openfast_files(tmp_path)
    aero = tmp_path / "t_AeroDyn15.dat"
    base = aero.read_text()

    def rotor_line(options: str):
        aero.write_text(base + options)
        model, notes = importers.import_turbine(folder)
        model.rotor.mode, model.rotor.wind = "operating", 12.0
        text = model.text(f1=0.3)
        lines = text.splitlines()
        i = next(k for k, line in enumerate(lines) if line.startswith("rotor "))
        return " ".join(lines[i : i + 4]), model.rotor, " ".join(notes)

    # OpenFAST v4's r-test: BEM_Mod 1, Pitt-Peters, no drag in the induction
    line, r, notes = rotor_line(
        "1   BEM_Mod   - legacy\n1   Skew_Mod   - skew\n"
        "False   AIDrag   - a\nFalse   TIDrag   - t\n"
    )
    assert (r.skew, r.skew_loss, r.drag_induction) == (True, False, False)
    assert " skew_no_loss no_drag_induction" in line and "no_skew " not in line
    assert "BEM_Mod 1 skew_no_loss no_drag_induction" in notes
    # BEM_Mod 2 (polar projection): CORAL's defaults
    line, r, _ = rotor_line("2   BEM_Mod   - polar\n1   Skew_Mod   - skew\nTrue   AIDrag   - a\n")
    assert r.skew_loss and r.drag_induction and "skew_no_loss" not in line
    assert "no_drag_induction" not in line
    # no skew correction, no tip loss
    line, r, _ = rotor_line(
        "2   BEM_Mod   - polar\n0   Skew_Mod   - none\nFalse   TipLoss   - tip\n"
    )
    assert (
        not r.skew and " no_skew" in line and "skew_no_loss" not in line and " no_tip_loss" in line
    )
    # AeroDyn 15 (OpenFAST v3): no BEM_Mod, the legacy one; SkewMod 2 Pitt-Peters, 1 none
    line, r, _ = rotor_line("2   SkewMod   - Pitt/Peters\n")
    assert r.skew and not r.skew_loss and " skew_no_loss" in line
    line, r, _ = rotor_line("1   SkewMod   - uncoupled\n")
    assert not r.skew and " no_skew" in line


def test_a_turbine_from_windio(tmp_path):
    pytest.importorskip("yaml")
    tower = {
        "reference_axis": {"z": {"grid": [0, 1], "values": [10, 80]}},
        "outer_shape": {"outer_diameter": {"grid": [0, 1], "values": [5, 3]}},
        "structure": {
            "outfitting_factor": 1.07,
            "layers": [
                {
                    "name": "wall",
                    "material": "steel",
                    "thickness": {"grid": [0, 1], "values": [0.03, 0.02]},
                }
            ],
        },
    }
    pile = {
        "transition_piece_mass": 80000.0,
        "reference_axis": {"z": {"grid": [0, 0.5, 1], "values": [-50, -20, 10]}},
        "outer_shape": {"outer_diameter": {"grid": [0, 1], "values": [6, 6]}},
        "structure": {
            "layers": [
                {
                    "name": "wall",
                    "material": "steel",
                    "thickness": {"grid": [0, 1], "values": [0.06, 0.05]},
                }
            ]
        },
    }
    import yaml

    path = tmp_path / "t.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "components": {"tower": tower, "monopile": pile},
                "materials": [{"name": "steel", "E": 2e11, "G": 7.93e10, "rho": 7800}],
                "environment": {"water_depth": 20.0},
            }
        )
    )
    model, notes = importers.import_turbine(path, Monopile.example())
    assert model.water_depth == 20.0 and model.tp_mass == 80000.0 and model.outfitting == 1.07
    assert model.pile[1].t == pytest.approx(0.055) and model.tower[1].D == 3
    assert model.rna.mass == Monopile.example().rna.mass  # windIO has no nacelle mass
    assert model.steel.rho == 7800
    assert any("into the soil" in n for n in notes)


def test_coral_checks_the_model(tmp_path, monkeypatch):
    fake = fake_coral(tmp_path)
    monkeypatch.setenv("LAGOON_CORAL", str(fake))
    check = run.check_model(Monopile.example(), folder=tmp_path / "check")
    assert check.ok and check.modes[0].frequency == 0.28 and check.fore_aft()[0].direction == "x"
    text = (tmp_path / "check" / "coral.txt").read_text()
    assert "static" in text and "modes 6" in text and "fluid_coupling" not in text
    monkeypatch.setenv("LAGOON_CORAL", "")
    monkeypatch.setattr(run, "BUILDS", ())
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    assert "make coral" in run.check_model(Monopile.example()).error


@pytest.mark.skipif(not run.find_coral(), reason="no CORAL program")
def test_coral_and_the_estimate_agree():
    model = Monopile.example()
    check = run.check_model(model)
    assert check.ok
    assert check.fore_aft()[0].frequency == pytest.approx(estimate(model).frequencies[0], rel=0.03)


def test_the_session_puts_the_model_in_a_case(flume):
    session = Session()
    case = session.open_case(flume)
    assert session.coral_model() is None and session.coral_text() is None
    model = session.coral_default()
    assert model.swl == 40.0 and model.water_depth == 40.0 and model.end == 300.0
    assert model.loads.plane  # one cell across: a 2D case
    assert model.x == 200.0
    model.pile[0].z = -40.0
    session.set_coral_model(model)
    text = (flume / "coral.txt").read_text()
    assert "fluid_coupling origin 200 0.5 40" in text and " plane" in lines(text, "morison")[0]
    assert session.input_file("ctrl.txt").int("Z 40") == 1
    assert session.coral_model() == model
    # drawn with the set-up
    marks = [m for m in session.data.case_setup(case).marks() if m.file == "coral.txt"]
    assert marks and marks[0].segments[:, :, 2].max() > 40 + 88
    # changed, then undone: the file as it was
    changed = model.copy()
    changed.damping = 2.0
    session.set_coral_model(changed.to_dict())
    assert session.coral_model().damping == 2.0
    session.undo()
    assert (flume / "coral.txt").read_text() == text
    session.undo()  # no coral.txt, no Z 40
    assert not (flume / "coral.txt").exists() and "Z 40" not in session.input_file("ctrl.txt")
    session.redo()
    assert session.coral_model() == model
    # CORAL's own waves: no Z 40
    own = model.copy()
    own.waves.kind = "jonswap"
    session.set_coral_model(own)
    assert "Z 40" not in session.input_file("ctrl.txt")
    assert lines(session.coral_text(), "waves")
    session.set_coral_model(None)
    assert not (flume / "coral.txt").exists()


def test_the_rotor_files_go_into_the_case(flume, tmp_path):
    session = Session()
    session.open_case(flume)
    source = tmp_path / "turbine"
    source.mkdir()
    model, _ = importers.import_turbine(openfast_files(source))
    model.rotor.mode = "operating"
    session.place_coral(model)
    session.set_coral_model(model)
    folder = flume / "coral_files"
    assert sorted(p.name for p in folder.iterdir()) == [
        "af_00.dat",
        "af_01.dat",
        "t_AeroDyn_blade.dat",
        "t_blade.dat",
    ]
    stored = session.coral_model()
    assert stored.rotor.blade == "coral_files/t_AeroDyn_blade.dat"
    assert "airfoils 2 coral_files/af_00.dat coral_files/af_01.dat" in session.coral_text()
    session.undo()  # coral.txt and the files: one step
    assert not (flume / "coral.txt").exists() and not list(folder.iterdir())


def test_the_script_line_makes_the_same_model(flume):
    session = Session()
    session.open_case(flume)
    model = session.coral_default()
    session.set_coral_model(model)
    script = session.stack._done[-1].to_script()
    assert script.startswith("session.set_coral_model({")
    os.remove(flume / "coral.txt")
    other = Session()
    other.open_case(flume)
    eval(script, {"session": other})  # noqa: S307 - the recorded line
    assert other.coral_model() == model


def test_the_tower_drag_of_every_turbine():
    from lagoonviz.core.coral.floating import Floating
    from lagoonviz.core.coral.jacket import Jacket
    from lagoonviz.core.coral.monopile import Monopile, tower_drag_lines

    for cls in (Monopile, Floating, Jacket):
        model = cls.example()
        model.rotor.wind = 11.4
        written = model.text(f1=0.3).splitlines()
        towers = [ln.split()[1] for ln in written if ln.startswith(f"member {model.name}_tower")]
        drag = tower_drag_lines(model, written)
        assert towers and len(drag) == 1, cls.__name__
        assert drag[0].count(" member ") == len(towers) and " table " in drag[0]
        model.rotor.wind = 0.0
        assert not tower_drag_lines(model, written)  # no wind, no drag
