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
    assert any("RNA as one rigid body" in n for n in notes)
    assert "section owt_ts0 EA" in model.text(f1=0.3)  # the tower as its table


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
