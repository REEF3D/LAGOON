# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The validation library: its theories, its cases, a set of them made and measured."""

import json
import math

import numpy as np
import pytest

from lagoonviz.core import validation as v
from lagoonviz.core.campaigns import campaign_runs, campaign_table
from lagoonviz.core.data.controlfile import CONTROL, CTRL, ControlFile
from lagoonviz.core.input_check import check_case
from lagoonviz.core.scenarios.base import G


def test_stoker():
    time = np.linspace(0.0, 5.0, 501)
    depth = v.stoker(26.6, time, 1.0, 0.2, 20.0)
    behind = depth[-1]
    assert depth[0] == 0.2 and 0.2 < behind < 1.0
    # mass and momentum over the bore, from its arrival
    bore = 6.6 / time[np.argmax(depth > 0.3)]
    speed = bore * (behind - 0.2) / behind
    assert speed == pytest.approx(2 * (math.sqrt(G) - math.sqrt(G * behind)), rel=0.01)
    assert (behind * speed * (bore - speed)) == pytest.approx(
        0.5 * G * (behind**2 - 0.2**2), rel=0.01
    )
    # before the dam the water falls from its own depth, in time and never below
    up = v.stoker(10.0, time, 1.0, 0.2, 20.0)
    assert up[0] == 1.0 and np.all(np.diff(up) <= 1e-12) and up[-1] > behind


def test_diffraction_theory_agrees_with_the_measured_forces():
    """MacCamy and Fuchs beside the measurements of REEF3D's tutorial 11.14."""
    force = v.maccamy_fuchs(0.07, 1.22, 0.505, 0.25)
    data = v._numbers(v.BUILT_IN / "pile_waves" / "force_measured.txt")
    assert force == pytest.approx(0.5 * np.ptp(data[:, 1]), rel=0.1)
    # a slender cylinder: Morison's inertia with Cm 2
    k = 2 * math.pi / 1.5
    thin = v.maccamy_fuchs(0.01, 2 * math.pi / math.sqrt(G * k), 50.0, 0.01)
    assert thin == pytest.approx(2.0 * 1000 * math.pi * 0.005**2 * G * 0.005, rel=0.01)


def test_every_case_is_a_case(tmp_path):
    cases = v.library()
    assert {"regular_wave", "dam_break", "pile_waves", "pile_breaking"} <= set(cases)
    chosen = [(case, solver) for case in cases.values() for solver in case.solvers]
    folder, runs = v.make_suite(tmp_path, "all", chosen, processes=2)
    assert v.is_suite(folder) and campaign_runs(folder) == runs
    parameters, _runs, rows = campaign_table(folder)
    assert [p["symbol"] for p in parameters] == ["case", "solver"] and len(rows) == len(chosen)
    for (case, solver), run in zip(chosen, runs, strict=True):
        cells, seconds = case.cost(solver)
        assert cells > 100 and seconds > 0
        ctrl, control = ControlFile.read(run / CTRL), ControlFile.read(run / CONTROL)
        assert ctrl.int("M 10") == control.int("M 10") == 2
        problems = [p for p in check_case(run).errors if p.where != "DIVEMesh_Grid"]
        assert not problems, (run.name, problems)
        assert v.evaluate(run, case, solver).why == "not finished"
    assert (runs[-1] / "force_measured.txt").is_file()
    assert not list(runs[-1].glob("*.NHFLOW.txt"))
    assert all(c.outcome is None for c in v.evaluate_suite(folder))
    with pytest.raises(FileExistsError):
        v.make_suite(tmp_path, "all", chosen)


def _own_case(tmp_path, amplitude=100.0, shift=3.3):
    """A case of one's own: a measured force, its clock another one."""
    folder = tmp_path / "mine" / "my_pile"
    folder.mkdir(parents=True)
    texts = v.CASES["regular_wave"].files("NHFLOW")
    for name, text in texts.items():
        (folder / name).write_text(text)
    t = np.arange(0.0, 9.0, 0.05)
    data = amplitude * np.sin(2 * math.pi * (t + shift) / 1.5)
    rows = "\n".join(f"{a:.3f};{b:.4f}" for a, b in zip(t, data, strict=True))
    (folder / "measured.csv").write_text("time;force\n" + rows + "\n")
    about = {
        "title": "My pile",
        "source": "my flume, 2026",
        "solver": "NHFLOW",
        "compare": [
            {"name": "Force", "series": "Force box 1", "column": "Fx", "unit": "N",
             "data": "measured.csv", "waves": True, "limit": 10}
        ],
    }  # fmt: skip
    (folder / v.CASE_FILE).write_text(json.dumps(about))
    return folder


def _write_force(run, amplitude):
    folder = run / "REEF3D_NHFLOW_Force"
    folder.mkdir()
    t = np.arange(0.0, 30.0, 0.02)
    force = amplitude * np.sin(2 * math.pi * t / 1.5)
    np.savetxt(
        folder / "REEF3D_NHFLOW_Force-1.dat",
        np.column_stack([np.arange(t.size), t, force, 0 * t, 0 * t]),
        fmt="%.8g", delimiter=" \t ", comments="",
        header="x_start xend     y_start y_end     z_start z_end\n0 1 0 1 0 1\n\n\n"
        "it \t time \t Fx \t Fy \t Fz ",
    )  # fmt: skip
    (run / "LAGOON_Run").mkdir()
    (run / "LAGOON_Run" / "run.sh").write_text("")
    (run / "LAGOON_Run" / "exit").write_text("0 reef3d\n")


def test_own_measurements_and_two_validations_side_by_side(tmp_path):
    folder = _own_case(tmp_path)
    case = v.library(folder.parent)["my_pile"]
    outcomes = []
    for name, amplitude in (("before", 104.0), ("after", 120.0)):
        suite, (run,) = v.make_suite(tmp_path, name, [(case, "NHFLOW")])
        _write_force(run, amplitude)
        (one,) = v.evaluate_suite(suite)
        assert one.why == "" and one.title == "My pile"
        outcomes.append([one])
    first, second = outcomes[0][0].outcome, outcomes[1][0].outcome
    assert first.passed and first.measures[0].error == pytest.approx(4.0, abs=0.8)
    # brought in step: only the amplitude is left of the difference
    assert abs(first.measures[1].error) < 3.0 and "moved by" in first.notes[0]
    assert outcomes[1][0].state == "differs"
    assert second.measures[0].error == pytest.approx(20.0, abs=1.0)
    (height, _shape) = v.compare_suites(*outcomes)
    assert height.moved == pytest.approx(16.0, abs=0.8)
    assert [p.name for p in v.suites_beside(tmp_path / "after")] == ["before"]
    table = v.save_table(outcomes[0], tmp_path / "t.csv").read_text(encoding="utf-8-sig")
    assert "My pile,NHFLOW,Force: from trough to crest" in table and "my flume, 2026" in table


def test_a_folder_that_is_no_case_says_why(tmp_path):
    folder = _own_case(tmp_path)
    (folder / "measured.csv").unlink()
    with pytest.raises(ValueError, match=r"no measured\.csv"):
        v.read_case(folder)
    (folder / v.CASE_FILE).write_text("{")
    with pytest.raises(ValueError, match="does not read"):
        v.read_case(folder)
    with pytest.raises(ValueError, match="no validation case"):
        v.read_case(tmp_path)
    assert "my_pile" not in v.library(folder.parent)


def test_the_force_is_taken_before_the_sides_count(tmp_path):
    case = v.CASES["pile_diffraction"]
    texts = case.files("NHFLOW")
    for name, text in texts.items():
        (tmp_path / name).write_text(text)
    assert "G 1 1 " in texts["ctrl.txt"] and "G 10 " in texts["ctrl.txt"]
    until = v._diffraction_case("NHFLOW").alone_until()
    assert 7.0 < until < 8.4
    wanted = v.maccamy_fuchs(**v.DIFFRACTION)
    time = np.arange(0.0, 8.4, 0.02)
    force = wanted * np.where(time < until, 1.0, 0.5) * np.cos(2 * np.pi * time / 1.2 + 0.4) + 1.0
    folder = tmp_path / "REEF3D_NHFLOW_Force"
    folder.mkdir()
    head = "x_start xend     y_start y_end     z_start z_end\n3.7 4.5 . 2 2.8 . 0 0.56\n\n\n"
    rows = "".join(
        f"{k} {t:.4f} {f:.6f} 0 0\n" for k, (t, f) in enumerate(zip(time, force, strict=True))
    )
    (folder / "REEF3D_NHFLOW_Force-1.dat").write_text(f"{head}it time Fx Fy Fz\n{rows}")
    outcome = case.measure(v.Run(tmp_path))
    assert outcome.measures[0].value == pytest.approx(wanted, rel=0.01)
