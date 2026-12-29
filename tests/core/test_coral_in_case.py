# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A coupled FNPF + CORAL case (Z 40 1) checked before the run: coral.txt itself, the
floating bodies that CORAL drives, their hulls and places, the water on both sides;
the hulls and the structure drawn where REEF3D has them; why a run stopped."""

import numpy as np
import pytest

from lagoonviz.core.coral.in_case import check_coral_case
from lagoonviz.core.coral.parts import Parts
from lagoonviz.core.coral.statements import parse, references
from lagoonviz.core.data.hulls import hull_names, read_hulls
from lagoonviz.core.data.setup import read_setup
from lagoonviz.core.input_check import check_case

CONTROL = "C 11 6\nC 14 7\nB 1 0.5\nB 2 40 8 10\nB 10 0 20 0 4 0 1\nM 10 1\n"
CTRL = """\
A 10 3
B 90 1
B 92 2
B 93 0.1 4.0
B 98 2
B 99 1
B 96 4 8
F 60 5.0
N 41 20
N 48 2
P 10 0
P 18 1
P 180 1
P 182 0.1
W 1 1025
W 22 -9.81
X 10 1
X 11 1 1 1 1 1 1
X 22 500
X 180 1
M 10 1
Z 40 1
"""
CORAL = """\
rho 1025
time dt 0.01 end 1000
output dt 0.05 file box.dat
fluid_coupling origin 10 2 5
fluid_kinematics
body box mass 500 cog 0 0 0
mooring m1 dynamic a ground -8 0 -5 b box -0.5 0 -0.5 L 9 d 0.02 mass 1 EA 1e6 nseg 10
fluid_body box
"""


def _cube(centre=(10.0, 2.0, 5.0), size=1.0) -> str:
    """An ASCII STL of a cube (normals outwards)."""
    c = np.asarray(centre) - size / 2
    faces = [
        ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)),
        ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)),
        ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)),
        ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)),
        ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)),
        ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)),
    ]
    lines = ["solid cube"]
    for a, b, d, e in faces:
        for corners in ((a, b, d), (a, d, e)):
            lines.append("facet normal 0 0 0\nouter loop")
            lines += ["vertex " + " ".join(f"{x:.8g}" for x in c + size * np.array(p))
                      for p in corners]  # fmt: skip
            lines.append("endloop\nendfacet")
    return "\n".join([*lines, "endsolid cube", ""])


@pytest.fixture(autouse=True)
def no_coral_program(monkeypatch):
    """LAGOON's own word (a CORAL on this machine left out)."""
    monkeypatch.setattr("lagoonviz.core.coral.run.find_coral", lambda preferred=None: None)


def case(folder, coral: str | None = CORAL, ctrl: str = CTRL, stl: str | None = None):
    (folder / "control.txt").write_text(CONTROL)
    (folder / "ctrl.txt").write_text(ctrl)
    if coral is not None:
        (folder / "coral.txt").write_text(coral)
    (folder / "floating.stl").write_text(_cube() if stl is None else stl)
    return read_setup(folder)


def said(setup) -> list[tuple[str, str, str]]:
    return [(f.level, f.where, f.message) for f in check_coral_case(setup)]


def one(setup, level: str, where: str, text: str) -> None:
    found = said(setup)
    assert any(a == level and b == where and text in c for a, b, c in found), found


def test_a_good_case_has_nothing_to_say(tmp_path):
    assert said(case(tmp_path)) == []
    report = check_case(tmp_path)
    assert [p.where for p in report.errors] == ["DIVEMesh_Grid"]  # not made yet
    # the free surface alone is an output (P 180 1, P 182)
    assert not [p for p in report.problems if "3D output" in p.message]


def test_coral_txt_there_and_switched_on(tmp_path):
    one(case(tmp_path, coral=None), "error", "Z 40", "missing: coral.txt")
    (tmp_path / "off").mkdir()
    off = case(tmp_path / "off", ctrl=CTRL.replace("Z 40 1\n", ""))
    one(off, "warning", "coral.txt", "Z 40 is not on")


def test_errors_in_coral_txt_reach_the_input_check(tmp_path):
    case(tmp_path, CORAL.replace("fluid_body box", "fluid_body bix").replace("EA 1e6", "EAx 1e6"))
    found = {(p.level, p.where) for p in check_case(tmp_path).problems}
    # (warnings: the Run mode does not start a case with errors, and the catalog may be old)
    assert ("warning", "coral.txt:8") in found  # no body 'bix'
    assert ("warning", "coral.txt:7") in found  # 'EA' missing, 'EAx' a typo?


def test_a_file_of_coral_txt_that_is_not_there(tmp_path):
    setup = case(tmp_path, CORAL + "shape box stl box.stl\n")
    one(setup, "warning", "coral.txt:9", "missing: the file box.stl")
    (tmp_path / "box.stl").write_text(_cube())
    assert said(read_setup(tmp_path)) == []


def test_the_bodies_coral_drives(tmp_path):
    def at(name, coral=CORAL, ctrl=CTRL):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "floating-1.stl").write_text(_cube((14, 2, 5)))
        return case(folder, coral, ctrl)

    one(at("a", ctrl=CTRL.replace("X 10 1\n", "")), "warning", "coral.txt:8", "X 10 is off")
    one(at("b", ctrl=CTRL + "X 20 2\n"), "error", "X 20", "all 2 floating bodies or none")
    one(
        at("c", CORAL.replace("fluid_body box", "fluid_body box n 1")),
        "warning",
        "coral.txt:8",
        "n",
    )
    one(at("d", ctrl=CTRL + "A 310 5\n"), "error", "A 310", "theta-Robin")
    one(at("e", ctrl=CTRL + "X 310 1 0 0 0 1 1 1 1 1 1 1 1 1 1\n"), "warning", "X 310", "not used")
    held = CTRL.replace("X 11 1 1 1 1 1 1", "X 11 0 1 1 1 1 1")
    one(at("f", ctrl=held), "warning", "X 11", "fixes its surge")
    joint = CORAL + "joint j prismatic ground box point 0 0 0 axis 0 0 1\n"
    assert said(at("g", joint, held)) == []
    # two bodies, both driven
    two = CORAL + "body b2 mass 500 cog 4 0 0\nfluid_body b2\n"
    assert said(at("h", two, CTRL + "X 20 2\n")) == []
    one(at("i", two, CTRL + "X 20 2\nX 23 10 2 5\n"), "warning", "X 23", "each of the 2 bodies")


def test_where_the_body_starts(tmp_path):
    low = CORAL.replace("cog 0 0 0", "cog 0 0 -0.4")
    one(case(tmp_path, low), "warning", "coral.txt:6", "0.4 m away")
    # a decay test: moved by its offset, the hull and X 23 with it
    decay = CORAL.replace("cog 0 0 0", "cog 0 0 0 offset 0 0 0.5")
    up = case(tmp_path, decay, CTRL + "X 23 10 2 5.5\n", _cube((10, 2, 5.5)))
    assert said(up) == []
    own = CORAL.replace("mass 500", "mass 700").replace("fluid_body box", "fluid_body box own_mass")
    one(case(tmp_path, own), "warning", "coral.txt:6", "700 kg here (own_mass), 500 kg")


def test_the_water_on_both_sides(tmp_path):
    still = CORAL.replace("fluid_kinematics\n", "")
    one(case(tmp_path, still), "note", "coral.txt:6", "still water, not REEF3D's waves")
    # the frames the same (no origin), the water 5 m up: the line takes z = 0
    frame = still.replace("fluid_coupling origin 10 2 5\n", "").replace("cog 0 0 0", "cog 10 2 5")
    frame = frame.replace("ground -8 0 -5 b box -0.5 0 -0.5", "ground 2 2 0 b box 9.5 2 4.5")
    one(case(tmp_path, frame), "warning", "coral.txt:5", "fluid_coupling origin 0 0 5")
    one(case(tmp_path, CORAL.replace("rho 1025", "rho 1250")), "warning", "coral.txt:1", "W 1")
    one(case(tmp_path, ctrl=CTRL.replace("W 22 -9.81\n", "")), "warning", "W 22", "gravity")


def test_a_structure_outside_of_the_domain(tmp_path):
    away = CORAL.replace("origin 10 2 5", "origin 100 2 5").replace("fluid_body box\n", "")
    one(case(tmp_path, away), "warning", "fluid_coupling", "outside of REEF3D's domain")


def test_floating_sheets(tmp_path):
    sheet = (
        "rho 1025\ntime dt 0.05 end 100\nstatic\nfluid_coupling origin 0 0 5\n"
        "shell mat plate 6 0 0 size 4 1 cells 20 2 E 1e9 nu 0 t 0.01 rho 500 node bow 6 0 0 "
        "node stern 10 0 0\nspring moor a bow 6 0 0 b ground 1 0 0 k 10\n"
        "fluid_sheet sea shell mat\n"
    )
    free = CTRL.replace("X 10 1\n", "")
    assert said(case(tmp_path, sheet, free)) == []
    one(case(tmp_path, sheet, free + "G 1 1\n"), "error", "coral.txt:7", "mesh refinement")
    one(case(tmp_path, sheet, CTRL), "error", "coral.txt:7", "floating bodies")
    marks = [m for m in case(tmp_path, sheet, free).marks() if m.file == "coral.txt"]
    x = np.concatenate([m.segments.reshape(-1, 3) for m in marks])
    assert x[:, 0].min() == 1 and x[:, 0].max() == 10 and set(x[:, 2]) == {5.0}


def test_the_hulls_reef3d_reads(tmp_path):
    setup = case(tmp_path, ctrl=CTRL + "X 20 2\nX 182 1 0 0.5\n")
    assert hull_names(setup.ctrl) == ["floating.stl", "floating-1.stl"]
    (hull,) = read_hulls(tmp_path, setup.ctrl)
    assert np.allclose(hull.centre, (11, 2, 5.5)) and hull.size == pytest.approx(3**0.5)
    found = {(p.level, p.where) for p in check_case(tmp_path).problems}
    assert ("error", "floating-1.stl") in found  # missing: REEF3D would hang
    assert "not drawn: floating-1.stl" in read_setup_notes(setup)
    drawn = [m for m in setup.marks() if m.code == "X 180"]
    assert len(drawn) == 1 and drawn[0].segments.reshape(-1, 3)[:, 2].max() == pytest.approx(6.0)
    assert "floating.stl" in setup.files


def read_setup_notes(setup) -> list[str]:
    setup.marks()
    return setup.notes


def test_without_an_origin_the_frames_are_the_same(tmp_path):
    same = CORAL.replace("fluid_coupling origin 10 2 5\n", "").replace("cog 0 0 0", "cog 10 2 5")
    setup = case(tmp_path, same.replace("a ground -8 0 -5 b box -0.5 0 -0.5", "a ground 2 2 0 b "
                                        "box 9.5 2 4.5"))  # fmt: skip
    marks = [m for m in setup.marks() if m.file == "coral.txt"]
    top = max(m.segments[..., 2].max() for m in marks)
    assert 5 <= top < 5.5  # not at the water level above z = 5
    # the crosses fit the flume: 1 % of its length
    assert np.ptp(marks[0].segments[..., 0]) == pytest.approx(0.4)


def test_shells_their_nodes_and_lists_of_names():
    parts = Parts.from_text(
        "time dt 0.1 end 1\nbody box mass 1 cog 0 0 0\n"
        "shell mat plate 0 0 0 size 4 1 cells 4 1 E 1e9 nu 0 t 0.01 rho 500 "
        "attach box 1 2 0 1 * * node bow 0 0 0 node stern 4 0 0\n"
        "spring s a bow 0 0 0 b box 0 0 0 EA_curve rope.dat\n"
        "hydro h file box.db bodies box no_excitation\n"
        "mooring m dynamic a ground 9 0 -9 b box 0 0 0 section c 5 5 section c 5 5\n"
        "line_type c d 0.1 mass 5 EA 1e7\n"
        "mooring t dynamic a ground 5 0 -9 b m.p1 type c L 9\n"
        "cable_fatigue m.2 steel kT 1 kC 1 log_a 12 m 3\n"
        "cable_fatigue * steel kT 1 kC 1 log_a 1 m 3\n"
    )
    assert [f.message for f in parts.check() if f.level != "note"] == []
    assert set(parts.objects()["body"]) == {"box", "bow", "stern"}
    renamed = parts.renamed(1, "raft")  # the shell, the spring and the database follow
    assert "attach raft 1 2 0 1 * *" in renamed.text() and "bodies raft no_exc" in renamed.text()
    line = parts.renamed(5, "riser").text()
    assert "b riser.p1" in line and "cable_fatigue riser.2 steel" in line
    shell = parse("shell m plate 0 0 0 size 4 1 cells 4 1 node a 0 0 0 node b 4 0 0\n")[0]
    assert shell.more() == [] and [r.name for r in references(shell)] == []


def test_a_name_in_a_line_the_catalog_does_not_know_is_not_lost():
    parts = Parts.from_text("time dt 1 end 1\nbody hull mass 1 cog 0 0 0\nsail main body hull x\n")
    with pytest.raises(ValueError, match="line 3 .sail. names 'hull' too"):
        parts.renamed(1, "yacht")
    known = Parts.from_text(
        "time dt 1 end 1\ncollar rail 5\nspring s a rail_3 0 0 0 b ground 0 0 0 k 1"
    )
    assert not [f for f in known.check() if f.level == "error"]  # the collar may make rail_3


def test_more_words_stay_where_they_stand():
    line = (
        "winch w a ground 0 0 9 b hook 0 0 0 EA 200 hoist 0.1 from 1 until 5 compensate 0.8 tau 2"
    )
    winch = parse(line + "\n")[0]
    assert winch.more() == ["from", "1", "until", "5", "tau", "2"]
    later = winch.with_more(["from", "2", "until", "6", "tau", "2"])
    assert " ".join(later.words) == line.replace("from 1 until 5", "from 2 until 6")
    with pytest.raises(ValueError, match="As text"):
        winch.with_more(["from", "2"])


def test_why_a_run_with_coral_stopped(tmp_path):
    from types import SimpleNamespace

    from lagoonviz.core.runs import _why

    log = tmp_path / "log"
    log.write_text(
        "!!! REEF3D::CORAL: CORAL input, line 8 (fluid_body): unknown body 'bix' !!!\n\n"
        "MPI_ABORT was invoked on rank 0\nPrimary job terminated normally ... signal 6\n"
    )
    job = SimpleNamespace(run_folder=tmp_path, log=log)
    assert _why(job, 1) == (
        "REEF3D::CORAL stopped: CORAL input, line 8 (fluid_body): unknown body 'bix'"
    )


def test_corals_own_word_counts_when_it_is_there(tmp_path, monkeypatch):
    """The program reads coral.txt (here one that says what it got): its message goes to
    the line, and what LAGOON alone finds strange is a warning when CORAL takes it."""
    from lagoonviz.core.coral.run import read_parts

    program = tmp_path / "CORAL"
    program.write_text(
        "#!/bin/sh\ncp coral.txt " + str(tmp_path / "got.txt") + "\n"
        "n=$(grep -n 'EA 13' coral.txt | cut -d: -f1)\n"
        'if [ -n "$n" ]; then echo "CORAL input, line $n (mooring): unlucky"; exit 1; fi\n'
        'echo "input coral.txt: 1 bodies"\n'
    )
    program.chmod(0o755)
    (tmp_path / "wind.txt").write_text("0 1\n")
    monkeypatch.setattr("lagoonviz.core.coral.run.find_coral", lambda preferred=None: program)
    text = CORAL + "sail main body box shape wind.txt\n"
    read = read_parts(Parts.from_text(text), program, files=str(tmp_path))
    assert read.ok and read.summary == "1 bodies"
    got = (tmp_path / "got.txt").read_text()
    assert "time dt 0.01 end 0\n" in got and str(tmp_path / "wind.txt") in got
    cut = Parts.from_text(text.replace("end 1000", "end"))
    assert (
        read_parts(cut, program).ok and "time dt 0.01 end\n" in (tmp_path / "got.txt").read_text()
    )

    assert said(case(tmp_path)) == []
    typo = case(tmp_path, CORAL.replace("nseg 10", "nsegs 10"))
    one(typo, "warning", "coral.txt:7", "'nsegs' is not a word of it")
    one(case(tmp_path, CORAL.replace("EA 1e6", "EA 13")), "error", "coral.txt:7", "unlucky")


def test_a_case_in_a_folder_with_spaces(tmp_path):
    """ "Dropbox (Personal)": CORAL parts the words of coral.txt at spaces."""
    from lagoonviz.core.coral.base import one_word, reachable

    folder = tmp_path / "Dropbox (Personal)" / "case"
    scratch = tmp_path / "scratch"
    (folder / "CORAL_longterm" / "ss01").mkdir(parents=True)
    scratch.mkdir()
    (folder / "box.stl").write_text("solid")
    assert reachable(str(tmp_path), scratch) == str(tmp_path)  # nothing to do
    assert reachable(str(folder), folder / "CORAL_longterm" / "ss01") == "../.."
    link = reachable(str(folder), scratch)
    assert link == "case" and (scratch / link / "box.stl").is_file()
    assert reachable(str(folder), scratch) == "case"  # again
    assert one_word("my hull #2.stl") == "my_hull__2.stl"


def test_a_run_that_stopped_with_code_0_is_not_done(tmp_path):
    """FNPF stops at some couplings with a message and code 0: no end in its run log."""
    from types import SimpleNamespace

    from lagoonviz.core.runs import _never_ran

    log = tmp_path / "log"
    job = SimpleNamespace(run_folder=tmp_path, log=log)
    open_end = SimpleNamespace(run_id="r1", state="running", time=None)
    log.write_text(
        "t/T: 0\n6DOF FNPF: 1 of 2 bodies are driven externally (fluid_body), all or none must be\n"
    )
    assert "all floating bodies (fluid_body) or none" in _never_ran(job, open_end)
    log.write_text("something else\n")
    assert _never_ran(job, open_end) == ("REEF3D ended before its first time step: see its output")
    log.write_text("------\n12\nsimtime: 0.5\n")
    assert _never_ran(job, open_end) == ""  # it ran
    done = SimpleNamespace(run_id="r1", state="finished", time=2.0)
    assert _never_ran(job, done) == "" and _never_ran(job, None) == ""


def test_of_a_command_given_twice_the_last_counts(tmp_path):
    one(case(tmp_path, ctrl="A 310 3\n" + CTRL + "A 310 5\n"), "error", "A 310", "theta-Robin")
    assert said(case(tmp_path, ctrl="A 310 5\n" + CTRL + "A 310 3\n")) == []
