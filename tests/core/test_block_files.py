# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""structures.dat, vegetation.dat, transport.dat and the subgrid's raster
(lagoonviz.core.block_files, lagoonviz.core.subgrid): read and written unchanged, made
with values REEF3D takes, checked, one undo step with ctrl.txt."""

import numpy as np
import pytest

from lagoonviz.core import Session, subgrid
from lagoonviz.core import block_files as bf
from lagoonviz.core.input_check import check_case

HAND = """# the dam at the outlet
weir dam   # concrete
    line 100 0 100 50
    crest 1.5      # m
    strange 3

end
pump p1
from 10 5
to 20 5
capacity q.dat
end
"""


@pytest.fixture
def case(tmp_path):
    folder = tmp_path / "river"
    folder.mkdir()
    (folder / "control.txt").write_text("B 1 10.0\nB 10 0.0 200.0 0.0 100.0 0.0 1.0\nM 10 1\n")
    (folder / "ctrl.txt").write_text("A 10 2\nA 210 3\nF 60 2.0\nN 41 10.0\nM 10 1\n")
    x, y = np.meshgrid(np.arange(0, 201, 2.0), np.arange(0, 101, 2.0))
    np.savetxt(folder / "geo.dat", np.c_[x.ravel(), y.ravel(), 0.01 * x.ravel()], fmt="%.3f")
    return folder


def test_a_file_written_by_hand_stays_as_it_is():
    file = bf.BlockFile.parse(HAND, bf.STRUCTURES)
    assert file.text() == HAND
    weir, pump = file.blocks
    assert (weir.name, weir.number("crest"), pump.points()) == ("dam", 1.5, [(10, 5), (20, 5)])
    weir.set("crest", [1.8])
    assert file.text() == HAND.replace("crest 1.5      # m", "crest 1.8   # m")
    texts = [t for _b, _l, t in file.problems()]
    assert texts == ["weir dam: strange is not a statement of a weir"]


def test_every_kind_is_made_complete_but_for_names():
    for name, kinds in bf.KINDS.items():
        file = bf.BlockFile(name)
        for kind in kinds:
            points = bf.middle_points(kind, (0, 200, 0, 100))
            bf.new_block(file, kind.word, points, bed=lambda x, y: 0.01 * x, water=2.0)
        assert file.problems((0, 200, 0, 100)) == []
        again = bf.BlockFile.parse(file.text(), name)
        assert again.text() == file.text()
        assert [b.word for b in again.blocks] == [b.word for b in file.blocks]


@pytest.mark.parametrize(
    "text, message",
    [
        ("weir a\n line 0 0 5 5\nend\n", "no crest"),
        ("weir a\n line 0 0 5 5\n crest 1 2 3\nend\n", "crest: 3 levels for 2 points"),
        ("weir a\n line 0 0 5 5\n crest 1\n breach 2 2\nend\n", "lowest level"),
        ("gate g\n line 0 0 5 5\n sill 0\n opening no.dat\nend\n", "no.dat is not in the case"),
        ("culvert c\n from 1 1 0\n to 900 1 0\n circular 1\nend\n", "one end is outside"),
        ("weir a\n line 0 0 5 5\n crest x\n", "no end"),
        ("weir a\n line 0 0 5 5\n crest x\nend\n", "must be a number"),
    ],
)
def test_what_reef3d_would_stop_at(tmp_path, text, message):
    file = bf.BlockFile.parse(text, bf.STRUCTURES)
    errors = [t for _b, level, t in file.problems((0, 10, 0, 10), tmp_path) if level == "error"]
    assert any(message in t for t in errors), errors


def test_the_transport_file_names_its_substances():
    text = "diffusion 0.1\nsubstance BOD\n decay 0.3\n product NH4 1\nend\noxygen\nend\n"
    file = bf.BlockFile.parse(text, bf.TRANSPORT)
    assert file.text() == text and file.blocks[0].word == bf.GENERAL
    assert [t for _b, _l, t in file.problems()] == [
        "substance BOD: product: there is no substance NH4"
    ]
    file.add("substance", "NH4")
    assert file.problems() == []
    file.add("bed")
    assert [t for _b, _l, t in file.problems()] == ["bed: there is no mud block"]


def test_the_file_and_its_switch_are_one_undo_step(case):
    session = Session()
    session.open_case(case)
    before = session.input_file("ctrl.txt").text()
    file = bf.BlockFile(bf.STRUCTURES)
    bf.new_block(file, "gate", [(50, 0), (50, 100)], bed=lambda x, y: 0.5, water=2.0)
    assert session.set_block_file(bf.STRUCTURES, file) == ["A 238 1", "A 210 11", "A 220 0"]
    assert (case / "structures.dat").read_text() == file.text()
    ctrl = session.input_file("ctrl.txt")
    assert (ctrl.value("A 238"), ctrl.value("A 210"), ctrl.value("A 220")) == (1, 11, 0)
    session.undo()
    assert not (case / "structures.dat").exists()
    assert session.input_file("ctrl.txt").text() == before
    session.redo()
    session.set_block_file(bf.STRUCTURES, None)
    assert not (case / "structures.dat").exists()
    assert "A 238" not in session.input_file("ctrl.txt")
    session.undo()
    assert (case / "structures.dat").exists()


def test_the_blocks_are_drawn_in_the_set_up(case):
    session = Session()
    session.open_case(case)
    (case / "structures.dat").write_text(HAND)
    (case / "vegetation.dat").write_text("patch reed\n box 10 40 10 40\nend\n")
    (case / "transport.dat").write_text("substance a\n load 50 50 1\nend\n")
    from lagoonviz.core.data.setup import read_setup

    marks = {(m.file, m.code, m.occurrence): m for m in read_setup(case).marks()}
    assert np.allclose(marks[("structures.dat", "weir", 0)].segments[0][0], (100, 0, 1.5))
    assert ("structures.dat", "pump", 1) in marks
    assert len(marks[("vegetation.dat", "patch", 0)].segments) == 4
    assert ("transport.dat", "substance", 0) in marks


def test_the_subgrid_is_made_from_the_bathymetry(case):
    session = Session()
    session.open_case(case)
    raster, done = session.make_subgrid()
    assert raster.cell == 2.0 and raster.z.shape == (50, 100) and "A 237 1" in done
    lines = (case / subgrid.FILE).read_text().splitlines()
    assert lines[:2] == ["ncols 100", "nrows 50"] and len(lines) == 56
    assert float(lines[6].split()[10]) == pytest.approx(0.21, abs=1e-3)  # x = 21 m
    assert subgrid.read_header(case / subgrid.FILE)["cellsize"] == 2.0
    session.undo()
    assert not (case / subgrid.FILE).exists() and "A 237" not in session.input_file("ctrl.txt")


def test_scattered_points_leave_no_data_outside():
    rng = np.random.default_rng(1)
    xy = rng.uniform(20, 80, (400, 2))
    raster = subgrid.grid(np.c_[xy, xy[:, 0]], (0, 100, 0, 100), 5.0)
    assert np.isnan(raster.z[0, 0]) and raster.z[10, 10] == pytest.approx(52.5, abs=1e-6)
    assert "-9999" in raster.text()


def test_the_check_before_a_run(case):
    (case / "structures.dat").write_text("weir a\n line 50 0 50 100\nend\n")
    texts = [f.message for f in check_case(case).problems if f.where == "structures.dat"]
    assert texts == ["not read: A 238 is not on in ctrl.txt"]
    ctrl = (case / "ctrl.txt").read_text()
    (case / "ctrl.txt").write_text(ctrl + "A 238 1\nA 237 1\nA 245 1\nN 60 1\n")
    errors = [f"{f.where}: {f.message}" for f in check_case(case).errors]
    for text in (
        "structures.dat: weir a: no crest",
        "A 238: hydraulic structures need the semi-implicit step: A 210 11",
        "A 237: missing: subgrid-topo.asc",
        "A 245: missing: transport.dat",
        "A 245: not on a device (N 60)",
    ):
        assert text in errors
