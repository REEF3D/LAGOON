# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The refined tiles LAGOON lays out before a run: the numbers of cells are those
REEF3D (hans_dev, December 2026) reported for the same input."""

import numpy as np
import pytest

from lagoonviz.core import Session
from lagoonviz.core.data.refinement import check_refinement, default_box, outline
from lagoonviz.core.data.setup import read_setup
from lagoonviz.core.input_check import check_case

WALLS = "C 11 21\nC 12 21\nC 13 21\nC 14 21\nC 15 21\nC 16 3\n"


def case(folder, control, ctrl):
    folder.mkdir(exist_ok=True)
    (folder / "control.txt").write_text(control)
    (folder / "ctrl.txt").write_text(ctrl)
    return folder


@pytest.fixture
def pile(tmp_path):
    """REEF3D's regression case cfd_3d_pile_column_amr: two levels around a pile."""
    return case(
        tmp_path / "pile",
        WALLS + "B 1 0.02\nB 10 0.0 0.6 0.0 0.3 0.0 0.4\nM 10 1\n",
        "A 10 6\nF 60 0.24\nG 1 2\nG 15 0.24 0.36 0.09 0.21 0.16 0.32\n",
    )


@pytest.fixture
def channel(tmp_path):
    """SFLOW, 1000 x 100 m at 10 m, open at both ends."""
    return case(
        tmp_path / "channel",
        "C 11 1\nC 12 21\nC 13 21\nC 14 2\nC 15 21\nC 16 21\nB 1 10.0\n"
        "B 10 0.0 1000.0 0.0 100.0 0.0 10.0\nM 10 1\n",
        "A 10 2\nG 1 2\nG 4 4\nG 10 300 700 10 60\nG 10 600 990 40 100\nG 11 450 500 0.0 20\n",
    )


def counts(folder):
    return [level.cells for level in read_setup(folder).refinement().levels]


def test_cfd_blocks_around_a_box(pile):
    plan = read_setup(pile).refinement()
    assert [level.cells for level in plan.levels] == [30 * 15 * 20, 23040, 24576]
    assert [level.size for level in plan.levels] == pytest.approx([0.02, 0.01, 0.005])
    assert plan.unit == "cells" and plan.uniform_cells == (120, 60, 80)
    fine = outline(plan, 2)
    # larger than the box given: whole tiles of 8 cells of 0.005 m
    assert fine[:, :, 0].min() == pytest.approx(0.24) and fine[:, :, 0].max() == pytest.approx(0.36)
    assert fine[:, :, 1].min() == pytest.approx(0.08) and fine[:, :, 1].max() == pytest.approx(0.24)
    assert len(fine) == 12  # one body: the edges of a box
    assert len(outline(plan, 2, "plan")) == 4 and len(outline(plan, 1, "side")) == 4


def test_cfd_box_of_a_level_of_its_own(pile):
    (pile / "ctrl.txt").write_text("A 10 6\nG 1 2\nG 16 1 0.24 0.36 0.09 0.21 0.16 0.32\n")
    level0, level1, level2 = counts(pile)
    assert level1 > 0 and level2 == 0


def test_column_solvers_keep_off_the_open_sides_and_g_11(channel):
    # G 14 0: the tiles alone; SFLOW's default joins them into larger patches
    text = (channel / "ctrl.txt").read_text()
    (channel / "ctrl.txt").write_text(text + "G 14 0\n")
    assert counts(channel) == [1000, 2176, 5472]
    (channel / "ctrl.txt").write_text(text)
    assert counts(channel) == [1000, 2416, 5472]
    plan = read_setup(channel).refinement()
    assert outline(plan, 1, "plan")[:, :, 0].max() <= 950.0  # 5 cells from the outflow


def test_more_boxes_of_sflow_as_reef3d_joins_them(channel):
    (channel / "ctrl.txt").write_text(
        "A 10 2\nG 1 3\nG 4 4\nG 10 300 500 10 60\nG 10 480 690 40 100\nG 10 600 800 30 50\n"
        "G 11 700 730 0.0 20\n"
    )
    assert counts(channel) == [1000, 2192, 6080, 14912]


def test_two_dimensional_flume_with_zones(tmp_path):
    """NHFLOW, a slice with a generation zone and a beach: nothing refined in them."""
    folder = case(
        tmp_path / "flume",
        "C 11 6\nC 12 3\nC 13 3\nC 14 7\nC 15 21\nC 16 3\nB 2 240 1 10\n"
        "B 10 0.0 24.0 0.0 0.1 0.0 1.0\nM 10 1\n",
        "A 10 5\nB 90 1\nB 92 1\nB 93 0.02 2.0\nB 96 4.0 8.0\nB 98 2\nB 99 1\nF 60 0.5\n"
        "G 1 1\nG 10 0.0 20.0 -10 10\n",
    )
    setup = read_setup(folder)
    plan = setup.refinement()
    x = outline(plan, 1, "side")[:, :, 0]
    assert x.min() >= 4.0 and x.max() <= 16.0 and x.max() - x.min() > 10.0
    # in CFD the zones are refined too, but for the blocks at the ends
    (folder / "ctrl.txt").write_text(
        "A 10 6\nB 90 1\nB 92 1\nB 93 0.02 2.0\nB 96 4.0 8.0\nB 98 2\nB 99 1\nF 60 0.5\n"
        "G 1 1\nG 15 0.0 24.0 -10 10 0.4 0.6\n"
    )
    x = outline(read_setup(folder).refinement(), 1, "side")[:, :, 0]
    assert 0.0 < x.min() < 1.0 and 23.0 < x.max() < 24.0


def test_a_curvilinear_grid_refines_along_its_lines(channel):
    from lagoonviz.core.data.refinement import plan_refinement

    setup = read_setup(channel)
    straight = plan_refinement(setup)
    x, y = np.meshgrid(np.linspace(0, 1000, 101), np.linspace(0, 100, 11))
    setup.curvgrid = (x, y + 0.2 * x, np.zeros_like(x))
    plan = plan_refinement(setup)
    assert plan.levels[2].cells != straight.levels[2].cells  # other cells lie in the boxes
    lines = outline(plan, 1, "plan")
    j = (lines[:, :, 1] - 0.2 * lines[:, :, 0]) / 10.0
    assert np.allclose(j, np.round(j), atol=1e-9)  # on lines of the grid


def test_what_the_check_finds(pile, channel):
    def found(folder, text):
        (folder / "ctrl.txt").write_text(text)
        return check_refinement(read_setup(folder))

    assert not found(pile, "A 10 6\nG 1 1\nG 15 0.1 0.3 0.1 0.2 0.1 0.3\n")
    assert "does not read" in found(pile, "A 10 6\nG 1 1\nG 10 0.1 0.3 0.1 0.2\n")[0][1]
    assert "does not read" in found(channel, "A 10 2\nG 1 1\nG 15 1 2 3 4 5 6\n")[0][1]
    assert found(pile, "A 10 6\nG 15 0.1 0.3 0.1 0.2 0.1 0.3\n")[0][0] == "G 1"
    assert "N 40" in found(pile, "A 10 6\nN 40 4\nG 1 1\nG 15 0.1 0.3 0.1 0.2 0.1 0.3\n")[0][1]
    assert "outside" in found(channel, "A 10 2\nG 1 1\nG 10 1200 1300 0 50\n")[0][1]
    assert "not after" in found(channel, "A 10 2\nG 1 1\nG 10 400 300 0 50\n")[0][1]
    assert "nothing" in found(channel, "A 10 2\nG 1 1\nG 10 0 30 0 50\n")[0][1]
    assert "G 11" in found(channel, "A 10 2\nG 1 1\nG 10 300 400 0 50\nG 11 200 500 0 60\n")[0][1]
    assert not found(channel, "A 10 2\nG 1 1\nG 20 0.1\n")
    (pile / "ctrl.txt").write_text("A 10 6\nG 1 1\nG 10 0.1 0.3 0.1 0.2\n")
    assert any(p.where == "G 10" for p in check_case(pile).problems)


def test_the_set_up_shows_the_levels(pile):
    setup = read_setup(pile)
    assert dict(setup.facts())["Refinement"] == "2 levels (G 1), finest 0.005 m, 1 box (G 15)"
    marks = [m for m in setup.marks() if m.group == "refinement"]
    assert [m.code for m in marks] == ["G 15", "G 1", "G 1"]
    setup.ctrl.set("G 1", [1])  # an edit: laid out again
    assert len(setup.refinement().levels) == 2


def test_adding_a_box(pile, channel):
    session = Session()
    session.open_case(pile)
    assert session.add_refinement_box() == 1
    box = session.input_file("ctrl.txt").values("G 15", 1)
    assert box == [0.2, 0.4, 0.08, 0.22, 0.0, 0.4]
    assert session.add_refinement_box(box, level=1) == 0
    assert session.input_file("ctrl.txt").values("G 16") == [1, *box]
    session.undo()
    assert "G 16" not in session.input_file("ctrl.txt")
    with pytest.raises(ValueError, match="6 values"):
        session.add_refinement_box([1, 2, 3, 4])
    (channel / "ctrl.txt").write_text("A 10 2\n")
    setup = read_setup(channel)
    assert default_box(setup, (101, 199, 12, 48)) == [100, 200, 10, 50]
    session = Session()
    session.open_case(channel)
    session.add_refinement_box()
    assert session.input_file("ctrl.txt").int("G 1", 0) == 1  # refined at once
    with pytest.raises(ValueError, match="only CFD"):
        session.add_refinement_box(level=1)
