# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Grid studies: a case's grid made finer or coarser, and what the grids say."""

import math

import numpy as np
import pytest

from lagoonviz.core.campaign_results import Results
from lagoonviz.core.campaigns import GRID, Campaign, find_parameter
from lagoonviz.core.data.controlfile import CONTROL, CTRL, ControlFile
from lagoonviz.core.data.setup import read_setup
from lagoonviz.core.grid_study import cell_size, cell_sizes, convergence, grid_of
from lagoonviz.core.scenarios import SCENARIOS


def test_the_published_examples_come_out():
    """Celik et al. (2008), J. Fluids Eng. 130, 078001, Table 1."""
    found = convergence([1.0, 1.5, 1.5 * 1.333], [6.063, 5.972, 5.863])
    assert found.kind == "converges"
    assert found.order == pytest.approx(1.53, abs=0.01)
    assert found.limit == pytest.approx(6.1685, abs=0.001)
    assert found.percent == pytest.approx(2.2, abs=0.05)


def test_exact_series_and_the_ones_that_do_not_converge():
    h = np.array([0.01, 0.02, 0.03, 0.05])
    found = convergence(h, 2.0 + 30.0 * h**2)
    assert found.order == pytest.approx(2.0, abs=1e-3) and found.limit == pytest.approx(2.0)
    assert found.uncertainty == pytest.approx(1.25 * 30.0 * 0.01**2, rel=1e-3)
    assert found.curve()[1][0] == pytest.approx(2.0)
    wild = convergence([1, 2, 3], [1.0, 1.2, 0.9])
    assert wild.kind == "none" and wild.uncertainty == pytest.approx(0.9)
    assert "do not converge" in wild.text() and wild.curve() == ([], [])
    grows = convergence([1, 2, 4], [1.5, 1.1, 1.0])  # differs more the finer the grid
    assert grows.kind == "none"
    fast = convergence([1, 2, 4], [1.0, 1.0001, 1.05])
    assert fast.kind == "fast" and fast.used == 2.0
    assert convergence([1, 2, 4], [3.0, 3.0, 3.0]).uncertainty == 0.0
    with pytest.raises(ValueError, match="three grids"):
        convergence([1, 2], [1, 2])
    with pytest.raises(ValueError, match="too alike"):
        convergence([1, 1.05, 1.1], [1, 2, 3])


@pytest.mark.parametrize("solver", ["CFD", "NHFLOW", "FNPF"])
def test_a_2d_case_on_three_grids(tmp_path, solver):
    case = SCENARIOS["wave_flume"](solver=solver, period=1.5).write(tmp_path / "case")
    campaign = Campaign(case)
    assert campaign.grid_study(3, 1.5, 1) == 3
    before, own = read_setup(case), cell_size(ControlFile.read(case / CONTROL))
    sizes = [float(row[0]) for row in campaign.rows]
    assert sizes == sorted(sizes, reverse=True) and sizes[1] == pytest.approx(own)
    for index, folder in enumerate(campaign.create()):
        now = read_setup(folder)
        assert now.cells[1] == 1  # still 2D
        assert cell_size(now.control) == pytest.approx(sizes[index], rel=1e-5)
        assert now.domain[:2] == pytest.approx(before.domain[:2])
        ratio = own / sizes[index]
        assert now.cells[2] == pytest.approx(before.cells[2] * ratio, abs=0.51)
        # cubes stay cubes across, the gauges in the middle of the only cell
        width = now.domain[3] - now.domain[2]
        assert width == pytest.approx((before.domain[3] - before.domain[2]) / ratio, rel=1e-3)
        for _x, y in now.ctrl.all("P 51"):
            assert y == pytest.approx(0.5 * width, rel=2e-2)


def test_a_3d_case_and_the_grid_beside_another_parameter(tmp_path):
    case = SCENARIOS["waves_on_pile"](solver="NHFLOW").write(tmp_path / "case")
    campaign = Campaign(case)
    campaign.add_column("Wave height")
    campaign.combine({"Wave height": "0.06, 0.08"})
    assert campaign.grid_study(3, 1.4) == 6
    first = campaign.files(0)
    (xs, xe, ys, ye, *_), cells = grid_of(first[CONTROL])
    assert (xe - xs) / cells[0] == pytest.approx((ye - ys) / cells[1], rel=0.05)
    pile = ControlFile.read(case / CTRL).values("A 584")
    assert first[CTRL].values("A 584")[:2] == pytest.approx(pile[:2], rel=1e-3)
    assert campaign.check(0).cells < campaign.check(2).cells
    assert campaign.check(0).work < campaign.check(2).work
    assert not campaign.problems()


def test_only_grids_that_can(tmp_path):
    case = SCENARIOS["wave_flume"](solver="NHFLOW").write(tmp_path / "case")
    assert find_parameter(case, "dx").key == GRID == find_parameter(case, "Cell size").key
    control = ControlFile.read(case / CONTROL)
    control.set("B 101", [11])
    control.write()
    campaign = Campaign(case)
    campaign.grid_study()
    with pytest.raises(ValueError, match="B 101"):
        campaign.files(0)
    control.add("B 10", [0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="one box"):
        cell_sizes(control)


def test_the_results_say_the_order(tmp_path):
    case = SCENARIOS["wave_flume"](solver="NHFLOW").write(tmp_path / "case")
    campaign = Campaign(case)
    campaign.add_column("Wave height")
    campaign.combine({"Wave height": "0.1, 0.2"})
    campaign.grid_study()
    folders = campaign.create()
    results = Results(campaign.folder)
    columns = results.columns()
    height, dx = columns[0], columns[1]
    assert results.grid_symbol(columns) == "dx" and len(folders) == 6
    results.formulas["y"] = "H * (1 - 4 * dx ** 2)"
    fits = results.grid_convergence("y")
    assert [k for k, _ in fits] == [{"H": 0.1}, {"H": 0.2}]
    for given, fit in fits:
        assert fit.order == pytest.approx(2.0, abs=0.01)
        assert fit.limit == pytest.approx(given["H"], rel=1e-4)
    groups = results.groups("dx", "y", "H")
    assert [g.fit.kind for g in groups] == ["converges"] * 2
    assert results.groups("H", "y", "dx")[0].fit is None
    assert math.isfinite(height.values[0]) and dx.unit == "m"
