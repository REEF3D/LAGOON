# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Campaigns that look for a goal (core.goal): the search on known curves, the numbers a
case offers, and a queue that adds the runs it needs by itself."""

import math
import sys

import numpy as np
import pytest
from test_runs import _program, _queue, _until, programs  # noqa: F401

from lagoonviz.core.campaign_results import Results
from lagoonviz.core.campaigns import Campaign, campaign_runs, find_parameter
from lagoonviz.core.goal import Goal, candidates, goal_for, points_of, progress_text, start, write
from lagoonviz.core.scenarios import SCENARIOS, WaveFlume, WavesOnBreakwater


def _run(goal, curve):
    goal.check()
    points = [(x, curve(x)) for x in goal.first()]
    while new := goal.next(points):
        points += [(x, curve(x)) for x in new]
    return points


def _transmission(crest):
    return 0.6 * math.exp(-9.0 * (crest + 0.05))


LIMIT = math.log(6.0) / 9.0 - 0.05  # where it is 0.1


@pytest.mark.parametrize("batch", [1, 2, 3])
def test_the_lowest_that_will_do(batch):
    goal = Goal("p", -0.05, 0.4, "Kt", "at most", 0.1, tolerance=0.005, batch=batch, most=30)
    points = _run(goal, _transmission)
    assert goal.ended == "found" and len(points) <= (8 if batch == 1 else 16)
    crest, value = goal.answer(points)
    assert LIMIT <= crest <= LIMIT + 0.006 and value <= 0.1
    assert goal.verdict(points).startswith("P 0.15")


def test_the_highest_that_will_do_and_a_value():
    goal = Goal("p", 0, 10, "y", "at least", 5.0, "highest", tolerance=0.02, most=20)
    points = _run(goal, lambda x: 10 - x**2 / 10)
    assert goal.answer(points)[0] == pytest.approx(math.sqrt(50), abs=0.02)
    assert goal.answer(points)[1] >= 5.0
    goal = Goal("p", 0, 10, "y", "equal", 5.0, tolerance=0.02, most=20)
    points = _run(goal, lambda x: x**2 / 7)
    assert goal.answer(points)[0] == pytest.approx(math.sqrt(35), abs=0.01)


def test_the_ends_of_the_range():
    goal = Goal("p", 0.2, 0.4, "Kt", "at most", 0.1, tolerance=0.005)
    points = _run(goal, _transmission)
    assert goal.ended == "found" and len(points) == 3 and goal.answer(points)[0] == 0.2
    assert "no lower value" in goal.verdict(points)
    goal = Goal("p", -0.05, 0.1, "Kt", "at most", 0.1, tolerance=0.005)
    points = _run(goal, _transmission)
    assert goal.ended == "none" and goal.answer(points) is None
    assert goal.verdict(points).startswith("No p between")


def test_a_peak():
    def heave(period):
        ratio = period / 1.3
        return 1 / math.hypot(1 - ratio**2, 0.3 * ratio)

    exact = min(np.linspace(0.5, 3, 25001), key=lambda t: -heave(t))
    goal = Goal("p", 0.5, 3.0, "h", "largest", tolerance=0.05, most=20)
    points = _run(goal, heave)
    assert goal.ended == "found" and goal.answer(points)[0] == pytest.approx(exact, abs=0.05)
    goal = Goal("p", 1.5, 3.0, "h", "largest", tolerance=0.05, most=20)
    assert "end of the range" in goal.verdict(_run(goal, heave))


def test_runs_that_fail_and_too_few_runs():
    goal = Goal("p", 0, 10, "y", "at most", 5.0, "highest", tolerance=0.1, most=5)
    points = _run(goal, lambda x: x**4 / 700)
    assert goal.ended == "enough" and "the most allowed" in goal.verdict(points)
    goal = Goal("p", 0, 10, "y", "at most", 4.0, "highest", tolerance=0.1, most=30)
    points = _run(goal, lambda x: x if x in (0, 5, 10) else math.nan)
    assert goal.ended == "stuck" and len(points) < 10
    with pytest.raises(ValueError, match="tolerance"):
        Goal("p", 0, 1, "y", tolerance=2).check()


def test_every_scenario_offers_numbers(tmp_path):
    for name, kind in SCENARIOS.items():
        for solver in kind.solvers:
            folder = kind(solver=solver).write(tmp_path / f"{name}_{solver}")
            offered = candidates(folder)
            assert offered or name == "open_channel", (name, solver)  # (it has no gauges)
            symbols = [c.symbol for c in offered]
            assert len(set(symbols)) == len(symbols), symbols


# ======================================================================== with a queue
#: a REEF3D that writes two gauges; behind the crest the waves are as _transmission says
#: three quarters of the wave of the input arrive and 0.4 of them go back: what passes counts
#: over the wave that arrives
GAUGES = f"""
exec {sys.executable} - <<'PY'
import math, os, re
text = open("ctrl.txt").read()
crest = float(re.search(r"^B 210 \\S+ \\S+ \\S+ \\S+ \\S+ (\\S+)", text, re.M)[1]) - 0.5
height, period = map(float, re.search(r"^B 93 (\\S+) (\\S+)", text, re.M).groups())
depth = float(re.search(r"^F 60 (\\S+)", text, re.M)[1])
at = [float(x) for x in re.findall(r"^P 51 (\\S+)", text, re.M)]
kt = 0.6 * math.exp(-9.0 * (crest + 0.05))
w = 2 * math.pi / period
k = w * w / 9.81
for _ in range(200): k = 0.5 * k + 0.5 * w * w / 9.81 / math.tanh(k * depth)
a = 0.5 * 0.75 * height
def level(n, t):
    x = at[n]
    if n >= 3: return kt * a * math.cos(w * t - k * x)
    return a * math.cos(w * t - k * x) + 0.4 * a * math.cos(w * t + k * x)
os.makedirs("REEF3D_NHFLOW_WSF", exist_ok=True)
with open("REEF3D_NHFLOW_WSF/REEF3D-NHFLOW-WSF-HG.dat", "w") as f:
    f.write(f"number of gauges:  {{len(at)}}\\n\\nx_coord     y_coord\\n")
    for n, x in enumerate(at, 1): f.write(f"{{n}}\\t {{x}}\\t 0.05\\n")
    f.write("\\n\\n\\ntime\\t" + "\\t".join(f"P{{n}}" for n in range(1, len(at) + 1)) + "\\n")
    for m in range(1600):
        t = 0.025 * m
        row = [t, *(level(n, t) for n in range(len(at)))]
        f.write("\\t".join(f"{{v:.6g}}" for v in row) + "\\n")
PY
"""


@pytest.mark.skipif(sys.platform.startswith("win"), reason="shell scripts")
def test_a_queue_finds_the_crest(tmp_path, programs):  # noqa: F811
    _program(programs.reef3d, GAUGES)
    case = WavesOnBreakwater().write(tmp_path / "mound")
    kt = next(c for c in candidates(case) if c.symbol == "Kt")
    parameter = find_parameter(case, "Crest above the water")
    goal = goal_for(case, parameter, kt, low=-0.05, high=0.3, wanted="at most", target=0.1,
                    tolerance=0.01)  # fmt: skip
    assert goal.text() == (
        "The lowest crest above the water between -0.05 and 0.3 m for which the wave height at "
        "gauge 5 over the one that arrives is at most 0.1"
    )
    campaign = Campaign(case, "crest")
    start(campaign, goal)
    runs = campaign.create()
    assert len(runs) == 3
    write(campaign.folder, goal)
    assert Goal.load(campaign.folder) == goal
    queue = _queue(tmp_path, programs, cores=4)
    queue.add_many(runs, campaign.folder)
    folder = str(campaign.folder.resolve())
    assert _until(queue, lambda: queue.goals.get(folder) == 0, timeout=60)
    assert all(j.state == "done" for j in queue.jobs) and 4 < len(queue.jobs) < 9
    assert campaign_runs(folder) == [j.folder for j in queue.jobs]
    ended = Goal.load(folder)
    assert ended.ended == "found"
    crest, value = ended.answer(points_of(folder, ended))
    assert LIMIT - 0.001 <= crest <= LIMIT + 0.012 and value <= 0.1
    assert "Crest above the water 0.1" in progress_text(folder)
    before = len(queue.jobs)
    queue.step()  # it stays ended
    assert len(queue.jobs) == before


def test_a_goal_needs_a_parameter_that_varies(tmp_path):
    case = WaveFlume().write(tmp_path / "flume")
    with pytest.raises(ValueError, match="varies continuously"):
        goal_for(case, find_parameter(case, "Solver"), candidates(case)[0], low=0, high=1)


def test_a_wave_height_that_varies_is_the_incident_one(tmp_path):
    """A case without a scenario has the height of its file in the formula; that is wrong for
    the runs as soon as the height varies."""
    (tmp_path / "control.txt").write_text("B 1 0.1\nB 2 100 1 10\nB 10 0 10 0 0.1 0 1\nM 10 1\n")
    (tmp_path / "ctrl.txt").write_text(
        "A 10 3\nB 90 1\nB 92 2\nB 93 0.4 4.0\nF 60 1.0\nM 10 1\nP 51 3 0.05\nP 51 8 0.05\n"
    )
    kt = next(c for c in candidates(tmp_path) if c.symbol == "Kt")
    assert kt.formula == "H_P2 / 0.4"
    period = goal_for(tmp_path, find_parameter(tmp_path, "B 93:2"), kt, low=1.0, high=3.0)
    assert period.formula == kt.formula
    height = goal_for(tmp_path, find_parameter(tmp_path, "B 93:1"), kt, low=0.05, high=0.2)
    assert height.formula == "H_P2 / H"


def test_what_passes_counts_over_the_wave_that_arrives(tmp_path):
    """With three gauges in front of a body the incident wave is separated there."""
    (tmp_path / "control.txt").write_text("B 1 0.1\nB 2 100 1 10\nB 10 0 10 0 0.1 0 1\nM 10 1\n")
    text = (
        "A 10 3\nB 90 1\nB 92 2\nB 93 0.4 4.0\nF 60 1.0\nM 10 1\nX 10 1\nX 110 5 6 0 0.1 0.5 1.5\n"
    )
    gauges = "".join(f"P 51 {x} 0.05\n" for x in (2, 2.5, 3.1, 8))
    (tmp_path / "ctrl.txt").write_text(text + gauges)
    kt = next(c for c in candidates(tmp_path) if c.symbol == "Kt")
    assert kt.numbers[1].column == "P1 P2 P3" and kt.formula == "H_P4 / Hi_P1P2P3"


def test_a_program_that_uses_lagoon_knows_more_of_the_runs(tmp_path):
    """Columns and values for formulas from outside (Results.more_parameters, more_values)."""
    campaign = Campaign(WaveFlume().write(tmp_path / "flume"), "heights")
    campaign.add_column("Wave height")
    campaign.combine({"H": "0.04, 0.06"})
    campaign.create()

    class More(Results):
        def more_parameters(self):
            return [("Hs", "Wave height outside", "m", [1.0, 2.0])]

        def more_values(self):
            return [{"lower": 4.0}, {"lower": 5.0}]

    results = More(campaign.folder)
    results.add_formula("out", "Hs * lower")
    assert [c.symbol for c in results.columns()] == ["H", "Hs", "out"]
    assert results.columns()[-1].values == [4.0, 10.0]


def test_a_goal_is_followed_by_one_window_only(tmp_path, programs, monkeypatch):  # noqa: F811
    """One that still has the queue as it was before the other's step makes no runs."""
    campaign = Campaign(WavesOnBreakwater().write(tmp_path / "mound"), "low")
    crest = find_parameter(campaign.case, "Crest above the water")
    kt = next(c for c in candidates(campaign.case) if c.symbol == "Kt")
    goal = goal_for(campaign.case, crest, kt, low=0.0, high=0.3, target=0.5)
    start(campaign, goal)
    first = _queue(tmp_path, programs)
    jobs = first.add_many(campaign.create(), campaign.folder)
    write(campaign.folder, goal)
    for job in jobs:
        job.state = "done"
    first.save()
    second = _queue(tmp_path, programs)
    with second._locked(write=False):
        pass
    made = []

    def one_more(folder):
        row = [f"{0.1 + 0.01 * len(made):g}"]
        more = Campaign.open(folder)
        more.add_row(row)
        made.append(row)
        return more.create()

    monkeypatch.setattr("lagoonviz.core.goal.advance", one_more)
    first._follow_goals()
    assert all(j.state == "done" for j in second.jobs)  # not read again yet
    second._follow_goals()
    assert len(made) == 1 and len(campaign_runs(campaign.folder)) == 4


def test_a_goal_that_does_not_read_is_none(tmp_path):
    for text in ("", "{", "[]", '{"numbers": 3}'):
        (tmp_path / "goal.json").write_text(text)
        assert Goal.load(tmp_path) is None
        assert progress_text(tmp_path) == ""
