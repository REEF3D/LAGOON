# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Campaigns that look for a goal: the lowest crest that lets less than a tenth of the wave
through, the period at which a pontoon heaves most (no Qt).

A :class:`Goal` names a parameter with its range, a number taken from the runs and what is
wanted of it. The campaign starts with a few runs over the range; whenever they have
finished, :func:`advance` takes the number from them and :meth:`Goal.next` says which runs
to make next: near the limit where the number crosses it (between the closest runs on
either side, by interpolation, halving where that is slow), or around the largest or
smallest value found (a parabola through it and its neighbours). It ends when the answer is
known to the tolerance, when the range has none, or at the most runs allowed. It takes the
number to go one way over the range (a limit), or to have one peak (a largest value):
:meth:`Goal.verdict` says what it has found, with the runs it rests on.

The goal is kept in the campaign's folder (``goal.json``): the queue goes on with it when
LAGOON is opened again.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from lagoonviz.core.campaign_results import Number, Results
from lagoonviz.core.campaigns import CTRL, Campaign, case_scenario
from lagoonviz.core.data.controlfile import ControlFile
from lagoonviz.core.run_numbers import SCOUR

GOAL = "goal.json"
#: what can be wanted of the number
WANTED = {
    "at most": "is at most",
    "at least": "is at least",
    "equal": "is",
    "largest": "is largest",
    "smallest": "is smallest",
}
Point = tuple[float, float]  # the parameter's value, the number (nan: none)


@dataclass
class Goal:
    """What a campaign looks for."""

    #: the parameter: its key in the campaign, its words and unit
    parameter: str
    low: float
    high: float
    #: the column of the results that counts, its words and unit
    symbol: str
    wanted: str = "at most"
    target: float = 0.0
    #: of the values that will do: the "lowest" or the "highest"
    which: str = "lowest"
    #: how close the parameter's value has to be known
    tolerance: float = 0.01
    most: int = 12
    #: runs made at a time after the first ones
    batch: int = 1
    label: str = ""
    unit: str = ""
    words: str = ""
    number_unit: str = ""
    #: the numbers and the formula the column needs (campaign_results)
    numbers: list[Number] = field(default_factory=list)
    formula: str = ""
    #: "": looking; "found", "none", "stuck", "enough" (the most runs)
    ended: str = ""

    # --------------------------------------------------------------- kept
    def check(self) -> None:
        """ValueError when it cannot be looked for."""
        if self.wanted not in WANTED or self.which not in ("lowest", "highest"):
            raise ValueError("this is no goal")
        if not self.high > self.low:
            raise ValueError("the range: from a smaller to a larger value")
        if not 0 < self.tolerance < self.high - self.low:
            raise ValueError("the tolerance has to be above 0 and well within the range")
        if self.most < len(self.first()):
            raise ValueError(f"at least {len(self.first())} runs are needed")

    def save(self, folder: str | Path) -> None:
        path = Path(folder) / GOAL
        new = path.with_name(f".{GOAL}.new")
        new.write_text(json.dumps(asdict(self), indent=1, ensure_ascii=False), encoding="utf-8")
        new.replace(path)

    @classmethod
    def load(cls, folder: str | Path) -> Goal | None:
        """The goal of a campaign's folder; None when it has none (that reads)."""
        try:
            data = json.loads((Path(folder) / GOAL).read_text(encoding="utf-8"))
            data["numbers"] = [Number(**one) for one in data.get("numbers", [])]
            goal = cls(**data)
            goal.check()
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return None
        return goal

    def text(self) -> str:
        """The goal in a sentence."""
        name, words = self.label or self.parameter, self.words or self.symbol
        unit = f" {self.unit}" if self.unit else ""
        between = f"between {self.low:g} and {self.high:g}{unit}"
        if self.wanted in ("largest", "smallest"):
            return f"The {name} {between} at which {words} {WANTED[self.wanted]}"
        target = f"{self.target:g} {self.number_unit}".strip()
        return f"The {self.which} {name} {between} for which {words} {WANTED[self.wanted]} {target}"

    # --------------------------------------------------------------- the search
    @property
    def optimum(self) -> bool:
        return self.wanted in ("largest", "smallest")

    def _round(self, value: float) -> float:
        """To a tidy number, well within the tolerance."""
        step = 10.0 ** math.floor(math.log10(self.tolerance / 5.0))
        return min(max(float(f"{round(value / step) * step:.10g}"), self.low), self.high)

    def first(self) -> list[float]:
        """The runs to start with: over the whole range."""
        count = 5 if self.optimum else 3
        step = (self.high - self.low) / (count - 1)
        return list(dict.fromkeys(self._round(self.low + k * step) for k in range(count)))

    def _good(self, y: float) -> bool:
        """Whether a run's number will do; of a wanted value, whether it is above it."""
        return y <= self.target if self.wanted == "at most" else y >= self.target

    def bracket(self, points: list[Point]) -> tuple[Point | None, Point | None]:
        """(the run nearest to the limit that will not do, the one that will); None for
        the one there is not. Of the lowest (or highest) such pair."""
        known = sorted(p for p in points if math.isfinite(p[1]))
        if self.which == "highest":
            known.reverse()
        if not known:
            return None, None
        if self.wanted == "equal":  # the first pair with the value between them
            for a, b in zip(known, known[1:], strict=False):
                if self._good(a[1]) != self._good(b[1]):
                    return a, b
            return known[-1], None
        if self._good(known[0][1]):
            return None, known[0]
        for a, b in zip(known, known[1:], strict=False):
            if self._good(b[1]):
                return a, b
        return known[-1], None

    def next(self, points: list[Point]) -> list[float]:
        """The values to run next, given (value, number) of the runs so far in the order
        they were made; empty when it has ended (:attr:`ended` says how)."""
        self.ended = ""
        left = self.most - len(points)
        wish = self._next_peak(points) if self.optimum else self._next_limit(points)
        if self.ended:
            return []
        there = [x for x, _ in points]
        apart = 0.2 * self.tolerance
        new: list[float] = []
        for value in map(self._round, wish):
            if all(abs(value - x) > apart for x in [*there, *new]):
                new.append(value)
        if not new:  # (the run that is needed is there, and failed)
            self.ended = "stuck"
        elif left <= 0:
            self.ended = "enough"
            return []
        return new[: min(self.batch, left)]

    def _next_limit(self, points: list[Point]) -> list[float]:
        bad, good = self.bracket(points)
        if bad is None or good is None:
            self.ended = "found" if good is not None else "none"
            return []
        width = abs(good[0] - bad[0])
        if width <= self.tolerance * (1.0 + 1e-9):
            self.ended = "found"
            return []
        rise = good[1] - bad[1]
        share = (self.target - bad[1]) / rise if rise else 0.5
        # halving where the interpolation did not bring the two much closer
        earlier = self.bracket(points[:-1])
        if len(points) > 3 and None not in earlier:
            if width > 0.55 * abs(earlier[1][0] - earlier[0][0]):
                share = 0.5
        share = min(max(share, 0.1), 0.9)
        at = bad[0] + share * (good[0] - bad[0])
        far = bad[0] if share > 0.5 else good[0]
        near = good[0] if share > 0.5 else bad[0]
        return [at, 0.5 * (at + far), 0.5 * (at + near)]

    def _best(self, points: list[Point]) -> tuple[list[Point], int]:
        known = sorted(p for p in points if math.isfinite(p[1]))
        sign = 1.0 if self.wanted == "largest" else -1.0
        return known, max(range(len(known)), key=lambda k: sign * known[k][1]) if known else -1

    def _next_peak(self, points: list[Point]) -> list[float]:
        known, k = self._best(points)
        if len(known) < 3:
            self.ended = "stuck"
            return []
        x = known[k][0]
        before = known[k - 1][0] if k > 0 else None
        after = known[k + 1][0] if k + 1 < len(known) else None
        gaps = [abs(x - other) for other in (before, after) if other is not None]
        if max(gaps) <= self.tolerance * (1.0 + 1e-9):
            self.ended = "found"
            return []
        halves = sorted(
            ((abs(x - other), 0.5 * (x + other)) for other in (before, after) if other is not None),
            reverse=True,
        )
        wish = [middle for gap, middle in halves if gap > self.tolerance]
        if before is not None and after is not None:
            top = _vertex(known[k - 1], known[k], known[k + 1])
            if top is not None and abs(top - x) > 0.3 * self.tolerance:
                wish.insert(0, top)
        return wish

    # --------------------------------------------------------------- the answer
    def answer(self, points: list[Point]) -> Point | None:
        """The value found and its number; None as long as there is none."""
        if self.optimum:
            known, k = self._best(points)
            return known[k] if k >= 0 else None
        bad, good = self.bracket(points)
        if self.wanted == "equal":
            if bad is None or good is None:
                return None
            share = (self.target - bad[1]) / ((good[1] - bad[1]) or 1.0)
            return bad[0] + share * (good[0] - bad[0]), self.target
        return good

    def verdict(self, points: list[Point]) -> str:
        """What has been found so far, in words."""
        found = self.answer(points)
        unit = f" {self.unit}" if self.unit else ""
        name, words = self.label or self.parameter, self.words or self.symbol

        def said(point: Point) -> str:
            return f"{point[1]:.4g} {self.number_unit}".strip()

        runs = f"{len(points)} runs"
        if found is None:
            known = sorted(p for p in points if math.isfinite(p[1]))
            if self.ended == "none" and known:
                span = f"{said(known[0])} at {known[0][0]:g}{unit} to {said(known[-1])} at "
                return (
                    f"No {name} between {self.low:g} and {self.high:g}{unit} will do: {words} goes "
                    f"from {span}{known[-1][0]:g}{unit}"
                )
            if self.ended == "stuck":
                return f"Not found: the runs it needs failed ({runs})"
            return f"Looking, {runs} so far"
        at = f"{name} {found[0]:.5g}{unit}"
        if self.optimum:
            known, k = self._best(points)
            text = f"{words} is {self.wanted} at {at}: {said(found)}"
            if k in (0, len(known) - 1):
                text += ", at the end of the range: look further"
        elif self.wanted == "equal":
            text = f"{words} is {said(found)} at {at}"
        else:
            bad, _good = self.bracket(points)
            text = f"{at}: {words} is {said(found)}"
            text += (
                f" (at {bad[0]:g}{unit} it is {said(bad)})"
                if bad is not None
                else f", and the range has no {self.which.replace('est', 'er')} value"
            )
        state = {
            "": f"So far, {runs}: ",
            "found": "",
            "enough": f"After {runs}, the most allowed: ",
            "stuck": f"After {runs}, others failed: ",
            "none": "",
        }[self.ended]
        return (state + text)[0].upper() + (state + text)[1:]


def _vertex(a: Point, b: Point, c: Point) -> float | None:
    """x of the top of the parabola through three points; None when it has none between
    the outer two."""
    d1 = (b[1] - a[1]) / (b[0] - a[0])
    d2 = (c[1] - b[1]) / (c[0] - b[0])
    bend = (d2 - d1) / (c[0] - a[0])
    if bend == 0:
        return None
    x = 0.5 * (a[0] + b[0]) - d1 / (2.0 * bend)
    return x if a[0] < x < c[0] else None


# ======================================================================== the numbers
@dataclass(frozen=True)
class Candidate:
    """A number that a case's runs will have, to look for: its column and what it needs."""

    label: str
    symbol: str
    unit: str = ""
    numbers: tuple[Number, ...] = ()
    formula: str = ""


def candidates(case: str | Path) -> list[Candidate]:
    """What the runs of a case will say, from its input files: wave heights and levels at
    its gauges, reflection, transmission, forces, a body's motions, scour, run-up."""
    case = Path(case)
    ctrl = ControlFile.read(case / CTRL)
    try:
        scenario = case_scenario(case)
    except (OSError, ValueError):
        scenario = None
    waves = ctrl.int("B 90", 0) > 0 and (ctrl.value("B 93") or 0.0) > 0
    irregular = 30 < ctrl.int("B 92", 0) < 60
    out: list[Candidate] = []

    def number(label: str, source: str, column: str, statistic: str, unit: str) -> Number:
        one = Number(source, column, statistic)
        out.append(Candidate(label, one.symbol, unit, (one,)))
        return one

    gauges = len(ctrl.all("P 51"))
    before = front_gauges(case)
    if waves:
        heights = [
            Number("Wave gauges", f"P{k}", "hm0" if irregular else "height")
            for k in range(1, gauges + 1)
        ]
        if gauges > 1:
            behind = (scenario.result_gauges() if scenario is not None else ()) or (gauges,)
            last = heights[behind[-1] - 1]
            # over the wave that arrives, separated from the reflected one: the generation
            # zone does not swallow all that a structure sends back, and the incident wave
            # is then not the one of the input (a quarter less at a pontoon held still).
            # Without gauges for that the input's height: a scenario's H, or that in the file
            arrives = Number("reflection", " ".join(f"P{k}" for k in before or ()), "incident")
            if len(before or ()) >= 3:
                numbers, incident = (last, arrives), arrives.symbol
                words = "the one that arrives"
            else:
                numbers, words = (last,), "the one of the input"
                incident = "H" if scenario is not None else f"{ctrl.value('B 93'):g}"
            out.append(
                Candidate(
                    f"the wave height at gauge {behind[-1]} over {words}",
                    "Kt", "", numbers, f"{last.symbol} / {incident}",
                )
            )  # fmt: skip
        if gauges > 2 and before is not None and (scenario is not None or len(before) >= 3):
            number("the reflection coefficient", "reflection",
                   " ".join(f"P{k}" for k in before), "kr", "")  # fmt: skip
        out += [
            Candidate(f"the wave height at gauge {k}", one.symbol, "m", (one,))
            for k, one in enumerate(heights, 1)
        ]
    for k in range(1, len(ctrl.all("P 81")) + 1):
        for column in ("Fx", "Fz"):
            number(f"the largest force {column}" + (f" of box {k}" if k > 1 else ""),
                   f"Force box {k}", column, "absmax", "N")  # fmt: skip
    if ctrl.int("X 10", 0) > 0:
        free = ctrl.values("X 11") or [1.0] * 6
        for index, column, name in ((0, "XG", "surge"), (2, "ZG", "heave"), (4, "Theta", "pitch")):
            if index < len(free) and free[index] == 1:
                unit = "°" if name == "pitch" else "m"
                if waves:
                    number(f"the amplitude in {name}", "Body 0 motion", column, "amplitude", unit)
                else:
                    number(f"the natural period in {name}", "Body 0 motion", column,
                           "decay_period", "s")  # fmt: skip
                    number(f"the damping ratio in {name}", "Body 0 motion", column,
                           "decay_damping", "")  # fmt: skip
        for name, text in (scenario.result_formulas() if scenario is not None else {}).items():
            needs = tuple(
                n for c in out for n in c.numbers if re.search(rf"\b{re.escape(n.symbol)}\b", text)
            )
            if needs:
                out.append(Candidate(f"the response {name}", name, "", needs[:1], text))
    if ctrl.int("S 10", 0) > 0:
        scour = Number(*SCOUR, "min")
        out.append(Candidate("the depth of the scour", "scour_depth", "m", (scour,), "-scour"))
    if ctrl.all("P 134"):
        number("the highest run-up", "Maximum run-up gauges", "P1", "max", "m")
    if not waves:
        # (CFD's gauges count from z = 0, the others' from the still water)
        above = "z = 0" if ctrl.int("A 10", 6) == 6 else f"z = {ctrl.value('F 60', 0.0):g} m"
        for k in range(1, gauges + 1):
            number(
                f"the mean water level at gauge {k} above {above}",
                "Wave gauges",
                f"P{k}",
                "mean",
                "m",
            )
        for k in range(1, gauges + 1):
            number(
                f"the highest water at gauge {k} above {above}", "Wave gauges", f"P{k}", "max", "m"
            )
    return out


def front_gauges(case: str | Path) -> tuple[int, ...]:
    """The gauges on the sea side of what stands in the water: those of the case's scenario,
    else from its files: in front of a body's boxes (X 110) or centre (X 23), or of solid
    boxes (S 10). None without such a thing."""
    try:
        scenario = case_scenario(Path(case))
    except (OSError, ValueError):
        scenario = None
    if scenario is not None:
        return tuple(scenario.reflection_gauges() or ())
    ctrl = ControlFile.read(Path(case) / CTRL)
    starts = [float(v[0]) for code in ("X 110", "S 10") for v in ctrl.all(code) if v]
    if not starts and ctrl.int("X 10", 0) > 0 and ctrl.values("X 23"):
        starts = [ctrl.values("X 23")[0]]
    if not starts:
        return ()
    return tuple(k for k, v in enumerate(ctrl.all("P 51"), 1) if float(v[0]) < min(starts))


def formula_in(parameters, candidate: Candidate) -> str:
    """A candidate's formula in a campaign where these vary: a wave height that does is
    that of each run."""
    formula = candidate.formula
    for one in parameters:
        if one.key == f"{CTRL}:B 93:1":
            formula = formula.replace(f"/ {float(one.value):g}", f"/ {one.symbol}")
    return formula


def goal_for(case: str | Path, parameter, candidate: Candidate, **values) -> Goal:
    """A goal for a :class:`~lagoonviz.core.campaigns.Parameter` and a candidate."""
    formula = formula_in([parameter], candidate)
    goal = Goal(
        parameter.key,
        symbol=candidate.symbol,
        label=parameter.label[:1].lower() + parameter.label[1:],
        unit=parameter.unit,
        words=candidate.label,
        number_unit=candidate.unit,
        numbers=list(candidate.numbers),
        formula=formula,
        **values,
    )
    goal.check()
    if parameter.kind != "float":
        raise ValueError(f"{parameter.label}: a goal needs a parameter that varies continuously")
    return goal


# ======================================================================== in a campaign
def start(campaign: Campaign, goal: Goal) -> None:
    """The campaign's table with the goal's first runs; :func:`write` puts the goal into
    its folder once it is made."""
    at = next((k for k, c in enumerate(campaign.columns) if c.key == goal.parameter), None)
    if at is None:
        campaign.add_column(goal.parameter)
        at = len(campaign.columns) - 1
    row = campaign.rows[0] if campaign.rows else [c.value for c in campaign.columns]
    campaign.rows = [row[:at] + [f"{x:.10g}"] + row[at + 1 :] for x in goal.first()]


def write(folder: str | Path, goal: Goal) -> None:
    """The goal into a campaign's folder, and the columns it needs into its results."""
    results = Results(folder)
    results.numbers = list(dict.fromkeys([*results.numbers, *goal.numbers]))
    if goal.formula:
        results.formulas[goal.symbol] = goal.formula
    results.plot = {"x": "", "y": goal.symbol, "by": ""}
    results.keep()
    goal.save(folder)


def points_of(folder: str | Path, goal: Goal, results: Results | None = None) -> list[Point]:
    """(value, number) of the campaign's runs in their order; nan without a number.
    ``results``: those that are worked out already."""
    if results is None:
        results = Results(folder)
        results.compute()
    columns = results.columns()
    keys = [one["key"] for one in results.parameters]
    if goal.parameter not in keys:
        raise ValueError("the campaign does not vary the goal's parameter")
    xs = columns[keys.index(goal.parameter)].values
    ys = next((c.values for c in columns if c.symbol == goal.symbol), None)
    if ys is None:
        raise ValueError(f"the results have no column {goal.symbol}")
    return [(float(x), float(y)) for x, y in zip(xs, ys, strict=True)]


def answer_run(folder: str | Path) -> Path | None:
    """The run that is the answer of a campaign with a limit or a peak to find; None
    without."""
    goal = Goal.load(folder)
    if goal is None or goal.wanted == "equal":
        return None
    results = Results(folder)
    results.compute()
    points = points_of(folder, goal, results)
    found = goal.answer(points)
    return results.runs[points.index(found)] if found in points else None


def advance(folder: str | Path) -> list[Path]:
    """The next runs of a campaign that looks for a goal, made in its folder, when the
    ones there are have ended; empty when it has ended (said in its goal.json)."""
    goal = Goal.load(folder)
    if goal is None or goal.ended:
        return []
    points = points_of(folder, goal)
    values = goal.next(points)
    if not values:
        goal.save(folder)
        return []
    campaign = Campaign.open(folder)
    at = next(k for k, c in enumerate(campaign.columns) if c.key == goal.parameter)
    row = list(campaign.rows[0])
    for value in values:
        campaign.add_row(row[:at] + [f"{value:.10g}"] + row[at + 1 :])
    return campaign.create()


def progress_text(folder: str | Path, results: Results | None = None) -> str:
    """The goal of a campaign and what it has found, in words; "" without a goal."""
    goal = Goal.load(folder)
    if goal is None:
        return ""
    try:
        return f"{goal.text()}. {goal.verdict(points_of(folder, goal, results))}."
    except (OSError, ValueError) as error:
        return f"{goal.text()}. {error}"


__all__ = [
    "Candidate",
    "Goal",
    "WANTED",
    "advance",
    "candidates",
    "goal_for",
    "points_of",
    "progress_text",
    "start",
    "write",
]
