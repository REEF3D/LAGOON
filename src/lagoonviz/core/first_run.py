# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A first run, from nothing to a figure: which cases suit it, and what is said on the way
(shown by :mod:`lagoonviz.gui.first_run`; no Qt).

The cases are scenarios (:mod:`lagoonviz.core.scenarios`) made small enough to be done in
less than a minute on one core of a laptop, and large enough to be worth looking at.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from lagoonviz.core.scenarios import Scenario, scenario


@dataclass(frozen=True)
class Choice:
    """A case to begin with: its scenario and values, and how its results are shown first."""

    key: str
    title: str
    scenario: str
    values: dict = field(default_factory=dict)
    #: what the water is coloured by, the vertical scale, the time shown first [s]
    colours: str = "eta"
    exaggeration: float = 1.0
    time: float = 0.0
    #: the side it is seen from as an elevation; "": in 3D
    side: str = ""
    #: what there is to see, in the 3D view and in the plots
    look: str = ""
    plots: str = ""

    def make(self) -> Scenario:
        return scenario(self.scenario, **self.values)


CHOICES = (
    Choice(
        "dam_break",
        "A dam break against a column",
        "dam_break",
        {
            "solver": "NHFLOW",
            "column": 0.3,
            "column_length": 0.4,
            "length": 1.6,
            "width": 0.8,
            "block": 0.16,
            "resolution": 12,
        },
        colours="velocity",
        time=0.8,
        look="A 30 cm high body of water is let go and runs into a column. Red is fast, blue is "
        "slow.",
        plots="How high the water stands at each wave gauge: the front arrives, hits the wall and "
        "comes back.",
    ),
    Choice(
        "wave_flume",
        "Waves in a flume",
        "wave_flume",
        {"solver": "FNPF"},
        exaggeration=5.0,
        time=20.0,
        side="front",
        look="Regular waves run from left to right and are taken in at the end. Heights are drawn "
        "five times too large.",
        plots="The water surface at each wave gauge: the waves arrive one gauge after the other.",
    ),
)

#: the steps, as the guide names them
STEPS = ("Choose", "Set-up", "Run", "Results", "Figure")


def choice(key: str) -> Choice:
    return next(c for c in CHOICES if c.key == key)


def folder_for(key: str, base: str | Path = "") -> Path:
    """A folder that is free: ``~/LAGOON/dam_break``, ``dam_break_2``, ..."""
    base = Path(base).expanduser() if base else Path.home() / "LAGOON"
    path, n = base / key, 2
    while path.exists():
        path, n = base / f"{key}_{n}", n + 1
    return path


def missing_text(missing: list[str]) -> str:
    """What to do about programs that are not found."""
    names = " and ".join(missing)
    are = "were" if len(missing) > 1 else "was"
    return (
        f"{names} {are} not found on this computer. LAGOON shows results without, but needs "
        f"{'them' if len(missing) > 1 else 'it'} to run a case: build "
        f"{'them' if len(missing) > 1 else 'it'} from github.com/REEF3D, then say where "
        f"{'they are' if len(missing) > 1 else 'it is'}."
    )


__all__ = ["CHOICES", "STEPS", "Choice", "choice", "folder_for", "missing_text"]
