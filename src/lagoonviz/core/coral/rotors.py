# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Where the rotors of CORAL's helicopters are and what their jets do, from a run's own
output: ``heli_rotor`` in coral.txt and the time series CORAL writes next to it.

CORAL computes the thrust, the velocity through the disc, the part of the jet that meets the
deck and how fast it runs off there (the channels ``<rotor>_vi``, ``_on_deck``,
``_outwash``), and the motion of the bodies. The views draw a turning rotor and the jet from
them (:mod:`lagoonviz.render.rotorwash`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lagoonviz.core.coral.statements import Item, number, parse
from lagoonviz.core.data.series import SeriesFile

log = logging.getLogger(__name__)


def _after(item: Item, key: str, count: int = 1, own=None):
    """The numbers behind a key of an item (``own``: where it has none)."""
    words = item.words
    if key not in words[1:]:
        return own
    i = words.index(key, 1)
    values = words[i + 1 : i + 1 + count]
    if len(values) < count or not all(number(w) for w in values):
        return own
    return float(values[0]) if count == 1 else np.array([float(w) for w in values])


def _word(item: Item, key: str) -> str | None:
    words = item.words
    return words[words.index(key, 1) + 1] if key in words[1:-1] else None


def rotations(roll, pitch, yaw) -> np.ndarray:
    """(n, 3, 3) CORAL's rotations of its angles in degrees: Rz(yaw) Ry(pitch) Rx(roll)."""
    (sr, sp, sy), (cr, cp, cy) = (
        [f(np.radians(np.atleast_1d(a))) for a in (roll, pitch, yaw)] for f in (np.sin, np.cos)
    )
    rows = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    return np.moveaxis(np.array([[np.broadcast_to(v, cy.shape) for v in r] for r in rows]), 2, 0)


@dataclass
class Deck:
    """The deck a rotor lands on, in the input's place: its middle, normal, direction
    along, and its length along and across [m]."""

    body: str
    middle: np.ndarray
    normal: np.ndarray
    along: np.ndarray
    size: tuple[float, float]


@dataclass
class RotorMotion:
    """A rotor at n times, in the fluid's frame: its hub, the shaft's direction (up), the
    way forward, the velocity through the disc and the jet at the deck."""

    time: np.ndarray
    hub: np.ndarray
    shaft: np.ndarray
    ahead: np.ndarray
    vi: np.ndarray
    outwash: np.ndarray
    on_deck: np.ndarray
    #: how the blades flap [rad]: all up (coning), and the disc they sweep tilted forward and
    #: to the left against the shaft; None: a rotor computed as a disc
    flap: np.ndarray | None = None
    #: the deck's middle, normal and direction along (None: no deck)
    middle: np.ndarray | None = None
    normal: np.ndarray | None = None
    along: np.ndarray | None = None


@dataclass
class HeliRotor:
    """One ``heli_rotor`` of a case with its time series."""

    name: str
    body: str
    hub: np.ndarray
    shaft: np.ndarray
    ahead: np.ndarray
    radius: float
    blades: int
    chord: float
    #: how fast it turns [rad/s]
    speed: float
    origin: np.ndarray
    cogs: dict[str, np.ndarray]
    file: SeriesFile
    deck: Deck | None = None
    #: the wind [m/s] at 10 m (x, y)
    wind: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def span(self) -> tuple[float, float] | None:
        """The times the run has written (None: none)."""
        time = self._series().time
        return (float(time[0]), float(time[-1])) if len(time) else None

    def _series(self):
        return self.file.read()

    def _pose(self, body: str, time: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The centre of gravity (n, 3) and rotation (n, 3, 3) of a body."""
        series = self._series()

        def of(what: str, turn: bool = False) -> np.ndarray:
            values = series.columns[f"{body}_{what}"]
            if turn:
                values = np.degrees(np.unwrap(np.radians(values)))
            return np.interp(time, series.time, values)

        at = np.stack([of(c) for c in "xyz"], axis=1) + self.origin
        return at, rotations(*(of(a, True) for a in ("roll", "pitch", "yaw")))

    def _channel(self, what: str, time: np.ndarray, own: float = 0.0) -> np.ndarray:
        series = self._series()
        values = series.columns.get(f"{self.name}_{what}")
        return np.full(len(time), own) if values is None else np.interp(time, series.time, values)

    def at(self, time) -> RotorMotion:
        """The rotor at one or more times [s]."""
        time = np.atleast_1d(np.asarray(time, float))
        cog, turn = self._pose(self.body, time)
        made = RotorMotion(
            time,
            cog + turn @ (self.hub - self.cogs[self.body]),
            turn @ self.shaft,
            turn @ self.ahead,
            self._channel("vi", time),
            self._channel("outwash", time),
            self._channel("on_deck", time) if self.deck else np.zeros(len(time)),
        )
        if f"{self.name}_coning" in self._series().columns:
            names = ("coning", "disc_fwd", "disc_left")
            made.flap = np.radians([self._channel(n, time) for n in names]).T
        if self.deck is not None:
            deck = self.deck
            if deck.body in self.cogs:
                cog, turn = self._pose(deck.body, time)
                made.middle = cog + turn @ (deck.middle - self.cogs[deck.body])
            else:  # on the ground
                turn = np.broadcast_to(np.eye(3), (len(time), 3, 3))
                made.middle = np.broadcast_to(deck.middle + self.origin, (len(time), 3))
            made.normal, made.along = turn @ deck.normal, turn @ deck.along
        return made


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _wind(items: list[Item]) -> np.ndarray:
    for item in items:
        if item.keyword == "wind" and item.name == "steady":
            speed = _after(item, "U", own=0.0)
            angle = np.radians(_after(item, "direction", own=0.0))
            return speed * np.array([np.cos(angle), np.sin(angle)])
    return np.zeros(2)


def heli_rotors(case_dir: str | Path) -> list[HeliRotor]:
    """The helicopter rotors of a case whose time series are there."""
    case_dir = Path(case_dir)
    try:
        text = (case_dir / "coral.txt").read_text(errors="replace")
    except OSError:
        return []
    if "heli_rotor" not in text:
        return []
    items = parse(text)
    cogs = {i.name: _after(i, "cog", 3) for i in items if i.keyword == "body"}
    cogs = {name: at for name, at in cogs.items() if at is not None}
    origin = np.zeros(3)
    name = "coral.dat"
    for item in items:
        if item.keyword == "fluid_coupling":
            origin = _after(item, "origin", 3, origin)
        elif item.keyword == "output":
            name = _word(item, "file") or name
    path = case_dir / "REEF3D_CORAL" / name
    if not path.is_file():
        return []
    file = SeriesFile("coral_motion", path, "CORAL", "CORAL")
    found = []
    for item in items:
        if item.keyword != "heli_rotor":
            continue
        body, hub, radius = _word(item, "body"), _after(item, "hub", 3), _after(item, "R")
        if body not in cogs or hub is None or radius is None:
            continue
        deck = None
        if "deck" in item.words[2:-4]:
            i = item.words.index("deck", 2)
            place = item.words[i + 2 : i + 5]
            size = _after(item, "size", 2)
            if all(number(w) for w in place) and size is not None:
                deck = Deck(
                    item.words[i + 1],
                    np.array([float(w) for w in place]),
                    _unit(_after(item, "normal", 3, (0.0, 0.0, 1.0))),
                    _unit(_after(item, "along", 3, (1.0, 0.0, 0.0))),
                    (float(size[0]), float(size[1])),
                )
        rotor = HeliRotor(
            item.name,
            body,
            hub,
            _unit(_after(item, "axis", 3, (0.0, 0.0, 1.0))),
            _unit(_after(item, "forward", 3, (1.0, 0.0, 0.0))),
            radius,
            int(_after(item, "blades", own=4.0)),
            _after(item, "chord", own=0.06 * radius),
            2 * np.pi * _after(item, "rpm", own=0.0) / 60.0,
            origin,
            cogs,
            file,
            deck,
            _wind(items),
        )
        try:
            rotor.at(0.0)
        except (KeyError, OSError, ValueError) as error:  # not in this output
            log.info("rotor %s is not drawn: no %s in %s", rotor.name, error, path.name)
            continue
        found.append(rotor)
    return found
