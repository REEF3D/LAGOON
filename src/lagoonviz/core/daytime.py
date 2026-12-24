# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The time of day: where the sun is at an hour of a day at a latitude, so the light of the
Sea and Harbour looks follows a clock, from dawn to night.

Hours are **solar time**: at 12 the sun stands highest, in the south (north of the tropics).
The clock on the wall is up to some hours off, by the place in its time zone, by summer time
and by the season; it says nothing of these. NumPy-free, no view: the session keeps a
:class:`Clock` and asks it for the sun at a time of the run.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

#: where a case without a georeference is taken to lie [degrees north]
LATITUDE = 60.0
#: days before each month
_BEFORE = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)
_LONG = (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def declination(month: int, day: int) -> float:
    """The latitude [degrees] over which the sun stands on a day (Spencer's series)."""
    g = 2 * math.pi * (_BEFORE[month - 1] + min(day, _LONG[month - 1]) - 1) / 365.0
    return math.degrees(
        0.006918
        - 0.399912 * math.cos(g)
        + 0.070257 * math.sin(g)
        - 0.006758 * math.cos(2 * g)
        + 0.000907 * math.sin(2 * g)
        - 0.002697 * math.cos(3 * g)
        + 0.00148 * math.sin(3 * g)
    )


def sun_at(hour: float, month: int, day: int, latitude: float) -> tuple[float, float]:
    """(bearing, height) of the sun in degrees: clockwise from north, over the horizon."""
    lat, dec = math.radians(latitude), math.radians(declination(month, day))
    turned = math.radians(15.0 * (hour - 12.0))
    up = math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * math.cos(turned)
    east = -math.cos(dec) * math.sin(turned)
    north = math.cos(lat) * math.sin(dec) - math.sin(lat) * math.cos(dec) * math.cos(turned)
    height = math.degrees(math.asin(min(max(up, -1.0), 1.0)))
    return math.degrees(math.atan2(east, north)) % 360.0, height


def rises(month: int, day: int, latitude: float) -> tuple[float, float] | None:
    """(rise, set) of the sun in hours; None where it does not on that day."""
    lat, dec = math.radians(latitude), math.radians(declination(month, day))
    c = (math.sin(math.radians(-0.83)) - math.sin(lat) * math.sin(dec)) / max(
        math.cos(lat) * math.cos(dec), 1e-9
    )
    if abs(c) >= 1.0:
        return None
    half = math.degrees(math.acos(c)) / 15.0
    return 12.0 - half, 12.0 + half


@dataclass(frozen=True)
class Clock:
    """An hour of a day, and how it goes on with the run: ``until`` another hour at the end
    of the run (past 24: the next day), or as fast as the run's own seconds (``real``)."""

    hour: float = 12.0
    month: int = 6
    day: int = 21
    latitude: float | None = None  # None: the case's, by its georeference
    until: float | None = None
    real: bool = False

    def __post_init__(self) -> None:
        if not (1 <= self.month <= 12 and 1 <= self.day <= _LONG[self.month - 1]):
            raise ValueError(f"no such day: {self.day}.{self.month}.")
        if self.latitude is not None and not -90.0 <= self.latitude <= 90.0:
            raise ValueError(f"latitude {self.latitude:g}: between -90 and 90 degrees")
        if not all(math.isfinite(v) for v in (self.hour, self.until or 0.0)):
            raise ValueError("the hour is no number")

    @property
    def moves(self) -> bool:
        return self.real or self.until is not None

    def hour_at(self, time: float, start: float, end: float) -> float:
        """The hour at a ``time`` of a run from ``start`` to ``end`` [s]."""
        if self.real:
            return self.hour + (time - start) / 3600.0
        if self.until is None or not end > start:
            return self.hour
        share = min(max((time - start) / (end - start), 0.0), 1.0)
        return self.hour + share * (self.until - self.hour)

    def sun(
        self, time: float, start: float, end: float, north: float, latitude: float | None
    ) -> tuple[float, float]:
        """(azimuth, elevation) of the sun in degrees in the model at a ``time``: from +x
        towards +y; ``north`` is where north is there; ``latitude``: the case's."""
        lat = self.latitude if self.latitude is not None else latitude
        hour = self.hour_at(time, start, end)
        bearing, height = sun_at(hour, self.month, self.day, LATITUDE if lat is None else lat)
        return (north - bearing) % 360.0, height

    def to_dict(self) -> dict:
        return asdict(self)


def clock_from(given) -> Clock | None:
    """A clock as a session file has it; None for none or another version's."""
    if not isinstance(given, dict):
        return None
    try:
        known = {k: v for k, v in given.items() if k in Clock.__dataclass_fields__}
        return Clock(**known)
    except (TypeError, ValueError):
        return None


def spoken(hour: float) -> str:
    """An hour as 17:30."""
    minutes = round((hour % 24.0) * 60.0) % 1440
    return f"{minutes // 60:02d}:{minutes % 60:02d}"
