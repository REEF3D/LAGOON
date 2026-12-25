# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The motion of floating bodies (no Qt): their names, and what a decay test says."""

from __future__ import annotations

import math

import numpy as np

#: REEF3D's columns of a body's motion file, in words
MOTIONS = {
    "xg": "surge",
    "yg": "sway",
    "zg": "heave",
    "phi": "roll",
    "theta": "pitch",
    "psi": "yaw",
}


def motion_name(column: str) -> str:
    """ "ZG" -> "heave"; "" for another column."""
    return MOTIONS.get(column.strip().lower(), "")


def swings(time: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(times, values) of the turning points of a decaying motion, the start first, as
    long as a swing is above a tenth of the first one. A turning point counts once the
    motion has come back from it by a twentieth of the first swing: the place of rest is
    not needed, and small waves on the motion do not count."""
    time, values = np.asarray(time, float), np.asarray(values, float)
    if time.size < 8 or np.ptp(values) <= 0:
        raise ValueError("no motion")
    least = 0.05 * float(np.ptp(values))
    keep: list[int] = []
    way = 0  # up 1, down -1, not known yet 0
    high = low = 0
    for k in range(1, time.size):
        high = k if values[k] > values[high] else high
        low = k if values[k] < values[low] else low
        if way >= 0 and values[high] - values[k] > least:  # it has turned down
            keep.append(high)
            way, low = -1, k
        elif way <= 0 and values[k] - values[low] > least:
            keep.append(low)
            way, high = 1, k
    size = np.abs(np.diff(values[keep]))
    small = np.flatnonzero(size < 0.1 * size[0]) if size.size else []
    if len(small):
        keep = keep[: int(small[0]) + 1]
    return time[keep], values[keep]


def decay(time: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    """(natural period [s], damping ratio ζ) of a motion let go: from the swings between
    its turning points (so that the place of rest does not matter). ValueError when it
    does not swing at least once to and fro."""
    when, turning = swings(time, values)
    if when.size < 3:
        raise ValueError("it does not swing to and fro: damped too much, or too short a run")
    size = np.abs(np.diff(turning))
    # (the later a turning point, the flatter it is and the less sure its time)
    gaps = np.diff(when)
    period = 2.0 * float(np.sum(gaps * size**2) / np.sum(size**2))
    if size.size > 2:  # the first swing starts from rest: left out where there are more
        period = 2.0 * float(np.sum(gaps[1:] * size[1:] ** 2) / np.sum(size[1:] ** 2))
    step = np.arange(size.size)
    loss = -float(np.polyfit(step, np.log(size), 1, w=size)[0])  # per half period
    return period, loss / math.hypot(math.pi, loss)


__all__ = ["MOTIONS", "decay", "motion_name", "swings"]
