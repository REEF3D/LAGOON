# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The ticks of a small painted plot."""

from __future__ import annotations

import math


def nice_axis(low: float, high: float) -> tuple[list[float], float, float]:
    """(ticks, low, high) of an axis: round steps, a little room at both ends."""
    if high - low <= 1e-9 * max(abs(high), abs(low), 1e-12):
        room = 0.1 * abs(high) or 1.0
        low, high = low - room, high + room
    span = high - low
    low, high = low - 0.06 * span, high + 0.06 * span
    raw = (high - low) / 5
    power = 10.0 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1, 2, 2.5, 5, 10) if m * power >= raw)
    first = math.ceil(low / step - 1e-9)
    ticks = [k * step for k in range(first, int(math.floor(high / step + 1e-9)) + 1)]
    return [0.0 if abs(t) < 1e-12 * span else t for t in ticks], low, high


# ======================================================================== the view
