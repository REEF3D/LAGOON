# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""How sharp the 3D view is drawn while something moves.

A view that stands still is always drawn in full. While the camera or the time moves, the
time that the graphics card takes for a picture is measured now and then; where it cannot
keep up, the pictures are drawn with fewer pixels until the movement is over.
"""

from __future__ import annotations

import logging
import math
from time import perf_counter

log = logging.getLogger(__name__)

#: the resolution as a part of the full one, step by step
STEPS = (1.0, 0.75, 0.5)
#: a picture that takes longer than this is not smooth [s]
SLOW = 1 / 25
#: a finer step is taken when it would take less than this [s]
QUICK = 1 / 36
#: while all is well, one picture in so many is measured
EVERY = 24
#: so long without movement and the view is drawn in full [s]
REST = 0.25


class Sharpness:
    """The step for a view: ``factor`` of the full resolution, from what is ``measured``."""

    def __init__(self) -> None:
        self.step = 0
        self._slow = 0
        self._since = EVERY  # (the first picture of all is measured)

    @property
    def factor(self) -> float:
        return STEPS[self.step]

    def due(self) -> bool:
        """Whether the picture now drawn is to be measured."""
        self._since += 1
        return self._slow > 0 or self._since > EVERY

    def measured(self, seconds: float) -> None:
        """A picture at the present step took ``seconds``."""
        self._since = 0
        if not math.isfinite(seconds):
            return
        if seconds > SLOW:
            self._slow += 1  # (one alone may have been a shader made or data sent)
            if self._slow > 1 and self.step < len(STEPS) - 1:
                self.step += 1
                self._slow, self._since = 0, EVERY  # (the next one tells whether it helps)
            elif self.step == len(STEPS) - 1:
                self._slow = 0
            return
        self._slow = 0
        if self.step and seconds * (STEPS[self.step - 1] / self.factor) ** 2 < QUICK:
            self.step -= 1
            self._since = EVERY


def finish(device) -> bool:
    """Wait until the graphics card is through with what it was given."""
    try:
        device.queue.on_submitted_work_done_sync()
    except Exception as error:  # noqa: BLE001 (another wgpu: then nothing is measured)
        log.debug("the time of a picture is not measured: %s", error)
        return False
    return True


def timed(device, draw) -> float:
    """Draw, and how long it took until the picture was there [s] (nan: not known)."""
    known = finish(device)
    start = perf_counter()
    draw()
    return perf_counter() - start if known and finish(device) else math.nan
