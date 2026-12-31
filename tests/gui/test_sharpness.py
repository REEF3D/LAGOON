# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Fewer pixels while something moves, where the graphics card cannot keep up."""

import math

from lagoonviz.gui.sharpness import EVERY, STEPS, Sharpness, timed


def _go(sharpness, full, pictures, fixed=0.0):
    """Draw ``pictures``, each ``full`` seconds long at full resolution; the steps taken."""
    steps = []
    for _ in range(pictures):
        if sharpness.due():
            sharpness.measured(fixed + full * sharpness.factor**2)
        steps.append(sharpness.step)
    return steps


def test_a_quick_card_draws_in_full():
    assert set(_go(Sharpness(), 0.02, 200)) == {0}


def test_a_slow_one_draws_coarser_and_stays_there():
    steps = _go(Sharpness(), 0.060, 400)
    assert steps[2] == 1 and set(steps[2:]) == {1}  # (at once, and no to and fro)
    assert _go(Sharpness(), 5.0, 100)[-1] == len(STEPS) - 1
    assert set(_go(Sharpness(), 0.045, 400)[2:]) == {1}
    # where the pixels are not what takes the time it does not swing either
    assert len(set(_go(Sharpness(), 0.02, 600, fixed=0.03)[60:])) == 1


def test_one_slow_picture_changes_nothing():
    sharpness = Sharpness()
    sharpness.measured(2.0)  # (a shader is made)
    assert sharpness.due()  # the next one tells
    sharpness.measured(0.01)
    assert sharpness.step == 0 and not sharpness.due()


def test_finer_again_once_it_is_quick():
    sharpness = Sharpness()
    _go(sharpness, 0.5, 20)
    assert sharpness.step == 2
    assert _go(sharpness, 0.02, 4 * EVERY)[-1] == 0


def test_a_card_that_cannot_be_timed():
    drawn = []
    assert math.isnan(timed(object(), lambda: drawn.append(1))) and drawn == [1]
    sharpness = Sharpness()
    sharpness.measured(math.nan)
    assert sharpness.step == 0 and not sharpness.due()
