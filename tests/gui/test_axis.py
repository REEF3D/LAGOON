# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The ticks of a small painted plot (gui.axis)."""

import pytest

from lagoonviz.gui.axis import nice_axis


@pytest.mark.parametrize(
    "low, high", [(0, 1), (0.99, 1.01), (5, 5), (0, 0), (-3e-9, 2e-9), (1e6, 1.0001e6)]
)
def test_round_axes(low, high):
    ticks, start, end = nice_axis(low, high)
    assert start < low <= high < end and 2 <= len(ticks) <= 7
    assert all(start <= t <= end for t in ticks)
