# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Overturning crests drawn on steep breaking waves (lagoonviz.core.lips)."""

import numpy as np
import pytest

from lagoonviz.core import Session
from lagoonviz.core.lips import SMEARED, STEPS, air_time, lips, overturns
from lagoonviz.core.rollers import Front

HEIGHT, SPEED, CELL = 6.0, 9.0, 1.0
LOW, SIZE = (100.0, 50.0), (120.0, 160.0)
ALL = (slice(0, 160), slice(0, 120))


def _wave(time, steep=0.5, height=HEIGHT):
    """A front of so much slope that goes along x, and where it breaks: between y = 90 and
    170."""
    x = LOW[0] + CELL * (np.arange(120) + 0.5)
    y = LOW[1] + CELL * (np.arange(160) + 0.5)
    x, y = np.meshgrid(x, y)
    at = 150.0 + SPEED * time
    front = 1.0 / (1.0 + np.exp(np.clip(4.0 * steep / height * (x - at), -50, 50)))
    back = np.where(x < at, np.exp(-(((x - at) / 45.0) ** 2)), 1.0)
    much = np.clip(1.6 - np.abs(x - at) / 5.0, 0, 1) * ((y > 90) & (y < 170))
    field = np.stack([much, SPEED + 0 * x, 0 * x], -1).astype(np.float32)
    return (height * front * back).astype(np.float32), Front(LOW, SIZE, field)


def _thrown(times, **wave):
    return [(t, overturns(*_wave(t, **wave), HEIGHT, 2.0)) for t in times]


def _lips(time, times, **wave):
    return lips(_wave(time, **wave)[0], LOW, SIZE, _thrown(times, **wave), HEIGHT, time, 2.0)


TIMES = np.arange(0.0, 2.01, 0.2)


def test_only_steep_and_high_fronts_that_go_on_throw_themselves_over():
    z, front = _wave(1.0)
    much = overturns(z, front, HEIGHT, 2.0).over(ALL)
    assert much[..., 0].max() > 0.9
    rows = np.flatnonzero(much[..., 0].max(axis=1) > 0.1) + LOW[1]
    assert rows.min() > 85 and rows.max() < 175  # where it breaks
    np.testing.assert_allclose(much[60, 60, 1:], (SPEED, 0.0), atol=1e-2)
    assert overturns(*_wave(1.0, steep=0.12), HEIGHT, 2.0) is None
    assert overturns(z, front, 4.0 * HEIGHT, 2.0) is None  # low among the waves of the run
    front.field[..., 1] = 0.5  # a hydraulic jump stands
    assert overturns(z, front, HEIGHT, 2.0) is None
    assert overturns(z, None, HEIGHT, 2.0) is None
    assert lips(z, LOW, SIZE, [(0.8, None), (1.0, None)], HEIGHT, 1.0, 2.0) is None


def test_large_cells_that_draw_a_front_out_do_not_keep_it_from_it():
    z, front = _wave(1.0, steep=0.22)
    fine, coarse = (overturns(z, front, HEIGHT, cell) for cell in (1.0, 5.0))
    assert fine.field[..., 0].max() < 0.6 * coarse.field[..., 0].max()


def test_the_sheet_leaves_the_crest_and_falls_ahead_of_it():
    made = _lips(2.0, TIMES)
    top = _wave(2.0)[0].max()
    x, y, z = made.points.T
    at = 150.0 + SPEED * 2.0
    assert z.max() < 1.12 * top and z.min() < 0.45 * top
    # it is thrown ahead by no more than its height or so, along the part that breaks
    assert at - HEIGHT < x[made.sheet[:, 0] > 0.6].mean() < at + 1.5 * HEIGHT
    assert x.max() < at + 2.0 * HEIGHT
    assert y.min() > 85 and y.max() < 175
    # the front under it is hollow, its top stands up; nothing else of the water changes
    change = made.form[..., 0]
    assert -0.75 * HEIGHT < change.min() < -0.10 * HEIGHT
    assert 0.0 < change.max() < 1.2 * SMEARED * HEIGHT
    assert np.abs(change[:20]).max() < 1e-3 and np.abs(change[-20:]).max() < 1e-3
    assert np.abs(change[:, :25]).max() < 1e-3
    # and it comes down in white water
    row, column = np.nonzero(made.landing[..., 0] > 0.4)
    assert len(row) and (LOW[0] + column.mean()) > at - 2.0
    np.testing.assert_allclose(np.linalg.norm(made.normals, axis=1), 1.0, atol=1e-4)
    assert made.triangles.max() == len(made.points) - 1
    # each of its edges belongs to an even number of triangles: closed, no gaps at its rim
    t = made.triangles.astype(np.int64)
    edges = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    _, count = np.unique(edges, axis=0, return_counts=True)
    assert (count % 2 == 0).all()


def test_it_grows_out_of_the_crest_when_this_starts_to_break():
    late = [(t, f if t > 1.45 else None) for t, f in _thrown(TIMES)]
    young, old = (
        lips(_wave(t)[0], LOW, SIZE, late, HEIGHT, t, 2.0).points[:, 2].min() for t in (1.8, 2.0)
    )
    whole = _lips(2.0, TIMES).points[:, 2].min()
    assert young > old > whole


def test_what_is_in_the_air_falls_on_when_nothing_breaks_any_more():
    gone = [(t, f if t < 1.05 else None) for t, f in _thrown(TIMES)]
    made = lips(_wave(1.6)[0], LOW, SIZE, gone, HEIGHT, 1.6, 2.0)
    assert len(made.points) and made.sheet[:, 0].min() > 0.3  # (torn all over)
    # its white water stays a moment where it came down
    later = lips(_wave(2.3)[0], LOW, SIZE, gone, HEIGHT, 2.3, 2.0)
    assert later.landing[..., 0].max() > 0.15
    long = 3.0 + air_time(1.3 * HEIGHT)
    there = lips(_wave(long)[0], LOW, SIZE, gone, HEIGHT, long, 2.0)
    assert there is None or not len(there.points)


def test_a_pause_of_the_breaking_flag_does_not_tear_it():
    """The results call a crest unbroken for some outputs, and it goes on breaking."""
    times = np.arange(0.0, 3.01, 0.2)
    pause = [(t, None if 1.3 < t < 1.7 else one) for t, one in _thrown(times)]
    whole = _lips(1.9, times)
    made = lips(_wave(1.9)[0], LOW, SIZE, pause, HEIGHT, 1.9, 2.0)
    assert len(made.points) == pytest.approx(len(whole.points), rel=0.05)
    np.testing.assert_allclose(made.form, whole.form, atol=0.02 * HEIGHT)


def test_it_goes_on_evenly_from_picture_to_picture():
    """Its edge falls and its foam lands without jumps from place to place."""
    times = np.arange(0.0, 3.61, 0.2)
    starts = [(t, one if t > 0.9 else None) for t, one in _thrown(times)]
    lowest, splash = [], []
    for t in np.arange(1.6, 2.6, 0.04):
        made = lips(_wave(t)[0], LOW, SIZE, starts, HEIGHT, t, 2.0)
        x, y, z = made.points.T
        lowest.append([z[(y > a) & (y < a + 4)].min() for a in (110, 130, 150)])
        splash.append(made.landing[..., 0].sum())
    falls = np.diff(lowest, axis=0)
    assert np.abs(falls).max() < 0.10 * HEIGHT  # (a stone falls 0.07 of it in this time)
    assert np.abs(np.diff(splash)).max() < 0.4 * max(splash)  # (all of it lands at once here)


def test_a_time_has_one_picture_and_the_next_is_like_it():
    times = np.arange(0.0, 2.41, 0.2)
    a, b, c = (_lips(t, times) for t in (2.0, 2.0, 2.04))
    np.testing.assert_array_equal(a.points, b.points)
    assert np.abs(a.form[..., 0] - c.form[..., 0]).max() < 0.35 * HEIGHT
    assert abs(len(a.points) - len(c.points)) < 0.2 * len(a.points)
    assert len(a.points) > 2 * STEPS * 20


def test_dry_land_ahead_and_off_by_itself():
    z, front = _wave(1.0)
    z[:, 62:] = np.nan  # the front runs up a wall
    much = overturns(z, front, HEIGHT, 2.0)
    assert much is None or much.over(ALL)[:, 62:, 0].max() == 0.0
    session = Session()
    assert session.set_sea_look()["lips"] is False
    assert session.set_sea_look(lips=True)["lips"] is True
    assert "session.set_sea_look(lips=True)" in session.to_script()


@pytest.mark.parametrize("scale", [0.02, 1.0])
def test_a_flume_has_them_as_the_sea_has(scale):
    """Froude: lengths by the scale, speeds and times by its root."""
    slow = np.sqrt(scale)
    thrown = []
    for t in TIMES:
        z, front = _wave(t)
        size = tuple(scale * v for v in front.size)
        low = tuple(scale * v for v in front.low)
        field = front.field * np.array([1.0, slow, slow], np.float32)
        thrown.append(
            (slow * t, overturns(scale * z, Front(low, size, field), scale * HEIGHT, 2.0 * scale))
        )
    made = lips(scale * z, low, size, thrown, scale * HEIGHT, slow * 2.0, 2.0 * scale)
    like = _lips(2.0, TIMES)
    assert made.points[:, 2].min() / scale == pytest.approx(like.points[:, 2].min(), abs=0.1)
    assert made.form[..., 0].min() / scale == pytest.approx(like.form[..., 0].min(), rel=0.05)
