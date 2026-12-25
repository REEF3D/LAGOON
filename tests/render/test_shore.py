# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The shore of the Sea and Harbour looks: what gets wet, where it breaks (render.wetness)."""

import numpy as np
import pytest

pytest.importorskip("pygfx")

import beach_case
from test_water import _view, gpu

from lagoonviz.core import Session
from lagoonviz.render.foam_layer import FoamLayer


@pytest.fixture
def beach(tmp_path):
    session = Session()
    session.open_case(beach_case.make(tmp_path / "beach"))
    return session


def _at(layer, picture, x, y):
    row, column, _ = layer.canvas.cells(np.array([[x, y]], float))
    return picture.wet[row[0], column[0]]


def test_what_the_water_reached_is_wet_and_dries(beach):
    layer = FoamLayer(beach)
    pictures = {t: layer.picture(t) for t in (0.0, 2.0, 4.0, 8.0, 10.0)}
    # x = 55 lies 0.5 m over the still water: under water at the second output only
    assert _at(layer, pictures[0.0], 55, 20)[0] < 0.05
    wet = [_at(layer, pictures[t], 55, 20)[0] for t in (2.0, 4.0, 8.0, 10.0)]
    assert wet[0] > 0.99 and all(b < a for a, b in zip(wet, wet[1:], strict=False))
    assert wet[-1] > 0.2
    # never over the highest water, but for the wall's width of cells beside it
    assert _at(layer, pictures[10.0], 80, 20)[0] == 0
    # the wall beside deep water: wet up to where it stood, then lower
    tops = [_at(layer, pictures[t], 31.0, 40.5)[1] - beach_case.LEVEL for t in (2.0, 4.0, 10.0)]
    assert tops[0] == pytest.approx(1.0, abs=0.05) and 0.2 < tops[2] < tops[1] < tops[0]


def test_a_time_has_one_picture_of_the_shore(beach):
    forward = FoamLayer(beach)
    for t in (0.0, 2.0, 4.0, 6.0, 8.0):
        played = forward.picture(t)
    jumped = FoamLayer(beach).picture(8.0)
    np.testing.assert_allclose(played.wet, jumped.wet, atol=1e-3)
    np.testing.assert_array_equal(played.front.field, jumped.front.field)
    beach.set_sea_look(wet=False, rollers=False)
    off = FoamLayer(beach).picture(8.0)
    assert off.wet is None and off.front is None


def test_the_front_is_where_the_results_break(beach):
    layer = FoamLayer(beach)
    assert layer.picture(0.0).front is None
    front = layer.picture(4.0).front
    at = front.at(np.array([[20.0, 20.0], [40.0, 20.0]]))
    assert at[0, 0] > 0.9 and at[1, 0] < 0.05 and at[0, 1] > 1.0  # (the way it goes: +x)


@gpu
def test_the_shore_as_drawn(beach):
    view = _view(beach, "sea")
    view.render(4.0)
    scene = view.scene
    raw, made = next(iter(scene._laid.values()))
    drawn = made.positions[np.unique(made.triangles)]
    # level to the land and into it, not up the wall
    assert drawn[:, 2].max() < beach_case.LEVEL + 0.25
    assert drawn[:, 0].max() > raw.positions[raw.wet, 0].max()
    assert scene._roller is not None and scene._water.wet_box[2] > 0
    on = view.render(4.0)
    beach.set_sea_look(wet=False, rollers=False)
    off = view.render(4.0)
    assert scene._roller is None and scene._water.wet_box[2] == 0
    assert (on != off).any()
    beach.set_sea_look(wet=True, rollers=True)
    np.testing.assert_array_equal(view.render(4.0), on)
