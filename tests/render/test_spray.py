# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The Sea look's spray (lagoonviz.render.spray): where and how high it flies, and that a
time has one picture."""

from collections import OrderedDict

import numpy as np
import pytest
from test_foam_layer import _box, _sea
from test_water import _view, gpu

from lagoonviz.render import spray
from lagoonviz.render.foam_layer import Canvas, FoamLayer, _Body
from lagoonviz.render.spray import DROPS, MIST, Sources, fly, longest, throw


def _sources(up=5.0, n=20):
    at = np.column_stack([np.linspace(0, 10, n), np.zeros(n), np.zeros(n)])
    return Sources(at, np.full(n, up), np.zeros((n, 2)), np.full(n, 0.5), np.zeros((n, 2)))


# ======================================================================== flying
def test_drops_go_up_and_come_down_again():
    thrown = throw(_sources(), 0.0, 0.1, 1)
    height = {t: fly([thrown], t).at[:, 2] for t in (0.1, 0.35, 0.7)}
    assert height[0.35].mean() > height[0.1].mean() > 0
    assert max(h.max() for h in height.values()) < 5.0**2 / (2 * 9.81)  # not over v^2 / 2g
    assert not len(fly([thrown], 0.1 + longest(5.0)))  # all down
    assert not len(fly([thrown], -0.1))  # none before it is thrown


def test_mist_hangs_on_longer_than_drops():
    thrown = [throw(_sources(), 0.0, 0.1, 1)]
    early, late = fly(thrown, 0.15), fly(thrown, 0.75)
    assert (early.kind == MIST).mean() < 0.6 < (late.kind == MIST).mean()
    assert (late.kind == DROPS).sum() < 0.3 * (early.kind == DROPS).sum()


def test_the_same_seed_throws_the_same():
    a, b, c = (fly([throw(_sources(), 0.0, 0.1, seed)], 0.3) for seed in (3, 3, 4))
    assert np.array_equal(a.at, b.at) and np.array_equal(a.opacity, b.opacity)
    assert a.at.shape != c.at.shape or not np.array_equal(a.at, c.at)


def test_a_flume_and_the_sea_throw_as_many():
    """A hundredth of the size, a tenth of the speed and time: the same picture."""
    big = _sources()
    small = Sources(big.at / 100, big.up / 10, big.along, big.long / 100, big.moves)
    a, b = fly([throw(big, 0.0, 0.2, 1)], 0.3), fly([throw(small, 0.0, 0.02, 1)], 0.03)
    assert len(a) == len(b)
    assert np.allclose(a.at, 100 * b.at) and np.allclose(a.size, 100 * b.size)


def test_there_is_a_limit():
    made = fly([throw(_sources(n=4000), 0.0, 0.5, 1)], 0.5)
    assert 0 < len(made) <= 2 * spray.MOST
    assert len(fly([throw(Sources.none(), 0.0, 1.0, 1)], 0.5)) == 0


# ======================================================================== places
def _layer():
    layer = FoamLayer.__new__(FoamLayer)
    layer.canvas, layer.finest = Canvas((0, 0), (100, 60), 1.0), 1.0
    layer._cuts = OrderedDict()
    return layer


def _at_wall(monkeypatch, before, after, dt=0.5):
    """What a wall in the water throws while the water goes from one state to another."""
    points, faces = _box((48, 20, -10), (52, 40, 10))
    layer = _layer()
    monkeypatch.setattr(layer, "_body_items", lambda: ["structure-1"], raising=False)
    monkeypatch.setattr(layer, "_body_at", lambda *_: _Body(points, faces), raising=False)
    states = [(_sea(layer.canvas, **state), None) for state in (before, after)]
    return Sources.together(layer._body_sources(*states, 0.0, dt))


def test_water_that_climbs_a_wall_is_thrown_up(monkeypatch):
    """Also where the solver holds the water at the wall still (NHFLOW's forcing)."""
    made = _at_wall(monkeypatch, {"eta": 0.0}, {"eta": 1.0})
    assert len(made) and 2.0 < np.median(made.up) < 8.0
    assert np.allclose(made.at[:, 2], 1.0)


def test_falling_and_quiet_water_throws_none(monkeypatch):
    assert len(_at_wall(monkeypatch, {"eta": 1.0, "u": 2.0}, {"eta": 0.0, "u": 2.0})) == 0
    assert len(_at_wall(monkeypatch, {"eta": 0.0}, {"eta": 0.02})) == 0


def test_a_higher_crest_throws_higher():
    layer = _layer()
    ups = []
    for height in (1.0, 2.0):
        flow = _sea(layer.canvas)
        flow.fields[0] = (
            height
            * np.exp(-((((np.arange(flow.shape[1]) + 0.5) * flow.cell - 50) / 4) ** 2))
            * np.ones((flow.shape[0], 1))
        )
        flow._over = None
        crest = np.array([[50.0, 30.0]]), np.array([[3.0, 0.0]])
        made = layer._crest_sources((flow, crest))
        ups.append(float(made.up[0]))
        assert made.along[0, 0] > 0  # ahead
    assert 1.2 < ups[1] / ups[0] < 1.5  # as the root of the height


# ======================================================================== drawing
@gpu
def test_the_spray_is_drawn_and_goes_with_the_look(reef3d_run):
    from lagoonviz.core import Session
    from lagoonviz.render.foam_layer import FoamPicture

    session = Session()
    session.open_case(reef3d_run)
    view = _view(session)
    before = view.render(1.0).astype(int)
    low, high = view.scene.bounds()
    middle = (low + high) / 2
    middle[2] = high[2]
    n, wide = 60, 0.3 * float(np.ptp(np.stack([low, high])[:, 0]))
    cloud = spray.Spray(
        middle + np.random.default_rng(0).normal(0, 0.1 * wide, (n, 3)) + [0, 0, 0.2 * wide],
        np.full(n, 0.3 * wide),
        np.full(n, 0.8),
        np.zeros(n),
        np.arange(n) % 2,
    )
    foam = FoamPicture((0.0, 0.0), (1.0, 1.0), np.zeros((4, 4), np.float32), cloud)
    view.scene.set_foam(foam)
    assert view.scene._spray.shown == n
    after = np.asarray(view.canvas.draw())[..., :4].astype(int)
    assert np.abs(after - before).max() > 40
    assert view.scene.bounds()[1][2] == pytest.approx(high[2])  # not part of the data
    view.scene.set_style("studio")
    assert view.scene._spray.shown == 0


@gpu
def test_patch_borders_do_not_lie_on_natural_water(tmp_path):
    from reef3d_fixtures import make_amr

    from lagoonviz.core import Session
    from lagoonviz.render.scene3d import SceneRenderer

    make_amr(tmp_path, "NHFLOW", frames=3)
    session = Session()
    session.open_case(tmp_path)
    item = next(i for i in session.scene if i.kind == "amr").id
    mesh = session.data.load(item)
    shown = session.data.display(item, mesh)
    view, name = SceneRenderer(), f"{item}#outlines"
    view.update("amr", shown)
    view.update_outlines(item, session.data.patch_outlines(item, mesh, shown))
    assert name in view._contours
    view.set_style("sea")
    assert name not in view._contours
    view.set_style("studio")  # there again
    assert name in view._contours
