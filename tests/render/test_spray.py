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
from lagoonviz.render.foam_layer import ROUGH, STANDING, Canvas, FoamLayer, _Body
from lagoonviz.render.spray import DROPS, MIST, SHEET, Sources, Spray, fly, longest, throw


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
    early, late = fly(thrown, 0.15), fly(thrown, 0.95)
    left = {k: (late.kind == k).sum() / (early.kind == k).sum() for k in (SHEET, DROPS, MIST)}
    assert left[SHEET] < 0.02 and left[DROPS] < 0.3 < left[MIST]


def test_water_thrown_side_by_side_flies_together():
    """Fingers, not a cloud: near ones fly about as high, far ones each on their own."""
    thrown = throw(_sources(n=400), 0.0, 0.02, 1)
    sheet = thrown[thrown.kind == SHEET]
    x, up = sheet.start[:, 0], sheet.velocity[:, 2]
    tops = np.array([up[abs(x - at) < 0.1].max() for at in np.arange(0.2, 9.8, 0.1)])
    assert np.abs(np.diff(tops)).mean() < 0.5 * np.abs(tops[30:] - tops[:-30]).mean()


def test_nothing_jumps_at_an_output():
    """What the output before throws gets less while what the next one throws gets more."""
    left, right = _sources(), _sources()
    right.at = right.at + [100, 0, 0]
    thrown = throw(right, 0.0, 0.1, 1, before=left)
    ahead = thrown.start[:, 0] > 50
    early = thrown.birth < 0.05
    assert ahead[early].mean() < 0.35 and ahead[~early].mean() > 0.65
    assert 0.8 < len(thrown) / len(throw(left, 0.0, 0.1, 1)) < 1.25


def test_the_same_seed_throws_the_same():
    a, b, c = (fly([throw(_sources(), 0.0, 0.1, seed)], 0.3) for seed in (3, 3, 4))
    assert np.array_equal(a.at, b.at) and np.array_equal(a.opacity, b.opacity)
    assert a.at.shape != c.at.shape or not np.array_equal(a.at, c.at)


def test_a_long_time_between_outputs_is_thrown_in_parts():
    """As dense as a short one, and only what flies at the time is made."""
    layer = _layer()
    layer.outputs, layer._thrown, layer.life = np.array([0.0, 1000.0]), OrderedDict(), 8.0
    layer._sources = lambda now: _sources()
    made = layer.spray(500.0)
    assert len(layer._thrown) <= 2
    short = fly([throw(_sources(), 498.0, 500.0, 1)], 500.0)
    assert 0.7 < len(made) / len(short) < 1.4


def test_a_flume_and_the_sea_throw_as_many():
    """A hundredth of the size, a tenth of the speed and time: the same picture."""
    big = _sources()
    small = Sources(big.at / 100, big.up / 10, big.along, big.long / 100, big.moves)
    a = fly([throw(big, 0.0, 0.2, 1, cell=1.0)], 0.3)
    b = fly([throw(small, 0.0, 0.02, 1, cell=0.01)], 0.03)
    assert len(a) == len(b)
    assert np.allclose(a.at, 100 * b.at) and np.allclose(a.size, 100 * b.size)


def test_higher_spray_has_more_drops_not_larger_ones():
    fine, high = 4.0, _sources(up=2 * 3.0, n=4)
    normal, coarse, many = (
        fly([throw(sources, 0.0, 0.1, 1, fine=f)], 0.3)
        for sources, f in ((_sources(up=3.0, n=4), 1.0), (high, 1.0), (high, fine))
    )
    size = [np.median(s.size[s.kind == DROPS]) for s in (normal, coarse, many)]
    assert size[1] > 3 * size[0] and size[2] == pytest.approx(size[0], rel=0.35)
    assert (many.kind == DROPS).sum() > 3 * (coarse.kind == DROPS).sum()
    assert many.at[:, 2].max() == pytest.approx(coarse.at[:, 2].max(), rel=0.15)  # as high


def test_there_is_a_limit():
    made = fly([throw(_sources(n=4000), 0.0, 0.5, 1)], 0.5)
    for kind, most in spray.MOST.items():
        assert 0 < (made.kind == kind).sum() <= 1.05 * most
    assert len(fly([throw(Sources.none(), 0.0, 1.0, 1)], 0.5)) == 0


def _pieces(at, size=1.0):
    n = len(at)
    one = np.ones(n)
    return Spray(at, np.zeros((n, 3)), size * one, one, 0 * one, 0 * one, SHEET * one, 0 * one)


def test_a_sheet_is_one_only_where_there_is_much_water():
    crowd = np.random.default_rng(0).uniform(-0.5, 0.5, (60, 3))
    made = spray._torn_alone(_pieces(np.vstack([crowd, [[50.0, 0.0, 0.0]]])))
    assert made.opacity[:-1].min() > 0.9 > 0.4 > made.opacity[-1]
    assert made.torn[:-1].max() < 0.1 < 0.5 < made.torn[-1]


def test_light_comes_from_the_suns_side():
    plume = _pieces(np.random.default_rng(0).uniform(-4, 4, (4000, 3)) * [1, 0.4, 1])
    sun, _ = spray.shade(plume, (1.0, 0.0, 0.0))
    assert sun[plume.at[:, 0] > 3].mean() > 1.15 * sun[plume.at[:, 0] < -1].mean()
    assert sun.min() >= 0.55  # white water is never dark


# ======================================================================== places
def _layer():
    layer = FoamLayer.__new__(FoamLayer)
    layer.canvas, layer.finest = Canvas((0, 0), (100, 60), 1.0), 1.0
    layer._cuts, layer.strength, layer.step = OrderedDict(), 1.0, 0.0
    return layer


def _at_wall(monkeypatch, before, after, dt=0.5, standing=(STANDING,), strength=1.0):
    """What a wall in the water throws while the water goes from one state to another."""
    points, faces = _box((48, 20, -10), (52, 40, 10))
    layer = _layer()
    layer.strength = strength
    items = dict(enumerate(standing))  # (as many of them in the same place)
    monkeypatch.setattr(layer, "_body_items", lambda: list(items), raising=False)
    monkeypatch.setattr(layer, "_standing", items.get, raising=False)
    monkeypatch.setattr(layer, "_body_at", lambda *_: _Body(points, faces), raising=False)
    states = [(_sea(layer.canvas, **state), None) for state in (before, after)]
    return layer._as_wished(Sources.together(layer._body_sources(*states, 0.0, dt)))


def test_water_that_climbs_a_wall_is_thrown_up(monkeypatch):
    """Also where the solver holds the water at the wall still (NHFLOW's forcing)."""
    made = _at_wall(monkeypatch, {"eta": 0.0}, {"eta": 1.0})
    assert len(made) and 2.0 < np.median(made.up) < 8.0
    assert np.allclose(made.at[:, 2], 1.0)


def test_stones_break_up_what_a_wall_lets_slide_by(monkeypatch):
    """A mole's stones, DEM elements, a porous structure: spray in gentler waves."""
    gentle = {"eta": 0.0, "u": 0.65}, {"eta": 0.1, "u": 0.65}
    assert not len(_at_wall(monkeypatch, *gentle))
    stones = _at_wall(monkeypatch, *gentle, standing=(ROUGH,))
    assert len(stones) and stones.at[:, 0].max() < 49  # where the water comes from
    # one place a cell, however many stones and structures lie in each other
    twice = _at_wall(monkeypatch, *gentle, standing=(ROUGH, ROUGH))
    assert len(twice) == len(stones) and np.allclose(twice.up, stones.up)
    cells = np.floor(stones.at[:, :2])
    assert len(np.unique(cells, axis=0)) == len(cells)
    assert not len(_at_wall(monkeypatch, {"eta": 0.0}, {"eta": 0.005}, standing=(ROUGH,)))


def test_much_spray_is_not_spray_before_the_waves_arrive(monkeypatch):
    """However strong it is wished: what throws none at 100 % throws none at 500 %."""
    ripple = {"eta": 0.0, "u": 0.1}, {"eta": 0.05, "u": 0.1}
    for standing in (STANDING, ROUGH):
        assert not len(_at_wall(monkeypatch, *ripple, standing=(standing,), strength=5.0))


@pytest.mark.parametrize("step", [0.1, 0.5])
def test_spray_comes_and_goes_over_some_pictures(step):
    """Shown once an output, a throw of one output never flashes up in a picture or two."""
    calm = _sources(up=5.0, n=30)[:0]
    outputs = [(calm, calm), (calm, _sources(up=5.0, n=30)), (_sources(up=5.0, n=30), calm)]
    thrown = [
        throw(now, step * k, step * (k + 1), k, before=before, step=step)
        for k, (before, now) in enumerate(outputs)
    ]
    white = []
    for k in range(20):
        made = fly(thrown, step * k)
        solid = made.kind != MIST
        streak = np.linalg.norm(made.streak, axis=1)
        white.append((made.opacity * made.size * (made.size + streak))[solid].sum())
    white = np.array(white) / max(white)
    assert (white > 0.05).sum() >= 5
    assert np.abs(np.diff(white)).max() < 0.7  # (without this 1.0 at 0.5 s)
    assert white[-1] == 0.0  # and is over
    assert not len(fly(thrown, 3 * step + longest(5.0, step)))


def test_a_slower_clock_keeps_the_height():
    tops = []
    for step in (0.0, 0.5):
        thrown = throw(_sources(up=5.0, n=30), 0.0, 0.1, 1, step=step)
        times = np.linspace(0, 0.1 + longest(5.0, step), 60)
        tops.append(max(fly([thrown], t).at[:, 2].max(initial=0.0) for t in times))
    assert tops[1] == pytest.approx(tops[0], rel=0.25)


def test_falling_and_quiet_water_throws_none(monkeypatch):
    assert len(_at_wall(monkeypatch, {"eta": 1.0, "u": 2.0}, {"eta": 0.0, "u": 2.0})) == 0
    assert len(_at_wall(monkeypatch, {"eta": 0.0}, {"eta": 0.02})) == 0


def test_the_spray_is_as_strong_as_wished():
    """Its strength is its height; what was thrown before is thrown again by it."""
    from lagoonviz.core import Session

    layer = _layer()
    layer.session, layer._places, layer._thrown = Session(), OrderedDict(), OrderedDict()
    layer._throwing = OrderedDict()
    layer.outputs, layer.life = np.array([0.0, 0.1]), 8.0
    flow = _sea(layer.canvas)
    at = (np.arange(flow.shape[1]) + 0.5) * flow.cell - 50
    flow.fields[0] = 2.0 * np.exp(-((at / 4) ** 2)) * np.ones((flow.shape[0], 1))
    flow._over = None
    crest = np.column_stack([np.full(20, 50.0), np.linspace(20, 40, 20)]), np.zeros((20, 2))
    layer._output = lambda _time: (flow, crest)
    layer._body_sources = lambda *_: []
    tops = {}
    for strength in (1.0, 2.0, 0.5):
        layer.session.set_sea_look(spray_strength=strength)
        assert len(layer._wanted_spray(0.1))
        tops[strength] = float(np.max(layer._sources(0.1).up)) ** 2
    assert tops[2.0] == pytest.approx(2 * tops[1.0]) == pytest.approx(4 * tops[0.5])
    layer.session.set_sea_look(spray_strength=0)
    assert layer._wanted_spray(0.1) is None
    layer.session.set_sea_look(spray_strength=1, spray=False)
    assert layer._wanted_spray(0.1) is None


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
        np.zeros((n, 3)),
        np.full(n, 0.3 * wide),
        np.full(n, 0.8),
        np.zeros(n),
        np.linspace(0, 1, n),
        np.arange(n) % 3,
        np.full(n, high[2] - wide),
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


def test_a_film_that_runs_fast_has_no_flicker_of_drops():
    """With a picture every two seconds each would have others: they are left out."""
    up = np.array([1.0, 6.0, 20.0])
    np.testing.assert_allclose(spray.seen(up, 0.04), 1.0)
    fast = spray.seen(up, 2.0)
    assert fast[0] == 0.0 and np.all(np.diff(fast) >= 0) and fast[2] > 0.9
