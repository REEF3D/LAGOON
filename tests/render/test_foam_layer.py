# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The Sea look's white water (lagoonviz.render.foam_layer): where it comes from, how it
is carried along and fades, and that a time has one picture."""

import math
from collections import OrderedDict

import numpy as np
import pytest

from lagoonviz.render.foam_layer import (
    AT_HAND,
    HULL_LENGTH,
    HULL_SPEED,
    Canvas,
    Flow,
    FoamLayer,
    _Body,
    _Plan,
    foam_life,
    hull_strength,
    waterline,
)
from lagoonviz.render.water import foam_pattern


def _sea(canvas, u=0.0, v=0.0, eta=0.0, step=1.0):
    x, y = np.meshgrid(np.arange(0, 100 + step, step), np.arange(0, 60 + step, step))
    points = np.stack([x, y, np.full_like(x, eta)], -1).reshape(-1, 3)
    velocity = np.tile(np.array([u, v, 0.0]), (len(points), 1))
    return Flow(canvas, points, velocity, _Plan(canvas, points, step))


def _box(low, high):
    corners = np.array([(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
    points = np.asarray(low) + corners * (np.asarray(high) - np.asarray(low))
    faces = [(0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4)]
    faces += [(2, 6, 7), (2, 7, 3), (0, 4, 6), (0, 6, 2), (1, 3, 7), (1, 7, 5)]
    return points, np.array(faces)


@pytest.fixture
def layer():
    """A layer on open water without a session."""
    foam = FoamLayer.__new__(FoamLayer)
    foam.canvas = Canvas((0, 0), (100, 60), 1.0)
    foam.finest = 1.0
    foam._cuts = OrderedDict()
    return foam


# ======================================================================== the canvas
def test_dabs_are_the_most_of_what_is_there_and_what_comes(layer):
    canvas = layer.canvas
    field = canvas.empty()
    canvas.paint(field, np.array([[50.0, 30.0]]), 1.0, 3.0)
    once = field.copy()
    canvas.paint(field, np.array([[50.0, 30.0]]), 1.0, 3.0)
    assert np.array_equal(field, once)  # however often: outputs do not add up
    row, column, ok = canvas.cells(np.array([[50.0, 30.0], [500.0, 0.0], [np.nan, 1.0]]))
    assert ok.tolist() == [True, False, False]
    assert field[row[0], column[0]] == pytest.approx(1.0, abs=0.05)
    area = (field > 0.5).sum() * canvas.cell**2
    assert area == pytest.approx(np.pi * 9, rel=0.3)


def test_an_output_without_water_has_no_white_water(layer, monkeypatch):
    """One of a run copied in part: its surface is there, without a point on it."""
    layer._flows = OrderedDict()
    monkeypatch.setattr(layer, "raw", lambda _time: (object(), np.full((9, 3), np.nan)))
    assert layer._output(1.0) is None


def test_foam_goes_with_the_water_and_fades(layer):
    canvas = layer.canvas
    field = canvas.empty()
    canvas.paint(field, np.array([[30.0, 30.0]]), 1.0, 3.0)
    later = canvas.carried(field, _sea(canvas, u=2.0, v=-1.0), 5.0, 4.0)
    y, x = np.indices(field.shape)
    centre = [canvas.cell * ((later * a).sum() / later.sum() + 0.5) for a in (x, y)]
    assert centre == pytest.approx([40.0, 25.0], abs=0.2)
    assert later.sum() == pytest.approx(field.sum() * np.exp(-5 / 4), rel=0.02)


def test_foam_is_carried_back_from_the_output_after():
    """Smooth playing: from the next output back, and far when outputs are far apart."""
    canvas = Canvas((0.0, 0.0), (100.0, 50.0), 0.5)
    field = canvas.empty()
    field[40:44, 100:104] = 1.0
    flow = _sea(canvas, u=2.0, v=0.0)
    back = canvas.carried(field, flow, -5.0, math.inf)
    assert back.sum() == pytest.approx(field.sum(), rel=0.05)  # none cut off
    rows, columns = np.nonzero(back > 0.3)
    assert columns.mean() == pytest.approx(101.5 - 10.0 / canvas.cell, abs=0.6)
    assert not canvas.carried(field, flow, -600.0, math.inf).any()  # out of the domain


def test_small_water_has_short_lived_foam():
    assert foam_life(0.4) < 0.3 * foam_life(15.0)
    assert foam_life(None) == foam_life(15.0)


# ======================================================================== hulls
def test_the_waterline_of_a_box():
    points, faces = _box((40, 25, -2), (60, 35, 3))
    ends, share, index = waterline(points, faces, points[:, 2])
    ring = points[ends[..., 0]] + share[..., None] * (points[ends[..., 1]] - points[ends[..., 0]])
    assert np.allclose(ring[..., 2], 0.0)
    assert np.linalg.norm(ring[:, 1] - ring[:, 0], axis=1).sum() == pytest.approx(60.0)


def test_heights_over_the_water_are_looked_up_only_near_it(layer):
    sea = _sea(layer.canvas, eta=1.0)
    sea.fields[0][:, :10] = 0.0
    z = np.array([-5.0, 0.2, 0.7, 6.0])
    points = np.column_stack([np.full(4, 80.0), np.full(4, 30.0), z])
    over = sea.above(points)
    assert np.allclose(over[1:3], z[1:3] - 1.0)
    assert (np.sign(over) == np.sign(z - 1.0)).all()


def test_only_a_fast_hull_throws_white_water():
    assert hull_strength(0.2 * HULL_SPEED, HULL_LENGTH) == 0
    assert hull_strength(HULL_SPEED, HULL_LENGTH) == 1
    # a model at a hundredth of the size does as much at a tenth of the speed
    assert hull_strength(0.05 * HULL_SPEED, HULL_LENGTH / 100) == pytest.approx(
        hull_strength(0.5 * HULL_SPEED, HULL_LENGTH)
    )


def _wake(layer, u=0.0, speed=4.0, dt=2.0):
    points, faces = _box((40, 25, -2), (60, 35, 3))
    ahead = points + np.array([speed * dt, 0, 0])
    field = layer.canvas.empty()
    sea = _sea(layer.canvas, u=u)
    layer._paint_body(field, _Body(points, faces), _Body(ahead, faces), sea, sea, dt)
    return field, lambda x, y: field[
        tuple(a[0] for a in layer.canvas.cells(np.array([[x, y]]))[:2])
    ]


def test_a_moving_hull_leaves_a_wake_behind_it(layer):
    field, at = _wake(layer)  # 4 m/s along x, for 2 s: from x = 40-60 to 48-68
    assert at(44.0, 30.0) > 0.5  # the water it has left, right behind it
    assert at(68.4, 30.0) > 0.3  # at the bow
    assert at(30.0, 30.0) == 0 and at(80.0, 30.0) == 0 and at(44.0, 45.0) == 0


def test_a_hull_drifting_with_the_water_leaves_none(layer):
    assert _wake(layer, u=4.0)[0].max() < 0.02
    assert _wake(layer, speed=0.3)[0].max() < 0.02


def test_a_pile_in_the_waves_throws_white_water_where_they_hit_it(layer):
    points, faces = _box((48, 28, -10), (52, 32, 10))
    body, field = _Body(points, faces), layer.canvas.empty()
    sea = _sea(layer.canvas, u=2.0)
    layer._paint_body(field, body, body, sea, sea, 0.5)
    row, column, _ = layer.canvas.cells(np.array([[47.8, 30.0], [52.2, 30.0]]))
    front, back = field[row, column]
    assert front > 2 * back > 0  # the water comes along x


# ======================================================================== breaking
def test_breaking_crests_are_followed_between_outputs(layer):
    """Two outputs, the crest 12 m further on: foam all the way, not two stripes."""
    y = np.arange(20.0, 41.0)
    sea = _sea(layer.canvas)
    start = (sea, (np.stack([np.full_like(y, 40.0), y], 1), np.tile([6.0, 0.0], (len(y), 1))))
    end = (sea, (np.stack([np.full_like(y, 52.0), y], 1), np.tile([6.0, 0.0], (len(y), 1))))
    field = layer.canvas.empty()
    layer._paint_breaking(field, start, end, 2.0)
    along = np.array([[x, 30.0] for x in np.arange(40.0, 52.5, 0.5)])
    row, column, _ = layer.canvas.cells(along)
    assert field[row, column].min() > 0.55  # (less than on a wave's front: it is flat here)


def test_a_standing_breaker_stays_where_it_is(layer):
    """A jump in a stream of 4 m/s, outputs 2 s apart: not smeared along with the water."""
    x, y = np.meshgrid(np.arange(0, 101.0), np.arange(0, 61.0))
    z = np.exp(-(((x - 50.0) / 4) ** 2))
    points = np.stack([x, y, z], -1).reshape(-1, 3)
    velocity = np.tile([4.0, 0.0, 0.0], (len(points), 1))
    plan = _Plan(layer.canvas, points, 1.0)
    along = np.arange(20.0, 41.0)
    crest = (np.stack([np.full_like(along, 50.0), along], 1), np.tile([4.8, 0.0], (21, 1)))
    start, end = ((Flow(layer.canvas, points, velocity, plan), crest) for _ in range(2))
    field = layer.canvas.empty()
    layer._paint_breaking(field, start, end, 2.0)
    row, column, _ = layer.canvas.cells(np.array([[50.0, 30.0], [54.0, 30.0], [46.0, 30.0]]))
    assert field[row, column][0] > 0.9 and field[row, column][1:].max() < 0.02
    # nor does the spray of it run away
    layer.strength = 1.0
    thrown = layer._crest_sources(end, start, 2.0)
    assert np.abs(thrown.moves).max() < 0.1
    assert np.abs(layer._crest_sources(end).moves[:, 0] - 4.8).max() < 1e-9


def test_white_water_of_rapids_is_painted_in_place(layer):
    sea = _sea(layer.canvas, u=3.0)
    nothing = (np.zeros((0, 2)), np.zeros((0, 2)))
    y = np.arange(20.0, 41.0)
    white = (np.stack([np.full_like(y, 40.0), y], 1), np.full(21, 0.6))
    field = layer.canvas.empty()
    layer._paint_breaking(field, (sea, nothing, white), (sea, nothing, white), 1.0)
    row, column, _ = layer.canvas.cells(np.array([[40.0, 30.0], [43.0, 30.0]]))
    assert field[row, column] == pytest.approx([0.6, 0.0], abs=0.1)


def test_foam_from_a_run(tmp_path):
    """A run of LAGOON's test case with REEF3D's breaking flag set in a strip: foam there
    only, and the same picture however the time is reached."""
    from reef3d_fixtures import make_run

    from lagoonviz.core import Session

    session = Session()
    session.open_case(make_run(tmp_path / "run", frames=9, print_interval=0.5, volume=False))
    foam = FoamLayer(session)
    if not foam.ok:
        pytest.skip(foam.reason)
    read = foam.raw

    def flagged(layer):
        def raw(time):
            mesh, points = read(time)
            if mesh is not None:
                x = points[:, 0]
                strip = (x > np.quantile(x, 0.4)) & (x < np.quantile(x, 0.6))
                mesh.point_data["breaking"] = strip.astype(np.float32)
            return mesh, points

        layer.raw = raw
        return layer

    foam = flagged(foam)
    played = [foam.picture(t).density for t in (2.0, 2.5, 3.0, 3.5)][-1]
    jumped = flagged(FoamLayer(session)).picture(3.5).density
    assert np.abs(played - jumped).max() < 0.05
    assert played.max() > 0.8
    columns = np.flatnonzero(played.max(axis=0) > 0.5) / played.shape[1]
    assert 0.2 < columns.min() and columns.max() < 0.75
    # with it goes the water's velocity, for the pattern to drift with
    picture = foam.picture(3.5)
    assert picture.flow.shape == (*picture.density.shape, 2) and np.isfinite(picture.flow).all()
    session.data.start_between(0.02)
    picture = foam.picture(3.5)
    assert picture.phase * picture.period == pytest.approx(3.5)
    # in a film that runs fast the pattern goes slower: no other one in every picture
    session.data.start_between(2.0)
    first, then = foam.picture(1.5), foam.picture(3.5)
    assert 0.0 < then.phase - first.phase < 0.05
    before = foam.signature()
    session.set_sea_look(rapids=False)
    assert foam.signature() != before  # another picture: made anew


def test_other_settings_make_other_foam_from_the_water_at_hand(tmp_path):
    """The water of the outputs is read and worked through once, whatever is set after it."""
    from reef3d_fixtures import make_run

    from lagoonviz.core import Session

    session = Session()
    session.open_case(make_run(tmp_path / "run", frames=16, print_interval=0.5, volume=False))
    foam = FoamLayer(session)
    if not foam.ok:
        pytest.skip(foam.reason)
    session.set_sea_look(wet=False, rollers=False, spray=False)
    times = [float(t) for t in foam.outputs]
    first = [foam.picture(t) for t in times]
    assert sum(flow._on is not None for flow, *_ in foam._flows.values()) <= AT_HAND
    read = []
    raw = foam.raw
    foam.raw = lambda time: (read.append(time), raw(time))[1]
    for settings in ({"foam_life": 0.5}, {"spray": True}, {"spray": False, "foam_life": 1.0}):
        session.set_sea_look(**settings)
        pictures = [foam.picture(t) for t in times]
        assert not read, settings
    assert all(a is b for a, b in zip(first, pictures, strict=True))
    # one that changes while a picture is made: it is not kept as either's
    foam._pictures.clear()
    make = foam._make

    def changing(time, status):
        session.set_sea_look(foam_life=2.0)
        return make(time, status)

    foam._make = changing
    foam.picture(times[3])
    assert not foam._pictures


def test_foam_between_outputs(tmp_path):
    """Smooth: from the foam of one output to that of the next, and the spray's clock
    with the pictures."""
    from reef3d_fixtures import make_run

    from lagoonviz.core import Session

    session = Session()
    session.open_case(make_run(tmp_path / "run", frames=9, print_interval=0.5, volume=False))
    foam = FoamLayer(session)
    if not foam.ok:
        pytest.skip(foam.reason)
    read = foam.raw

    def raw(time):  # a breaking crest that jumps on from output to output
        mesh, points = read(time)
        if mesh is not None:
            at = 1.0 + 1.5 * time
            mesh.point_data["breaking"] = (np.abs(points[:, 0] - at) < 0.6).astype(np.float32)
            points = points.copy()
            points[:, 2] = 0.5 + 0.3 * np.exp(-(((points[:, 0] - at) / 0.6) ** 2))
        return mesh, points

    foam.raw = raw
    at_outputs = [foam.picture(t).density for t in (3.0, 3.5)]
    held = foam.picture(3.25).density
    session.data.start_between(0.04)
    same = [foam.picture(t).density for t in (3.0, 3.5)]
    assert foam.step == pytest.approx(0.04)
    for a, b in zip(at_outputs, same, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-6)
    whole = np.abs(at_outputs[1] - at_outputs[0]).mean()
    times = np.arange(3.0, 3.501, 0.05)
    played = [foam.picture(float(t)).density for t in times]
    steps = [np.abs(b - a).mean() for a, b in zip(played[:-1], played[1:], strict=True)]
    assert max(steps) < 0.35 * whole  # no jump at the output
    assert np.abs(played[5] - at_outputs[1]).mean() < np.abs(held - at_outputs[1]).mean()


def test_crests_that_throw_themselves_over_are_kept_since_the_water_in_the_air_left(tmp_path):
    from reef3d_fixtures import make_run

    from lagoonviz.core import Session

    session = Session()
    session.open_case(make_run(tmp_path / "run", frames=9, print_interval=0.5, volume=False))
    foam = FoamLayer(session)
    if not foam.ok:
        pytest.skip(foam.reason)
    assert foam.picture(3.0).thrown is None  # not wanted
    read = foam.raw

    def raw(time):
        mesh, points = read(time)
        if mesh is not None:
            at = 1.0 + 1.5 * time
            points = points.copy()
            points[:, 2] = 0.5 + 0.6 / (1.0 + np.exp(np.clip(8.0 * (points[:, 0] - at), -40, 40)))
            mesh.point_data["breaking"] = (np.abs(points[:, 0] - at) < 0.6).astype(np.float32)
            mesh.point_data["velocity"] = np.tile(np.float32([1.5, 0, 0]), (len(points), 1))
        return mesh, points

    session.set_sea_look(lips=True, rollers=False)
    foam = FoamLayer(session)
    foam.raw = raw
    time, thrown = foam.picture(3.0).thrown
    times = [t for t, _ in thrown]
    assert time == 3.0 and 3.0 in times and times == sorted(times) and len(times) >= 2
    session.data.start_between(0.04)
    time, thrown = foam.picture(3.2).thrown
    times = [t for t, _ in thrown]
    assert 3.5 in times and times[0] < 3.2 and times == sorted(times)
    assert max(one.field[..., 0].max() for _, one in thrown if one is not None) > 0.1


def test_outputs_further_apart_than_foam_lives_do_not_blink(tmp_path):
    """White water that stands at one place, in a film of a flood with outputs 20 s apart."""
    from reef3d_fixtures import make_run

    from lagoonviz.core import Session

    session = Session()
    session.open_case(make_run(tmp_path / "run", frames=6, print_interval=20.0, volume=False))
    foam = FoamLayer(session)
    if not foam.ok:
        pytest.skip(foam.reason)
    read = foam.raw

    def raw(time):
        mesh, points = read(time)
        if mesh is not None:
            x = points[:, 0]
            there = np.abs(x - np.median(x)) < 0.15 * np.ptp(x)
            mesh.point_data["breaking"] = there.astype(np.float32)
        return mesh, points

    foam.raw = raw
    session.data.start_between(2.0)
    played = [foam.picture(float(t)).density for t in np.arange(20.0, 81.0, 2.0)]
    much = np.array([field.sum() for field in played])
    assert much.min() > 0.85 * much.max() > 0
    steps = [np.abs(b - a).sum() for a, b in zip(played[:-1], played[1:], strict=True)]
    assert max(steps) < 0.12 * much.max()


def test_the_film_of_water_on_dry_land_is_no_depth(layer):
    from types import SimpleNamespace

    depth = np.where(np.arange(100) < 30, 2.0, 1e-4)
    raw = SimpleNamespace(point_data={"WL": depth, "wetdry": (depth > 0.01) * 1.0})
    assert layer._depth(raw) == pytest.approx(2.0)
    raw.point_data["wetdry"] = np.zeros(100)  # (none wet: what there is)
    assert layer._depth(raw) == pytest.approx(2.0)
    assert layer._depth(SimpleNamespace(point_data={})) is None


# ======================================================================== the pattern
def test_the_pattern_covers_just_what_it_is_asked_to():
    pattern = foam_pattern(128)
    for channel in (0, 1):
        values = pattern[..., channel]
        for share in (0.1, 0.5, 0.9):
            assert (values > 1 - share).mean() == pytest.approx(share, abs=0.01)
