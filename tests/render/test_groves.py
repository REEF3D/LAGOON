# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Which trees of a wood are drawn how (lagoonviz.render.groves)."""

import numpy as np
import pytest

pytest.importorskip("pygfx")

from harbour_case import make
from test_water import _view, gpu

from lagoonviz.core import Session
from lagoonviz.render import groves
from lagoonviz.render.harbour import Scenery

LEVEL = 5.0


@pytest.fixture(scope="module")
def grove():
    x, y = np.meshgrid(np.arange(-1500, 1500, 20.0), np.arange(-1500, 1500, 20.0))
    n = x.size
    turn = np.random.default_rng(3).uniform(0, 2 * np.pi, n)
    planted = np.column_stack([x.ravel(), y.ravel(), np.full(n, LEVEL), np.full(n, 12.0), turn])
    return groves.Grove(planted, np.arange(n) % 2, Scenery()._meshes)


@pytest.fixture
def harbour(tmp_path):
    session = Session()
    session.open_case(make(tmp_path / "harbour"))
    return session


def _drawn(grove, level):
    """The places of the trees drawn in a level."""
    out = [np.empty((0, 3))]
    for (_, own, _), meshes in grove._parts.items():
        if own == level and meshes[0].visible:
            buffer = meshes[0].instance_buffer
            out.append(buffer.data["matrix"][: buffer.draw_range[1], 3, :3].copy())
    return np.concatenate(out)


def _there(grove, eye, level):
    """How much of a version of each tree is there: as the shader has it (tree_there)."""
    material = next(iter(grove._materials[level].values()))
    data = material.uniform_buffer.data
    a, b, c, d = (float(v) for v in data["grove_reach"])
    away = np.linalg.norm(grove.places - eye, axis=1)
    seen = away * grove.stretch
    share = (groves.ALL_TO / np.maximum(away, groves.ALL_TO)) ** 1.2
    out = np.clip((seen - a) / (b - a), 0, 1) * np.clip((d - seen) / (d - c), 0, 1)
    return out * np.clip((share - grove.chance) / (0.12 * share), 0, 1)


def test_near_ones_in_full_and_only_where_the_camera_looks(grove):
    eye = np.array([0.0, 0.0, 10.0])
    grove.look(eye, (1.0, 0, 0), 0.5)
    full, plain, small = (_drawn(grove, k) for k in range(3))
    away = [np.linalg.norm(p - eye, axis=1) for p in (full, plain, small)]
    assert len(full) and away[0].max() < 1.3 * groves.REACH[0]
    assert len(plain) and away[1].max() < 1.3 * groves.REACH[1]
    assert len(small) > 500 and np.median(away[2]) > np.median(away[1])
    far = small[away[2] > 2 * groves.ROUND]
    assert (far[:, 0] > 0).all() and (np.abs(np.arctan2(far[:, 1], far[:, 0])) < 0.75).all()
    for some in (full, plain, small):
        assert len(np.unique(some, axis=0)) == len(some)  # each of them once
    # fewer the farther off
    ahead = np.hypot(*(grove.places[:, :2]).T)
    inside = np.abs(np.arctan2(grove.places[:, 1], grove.places[:, 0])) < 0.4
    share = [
        np.sum((away[2] > a) & (away[2] < b) & (np.abs(np.arctan2(*small[:, 1::-1].T)) < 0.4))
        / np.sum(inside & (ahead > a) & (ahead < b))
        for a, b in ((300, 900), (1250, 1450))
    ]
    assert share[0] > 0.98 and 0.5 < share[1] < 0.95


def test_one_version_fades_into_the_next_wherever_the_camera_goes(grove):
    way = np.array([0.8, 0.6, 0.0])
    before, last = None, None
    for step in np.arange(0, 60, 0.7):
        eye = np.array([-200.0, -150.0, 12.0]) + step * way
        grove.look(eye, way, 0.6)
        reach = np.array(grove.reaches(eye))
        there = np.stack([_there(grove, eye, k) for k in range(3)])
        near = np.linalg.norm(grove.places - eye, axis=1) < 0.95 * groves.ALL_TO
        # never less than one of them whole
        assert there[:, near & (grove.chance < 0.85)].max(0).min() > 0.999
        if before is not None:  # and nothing jumps
            assert np.abs(reach - last).max() < 1.2 * 0.7
            assert np.abs(there - before).max() < 0.35
        before, last = there, reach
        # what is there also stands there, though chosen from a little behind
        off = (grove.places - eye)[:, :2]
        ahead = off @ way[:2] > 0.9 * np.hypot(*off.T)
        for k in range(3):
            wanted = grove.places[(there[k] > 0) & ahead]
            has = {tuple(p) for p in np.round(_drawn(grove, k)[:, :2], 1).tolist()}
            assert {tuple(p) for p in np.round(wanted[:, :2], 1).tolist()} <= has


def test_the_wind_goes_with_the_time_and_does_not_flicker():
    assert groves.wind_time(20.0, None) == groves.wind_time(20.0, 0.04) == 20.0
    steps = [groves.wind_time(t, 2.0) for t in (100.0, 102.0)]
    assert steps[1] - steps[0] == pytest.approx(groves.STEP_MOST)
    assert groves.gusts(33.0) == groves.gusts(33.0) != groves.gusts(33.1)
    assert max(groves.gusts(1e6)) < 6.3


@gpu
def test_trees_move_in_the_wind(harbour, monkeypatch):
    view = _view(harbour, "sea")
    harbour.set_sea_look(land=True)
    view.render(0.0)
    at = view.scene.scenery._groves["trees"].places[0]
    view._camera_set = True  # from near a tree
    view.scene.camera.local.position = tuple(at + (-18, -6, 6.0))
    view.scene.camera.look_at(tuple(at + (0, 0, 6.0)))
    pictures = {}
    for wind in (True, False):
        harbour.set_sea_look(land=True, wind=wind)
        for time in (1.0, 1.0, 2.0):
            monkeypatch.setattr(groves, "wind_time", lambda *_, time=time: time)
            image = view.render(0.0)
            same = pictures.setdefault((wind, time), image)
            np.testing.assert_array_equal(same, image)  # a time has one picture
    assert (pictures[True, 1.0] != pictures[True, 2.0]).any()
    np.testing.assert_array_equal(pictures[False, 1.0], pictures[False, 2.0])


def test_chosen_again_only_after_a_real_move(grove):
    grove.look((0, 0, 200.0), (1.0, 0, 0), 0.5)
    before = grove._seen_from
    grove.look((2.0, 0, 200.0), (1.0, 0.01, 0), 0.5)
    assert grove._seen_from is before
    grove.look((2.0, 0, 200.0), (0, 1.0, 0), 0.5)
    assert grove._seen_from is not before and (_drawn(grove, 2)[:, 1] > -200).all()
    grove.look((0, 0, 900.0), (0, 0, -1.0), 0.5)  # from above: all round
    assert np.ptp(_drawn(grove, 2)[:, 0]) > 2000
