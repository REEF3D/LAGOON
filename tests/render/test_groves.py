# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Which trees of a wood are drawn how (lagoonviz.render.groves)."""

import numpy as np
import pytest

pytest.importorskip("pygfx")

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


def _drawn(grove, level):
    """The places of the trees drawn in a level."""
    out = [np.empty((0, 3))]
    for (_, own), meshes in grove._parts.items():
        if own == level and meshes[0].visible:
            buffer = meshes[0].instance_buffer
            out.append(buffer.data["matrix"][: buffer.draw_range[1], 3, :3].copy())
    return np.concatenate(out)


def test_near_ones_in_full_and_only_where_the_camera_looks(grove):
    eye = np.array([0.0, 0.0, 10.0])
    grove.look(eye, (1.0, 0, 0), 0.5)
    full, plain, small = (_drawn(grove, k) for k in range(3))
    away = [np.linalg.norm(p - eye, axis=1) for p in (full, plain, small)]
    assert len(full) and away[0].max() < 1.2 * groves.REACH[0]
    assert len(plain) and away[1].max() < 1.2 * groves.REACH[1]
    assert len(small) > 500 and np.median(away[2]) > np.median(away[1])
    far = small[away[2] > 2 * groves.ROUND]
    assert (far[:, 0] > 0).all() and (np.abs(np.arctan2(far[:, 1], far[:, 0])) < 0.75).all()
    every = np.concatenate([full, plain, small])
    assert len(np.unique(every, axis=0)) == len(every)  # each of them once
    # fewer the farther off
    ahead = np.hypot(*(grove.places[:, :2]).T)
    inside = np.abs(np.arctan2(grove.places[:, 1], grove.places[:, 0])) < 0.4
    share = [
        np.sum((away[2] > a) & (away[2] < b) & (np.abs(np.arctan2(*small[:, 1::-1].T)) < 0.4))
        / np.sum(inside & (ahead > a) & (ahead < b))
        for a, b in ((300, 900), (1250, 1450))
    ]
    assert share[0] > 0.98 and 0.5 < share[1] < 0.95


def test_chosen_again_only_after_a_real_move(grove):
    grove.look((0, 0, 200.0), (1.0, 0, 0), 0.5)
    before = grove._seen_from
    grove.look((2.0, 0, 200.0), (1.0, 0.01, 0), 0.5)
    assert grove._seen_from is before
    grove.look((2.0, 0, 200.0), (0, 1.0, 0), 0.5)
    assert grove._seen_from is not before and (_drawn(grove, 2)[:, 1] > -200).all()
    grove.look((0, 0, 900.0), (0, 0, -1.0), 0.5)  # from above: all round
    assert np.ptp(_drawn(grove, 2)[:, 0]) > 2000
