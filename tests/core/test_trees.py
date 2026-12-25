# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The trees of the Sea and Harbour looks (lagoonviz.core.trees)."""

import numpy as np
import pytest

from lagoonviz.core import trees


def _corners(solids):
    return np.concatenate([s.points.reshape(-1, 3) for s in solids.values()])


@pytest.mark.parametrize("what", trees.KINDS)
def test_each_tree_is_one_high_and_simpler_far_off(what):
    for shape in range(trees.SHAPES):
        faces = []
        for level in trees.LEVELS:
            solids = trees.tree(what, shape, level)
            p = _corners(solids)
            assert np.isfinite(p).all() and p[:, 2].max() == pytest.approx(1.0, abs=0.16)
            assert -0.12 < p[:, 2].min() < 0.3
            assert np.hypot(p[:, 0], p[:, 1]).max() < (0.4 if what == "spruce" else 0.95)
            normals = np.concatenate([s.normals.reshape(-1, 3) for s in solids.values()])
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-3)
            faces.append(sum(len(s.points) for s in solids.values()))
        assert faces[0] > 1.8 * faces[1] > 10 * faces[2] and faces[2] < 90 and faces[0] < 12000
    again = _corners(trees.tree(what, 1))
    np.testing.assert_array_equal(again, _corners(trees.tree(what, 1)))
    assert "foliage" in trees.tree(what)


def test_a_wood_in_the_north_is_spruce_elsewhere_leaf_trees():
    r = np.random.default_rng(1)
    planted = np.column_stack(
        [r.uniform(0, 2000, (4000, 3)), r.uniform(5, 20, 4000), 6 * r.random(4000)]
    )
    for north, most in ((True, "spruce"), (False, "leaf")):
        out, what = trees.mixed(planted, north)
        share = np.bincount(what, minlength=len(trees.KINDS)) / len(what)
        assert share.argmax() == trees.KINDS.index(most) and share.max() > 0.6
        assert 0.02 < share[trees.KINDS.index("birch")] < 0.35
        np.testing.assert_allclose(out[:, :3], planted[:, :3], atol=1e-3)
        assert (out[:, 3] <= planted[:, 3] + 1e-4).all()
