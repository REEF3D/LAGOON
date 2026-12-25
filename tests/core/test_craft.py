# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Yachts, wind turbines and fish cages drawn for bodies (lagoonviz.core.craft)."""

import numpy as np
import pytest
from harbour_case import hull, ring, semi, tube

from lagoonviz.core import craft
from lagoonviz.core.kinds import KINDS


def _mesh(*shapes):
    p = np.concatenate(shapes).reshape(-1, 3)
    return p, np.arange(len(p)).reshape(-1, 3)


def _turned(shape, angle, at):
    c, s = np.cos(angle), np.sin(angle)
    return shape @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + np.asarray(at, float)


def test_the_choices_are_the_kinds():
    choices = KINDS["body"].properties["ship"].choices
    assert set(craft.KINDS) <= set(choices)
    assert set(KINDS["structure"].properties["ship"].choices) <= set(choices)


def test_small_hulls_become_yachts():
    boat = hull(12.0, 4.0, 1.0, 1.2)
    mast = tube((1, 0, 1.2), (1, 0, 16), 0.1, sides=8)
    points, triangles = _mesh(_turned(np.concatenate([boat, mast]), 0.5, (3, 4, 2)),
                              _turned(boat, 2.0, (40, 0, 2)),
                              hull(120.0) + (0, 200, 2))  # fmt: skip
    hulls, which = craft.find_yachts(points, triangles, 2.0)
    assert len(hulls) == 2 and sorted(np.round([h.length for h in hulls])) == [12, 12]
    with_mast = next(h for h in hulls if len(h.cargo))
    assert which[hulls.index(with_mast)] in craft.SAILING
    # drawn in her place, as long and wide as she is, and moving with her
    frame = with_mast.moved(points) @ craft.scaled(with_mast)
    np.testing.assert_allclose(frame[:3, 3], (3, 4, 2), atol=0.1)
    moved = with_mast.moved(points + (1, 2, 0.5))
    np.testing.assert_allclose(
        moved[:3, 3] - with_mast.moved(points)[:3, 3], (1, 2, 0.5), atol=1e-6
    )
    for k in range(10):
        full, plain = craft.yacht(k), craft.yacht(k, near=False)
        assert sum(len(s.points) for s in full.values()) > 4 * sum(
            len(s.points) for s in plain.values()
        )
        for solids in (full, plain):
            p = np.concatenate([s.points.reshape(-1, 3) for s in solids.values()])
            n = np.concatenate([s.normals.reshape(-1, 3) for s in solids.values()])
            assert np.isfinite(p).all() and np.ptp(p[:, 0]) == pytest.approx(craft.LONG, abs=0.9)
            np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-3)
            assert np.ptp(p[:, 1]) == pytest.approx(craft.BEAM, abs=0.5)
            assert (p[:, 2].max() > 15) == (k not in craft.MOTOR)


def test_a_hulls_sides_face_outwards():
    for k in (0, 4):
        hull = craft.yacht(k, near=False)["gelcoat"]
        p, n = hull.points.mean(axis=1), hull.normals.mean(axis=1)
        side = (np.abs(p[:, 1]) > 1.2) & (p[:, 2] > 0.1) & (p[:, 2] < 0.65)
        assert side.sum() > 10 and (n[side, 1] * p[side, 1] > 0).all()


def test_turbines_stand_on_piles_and_floaters():
    pile = tube((0, 0, -30), (0, 0, 15), 5.0)
    points, triangles = _mesh(pile, semi((500, 0, 0)), pile * (1, 1, 0.1) - (0, 300, 20))
    found = craft.find_towers(points, triangles, 0.0)
    assert len(found) == 2  # not on what lies under water
    at = sorted(tuple(np.round(t.moved(points)[:3, 3], 1)) for t in found)
    np.testing.assert_allclose(at, [(0, 0, 15), (500, 0, 15)], atol=0.3)  # the middle column
    sizes = sorted(craft.rotor_of(t) for t in found)
    assert sizes[0] == pytest.approx(240, rel=0.02) and 220 < sizes[1] <= craft.MOST_ROTOR
    tower, rotor, hub = craft.turbine(240.0)
    blades = np.concatenate([s.points.reshape(-1, 3) for s in rotor.values()])
    assert np.hypot(blades[:, 1], blades[:, 2]).max() == pytest.approx(120, rel=0.02)
    assert hub[2] > 120 + 10 and len(tower.lamps)
    # clear of the tower, and turning at 80 m/s at the tips
    assert blades[:, 0].max() + hub[0] < -4.95
    assert craft.turned(240, 1.0) == pytest.approx(80 / 120)


def test_floating_rings_become_cages():
    points, triangles = _mesh(ring((0, 0, 0)), ring((80, 0, 0)), tube((40, 40, -5), (40, 40, 5), 3))
    found = craft.find_cages(points, triangles, 0.0)
    assert len(found) == 2 and sum(len(t.triangles) for t in found) == len(triangles) - 96
    solids = craft.cage(50.0)
    p = np.concatenate([s.points.reshape(-1, 3) for s in solids.values()])
    assert np.isfinite(p).all() and len(solids.lamps) == 1
