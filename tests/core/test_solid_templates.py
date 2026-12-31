# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The solid builder's templates (lagoonviz.core.solid_templates): each against the volume
its numbers give, where it is open and where it is solid, taken apart, and what cannot be
built."""

import math

import numpy as np
import pytest

from lagoonviz.core import Session
from lagoonviz.core import solid_builder as sb
from lagoonviz.core import solid_templates as st

DOMAIN = (0, 100, 0, 40, -10, 10)
WORDS = [s.word for s in sb.TEMPLATES]
#: the area of a circle of 96 corners, radius 1
CIRCLE = 48 * math.sin(2 * math.pi / 96)


def part(word, **values):
    return sb.default_part(word, DOMAIN, water=0.0).changed(values=values)


def build(*parts):
    return sb.Recipe(list(parts)).build()


def closed(corners):
    points, index = np.unique(corners.reshape(-1, 3), axis=0, return_inverse=True)
    t = index.reshape(-1, 3)
    edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    ways = {tuple(e) for e in edges.tolist()}
    return len(ways) == len(edges) and all((b, a) in ways for a, b in ways)


def inside(corners, x, y, z):
    """As DIVEMesh and REEF3D tell it: the times a ray along x meets the surface."""
    a, b, c = (corners[:, k, 1:] - (y + 1.3e-6, z + 0.7e-6) for k in range(3))
    s = [p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0] for p, q in ((b, c), (c, a), (a, b))]
    hit = ((s[0] > 0) & (s[1] > 0) & (s[2] > 0)) | ((s[0] < 0) & (s[1] < 0) & (s[2] < 0))
    w = np.array(s)[:, hit]
    at = (w * corners[hit, :, 0].T).sum(axis=0) / w.sum(axis=0)
    return int((at > x).sum()) % 2 == 1


@pytest.mark.parametrize("word", WORDS)
@pytest.mark.parametrize("case", ["wide", "area", "flume", "narrow"])
def test_the_usual_values_make_a_solid(word, case):
    domain, options = {
        "wide": (DOMAIN, {"water": 0.0}),
        "area": (DOMAIN, {"water": 0.0, "area": (20, 60, 5, 25)}),
        "flume": ((0, 20, 0, 1, 0, 1.2), {"water": 0.6}),
        "narrow": ((0, 20, 0, 0.05, 0, 1), {"two_d": True}),
    }[case]
    made = sb.default_part(word, domain, **options)
    built = build(made)
    assert closed(built.corners)
    assert sb.Part.from_dict(made.to_dict()) == made
    assert made.describe()
    if case == "area" and word != "culvert":
        assert built.box[1] >= 5 - 1e-6 and built.box[4] <= 25 + 1e-6
    turned = build(made.changed(turn=(0, 0, 30), copies=2, step=(0, 500, 0)))
    assert closed(turned.corners)
    assert turned.volume == pytest.approx(2 * built.volume, rel=1e-9)


def test_an_ogee_weir():
    values = {"x": 50, "y1": 0, "y2": 40, "z1": -10, "crest": -2, "head": 2, "slope": 0.8}
    weir = part("ogee", **values, toe=0, piers=0)
    a, high = 0.5636, 8.0  # (the crest's three arcs in design heads: centre, radius)
    arcs = ((-0.2418, -0.136, 0.04), (-0.105, -0.219, 0.2), (0, -0.5, 0.5))
    s = np.linspace(-0.2818, 0, 200001)
    arc = np.select([s < -0.276, s < -0.175], [0, 1], 2)
    cx, cz, r = np.array(arcs).T
    under = -(cz[arc] + np.sqrt(np.maximum(r[arc] ** 2 - (s - cx[arc]) ** 2, 0)))
    k = 2 * 2**0.85
    xt = (k / (1.85 * 0.8)) ** (1 / 0.85)
    left = high - xt**1.85 / k
    area = a * high - under.mean() * 0.2818 * 4  # up to the crest
    area += xt * high - xt**2.85 / (2.85 * k) + 0.4 * left**2
    assert build(weir).volume == pytest.approx(40 * area, rel=2e-4)
    angle = math.atan(1 / 0.8)
    fillet = 9 * (math.tan(angle / 2) - angle / 2)
    assert build(weir.changed(values={"toe": 3})).volume == pytest.approx(
        40 * (area + fillet), rel=2e-4
    )
    # its curves: level at the crest, no corner where they meet
    profile = np.array(st.ogee_profile(-10, -2, 2, 0.8, 3))
    assert profile[:, 1].max() == -2
    way = np.degrees(np.unwrap(np.arctan2(*np.diff(profile[1:], axis=0).T[::-1])))
    assert np.abs(np.diff(way)).max() < 6.5
    assert way[0] == pytest.approx(90, abs=6) and way[-1] == pytest.approx(0, abs=3)

    # piers: equal openings
    piers = {"piers": 3, "thick": 1.0, "nose": "square", "before": 2, "behind": 5, "top": 3}
    built = build(weir.changed(values=piers))
    row = [inside(built.corners, 50, y, 0) for y in np.arange(0.05, 40, 0.1)]
    starts = np.flatnonzero(np.diff(np.array(row, int)) == 1) * 0.1 + 0.1
    assert starts == pytest.approx([9.25, 19.5, 29.75], abs=0.1)
    x = np.linspace(48, 55, 70001)
    surface = np.interp(x - 50, *np.array(st.ogee_profile(-10, -2, 2, 0.8, 0)).T, left=-10)
    over = np.trapezoid(3 - surface, x) if hasattr(np, "trapezoid") else np.trapz(3 - surface, x)
    assert built.volume == pytest.approx(40 * area + 3 * over, rel=3e-4)
    for nose in ("round", "pointed"):
        assert build(weir.changed(values={**piers, "nose": nose})).volume < built.volume


def test_a_low_weir_ends_in_its_curve():
    profile = st.ogee_profile(0, 0.5, 1.0, 0.75, 0.2)  # the floor comes before the slope
    assert profile[-1][1] == 0 and profile[-1][0] == pytest.approx((2 * 0.5) ** (1 / 1.85))


def test_a_lock_chamber():
    values = {"x1": 10, "x2": 90, "y": 20, "wide": 12, "wall": 3, "z1": -10, "floor": -8}
    values |= {"top": 4, "head": 10, "sill1": -3, "sill2": -6, "gates": "both", "gate": 1}
    built = build(part("lock", **values))
    solid = 2 * 80 * 3 * 14 + 80 * 12 * 2 + 10 * 12 * (5 + 2) + 12 * (7 + 10)
    assert built.volume == pytest.approx(solid)
    assert not inside(built.corners, 50, 20, -5)  # the chamber
    assert inside(built.corners, 15.2, 20, 3) and inside(built.corners, 12, 20, -4)
    opened = build(part("lock", **{**values, "gates": "open"}))
    assert not inside(opened.corners, 15.2, 20, 3)
    assert opened.volume == pytest.approx(solid - 12 * 17)


def test_an_embankment_with_culverts():
    values = {"x": 50, "y1": 0, "y2": 40, "z1": -10, "crest": 2, "top": 6, "slope": 2}
    values |= {"count": 3, "high": 2, "apart": 5, "in": -9, "out": -9, "ends": "slope"}
    bank = 40 * 12 * (6 + 2 * 12)
    built = build(part("culvert", **values))
    # a bar cut by two planes: its section times the length of its middle line
    assert built.volume == pytest.approx(bank - 3 * CIRCLE * (6 + 4 * 10), rel=1e-9)
    boxes = build(part("culvert", **{**values, "barrel": "box", "wide": 3}))
    assert boxes.volume == pytest.approx(bank - 3 * 6 * (6 + 4 * 10), rel=1e-9)
    # headwalls: upright faces, and the barrel falls from one invert to the other
    falls = {**values, "ends": "headwall", "in": -8, "out": -9}
    for barrel in ("round", "box"):
        made = build(part("culvert", **{**falls, "barrel": barrel, "wide": 2}))
        wall = 3 + 2 * (2 + 9 - 2 - 0.5)  # of the outlet, the lower one
        for x, invert in ((50 - wall + 0.1, -8), (50 + wall - 0.1, -9), (50, -8.5)):
            assert not inside(made.corners, x, 20, invert + 0.1)
            assert not inside(made.corners, x, 25, invert + 1.9)
        assert inside(made.corners, 50, 20, -8.6) and inside(made.corners, 50, 20, -6.4)
        assert inside(made.corners, 50 + wall - 0.1, 22.5, -8)  # between two barrels
        assert not inside(made.corners, 50 + wall + 0.1, 22.5, -8)  # before the wall
        assert inside(made.corners, 50 + wall + 0.5, 20, -9.05)  # no groove in the apron


def test_a_caisson():
    values = {"x1": 40, "x2": 52, "y1": 0, "y2": 40, "base": -6, "top": 4}
    values |= {"mound": 4, "berm": 5, "slope": 1.5, "parapet": 0}
    mound = 40 * 4 * (12 + 10 + 1.5 * 4)
    assert build(part("caisson", **values)).volume == pytest.approx(40 * 120 + mound)
    values |= {"mound": 0, "rows": 2, "cells": 4, "wall": 0.5, "slab": 1}
    a, b = (12 - 1.5) / 2, (40 - 2.5) / 4
    hollow = 40 * 120 - 8 * a * b * 9
    assert build(part("caisson", **values)).volume == pytest.approx(hollow)
    values |= {"slots": 3, "slot": 0.6, "slot1": -2, "slot2": 1, "parapet": 2, "parapet_wide": 0.5}
    built = build(part("caisson", **values))
    assert built.volume == pytest.approx(hollow - 12 * 0.6 * 3 * 0.5 + 40 * 2 * 0.5)
    assert built.bodies == 1 and built.box[5] == 6
    first = 0.5 + (b - 1.8) / 4 + 0.3
    assert not inside(built.corners, 40.25, first, 0) and inside(built.corners, 40.25, first, 2)


def test_a_monopile():
    values = {"x": 50, "y": 20, "z1": -10, "z2": 8, "d1": 8, "d2": 8, "bed": -10}
    values |= {"wide": 30, "scour": 1, "slope": 3}
    rock = CIRCLE * (18**2 + 18 * 15 + 15**2) / 3
    built = build(part("monopile", **values))
    assert built.volume == pytest.approx(CIRCLE * 16 * 17 + rock, rel=1e-9)
    values |= {"d2": 6, "cone1": -4, "cone2": 2, "scour": 0}
    cone = CIRCLE * (16 * 6 + (16 + 12 + 9) / 3 * 6 + 9 * 6)
    assert build(part("monopile", **values)).volume == pytest.approx(cone, rel=1e-9)


@pytest.mark.parametrize("cb, cm", [(4 / 9, 2 / 3), (0.6, 0.95), (0.8, 0.98), (0.9, 0.995)])
def test_a_hull_has_its_displacement(cb, cm):
    size = {"long": 60, "beam": 10, "draught": 4}
    values = {"x": 50, "y": 20, "water": 0, **size, "freeboard": 2, "cb": cb, "cm": cm}
    hull = part("hull", **values)
    built = build(hull)
    assert built.box == pytest.approx((20, 15, -4, 80, 25, 2))
    under = sb.Part("box", {"x1": 0, "x2": 99, "y1": 0, "y2": 40, "z1": -5, "z2": 0}, "intersect")
    assert build(hull, under).volume == pytest.approx(cb * 2400, rel=4e-3)
    assert built.volume == pytest.approx(cb * 2400 + cb / cm * 1200, rel=4e-3)


def test_wigleys_hull():
    points, _triangles = st.hull_surface(
        {**{"x": 0, "y": 0, "water": 0, "long": 2, "beam": 1, "draught": 1, "freeboard": 0.1}}
        | {"cb": 4 / 9, "cm": 2 / 3}
    )
    x, y, z = points[points[:, 2] <= 0].T
    assert np.abs(y) == pytest.approx(0.5 * (1 - x**2) * (1 - z**2), abs=1e-6)


@pytest.mark.parametrize(
    "word, values, words",
    [
        ("ogee", {"crest": -9.9}, "crest must be more than"),
        ("ogee", {"toe": 900}, "radius at the toe is at most"),
        ("ogee", {"piers": 50, "thick": 1}, "leave no opening"),
        ("ogee", {"top": -8}, "top of the piers"),
        ("lock", {"floor": -11}, "floor cannot be below"),
        ("lock", {"head": 45}, "leave a chamber"),
        ("lock", {"sill1": -9.9}, "upper sill"),
        ("culvert", {"in": 2}, "below the crest"),
        ("culvert", {"count": 0}, "one barrel"),
        ("culvert", {"count": 2, "apart": 1}, "further apart"),
        ("caisson", {"rows": 2}, "along x and one along y"),
        ("caisson", {"slots": 2}, "need cells"),
        ("caisson", {"rows": 40, "cells": 2}, "no room"),
        ("monopile", {"wide": 0.1}, "wider than the pile"),
        ("monopile", {"d2": 1, "cone1": 5, "cone2": 4}, "cone must lie"),
        ("hull", {"cb": 0.99}, "block coefficient"),
        ("hull", {"freeboard": 0}, "freeboard"),
    ],
)
def test_what_cannot_be_built_is_said(word, values, words):
    with pytest.raises(sb.BuildError, match=words) as error:
        build(part(word, **values))
    assert error.value.part == 0


def test_whole_numbers_and_choices():
    for values in ({"piers": 2.5}, {"piers": -1}, {"nose": "blunt"}):
        with pytest.raises(ValueError, match="piers|nose"):
            part("ogee", **values)
    assert part("ogee", piers=3.0).values["piers"] == 3


@pytest.fixture
def session(tmp_path):
    folder = tmp_path / "case"
    folder.mkdir()
    (folder / "control.txt").write_text("B 1 0.5\nB 10 0.0 100.0 0.0 40.0 -10.0 10.0\nM 10 1\n")
    (folder / "ctrl.txt").write_text("A 10 6\nF 60 -2.0\nN 41 10.0\nM 10 1\n")
    session = Session()
    session.open_case(folder)
    return session


def volume(session, file="solid.stl"):
    folder = session.data.case_folder(session._case_id(None))
    return sb.built(session.solids().recipes[file], folder).volume


@pytest.mark.parametrize("word", [w for w in WORDS if w != "hull"])
def test_taken_apart_it_is_the_same_solid(session, word):
    session.add_solid_part(word)
    more = {"caisson": {"rows": 2, "cells": 3, "slots": 2}, "ogee": {"nose": "pointed"}}
    more |= {"stepped": {"wall": 1}, "rubble": {"heads": "both"}, "bridge": {"skew": 20}}
    session.change_solid_part(0, values=more.get(word, {}), move=(1, 0, 0))
    before = volume(session)
    count = session.take_solid_part_apart(0)
    parts = session.solids().recipes["solid.stl"].parts
    assert len(parts) == count >= (1 if word == "broadcrest" else 2) and all(
        p.shape in [s.word for s in sb.SHAPES] for p in parts
    )
    assert volume(session) == pytest.approx(before, rel=1e-9)
    script = session.to_script()
    text = session.solids().text()
    session.undo()
    assert [p.shape for p in session.solids().recipes["solid.stl"].parts] == [word]
    while session.solids() is not None:
        session.undo()
    exec(script, {})
    assert session.solids().text() == text


def test_when_it_cannot_be_taken_apart(session):
    assert session.solid_part_default("hull").values["water"] == -2  # F 60
    session.add_solid_part("hull", file="floating.stl")
    with pytest.raises(ValueError, match="one piece"):
        session.take_solid_part_apart(0, file="floating.stl")
    session.add_solid_part("box", {"x1": 0, "x2": 100, "y1": 0, "y2": 40, "z1": -10, "z2": -6})
    session.add_solid_part("culvert")
    text = session.solids().text()
    with pytest.raises(ValueError, match="top of the list"):
        session.take_solid_part_apart(1)  # its barrel would go through the box
    session.change_solid_part(1, turn=(0, 0, 90))
    with pytest.raises(ValueError, match="not turned"):
        session.take_solid_part_apart(1)
    session.undo()
    assert session.solids().text() == text
    session.move_solid_part(1, 0)
    assert session.take_solid_part_apart(0) > 1


# ------------------------------------------------------------------ core.solid_structures
def test_a_bridge():
    values = {"x": 50, "y1": 0, "y2": 40, "z1": -10, "soffit": 4, "piers": 3, "long": 8}
    values |= {"thick": 2, "nose": "square", "skew": 0, "over": 0.5, "footing": -8}
    values |= {"abutment": 2, "deck": 1.5, "wide": 10}
    built = build(part("bridge", **values))
    piers = 3 * (8 * 2 * 12 + 9 * 3 * 2)
    assert built.volume == pytest.approx(piers + 2 * 2 * 10 * 14 + 40 * 10 * 1.5)
    row = np.array([inside(built.corners, 50, y, 0) for y in np.arange(0.05, 40, 0.1)], int)
    openings = np.diff(np.flatnonzero(np.diff(row)))[::2] * 0.1
    assert openings == pytest.approx([7.5] * 4, abs=0.11)
    # a round column, and piers turned to the flow
    column = {**values, "nose": "round", "long": 2, "over": 0, "abutment": 0, "deck": 0}
    assert build(part("bridge", **column)).volume == pytest.approx(
        3 * 14 * 24 * math.sin(2 * math.pi / 48)
    )
    skewed = build(part("bridge", **{**column, "long": 8, "skew": 30}))
    assert inside(skewed.corners, 50 + 3 * 0.866, 20 + 1.5, 0)
    assert not inside(skewed.corners, 50 + 3 * 0.866, 20 - 1.5, 0)


def test_a_stepped_spillway():
    values = {"x": 50, "y1": 0, "y2": 40, "z1": -10, "crest": -2, "head": 2, "slope": 0.8}
    smooth = build(part("ogee", **values, toe=0, piers=0)).volume
    built = build(part("stepped", **values, step=1, wall=0))
    k = 2 * 2**0.85
    left = 8 - (k / (1.85 * 0.8)) ** (1.85 / 0.85) / k
    count = int(left)
    assert built.volume == pytest.approx(smooth - 40 * count * 0.5 * 0.8, rel=1e-6)
    walls = build(part("stepped", **values, step=1, wall=1.5, wall_thick=0.5))
    assert walls.bodies == 1 and walls.box[5] == pytest.approx(-0.5)
    assert inside(walls.corners, 50, 0.25, -1) and not inside(walls.corners, 50, 1, -1)


def water_behind(corners, domain, cell, level):
    """The cells the water reaches from the upstream side below a level."""
    from scipy import ndimage

    n = [round((domain[2 * k + 1] - domain[2 * k]) / cell) for k in range(3)]
    x, y, z = (domain[2 * k] + (np.arange(n[k]) + 0.5) * cell for k in range(3))
    solid = np.zeros(n, bool)
    for j in range(n[1]):
        for m in range(n[2]):
            a, b, c = (corners[:, k, 1:] - (y[j] + 1.3e-6, z[m] + 0.7e-6) for k in range(3))
            s = [p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0] for p, q in ((b, c), (c, a), (a, b))]
            hit = np.all(np.array(s) > 0, axis=0) | np.all(np.array(s) < 0, axis=0)
            w = np.array(s)[:, hit]
            at = (w * corners[hit, :, 0].T).sum(axis=0) / w.sum(axis=0)
            solid[:, j, m] = (at[None, :] > x[:, None]).sum(axis=1) % 2 == 1
    water, _ = ndimage.label(~solid & (z < level))
    return bool(set(np.unique(water[0])) & set(np.unique(water[-1])) - {0})


def test_a_piano_key_weir():
    values = {"x": 2, "y1": 0, "y2": 6, "z1": 0, "base": 1, "crest": 3.5, "parapet": 0.5}
    values |= {"long": 5, "up": 1.25, "down": 1.25, "units": 2, "ratio": 1.25, "wall": 0.2}
    built = build(part("pianokey", **values))
    assert built.bodies == 1 and built.box == pytest.approx((2, 0, 0, 7, 6, 3.5))
    # tight up to its crest, open above it
    domain = (0, 9, 0, 6, 0, 4)
    assert not water_behind(built.corners, domain, 0.1, 3.45)
    assert water_behind(built.corners, domain, 0.1, 3.65)
    # the keys: Wi / Wo, open upstream and downstream
    wo = (3 - 0.4) / 2.25
    row = [inside(built.corners, 4.5, y, 3.2) for y in np.arange(0.005, 6, 0.01)]
    edges = np.flatnonzero(np.diff(np.array(row, int))) * 0.01 + 0.01
    assert edges[0] == pytest.approx(wo / 2, abs=0.011)
    assert edges[2] - edges[1] == pytest.approx(1.25 * wo, abs=0.021)
    inlet, outlet = wo / 2 + 0.2 + 0.3, 3.0
    assert not inside(built.corners, 2.1, inlet, 3.2) and inside(built.corners, 6.9, inlet, 3.2)
    assert inside(built.corners, 2.1, outlet, 3.2) and not inside(built.corners, 6.9, outlet, 3.2)
    without = build(part("pianokey", **{**values, "parapet": 0, "base": 0}))
    assert without.bodies == 1 and not water_behind(without.corners, domain, 0.1, 3.45)


def test_a_fish_pass():
    """The pass T1 of Puertas et al.: pools 1.213 x 0.990 m, slot 0.16 m, 10.054 %."""
    values = {"x": 0, "y": 2, "z1": 0, "upper": 1, "pools": 3, "long": 1.213, "wide": 0.99}
    values |= {"slot": 0.16, "drop": 0.122, "high": 1.2, "wall": 0.1, "baffle": 0.01}
    built = build(part("fishpass", **values))
    assert built.bodies == 1 and built.box[3] == pytest.approx(4 * 1.213)
    y0 = 2 - 0.495
    for k in range(4):
        face = (k + 0.5) * 1.213
        z = 1 - 0.122 * (k + 0.5) + 0.6
        long_ = [
            inside(built.corners, face - 0.005, y0 + y, z) for y in np.arange(0.002, 0.99, 0.004)
        ]
        assert sum(long_) * 0.004 == pytest.approx(0.683, abs=0.005)
        x = face + 0.121 + 0.005
        short = [inside(built.corners, x, y0 + y, z) for y in np.arange(0.002, 0.99, 0.004)]
        assert sum(short) * 0.004 == pytest.approx(0.217, abs=0.005)
        assert inside(built.corners, face - 0.24, y0 + 0.592, z)  # the hook
    # floor, side walls (as long as the pass) and baffles
    floor = 4 * 1.213 * 0.99 * (1 - 0.244)
    walls = 2 * 0.1 * 4 * 1.213 * (1 - 0.244 + 1.2)
    baffles = 4 * 1.2 * 0.01 * (0.683 + 0.217 + 0.243 - 0.01)
    assert built.volume == pytest.approx(floor + walls + baffles, rel=2e-3)


def test_a_broad_crested_weir():
    values = {"x": 40, "y1": 0, "y2": 40, "z1": -10, "crest": -6, "long": 8}
    built = build(part("broadcrest", **values, before=2, behind=3, round=0))
    assert built.volume == pytest.approx(40 * (8 * 4 + 0.5 * 16 * 5))
    upright = build(part("broadcrest", **values, before=0, behind=0, round=1))
    assert upright.volume == pytest.approx(40 * (32 - (1 - math.pi / 4)), rel=2e-4)
    assert upright.box[0] == pytest.approx(40) and upright.box[3] == pytest.approx(48)


def test_a_rubble_mound():
    values = {"x": 50, "y1": 10, "y2": 30, "z1": -10, "crest": 4, "wide": 6, "sea": 2, "lee": 1.5}
    values |= {"berm": 0, "toe": 0}
    trunk = 20 * (6 * 14 + 0.5 * 14**2 * 3.5)
    assert build(part("rubble", **values, heads="none")).volume == pytest.approx(trunk)
    # equal slopes: half a cone at each end
    even = {**values, "lee": 2, "heads": "both"}
    cone = CIRCLE * 14 / 3 * (3**2 + 3 * 31 + 31**2)
    assert build(part("rubble", **even)).volume == pytest.approx(
        20 * (6 * 14 + 14**2 * 2) + cone, rel=1e-3
    )
    more = {**values, "berm": 5, "berm_z": 0, "toe": 4, "toe_z": -7}
    built = build(part("rubble", **more, heads="end"))
    assert built.box[0] == pytest.approx(50 - 3 - 28 - 9)
    assert inside(built.corners, 50 - 3 - 8 - 4, 20, -0.1)  # on the berm
    assert not inside(built.corners, 50 - 3 - 8 - 4, 20, 0.1)
    assert inside(built.corners, 50, 30 + 3 + 8 + 4, -0.1)  # round the head
    assert built.box[4] == pytest.approx(30 + 3 + 28 + 9)


def test_a_semi_submersible():
    """The VolturnUS-S displaces 20206 m3 (Allen et al. 2020)."""
    values = {**st.solid_structures.VOLTURNUS, "x": 0, "y": 0, "water": 0}
    floater = part("semisub", **values)
    sea = {"x1": -99, "x2": 99, "y1": -99, "y2": 99, "z1": -30, "z2": 0}
    built = build(floater)
    assert built.bodies == 1 and built.box[2] == -20 and built.box[5] == 15
    assert built.box[0] == pytest.approx(-51.75 - 6.25, abs=1e-6)  # a column to the waves
    assert build(floater, sb.Part("box", sea, "intersect")).volume == pytest.approx(20206, rel=5e-3)
    # OC4 in outline: a ring of pontoons, heave plates, braces, four columns
    other = {"columns": 4, "layout": "ring", "wide": 5, "high": 4, "plate": 24, "plate_high": 6}
    built = build(floater.changed(values={**other, "brace": 1.6}))
    assert closed(built.corners) and built.bodies == 1


def test_a_jacket():
    values = {"x": 50, "y": 20, "z1": -10, "z2": 9, "side1": 12, "side2": 6, "first": 45}
    values |= {"d": 1, "bays": 3, "low": -9, "up": 7, "brace": 0.5, "level": "all"}
    built = build(part("jacket", **values, legs=4))
    assert closed(built.corners) and built.bodies == 1
    for x, y in ((44, 14), (56, 14), (56, 26), (44, 26)):
        assert inside(built.corners, x + math.copysign(0.02, 50 - x), y, -9.9)
    legs = part("jacket", **{**values, "bays": 0, "level": "none"}, legs=3)
    leg = math.hypot(19, 6 / (2 * math.sin(math.pi / 3)))
    built = build(legs)
    assert built.bodies == 3 and built.volume == pytest.approx(3 * CIRCLE * 0.25 * leg, rel=1e-6)


def test_tetrapods():
    values = {"x": 50, "y": 20, "z": -10, "size": 2, "slope": 0}
    one = build(part("tetrapods", **values, rows=1, units=1))
    assert one.volume == pytest.approx(0.28 * 8, rel=2e-3)
    assert one.box[2] == pytest.approx(-10, abs=0.01) and one.box[5] == pytest.approx(-8, abs=0.01)
    many = build(part("tetrapods", **values, rows=3, units=4, apart=2.6, up=2.6))
    assert many.bodies == 12 and many.volume == pytest.approx(12 * one.volume, rel=1e-6)
    # on a slope: every unit's three feet on it
    steep = build(part("tetrapods", **{**values, "slope": 1.5}, rows=2, units=1, up=3))
    p = steep.corners.reshape(-1, 3) - (50, 20, -10)
    above = (p[:, 2] * 1.5 - p[:, 0]) / math.hypot(1.5, 1)
    assert above.min() == pytest.approx(0, abs=0.01) and above.max() == pytest.approx(2, abs=0.01)


@pytest.mark.parametrize(
    "word, values, words",
    [
        ("bridge", {"piers": 0, "deck": 0}, "piers or a deck"),
        ("bridge", {"piers": 90}, "leave no opening"),
        ("bridge", {"footing": 9}, "footings' top"),
        ("stepped", {"step": 50}, "no room for a step"),
        ("pianokey", {"up": 9, "down": 9}, "nothing of the length"),
        ("pianokey", {"units": 0}, "one unit"),
        ("pianokey", {"wall": 5}, "no room beside"),
        ("fishpass", {"upper": -9.9}, "foot must lie below"),
        ("fishpass", {"slot": 6}, "slot is too wide"),
        ("fishpass", {"long": 3}, "too short for the baffles"),
        ("broadcrest", {"round": 50}, "radius is at most"),
        ("rubble", {"toe": 2, "toe_z": 5}, "toe must lie"),
        ("semisub", {"columns": 2}, "three outer columns"),
        ("semisub", {"radius": 1}, "stand in the centre one"),
        ("semisub", {"high": 50}, "pontoons"),
        ("jacket", {"legs": 2}, "three legs"),
        ("jacket", {"up": 50}, "between the foot and the top"),
        ("tetrapods", {"rows": 100, "units": 100}, "at most 400"),
    ],
)
def test_what_cannot_be_built_of_these(word, values, words):
    with pytest.raises(sb.BuildError, match=words):
        build(part(word, **values))
