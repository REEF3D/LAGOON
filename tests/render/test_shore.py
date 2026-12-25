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
    # (it stands there: all over it, and no way)
    assert at[0, 0] > 0.9 and at[1, 0] < 0.05 and abs(at[0, 1:]).max() < 0.2


def test_white_water_lies_on_the_front_of_a_wave():
    from lagoonviz.render.foam_layer import Canvas, Flow, _Plan

    canvas = Canvas((0, 0), (100, 60), 1.0)
    x, y = np.meshgrid(np.arange(0, 101.0), np.arange(0, 61.0))
    z = np.exp(-(((x - 50) / 8) ** 2))
    points = np.stack([x, y, z], -1).reshape(-1, 3)
    flow = Flow(canvas, points, 0 * points, _Plan(canvas, points, 1.0))
    places = np.array([[56.0, 30.0], [44.0, 30.0]])
    way = np.tile([3.0, 0.0], (2, 1))
    ahead, behind = flow.faces(places, way)
    assert ahead > 0.4 and behind < 0.05
    behind, ahead = flow.faces(places, -way)
    assert ahead > 0.4 and behind < 0.05


def test_the_front_does_not_jump_at_an_output(beach):
    """Smooth water: just before an output and at it the rollers are the same."""
    beach.data.start_between(0.04)
    layer = FoamLayer(beach)
    for time in (4.0, 6.0):
        fronts = [layer.picture(time + dt).front for dt in (-0.01, 0.0, 0.01)]
        fields = [np.zeros((*layer.canvas.shape, 3)) if f is None else f.field for f in fronts]
        most = max(abs(f[..., 0]).max() for f in fields)
        for a, b in zip(fields, fields[1:], strict=False):
            assert abs(a[..., 0] - b[..., 0]).max() <= 0.06 * most + 1e-6
            strong = np.minimum(a[..., 0], b[..., 0]) > 0.3
            speed = np.linalg.norm(a[strong, 1:], axis=-1)
            change = np.linalg.norm(a[strong, 1:] - b[strong, 1:], axis=-1)
            assert (change <= 0.05 * speed + 0.05).all()


def test_breaking_grows_and_fades(beach):
    """A crest that breaks in one output and not in the one before is not white at once."""
    beach.data.start_between(0.04)
    layer = FoamLayer(beach)
    place = np.array([[20.0, 20.0]])
    times = np.arange(0.0, 2.001, 0.04)
    fronts = [layer.picture(float(t)).front for t in times]
    strong = np.array([0.0 if f is None else f.at(place)[0, 0] for f in fronts])
    assert strong[0] == 0 and strong[-1] > 0.9
    assert (np.diff(strong) > -1e-3).all() and np.diff(strong).max() < 0.05
    # and from output to output, without smooth water, as each one says
    beach.data.smooth = False
    layer = FoamLayer(beach)
    assert layer.picture(1.0).front is None and layer.picture(2.0).front is not None


@pytest.mark.parametrize("empty", [(0,), (0, 1, 2), (2, 3)])
def test_outputs_without_water(tmp_path, empty):
    """Some runs begin with outputs whose surface is not a number, or have such ones."""
    session = Session()
    session.open_case(beach_case.make(tmp_path / "gaps", empty=empty))
    sea = next(i.id for i in session.scene if i.kind == "free_surface")
    assert session.data.case_water_level(sea) == pytest.approx(beach_case.LEVEL, abs=0.05)
    layer = FoamLayer(session)
    nothing = layer.picture(2.0 * empty[0])
    assert layer.ok and (nothing is None or nothing.front is None)
    later = layer.picture(8.0)
    assert layer.ok and later is not None and later.density.max() > 0


def test_dry_land_is_told_by_the_waters_depth_too(tmp_path):
    """A run without REEF3D's wetdry has WL: dry land is no water and gets no foam."""
    session = Session()
    session.open_case(beach_case.make(tmp_path / "depths", without=("wetdry",)))
    layer = FoamLayer(session)
    points, wet = layer._stood(4.0)
    np.testing.assert_array_equal(wet, points[:, 2] > beach_case.bed(*points[:, :2].T) + 1e-3)
    sea = next(i.id for i in session.scene if i.kind == "free_surface")
    mesh = session.data.load(sea, 4.0)
    assert not session.data._wet_points(mesh).all()


@gpu
def test_outputs_without_water_as_drawn(tmp_path):
    session = Session()
    session.open_case(beach_case.make(tmp_path / "gaps", empty=(0, 2)))
    view = _view(session, "sea")
    empty = view.render(0.0)  # (once a TypeError)
    full = view.render(8.0)
    assert (empty != full).any()
    view.render(4.0)
    np.testing.assert_array_equal(view.render(8.0), full)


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


@gpu
def test_the_bed_under_water_does_not_shine(beach, monkeypatch):
    """Wet sand mirrors the sun, sand seen through the sea does not: its glints came up as
    bright blue flakes (Schilksee, 25 Dec 2026)."""
    from lagoonviz.render import water

    beach.set_sun(90.0, 60.0)
    beach.set_sea_look(rollers=False, spray=False, camera=False, ocean=False)
    view = _view(beach, "sea")
    seen = []
    take = water._Picture.take

    def spy(self, scene, camera, level=None):
        if level is not None:  # what is seen through the water, not what it mirrors
            seen.append(float(bed.uniform_buffer.data["sunk"]))
        return take(self, scene, camera, level)

    view.render(4.0)
    scene = view.scene
    shown = {s.kind: s for s in scene._shown.values()}
    bed = shown["bathymetry"].mesh.material
    monkeypatch.setattr(water._Picture, "take", spy)
    view.render(4.0)
    assert seen == [1.0] and float(bed.uniform_buffer.data["sunk"]) == 0.0
    # from where the wet bed throws the sun into the eye
    shown["free_surface"].mesh.visible = False
    sun, up = np.asarray(scene.sun_direction), np.array([-0.1, 0.0, 1.0]) / np.hypot(0.1, 1.0)
    spot = np.array([15.0, 20.0, 6.5])
    scene.camera.local.position = spot + 10.0 * (2.0 * (up @ sun) * up - sun)
    scene.camera.look_at(spot)
    glints = []
    for sunk in (0.0, 1.0):
        bed.set(sunk=sunk)
        view.canvas.request_draw(lambda: scene.render(view.renderer))
        image = np.asarray(view.canvas.draw())[..., :3].astype(float)
        glints.append(int((image.min(axis=2) > 235).sum()))
    assert glints[0] > 10 and glints[1] == 0
