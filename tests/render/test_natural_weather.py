# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Weather, seasons, floods and people in the pictures of the Sea and Harbour looks."""

import numpy as np
import pytest

pytest.importorskip("pygfx")

import beach_case
from test_water import gpu

from lagoonviz.core import Session
from lagoonviz.core.legend import colour_bars
from lagoonviz.render.foam_layer import FoamLayer
from lagoonviz.render.movie import OffscreenView


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return beach_case.make(tmp_path_factory.mktemp("weather") / "beach")


def _picture(folder, time=4.0, sky=None, eye=(-15.0, 10.0, 18.0), to=(55.0, 22.0, 10.0), **options):
    session = Session()
    session.open_case(folder)
    session.set_sky(sky)
    session.set_sea_look(**{"grass": True, "camera": False, **options})
    view = OffscreenView(session, (320, 200), "sea", "perspective")
    view.render(time)
    camera = view.scene.camera
    camera.world.reference_up = (0, 0, 1)
    camera.local.position = eye
    camera.look_at(to)
    camera.depth_range = (0.2, 30000)
    view._camera_set = True
    return np.asarray(view.render(time)[..., :3], float), view, session


def test_silt_and_flotsam_are_made_only_when_asked_for(folder):
    session = Session()
    session.open_case(folder)
    plain = FoamLayer(session).picture(6.0)
    assert plain.silt is None and plain.highest is None and plain.debris is None
    session.set_sea_look(mud=0.5, debris=2.0)
    layer = FoamLayer(session)
    made = layer.picture(6.0)
    row, column, _ = layer.canvas.cells(np.array([[55.0, 20.0]]))
    # under water at the second output only: the line stays where it was
    assert made.silt[row[0], column[0]] == pytest.approx(beach_case.LEVEL + 1.0, abs=0.1)
    assert layer.picture(0.0).silt[row[0], column[0]] < -1e6
    xy, turns, kinds = made.debris
    assert len(xy) == len(turns) == len(kinds) > 0
    assert made.highest.max() == pytest.approx(beach_case.LEVEL + 1.0, abs=0.1)


@gpu
def test_a_storm_is_darker_and_one_sees_less_far(folder):
    fair, _, _ = _picture(folder)
    storm, view, _ = _picture(folder, sky="storm")
    assert storm.mean() < 0.8 * fair.mean()
    assert view.scene._rain.group.visible
    again, _, _ = _picture(folder, sky="storm")
    assert np.abs(storm - again).max() <= 2


@gpu
def test_snow_lies_on_the_land_but_not_on_the_wet_beach(folder):
    eye, to = (70.0, 5.0, 22.0), (72.0, 25.0, 12.0)
    green, _, _ = _picture(folder, eye=eye, to=to)
    white, _, _ = _picture(folder, eye=eye, to=to, season="winter")
    a, b = green[130:170, 140:180].mean(axis=(0, 1)), white[130:170, 140:180].mean(axis=(0, 1))
    assert b.min() > 150 and np.ptp(b) < 40 and a[2] < 0.7 * b[2]


@gpu
def test_muddy_water_is_brown(folder):
    blue, _, _ = _picture(folder, time=0.0, eye=(5, 5, 25), to=(15, 20, 10))
    brown, _, _ = _picture(folder, time=0.0, eye=(5, 5, 25), to=(15, 20, 10), mud=1.0)
    assert blue[90:, :, 2].mean() > blue[90:, :, 0].mean()
    assert brown[90:, :, 0].mean() > brown[90:, :, 2].mean()


@gpu
def test_the_depth_has_its_colours_and_its_bar(folder):
    plain, _, session = _picture(folder, time=0.0)
    assert not [b for b in colour_bars(session, None, "sea") if "depth" in b.label.lower()]
    deep, view, session = _picture(folder, time=0.0, depths=5.0)
    bars = [b for b in colour_bars(session, None, "sea") if "depth" in b.label.lower()]
    assert len(bars) == 1 and (bars[0].vmin, bars[0].vmax) == (0.0, 5.0)
    assert np.abs(deep - plain).mean() > 3
    # the depth is the surface over the bed: 5 m at x = 0, none at the shore
    (_, shown), *_ = view.scene._seas()
    x = shown.display.positions[:, 0]
    along = shown.mesh.geometry.texcoords.data
    along = along if along.ndim == 1 else along[:, 0]
    assert along[x < 1].min() > 0.95 * along.max()
    assert along[(x > 47) & (x < 49)].max() < 0.1


@gpu
def test_people_stand_on_the_dry_ground(folder):
    _, view, session = _picture(folder, people=3.0)
    people = view.scene.scenery._crowd.people
    assert len(people)
    # (the water comes to x = 60 at the second output)
    assert people.at[:, 0].min() > 60
    ground = beach_case.bed(people.at[:, 0], people.at[:, 1])
    assert np.abs(people.at[:, 2] - ground).max() < 0.4
    session.set_sea_look(people=0.0)
    view.render(4.0)
    assert view.scene.scenery is None or view.scene.scenery.shown("crowd") is None
