# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""What the Sea look draws besides the results, on, off or by an amount (View > Sea look)."""

import json

import numpy as np
import pytest
from test_water import _view, gpu

from lagoonviz.core import Session
from lagoonviz.core.looks import sea_options


def test_the_session_keeps_them(tmp_path):
    session, events = Session(), []
    session.scene.subscribe(lambda event, _id: events.append(event))
    given = session.set_sea_look(grass=True, ripples=5)
    assert given.pop("spray_strength") == 1.0
    assert given.pop("rotor_wash") is True
    assert given.pop("weathering") is True and given.pop("lens") is False
    assert given.pop("whitecaps") == 0.0
    assert given == {"ocean": True, "spray": True, "grass": True, "ripples": 2.0}
    assert events == ["sea_look"] and not session.stack.can_undo
    assert session.set_sea_look() == given | {
        "spray_strength": 1.0,
        "rotor_wash": True,
        "weathering": True,
        "lens": False,
        "whitecaps": 0.0,
    } and events == ["sea_look"]  # (only asked)
    session.save(tmp_path / "s.lagoon-session")
    changed = {"grass": True, "ripples": 2.0}
    assert Session.open(tmp_path / "s.lagoon-session").scene.sea_look == changed
    assert "session.set_sea_look(grass=True, ripples=2.0)" in session.to_script()
    assert Session.from_script(session.to_script()).scene.sea_look == changed
    session.set_sea_look(grass=False, ripples=1)
    assert session.scene.sea_look == {} and "set_sea_look" not in session.to_script()
    assert session.set_sea_look(spray_strength=9)["spray_strength"] == 5.0
    with pytest.raises(ValueError, match="unknown trees"):
        sea_options({"trees": True})


def test_older_sessions_keep_what_they_had(reef3d_run, tmp_path):
    """The ocean and the ripples were settings of the free surface once."""
    session = Session()
    session.open_case(reef3d_run)
    data = json.loads(json.dumps(session.scene.to_dict()))
    del data["sea_look"]
    water = next(i for i in data["items"] if i["kind"] == "free_surface")
    water["properties"] |= {"sea_around": False, "ripples": "light"}
    session.scene.load_dict(data)
    assert session.scene.sea_look == {"ocean": False, "ripples": 0.5}
    assert not {"sea_around", "ripples"} & set(session.scene.get(water["id"]).properties)


@gpu
def test_land_above_the_beach_is_green_when_wished():
    import pygfx as gfx

    from lagoonviz.render import solids

    if not solids.available():
        pytest.skip("this pygfx has another shader")
    material = solids.solid_classes()[0](color="#d8c48f", side="both")
    x, y = np.meshgrid(np.linspace(0, 200, 81), np.linspace(-40, 40, 33))
    points = np.stack([x, y, 0.05 * (x - 60)], -1).reshape(-1, 3).astype(np.float32)
    i = np.arange(x.size).reshape(x.shape)
    faces = np.concatenate(
        [
            np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:]], -1).reshape(-1, 3),
            np.stack([i[:-1, :-1], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 3),
        ]
    ).astype(np.uint32)
    up = np.tile(np.float32([-0.05, 0, 1]), (len(points), 1))
    slope = gfx.Mesh(gfx.Geometry(positions=points, indices=faces, normals=up), material)
    scene = gfx.Scene()
    scene.add(slope, gfx.AmbientLight(intensity=2.0))
    camera = gfx.OrthographicCamera(200, 80)
    camera.local.position = (100, 0, 50)
    pictures = {}
    for grass_from in (0.0, 2.0):  # none, and from 2 m over the water at x = 100
        texture = gfx.Texture(dim=2, size=(200, 80, 1), format="rgba8unorm")
        renderer = gfx.WgpuRenderer(texture, pixel_ratio=1, ppaa="none")
        material.set(grass_from=grass_from, sea_level=0.0)
        renderer.render(scene, camera)
        pictures[grass_from] = np.asarray(renderer.snapshot())[..., :3].astype(float)
    sand, grass = pictures[0.0], pictures[2.0]
    assert np.array_equal(sand[:, :70], grass[:, :70])  # under water and on the beach
    green = grass[:, 150:, 1] - grass[:, 150:, 0]
    assert (green > 0).mean() > 0.6 and ((sand[..., 1] - sand[..., 0]) < 0).all()


@gpu
def test_the_spray_can_be_switched_off(reef3d_run):
    from lagoonviz.render import spray
    from lagoonviz.render.foam_layer import FoamPicture

    session = Session()
    session.open_case(reef3d_run)
    view = _view(session)
    view.render(1.0)
    n = 30
    one = np.ones(n)
    cloud = spray.Spray(np.zeros((n, 3)), np.zeros((n, 3)), one, one, one, one, one, one)
    foam = FoamPicture((0.0, 0.0), (1.0, 1.0), np.zeros((4, 4), np.float32), cloud)
    view.scene.set_foam(foam)
    assert view.scene._spray.shown == n
    view.scene.set_sea_look({"spray": False})
    assert view.scene._spray.shown == 0
    view.scene.set_foam(foam)
    assert view.scene._spray.shown == 0
