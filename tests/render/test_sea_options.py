# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""What the Sea look draws besides the results, on, off or by an amount (View > Sea look)."""

import json

import numpy as np
import pytest
from test_water import _view, gpu

from lagoonviz.core import Session
from lagoonviz.core.looks import SEA_OPTIONS, sea_options


def test_the_session_keeps_them(tmp_path):
    session, events = Session(), []
    session.scene.subscribe(lambda event, _id: events.append(event))
    given = session.set_sea_look(grass=True, ripples=5)
    assert given.pop("spray_strength") == 1.0
    whole = {name: own for name, (_, _, own) in SEA_OPTIONS.items()}
    assert given | {"spray_strength": 1.0} == whole | {"grass": True, "ripples": 2.0}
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
    # off is kept too: the Harbour look has grass by itself
    assert session.scene.sea_look == {"grass": False}
    session.scene.set_sea_look({})
    assert "set_sea_look" not in session.to_script()
    assert session.set_sea_look(spray_strength=9)["spray_strength"] == 5.0
    with pytest.raises(ValueError, match="unknown palms"):
        sea_options({"palms": True})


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
    # under water and on the beach it stays sand, with a fine relief
    assert np.abs(sand[:, :70] - grass[:, :70]).max() < 8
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


@gpu
def test_the_foam_pattern_drifts_with_the_water():
    """A stream along x under a sheet of foam: a moment later its pattern is further on; in
    water at rest it stays."""
    import pygfx as gfx

    from lagoonviz.render import water
    from lagoonviz.render.foam_layer import FoamPicture

    if not water.available():
        pytest.skip("this pygfx has another shader")
    view = water.WaterView()
    sky = gfx.Texture(np.full((6, 4, 4, 4), 0.5, np.float32), dim=2, size=(4, 4, 6))
    sheet = view.material(sky)
    mesh = gfx.Mesh(gfx.plane_geometry(8, 8), sheet)
    scene = gfx.Scene()
    scene.add(mesh)
    camera = gfx.OrthographicCamera(8, 8)
    camera.local.position = (0, 0, 5)
    target = gfx.Texture(dim=2, size=(256, 256, 1), format="rgba8unorm")
    renderer = gfx.WgpuRenderer(target)

    def drawn(speed, time):
        flow = np.zeros((32, 32, 2), np.float32)
        flow[..., 0] = speed
        density = np.full((32, 32), 0.5, np.float32)
        view.set_foam(FoamPicture((-4, -4), (8, 8), density, None, None, flow, time / 2.0, 2.0))
        sheet.pictures(*view.pictures)
        sheet.set(
            foam_box=view.foam_box,
            foam_amount=1.0,
            foam_tile=6.0,
            foam_drift=view.foam_drift,
            daylight=(1, 1, 1, 1),
            sun_direction=(0, 0, 1, 0),
            ripple_tile=5.0,
            haze=1e6,
        )
        renderer.render(scene, camera)
        return renderer.snapshot()[..., 1].astype(float)

    def shift(a, b):
        """How far along x the picture moved [pixels], and how alike it is then."""
        a, b = a - a.mean(), b - b.mean()
        cross = np.fft.ifft(np.fft.fft(b, axis=1) * np.conj(np.fft.fft(a, axis=1)), axis=1).real
        along = cross.sum(axis=0) / (np.linalg.norm(a) * np.linalg.norm(b))
        k = int(np.argmax(along))
        return (k if k < len(along) // 2 else k - len(along)), float(along[k])

    still, later = drawn(0.0, 10.0), drawn(0.0, 10.2)
    assert still.std() > 10 and np.abs(still - later).max() <= 3
    one, two = drawn(1.5, 10.0), drawn(1.5, 10.2)
    moved, alike = shift(one, two)
    assert moved == pytest.approx(0.3 / 8 * one.shape[1], rel=0.15) and alike > 0.6


@gpu
def test_a_kayak_and_stones_in_a_small_case(reef3d_run, tmp_path):
    from lagoonviz.render import solids

    if not solids.available():
        pytest.skip("this pygfx has another shader")
    session = Session()
    session.open_case(reef3d_run)
    path = tmp_path / "m.csv"
    path.write_text("t,x,y,z\n0,2,1,0.6\n1,3,1,0.6\n")
    item = session.add_moving_body(path, scale=0.3)
    view = _view(session)
    without = view.render(0.0)[..., :3].astype(float)
    drawn = view.scene.scenery.shown(f"ships {item}")
    assert item in view.scene.scenery.hides and len(drawn.children) == 1
    assert drawn.children[0].local.position == pytest.approx((2, 1, 0.6), abs=1e-3)
    view.render(1.0)
    assert view.scene.scenery.shown(f"ships {item}").children[0].local.position[0] > 2.1
    session.set_sea_look(rubble=True)  # (this bed has no banks: nothing goes wrong)
    assert view.render(0.0)[..., :3].shape == without.shape
