# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The Harbour look in the 3D view (lagoonviz.render.harbour), off screen, on a GPU."""

import threading
from dataclasses import replace

import numpy as np
import pytest
from harbour_case import hull, make, ring, semi
from test_water import _view, gpu

from lagoonviz.core import Session
from lagoonviz.render.harbour import _things as harbour_things


@pytest.fixture
def harbour(tmp_path):
    session = Session()
    session.open_case(make(tmp_path / "harbour"))
    session.set_property("body-1", "ship", "container ship")
    session.add_quay((-150, 150), (150, 150), deep=50)
    return session


@gpu
def test_the_harbour_look_draws_the_surroundings(harbour):
    view = _view(harbour, "harbour")
    first = view.render(0.0)[..., :3].astype(int)
    drawn = view.scene.scenery._drawn
    assert {"land", "trees", "quays", "ships body-1", "others body-1"} <= set(drawn)
    # one ship is drawn in place of her hull; the buoy from the results' own points
    group = drawn["ships body-1"][1]
    assert len(group.children) == 1 and view.scene.scenery.hides == {"body-1"}
    assert view.scene._shown["body-1"].mesh.visible  # hidden during the draw only
    at = np.array(group.children[0].local.position)
    view.render(1.0)
    assert group is drawn["ships body-1"][1]  # not made again
    assert np.array(group.children[0].local.position) - at == pytest.approx((10, 0, 0), abs=0.01)
    assert np.abs(view.render(0.0)[..., :3].astype(int) - first).max() <= 2


@gpu
def test_the_surroundings_go_with_the_options_and_the_look(harbour):
    view = _view(harbour, "harbour")
    view.render(0.0)
    scenery = view.scene.scenery
    harbour.set_sea_look(land=False, trees=False, houses=False)
    harbour.remove_quay()
    harbour.set_property("body-1", "ship", "as computed")
    view.render(0.0)
    assert not scenery._drawn and not scenery.hides
    harbour.set_property("body-1", "ship", "tanker")
    view.render(0.0)
    assert scenery.hides
    view.scene.set_style("studio")
    view.render(0.0)
    assert not scenery.group.visible and not scenery.hides


@gpu
def test_the_ground_goes_on_from_the_domain_without_a_seam(harbour):
    view = _view(harbour, "harbour")
    view.render(0.0)
    bed = next(s.mesh.material for s in view.scene._shown.values() if s.kind == "bathymetry")
    land = view.scene.scenery.shown("land").children[0].material
    for name in ("shore_box", "grass_from", "alpine", "trees"):  # (the pattern, where it lies)
        np.testing.assert_array_equal(
            land.uniform_buffer.data[name], bed.uniform_buffer.data[name], err_msg=name
        )
    assert land.roughness == pytest.approx(bed.roughness)


@gpu
def test_trees_and_houses_each_by_themselves(harbour):
    view = _view(harbour, "harbour")
    for trees, houses in ((True, True), (True, False), (False, True)):
        harbour.set_sea_look(trees=trees, houses=houses)
        view.render(0.0)
        drawn = view.scene.scenery._drawn
        there = [bool(drawn.get(k) and drawn[k][1].children) for k in ("trees", "houses")]
        assert there == [trees, houses]


@gpu
def test_the_other_looks_have_none_of_it(harbour):
    harbour.set_property("body-1", "ship", "as computed")
    harbour.remove_quay()
    for look in ("sea", "studio"):
        view = _view(harbour, look)
        view.render(0.0)
        assert view.scene.scenery is None and view.scene._film is None


@gpu
def test_film_tones_leave_the_colours_of_values_alone(harbour):
    view = _view(harbour, "harbour")
    view.render(0.0)
    film = view.scene._film
    assert film is not None and film in view.renderer.effect_passes
    harbour.set_property("free_surface-1", "colormap", "viridis")
    view.render(0.0)
    assert film not in view.renderer.effect_passes
    harbour.undo()
    view.render(0.0)
    assert film in view.renderer.effect_passes
    harbour.set_sea_look(film=False)
    view.render(0.0)
    assert film not in view.renderer.effect_passes


@gpu
def test_sflows_water_is_closed_round_a_ship(harbour):
    """Under a ship SFLOW's surface lies at her keel: not so in the picture."""
    view = _view(harbour, "harbour")
    view.render(0.0)
    shown = view.scene._shown["free_surface-1"]
    raw = shown.display
    assert raw.pressed
    p = raw.positions.copy()
    under = (np.abs(p[:, 0]) < 60) & (np.abs(p[:, 1] - 60) < 15)
    p[under, 2] = 5.0 - 7.0
    view.scene.update("free_surface", replace(raw, positions=p))
    view.scene.render(view.renderer)
    drawn = shown.mesh.geometry.positions.data
    assert under.any() and np.abs(drawn[under, 2] - 5.0).max() < 0.2
    view.scene.set_style("studio")
    view.scene.update("free_surface", replace(raw, positions=p))
    view.scene.render(view.renderer)
    drawn = view.scene._shown["free_surface-1"].mesh.geometry.positions.data
    assert np.array_equal(drawn, p)  # the results


@gpu
def test_the_window_does_not_wait_for_the_surroundings(harbour):
    """In the window they are made in a thread, and the view is told."""
    view, told = _view(harbour, "harbour"), threading.Event()
    view.scene.scenery_ready = told.set
    view.render(0.0)
    scenery = view.scene.scenery
    assert not scenery.waits
    for _ in range(100):
        if {"land", "ships body-1", "quays"} <= set(scenery._drawn):
            break
        assert told.wait(30)
        told.clear()
        view.render(0.0)
    assert {"land", "ships body-1", "quays"} <= set(scenery._drawn)


@gpu
def test_what_cannot_be_drawn_does_not_stop_the_picture(harbour, monkeypatch):
    from lagoonviz.core import scenery as made

    def fails(*_a, **_k):
        raise RuntimeError("no land")

    monkeypatch.setattr(made, "survey", fails)
    view = _view(harbour, "harbour")
    assert view.render(0.0).any()
    assert "land" not in view.scene.scenery._drawn


@gpu
def test_results_show_on_the_realistic_water(harbour):
    """Tinted by the results, more with the slider, and contour lines; film tones stay."""
    view = _view(harbour, "harbour", size=(480, 270))
    water = view.render(0.0)[..., :3].astype(int)
    shown = view.scene._shown["free_surface-1"]
    assert shown.display.values is None
    pictures = {}
    for amount in (0.3, 1.0):
        harbour.set_sea_look(results=amount)
        pictures[amount] = view.render(0.0)[..., :3].astype(int)
        shown = view.scene._shown["free_surface-1"]
        assert shown.display.values is not None and view.scene._tint(shown.display) == amount
        assert (view.scene._film in view.renderer.effect_passes) == (amount < 1)
    far = [np.abs(p - water).mean() for p in pictures.values()]
    assert 0.5 < far[0] < far[1]
    harbour.set_sea_look(results=0, lines=True)
    lined = view.render(0.0)[..., :3].astype(int)
    changed = np.abs(lined - water).max(axis=2) > 12
    assert 0.001 < changed.mean() < 0.3  # lines, and between them the water as it was
    harbour.set_sea_look(lines=False)
    assert np.abs(view.render(0.0)[..., :3].astype(int) - water).max() <= 3


@gpu
def test_force_arrows_stand_over_their_bodies(harbour):
    from lagoonviz.core.force_arrows import Arrow

    view = _view(harbour, "harbour")
    harbour.set_sea_look(forces=True)
    view.render(0.0)
    assert view.scene.wants_forces() and view._loads == []  # none in this run's files
    view._loads = []
    view.scene.set_forces([Arrow("ship", (0, 60, 5), (1.0, 0.0), 1.0, "1 MN")])
    view.scene.render(view.renderer)
    arrow = view.scene._forces.group.children[0].geometry.positions.data
    assert arrow[:, 0].max() == pytest.approx(0.45 * np.hypot(120, 18), rel=0.02)
    assert arrow[:, 2].min() > 5 + 6 and abs(arrow[:, 1].mean() - 60) < 1  # over the deck
    harbour.set_sea_look(forces=False)
    view.render(0.0)
    assert not view.scene._forces.group.visible


@gpu
def test_lamps_are_lit_after_sunset(harbour):
    view = _view(harbour, "harbour")
    day = view.render(0.0)[..., :3].astype(int)
    scenery = view.scene.scenery
    lamps = [t for t in harbour_things(scenery.group) if getattr(t, "is_lamp", False)]
    assert lamps and not any(t.visible for t in lamps) and scenery.glow(0.0) is None
    harbour.set_sky("night")
    night = view.render(0.0)[..., :3].astype(int)
    assert all(t.visible for t in lamps) and night.mean() < 0.5 * day.mean()
    box, texture, height = scenery.glow(0.0)
    # the apron is lit, the water away from it is not; lamps hang over the quay
    assert box[1] < 150 < box[1] + box[3] and height > 10 and texture.data.max() > 0.5
    material = scenery.materials[0]
    assert material.glow is texture and material.uniform_buffer.data["lamps"] == 1
    harbour.set_sky(None)
    assert np.abs(view.render(0.0)[..., :3].astype(int) - day).max() <= 2


@gpu
def test_clouds_move_in_films_only(harbour):
    view = _view(harbour, "harbour")
    harbour.set_sky("cloudy")
    harbour.set_sea_look(clouds=True)
    view.render(0.0)
    moving = view.scene._moving_sky
    before = moving.texture.data.copy()
    view.render(1.0)
    assert view.scene._moving_sky is moving and (moving.texture.data != before).any()
    harbour.set_sea_look(clouds=False)
    view.render(1.0)
    assert view.scene._moving_sky is None
    view.scene.films = False
    harbour.set_sea_look(clouds=True)
    view.scene.set_sea_look(harbour.scene.sea_look)
    assert view.scene._moving_sky is None


@gpu
def test_ship_waves_are_drawn_on_the_water(harbour):
    view = _view(harbour, "harbour")
    with_them = view.render(1.0)[..., :3].astype(int)
    (ship,) = view.scene._under_way
    assert ship.speed == pytest.approx(10.0, abs=0.01)
    material = view.scene._seas()[0][1].mesh.material
    assert material.uniform_buffer.data["wake_gone"][0] == pytest.approx(10.0, abs=0.1)
    harbour.set_sea_look(wake=False)
    without = view.render(1.0)[..., :3].astype(int)
    assert tuple(material.uniform_buffer.data["wake_gone"]) == (0, 0)
    assert np.abs(with_them - without).max() > 4
    z = view.scene._seas()[0][1].display.positions[:, 2].copy()
    harbour.set_sea_look(wake=True)
    view.render(1.0)
    np.testing.assert_array_equal(view.scene._seas()[0][1].display.positions[:, 2], z)


@gpu
def test_turbines_yachts_and_cages_in_place_of_bodies(tmp_path):
    def farm(k):
        return semi((0, 0, 5.0 + k)), semi((600, 200, 5.0))

    session = Session()
    session.open_case(make(tmp_path / "farm", farm, 60.0))
    plain = _view(session, "sea").render(0.0)[..., :3].astype(int)
    session.set_property("body-1", "ship", "wind turbines")
    view = _view(session, "sea")
    first = view.render(0.0)[..., :3].astype(int)
    scenery = view.scene.scenery
    turbines = scenery.shown("ships body-1").children
    assert len(turbines) == 2 and "body-1" not in scenery.hides  # the floaters stay
    assert np.abs(first - plain).max() > 20 and scenery.measure() > 200
    rotor = turbines[0].children[-1]
    before, angle = turbines[0].local.position[2], tuple(rotor.local.rotation)
    view.render(1.0)
    assert turbines[0].local.position[2] - before in (pytest.approx(1.0), pytest.approx(0.0))
    assert tuple(rotor.local.rotation) != angle

    def cages(k):
        return ring((0, 0, 5.0)), ring((90, 0, 5.0 + k))

    session = Session()
    session.open_case(make(tmp_path / "cages", cages, 60.0))
    session.set_property("body-1", "ship", "fish cages")
    view = _view(session, "sea")
    view.render(0.0)
    scenery = view.scene.scenery
    assert len(scenery.shown("ships body-1").children) == 2 and "body-1" in scenery.hides

    def marina(k):
        boat = hull(12.0, 4.0, 1.0, 1.2)
        return [boat + (0, 8.0 * j, 5.0 + 0.2 * k) for j in range(6)]

    session = Session()
    session.open_case(make(tmp_path / "marina", marina, 60.0))
    session.set_property("body-1", "ship", "sailing yachts")
    view = _view(session, "sea")
    view.render(0.0)
    groups = view.scene.scenery.shown("ships body-1").children
    assert sum(len(g.boats) for g in groups) == 6

    def drawn(meshes):  # where there are boats of these
        m = meshes[0].instance_buffer.data["matrix"]
        return m[m[:, 0, 0] ** 2 + m[:, 0, 1] ** 2 > 0][:, 3, :3].copy()

    def places():
        out = [drawn(some) for g in groups for some in (g.full, g.children[len(g.full) :])]
        out = np.concatenate(out)
        return out[np.argsort(out[:, 1])]

    before = places()
    assert len(before) == 6 and np.diff(before[:, 1]).min() > 7  # each of them once
    view.render(1.0)
    np.testing.assert_allclose(places() - before, np.tile((0, 0, 0.2), (6, 1)), atol=1e-3)
    view.scene.scenery.look_from(before[0] + (0, -10, 3))  # from near: in full
    assert sum(len(drawn(g.full)) for g in groups) == 6
    view.scene.scenery.look_from(before[0] + (0, -5000, 3))
    assert sum(len(drawn(g.full)) for g in groups) == 0 and len(places()) == 6
    assert 20 < view.scene.scenery.measure() < 25


@gpu
def test_the_surroundings_from_maps(harbour, monkeypatch, tmp_path):
    from lagoon_format.geo import Georef

    from lagoonviz.core import surroundings

    monkeypatch.setenv("LAGOON_CACHE", str(tmp_path / "cache"))
    town = surroundings.Map(
        water=[([np.array([(-3000, 300), (3000, 300), (3000, 900), (-3000, 900)], float)], [])],
        buildings=[
            surroundings.Building(
                np.array([(400, -100), (420, -100), (420, -80), (400, -80)], float), 40.0, "office"
            )
        ],
        credits=[surroundings.OSM_CREDIT],
        report="one building",
    )
    asked = []
    monkeypatch.setattr(surroundings, "load", lambda g, box: asked.append((g, box)) or town)
    harbour.set_sea_look(real=True)
    view = _view(harbour, "harbour")
    view.render(0.0)  # without a georeference: made up
    assert not asked and view.scene.map_credits() == []
    assert "georeference" in view.scene.map_report()
    harbour.set_georef("EPSG:25832", origin=(560000.0, 5930000.0))
    picture = view.render(0.0)
    assert len(asked) == 1 and asked[0][1] == pytest.approx((-300, 300, -200, 200))
    assert isinstance(asked[0][0], Georef)
    scenery = view.scene.scenery
    walls = scenery.shown("houses").children[0].children[0].geometry.positions.data
    assert walls[:, 0].min() > 399 and view.scene.map_credits() == [surroundings.OSM_CREDIT]
    assert view.scene.map_report() == "one building"
    view.credit = False
    assert (view.render(0.0) != picture).any()  # named on the picture
    harbour.set_sea_look(real=False)
    view.render(0.0)
    assert view.scene.map_credits() == [] and view.scene.map_report() == ""


@gpu
def test_a_coast_with_mountains(harbour):
    view = _view(harbour, "harbour")
    flat = view.render(0.0)[..., :3].astype(int)
    scenery = view.scene.scenery
    assert len(scenery.shown("land").children) == 1 and scenery.alpine == (0, 0)
    harbour.set_sea_look(mountains=900.0)
    high = view.render(0.0)[..., :3].astype(int)
    assert np.abs(high - flat).max() > 30
    ground = scenery.shown("land").children
    assert len(ground) == 2  # the nearer land and what lies past it
    tops = [mesh.geometry.positions.data[:, 2].max() for mesh in ground]
    assert max(tops) > 700
    line = ground[0].material.uniform_buffer.data["alpine"]
    assert 0 < line[0] < line[1]
    # rock without grass, and back to the flat coast as it was
    harbour.set_sea_look(grass=False)
    view.render(0.0)
    assert ground[0].material.uniform_buffer.data["alpine"][0] == 1
    harbour.scene.set_sea_look({})
    assert np.abs(view.render(0.0)[..., :3].astype(int) - flat).max() <= 2


@gpu
def test_skerries_off_the_coast(harbour):
    view = _view(harbour, "harbour")
    view.render(0.0)
    scenery = view.scene.scenery
    assert not scenery.shown("skerries").children
    harbour.set_sea_look(skerries=True)
    view.render(0.0)
    rock = scenery.shown("skerries").children[0].material.uniform_buffer.data
    assert rock["alpine"][0] > 0 and rock["grass_from"] > 0  # rock, whatever the land is
    assert scenery.shown("land").children[0].material.uniform_buffer.data["alpine"][0] == 0
    harbour.set_sea_look(ocean=False)  # no islands without the sea they are in
    view.render(0.0)
    assert not scenery.shown("skerries").children


@gpu
def test_shadows_of_land_and_clouds(harbour):
    view = _view(harbour, "harbour")
    harbour.set_sea_look(mountains=900)
    harbour.set_sky("fair")
    harbour.set_sun(200, 12)
    view.render(0.0)
    scene = view.scene
    land = scene.scenery.shown("land").children[0].material
    water = next(shown.mesh.material for _, shown in scene._seas())
    for material in (land, water):  # both know of the same shadows
        data = material.uniform_buffer.data
        assert data["shade_soft"].min() > 0 and data["clouds"][3] > 0
        assert material._store.shade0 is scene._open.shades[0]
    near = scene._open.shades[0].data
    assert (near[..., 0] > 0).any() and near[..., 1].min() < 0.95
    before = scene._open.shades[0]
    harbour.set_sun(20, 40)
    view.render(0.0)
    assert scene._open.shades[0] is not before  # they go with the sun
    harbour.set_sea_look(cloud_shadows=False)
    view.render(0.0)
    assert water.uniform_buffer.data["clouds"][3] == 0
    harbour.set_sky("night")
    view.render(0.0)
    assert water.uniform_buffer.data["shade_soft"].max() == 0
    harbour.set_sky("fair")
    harbour.set_sea_look(land=False, mountains=0, trees=False, houses=False)
    view.render(0.0)
    assert water.uniform_buffer.data["shade_soft"].max() == 0


@gpu
def test_the_light_of_the_hour(harbour):
    view = _view(harbour, "harbour")
    seen = []
    for hour in (12.0, 20.0, 24.0):
        harbour.set_time_of_day(hour, (3, 20), latitude=60.0)
        seen.append(view.render(0.0)[..., :3].mean())
        lit = view.scene.scenery.lit
        assert lit == 0 if hour == 12 else lit > 0.8
        assert view.scene.sun_direction[2] > 0
    assert seen[0] > 2 * seen[1] > 2 * 0.5 * seen[2]
    assert view.scene.sky_sun[2] < 0
    # a clock that goes on: each picture of a film has its hour
    harbour.set_time_of_day(12.0, (3, 20), latitude=60.0, until=24.0)
    end = harbour.data.time_range()[1]
    if end > 0:
        view.render(end)
        assert view.scene.scenery.lit == pytest.approx(1.0)
    harbour.set_time_of_day(None)
    view.render(0.0)
    assert view.scene.sun_override is None and view.scene.scenery.lit == 0


@gpu
def test_the_camera_look(harbour):
    view = _view(harbour, "harbour")
    crisp = view.render(0.0)[..., :3].astype(float)
    assert view.scene._camera in view.renderer.effect_passes
    harbour.set_sea_look(camera=False)
    plain = view.render(0.0)[..., :3].astype(float)
    assert view.scene._camera not in view.renderer.effect_passes
    assert 0 < np.abs(crisp - plain).max() and np.abs(crisp.mean() - plain.mean()) < 12


def test_boats_that_lie_there_twice():
    from lagoonviz.core import craft
    from lagoonviz.render.harbour import _boats_again

    places = np.tile(np.eye(4, dtype=np.float32), (6, 1, 1))
    places[:, 3, 0] = 20.0 * np.arange(6)  # (by columns)
    r = np.random.default_rng(1)
    on = places[r.integers(0, 6, 4000), 3, :3] + r.uniform(-1, 1, (4000, 3)) * (5, 1.8, 2)
    assert _boats_again(on, places)
    assert not _boats_again(np.concatenate([on, on + (0, 60, 0)]), places)
    assert not _boats_again(on, places[:0]) and craft.LONG == 12.0
